"""Quản lý GPU Runner phân tán: cấp/thu hồi token theo `Identity.email`, heartbeat, claim và finish job."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from src.models.auth import Identity
from src.models.runner import (
    RunnerCapabilities,
    RunnerClaimedJob,
    RunnerClaimRequest,
    RunnerClaimResponse,
    RunnerCreatedResponse,
    RunnerCreateRequest,
    RunnerError,
    RunnerFinishRequest,
    RunnerHeartbeatRequest,
    RunnerStatus,
    RunnerSummary,
)
from src.services.pg_store import PostgresStore
from src.services.studio_db import jdump, jload, one, rows
from src.services.studio_jobs import StudioJobs

HEARTBEAT_TTL_SECONDS = 90
_SIM_JOB_TYPES = frozenset({"generate", "eval", "flow_eval", "shelf_eval", "shelf_generate", "shelf_local_eval",
                            "live_session"})

_RUNNER_SCHEMA = """
CREATE TABLE IF NOT EXISTS runner (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  owner_email TEXT NOT NULL,
  token_hash TEXT NOT NULL UNIQUE,
  visibility TEXT NOT NULL DEFAULT 'private',
  capabilities TEXT NOT NULL DEFAULT '{}',
  current_job_id INTEGER,
  last_seen_at TEXT,
  created_at TEXT NOT NULL,
  revoked_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_runner_owner ON runner(owner_email);
"""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _owner_for_identity(identity: Identity) -> str:
    if identity.email:
        return identity.email
    raise RunnerError("Cần đăng nhập để đăng ký hoặc quản lý GPU runner.", status_code=401)


def _runner_status(row: dict[str, Any], now: datetime) -> RunnerStatus:
    last_seen = _parse_iso(row.get("last_seen_at"))
    if not last_seen or (now - last_seen) > timedelta(seconds=HEARTBEAT_TTL_SECONDS):
        return "offline"
    return "busy" if row.get("current_job_id") is not None else "online"


def _job_matches_runner(job: dict[str, Any], runner: dict[str, Any], caps: dict[str, Any]) -> bool:
    params = jload(job.get("params"), {}) or {}
    target_runner = params.get("runner_id")
    if target_runner:
        if target_runner != runner["id"]:
            return False
    elif params.get("target") != "runner":
        return False

    if runner["visibility"] == "private":
        job_owner = params.get("owner_email")
        if not job_owner or job_owner != runner["owner_email"]:
            return False

    if job.get("type") == "jetson_bench":  # chỉ runner điều khiển được Jetson qua SSH (ADR-025)
        jetsons = caps.get("jetson_ssh") or []
        wanted = params.get("jetson")
        if not jetsons or (wanted and wanted not in jetsons):
            return False

    if job.get("type") == "live_session":  # cần Isaac + Jetson + phiên sim của Đạt cấu hình trong [live] (ADR-028)
        if not caps.get("live_session") or not (caps.get("jetson_ssh") or []):
            return False

    needs_sim = bool(params.get("requires_isaac_sim")) or job.get("type") in _SIM_JOB_TYPES
    if needs_sim and not caps.get("has_isaac_sim"):
        return False

    min_vram = params.get("min_vram_gb") or params.get("vram_est_gib")
    if isinstance(min_vram, (int, float)) and min_vram > 0:
        vram_avail = caps.get("gpu_vram_free_gb")
        if vram_avail is None:
            vram_avail = caps.get("gpu_vram_gb")
        if not isinstance(vram_avail, (int, float)) or vram_avail < min_vram:
            return False
    return True


class RunnerService:
    """Lưu trạng thái runner trong Neon Postgres (khi có `DATABASE_URL`) hoặc `<STUDIO_DATA_ROOT>/runners.db` (local/test)."""

    def __init__(
        self,
        jobs: StudioJobs,
        db_path: Path | None = None,
        *,
        database_url: str | None = None,
        database_url_unpooled: str | None = None,
    ):
        self.jobs = jobs
        # Lưu kết quả job jetson_bench (ADR-025); main.py gắn JetsonBenchService.record_result.
        self.on_bench_result: Callable[[dict[str, Any], str | None, dict[str, Any]], None] | None = None
        # Token Hugging Face riêng theo email (UserSettingsService.user_hf_token); main.py gắn vào.
        self.user_hf_token: Callable[[str | None], str | None] | None = None
        self._db_override = db_path
        self._pg = (
            PostgresStore(database_url, unpooled_url=database_url_unpooled, schema_sql=_RUNNER_SCHEMA)
            if database_url and database_url.strip() and db_path is None
            else None
        )

    def _sql(self, query: str) -> str:
        return query.replace("?", "%s") if self._pg is not None else query

    def _db_path(self) -> Path:
        if self._db_override is not None:
            return self._db_override
        if self.jobs.paths.data_root is not None:
            return self.jobs.paths.data_root / "runners.db"
        return self.jobs.paths.require_db().with_name("runners.db")

    @contextmanager
    def _session(self) -> Iterator[Any]:
        if self._pg is not None:
            with self._pg.connection() as con:
                yield con
            return
        path = self._db_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(path, timeout=10.0)
        con.row_factory = sqlite3.Row
        con.executescript(_RUNNER_SCHEMA)
        try:
            yield con
            con.commit()
        finally:
            con.close()

    def _q_one(self, con: Any, sql: str, args: tuple = ()) -> dict[str, Any] | None:
        r = con.execute(self._sql(sql), args).fetchone()
        return dict(r) if r else None

    def _q_rows(self, con: Any, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        return [dict(r) for r in con.execute(self._sql(sql), args).fetchall()]

    def create_runner(self, identity: Identity, req: RunnerCreateRequest) -> RunnerCreatedResponse:
        owner_email = _owner_for_identity(identity)
        if req.visibility == "lab" and not identity.admin:
            raise RunnerError("Chỉ admin của lab mới tạo được runner dùng chung (visibility='lab').", status_code=403)
        runner_id = f"run_{secrets.token_hex(6)}"
        raw_token = f"gt_run_{secrets.token_urlsafe(24)}"
        created_at = _now_iso()
        with self._session() as con:
            con.execute(
                self._sql(
                    """INSERT INTO runner (id, name, owner_email, token_hash, visibility, capabilities, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)"""
                ),
                (
                    runner_id,
                    req.name.strip(),
                    owner_email,
                    _hash_token(raw_token),
                    req.visibility,
                    jdump(req.capabilities.model_dump()),
                    created_at,
                ),
            )
        return RunnerCreatedResponse(
            id=runner_id,
            name=req.name.strip(),
            owner_email=owner_email,
            visibility=req.visibility,
            token=raw_token,
            created_at=created_at,
        )

    def own_runner_ids(self, email: str | None) -> set[str]:
        """Runner riêng (`private`) còn hiệu lực của người dùng: job chạy trên đó là self-hosted, không tính hạn mức (ADR-027)."""
        if not email:
            return set()
        with self._session() as con:
            rows = con.execute(self._sql("SELECT id FROM runner WHERE owner_email=? AND visibility='private' "
                                         "AND revoked_at IS NULL"), (email.lower(),)).fetchall()
        return {str(r["id"]) for r in rows}

    def list_runners(self, identity: Identity) -> list[RunnerSummary]:
        now = datetime.now(UTC)
        with self._session() as con:
            all_rows = self._q_rows(con, "SELECT * FROM runner WHERE revoked_at IS NULL ORDER BY created_at DESC")
        out: list[RunnerSummary] = []
        for r in all_rows:
            if not identity.admin:
                if r["visibility"] != "lab" and r["owner_email"] != identity.email:
                    continue
            caps = RunnerCapabilities.model_validate(jload(r.get("capabilities"), {}) or {})
            out.append(
                RunnerSummary(
                    id=r["id"],
                    name=r["name"],
                    owner_email=r["owner_email"],
                    visibility=r["visibility"],
                    capabilities=caps,
                    status=_runner_status(r, now),
                    current_job_id=r.get("current_job_id"),
                    last_seen_at=r.get("last_seen_at"),
                    created_at=r["created_at"],
                )
            )
        return out

    def revoke_runner(self, runner_id: str, identity: Identity) -> None:
        owner_email = _owner_for_identity(identity)
        with self._session() as con:
            row = self._q_one(con, "SELECT * FROM runner WHERE id=? AND revoked_at IS NULL", (runner_id,))
            if not row:
                raise RunnerError(f"Không tìm thấy runner {runner_id}", status_code=404)
            if not identity.admin and row["owner_email"] != owner_email:
                raise RunnerError("Chỉ chủ sở hữu hoặc admin mới thu hồi được runner này.", status_code=403)
            con.execute(self._sql("UPDATE runner SET revoked_at=?, current_job_id=NULL WHERE id=?"), (_now_iso(), runner_id))

    def authenticate(self, raw_token: str) -> dict[str, Any]:
        token = raw_token.strip()
        if not token:
            raise RunnerError("Thiếu runner token.", status_code=401)
        with self._session() as con:
            row = self._q_one(con, "SELECT * FROM runner WHERE token_hash=? AND revoked_at IS NULL", (_hash_token(token),))
        if not row:
            raise RunnerError("Runner token không hợp lệ hoặc đã bị thu hồi.", status_code=401)
        return row

    def heartbeat(self, runner: dict[str, Any], req: RunnerHeartbeatRequest) -> RunnerSummary:
        now_iso = _now_iso()
        caps_json = (
            jdump(req.capabilities.model_dump())
            if req.capabilities is not None
            else str(runner.get("capabilities") or "{}")
        )
        with self._session() as con:
            con.execute(
                self._sql("UPDATE runner SET last_seen_at=?, capabilities=?, current_job_id=? WHERE id=?"),
                (now_iso, caps_json, req.current_job_id, runner["id"]),
            )
            updated = self._q_one(con, "SELECT * FROM runner WHERE id=?", (runner["id"],))
        assert updated is not None
        return RunnerSummary(
            id=updated["id"],
            name=updated["name"],
            owner_email=updated["owner_email"],
            visibility=updated["visibility"],
            capabilities=RunnerCapabilities.model_validate(jload(updated["capabilities"], {}) or {}),
            status=_runner_status(updated, datetime.now(UTC)),
            current_job_id=updated.get("current_job_id"),
            last_seen_at=updated.get("last_seen_at"),
            created_at=updated["created_at"],
            cancel_requested=self.jobs.cancel_requested(req.current_job_id),
        )

    def claim_job(self, runner: dict[str, Any], req: RunnerClaimRequest) -> RunnerClaimResponse:
        now_iso = _now_iso()
        caps = (
            req.capabilities.model_dump()
            if req.capabilities is not None
            else (jload(runner.get("capabilities"), {}) or {})
        )
        with self._session() as con:
            con.execute(
                self._sql("UPDATE runner SET last_seen_at=?, capabilities=? WHERE id=?"),
                (now_iso, jdump(caps), runner["id"]),
            )

        self.jobs.job_logs.mkdir(parents=True, exist_ok=True)
        with self.jobs.paths.session() as con:
            queued = rows(con, "SELECT * FROM job WHERE status='queued' ORDER BY id ASC")
            for job in queued:
                if not _job_matches_runner(job, runner, caps):
                    continue
                params = jload(job.get("params"), {}) or {}
                params["assigned_runner_id"] = runner["id"]
                params["assigned_runner_name"] = runner["name"]
                log_path = self.jobs.job_logs / f"job_{job['id']}.log"
                cur = con.execute(
                    "UPDATE job SET status='running', started=?, log=?, params=? WHERE id=? AND status='queued'",
                    (now_iso, str(log_path), jdump(params), job["id"]),
                )
                if cur.rowcount == 1:
                    with self._session() as rcon:
                        rcon.execute(
                            self._sql("UPDATE runner SET current_job_id=?, last_seen_at=? WHERE id=?"),
                            (job["id"], now_iso, runner["id"]),
                        )
                    # Token riêng của chủ job chỉ đi tới runner riêng của chính họ, không tới máy của người khác.
                    owner = params.get("owner_email")
                    own_runner = bool(owner) and owner == runner.get("owner_email")
                    hf_token = self.user_hf_token(owner) if own_runner and self.user_hf_token else None
                    return RunnerClaimResponse(
                        job=RunnerClaimedJob(
                            id=int(job["id"]),
                            type=str(job["type"]),
                            name=job.get("name"),
                            command=job.get("command"),
                            params=params,
                            hf_token=hf_token,
                        )
                    )
        return RunnerClaimResponse(job=None)

    def _require_owned_job(self, runner: dict[str, Any], job_id: int) -> dict[str, Any]:
        with self.jobs.paths.session() as con:
            job = one(con, "SELECT * FROM job WHERE id=?", (job_id,))
        if not job:
            raise RunnerError(f"Không tìm thấy job #{job_id}", status_code=404)
        params = jload(job.get("params"), {}) or {}
        if params.get("assigned_runner_id") != runner["id"]:
            raise RunnerError(f"Job #{job_id} không thuộc runner {runner['id']}", status_code=403)
        return job

    def append_log(self, runner: dict[str, Any], job_id: int, text: str) -> None:
        self._require_owned_job(runner, job_id)
        self.jobs.job_logs.mkdir(parents=True, exist_ok=True)
        log_path = self.jobs.job_logs / f"job_{job_id}.log"
        self.jobs._append(log_path, text.encode("utf-8"))

    def finish_job(self, runner: dict[str, Any], job_id: int, req: RunnerFinishRequest) -> None:
        job = self._require_owned_job(runner, job_id)
        if job.get("status") != "running":
            raise RunnerError(f"Job #{job_id} không ở trạng thái running", status_code=409)
        try:
            self.jobs._finish(job, req.exit_code, req.status, req.wall_seconds, extra=req.result)
            if job.get("type") == "jetson_bench" and req.status == "succeeded" and req.result and self.on_bench_result:
                self.on_bench_result(job, runner.get("name"), req.result)
        finally:
            with self._session() as con:
                con.execute(
                    self._sql("UPDATE runner SET current_job_id=NULL, last_seen_at=? WHERE id=?"),
                    (_now_iso(), runner["id"]),
                )
