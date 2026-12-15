"""Job `jetson_bench` và bảng kết quả trên Neon (ADR-025).

Tạo job cho runner có khả năng `jetson_ssh` (runner trong lab, điều khiển Jetson qua SSH); khi runner báo xong,
`RunnerService.finish_job` gọi `record_result` để lưu bản tóm tắt + JSON đầy đủ. Neon khi có `DATABASE_URL`, không thì
SQLite (máy dev, test), như `hf_import`.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.models.auth import Identity
from src.models.jetson_bench import JetsonBenchRecord, JetsonBenchRequest
from src.models.latency import latency_budget
from src.services.sql_backend import SqlBackend
from src.services.studio_jobs import StudioJobs

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jetson_bench (
  job_id INTEGER PRIMARY KEY, bundle_id TEXT, bundle_version TEXT, onnx_sha256 TEXT, device TEXT, tensorrt TEXT,
  p95_ms REAL NOT NULL, parity_max_abs REAL, parity_observations INTEGER, all_finite INTEGER, runner_name TEXT,
  owner_email TEXT, created_at TEXT NOT NULL, result TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    """Các cột tóm tắt từ JSON jetson-bench-v1 (thiếu trường nào thì None, trừ p95 bắt buộc)."""
    parity = result.get("parity") or {}
    by_channel = parity.get("max_abs_by_channel") or {}
    device = result.get("device") or {}
    return {
        "bundle_id": result.get("bundle_id"),
        "bundle_version": result.get("bundle_version"),
        "onnx_sha256": result.get("onnx_sha256"),
        "device": device.get("model") or None,
        "tensorrt": device.get("tensorrt") or None,
        "p95_ms": float(result["p95_ms"]),
        "parity_max_abs": max(by_channel.values()) if by_channel else None,
        "parity_observations": parity.get("observations"),
        "all_finite": parity.get("all_finite"),
    }


class JetsonBenchService:
    def __init__(self, jobs: StudioJobs, db_path: Path | None = None, *, database_url: str | None = None,
                 database_url_unpooled: str | None = None):
        self.jobs = jobs
        self._db = SqlBackend(db_path, sqlite_schema=_SCHEMA, postgres_schema=_SCHEMA, database_url=database_url,
                              database_url_unpooled=database_url_unpooled)

    def submit(self, identity: Identity, req: JetsonBenchRequest) -> int:
        params: dict[str, Any] = {k: v for k, v in req.model_dump().items() if v not in (None, "", [])}
        params.pop("runner_id", None)
        params.update(target="runner", owner_email=identity.email)
        if req.runner_id:
            params["runner_id"] = req.runner_id
        name = f"jetson_bench_{(req.bundle_subdir or req.bundle_dir or req.bundle_hf_repo or 'bundle').rstrip('/').split('/')[-1]}"
        return self.jobs.submit("jetson_bench", name, [], params, gpu=False)

    def record_result(self, job: dict[str, Any], runner_name: str | None, result: dict[str, Any]) -> None:
        if result.get("schema") != "jetson-bench-v1":
            return
        s = summarize(result)
        params = job.get("params")
        params = json.loads(params) if isinstance(params, str) else (params or {})
        with self._db.session() as con:
            con.execute(
                "INSERT INTO jetson_bench (job_id, bundle_id, bundle_version, onnx_sha256, device, tensorrt, p95_ms,"
                " parity_max_abs, parity_observations, all_finite, runner_name, owner_email, created_at, result)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (job_id) DO NOTHING",
                (int(job["id"]), s["bundle_id"], s["bundle_version"], s["onnx_sha256"], s["device"], s["tensorrt"],
                 s["p95_ms"], s["parity_max_abs"], s["parity_observations"],
                 None if s["all_finite"] is None else int(bool(s["all_finite"])), runner_name,
                 params.get("owner_email"), _now(), json.dumps(result, ensure_ascii=False)))

    def records(self, bundle_id: str | None = None) -> list[JetsonBenchRecord]:
        sql, args = "SELECT * FROM jetson_bench", ()
        if bundle_id:
            sql, args = sql + " WHERE bundle_id=?", (bundle_id,)
        with self._db.session() as con:
            rows = [dict(r) for r in con.execute(sql + " ORDER BY created_at DESC, job_id DESC", args).fetchall()]
        out = []
        for r in rows:
            result = json.loads(r["result"] or "{}")
            t = result.get("timing") or {}
            budget = latency_budget(t.get("control_hz"), t.get("chunk_size"), t.get("exec_steps"))
            out.append(JetsonBenchRecord(
                job_id=r["job_id"], bundle_id=r["bundle_id"], bundle_version=r["bundle_version"],
                onnx_sha256=r["onnx_sha256"], device=r["device"], tensorrt=r["tensorrt"], p95_ms=r["p95_ms"],
                latency_budget_ms=budget.max_p95_ms, latency_basis=budget.note,
                passes_latency=r["p95_ms"] <= budget.max_p95_ms, parity_max_abs=r["parity_max_abs"],
                parity_observations=r["parity_observations"],
                all_finite=None if r["all_finite"] is None else bool(r["all_finite"]),
                runner_name=r["runner_name"], owner_email=r["owner_email"], created_at=r["created_at"],
                result=result))
        return out
