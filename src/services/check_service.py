"""Lần kiểm từ cổng vào: Kiểm tra tĩnh (ngay lúc bấm) → job test sim (dừng sớm theo quy trình kiểm tra) → job kiểm tra trên thiết bị → kết luận.

Lần kiểm là một file JSON ở `results/checks/<id>.json`. Mỗi lần đọc (`get`) và mỗi khi một job xong (`on_job_event`, nối
vào `StudioJobs.on_event`) thì `_advance` tính lại kết luận từ file kết quả và gửi job kế tiếp nếu tới lượt. `_advance`
chạy lại bao nhiêu lần cũng được: job đã gửi thì có id trong file, không gửi lần hai. Kết luận cuối (khác "running") được
ghi lại trong file để không đổi nữa.
"""
from __future__ import annotations

import json
import secrets
import threading
import time
from pathlib import Path

from src.models.check_flow import BUILTIN_TEST_FLOWS, TestFlow, Verdict
from src.models.checks import CheckRequest, CheckRun, CheckSummary, SimSeed
from src.models.flow import Gate2JobRequest, SimTestJobRequest
from src.models.review import Gate1Check
from src.models.training import StudioConflictError, StudioInvalidError
from src.services.deploy_build_check import needs_run as build_needs_run
from src.services.flow_jobs import SHOP_ITEMS
from src.services.pipeline_service import gate1_status
from src.services.studio_db import StudioPaths, one
from src.services.verdict import Gate2Evidence, judge

ACTIVE = ("queued", "running")
ID_CHARS = set("0123456789abcdef-chk")


def _gate1_outcome(checks: list[Gate1Check]) -> str:
    """Như thanh tiến trình: dữ liệu hỏng / kiểm hỏng = fail; cảnh báo hoặc kiểm chưa nối (skip) = warn."""
    s = gate1_status(checks)
    return {"pass": "pass", "warn": "warn", "incomplete": "warn"}.get(s, "fail")


class CheckJobs:
    """Hiện thực `CheckService`."""

    def __init__(self, paths: StudioPaths, flow, gate1, gate2_results):
        self.paths, self.flow, self.gate1, self.gate2_results = paths, flow, gate1, gate2_results
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ file
    def _dir(self) -> Path:
        d = self.paths.results / "checks"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _path(self, check_id: str) -> Path:
        if not (check_id.startswith("chk-") and len(check_id) <= 40 and set(check_id) <= ID_CHARS):
            raise LookupError(f"lần kiểm '{check_id}' không tồn tại")
        return self._dir() / f"{check_id}.json"

    def _load(self, check_id: str) -> dict:
        p = self._path(check_id)
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise LookupError(f"lần kiểm '{check_id}' không tồn tại") from None

    def _save(self, rec: dict) -> None:
        p = self._path(rec["id"])
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(p)

    def _job(self, job_id: int | None) -> dict | None:
        if job_id is None:
            return None
        with self.paths.session() as con:
            return one(con, "SELECT id, status, params FROM job WHERE id=?", (job_id,))

    # ------------------------------------------------------------------ API
    def test_flows(self) -> list[TestFlow]:
        return [self._local(r) for r in BUILTIN_TEST_FLOWS.values()]

    def _local(self, tf: TestFlow) -> TestFlow:
        """Seed của test sim là bộ test của máy này (bộ công khai 100000, lab đặt riêng: ADR-015)."""
        return tf.model_copy(update={"sim": tf.sim.model_copy(update={"seed_start": self.flow.test_seed})})

    def create(self, req: CheckRequest, test_flow: TestFlow | None = None) -> CheckRun:
        """`test_flow`: quy trình riêng của nơi gọi trong backend (vd Pipeline ở màn Đánh giá); mặc định lấy theo
        `req.test_flow_id` trong danh sách quy trình dựng sẵn."""
        base = test_flow or BUILTIN_TEST_FLOWS.get(req.test_flow_id)
        if base is None:
            raise StudioInvalidError(f"không có quy trình kiểm tra '{req.test_flow_id}'")
        result = self.gate1.check(req.model_id)
        if result is None:
            raise LookupError(f"model '{req.model_id}' không tồn tại")
        rec = {
            "id": f"chk-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}",
            "model_id": req.model_id, "task_id": req.task_id, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "test_flow": self._local(base).model_dump(),
            "gate1": _gate1_outcome(result.checks), "gate1_checks": [c.model_dump() for c in result.checks],
            "build_job_id": None, "simtest_job_id": None, "sim_note": None, "gate2_job_id": None, "gate2_note": None,
            "final": None,
        }
        # Kiểm tra tĩnh chưa có kết quả so bản nén cho checkpoint này: chạy job CPU đó trước (~20 giây), kiểm tra tĩnh chờ nó.
        # Không chạy được (máy thiếu môi trường train...) thì kiểm tra tĩnh giữ "chưa kiểm" và đi tiếp như cũ.
        if rec["gate1"] != "fail" and any(build_needs_run(c) for c in result.checks):
            try:
                rec["build_job_id"] = self.flow.submit_deploy_build(req.model_id).id
                rec["gate1"] = None
            except (StudioInvalidError, StudioConflictError, LookupError) as exc:
                rec["gate1_note"] = f"Không chạy được kiểm bản nén: {exc}"
        with self._lock:
            self._save(rec)
            return self._advance(rec)

    def model_ids(self) -> set[str]:
        """Checkpoint đã có lần kiểm (chỉ đọc file)."""
        out: set[str] = set()
        try:
            files = list(self._dir().glob("chk-*.json"))
        except OSError:
            return out
        for f in files:
            try:
                mid = json.loads(f.read_text(encoding="utf-8")).get("model_id")
            except (OSError, ValueError):
                continue
            if mid:
                out.add(mid)
        return out

    def latest(self, model_id: str) -> CheckRun | None:
        """Lần kiểm mới nhất của checkpoint, chỉ đọc (không gửi job): bằng chứng duyệt của tác vụ ORCA."""
        try:
            files = sorted(self._dir().glob("chk-*.json"), reverse=True)
        except OSError:
            return None
        for f in files:
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if rec.get("model_id") == model_id:
                try:
                    return self._view(rec)
                except (KeyError, ValueError):
                    return None
        return None

    def get(self, check_id: str) -> CheckRun:
        with self._lock:
            return self._advance(self._load(check_id))

    def list(self, limit: int = 20) -> list[CheckSummary]:
        try:
            files = sorted(self._dir().glob("chk-*.json"), reverse=True)[:limit]
        except OSError:
            return []
        out = []
        for f in files:
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
                v = self._view(rec).verdict
            except (OSError, ValueError, KeyError):
                continue
            out.append(CheckSummary(id=rec["id"], model_id=rec["model_id"], task_id=rec["task_id"],
                                    created=rec["created"], test_flow_name=rec["test_flow"]["name"],
                                    status=v.status, headline=v.headline))
        return out

    def on_job_event(self, job: dict, event: str, detail: dict | None = None) -> None:
        """Nối vào `StudioJobs.on_event`: job của một lần kiểm xong thì đi tiếp ngay, không đợi ai mở trang."""
        if event != "finished":
            return
        try:
            files = list(self._dir().glob("chk-*.json"))
        except OSError:
            return
        for f in files:
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            ids = (rec.get("build_job_id"), rec.get("simtest_job_id"), rec.get("gate2_job_id"))
            if rec.get("final") is None and job.get("id") in ids:
                with self._lock:
                    self._advance(rec)

    # ------------------------------------------------------------------ tính và đi tiếp
    def _sim(self, rec: dict, tf: TestFlow) -> tuple[list[dict] | None, bool]:
        """(bản ghi từng seed, sim đã dừng chưa). None: sim chưa bắt đầu."""
        if rec.get("sim_note"):
            return [], True
        job = self._job(rec.get("simtest_job_id"))
        if job is None:
            return None, False
        tag = (json.loads(job["params"] or "{}") or {}).get("tag", "")
        f = self.paths.logs / f"eval_{tag}.episodes.jsonl"
        records = []
        if tag and f.is_file():
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue  # dòng bị cắt khi sim chết
        if job["status"] == "queued" and not records:
            return None, False
        return records, job["status"] not in ACTIVE

    def _gate2(self, rec: dict) -> Gate2Evidence | None:
        if rec.get("gate2_note"):
            return Gate2Evidence("unavailable")
        job = self._job(rec.get("gate2_job_id"))
        if job is None:
            return None
        if job["status"] in ACTIVE:
            return Gate2Evidence("running")
        run_name = (json.loads(job["params"] or "{}") or {}).get("run")
        run = next((r for r in self.gate2_results.list_runs(rec["model_id"]) if r.run_id == run_name), None)
        if run is None:
            rec["gate2_note"] = f"job kiểm tra trên thiết bị #{job['id']} kết thúc ({job['status']}) mà không có kết quả: xem log job"
            return Gate2Evidence("unavailable")
        # ADR-026: ngưỡng theo bundle khi bản ghi có thông số; độ trễ cả vòng (react_ms) khi có, không thì riêng model
        budget = run.latency_budget_ms if getattr(run, "latency_kind", "legacy") != "legacy" else None
        react = getattr(run, "react_ms_p95", None)
        p95 = react if react is not None else run.infer_ms_p95
        return Gate2Evidence("done", n=run.n, k=run.k, p95_ms=p95, max_p95_ms=budget)

    def _judge(self, rec: dict) -> Verdict:
        tf = TestFlow(**rec["test_flow"])
        records, finished = self._sim(rec, tf) if rec["gate1"] not in ("fail", None) else (None, False)
        v = judge(tf, rec["gate1"], records, finished, self._gate2(rec))
        for note in (rec.get("gate1_note"), rec.get("sim_note"), rec.get("gate2_note")):
            if note:
                v.reasons.append(note)
        return v

    def _route(self, rec: dict) -> dict:
        if rec["task_id"] == "dual_orca_shop":  # một model dùng chung cho mọi món, qua coordinator
            return {"routes": {item: rec["model_id"] for item in SHOP_ITEMS}}
        return {"model_id": rec["model_id"]}

    def _gate1_ready(self, rec: dict) -> bool:
        """Kiểm tra tĩnh đã có kết quả. Đang chờ job so bản nén thì chạy lại kiểm tra tĩnh khi job xong."""
        if rec["gate1"] is not None:
            return True
        job = self._job(rec.get("build_job_id"))
        if job is not None and job["status"] in ACTIVE:
            return False
        result = self.gate1.check(rec["model_id"])
        if result is None:  # model bị xóa giữa chừng: kiểm tra tĩnh không có gì để đạt
            rec["gate1"], rec["gate1_note"] = "fail", "Model không còn trong chỉ mục"
            return True
        rec["gate1"], rec["gate1_checks"] = _gate1_outcome(result.checks), [c.model_dump() for c in result.checks]
        return True

    def _advance(self, rec: dict) -> CheckRun:
        if rec.get("final") is None and not self._gate1_ready(rec):
            self._save(rec)
            return self._view(rec)
        if rec.get("final") is None:
            tf = TestFlow(**rec["test_flow"])
            if rec["gate1"] != "fail" and rec.get("simtest_job_id") is None and not rec.get("sim_note"):
                try:
                    out = self.flow.submit_simtest(SimTestJobRequest(
                        task_id=rec["task_id"], episodes=tf.sim.episodes, label=rec["id"],
                        max_fails=tf.sim.max_fails if tf.sim.early_stop else None,
                        temporal_ensemble=tf.sim.temporal_ensemble, **self._route(rec)))
                    rec["simtest_job_id"] = out.id
                except (StudioInvalidError, StudioConflictError, LookupError, ValueError) as exc:
                    rec["sim_note"] = f"Không chạy được test sim: {exc}"
            v = self._judge(rec)
            sim_step = next(s for s in v.steps if s.key == "sim")
            if (v.status == "running" and sim_step.status == "pass" and tf.gate2.required
                    and rec.get("gate2_job_id") is None and not rec.get("gate2_note")):
                try:
                    out = self.flow.submit_gate2(Gate2JobRequest(
                        task_id=rec["task_id"], episodes=tf.gate2.episodes, label=rec["id"], **self._route(rec)))
                    rec["gate2_job_id"] = out.id
                except (StudioInvalidError, StudioConflictError, LookupError, ValueError) as exc:
                    rec["gate2_note"] = f"Không chạy được kiểm tra trên thiết bị: {exc}"
                v = self._judge(rec)
            if v.status != "running":
                rec["final"] = v.model_dump()
            self._save(rec)
        return self._view(rec)

    def _view(self, rec: dict) -> CheckRun:
        """Lần kiểm như màn hình cần, không gửi job (dùng cho `list`)."""
        tf = TestFlow(**rec["test_flow"])
        v = Verdict(**rec["final"]) if rec.get("final") else self._judge(rec)
        records = (self._sim(rec, tf)[0] if rec["gate1"] not in ("fail", None) else None) or []
        seeds = range(tf.sim.seed_start, tf.sim.seed_start + tf.sim.episodes)
        by_seed = {r["seed"]: r for r in records if r.get("seed") in seeds}
        return CheckRun(
            id=rec["id"], model_id=rec["model_id"], task_id=rec["task_id"], created=rec["created"], test_flow=tf,
            gate1_checks=[Gate1Check(**c) for c in rec.get("gate1_checks", [])],
            build_job_id=rec.get("build_job_id"),
            simtest_job_id=rec.get("simtest_job_id"), gate2_job_id=rec.get("gate2_job_id"),
            gate2_note=rec.get("gate2_note"),
            sim_seeds=[SimSeed(seed=s, success=bool(r.get("success")), item=r.get("item")) for s, r in sorted(by_seed.items())],
            verdict=v,
        )
