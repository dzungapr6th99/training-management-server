"""Job `live_session` (ADR-028): checkpoint đã duyệt chạy thử trên Jetson nối sim của một GPU runner.

Chỉ checkpoint của bài kệ hàng, có trên Hugging Face (runner tải ở commit đã ghim), và quyết định duyệt mới nhất là
Đồng ý hoặc Vượt cảnh báo: đúng bước "Lên robot thật". Runner nhận job phải có Isaac Sim và Jetson (`[live]` trong
config.toml); việc trên runner ở `scripts/live_session.py`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from src.models.auth import Identity
from src.models.live import LiveSessionInfo, LiveSessionRequest
from src.models.training import StudioConflictError, StudioInvalidError
from src.services.flow_jobs import EXEC_STEPS, SAFE
from src.services.studio_db import one

HF_PATH = re.compile(r"^hf:(?P<repo>[A-Za-z0-9][\w.-]*/[\w.-]+)@(?P<commit>[0-9a-f]{7,64})$")
SHELF_TASK = "shelfpicking_local_data"
FAMILIES = ("turbovla", "smolvla", "act")
APPROVED = ("approve", "override")
ACTIVE = ("queued", "running")


class LiveSessionService:
    """Hiện thực `LiveSessionManager`."""

    def __init__(self, jobs, repository, *, latest_decision: Callable[[str], Any], task_of: Callable[[Any], str | None],
                 runners=None, latest_bundle: Callable[[str], str | None] = lambda mid: None):
        """`latest_bundle(model_id)`: phiên bản bundle của lượt Jetson gần nhất (runner dùng lại nếu Jetson còn giữ)."""
        self.jobs, self.repository = jobs, repository
        self.latest_decision, self.task_of, self.runners = latest_decision, task_of, runners
        self.latest_bundle = latest_bundle

    def start(self, identity: Identity, req: LiveSessionRequest) -> int:
        detail = self.repository.get_model(req.model_id)
        if detail is None:
            raise LookupError(f"model '{req.model_id}' không tồn tại")
        m = detail.model
        if self.task_of(m) != SHELF_TASK:
            raise StudioInvalidError("Phiên chạy thử trực tiếp mới có cho bài gắp hàng trên kệ")
        family = (m.model_type or "").lower()
        if family not in FAMILIES:
            raise StudioInvalidError(f"Phiên chạy thử chưa hỗ trợ loại model {family or '?'}")
        ref = HF_PATH.match(m.path or "")
        if ref is None:
            raise StudioInvalidError("Checkpoint cần có trên Hugging Face (runner tải ở commit đã ghim)")
        dec = self.latest_decision(req.model_id)
        if dec is None or dec.decision not in APPROVED:
            raise StudioConflictError("Chỉ checkpoint đã Đồng ý (hoặc vượt cảnh báo) ở bước Duyệt mới chạy thử được")
        with self.jobs.paths.session() as con:
            busy = one(con, "SELECT id FROM job WHERE type='live_session' AND status IN ('queued','running') "
                            "AND params LIKE ?", (f'%"model_id": "{req.model_id}"%',))
        if busy:
            raise StudioConflictError(f"Checkpoint này đang có phiên chạy thử (job #{busy['id']})")
        params: dict[str, Any] = {
            "target": "runner", "owner_email": identity.email, "model_id": m.id, "model_type": family,
            "robot_id": m.robot_id, "hf_repo": ref["repo"], "hf_commit": ref["commit"],
            "step": m.id.rsplit("/", 1)[-1], "max_minutes": req.max_minutes, "requires_isaac_sim": True,
            "decision": dec.decision, "exec_steps": EXEC_STEPS,
            # cùng cách đặt id bundle như bước Jetson (flow_jobs.submit_gate2): runner tìm bundle đã deploy theo id này
            "agent_profile": SAFE.sub("-", getattr(m, "run_id", None) or m.id)[:100].strip("-"),
        }
        version = self.latest_bundle(m.id)
        if version:
            params["bundle_version"] = version
        if req.runner_id:
            params["runner_id"] = req.runner_id
        return self.jobs.submit("live_session", f"live_{m.id.replace('/', '_')}", [], params, gpu=True)

    def _job(self, job_id: int) -> dict[str, Any] | None:
        with self.jobs.paths.session() as con:
            row = one(con, "SELECT id, type, status, params, started FROM job WHERE id=?", (job_id,))
        if not row or row["type"] != "live_session":
            return None
        p = row["params"]
        row["params"] = json.loads(p) if isinstance(p, str) else (p or {})
        return row

    def info(self, job_id: int) -> LiveSessionInfo | None:
        row = self._job(job_id)
        if row is None:
            return None
        p = row["params"]
        return LiveSessionInfo(job_id=job_id, model_id=p.get("model_id"), job_status=row["status"], connected=False,
                               runner_name=p.get("assigned_runner_name"), started=row.get("started"),
                               max_minutes=p.get("max_minutes"))

    def stop(self, job_id: int) -> None:
        if self._job(job_id) is None:
            raise LookupError(f"không có phiên #{job_id}")
        self.jobs.cancel(job_id)

    def runner_owns(self, job_id: int, token: str) -> bool:
        row = self._job(job_id)
        if row is None or row["status"] not in ACTIVE or self.runners is None:
            return False
        try:
            runner = self.runners.authenticate(token)
        except Exception:
            return False
        return row["params"].get("assigned_runner_id") == runner["id"]
