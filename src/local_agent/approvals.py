"""Owner-bound, expiring screening approvals stored with the bounded configuration."""

from time import time
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from src.config import get_settings
from src.local_agent import memory
from src.models.auth import demo_disabled_reason
from src.models.shelf_local import ShelfLocalScreeningRequest

_TTL = 1800


def propose(session_id, href, *, owner=None, limit=3):
    if not isinstance(href, str) or not href.startswith("/validate/noise-dev?"):
        return None
    query = parse_qs(urlsplit(href).query)
    if not all(k in query for k in ("model", "version", "trials")):
        return None
    body = ShelfLocalScreeningRequest(
        model_id=query["model"][0], version=query["version"][0],
        suites=query.get("suites", [""])[0].split(",") if query.get("suites") else [],
        trials_per_suite=int(query["trials"][0]), threshold=float(query.get("thr", ["0.8"])[0]),
    )
    with memory.scope(owner or memory.current(session_id)["owner"], limit=limit), memory.LOCK:
        row = next((r for r in memory.items(session_id) if r["kind"] == "screening_form"
                    and r.get("config", {}).get("model_id") == body.model_id
                    and r.get("config", {}).get("version") == body.version), None)
        row = row or {"id": uuid4().hex, "kind": "screening_form", "subject": {"model_id": body.model_id}}
        token = uuid4().hex
        row.update(config=body.model_dump(), approval={"token": token, "created": time(), "state": "pending",
                                                     "body": body.model_dump()})
        memory.put(session_id, row)
    return {"tool": "local_screening", "args": body.model_dump(), "proposal_id": token,
            "navigation": {"href": href, "requires_approval": True}}


def resume(session_id, decision, service, *, owner=None, limit=3):
    """Approval queues its exact snapshot; switching chat/pages does not grant approval."""
    action, sep, token = decision.partition(":")
    if not sep or action not in {"approve", "reject"}:
        return None
    with memory.scope(owner or memory.current(session_id)["owner"], limit=limit):
        with memory.LOCK:
            row = next((r for r in memory.items(session_id) if (r.get("approval") or {}).get("token") == token), None)
            if row is None or time() - row["approval"]["created"] > _TTL:
                return {"response": "Đề xuất đã đổi, hết hạn hoặc cấu hình không còn trong bộ nhớ gần đây. Hãy yêu cầu chuẩn bị lại.", "state": "expired"}
            approval = row["approval"]
            if approval["state"] != "pending":
                return {"response": "Đề xuất này đã được xử lý; không gửi job thêm lần nữa.", "state": approval["state"]}
            # Cùng luật với POST /shelf-local/screening (`forbid_in_demo`): duyệt qua chat không mở được job GPU trên demo.
            blocked = demo_disabled_reason(get_settings().demo_mode) if action == "approve" else None
            approval["state"] = "rejected" if action == "reject" else "blocked" if blocked else "submitting"
            memory.put(session_id, row)
            if action == "reject":
                return {"response": "Đã từ chối chạy job. Trang hiện tại được giữ nguyên.", "state": "rejected"}
            if blocked:
                return {"response": f"{blocked}: không gửi job screening.", "state": "blocked"}
        try:
            submitted = service.submit_screening(ShelfLocalScreeningRequest.model_validate(approval["body"]))
        except Exception:
            with memory.LOCK:
                current = memory.get(session_id, row["id"])
                if current and (current.get("approval") or {}).get("token") == token:
                    current["approval"]["state"] = "pending"
                    memory.put(session_id, current)
            raise
        with memory.LOCK:
            current = memory.get(session_id, row["id"])
            if current and (current.get("approval") or {}).get("token") == token:
                current["approval"]["state"] = "submitted"
                memory.put(session_id, current)
        job_id = getattr(submitted, "job_id", None) or getattr(submitted, "id", None)
        return {"response": f"Đã gửi job screening #{job_id}. Bạn có thể tiếp tục ở trang hiện tại.",
                "state": "submitted", "job_id": job_id}
