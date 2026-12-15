"""Màn đầu sau đăng nhập: "Việc cần bạn" (luật ở `src/models/inbox.py`).

- `GET /api/inbox?limit=5`: việc của người gọi, theo thứ tự cần xử lý, kèm tổng số.
- `POST /api/inbox/state`: bỏ qua một job lỗi (job vẫn ở Hàng chờ).

Chỉ import `src.models` (ADR-009).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response

from src.api.deps import get_identity, get_inbox
from src.api.training_routes import _studio_errors
from src.models.auth import Identity
from src.models.inbox import Inbox, InboxReader, InboxStateRequest

router = APIRouter(tags=["inbox"])


@router.get("/inbox", response_model=Inbox)
def inbox(limit: int = Query(default=5, ge=1, le=50), svc: InboxReader = Depends(get_inbox),
          identity: Identity = Depends(get_identity)) -> Inbox:
    """Việc cần người gọi xử lý: job lỗi, chờ duyệt, runner tắt, job đang chạy. Job đã xong không vào danh sách."""
    with _studio_errors():
        return svc.inbox(identity, limit)


@router.post("/inbox/state", status_code=204)
def inbox_state(body: InboxStateRequest, svc: InboxReader = Depends(get_inbox),
                identity: Identity = Depends(get_identity)) -> Response:
    """Bỏ qua một job lỗi (`dismissed`): ẩn khỏi màn đầu, job vẫn ở Hàng chờ."""
    svc.mark(identity, body)
    return Response(status_code=204)
