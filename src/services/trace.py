"""Mã request và người gọi của request đang chạy (spec 006), để dịch vụ (vd. hàng chờ job) gắn vào thứ nó tạo ra mà không
phải truyền qua mọi hàm. `main.py` đặt ở middleware; ngoài request (worker job, test) thì là None."""

from __future__ import annotations

import re
import uuid
from contextvars import ContextVar

REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,64}$")

request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
actor: ContextVar[str | None] = ContextVar("actor", default=None)
# Lý do từ chối / ghi chú mà route muốn có trong dòng nhật ký của request này.
note: ContextVar[dict | None] = ContextVar("audit_note", default=None)


def new_request_id(incoming: str | None = None) -> str:
    """Dùng mã của client / proxy nếu hợp lệ (để nối với log phía trước), không thì tạo mới."""
    if incoming and REQUEST_ID_RE.match(incoming):
        return incoming
    return uuid.uuid4().hex[:16]


def add_note(**kv) -> None:
    """Sửa tại chỗ dict mà middleware đã đặt: route sync chạy trong threadpool với bản sao context, nên `set` ở đó không
    về tới middleware, còn sửa dict dùng chung thì về."""
    cur = note.get()
    if cur is None:
        note.set(dict(kv))
    else:
        cur.update(kv)


def current() -> dict[str, str | None]:
    return {"request_id": request_id.get(), "actor": actor.get()}
