"""Danh sách "Việc cần bạn" ở màn đầu sau đăng nhập.

Luật (nhóm chốt 2026-12-10):
- Chỉ việc của người gọi: job có chủ là họ (spec 006), runner họ sở hữu (ADR-020); checkpoint chờ duyệt thì theo quyền
  duyệt của nhóm (spec 010). Chế độ dev (không đăng nhập): mọi job.
- Thứ tự: job lỗi → chờ bạn duyệt → checkpoint dừng ở một bước → runner của bạn đang tắt → đang chạy; cùng loại thì mới
  nhất trước.
- "Chờ bạn duyệt" chỉ khi checkpoint đã qua đủ các bước kiểm tra (đang ở cột Duyệt của pipeline). Checkpoint chưa duyệt
  còn dừng ở bước trước thì gom một dòng mỗi bước ("N checkpoint dừng ở Jetson"), mở đúng cột đó ở /workflow.
- Chỉ việc còn cần làm: job đã xong không vào danh sách (xem ở Hàng chờ). Không giới hạn theo ngày.
- Job lỗi bấm "Bỏ qua" được: ẩn khỏi màn đầu, job vẫn ở Hàng chờ. Trạng thái bỏ qua lưu trên server theo tài khoản (cùng
  chỗ với quyền sở hữu).
"""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, Field

from src.models.auth import Identity

InboxKind = Literal["job_failed", "review", "stuck", "runner_offline", "running"]
InboxState = Literal["seen", "dismissed"]


class InboxItem(BaseModel):
    key: str = Field(description="Mã ổn định để đánh dấu, vd. job:12, model:run_a/ckpt-3, runner:abc")
    kind: InboxKind
    title: str
    meta: str = Field(description="Dòng phụ: loại việc, trạng thái, thời gian")
    href: str = Field(description="Trang mở khi bấm")
    action: str = Field(description="Chữ trên nút")
    at: str | None = Field(default=None, description="Mốc thời gian để sắp xếp (ISO)")
    dismissible: bool = False


class Inbox(BaseModel):
    items: list[InboxItem]
    total: int = Field(description="Tổng số việc, kể cả phần không hiện vì giới hạn")


class InboxStateRequest(BaseModel):
    key: str = Field(min_length=3, max_length=300)
    state: InboxState


class InboxReader(Protocol):
    def inbox(self, identity: Identity, limit: int = 5) -> Inbox: ...
    def mark(self, identity: Identity, req: InboxStateRequest) -> None: ...
