"""Phiên chạy thử trực tiếp (ADR-028): checkpoint đã duyệt chạy trên Jetson nối sim của GPU runner, xem qua backend.

Chỉ chứa schema và Protocol (ADR-009): `api` nói chuyện với dịch vụ qua đây.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol

from pydantic import BaseModel, Field

from src.models.auth import Identity

# Đường API của phiên sim (shelf_task_session.py) được chuyển tiếp; đổi executor không nằm đây: phiên chỉ chạy đúng
# checkpoint đã duyệt.
LIVE_GET = ("state", "catalog", "events")
LIVE_POST = ("plan", "orders", "scene", "demo", "cancel")
CAMERAS = ("front", "wrist")


class LiveSessionRequest(BaseModel):
    model_id: str = Field(min_length=1, description="checkpoint đã Đồng ý (hoặc vượt cảnh báo) ở bước Duyệt")
    max_minutes: int = Field(default=20, ge=5, le=60, description="phiên tự dừng sau chừng này phút")
    runner_id: str | None = Field(default=None, description="chỉ định runner; bỏ trống = runner nào có Isaac + Jetson")


class LiveSessionStarted(BaseModel):
    job_id: int


class LiveSessionInfo(BaseModel):
    job_id: int
    model_id: str | None = None
    job_status: str = Field(description="queued / running / succeeded / failed / cancelled")
    connected: bool = Field(description="runner đang giữ kết nối và phiên sim đã sẵn sàng")
    phase: str | None = Field(default=None, description="bước đang làm khi chưa sẵn sàng, đọc từ log job")
    runner_name: str | None = None
    started: str | None = None
    max_minutes: int | None = None
    cameras: list[str] = Field(default_factory=list, description="camera đã có ảnh")


class LiveSessionManager(Protocol):
    def start(self, identity: Identity, req: LiveSessionRequest) -> int: ...

    def info(self, job_id: int) -> LiveSessionInfo | None:
        """Thông tin job; `connected`, `phase`, `cameras` do route điền từ `LiveTunnel`."""
        ...

    def stop(self, job_id: int) -> None: ...

    def runner_owns(self, job_id: int, token: str) -> bool:
        """Token runner hợp lệ và runner đó đang giữ job `live_session` này."""
        ...


class LiveTunnel(Protocol):
    def connected(self, job_id: int) -> bool: ...

    def phase(self, job_id: int) -> str | None: ...

    def cameras(self, job_id: int) -> list[str]: ...

    async def attach(self, job_id: int, websocket: Any) -> None:
        """Giữ kết nối của runner tới khi đóng; nhận ảnh camera và kết quả các yêu cầu."""
        ...

    async def request(self, job_id: int, method: str, name: str, query: str, body: Any) -> tuple[int, Any]:
        """Gửi một yêu cầu tới API của phiên qua runner; (mã HTTP, nội dung JSON)."""
        ...

    async def stop(self, job_id: int) -> None: ...

    def latest(self, job_id: int, camera: str) -> bytes | None: ...

    def frames(self, job_id: int, camera: str) -> AsyncIterator[bytes]: ...
