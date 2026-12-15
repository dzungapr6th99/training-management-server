"""Schema và cổng (port) cho quản lý thiết bị robot và gói VLA bundle qua HTTP (ADR-009).

`api` chỉ import module này và `src.api.deps`, không import `src.services.studio_devices`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field


class InvalidDeviceError(ValueError):
    """Đầu vào hoặc bundle không hợp lệ → HTTP 400."""


class DeviceConflictError(ValueError):
    """Trùng id thiết bị hoặc tên bundle → HTTP 409."""


class RemoteDeviceError(RuntimeError):
    """Robot agent từ chối hoặc không kết nối được (`status` là mã HTTP của agent, None nếu mất kết nối)."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class DeviceBody(BaseModel):
    id: str | None = None
    name: str | None = None
    url: str | None = None
    robot_id: str | None = None
    token: str | None = None  # robot agent VLA_MODEL_TOKEN; không bao giờ trả về qua API
    notes: str | None = None


class DeployBody(BaseModel):
    bundle: str
    display_name: str | None = None
    notes: str | None = None
    enable: bool = True
    force: bool = False
    reason: str | None = Field(default=None, max_length=2000)


class DeviceModelPatch(BaseModel):
    displayName: str | None = None  # noqa: N815
    notes: str | None = None
    isEnabled: bool | None = None  # noqa: N815


class DeviceCommand(BaseModel):
    profile_id: str  # model key "id@version"
    task: str


class DeviceManager(Protocol):
    def list_devices(self) -> list[dict[str, Any]]: ...
    def get_device(self, did: str) -> dict[str, Any] | None: ...
    def create_device(self, data: dict[str, Any]) -> str: ...
    def update_device(self, did: str, patch: dict[str, Any]) -> str | None: ...
    def delete_device(self, did: str) -> bool: ...
    def status(self, device: dict[str, Any]) -> dict[str, Any]: ...
    def call(self, device: dict[str, Any], method: str, path: str, body: Any = None, timeout: int = 30) -> Any: ...
    def deploy(
        self,
        device: dict[str, Any],
        bundle_name: str,
        display_name: str | None = None,
        notes: str | None = None,
        enable: bool = True,
        force: bool = False,
    ) -> Any: ...
    def list_bundles(self) -> list[dict[str, Any]]: ...
    def bundle_path(self, name: str) -> Path: ...
    def begin_bundle(self, name: str) -> tuple[Path, Path]: ...
    def finish_bundle(self, tmp: Path, dest: Path) -> str: ...
    def delete_bundle(self, name: str) -> bool: ...
