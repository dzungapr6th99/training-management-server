"""Thiết kế robot: khớp theo URDF, theo USD mà sim nạp, và giới hạn ghi đè lúc chạy sim (`embodiment.yaml` sim_overrides).

Chỉ khai báo kiểu và cổng; đọc file ở `src/services/robot_design.py`. Không import gì trong `src` (ADR-009).
Đơn vị trả về luôn là SI theo radian: rad, rad/s, N·m, N·m/rad, N·m·s/rad (USD lưu góc theo độ, service đã đổi).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field


class UrdfJoint(BaseModel):
    lower: float | None = None
    upper: float | None = None
    effort: float | None = Field(default=None, description="Lực / mô-men tối đa (N·m hoặc N)")
    velocity: float | None = Field(default=None, description="Vận tốc tối đa (rad/s hoặc m/s)")


class UsdJoint(BaseModel):
    lower: float | None = None
    upper: float | None = None
    max_force: float | None = None
    max_velocity: float | None = None
    stiffness: float | None = Field(default=None, description="Độ cứng drive (N·m/rad); URDF không có trường này")
    damping: float | None = Field(default=None, description="Giảm chấn drive (N·m·s/rad); URDF không có trường này")


class RobotJointRow(BaseModel):
    name: str
    type: str
    urdf: UrdfJoint
    usd: UsdJoint | None = Field(default=None, description="None nếu không đọc được USD hoặc USD không có khớp này")
    override_lower: float | None = Field(default=None, description="Giới hạn sim lúc chạy (sim_overrides), nếu có")
    override_upper: float | None = None
    differences: list[str] = Field(default_factory=list, description="Chỗ lệch giữa URDF, USD và ghi đè (backend so)")


class RobotDesign(BaseModel):
    robot_id: str
    urdf: str | None = Field(default=None, description="Đường dẫn URDF trong thư mục robot (cho trình xem 3D)")
    usd: str | None = None
    usd_layers: list[str] = Field(default_factory=list, description="Các lớp .usda đã đọc, mạnh trước yếu sau")
    notes: list[str] = Field(default_factory=list, description="Giới hạn của cách đọc / file không đọc được")
    movable: int = Field(default=0, description="Số khớp chuyển động được (revolute / prismatic)")
    joints: list[RobotJointRow] = Field(default_factory=list)


class RobotDesignReader(Protocol):
    def design(self, robot_id: str) -> RobotDesign | None: ...

    def asset(self, robot_id: str, path: str) -> Path | None: ...

    def image(self, robot_id: str) -> tuple[Path, str] | None: ...

    def save_snapshot(self, robot_id: str, data: bytes) -> None: ...
