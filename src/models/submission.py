"""Gói sàng lọc: kỹ sư chạy sàng lọc trên máy mình (instance `local`), xuất gói, nộp lên lab server (spec 005, US6).

Luật (spec 005 FR-009..FR-012; PRD FR7):
- Gói gồm checkpoint (chỉ `.json` / `.safetensors`, mỗi file kèm sha256) và kết quả sàng lọc của máy kỹ sư.
- Lab kiểm sha256 của từng file checkpoint; sai hoặc thiếu file thì từ chối cả gói.
- Kết quả của máy kỹ sư chỉ để tham khảo: lưu ở `submissions/<id>/`, KHÔNG vào `results/`, nên không bao giờ được tính
  là cổng 1 / FR3 / cổng 2 của lab. Duyệt vẫn cần cổng 2 do lab chạy.
- Nộp không duyệt, không deploy, không gửi lệnh tới robot (NFR1).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

PACKAGE_SCHEMA = "screening-package-v1"


class CheckpointFile(BaseModel):
    name: str
    size: int
    sha256: str


class PackageSource(BaseModel):
    instance_role: str = Field(description="lab / local: máy đã chạy sàng lọc")
    device_label: str | None = Field(default=None, description="Jetson của máy đó, nếu có")
    code_version: str | None = Field(default=None, description="git commit của backend lúc xuất gói")


class PackageScreening(BaseModel):
    """Kết quả sàng lọc như máy kỹ sư báo; lab không tính lại, chỉ hiển thị."""

    gate1: dict[str, Any] | None = None
    sim: list[dict[str, Any]] = Field(default_factory=list, description="Dòng eval_run của model (test sim)")
    fr3: list[dict[str, Any]] = Field(default_factory=list, description="Tóm tắt báo cáo FR3")
    gate2: list[dict[str, Any]] = Field(default_factory=list, description="Lượt kiểm tra trên thiết bị nếu máy đó có Jetson")


class PackageManifest(BaseModel):
    schema_: Literal["screening-package-v1"] = Field(alias="schema")
    model_id: str
    run_id: str
    step: str
    model_type: str | None = None
    dataset_id: str | None = None
    robot_id: str | None = None
    created_at: str
    source: PackageSource
    checkpoint: list[CheckpointFile]
    checkpoint_sha256: str = Field(description="sha256 của danh sách 'tên sha256' đã sắp xếp")
    screening: PackageScreening = Field(default_factory=PackageScreening)

    model_config = {"populate_by_name": True}


class Submission(BaseModel):
    """Một gói đã nhận ở lab."""

    id: str
    received_at: str
    submitted_by: str | None = Field(default=None, description="Email khi đăng nhập thật; null ở chế độ dev")
    note: str | None = None
    model_id: str
    checkpoint_sha256: str
    placement: Literal["new", "existing"] = Field(
        description="new: checkpoint mới chép vào outputs/; existing: lab đã có đúng checkpoint này"
    )
    dataset_id: str | None = None
    dataset_on_lab: bool = Field(description="Lab có dataset của model không (kiểm tra tĩnh cần)")
    source: PackageSource
    n_sim: int
    n_fr3: int
    n_gate2: int


class SubmissionDetail(Submission):
    screening: PackageScreening


class SubmissionService(Protocol):
    """Lỗi: `StudioInvalidError` 400 (gói sai, máy không phải lab), `StudioConflictError` 409 (trùng tên run khác
    nội dung), `StudioUnavailableError` 503, `LookupError` 404."""

    max_bytes: int

    def export_package(self, model_id: str) -> tuple[str, str]: ...  # (đường dẫn file zip tạm, tên file tải về)
    def import_package(self, zip_path: str, *, submitted_by: str | None, note: str | None,
                       before_place: Callable[[str], None] | None = None) -> Submission: ...
    def list_submissions(self, model_id: str | None = None) -> list[Submission]: ...
    def get_submission(self, submission_id: str) -> SubmissionDetail | None: ...
    def incoming_path(self) -> str: ...  # file tạm để route ghi body vào
