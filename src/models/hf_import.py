"""Nhập robot, kịch bản, dataset, checkpoint từ một kho Hugging Face, ghim commit, kiểm khớp trước khi tải (spec 011, ADR-024).

Mỗi lần nhập là kho + commit SHA (nhánh được đổi ngay thành commit). Kiểm theo loại:

- robot: đủ file (embodiment.yaml, URDF, USD), so với robot cùng embodiment id đang có (trùng version thì chặn).
- dataset: K1 khớp robot của tác vụ (tên và thứ tự khớp, fps, camera), K3 dải seed so với kịch bản của tác vụ.
- kịch bản: K2 robot, K4 phiên bản mô phỏng, K3 dải seed so với dataset của tác vụ, đủ file scenes. Kho không có
  manifest.json mà có cases/*.json (shop2-fr2-cases/1) là bộ case FR2 của tác vụ shop2: nhập vào eval/ của lab.
- checkpoint: đủ file (config.json, model.safetensors), loại model, số chiều và camera so với robot của tác vụ. Liên
  kết là tác vụ như dataset và kịch bản; dataset huấn luyện là tùy chọn (thường train ở máy khác), có trên lab thì gắn
  để tách kết quả trong / ngoài phạm vi train. Checkpoint GR00T gốc (processor_config.json, statistics.json, các phần
  model-*.safetensors) đặt thành outputs/<run>/checkpoint-<step>; bundle ONNX kèm theo (bundle/*.zip) vào bundles/.

Mỗi phép kiểm ra `pass` (khớp), `warn` (vẫn nhập được, ghi hệ quả), `fail` (chặn) hoặc `none` (chưa kiểm được).

Quy định dữ liệu: kho ngoài tổ chức `TRUSTED_ORG` chỉ nhập được khi người nhập xác nhận có quyền sử dụng dữ liệu và đồng
ý chia sẻ cho GraspTransfer (`data_consent`); lời xác nhận lưu cùng bản ghi nhập.
"""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, PrivateAttr

ImportKind = Literal["robot", "scenario", "dataset", "checkpoint"]
CheckResult = Literal["pass", "warn", "fail", "none"]
REPO_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"
REVISION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$"
COMMIT_PATTERN = r"^[0-9a-f]{40}$"
TRUSTED_ORG = "aia-k5-t005-grasp-transfer"
CONSENT_TEXT = "Tôi xác nhận mình có quyền sử dụng dữ liệu này và đồng ý chia sẻ cho GraspTransfer."


def needs_data_consent(repo: str) -> bool:
    """Kho ngoài tổ chức của dự án: người nhập phải xác nhận quyền dữ liệu."""
    return not repo.lower().startswith(f"{TRUSTED_ORG}/")


class ImportCheck(BaseModel):
    key: str | None = Field(default=None, description="K1–K4 khi là phép kiểm liên kết của spec 011, None với kiểm file")
    title: str
    result: CheckResult
    detail: str
    fix: str | None = Field(default=None, description="Cách sửa, cho phép chặn")
    short: str | None = Field(default=None, description="Cụm ngắn cho khung kết luận \"Chưa nhập được\" (chỉ phép chặn)")


class ImportInspectRequest(BaseModel):
    kind: ImportKind
    repo: str = Field(pattern=REPO_PATTERN, description="tổ-chức/tên-kho trên Hugging Face")
    revision: str = Field(default="main", pattern=REVISION_PATTERN, description="Nhánh, tag hoặc commit")
    task_id: str | None = Field(default=None, max_length=64,
                                description="Tác vụ người nhập chọn khi kho thiếu khóa liên kết (dataset, kịch bản)")


class ImportPreview(BaseModel):
    kind: ImportKind
    repo: str
    revision: str
    commit: str = Field(description="Commit SHA đầy đủ mà lần nhập sẽ dùng")
    local_id: str = Field(description="Id sẽ có trong app: robot id, dataset id, hoặc <version>/<split> của kịch bản")
    title: str = Field(description="Tên ngắn hiện ở đầu xem trước")
    summary: str = Field(description="Một dòng: số khớp, số episode, số cảnh…")
    task_id: str | None = None
    task_name: str | None = None
    dataset_id: str | None = Field(default=None, description="Dataset huấn luyện có trên lab, đọc từ train_config.json "
                                                           "(checkpoint; tùy chọn)")
    robot_id: str | None = None
    embodiment: str | None = Field(default=None, description="<id>@<version> của robot liên kết")
    linked_from: Literal["metadata", "chosen", "none"] = Field(
        default="none", description="Tác vụ đọc từ metadata của kho, do người nhập chọn, hay chưa có")
    missing_link: str | None = Field(default=None, description="Vì sao chưa biết tác vụ (thiếu file / trường nào)")
    checks: list[ImportCheck] = Field(default_factory=list)
    needs_consent: bool = Field(default=False, description="Kho ngoài tổ chức của dự án: phải xác nhận quyền dữ liệu "
                                                           "(CONSENT_TEXT) khi nhập")
    can_import: bool = Field(description="Không có phép kiểm nào chặn và đã biết tác vụ (dataset, kịch bản, checkpoint)")
    size_bytes: int | None = None
    # Thông tin đọc từ kho để lưu kèm bản ghi (checkpoint: loại model, số chiều, camera…); không trả ra API.
    _meta: dict[str, Any] = PrivateAttr(default_factory=dict)


class ImportRequest(BaseModel):
    kind: ImportKind
    repo: str = Field(pattern=REPO_PATTERN)
    commit: str = Field(pattern=COMMIT_PATTERN, description="Commit SHA từ bước xem trước")
    task_id: str | None = Field(default=None, max_length=64)
    data_consent: bool = Field(default=False, description="Người nhập đã đánh dấu CONSENT_TEXT (bắt buộc với kho ngoài "
                                                          "tổ chức của dự án)")


class ImportRecord(BaseModel):
    kind: ImportKind
    local_id: str
    repo: str
    commit: str
    task_id: str | None = None
    embodiment: str | None = None
    imported_by: str | None = None
    imported_at: str
    checks: list[ImportCheck] = Field(default_factory=list)
    meta: dict[str, Any] = Field(
        default_factory=dict,
        description="Checkpoint: model_type, state_dim, action_dim, cameras, chunk_size, n_action_steps, steps, "
                    "dataset_id, robot_id đọc từ kho lúc nhập; máy chủ không giữ file weight vẫn dựng được model")


class HfImporter(Protocol):
    def inspect(self, req: ImportInspectRequest, *, email: str | None) -> ImportPreview: ...

    def run(self, req: ImportRequest, *, email: str | None) -> ImportRecord: ...

    def records(self, kind: ImportKind | None = None) -> list[ImportRecord]: ...
