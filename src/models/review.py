"""Schema cổng 1 và quyết định duyệt (roadmap D3, nhóm duyệt 16/11) — hợp đồng API với frontend.

Vì sao tồn tại: màn Review (wireframe T4) và Deployment checks (T2) cần dạng dữ liệu cố định để
frontend sinh type (`apps/ai-frontend`, `pnpm gen:api`). Đổi field ở đây là đổi hợp đồng → PR có Long duyệt.

Luật nghiệp vụ (constitution I, II; PRD FR4, FR7, NFR1):
- Mỗi kiểm tra của cổng 1 trả đạt / không đạt / cảnh báo / bỏ qua kèm lý do và bước nên làm; không báo lỗi im lặng.
- Chỉ Reviewer ghi được quyết định. Từ chối và Vượt cảnh báo bắt buộc có lý do. Cổng 1 không đạt thì không
  "Đồng ý" thẳng được, chỉ Từ chối hoặc Vượt cảnh báo kèm lý do.
- Duyệt chỉ ghi quyết định, không gửi lệnh tới robot thật.

Bản đầu (Khoa soạn theo D3 để Long duyệt): kiểm tra cổng 1 chạy trên metadata của chỉ mục; kiểm tra cần script
(`verify_dataset.py`, `embodiment.py`) trả "skip" kèm lý do cho tới khi Long nối vào.
"""

from typing import Literal, Protocol

from pydantic import BaseModel, Field, model_validator

from src.models.gate2 import Gate2Verdict
from src.models.training import DatasetDetail

Gate1Status = Literal["pass", "fail", "warn", "skip"]
Decision = Literal["approve", "reject", "override"]
PipelineStepKey = Literal["data", "gate1", "fr3", "gate2", "review"]
PipelineStepStatus = Literal["pass", "fail", "warn", "incomplete", "not_run", "unavailable", "pending", "done"]
Role = Literal["engineer", "reviewer"]


class Gate1Check(BaseModel):
    """Một kiểm tra của cổng 1."""

    name: str = Field(description="Mã kiểm tra, ví dụ cameras_match")
    label: str = Field(description="Tên hiển thị")
    status: Gate1Status
    reason: str = Field(description="Vì sao ra trạng thái này, kèm số liệu cụ thể")
    next_step: str | None = Field(default=None, description="Bước nên làm khi không đạt / cảnh báo / bỏ qua")
    summary: str | None = Field(default=None, description="Một dòng ngắn thay cho `reason` dài (màn kiểm checkpoint)")
    details: list[str] = Field(default_factory=list, description="Từng điểm cần xem, mỗi điểm một dòng")
    matched: list[str] = Field(default_factory=list, description="Những gì đã khớp, mỗi điểm một dòng")


class Gate1Result(BaseModel):
    """Kết quả cổng 1 (không sim) của một model. `passed` = không có kiểm tra nào `fail`."""

    model_id: str
    dataset_id: str | None = None
    robot_id: str | None = None
    ran_at: str
    passed: bool
    checks: list[Gate1Check]
    checker: str = Field(description="Bộ kiểm tra đã chạy (phiên bản, nguồn dữ liệu)")


class ReviewDecisionRequest(BaseModel):
    """Reviewer ghi quyết định cho một model."""

    model_id: str = Field(min_length=1)
    decision: Decision
    reason: str | None = Field(default=None, max_length=2000)
    reviewer: str = Field(min_length=1, max_length=80, description="Tên người duyệt (chưa có đăng nhập)")

    @model_validator(mode="after")
    def _reason_required(self) -> "ReviewDecisionRequest":
        if self.decision in ("reject", "override") and not (self.reason and self.reason.strip()):
            raise ValueError("Từ chối và Vượt cảnh báo bắt buộc ghi lý do")
        return self


class ReviewDecision(BaseModel):
    """Một quyết định đã ghi (lịch sử không sửa, không xóa)."""

    id: int
    model_id: str
    decision: Decision
    reason: str | None = None
    reviewer: str
    at: str
    gate1_passed: bool = Field(description="Kiểm tra tĩnh có đạt lúc ghi quyết định không")


class ReviewQueueItem(BaseModel):
    """Một dòng của hàng chờ duyệt: model, tóm tắt cổng 1, quyết định gần nhất."""

    model_id: str
    name: str | None = None
    run_id: str | None = None
    robot_id: str | None = None
    dataset_id: str | None = None
    gate1_passed: bool
    gate1_failed: int = Field(description="Số kiểm tra không đạt")
    gate1_warnings: int = Field(description="Số kiểm tra cảnh báo")
    gate1_status: PipelineStepStatus = Field(
        description="Trạng thái bước Kiểm tra tĩnh như thanh tiến trình: not_run khi dữ liệu không đạt, incomplete khi còn kiểm tra chưa chạy"
    )
    gate2_verdict: Gate2Verdict | None = Field(default=None, description="Kết luận lượt kiểm tra trên thiết bị mới nhất; None khi chưa chạy")
    latest: ReviewDecision | None = None




class PipelineStep(BaseModel):
    """Một bước của pipeline checkpoint (wireframe T7).

    `incomplete` = không có kiểm tra nào không đạt / cảnh báo nhưng còn kiểm tra chưa chạy (không hiện như "đạt").
    `not_run` = không được chạy vì bước trước không đạt. `unavailable` = chưa có bước này trong hệ thống.
    `pending` = chờ người (Reviewer chưa quyết định).
    `done` = bước đo, không có ngưỡng đạt / không đạt (FR3 sàng lọc): đã có kết quả, đọc ở `summary` và báo cáo.
    """

    key: PipelineStepKey
    label: str
    status: PipelineStepStatus
    summary: str = Field(description="Tóm tắt trạng thái, kèm số kiểm tra theo từng kết quả")
    checks: list[Gate1Check] = Field(default_factory=list)
    decision: ReviewDecision | None = Field(default=None, description="Quyết định gần nhất (bước review)")
    report_id: str | None = Field(default=None, description="Báo cáo FR3 mới nhất của checkpoint (bước fr3)")


class Pipeline(BaseModel):
    """Pipeline của một checkpoint: kiểm tra dữ liệu → cổng 1 → FR3 → cổng 2 → duyệt; dừng ở bước đầu tiên không đạt."""

    model_id: str
    run_id: str | None = None
    dataset_id: str | None = None
    robot_id: str | None = None
    gate1_ran_at: str
    checker: str
    stopped_at: Literal["data", "gate1"] | None = Field(
        default=None, description="Bước đầu tiên không đạt; null nếu chưa bước nào không đạt"
    )
    steps: list[PipelineStep]


class PipelineBuilder(Protocol):
    def build(self, model_id: str) -> Pipeline | None: ...


EvidenceStageKey = Literal["static", "noise_dev", "jetson", "final"]
EvidenceStatus = Literal["pass", "warn", "fail", "running", "missing", "stopped", "not_required"]


class EvidenceStage(BaseModel):
    """Một bằng chứng trước khi duyệt, đọc đúng nguồn của tác vụ của checkpoint (bộ thử cũ, kịch bản có telemetry lỗi,
    test sim + Jetson). `warn` = có kết quả nhưng chưa kết luận (không chặn duyệt, như trước)."""

    key: EvidenceStageKey
    label: str
    status: EvidenceStatus
    summary: str = ""
    benchmark: str | None = Field(default=None, description="bộ thử / kịch bản của kết quả (Dev và Final cùng một bộ)")
    job_id: int | None = Field(default=None, description="job đang chạy hoặc job của lần chạy gần nhất")
    job_status: str | None = None
    href: str | None = Field(default=None, description="trang xem chi tiết bước này")
    blocks: bool = Field(default=False, description="bước này đang chặn Đồng ý")
    warning: str | None = Field(default=None, description="spec 009: cảnh báo phần ngoài khoảng train (dev OOD / Final "
                                                            "vùng giữ lại); không đổi trạng thái, không chặn duyệt")


class ApprovalEvidence(BaseModel):
    """Bằng chứng duyệt của một checkpoint (`GET /api/reviews/evidence`). Cùng một hàm tính cho nút Duyệt ở mọi màn và cho
    `POST /api/reviews/decisions`, nên nút sáng thì backend nhận."""

    model_id: str
    task_id: str | None = None
    task_name: str | None = None
    benchmark: str | None = Field(default=None, description="bộ thử dùng chung cho Noise Check (Dev) và Final Test")
    threshold: float = Field(description="ngưỡng success (tỉ lệ) dùng để kết luận")
    stages: list[EvidenceStage]
    blockers: list[str] = Field(default_factory=list, description="lý do chưa Đồng ý được; rỗng = Đồng ý được")
    can_approve: bool


class ReviewEvidenceReader(Protocol):
    def evidence(self, model_id: str, threshold: float = 0.8) -> ApprovalEvidence | None: ...

    def evaluated_models(self) -> list[str]: ...


# ---------------------------------------------------------------- dữ liệu đọc từ chỉ mục (không phải hợp đồng API)


class ModelMeta(BaseModel):
    id: str
    name: str | None = None
    run_id: str | None = None
    dataset_id: str | None = None
    robot_id: str | None = None
    state_dim: int | None = None
    action_dim: int | None = None
    cameras: list[str] = Field(default_factory=list)
    inputs: list[str] | None = None
    root_sensors: list[str] = Field(default_factory=list)
    generators: list[str] = Field(default_factory=list)
    unknown_inputs: list[str] = Field(default_factory=list)
    path: str | None = Field(default=None, description="Thư mục pretrained_model, tương đối với STUDIO_DATA_ROOT")


class RobotMeta(BaseModel):
    id: str
    name: str | None = None
    kind: str | None = None
    status: str | None = None
    state_dim: int | None = None
    action_dim: int | None = None
    cameras: list[str] = Field(default_factory=list)
    sensors: dict[str, dict] = Field(default_factory=dict)
    urdf: str | None = None
    usd: str | None = None
    design_dir: str | None = Field(default=None, description="Thư mục robot trong design/ (có embodiment.yaml)")


# ---------------------------------------------------------------- cổng (port): `services` hiện thực, `api` nhận qua DI


class StudioMetadataReader(Protocol):
    def list_models(self) -> list[ModelMeta]: ...

    def get_model(self, model_id: str) -> ModelMeta | None: ...

    def get_robot(self, robot_id: str) -> RobotMeta | None: ...

    def get_dataset(self, dataset_id: str) -> DatasetDetail | None: ...


class Gate1Checker(Protocol):
    def check(self, model_id: str) -> Gate1Result | None: ...


class ReviewDesk(Protocol):
    def queue(self) -> list[ReviewQueueItem]: ...

    def history(self, model_id: str) -> list[ReviewDecision]: ...

    def decide(self, request: ReviewDecisionRequest, role: str | None) -> ReviewDecision: ...
