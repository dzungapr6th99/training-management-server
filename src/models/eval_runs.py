"""Quản lý eval: gói eval (kết quả từng ca + phân tích lỗi + video lỗi) đã nhận, bảng thống kê và gói tải lên."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, Field


class EvalRule(BaseModel):
    code: str
    name: str


class EvalCriterionRule(EvalRule):
    failure_classes: list[str] = Field(description="lớp lỗi làm hỏng tiêu chí này")


class EvalRules(BaseModel):
    """`GET /api/eval-runs/rules`: quy định một gói phải theo."""

    schema_id: str
    post_fail_s: float = Field(description="video lỗi quay từ đầu ca đến ít nhất chừng này giây sau lỗi")
    criteria: list[EvalCriterionRule]
    failure_classes: list[EvalRule]
    steps: list[EvalRule]
    environments: list[EvalRule]


class EvalFailureCell(BaseModel):
    fc: str
    name: str
    step: str
    step_name: str
    count: int


class EvalCriterionStat(BaseModel):
    """Một tiêu chí đã chấm: bao nhiêu ca hợp lệ bị hỏng ở nó. Tiêu chí chính hỏng thì ca dừng, nên các tiêu chí còn lại của
    ca đó chỉ được chấm đến lúc dừng."""

    code: str
    name: str
    main: bool
    failed: int
    valid: int


class EvalSecondaryFailure(BaseModel):
    fc: str
    fc_name: str
    step: str
    step_name: str
    cause: str
    t_s: float


class EvalGroup(BaseModel):
    """Một dòng bảng thống kê: món × tay, hoặc suite. Chỉ đếm ca hợp lệ."""

    key: str
    side: str | None = None
    valid: int
    success: int
    rate: float | None
    wilson95: list[float] | None
    top_failure: str | None = Field(default=None, description="lớp lỗi gặp nhiều nhất")


class EvalRunSummary(BaseModel):
    id: str
    name: str
    task: str
    profile: str
    version: str
    environment: str
    created: str | None = Field(default=None, description="lúc nhận vào app")
    source: Literal["upload", "job"]
    cases: int
    valid: int
    invalid: int
    success: int
    failures: int = Field(description="ca hợp lệ không đạt (hỏng tiêu chí chính)")
    rate: float | None
    wilson95: list[float] | None
    top_failure: str | None = None


class EvalCase(BaseModel):
    case: str
    seed: int
    target: str
    side: str | None = None
    suite: str | None = None
    prompt: str | None = None
    success: bool
    valid: bool
    reason: str | None = None
    fc: str | None = None
    fc_name: str | None = None
    step: str | None = None
    step_name: str | None = None
    cause: str | None = None
    fail_t_s: float | None = None
    video_s: float | None = None
    secondary: list[EvalSecondaryFailure] = Field(default_factory=list, description="lỗi tiêu chí phụ: ca vẫn chạy tiếp")
    has_video: bool = False


class EvalRunDetail(EvalRunSummary):
    script: str = Field(description="tên file script đã chạy (chỉ để xem lại)")
    post_fail_s: float
    warnings: list[str] = Field(default_factory=list)
    criteria: list[EvalCriterionStat]
    by_failure: list[EvalFailureCell] = Field(description="lỗi tiêu chí chính, theo lớp lỗi × bước")
    by_target: list[EvalGroup]
    by_suite: list[EvalGroup]
    rows: list[EvalCase]


class EvalUploadResult(BaseModel):
    id: str
    cases: int
    failures: int
    warnings: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list, description="file trong zip không thuộc gói eval, đã bỏ qua")


class EvalRunStore(Protocol):
    """Lỗi: `StudioInvalidError` 400, `StudioConflictError` 409, `StudioUnavailableError` 503; không có → None."""

    max_bytes: int

    def rules(self) -> EvalRules: ...
    def list(self) -> list[EvalRunSummary]: ...
    def get(self, eval_id: str) -> EvalRunDetail | None: ...
    def video(self, eval_id: str, case: str) -> Path | None: ...
    def script(self, eval_id: str) -> Path | None: ...
    def incoming_path(self) -> str: ...
    def upload(self, src_path: str, *, eval_id: str) -> EvalUploadResult: ...
    def delete(self, eval_id: str) -> bool: ...
