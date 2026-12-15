"""Kiểu dữ liệu của protocol đánh giá theo nhiễu (spec 003, `specs/003-eval-protocol/data-model.md`).

Protocol là file dữ liệu `eval_protocols/<task_id>.json`; module này chỉ khai báo kiểu, không import gì trong `src`
(ADR-009). Tính dải, kiểm, sinh suite ở `src/services/eval_protocol.py`.
"""

from __future__ import annotations

from typing import Literal
from typing import Protocol as Port

from pydantic import BaseModel, Field

Group = Literal["visual", "control", "physics", "layout"]
Where = Literal["proxy", "sim"]
Mode = Literal["nominal", "train", "ood"]


class Factor(BaseModel):
    """Yếu tố nhiễu liên tục. Khoảng khả thi [min, max] = giới hạn môi trường chạy được và hợp lý."""

    name: str
    group: Group
    common: bool = Field(description="true: nhiễu chung mọi task; false: riêng task")
    where: Where = Field(description="proxy: chèn giữa sim và model; sim: cần sim hỗ trợ")
    approximates: str | None = Field(default=None, description="proxy: hiện tượng vật lý được xấp xỉ (nhãn 'xấp xỉ 2D')")
    scale: Literal["linear", "log"] = "linear"
    sides: Literal["two", "one"] = "two"
    integer: bool = False
    min: float
    max: float
    nominal: float
    unit: str = ""
    basis: str = Field(description="căn cứ của khoảng khả thi")
    data_generation: list[float] | None = Field(
        default=None, description="[lo, hi] đã dùng khi sinh dataset hiện có; null = chỉ giá trị chuẩn"
    )
    data_generation_source: str | None = None


class CategoricalSuite(BaseModel):
    """Suite danh mục do sim có sẵn (vd `--split heldout_color`)."""

    name: str
    group: Group
    sim_args: list[str]
    doc: str = ""


class LanguageSpec(BaseModel):
    """Nhiễu câu lệnh (chỉ cho model nhận câu lệnh). `template` là regex có nhóm `obj` (tên vật trong câu gốc)."""

    template: str
    heldout: list[str] = Field(default_factory=list, description="mẫu câu có {obj}, chưa từng dùng khi train")
    vi: list[str] = Field(default_factory=list, description="mẫu câu tiếng Việt có {obj_vi}")
    colors_vi: dict[str, str] = Field(default_factory=dict)
    nouns_vi: dict[str, str] = Field(default_factory=dict)


class SimSpec(BaseModel):
    script: str
    kind: Literal["original", "demo"]
    supports: list[str] = Field(default_factory=list, description="tên yếu tố where=sim mà sim làm được")
    perturb_arg: str = ""
    base_args: list[str] = Field(default_factory=list)
    exec_steps: int = 8
    episode_seconds: float = 24.0


class EstimateSpec(BaseModel):
    episode_wall_s: float = 45.0
    sim_start_s: float = 90.0
    server_start_s: float = 60.0
    measured: bool = Field(default=False, description="true khi số đã đo bằng chạy thử")


class LevelsSpec(BaseModel):
    screening_episodes: int = 20
    confirm_episodes: int = 81
    min_conclusive: int = 81


class Seeds(BaseModel):
    test_first: int


class Protocol(BaseModel):
    task_id: str
    version: str
    sim: SimSpec
    seeds: Seeds
    estimate: EstimateSpec = Field(default_factory=EstimateSpec)
    levels: LevelsSpec = Field(default_factory=LevelsSpec)
    factors: list[Factor]
    categorical_suites: list[CategoricalSuite] = Field(default_factory=list)
    language: LanguageSpec | None = None

    @property
    def ref(self) -> str:
        return f"{self.task_id}@{self.version}"


class Band(BaseModel):
    """Dải suy ra của một yếu tố, đổi ra giá trị thật. Mỗi dải là danh sách khoảng [lo, hi]."""

    train: list[list[float]]
    buffer: list[list[float]]
    ood: list[list[float]]


class Issue(BaseModel):
    code: str
    level: Literal["error", "warning"]
    factor: str | None = None
    reason: str
    next_step: str


class Suite(BaseModel):
    name: str
    kind: Literal["nominal", "in_range", "ood", "categorical", "language", "combo", "all"]
    modes: dict[str, Mode] = Field(default_factory=dict, description="chế độ của từng yếu tố liên tục")
    sim_args: list[str] = Field(default_factory=list)
    language: Literal["train", "heldout", "empty", "vi"] = "train"
    skipped_reason: str | None = None


class FactorView(BaseModel):
    factor: Factor
    band: Band
    supported: bool


class ProtocolSummary(BaseModel):
    task_id: str
    version: str
    valid: bool
    n_factors: int
    n_suites: int


class ProtocolDetail(BaseModel):
    task_id: str
    version: str
    sim: SimSpec
    valid: bool
    uses_language: bool
    factors: list[FactorView]
    categorical_suites: list[CategoricalSuite]
    issues: list[Issue]
    suites: list[Suite]


# ---------------------------------------------------------------- API (contracts/api.md)
class LevelEstimate(BaseModel):
    level: Literal["screening", "confirm"]
    suites: int
    episodes: int
    episodes_per_suite: int
    hours: float
    within_budget: bool


class EvalEstimate(BaseModel):
    task_id: str
    model_id: str | None = None
    budget_hours: float
    levels: dict[str, LevelEstimate]
    basis: str = Field(description="căn cứ ước lượng (giây / episode, khởi động sim / server, đã đo hay chưa)")
    why_levels: str = Field(description="lý do có hai mức kỹ, để frontend hiện nguyên văn")


class EvalJobRequest(BaseModel):
    model_id: str
    task_id: str
    level: Literal["screening", "confirm"] = "screening"
    confirm_suites: list[str] = Field(default_factory=list)


class EvalJobSubmitted(BaseModel):
    id: int
    report_id: str


class EvalSuiteRow(BaseModel):
    suite: str
    kind: str
    n: int = 0
    k: int = 0
    rate: float | None = None
    wilson95: list[float] | None = None
    complete: bool = False
    conclusive: bool = False
    skipped_reason: str | None = None
    drop_vs_nominal: float | None = None
    factor: str | None = None
    group: str | None = None
    common: bool | None = None
    where: str | None = None
    sim_kind: str | None = None


class EvalWeakness(BaseModel):
    suite: str
    group: str | None = None
    common: bool | None = None
    rate: float | None = None
    drop_vs_nominal: float | None = None


class EvalGroupRow(BaseModel):
    group: str
    kind: str | None = Field(default=None, description="chung | riêng task")
    detail: bool = Field(default=True, description="false = dòng tổng (chung (mọi task) / riêng task)")
    suites: int
    mean_rate: float | None = Field(default=None, description="tỉ lệ trung bình các suite một nhiễu trong nhóm")
    mean_drop: float
    max_drop: float


class EvalReportSummary(BaseModel):
    report_id: str
    task_id: str
    model_id: str
    protocol_version: str
    level: str
    status: str
    suites_done: int
    suites_total: int
    nominal_rate: float | None = None
    created: str | None = None


class EvalReport(EvalReportSummary):
    policy_type: str | None = None
    uses_language: bool | None = None
    sim_kind: str | None = None
    min_conclusive: int = 81
    suites: list[EvalSuiteRow]
    weakest: list[EvalWeakness]
    groups: list[EvalGroupRow]
    warnings: list[Issue]
    labels: list[str]


class EvalService(Port):
    """Cổng cho `api` (services hiện thực, nối ở `src/main.py`). Lỗi: `StudioInvalidError` 400, `StudioConflictError`
    409, `StudioUnavailableError` 503; `None` / `LookupError` = 404."""

    def list_protocols(self) -> list[ProtocolSummary]: ...
    def protocol_detail(self, task_id: str, model_id: str | None = None) -> ProtocolDetail: ...
    def estimate(self, task_id: str, model_id: str | None, confirm_suites: list[str]) -> EvalEstimate: ...
    def submit(self, req: EvalJobRequest) -> EvalJobSubmitted: ...
    def list_reports(self, model_id: str | None = None, task_id: str | None = None) -> list[EvalReportSummary]: ...
    def get_report(self, report_id: str) -> EvalReport | None: ...
    def report_markdown(self, report_id: str) -> str | None: ...
