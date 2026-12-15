"""Hợp đồng API của tác vụ shelfpicking_local_data (spec 008, contracts/api.md).

Route `/api/shelf-local/*` luôn gắn (đã bỏ cờ thử nghiệm; specs/008 report.md mục 1).
Không import gì trong `src` ngoài model khác (ADR-009).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, field_validator

from src.models.flow import FlowJobSubmitted

VERSION = r"^v[1-9][0-9]{0,2}$"
NAME = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$"


class ShelfLocalBenchmarkRequest(BaseModel):
    """Tạo kịch bản: sinh dần tới khi mỗi suite có `per_suite` kịch bản khả thi (research R6)."""

    version: str = Field(pattern=VERSION)
    split: Literal["dev", "test"] = "dev"
    shelves: Literal[1, 2] = 1
    per_suite: int = Field(default=20, ge=1, le=100)
    suites: list[str] = Field(default_factory=list, description="rỗng = mọi suite sim hỗ trợ")


class ShelfLocalScreeningRequest(BaseModel):
    """Screening một checkpoint (hoặc expert khi `model_id` rỗng) trên split dev."""

    version: str = Field(pattern=VERSION)
    split: Literal["dev", "test"] = "dev"
    model_id: str | None = None
    threshold: float = Field(default=0.8, gt=0, lt=1, description="ngưỡng success (tỉ lệ), đặt trước khi chạy")
    trials_per_suite: int = Field(default=20, ge=1, le=100)
    ood_trials_per_suite: int = Field(default=0, ge=0, le=100,
                                      description="spec 009: số trial ngoài khoảng train (OOD) mỗi suite; chỉ cảnh báo")
    suites: list[str] = Field(default_factory=list, description="rỗng = mọi suite sim hỗ trợ")
    rounds: bool = Field(default=True, description="chạy theo vòng 10 lần; dừng suite khi cận trên Wilson < ngưỡng")
    end_at_handover: bool = Field(default=False, description="kết thúc trial ở bàn giao (chỉ sàng lọc; tote không chạy)")
    early_stop_e01: bool = Field(default=False, description="chạy E01 trước; nếu tỉ lệ đạt dưới ngưỡng thì dừng sớm")


class ShelfLocalExtendRequest(BaseModel):
    """Chạy thêm cho các suite được chọn, trên kịch bản chưa dùng; gộp với lượt cũ cùng khóa (FR-017–019)."""

    version: str = Field(pattern=VERSION)
    split: Literal["dev", "test"] = "dev"
    model_id: str | None = None
    threshold: float = Field(default=0.8, gt=0, lt=1)
    suites: dict[str, int] = Field(description="suite → số trial thêm (≥ 1)")
    rounds: bool = True
    end_at_handover: bool = False


class ShelfLocalRescoreRequest(BaseModel):
    """Chấm lại các lượt đã lưu theo luật mới (fc-v2), không chạy sim; ghi file `*.fc-v2.jsonl` bên cạnh."""

    version: str = Field(pattern=VERSION)
    split: Literal["dev", "test"] = "dev"
    labels: list[str] | None = Field(default=None, description="null = mọi checkpoint của split")


class ShelfLocalGenerateRequest(BaseModel):
    """Sinh dataset của tác vụ mới bằng expert (như `ShelfGenerateJobRequest`, thêm số kệ)."""

    name: str = Field(pattern=NAME)
    demos: int = Field(ge=1, le=2000)
    ranges: dict[str, list[float]] = Field(description="visual, spatial, geometry, physical → [lo, hi] trên trục 0–100")
    seed_range: Literal["train", "validation"] = "train"
    shelves: Literal[1, 2] = 1
    preset: str = "custom"


class ShelfLocalFinalTestRequest(BaseModel):
    """Kiểm tra cuối trên split test, một lần mỗi checkpoint / kịch bản; đóng băng trước khi chạy (FR-024–027)."""

    version: str = Field(pattern=VERSION)
    model_id: str
    threshold: float = Field(gt=0, lt=1, description="phải bằng ngưỡng của lượt screening dev làm căn cứ")
    reason: str = Field(default="", max_length=2000, description="bắt buộc ≥ 15 ký tự khi còn suite dev chưa Đạt")
    confirmations: list[bool] = Field(description="ba xác nhận: model cuối; hiểu selection bias; không dùng để chọn "
                                                  "checkpoint khác")
    end_at_handover: bool = Field(default=False, description="luôn bị từ chối: kiểm tra cuối đo cả phần tote")


class RateKN(BaseModel):
    k: int
    n: int
    rate: float | None = None
    lo: float | None = None
    hi: float | None = None


class FcCount(BaseModel):
    count: int
    measured_n: int = Field(description="số trial có đo lớp này; trial không đo không tính là 'không mắc'")


class RunRef(BaseModel):
    run_id: str
    kind: str | None = None
    n: int
    k: int
    finished: str | None = None


class ProgressStep(BaseModel):
    key: str = Field(description="cờ trong bản ghi trial: closed_in_shelf / held_target_in_shelf / extracted_target / target_in_tote")
    label: str
    k: int
    n: int = Field(description="số trial có ghi cờ này")


class Progress(BaseModel):
    """Phễu tiến độ: tỉ lệ trial đi tới từng bước của một lần gắp (thấy model tiến bộ cả khi tỉ lệ thành công còn 0)."""

    n: int
    steps: list[ProgressStep]
    time_to_place_median_s: float | None = Field(default=None, description="trung vị thời gian đặt vật (trial đặt được)")
    neighbor_shift_median_cm: float | None = Field(default=None, description="trung vị độ xô lệch lớn nhất của vật bên cạnh")


class PooledSuiteResult(BaseModel):
    suite: str
    state: Literal["strong", "weak", "needs_more", "incomplete", "unsupported"]
    k: int
    n: int
    rate: float | None = None
    lo: float | None = None
    hi: float | None = None
    fc: dict[str, FcCount]
    top_fc: str | None = None
    weakest: bool = False
    suggested_extra: int | None = Field(default=None, description="số trial thêm gợi ý; None = không cần / sát ngưỡng")
    rounds: int = 0
    runs: list[RunRef] = Field(default_factory=list)
    by_label: dict[str, RateKN] = Field(default_factory=dict, description="id / ood / unknown / test")
    weak_in: str | None = Field(default=None, description="id / ood / both / unknown")
    weak_side: dict[str, str] = Field(default_factory=dict, description="nhóm → low / high / both (phía OOD hỏng)")
    slots_left: int = 0
    cap_left: int = 100
    progress: Progress | None = None


class ExcludedRun(BaseModel):
    run_id: str
    mismatch: dict[str, list[Any]]
    reason: str | None = Field(default=None, description="vd 'khác phiên bản chấm' khi lượt chấm theo luật cũ")


class ClassCounts(BaseModel):
    """Số kịch bản validation theo lớp so với khoảng huấn luyện + khoảng đệm."""

    model_config = {"populate_by_name": True}
    in_: int = Field(default=0, alias="in")
    gap: int = 0
    ood: int = 0


class PhaseProfileRow(BaseModel):
    phase: Literal["reach", "squeeze", "extract"]
    frame_share: float | None = None
    duration_s: dict[str, Any] = Field(default_factory=dict, description="median, p5, p95, n (giây)")


class TimingSummary(BaseModel):
    wall_s_median: float | None = None
    sim_s_median: float | None = None
    infer_s_median: float | None = None


class HandoverRate(RateKN):
    in_range_measured: bool = False
    by_suite: dict[str, RateKN] = Field(default_factory=dict)


class FunnelStep(BaseModel):
    key: Literal["reached", "closed", "held", "lifted", "handover"]
    k: int
    n: int


class SideEffectRate(BaseModel):
    k: int
    n: int
    role: Literal["warning", "failure"]


class InVsOod(BaseModel):
    in_: RateKN | None = Field(default=None, alias="in")
    ood: RateKN | None = None
    gap_runs_excluded: int = Field(default=0, description="trial trong khoảng đệm, không tính")
    seed_overlap: int = Field(default=0, description="trial trùng seed train, không tính")
    model_config = {"populate_by_name": True}


class PhaseTimingRow(BaseModel):
    phase: Literal["reach", "squeeze", "extract"]
    policy: dict[str, Any] | None = Field(default=None, description="median, n; null = chưa đo")
    expert: dict[str, Any] | None = Field(default=None, description="p5, p95 từ dữ liệu huấn luyện")
    above: RateKN | None = None
    below: RateKN | None = None
    source: str | None = Field(default=None, description="measured / derived")


class StoppedSuite(BaseModel):
    suite: str
    k: int
    n: int
    upper: float
    threshold: float | None = None
    status: str = "Không đạt"
    note: str = ""


class BusinessMetrics(BaseModel):
    """Chỉ số nghiệp vụ (ADR-017) trên kết quả gộp: chuẩn / nhiễu / độ tụt, Wilson tổng, độ trễ, VRAM, chi phí."""

    nominal_rate: float | None = Field(default=None, description="tỉ lệ thành công suite cảnh chuẩn E01")
    perturbed_rate: float | None = Field(default=None, description="tỉ lệ gộp các suite có nhiễu (Σk/Σn)")
    robustness_delta: float | None = Field(default=None, description="chuẩn − nhiễu; dương = tụt khi có nhiễu")
    overall_k: int = 0
    overall_n: int = 0
    overall_rate: float | None = None
    overall_lo: float | None = None
    overall_hi: float | None = None
    infer_ms_mean: float | None = None
    infer_ms_p95: float | None = None
    infer_ms_p95_from: str | None = Field(default=None, description="trial_p95 / trial_mean (bản ghi cũ chưa có p95)")
    vram_peak_gib: float | None = None
    gpu_s_total: float | None = None
    gpu_s_per_success: float | None = Field(default=None, description="null khi chưa có lượt thành công")
    cost_per_success_usd: float | None = None


class OutOutcome(BaseModel):
    """Tóm tắt phần ngoài khoảng train (dev: OOD; Final Test: vùng giữ lại). Chỉ cảnh báo, không chặn duyệt."""

    state: Literal["strong", "weak", "needs_more"]
    weak: list[str] = Field(default_factory=list)
    open: list[str] = Field(default_factory=list, description="suite chưa kết luận / chưa đủ lần thử")
    k: int
    n: int


class PoseKind(BaseModel):
    kind: str = Field(description="lean / yaw (dev); lying / upside_down / tumbled / yaw_wide / neighbour_lean / jumbled (test)")
    n: int
    success: int
    feasible_n: int = Field(description="lượt còn kẹp được về hình học (kẹp ngang ở tầm kẹp của expert)")
    safe: int = Field(description="lượt thất bại an toàn hoặc thành công")


class PoseSuiteResult(BaseModel):
    """Bài test tư thế vật P01 / P02 (chạy lại cảnh E01, sim đổi tư thế vật): chỉ cảnh báo, không vào Đạt / Không đạt."""

    suite: str
    n: int
    feasible: RateKN = Field(description="lấy được / lượt còn kẹp được về hình học")
    infeasible_n: int = 0
    safe: RateKN = Field(description="thất bại an toàn (không xô, không lấy nhầm, không làm rơi) hoặc lấy được / mọi lượt")
    success_all: RateKN = Field(description="lấy được / mọi lượt (gồm cả lượt không kẹp được về hình học)")
    by_kind: list[PoseKind] = Field(default_factory=list)


class ShelfLocalResult(BaseModel):
    key: dict[str, Any] = Field(description="khóa gộp (task, label, version, split, sim_version, threshold) + train_ranges")
    suites: list[PooledSuiteResult] = Field(description="trial trong khoảng huấn luyện: quyết định Đạt / Không đạt")
    out_suites: list[PooledSuiteResult] = Field(
        default_factory=list, description="spec 009: trial ngoài khoảng (dev OOD / Final Test vùng giữ lại), cùng luật "
                                          "nhãn, chỉ cảnh báo; chỉ suite đã chạy phần này")
    out_outcome: OutOutcome | None = None
    pose_suites: list[PoseSuiteResult] = Field(
        default_factory=list, description="bài test tư thế vật P01 / P02: chỉ cảnh báo; chỉ suite đã chạy")
    weakest: str | None = None
    groups: dict[str, list[str]]
    fc_total: dict[str, FcCount]
    excluded_runs: list[ExcludedRun] = Field(default_factory=list)
    estimate_s_per_trial: float = 30.0
    illustrative: bool = Field(default=False, description="có lượt mang dấu số minh hoạ (không phải model thật)")
    metrics: BusinessMetrics | None = None
    progress: Progress | None = Field(default=None, description="phễu tiến độ gộp mọi suite")
    scoring_version: str = Field(default="fc-v1", description="phiên bản luật chấm của các lượt đã gộp")
    handover: HandoverRate | None = Field(default=None, description="chỉ số chính: bàn giao thành công cho bộ điều khiển")
    funnel: list[FunnelStep] = Field(default_factory=list)
    phase_timing: list[PhaseTimingRow] = Field(default_factory=list)
    grasp_offset_mm: dict[str, Any] | None = Field(default=None, description="null = chưa đo (cần tư thế đầu kẹp)")
    controller_after_good_handover: dict[str, Any] | None = Field(default=None, description="null = chưa đo")
    side_effect_rates: dict[str, SideEffectRate] = Field(default_factory=dict)
    in_vs_ood: InVsOod | None = None
    stopped_suites: list[StoppedSuite] = Field(default_factory=list)
    timing: TimingSummary | None = None


class ShelfLocalRun(BaseModel):
    run_id: str
    kind: str
    label: str
    model_id: str | None = None
    version: str
    split: str
    sim_version: str | None = None
    threshold: float
    suites: dict[str, int]
    status: str
    job_id: int | None = None
    started: str | None = None
    finished: str | None = None
    summary: dict[str, Any] | None = None
    requested: dict[str, int] | None = Field(default=None, description="số trial xin mỗi suite (trước khi giới hạn theo kho)")
    short: dict[str, int] = Field(default_factory=dict, description="suite thiếu kịch bản validation: số còn lại đã dùng hết")
    out_suites: dict[str, int] = Field(default_factory=dict, description="spec 009: số trial ngoài khoảng mỗi suite")
    short_out: dict[str, int] = Field(default_factory=dict, description="suite thiếu kịch bản ngoài khoảng")
    scoring_version: str | None = Field(default=None, description="phiên bản luật chấm đang đọc (fc-v1 / fc-v2)")


class ShelfLocalBenchmark(BaseModel):
    version: str
    split: str
    shelves: int = 1
    sim_version: str | None = None
    suites: list[str] = Field(default_factory=list)
    unsupported: list[str] = Field(default_factory=list)
    feasible_by_suite: dict[str, int] = Field(default_factory=dict)
    slots_used_by_suite: dict[str, int] = Field(default_factory=dict)
    illustrative: bool = Field(default=False, description="bộ số minh hoạ (không dùng cho model thật)")


class RetrainProposal(BaseModel):
    parent_model_id: str
    ranges_old: dict[str, list[float]] | None = None
    ranges_new: dict[str, list[float]]
    changes: list[dict[str, Any]] = Field(default_factory=list, description="nhóm, phía, khoảng cũ / mới, bị chặn, lý do")
    demos: int
    steps: int
    batch_size: int
    warnings: list[str] = Field(default_factory=list)


class RetrainRequest(BaseModel):
    """Xác nhận vòng train lại (FR-029–031): lấy demo từ kho theo khoảng mới, rồi train tiếp từ checkpoint (mặc định) hoặc
    train lại từ đầu; checkpoint cũ vẫn là mốc so sánh."""

    parent_model_id: str
    version: str = Field(pattern=VERSION, description="kịch bản dev làm căn cứ")
    threshold: float = Field(default=0.8, gt=0, lt=1)
    ranges: dict[str, list[float]]
    demos: int = Field(ge=10, le=2000)
    steps: int = Field(ge=1)
    batch_size: int = Field(default=8, ge=1)
    name: str = Field(pattern=NAME)
    lr: float | None = Field(default=None, gt=0, lt=1, description="nâng cao: learning rate; null = mặc định của model")
    seed: int | None = Field(default=None, ge=0, description="seed xáo trộn khi lấy demo từ kho; null = ngẫu nhiên")
    from_checkpoint: bool = Field(default=True, description="true = train tiếp từ checkpoint cũ; false = train lại từ đầu")


class ShelfLocalTrainRequest(BaseModel):
    """Train model mới cho tác vụ (US9): chọn loại model, khoảng domain randomization của bốn nhóm theo điều kiện nhà máy,
    số demo / bước / batch; hệ thống lấy ngẫu nhiên số demo đó từ kho trong khoảng đã chọn, chia train / validation
    80/20, rồi train (validation chỉ để chọn checkpoint)."""

    task_id: Literal["shelfpicking_local_data"] = "shelfpicking_local_data"
    model_type: Literal["act", "smolvla"] = "act"
    ranges: dict[str, list[float]]
    demos: int = Field(ge=10, le=2000)
    steps: int = Field(ge=1)
    batch_size: int = Field(default=8, ge=1)
    name: str = Field(pattern=NAME)
    lr: float | None = Field(default=None, gt=0, lt=1, description="nâng cao: learning rate; null = mặc định của model")
    seed: int | None = Field(default=None, ge=0, description="seed xáo trộn khi lấy demo từ kho; null = ngẫu nhiên")


class FilterPreviewRequest(BaseModel):
    """Bộ lọc DR ở bước Huấn luyện: dataset đã sinh + khoảng 4 nhóm (+ số demo) → số episode khớp, số kịch bản validation
    mỗi suite. Chỉ đọc; không tạo dataset mới."""

    dataset_id: str
    ranges: dict[str, list[float]] | None = Field(default=None, description="null = không lọc DR (chỉ xem lấy mẫu theo khâu)")
    demos: int | None = Field(default=None, ge=1, le=100000, description="số demo lấy ngẫu nhiên; null = mọi episode khớp")
    version: str | None = Field(default=None, description="kịch bản dev làm kho validation; null = bản mới nhất")
    gap: dict[str, float] | None = Field(default=None, description="khoảng đệm train–validation mỗi nhóm (đơn vị trục); "
                                                                   "null = 5 cho mỗi nhóm có lọc")
    phase_sampling: PhaseSamplingRequest | None = None
    validation_dataset_id: str | None = Field(default=None, description="bộ validation đi cùng (val loss) của form train")
    validation_holdout: float | None = Field(default=None, gt=0, le=0.3,
                                             description="phần episode train giữ lại làm validation (val loss)")

    @field_validator("gap")
    @classmethod
    def _gap_bounds(cls, v):
        return _check_gap(v)


def _check_gap(v: dict[str, float] | None) -> dict[str, float] | None:
    for g, x in (v or {}).items():
        if not 0 <= float(x) <= 40:
            raise ValueError(f"khoảng đệm {g} phải trong 0–40 (đang là {x})")
    return v


class PhaseSamplingRequest(BaseModel):
    """Tăng tỉ lệ mẫu của khâu ngắn (vd khâu kẹp) khi train; k tính ở server."""

    targets: dict[Literal["reach", "squeeze", "extract"], float] = Field(description="tỉ lệ mẫu mong muốn, 0 < s < 1")
    model_type: str | None = None
    init_model_id: str | None = None
    steps: int | None = Field(default=None, ge=1)
    batch_size: int | None = Field(default=None, ge=1)


class PhaseSamplingFilter(BaseModel):
    targets: dict[Literal["reach", "squeeze", "extract"], float]


class FilterPreview(BaseModel):
    dataset_id: str
    has_dr: bool = Field(description="dataset có giá trị DR từng episode (lọc được); False = chỉ train cả dataset")
    dr_source: str | None = Field(default=None, description="nguồn giá trị DR: episode_scope.jsonl / selection+pool_index")
    ranges: dict[str, list[float]]
    range_errors: list[str] = Field(default_factory=list)
    total: int = Field(description="số episode của dataset")
    known: int = Field(description="số episode có giá trị DR")
    available: int = Field(description="số episode khớp khoảng")
    demos: int | None = None
    ok: bool
    val_version: str | None = None
    val_target: int
    val_by_suite: dict[str, int] = Field(default_factory=dict, description="kịch bản validation khả thi trong khoảng")
    val_short: list[str] = Field(default_factory=list, description="suite dưới val_target: dùng hết số còn lại")
    test_by_suite: dict[str, int] = Field(default_factory=dict, description="bộ giữ riêng (không lọc), mỗi suite")
    warnings: list[str] = Field(default_factory=list)
    gap: dict[str, float] = Field(default_factory=dict, description="khoảng đệm đã dùng mỗi nhóm")
    ood_space: dict[str, dict[str, float]] = Field(default_factory=dict, description="nhóm → below / above còn lại")
    range_warnings: list[str] = Field(default_factory=list, description="cảnh báo, không chặn gửi train")
    val_classes: dict[str, ClassCounts] = Field(default_factory=dict, description="suite → in / gap / ood")
    ood_short: list[str] = Field(default_factory=list, description="suite có ít kịch bản OOD hơn val_target")
    seed_overlap: int = Field(default=0, description="kịch bản bị bỏ vì seed nằm trong dữ liệu train")
    train_episodes: int | None = Field(default=None, description="episode đưa vào train (sau lọc, sau khi giữ lại validation)")
    val_episodes: int | None = Field(default=None, description="episode chấm val loss (bộ đi cùng hoặc phần giữ lại); 0 = không có")
    phases: dict[str, Any] | None = Field(default=None, description="phân khâu của dataset; null = chưa phân được")


class TrainFilter(BaseModel):
    """Lọc dataset theo DR khi gửi train: chỉ episode khớp khoảng (và lấy ngẫu nhiên `demos` nếu có) vào
    `--dataset.episodes`. Khoảng này thành khoảng huấn luyện của checkpoint (screening lọc validation theo nó)."""

    ranges: dict[str, list[float]] | None = Field(
        default=None, description="visual, spatial, physical → [lo, hi]; null = không lọc DR (chỉ lấy mẫu theo khâu)")
    demos: int | None = Field(default=None, ge=1, le=100000)
    seed: int = Field(default=0, ge=0)
    gap: dict[str, float] | None = Field(default=None, description="khoảng đệm mỗi nhóm, 0 ≤ gap ≤ 40; null = 5")
    phase_sampling: PhaseSamplingFilter | None = None

    @field_validator("gap")
    @classmethod
    def _gap_bounds(cls, v):
        return _check_gap(v)


class ShelfLocalDatasetRequest(BaseModel):
    """Bước Chuẩn bị của tác vụ mới (FR-038): lọc kho theo khoảng, lấy ngẫu nhiên `demos` demo thành dataset
    `shelf_local_<name>` (job CPU chuyển LeRobot; không sim). Dataset rồi dùng ở bước Huấn luyện như mọi dataset."""

    name: str = Field(pattern=NAME)
    ranges: dict[str, list[float]]
    demos: int = Field(ge=10, le=4000)
    seed: int | None = Field(default=None, ge=0, description="seed lấy mẫu; null = ngẫu nhiên (ghi lại trong dataset)")
    preset: str = "custom"


class ShelfLocalTrainJobRequest(BaseModel):
    """Bước Huấn luyện như `POST /api/jobs/train` cũ, thêm learning rate (Nâng cao). TẠM sau cờ: khi tích hợp, đưa `lr` vào
    TrainJobRequest chung (report.md)."""

    dataset_id: str
    model_type: str = "act"
    steps: int = 100
    batch_size: int = 8
    run_name: str
    init_model_id: str | None = None
    validation_dataset_id: str | None = None
    validation_holdout: float | None = Field(default=None, gt=0, le=0.3)
    lr: float | None = Field(default=None, gt=0, lt=1)
    save_freq: int | None = Field(default=None, ge=1, description="lưu checkpoint mỗi N bước; null = như route cũ")
    filter: TrainFilter | None = Field(default=None, description="lọc episode theo DR; null = cả dataset")
    target: Literal["runner", "colab", "local"] = Field(
        default="runner",
        description="Nơi chạy huấn luyện, như `TrainJobRequest`: 'runner' (GPU Runner, kể cả máy local) hoặc 'colab'. "
                    "'local' là tên cũ của 'runner', vẫn nhận")
    runner_id: str | None = Field(default=None, description="chỉ định đúng một GPU Runner; trống = runner trống đầu tiên")
    # Cấu hình policy (`GET /api/train-configs`), như `TrainJobRequest`: có thì train qua preset của policy
    mode_id: str | None = Field(default=None, description="preset của policy; null = mặc định")
    modules: dict[str, bool] | None = Field(default=None, description="khối được fine-tune; null = theo preset")
    params: dict[str, Any] | None = Field(default=None, description="tham số policy ghi đè preset; null = theo preset")


class ShelfLocalPoolRequest(BaseModel):
    """Sinh kho dữ liệu cố định một lần (FR-038): mọi nhóm trong dải 10–90; phần giữ riêng 0–10 và 90–100 không có trong kho."""

    demos: int = Field(default=1000, ge=50, le=4000)


class PoolEpisode(BaseModel):
    file: str
    scope: dict[str, float | None]


class ShelfLocalPool(BaseModel):
    status: Literal["missing", "building", "ready", "failed"]
    job_id: int | None = None
    target: int | None = Field(default=None, description="số episode định sinh")
    recorded: int = Field(description="số episode thô đã ghi")
    band: list[float]
    episodes: list[PoolEpisode] = Field(default_factory=list, description="chỉ mục khi kho sẵn sàng")
    groups: dict[str, Any] = Field(default_factory=dict, description="tóm tắt mỗi nhóm: min, max, histogram 0–100 bước 10")


class RetrainPlan(BaseModel):
    """Kế hoạch train (mới hoặc train lại): hai job dữ liệu rồi một job train; `model_id` có khi train xong."""

    plan_id: str
    parent_model_id: str | None = Field(default=None, description="null = train mới")
    model_type: str | None = None
    run_name: str | None = Field(default=None, description="tên run train (đường loss: GET /api/runs/{run}/loss)")
    model_id: str | None = Field(default=None, description="checkpoint cuối khi train xong")
    lr: float | None = None
    seed: int | None = None
    init_model_id: str | None = Field(default=None, description="checkpoint khởi tạo; null = từ đầu (ACT) / base (SmolVLA)")
    available: int | None = Field(default=None, description="số episode trong kho khớp khoảng lúc chọn")
    ranges_new: dict[str, list[float]]
    demos: int
    steps: int
    batch_size: int
    train_set: str
    val_set: str
    jobs: dict[str, int | None]
    status: Literal["generating", "training", "done", "failed"]
    note: str | None = None


class ShelfLocalFinalTest(BaseModel):
    freeze: dict[str, Any]
    result: ShelfLocalResult | None = None
    job_id: int | None = Field(default=None, description="job của lần Final Test (null: bản đóng băng cũ không ghi job)")
    job_status: str | None = Field(default=None, description="queued / running / succeeded / failed / cancelled / "
                                                             "interrupted; null = không tìm thấy job")
    trials: int = Field(default=0, description="số trial đã ghi trên phần giữ riêng")
    can_rerun: bool = Field(default=False, description="được xác nhận chạy lại khi luật dựng trial đã đổi hoặc lượt trước "
                                                       "dừng chưa ghi trial; mỗi checkpoint chỉ dùng một lượt có dữ liệu mỗi luật")


class RegressionSide(BaseModel):
    k: int
    n: int
    rate: float | None = None
    lo: float
    hi: float
    state: str
    top_fc: str | None = None


class RegressionRow(BaseModel):
    suite: str
    base: RegressionSide | None = None
    cand: RegressionSide | None = None
    delta_pp: float | None = Field(default=None, description="chênh tỉ lệ thành công mới − cũ, điểm phần trăm")
    change: Literal["better", "slightly_better", "same", "slightly_worse", "worse", "missing"] = Field(
        description="rõ khi hai khoảng Wilson 95% không chồng nhau; còn lại là chưa chắc")


class ShelfLocalRegression(BaseModel):
    """Bảng điểm checkpoint mới so với checkpoint cũ trên cùng kịch bản dev (FR-032)."""

    version: str
    split: str
    base_model_id: str
    model_id: str
    threshold: float
    rows: list[RegressionRow]
    shared_scenarios: int = Field(description="số kịch bản cả hai checkpoint cùng chạy (so sánh cặp)")
    illustrative: bool = False
    warnings: list[str] = Field(default_factory=list)


class CompareRow(BaseModel):
    model_id: str
    model_type: str | None = None
    is_baseline: bool = False
    parent_model_id: str | None = None
    train_ranges: dict[str, list[float]] | None = None
    passed: int
    supported: int
    outcome: str
    metrics: BusinessMetrics
    progress: Progress | None = None
    pareto_speed: bool = False
    pareto_vram: bool = False
    vs_classic_bt: dict[str, float | int | None] | None = None
    vs_hybrid_bt: dict[str, float | int | None] | None = None


class ShelfLocalCompare(BaseModel):
    version: str
    threshold: float
    priority: str
    recommended: str | None = None
    rule: str = ""
    rows: list[CompareRow]


class FailedTrial(BaseModel):
    scenario: str
    suite: str
    target: str | None = None
    stage: str | None = None
    fc: list[str] = Field(default_factory=list, description="lớp lỗi mắc phải (FC01–FC08)")
    scope: dict[str, Any] = Field(default_factory=dict)
    label: str | None = Field(default=None, description="id / ood so với khoảng huấn luyện")


class ShelfLocalFailures(BaseModel):
    version: str
    model_id: str
    total: int
    failed: int
    fc_counts: dict[str, int]
    trials: list[FailedTrial]


class ImproveRangesRequest(BaseModel):
    version: str
    model_id: str
    scenario_ids: list[str] = Field(min_length=1, max_length=500)


class ImproveRanges(BaseModel):
    selected: int
    ranges: dict[str, list[float]]
    dataset_id: str | None = Field(default=None, description="dataset của checkpoint (gợi ý chọn ở bước Huấn luyện)")
    note: str = ""


class ShelfLocalMediaItem(BaseModel):
    """Một lượt đã quay (shelf_local_video.py): ảnh tóm tắt luôn có, video chỉ khi được lấy mẫu giữ lại."""

    run_id: str
    kind: str | None = None
    started: str | None = None
    scenario: str
    suite: str
    target: str | None = None
    success: bool = False
    cls: str = Field(description="success / lớp lỗi đầu tiên (FC01–FC08) / other: nhóm lấy mẫu")
    stage: str | None = None
    reason: str | None = Field(default=None, description="vì sao giữ video (mẫu của nhóm, xô vật, ...) hoặc vì sao không")
    video: str | None = Field(default=None, description="tên file video; null = không giữ (chỉ có ảnh tóm tắt)")
    thumb: str | None = Field(default=None, description="tên file ảnh tóm tắt 6 khung")
    video_url: str | None = Field(default=None, description="bản trên Hugging Face (media_hf.py): máy không có file thì phát từ đây")
    thumb_url: str | None = Field(default=None, description="ảnh tóm tắt trên Hugging Face")


class ShelfLocalMedia(BaseModel):
    items: list[ShelfLocalMediaItem] = Field(default_factory=list, description="mới nhất trước")
    videos: int = 0
    per_class: int = Field(description="số video giữ tối đa mỗi (suite, lớp lỗi) trên cùng khóa gộp")
    per_success: int = Field(description="số video giữ tối đa mỗi (suite, thành công)")


class ShelfLocalService(Protocol):
    def list_benchmarks(self) -> list[ShelfLocalBenchmark]: ...
    def submit_benchmark(self, req: ShelfLocalBenchmarkRequest) -> FlowJobSubmitted: ...
    def submit_screening(self, req: ShelfLocalScreeningRequest) -> FlowJobSubmitted: ...
    def submit_extend(self, req: ShelfLocalExtendRequest) -> FlowJobSubmitted: ...
    def submit_generate(self, req: ShelfLocalGenerateRequest) -> FlowJobSubmitted: ...
    def list_runs(self, version: str | None, split: str | None, model_id: str | None) -> list[ShelfLocalRun]: ...
    def results(self, version: str, split: str, model_id: str | None, threshold: float) -> ShelfLocalResult: ...
    def pooled(self, version: str, split: str, model_id: str | None, threshold: float) -> dict[str, Any]: ...
    def parent_of(self, model_id: str) -> str | None: ...
    def dev_trial_records(self, version: str, model_id: str) -> list[tuple[str, dict[str, Any]]]: ...
    def submit_final_test(self, req: ShelfLocalFinalTestRequest, user: str | None) -> FlowJobSubmitted: ...
    def submit_jetson(self, model_id: str, episodes: int = 20) -> FlowJobSubmitted: ...
    def final_test(self, version: str, model_id: str) -> ShelfLocalFinalTest | None: ...
    def media(self, version: str, split: str, model_id: str | None) -> ShelfLocalMedia: ...
    def media_file(self, version: str, split: str, model_id: str | None, run_id: str, name: str) -> Path: ...
    def retire_benchmark(self, version: str, user: str | None) -> list[ShelfLocalBenchmark]: ...
    def retrain_proposal(self, version: str, model_id: str, threshold: float) -> RetrainProposal: ...
    def submit_retrain(self, req: RetrainRequest) -> RetrainPlan: ...
    def retrain_plan(self, plan_id: str) -> RetrainPlan: ...
    def regression(self, version: str, split: str, base_model_id: str | None, model_id: str,
                   threshold: float) -> ShelfLocalRegression: ...
    def submit_train_plan(self, req: ShelfLocalTrainRequest) -> RetrainPlan: ...
    def list_plans(self) -> list[RetrainPlan]: ...
    def pool_status(self) -> ShelfLocalPool: ...
    def submit_dataset(self, req: ShelfLocalDatasetRequest) -> FlowJobSubmitted: ...
    def submit_train_job(self, req: ShelfLocalTrainJobRequest, owner_email: str | None = None) -> int: ...
    def filter_preview(self, req: FilterPreviewRequest) -> FilterPreview: ...
    def compare(self, version: str, threshold: float, priority: str) -> ShelfLocalCompare: ...
    def failures(self, version: str, model_id: str) -> ShelfLocalFailures: ...
    def improve_ranges(self, req: ImproveRangesRequest) -> ImproveRanges: ...
    def submit_pool(self, req: ShelfLocalPoolRequest) -> FlowJobSubmitted: ...
    def submit_rescore(self, req: ShelfLocalRescoreRequest) -> FlowJobSubmitted: ...
