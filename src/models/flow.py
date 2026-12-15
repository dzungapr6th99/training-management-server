"""Chạy cả luồng từ web (spec 005): sinh dữ liệu, test sim, cổng 2 trên Jetson (tùy chọn), trạng thái thiết bị."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, Field, model_validator

FLOW_TASKS = ("dual_orca_pick", "dual_orca_shop")
# Mã món (`combine_datasets.py --item-code`): 4 số one-hot nối vào cuối state, theo thứ tự này (ITEMS của
# add_item_onehot.py). Không phải khớp của robot: kiểm tra tĩnh bỏ chúng ra trước khi so với robot / embodiment.
ITEM_CODE_NAMES = ("item_chips", "item_cola", "item_soda", "item_teddy")


def split_item_code(names: list[str]) -> tuple[list[str], bool]:
    """(tên cột state không có mã món, có mã món hay không). Chỉ nhận đúng 4 tên ở cuối, đúng thứ tự."""
    n = len(ITEM_CODE_NAMES)
    if len(names) > n and tuple(names[-n:]) == ITEM_CODE_NAMES:
        return list(names[:-n]), True
    return list(names), False
NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{2,59}$"
SET_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$"  # như các bộ đã có: v1, shop_v3


class GenerateJobRequest(BaseModel):
    """`POST /api/jobs/generate`: hai worker Isaac, mỗi worker `clean` episode sạch rồi `dart` episode có nhiễu DART."""

    task_id: Literal["dual_orca_pick", "dual_orca_shop"]
    set_name: str = Field(pattern=SET_PATTERN, description="tên bộ: dataset thành dual_orca_pick_<set>_all")
    clean: int = Field(default=70, ge=1, le=500, description="episode sạch mỗi worker")
    dart: int = Field(default=30, ge=0, le=500, description="episode có nhiễu DART mỗi worker")
    seed_range: Literal["train", "validation"] = Field(
        default="train", description="train: seed 0–39 999; validation: 50 000–99 999 (test 100 000+ để dành cho test). "
                                     "Trong dải, app tự chọn khối seed chưa dùng (không lặp bố cục của bộ trước)")
    randomize: bool = Field(default=False, description="domain randomization mỗi episode (chỉ task shop)")


class ShelfGenerateJobRequest(BaseModel):
    """`POST /api/jobs/generate-shelf`: bước Chuẩn bị của luồng shelf picking. Expert trong sim ghi `demos` lượt thành công,
    mỗi lượt có giá trị thay đổi cảnh rút trong khoảng train của bốn nhóm (trục 0–100, map-v1)."""

    name: str = Field(pattern=SET_PATTERN, description="tên bộ: dataset thành franka_shelf_<name>")
    demos: int = Field(default=300, ge=10, le=1000, description="số demo thành công cần ghi")
    seed_range: Literal["train", "validation"] = Field(
        default="train", description="train: seed 0–39 999; validation: 50 000–99 999 (test 100 000+ để dành). App tự chọn "
                                     "khối seed chưa dùng")
    ranges: dict[str, tuple[float, float]] = Field(
        description="khoảng train mỗi nhóm: visual, spatial, geometry, physical → [lo, hi] trên trục 0–100")
    preset: str | None = Field(default=None, max_length=40, description="preset đã chọn ở Chuẩn bị (chỉ để ghi lại)")


class ShelfBenchmarkRequest(BaseModel):
    """`POST /api/shelf/benchmarks`: sinh một split của kịch bản cố định (manifest) bằng sim; phiên bản không ghi đè."""

    version: str = Field(pattern=r"^v[0-9]{1,3}$", description="v1, v2…")
    split: Literal["dev", "test"] = "dev"
    per_suite: int = Field(default=20, ge=2, le=200, description="số kịch bản khả thi mỗi suite (Đạt: dev 20, test 81)")
    suites: list[str] | None = Field(default=None, description="Danh sách suite cần sinh (bỏ trống = sinh tất cả)")


class ShelfEvalRequest(BaseModel):
    """`POST /api/shelf/evals`: chạy split dev của một benchmark với một checkpoint, hoặc expert (model_id rỗng) làm mốc.
    Split test chỉ chạy qua Final Test (cam kết trước)."""

    benchmark: str = Field(pattern=r"^v[0-9]{1,3}$")
    model_id: str | None = None
    suites: list[str] = Field(default_factory=list, description="rỗng = mọi suite có trong manifest")
    early_stop_e01: bool = Field(default=False, description="chạy E01 trước; nếu không đạt ngưỡng thì dừng sớm")


class ShelfFinalTestRequest(BaseModel):
    """`POST /api/shelf/final-test`: cam kết rồi chạy Final Test một lần cho checkpoint trên benchmark (đề xuất của Đạt)."""

    benchmark: str = Field(pattern=r"^v[0-9]{1,3}$")
    model_id: str
    threshold: float = Field(ge=1, le=100, description="ngưỡng SR chung (%), đặt trước, không đổi theo kết quả")
    reason: str = Field(default="", max_length=2000, description="bắt buộc ≥ 15 ký tự khi còn suite dev chưa Đạt")
    confirmations: list[bool] = Field(description="ba xác nhận: chọn model cuối; hiểu selection bias; không dùng Final "
                                                  "Test để chọn checkpoint khác")


class ShelfSuiteResult(BaseModel):
    suite: str
    state: Literal["pass", "fail", "inconclusive", "incomplete", "unsupported"]
    k: int
    n: int
    planned: int
    rate: float | None = None
    lo: float | None = None
    hi: float | None = None
    handoffs: int | None = None
    wrong_item: int | None = None
    dropped: int | None = None
    dragged: int | None = None
    time_to_place_median_s: float | None = None
    missed_grasp: int | None = Field(default=None, description="FC02: đóng kẹp ở kệ nhưng không giữ được món cần lấy")
    extraction_failure: int | None = Field(default=None, description="FC03: đã giữ món trong ô nhưng không đưa ra khỏi kệ")
    tilted: int | None = Field(default=None, description="FC06 (phần lật): món khác bị lật quá ngưỡng")
    placement_failure: int | None = Field(default=None, description="FC07: thả trên thùng nhưng món không nằm yên trong thùng")
    by_label: dict[str, dict[str, int]] = Field(default_factory=dict, description="id / ood / test / unknown → k, n")


class ShelfEvalSummary(BaseModel):
    benchmark: str
    split: Literal["dev", "test"]
    label: str = Field(description="model_id, hoặc 'expert'")
    threshold: float = Field(description="tỉ lệ 0–1")
    final: bool = False
    frozen: dict | None = Field(default=None, description="bản ghi cam kết (Final Test)")
    suites: list[ShelfSuiteResult]
    passed: int
    supported: int
    nominal_rate: float | None = None
    perturbed_rate: float | None = None
    robustness_delta: float | None = None
    overall_rate: float | None = None
    overall_lo: float | None = None
    overall_hi: float | None = None
    infer_ms_mean: float | None = None
    infer_ms_p95: float | None = None
    vram_peak_gib: float | None = None
    gpu_s_per_success: float | None = None
    cost_per_success_usd: float | None = None
    config_hash: str | None = None
    outcome: Literal["pass", "pass_partial", "fail", "inconclusive"]
    records: int


class ShelfCompareRow(BaseModel):
    label: str
    model_id: str | None = None
    model_type: str | None = None
    is_baseline: bool = False
    passed: int
    supported: int
    nominal_rate: float | None = None
    perturbed_rate: float | None = None
    robustness_delta: float | None = None
    overall_rate: float | None = None
    overall_lo: float | None = None
    overall_hi: float | None = None
    infer_ms_mean: float | None = None
    infer_ms_p95: float | None = None
    vram_peak_gib: float | None = None
    gpu_s_per_success: float | None = None
    cost_per_success_usd: float | None = None
    config_hash: str | None = None
    outcome: Literal["pass", "pass_partial", "fail", "inconclusive"]
    records: int
    pareto_speed: bool = False
    pareto_vram: bool = False


class ShelfCompareResponse(BaseModel):
    benchmark: str
    priority: Literal["success", "speed", "memory", "cost"] = "success"
    recommended: str | None = None
    rule: str = ""
    rows: list[ShelfCompareRow]


class RolloutEvent(BaseModel):
    t: int
    kind: str
    detail: str


class RolloutPhase(BaseModel):
    name: str
    start_t: int
    end_t: int


class RolloutAnnotation(BaseModel):
    scenario: str
    suite: str
    target: str | None = None
    stage: str
    failure_type: str
    explanation: str
    mode: Literal["rule", "llm"] = "rule"
    scope: dict[str, float | None] = Field(default_factory=dict)
    events: list[RolloutEvent] = Field(default_factory=list)
    phases: list[RolloutPhase] = Field(default_factory=list)
    has_trace: bool = False


class ShelfAnnotationsResponse(BaseModel):
    benchmark: str
    model_id: str | None = None
    label: str
    total_records: int
    failed_count: int
    failure_counts: dict[str, int] = Field(default_factory=dict)
    annotations: list[RolloutAnnotation]


class ShelfCurateRequest(BaseModel):
    benchmark: str = Field(pattern=r"^v[0-9]{1,3}$")
    scenario_ids: list[str] = Field(min_length=1, max_length=200)
    name: str = Field(pattern=SET_PATTERN, description="tên bộ dataset nhắm đích (franka_shelf_<name>)")
    demos: int = Field(default=100, ge=10, le=1000)
    submit: bool = Field(default=False, description="True: gửi luôn job sinh demo ở dải train; False: chỉ trả khoảng")


class ShelfCurateResponse(BaseModel):
    benchmark: str
    selected_count: int
    ranges: dict[str, tuple[float, float]]
    dataset_name: str
    job: FlowJobSubmitted | None = None


class ShelfBenchmark(BaseModel):
    version: str
    retired: bool
    splits: dict[str, dict]


class ShelfEvaluated(BaseModel):
    benchmark: str
    split: Literal["dev", "test"]
    model_id: str | None = Field(default=None, description="None = expert (mốc so sánh)")
    label: str
    records: int


class ShelfStatus(BaseModel):
    """Tổng quan luồng shelf picking trong một lần gọi: benchmark, các lượt đã chạy (kèm model_id thật), bản ghi cam kết."""

    benchmarks: list[ShelfBenchmark]
    evaluated: list[ShelfEvaluated]
    frozen: list[dict]


class ShopkeeperGroup(BaseModel):
    sku: str
    side: str
    grasp: str
    valid: int
    success: int
    attempted: int


class ShopkeeperRun(BaseModel):
    name: str
    source: Literal["local", "jetson_legacy"]
    attempted: int
    valid: int
    success: int
    invalid: int
    malformed: int
    wilson95: tuple[float, float] | None
    reasons: dict[str, int]
    groups: list[ShopkeeperGroup]


class JobCase(BaseModel):
    """Một cảnh của job eval shop2 bằng bộ case, đọc lúc job đang chạy."""

    case: str
    kind: str
    target: str | None = None
    side: str | None = None
    state: Literal["waiting", "running", "done", "invalid"]
    success: bool | None = None
    placed: bool | None = Field(default=None, description="TwinBelt: món đúng nằm trên quầy trước")
    upright: bool | None = None
    clean: bool | None = Field(default=None, description="TwinBelt: đứng và không món nào khác bị xê dịch")
    failure: str | None = Field(default=None, description="lớp lỗi và nguyên nhân, kể cả lỗi phụ")
    wall_s: float | None = None
    video: bool = Field(default=False, description="đã có video: GET /api/jobs/{job_id}/cases/{case}/video?kind=")


class JobCases(BaseModel):
    total: int
    done: int
    success: int
    cases: list[JobCase]


Shop2Kind = Literal["single", "chain_expert", "chain_policy"]
BUNDLE_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,150}\.zip$"
CASES_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,150}\.json$"


class Shop2Bundle(BaseModel):
    """Bundle ZIP trong `<STUDIO_DATA_ROOT>/bundles` (đọc manifest.json bên trong)."""

    file: str
    id: str
    version: str
    family: str | None = None
    training_steps: int | None = None
    size_bytes: int


class Shop2CaseFile(BaseModel):
    """Bộ case FR2 (`shop2_sim.py --fr2-build`) trong `<STUDIO_DATA_ROOT>/eval`."""

    file: str
    made: str | None = None
    single: int
    chain: int
    items: list[str]


Shop2Capture = Literal["head", "head,outside", "off"]
Shop2Criterion = Literal["item", "grasp", "hold", "neighbors", "place", "finish"]
Shop2Suite = Literal["S01", "S02", "R2", "R3", "C1"]
Shop2Item = Literal["coca_cola", "pepsi", "lime_soda", "milk_carton", "snack_box", "yakult", "brown_coffee",
                    "water_bottle"]
BENCH_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,40}/(dev|test)$"


class Shop2Benchmark(BaseModel):
    """Một split benchmark shop2 (`shop2_sim.py --bench-build`) trong `<root>/benchmarks/shop2/<version>/<split>`."""

    name: str = Field(description="<version>/<split>, ví dụ v1/dev")
    version: str
    split: Literal["dev", "test"]
    made: str | None = None
    items: list[str]
    suites: dict[str, int] = Field(description="suite → số cảnh")
    about: dict[str, str] = Field(description="suite → mô tả")


class Shop2Inputs(BaseModel):
    """`GET /api/shopkeeper/fr2-inputs`: những gì form FR2 / cổng 2 bằng bundle chọn được."""

    bundles: list[Shop2Bundle]
    cases: list[Shop2CaseFile]
    benchmarks: list[Shop2Benchmark] = Field(default_factory=list)
    jetson_agent: bool = Field(description="máy này có STUDIO_JETSON_AGENT_URL (cổng 2 qua API upload của Jetson)")


class Shop2EvalOptions(BaseModel):
    """Quay lỗi và tiêu chí chấm của một lượt eval shop2."""

    capture: Shop2Capture | None = Field(
        default=None, description="quay ca lỗi từ đầu đến 5 giây sau lỗi và đưa kết quả vào Quản lý eval. Bỏ trống = head "
                                  "(camera đầu); head,outside thêm camera ngoài (tốn thêm VRAM); off = không quay")
    main_criteria: list[Shop2Criterion] | None = Field(
        default=None, description="tiêu chí chính: hỏng một cái là cảnh không đạt và dừng ngay. Bỏ trống = mọi tiêu chí")
    extra_criteria: list[Shop2Criterion] | None = Field(
        default=None, description="tiêu chí phụ (cần main_criteria): hỏng thì ghi lại, cảnh chạy tiếp và vẫn có thể đạt. "
                                  "Tiêu chí không nằm trong hai danh sách thì không chấm")

    @model_validator(mode="after")
    def _criteria(self):
        main, extra = self.main_criteria, self.extra_criteria or []
        if main is not None and not main or extra and not main:
            raise ValueError("cần ít nhất một tiêu chí chính")
        if len(set((main or []) + extra)) != len((main or []) + extra):
            raise ValueError("một tiêu chí chỉ được là chính hoặc phụ")
        return self


class Shop2BenchJobRequest(Shop2EvalOptions):
    """`POST /api/jobs/shop2-bench`: bundle chạy trên các suite đã chọn của một benchmark shop2, trên máy này (ONNX) hoặc
    trên Jetson (bundle đưa lên qua API upload). Kết quả: `results/shop2_bench_<label>.jsonl` + báo cáo `.md`."""

    bundle: str = Field(pattern=BUNDLE_PATTERN)
    benchmark: str = Field(pattern=BENCH_NAME_PATTERN, description="<version>/<split>")
    suites: list[Shop2Suite] = Field(min_length=1, max_length=5)
    items: list[Shop2Item] = Field(default_factory=list, description="rỗng = mọi món")
    arms: list[Literal["left", "right"]] = Field(default_factory=list, description="rỗng = cả hai tay")
    limit_per_suite: int = Field(default=0, ge=0, le=500, description="0 = mọi cảnh của suite")
    where: Literal["local", "jetson"] = "local"
    label: str | None = Field(default=None, pattern=NAME_PATTERN)


class Shop2BenchRun(BaseModel):
    """`GET /api/shopkeeper/bench-runs`: một lượt benchmark, tổng hợp + từng case (setup, prompt, lỗi, bước lỗi)."""

    name: str
    profile: str | None = None
    version: str | None = None
    transport: str | None = None
    benchmark: dict[str, str | None] = Field(default_factory=dict)
    cases: int
    valid: int
    success: int
    wilson95: tuple[float, float] | None
    suites: list[dict] = Field(description="[{suite, cases, success, early_stops, requests, sim_s_mean}]")
    item_arm: list[dict] = Field(description="[{item, side, requests, success}] trên mọi request")
    failures: list[dict] = Field(description="[{fc, name, step, count}]")
    rows: list[dict] = Field(description="từng case: setup, prompt từng request, kết quả, lớp lỗi, bước lỗi, nguyên nhân")
    report: str | None = Field(default=None, description="đường dẫn báo cáo Markdown (dưới data root)")


class SimTestJobRequest(Shop2EvalOptions):
    """`POST /api/jobs/simtest`: một model (`model_id`), hoặc ACT + coordinator của task shop (`routes`: món → model)."""

    task_id: Literal["dual_orca_pick", "dual_orca_shop", "shop2"]
    model_id: str | None = None
    routes: dict[str, str] = Field(default_factory=dict, description="shop: cola / soda / chips / teddy → model_id")
    episodes: Literal[10, 20, 50] = 20
    max_fails: int | None = Field(
        default=None, ge=0, description="dừng sớm khi số seed hỏng vượt số này (quy trình kiểm tra: episodes − min_pass); None = chạy hết")
    label: str | None = Field(default=None, pattern=NAME_PATTERN, description="tên hiển thị khi dùng routes")
    temporal_ensemble: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="ACT temporal ensembling (chỉ shop + routes): model dự đoán mỗi bước, hành động là trung bình có "
                    "trọng số exp(-m·i) của các chunk; 0 = tắt (chạy 10 bước mỗi lần dự đoán). Giá trị của ACT: 0.01")
    bundle: str | None = Field(
        default=None, pattern=BUNDLE_PATTERN,
        description="shop2: bundle ZIP (GR00T...) trong <data root>/bundles thay cho model_id; chạy bằng ONNX trên máy này")
    cases: str | None = Field(default=None, pattern=CASES_PATTERN,
                              description="shop2 + bundle: bộ case FR2 trong <data root>/eval")
    kinds: list[Shop2Kind] = Field(default_factory=lambda: ["single"], min_length=1, max_length=3,
                                   description="shop2 + bundle: loại lượt chạy trên bộ case")


class Gate2JobRequest(BaseModel):
    """`POST /api/jobs/gate2`: export bundle → deploy để đánh giá (chỉ namespace sim) → sim trên máy này, model trên Jetson.
    `shelfpicking_local_data` (Franka): một `model_id`, chạy lại các trial Noise Check (Dev) của nó (`episodes` đầu tiên)."""

    task_id: Literal["dual_orca_pick", "dual_orca_shop", "shelfpicking_local_data", "shop2"]
    model_id: str | None = None
    routes: dict[str, str] = Field(default_factory=dict)
    episodes: Literal[20, 50] = 50
    label: str | None = Field(default=None, pattern=NAME_PATTERN)
    bundle: str | None = Field(default=None, pattern=BUNDLE_PATTERN,
                               description="shop2: bundle ZIP đưa lên Jetson qua API upload (không SSH) rồi chạy bộ case")
    cases: str | None = Field(default=None, pattern=CASES_PATTERN, description="shop2: bộ case FR2 trong <data root>/eval")
    kinds: list[Shop2Kind] = Field(default_factory=lambda: ["single"], min_length=1, max_length=3)


class CombineJobRequest(BaseModel):
    """`POST /api/jobs/combine`: gộp các dataset LeRobot v3 thành một (không dùng GPU)."""

    dataset_ids: list[str] = Field(min_length=2, max_length=20)
    name: str = Field(pattern=SET_PATTERN, description="tên bộ: dataset thành dual_orca_pick_<name>_all")
    item_code: bool = Field(
        default=False, description="shop: thêm món (one-hot 4 số) vào state; cho một ACT dùng chung mọi món")


class FlowJobSubmitted(BaseModel):
    id: int
    name: str
    result: str = Field(description="đường dẫn kết quả, tương đối với STUDIO_DATA_ROOT")


class DeviceStatus(BaseModel):
    """`GET /api/device`: không trả host, user hay đường dẫn khóa (chỉ trạng thái)."""

    instance_role: Literal["lab", "local"]
    jetson_configured: bool
    device_label: str | None = None
    reachable: bool | None = Field(default=None, description="None: chưa cấu hình hoặc chưa kiểm")
    models: list[str] = Field(default_factory=list, description="id/version backend Jetson đang phục vụ")
    detail: str | None = None
    can_generate: bool = False
    can_simtest: bool = False


class FlowService(Protocol):
    """Cổng cho `api`. Lỗi: `StudioInvalidError` 400, `StudioConflictError` 409, `StudioUnavailableError` 503,
    `LookupError` 404."""

    def submit_generate(self, req: GenerateJobRequest) -> FlowJobSubmitted: ...
    def submit_generate_shelf(self, req: ShelfGenerateJobRequest) -> FlowJobSubmitted: ...
    def submit_shelf_benchmark(self, req: ShelfBenchmarkRequest) -> FlowJobSubmitted: ...
    def submit_shelf_eval(self, req: ShelfEvalRequest) -> FlowJobSubmitted: ...
    def submit_final_test(self, req: ShelfFinalTestRequest, user: str | None) -> FlowJobSubmitted: ...
    def retire_benchmark(self, version: str, user: str | None) -> ShelfBenchmark: ...
    def shelf_benchmarks(self) -> list[ShelfBenchmark]: ...
    def shelf_evals(self, model_id: str | None, threshold: float) -> list[ShelfEvalSummary]: ...
    def shelf_compare(self, benchmark: str, priority: str, threshold: float) -> ShelfCompareResponse: ...
    def shelf_annotations(self, benchmark: str, model_id: str | None, use_agent: bool) -> ShelfAnnotationsResponse: ...
    def curate_shelf_failures(self, req: ShelfCurateRequest) -> ShelfCurateResponse: ...
    def dataset_scope(self, dataset_id: str) -> dict: ...
    def shelf_status(self) -> ShelfStatus: ...
    def submit_combine(self, req: CombineJobRequest) -> FlowJobSubmitted: ...
    def submit_simtest(self, req: SimTestJobRequest) -> FlowJobSubmitted: ...
    def shopkeeper_runs(self) -> list[ShopkeeperRun]: ...
    def job_cases(self, job_id: int) -> JobCases: ...
    def job_case_video(self, job_id: int, case: str, kind: str) -> Path | None: ...
    def shop2_inputs(self) -> Shop2Inputs: ...
    def submit_gate2(self, req: Gate2JobRequest) -> FlowJobSubmitted: ...
    def submit_deploy_build(self, model_id: str) -> FlowJobSubmitted: ...
    def device_status(self, probe: bool = False) -> DeviceStatus: ...


class CiPipelineRequest(BaseModel):
    model_id: str
    benchmark: str = Field(default="v1", description="bộ thử dev của tác vụ (kịch bản với tác vụ có telemetry lỗi); "
                                                     "không có bộ này thì dùng bộ mới nhất")
    early_stop_e01: bool = True


class CiStageResult(BaseModel):
    status: str
    job_id: int | None = None
    detail: str = ""


class CiPipelineResponse(BaseModel):
    model_id: str
    static_check: CiStageResult
    noise_check: CiStageResult
    jetson_check: CiStageResult


class CiPipeline(Protocol):
    """CI 3 stage đầu (Static → Noise Dev → Jetson): một chỗ cho nút "Chạy đánh giá" trên web và tool của agent."""

    def run(self, req: CiPipelineRequest) -> CiPipelineResponse: ...
