"""Schema của Training app (ADR-012) — hợp đồng API giữa backend và frontend.

Vì sao tồn tại: frontend Next.js sinh type TypeScript từ OpenAPI của các schema
này (`apps/ai-frontend`, `pnpm gen:api`). Đổi field ở đây là đổi hợp đồng →
PR phải được Long duyệt, và frontend sinh lại type.

Shape giữ y như endpoint gốc của `apps/Training-Management-Server` (cùng
đường dẫn, cùng field) để frontend chạy được với cả backend cũ lẫn mới.

`DatasetRepository` là cổng (port) mà tầng `services` hiện thực; `api` chỉ
biết Protocol này, không import `services` (ADR-009). `main.py` gắn bản
hiện thực vào app khi khởi động.
"""

from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StudioUnavailableError(Exception):
    """Thiếu cấu hình, chưa có DB riêng hoặc DB sai → route trả HTTP 503.

    Hai câu cho hai người đọc (chốt 17/11, `src/STUDIO_DB.md`):
    - `str(exc)`: câu đầy đủ cho **host** (đường dẫn, lý do, lệnh tạo DB). Chỉ ghi vào log máy chủ, không trả cho client.
    - `public_message`: câu cho **người dùng**, chỉ có mã lỗi (`code`, vd `STUDIO_DB_PATH_NOT_FOUND`), không có đường dẫn.

    Đặt ở `models` để `api` bắt được mà không import `services` (ADR-009).
    """

    def __init__(self, message: str, code: str = "STUDIO_DB_PATH"):
        super().__init__(message)
        self.code = code

    @property
    def public_message(self) -> str:
        return (
            f"Backend Training chưa sẵn sàng (mã {self.code}). "
            "Báo người vận hành máy chủ; chi tiết ghi trong log máy chủ."
        )


class DataCheck(BaseModel):
    """Kết quả kiểm dữ liệu của một dataset (thống kê chuẩn hóa meta/stats.json), dùng trong cổng 1.

    Theo Khoa (gộp dev 17/11, spec FR-007b): có trên danh sách / chi tiết dataset (`data_check`), cổng 1 dùng cùng luật,
    và `POST /api/jobs/train` từ chối dataset không đạt (400).
    """

    status: Literal["pass", "fail"]
    label: str = Field(description="Nhãn ngắn để hiện trên bảng")
    reason: str
    next_step: str | None = None


class BestValidation(BaseModel):
    """Checkpoint có val loss thấp nhất trong các run cùng loại model đã train trên một dataset (kết quả job `validate`)."""

    val_loss: float
    run: str
    model_type: str | None = None
    checkpoint: str | None = None
    validation: str | None = Field(default=None, description="bộ đã chấm: bộ validation đi cùng, hoặc chính dataset (giữ lại)")
    holdout: float | None = Field(default=None, description="phần episode giữ lại khi chấm trên chính dataset")


class DatasetFeature(BaseModel):
    key: str
    kind: Literal["video", "vector"]
    shape: list[int]
    sensors: list[str] | None = None
    derived_from: list[str] | None = None
    generator: str | None = None
    root_sensors: list[str]
    unknown_source: bool = False


class DatasetSummary(BaseModel):
    """Một dataset LeRobot đã lập chỉ mục (một dòng bảng `dataset`)."""

    id: str
    path: str | None = None
    robot_id: str | None = None
    task_id: str | None = None
    robot_type: str | None = None
    status: str | None = Field(default=None, description="ok / superseded / deprecated")
    note: str | None = None
    episodes: int | None = None
    frames: int | None = None
    fps: float | None = None
    n_tasks: int | None = None
    state_dim: int | None = None
    action_dim: int | None = None
    cameras: list[str] | None = None
    features: list[DatasetFeature] | None = None
    sensors: dict[str, dict] | None = None
    size_bytes: int | None = None
    video_files: int | None = None
    data_check: DataCheck | None = Field(default=None, description="Kiểm tra dữ liệu do backend tính (FR-007b, Khoa)")
    # ADR-015: từ meta/studio.json do job sinh dữ liệu ghi; None = không rõ (dataset cũ / sinh bằng script tay).
    split: Literal["train", "validation"] | None = Field(
        default=None, description="train: để huấn luyện; validation: để chọn checkpoint, không train. None = không rõ")
    seed_first: int | None = None
    seed_last: int | None = None
    randomize: bool | None = Field(default=None, description="sinh kèm domain randomization (ánh sáng / màu / camera)")
    base: str | None = Field(default=None, description="Bản clone: bộ gốc giữ data/ (motion) và videos/ (RGB, depth). "
                             "None = bộ gốc / dataset thường")
    best_validation: dict[str, BestValidation] | None = Field(
        default=None, description="Theo loại model (act / smolvla): val loss thấp nhất của các run đã train trên dataset "
        "này (job validate xong). Val loss của hai loại tính khác nhau, không so chéo. None = chưa có")


class TrainRunRef(BaseModel):
    """Lần huấn luyện đã dùng một dataset."""

    id: str
    model_type: str | None = None
    steps: int | None = None
    final_loss: float | None = None


class DatasetDetail(DatasetSummary):
    """Chi tiết dataset: thêm tên đặc trưng, thống kê chuẩn hóa, các run đã dùng."""

    feature_names: Any = None
    stats: Any = Field(default=None, description="Thống kê chuẩn hóa (meta/stats.json); thiếu thì kiểm tra tĩnh chặn")
    trained_runs: list[TrainRunRef] = Field(default_factory=list)
    coverage: dict[str, Any] | None = None


class DatasetRepository(Protocol):
    """Cổng đọc dataset — `services` hiện thực, `api` nhận qua DI."""

    def list_datasets(
        self, robot: str | None = None, task: str | None = None, include_old: bool = True
    ) -> list[DatasetSummary]: ...

    def get_dataset(self, dataset_id: str) -> DatasetDetail | None: ...


# =====================================================================================================================
# US1 — endpoint đọc (spec 001, contracts/api-endpoints.md #1–22). Field = cột bảng (data-model.md) + field tính thêm
# của `backend/app/main.py`; kiểu giữ như bản cũ trả (vd `hidden` là 0/1, không phải bool).
# =====================================================================================================================


class Health(BaseModel):
    ok: bool = True


class KindCount(BaseModel):
    kind: str | None = None
    n: int


class AssignmentRef(BaseModel):
    robot_id: str
    slot: str
    ref_id: str | None = None


class Overview(BaseModel):
    indexed_at: str | None = None
    counts: dict[str, int]  # luôn có (meta.counts của lần reindex gần nhất, chưa reindex thì {}); bắt buộc như Khoa
    evals_by_kind: list[KindCount] = Field(default_factory=list)
    dataset_bytes: int = 0
    latest_evals: list["EvalRun"] = Field(default_factory=list)
    assignments: list[AssignmentRef] = Field(default_factory=list)
    root: str | None = Field(default=None, description="Mốc gốc dữ liệu theo máy (metadata vận hành)")
    can_train: bool = False


class RobotAssets(BaseModel):
    urdf: str | None = None
    usd: str | None = None
    usd_ros: str | None = None


class RobotBase(BaseModel):
    """Một dòng bảng `robot` + 3 field asset tính thêm (`_assets` của bản cũ)."""

    id: str
    name: str | None = None
    kind: str | None = None
    status: str | None = None
    description: str | None = None
    state_dim: int | None = None
    action_dim: int | None = None
    cameras: list[str] = Field(default_factory=list)
    design_dir: str | None = None
    urdf: str | None = None
    usd: str | None = None
    usd_ros: str | None = None
    notes: str | None = None
    source: str | None = None
    hidden: int = 0
    assets: RobotAssets
    assets_complete: bool
    missing_assets: list[str]


class RobotSummary(RobotBase):
    """`GET /api/robots`: bỏ `embodiment`, thêm số lượng và slot đang gán."""

    n_datasets: int
    n_models: int
    assignment: dict[str, str | None] = Field(default_factory=dict)
    updated: str | None = Field(default=None, description="Lần thêm / sửa trên web gần nhất (robot_user); null = chưa sửa")
    in_scope: bool = Field(default=False, description="Thuộc phạm vi sản phẩm: chỉ cánh tay robot (kind = arm, PRD Non-goal 5; Khoa)")


class RobotFull(RobotBase):
    embodiment: Any = None
    in_scope: bool = Field(default=False, description="Thuộc phạm vi sản phẩm: chỉ cánh tay robot (kind = arm, PRD Non-goal 5; Khoa)")
    n_datasets: int | None = None
    n_models: int | None = None
    assignment: dict[str, str | None] = Field(default_factory=dict, description="slot (dataset / model) → id (Khoa)")


class DatasetForRobot(DatasetSummary):
    """Dataset trong chi tiết robot: có `feature_names`, kết quả kiểm tương thích, không có `stats`."""

    feature_names: Any = None
    compat: list[str] = Field(default_factory=list)


class ModelRow(BaseModel):
    """Một dòng bảng `model`."""

    id: str
    run_id: str | None = None
    checkpoint: str | None = None
    model_type: str | None = None
    dataset_id: str | None = None
    robot_id: str | None = None
    path: str | None = None
    state_dim: int | None = None
    action_dim: int | None = None
    cameras: list[str] = Field(default_factory=list)
    chunk_size: int | None = None
    n_action_steps: int | None = None
    status: str | None = Field(default=None, description="final / intermediate / custom / archived")
    size_bytes: int | None = None
    name: str | None = None
    notes: str | None = None
    source: str | None = None
    hidden: int = 0
    inputs: list[str] | None = None
    root_sensors: list[str] = Field(default_factory=list)
    generators: list[str] = Field(default_factory=list)
    unknown_inputs: list[str] = Field(default_factory=list)
    extra_dim: int | None = None
    sources: dict | None = None


class ModelForRobot(ModelRow):
    compat: list[str] = Field(default_factory=list)
    n_evals: int | None = None
    assigned_to: list[str] = Field(default_factory=list)


class TaskRow(BaseModel):
    """Dòng bảng `task` thô (levels / splits / seeds là chuỗi JSON), như chi tiết robot của bản cũ."""

    id: str
    name: str | None = None
    robot_id: str | None = None
    status: str | None = None
    description: str | None = None
    levels: str | None = None
    splits: str | None = None
    seeds: str | None = None
    sim_script: str | None = None
    in_scope: bool = Field(default=False, description="Thuộc phạm vi sản phẩm: chỉ cánh tay robot (kind = arm, PRD Non-goal 5; Khoa)")
    n_datasets: int | None = None
    n_evals: int | None = None


class AssignmentRow(BaseModel):
    robot_id: str
    slot: str
    ref_id: str | None = None
    note: str | None = None
    updated: str | None = None


class AssignmentHistoryRow(BaseModel):
    id: int
    robot_id: str | None = None
    slot: str | None = None
    ref_id: str | None = None
    note: str | None = None
    at: str | None = None


class RobotDetail(BaseModel):
    robot: RobotFull
    configured: Any = Field(default=None, description="Giá trị registry + chỉnh sửa người dùng (form sửa robot)")
    datasets: list[DatasetForRobot] = Field(default_factory=list)
    models: list[ModelForRobot] = Field(default_factory=list)
    tasks: list[TaskRow] = Field(default_factory=list)
    assignment: dict[str, AssignmentRow] = Field(default_factory=dict)
    history: list[AssignmentHistoryRow] = Field(default_factory=list)


class TaskCapabilities(BaseModel):
    """Năng lực đánh giá và cấu hình huấn luyện của một tác vụ (thay cho hardcode theo task_id)."""

    eval_kind: Literal["local_fc", "noise_set", "flow_check", "none"] = "none"
    supports_noise_set: bool = False
    supports_early_stop_e01: bool = False
    supports_dr_filter: bool = False
    supports_jetson: bool = False


class TaskSummary(BaseModel):
    """`GET /api/tasks`: levels / splits / seeds đã giải JSON, thêm số lượng."""

    id: str
    name: str | None = None
    robot_id: str | None = None
    status: str | None = None
    description: str | None = None
    levels: Any = None
    splits: Any = None
    seeds: Any = None
    sim_script: str | None = None
    n_datasets: int
    n_evals: int
    in_scope: bool = Field(default=False, description="Thuộc phạm vi sản phẩm: chỉ cánh tay robot (kind = arm, PRD Non-goal 5; Khoa)")
    capabilities: TaskCapabilities = Field(default_factory=TaskCapabilities)


class TrainRun(BaseModel):
    """Một dòng bảng `train_run` (`checkpoints` đã giải JSON, `finished` là bool hoặc null)."""

    id: str
    model_type: str | None = None
    dataset_id: str | None = None
    init: str | None = None
    steps: int | None = None
    batch_size: int | None = None
    finished: bool | None = None
    wall_hours: float | None = None
    peak_mem_gb: float | None = None
    final_loss: float | None = None
    loss_first: float | None = None
    checkpoints: list[str] = Field(default_factory=list)
    last_checkpoint: str | None = None
    command: str | None = None
    log: str | None = None
    source: str | None = None


class ModelForRun(ModelRow):
    """Model của một run (`GET /api/runs/{run_id}`): như bản cũ, thêm `n_evals`, `assigned_to` (Khoa)."""

    n_evals: int | None = None
    assigned_to: list[str] = Field(default_factory=list)


class RunDetail(TrainRun):
    models: list[ModelForRun] = Field(default_factory=list)
    evals: list["EvalRun"] = Field(default_factory=list)
    phase_sampling: dict[str, Any] | None = Field(default=None, description="spec 009: lấy mẫu theo khâu — `achieved` từ "
                                                  "outputs/<run>/phase_report.json; null = run không bật")


class LossCurve(BaseModel):
    run: str
    points: list[tuple[int, float]] = Field(default_factory=list, description="[[step, loss], ...], ≤ 400 điểm")


class TrainPoint(BaseModel):
    """Một dòng log huấn luyện (theo bước). Trường không có trong log thì null; episode / epoch suy từ bước khi log không ghi."""

    step: int
    episode: float | None = Field(default=None, description="Episode đã duyệt (ước lượng từ bước × batch / số frame mỗi episode)")
    epoch: float | None = None
    loss: float | None = None
    loss_ema: float | None = Field(default=None, description="Loss làm mượt (EMA 0,8)")
    convergence: float | None = Field(default=None, description="% loss giảm so với dòng log đầu, kẹp 0–100")
    accuracy: float | None = Field(default=None, description="Train accuracy (%) khi trainer ghi; không phải tỉ lệ thành công")
    grad_norm: float | None = None
    lr: float | None = None
    mem_gb: float | None = Field(default=None, description="VRAM trainer tự ghi vào log (GB)")


class TrainEvalPoint(BaseModel):
    """Kết quả eval trong sim của một checkpoint của run (bảng eval_run), đặt lên trục bước."""

    step: int | None
    episode: float | None = None
    tag: str
    kind: str | None = None
    split: str | None = None
    rate_pct: float = Field(description="Tỉ lệ thành công trong sim (%)")
    lo_pct: float | None = None
    hi_pct: float | None = None
    n: int | None = None
    k: int | None = None


class TrainMetricsSummary(BaseModel):
    current_step: int | None = None
    current_episode: float | None = None
    last_loss: float | None = None
    min_loss: float | None = None
    last_accuracy: float | None = None
    best_eval_pct: float | None = None


class TrainFinding(BaseModel):
    """Một nhận định tóm tắt biểu đồ huấn luyện, sinh bằng luật cố định từ chính các chuỗi số (không dùng LLM)."""

    key: Literal["no_data", "loss_drop", "convergence", "stability", "lr", "coverage", "checkpoint", "eval"]
    tone: Literal["good", "info", "warn"]
    text: str


class TrainMetrics(BaseModel):
    """`GET /api/runs/{id}/metrics`, `GET /api/jobs/{id}/metrics`: các chuỗi để vẽ sau (hoặc trong lúc) huấn luyện. Chuyển
    từ biểu đồ huấn luyện của app Training cũ (Dũng, PR #62): đọc log LeRobot, HuggingFace / GR00T và ACT gốc."""

    run: str | None
    dataset: str | None = None
    total_episodes: int | None = None
    total_frames: int | None = None
    effective_batch: int
    max_steps: int | None = None
    points: list[TrainPoint] = Field(default_factory=list, description="≤ 400 điểm (lấy mẫu đều, giữ điểm cuối)")
    eval_points: list[TrainEvalPoint] = Field(default_factory=list)
    summary: TrainMetricsSummary = Field(default_factory=TrainMetricsSummary)
    policy_check: dict[str, Any] | None = Field(
        default=None, description="studio_policy_check.json của run (GR00T: sai số trên episode giữ riêng, nghe lệnh)")
    findings: list[TrainFinding] = Field(
        default_factory=list, description="Nhận định theo luật, xếp theo mức quan trọng (dòng mô tả lấy vài mục đầu)")


class GpuStat(BaseModel):
    index: int
    name: str
    used_gib: float
    total_gib: float
    free_gib: float
    util_pct: float | None = None
    temp_c: float | None = None
    power_w: float | None = None


class GpuLive(BaseModel):
    """`GET /api/gpu-live`: một mẫu nvidia-smi; rỗng khi máy không có GPU NVIDIA."""

    ts: str
    gpu: GpuStat | None = None
    gpus: list[GpuStat] = Field(default_factory=list)


class ModelSummary(ModelRow):
    n_evals: int
    assigned_to: list[str] = Field(default_factory=list)
    updated: str | None = Field(default=None, description="Lần đăng ký / sửa trên web gần nhất (model_user); null = chưa sửa")
    val_loss: float | None = Field(
        default=None, description="Val loss của checkpoint này (job validate của run, results/validation/<run>.json); null = chưa chấm")


class ModelRunBrief(BaseModel):
    id: str
    model_type: str | None = None
    steps: int | None = None
    final_loss: float | None = None
    finished: int | None = Field(default=None, description="Giá trị thô của cột (0/1/null), như bản cũ")
    # Các cột còn lại của train_run (Khoa): frontend dùng như TrainRun; `finished` giữ giá trị thô như bản cũ.
    dataset_id: str | None = None
    init: str | None = None
    batch_size: int | None = None
    wall_hours: float | None = None
    peak_mem_gb: float | None = None
    loss_first: float | None = None
    checkpoints: list[str] = Field(default_factory=list)
    last_checkpoint: str | None = None
    command: str | None = None
    log: str | None = None
    source: str | None = None


class RobotFit(BaseModel):
    id: str
    name: str | None = None
    problems: list[str] = Field(default_factory=list)


class ModelDetail(BaseModel):
    model: ModelForRun
    evals: list["EvalRun"] = Field(default_factory=list)
    run: ModelRunBrief | None = None
    robots: list[RobotFit] = Field(default_factory=list)
    assigned_to: list[str] = Field(default_factory=list)


class EvalRun(BaseModel):
    """Một dòng bảng `eval_run` (số đọc từ `results/*.json`, không tính lại; `wilson_ok` = cờ khớp Wilson)."""

    tag: str
    kind: str | None = None
    model_id: str | None = None
    run_id: str | None = None
    checkpoint: str | None = None
    task_id: str | None = None
    level: int | None = None
    split: str | None = None
    n: int | None = None
    k: int | None = None
    rate: float | None = None
    lo: float | None = None
    hi: float | None = None
    complete: int | None = None
    exec_steps: int | None = None
    episode_seconds: float | None = None
    seed_first: int | None = None
    seed_last: int | None = None
    smooth: int | None = None
    infer_ms: float | None = None
    infer_ms_max: float | None = None
    vram_gib: float | None = None
    wall_seconds: float | None = None
    started: str | None = None
    policy_type: str | None = None
    file: str | None = None
    wilson_ok: int | None = None


class EvalConditions(BaseModel):
    seeds: list[int | None]
    episode_seconds: float | None = None


class CompareRow(EvalRun):
    comparable: bool
    conditions: EvalConditions


class EvalCompare(BaseModel):
    task: str
    kind: str
    rows: list[CompareRow] = Field(default_factory=list)
    reference_conditions: dict[str, EvalConditions] = Field(default_factory=dict)


class DesignDir(BaseModel):
    dir: str
    urdf: list[str] = Field(default_factory=list)
    usd: list[str] = Field(default_factory=list)


class EpisodeBrief(BaseModel):
    episode: int
    task: str | None = None
    length: int | None = None
    seconds: float | None = None


class EpisodeList(BaseModel):
    total: int
    offset: int
    episodes: list[EpisodeBrief] = Field(default_factory=list)


class EpisodeVideo(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    chunk: int | None = None
    file: int | None = None
    from_: float | None = Field(default=None, alias="from")
    to: float | None = None
    url: str
    available: bool


class EpisodeDetail(BaseModel):
    dataset: str
    episode: int
    task: str | None = None
    length: int | None = None
    fps: float | None = None
    seconds: float | None = None
    videos: dict[str, EpisodeVideo] = Field(default_factory=dict)
    has_data: bool
    feature_names: Any = None


class EpisodeSeries(BaseModel):
    frames: list[int] = Field(default_factory=list)
    state: list[list[float]] = Field(default_factory=list)
    action: list[list[float]] = Field(default_factory=list)


class JobSummary(BaseModel):
    """`GET /api/jobs`: không có `command`."""

    id: int
    can_resume: bool = False
    last_checkpoint: str | None = None
    type: str | None = None
    name: str | None = None
    status: str | None = Field(default=None, description="queued / running / succeeded / failed / cancelled / interrupted")
    params: dict[str, Any] = Field(default_factory=dict, description="Tham số job (JSON); kiểu như frontend của Khoa")
    gpu: bool = False
    pid: int | None = None
    log: str | None = None
    created: str | None = None
    started: str | None = None
    ended: str | None = None
    exit_code: int | None = None
    result: Any = None

    @field_validator("params", mode="before")
    @classmethod
    def _params_null_as_empty(cls, value: Any) -> Any:
        return {} if value is None else value  # DB lưu NULL (hiếm): trả {} thay vì lỗi


class JobDetail(JobSummary):
    command: Any = None


class JobLog(BaseModel):
    lines: list[str] = Field(default_factory=list)


class RateRange(BaseModel):
    """Số đo từ các lần chạy trước trên máy này: thấp nhất / trung vị / cao nhất và số lần chạy làm căn cứ."""

    n: int
    low: float
    median: float
    high: float


class TrainRate(RateRange):
    """Giây mỗi bước train của một robot + loại model (thời gian chạy thật / số bước, gồm cả lúc khởi động)."""

    robot_id: str | None
    model_type: str


class SimRate(RateRange):
    """Giây mỗi lượt sim của một tác vụ (thời gian job test sim / số lượt đã chạy; dừng sớm thì ít lượt hơn)."""

    task_id: str


class JobEstimates(BaseModel):
    """`GET /api/estimates`: căn cứ ước lượng thời gian job trước khi gửi. Không có số đo thì không có mục; Jetson chưa đo."""

    train_step_seconds: list[TrainRate]
    validate_minutes: RateRange | None
    sim_episode_seconds: list[SimRate]
    generate_episode_seconds: list[SimRate] = Field(default_factory=list)


class StudioReader(Protocol):
    """Cổng đọc DB riêng (US1) — `services.studio_repository` hiện thực."""

    def overview(self) -> Overview: ...
    def list_robots(self, include_hidden: bool = False) -> list[RobotSummary]: ...
    def get_robot(self, robot_id: str) -> RobotDetail | None: ...
    def list_tasks(self) -> list[TaskSummary]: ...
    def list_runs(self) -> list[TrainRun]: ...
    def get_run(self, run_id: str) -> RunDetail | None: ...
    def list_models(
        self, robot: str | None = None, only_final: bool = False, include_hidden: bool = False
    ) -> list[ModelSummary]: ...
    def get_model(self, model_id: str) -> ModelDetail | None: ...
    def list_evals(
        self,
        kind: str | None = None,
        model: str | None = None,
        task: str | None = None,
        level: int | None = None,
        split: str | None = None,
    ) -> list[EvalRun]: ...
    def compare_evals(self, task: str, level: int | None, kind: str) -> EvalCompare: ...
    def list_jobs(self) -> list[JobSummary]: ...
    def get_job(self, job_id: int) -> JobDetail | None: ...
    def design_dirs(self) -> list[DesignDir]: ...
    def estimates(self) -> JobEstimates: ...


class EpisodeReader(Protocol):
    """Cổng đọc episode / video của dataset LeRobot v3 — `services.studio_episodes` hiện thực."""

    def list_episodes(self, dataset_id: str, offset: int, limit: int, q: str | None) -> EpisodeList | None: ...
    def episode_detail(self, dataset_id: str, episode: int) -> EpisodeDetail | None: ...
    def series(self, dataset_id: str, episode: int) -> EpisodeSeries | None: ...
    def video_path(self, dataset_id: str, camera: str, chunk: int, file: int) -> Path | None: ...


# =====================================================================================================================
# US2 — quản lý robot / model và reindex (spec 001, contracts/api-endpoints.md #23–32). Body giữ field và mặc định như
# `backend/app/main.py`.
# =====================================================================================================================


class StudioInvalidError(ValueError):
    """Đầu vào sai, câu chữ cho người dùng → HTTP 400 (bản cũ: `manage.Invalid`)."""


class StudioConflictError(ValueError):
    """Trùng id → HTTP 409 (bản cũ: `manage.Conflict`)."""


class StudioIncompatibleError(Exception):
    """Gán dataset / model không tương thích robot → HTTP 409 `{"message": "Không tương thích", "problems": [...]}`."""

    def __init__(self, problems: list[str]):
        super().__init__("Không tương thích")
        self.problems = problems


# =====================================================================================================================
# Dùng chung với cổng 1 / review / pipeline (Khoa, roadmap D3; gộp từ nhánh dev 17/11). Không đổi hợp đồng của 34 route.
# =====================================================================================================================


class QuotaExceededError(Exception):
    """Vượt hạn mức GPU / số job của tài khoản người dùng phổ thông (ADR-027); `main` đổi thành HTTP 429."""


class StudioActionError(Exception):
    """Hành động bị từ chối (vd ghi quyết định duyệt sai vai trò); mang mã HTTP và câu cho người dùng.

    `api` đổi thành `HTTPException` y nguyên (`review_routes.py`).
    """

    def __init__(self, status_code: int, detail: Any):
        super().__init__(str(detail))
        self.status_code = status_code
        self.detail = detail


class RobotBody(BaseModel):
    id: str | None = None
    name: str | None = None
    kind: str | None = None
    status: str | None = None
    description: str | None = None
    state_dim: int | None = None
    action_dim: int | None = None
    cameras: list[str] | None = None
    design_dir: str | None = None
    urdf: str | None = None
    usd: str | None = None
    usd_ros: str | None = None
    notes: str | None = None


class AssignRequest(BaseModel):
    slot: str = Field(description='"dataset" | "model"')
    ref_id: str | None = Field(description="None = bỏ gán")
    note: str | None = None


class ModelBody(BaseModel):
    path: str | None = None
    name: str | None = None
    notes: str | None = None
    status: str | None = None
    robot_id: str | None = None
    dataset_id: str | None = None


class IdResult(BaseModel):
    id: str


class DeleteResult(BaseModel):
    result: str = Field(description="removed (mục tự tạo) / removed_with_files (robot tải lên từ web, đã xóa cả design/<id>) / hidden (mục có sẵn, khôi phục được)")
    note: str


class AssignResult(BaseModel):
    ok: bool = True


class ReindexResult(BaseModel):
    seconds: float
    counts: dict[str, int]


class StudioIndexer(Protocol):
    def reindex(self) -> ReindexResult: ...


class StudioManager(Protocol):
    """`None` = không tìm thấy (route trả 404 với `detail` của bản cũ)."""

    def create_robot(self, data: dict[str, Any]) -> str: ...
    def update_robot(self, robot_id: str, patch: dict[str, Any]) -> str | None: ...
    def delete_robot(self, robot_id: str) -> str | None: ...
    def restore_robot(self, robot_id: str) -> str | None: ...
    def assign(self, robot_id: str, slot: str, ref_id: str | None, note: str | None) -> bool | None: ...
    def register_model(self, data: dict[str, Any]) -> str: ...
    def update_model(self, model_id: str, patch: dict[str, Any]) -> str | None: ...
    def delete_model(self, model_id: str) -> str | None: ...
    def restore_model(self, model_id: str) -> str | None: ...


class LossCurveReader(Protocol):
    def loss_curve(self, run_id: str) -> LossCurve: ...


class TrainMetricsReader(Protocol):
    def run_metrics(self, run_id: str, checkpoint_step: int | None = None) -> TrainMetrics: ...

    def job_metrics(self, job_id: int) -> TrainMetrics | None: ...


class GpuTelemetry(Protocol):
    def sample(self, gpu_id: str | None = None) -> GpuLive: ...


class JobLogReader(Protocol):
    def tail_log(self, job_id: int, tail: int) -> JobLog: ...


# ------------------------------------------------------------------------------------------------ US3: job huấn luyện
class TrainJobRequest(BaseModel):
    """`POST /api/jobs/train` — hỗ trợ cả tham số cơ bản và chọn mode_id / modules / params / gpu_id / target."""

    dataset_id: str
    inputs: list[str] | None = None
    model_type: str = "act"
    steps: int | None = None
    batch_size: int | None = None
    run_name: str
    mode_id: str | None = None
    modules: dict[str, bool] | None = None
    params: dict[str, Any] | None = None
    gpu_id: str | None = None
    init_model_id: str | None = Field(
        default=None, description="Huấn luyện tiếp từ checkpoint này (ADR-016); null = từ đầu (ACT) / từ base (SmolVLA)")
    validation_dataset_id: str | None = Field(
        default=None,
        description="Bộ validation đi cùng: không dùng để train; train xong, job `validate` chấm mọi checkpoint trên bộ "
                    "này (kết quả của run, để chọn checkpoint đưa đi test sim). null = không chấm")
    validation_holdout: float | None = Field(
        default=None, gt=0, le=0.3,
        description="Không có bộ validation đi cùng: giữ lại phần này của episode (rải đều trên dataset), không train "
                    "trên đó; train xong job `validate` chấm checkpoint trên phần giữ lại. Không dùng chung với "
                    "validation_dataset_id")
    target: Literal["runner", "colab", "local"] = Field(
        default="runner",
        description="Nơi chạy huấn luyện: 'runner' (GPU Runner cá nhân / lab / Colab, kể cả máy local) hoặc 'colab' (cũ); 'local': "
                    "hàng đợi của chính backend này, trên GPU của máy chạy web")
    runner_id: str | None = Field(
        default=None,
        description="Tùy chọn chỉ định đúng một GPU Runner; để trống để máy runner trống đầu tiên tự nhận")


class TrainPreviewRequest(BaseModel):
    """`POST /api/jobs/train/preview` — xem trước lệnh CLI, tham số mode và ước lượng VRAM trước khi bấm chạy."""

    dataset_id: str
    inputs: list[str] | None = None
    model_type: str = "act"
    steps: int | None = None
    batch_size: int | None = None
    run_name: str = "preview_run"
    mode_id: str | None = None
    modules: dict[str, bool] | None = None
    params: dict[str, Any] | None = None
    gpu_id: str | None = None
    init_model_id: str | None = None
    target: Literal["runner", "colab", "local"] = "runner"


class JobSubmitted(BaseModel):
    id: int


class JobCancelResult(BaseModel):
    status: str = Field(description="cancelled (job chờ) / cancelling (job đang chạy) / saving_and_stopping (WSL GR00T) / trạng thái hiện tại nếu đã xong")


class JobRunner(Protocol):
    """Hàng đợi job của Training app (US3).

    `submit_train`: đầu vào sai → `StudioInvalidError` (400); trùng run đang chờ / chạy → `StudioConflictError` (409);
    chưa có DB → `StudioUnavailableError` (503), không ghi job. `cancel`: `None` = không có job (404).
    """

    def can_train(self) -> bool: ...
    def submit_train(self, dataset_id: str, model_type: str, steps: int | None = None, batch_size: int | None = None,
                     run_name: str = "", init_model_id: str | None = None, validation_dataset_id: str | None = None,
                     validation_holdout: float | None = None, extra_params: dict[str, Any] | None = None,
                     target: str = "runner", mode_id: str | None = None,
                     modules: dict[str, bool] | None = None, params: dict[str, Any] | None = None,
                     gpu_id: str | None = None, inputs: list[str] | None = None) -> int: ...
    def preview_train(self, dataset_id: str, model_type: str = "act", steps: int | None = None,
                      batch_size: int | None = None, run_name: str = "preview_run", mode_id: str | None = None,
                      modules: dict[str, bool] | None = None, params: dict[str, Any] | None = None,
                      gpu_id: str | None = None, init_model_id: str | None = None,
                      target: str = "runner", inputs: list[str] | None = None) -> dict[str, Any]: ...
    def submit_export_bundle(self, *, model_id: str, bundle_id: str, version: str,
                             robot_id: str = "yellowarm_orca_dual", sim_namespace: str = "yellowarm_sim",
                             exec_steps: int = 16, cameras: str | None = None, dataset_id: str | None = None,
                             gpu_id: str | None = None, overwrite: bool = False) -> tuple[int, str]: ...
    def submit_prepare_groot(self, dataset_id: str) -> int: ...

    def install_groot_weights(self, archive: str, component: str) -> None: ...

    def append_groot_weights(self, part: str, component: str, upload_id: str, offset: int, total: int) -> int: ...
    def submit_resume(self, jid: int, batch_size: int | None = None,
                      steps: int | None = None) -> tuple[int, dict[str, Any]]: ...
    def cancel(self, job_id: int) -> str | None: ...


# EvalRun khai sau Overview / RunDetail / ModelDetail: dựng lại để Pydantic nhận tham chiếu dạng chuỗi.
for _model in (Overview, RunDetail, ModelDetail):
    _model.model_rebuild()


class RobotUploadResult(BaseModel):
    """`POST /api/robots/upload` (spec 006 bổ sung): robot mới từ gói mô tả (URDF + mesh, USD nếu có)."""

    id: str
    design_dir: str = Field(description="Thư mục trong design/ chứa gói đã giải nén")
    urdf: str
    usd: str | None = Field(default=None, description="Null: chưa có USD, robot chưa chạy được trong sim")
    joints: int = Field(description="Số khớp chuyển động (revolute / prismatic / continuous) đọc từ URDF")
    files: int
    skipped: list[str] = Field(default_factory=list, description="File không thuộc loại được giữ (bỏ qua)")
    missing_meshes: list[str] = Field(default_factory=list, description="Mesh URDF tham chiếu mà gói không có")
    warnings: list[str] = Field(default_factory=list)


class LineageCheckpoint(BaseModel):
    """Một checkpoint trong dòng huấn luyện (ADR-016)."""

    model_id: str
    checkpoint: str | None = None
    status: str | None = Field(default=None, description="final / intermediate / custom")


class LineageRun(BaseModel):
    """Một lần huấn luyện trong dòng: từ đầu / từ base, hoặc huấn luyện tiếp từ `parent_model_id`."""

    run_id: str | None = Field(default=None, description="Null: model đăng ký tay, không thuộc run nào")
    model_type: str | None = None
    dataset_id: str | None = None
    steps: int | None = None
    batch_size: int | None = None
    finished: bool | None = None
    wall_hours: float | None = None
    final_loss: float | None = None
    init: str | None = Field(default=None, description="Điểm bắt đầu như run ghi (scratch, base, đường dẫn checkpoint)")
    parent_model_id: str | None = Field(default=None, description="Checkpoint cha khi huấn luyện tiếp")
    parent_source: Literal["auto", "manual"] | None = Field(
        default=None, description="auto: nhận ra từ điểm bắt đầu của run; manual: người dùng gắn tay")
    checkpoints: list[LineageCheckpoint] = Field(default_factory=list)


class LineageSummary(BaseModel):
    """`GET /api/lineages`: một model = một dòng huấn luyện (run gốc + run huấn luyện tiếp, ADR-016)."""

    id: str = Field(description="Id run gốc; model đăng ký tay không thuộc run: id model")
    name: str | None = Field(default=None, description="Tên hiển thị đặt tay (`lineages.json`); null = hiện id")
    model_type: str | None = None
    robot_id: str | None = None
    run_ids: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    n_checkpoints: int = 0
    latest_model_id: str | None = Field(default=None, description="Checkpoint cuối của run mới nhất trong dòng")


class LineageDetail(LineageSummary):
    runs: list[LineageRun] = Field(default_factory=list, description="Theo thứ tự: run gốc rồi các run huấn luyện tiếp")


class LineageReader(Protocol):
    """Dòng huấn luyện (ADR-016). Lỗi: `LookupError` 404, `StudioInvalidError` 400, `StudioUnavailableError` 503."""

    def list(self) -> list[LineageSummary]: ...
    def get(self, lineage_id: str) -> LineageDetail | None: ...
    def of_model(self, model_id: str) -> str | None: ...
    def set_parent(self, run_id: str, model_id: str | None) -> LineageDetail | None: ...


class RunParentRequest(BaseModel):
    """`PUT /api/runs/{run_id}/parent`: gắn tay checkpoint cha cho run chạy ngoài web; null = bỏ gắn tay."""

    model_id: str | None = None


class TaskCreateRequest(BaseModel):
    """`POST /api/tasks`: tác vụ mới do người dùng khai (chưa có sim; chạy được kiểm tra dữ liệu, huấn luyện, kiểm tra tĩnh)."""

    id: str = Field(min_length=3, max_length=48, pattern=r"^[a-z0-9][a-z0-9_]{2,47}$")
    name: str = Field(min_length=2, max_length=120)
    robot_id: str = Field(min_length=1, max_length=64)
    description: str | None = Field(default=None, max_length=2000)


class TaskCreator(Protocol):
    def create(self, req: TaskCreateRequest) -> TaskSummary: ...
    def known_ids(self) -> set[str]: ...


class DatasetUploadResult(BaseModel):
    """`POST /api/datasets/upload`: dataset LeRobot v3 tải lên, đã kiểm và lập chỉ mục (ADR-015)."""

    id: str
    task_id: str
    split: Literal["train", "validation"]
    episodes: int | None = None
    frames: int | None = None
    files: int
    skipped: list[str] = Field(default_factory=list, description="File không thuộc dataset LeRobot (bỏ qua)")
    data_check: DataCheck | None = None
    warnings: list[str] = Field(default_factory=list)


class DatasetUploader(Protocol):
    """Tải dataset lên. Lỗi: `StudioInvalidError` 400, `StudioConflictError` 409, `StudioUnavailableError` 503."""

    max_bytes: int

    def incoming_path(self) -> str: ...
    def upload(self, src_path: str, *, dataset_id: str, task_id: str, split: str,
               synthetic: bool) -> DatasetUploadResult: ...


class DatasetCloneRequest(BaseModel):
    id: str = Field(min_length=3, max_length=80, description="id của bản clone")


class DatasetClone(BaseModel):
    """Bản clone: `meta/` riêng (prompt), `data/` (motion) và `videos/` (RGB, depth) là link tới bộ gốc."""

    id: str
    base: str = Field(description="bộ gốc giữ data/ và videos/")
    source: str = Field(description="dataset được clone (bộ gốc hoặc một clone khác)")
    tasks: int


class DatasetTask(BaseModel):
    task_index: int
    task: str
    episodes: int = Field(default=0, description="số episode dùng task_index này")


class DatasetTasks(BaseModel):
    id: str
    base: str | None = Field(default=None, description="bộ gốc nếu đây là bản clone")
    editable: bool = Field(description="chỉ bản clone sửa được prompt; bộ gốc giữ nguyên")
    tasks: list[DatasetTask]


class DatasetTaskEdit(BaseModel):
    task_index: int
    task: str = Field(min_length=1, max_length=500)


class DatasetTasksUpdate(BaseModel):
    tasks: list[DatasetTaskEdit] = Field(min_length=1)


class DatasetCloner(Protocol):
    """Clone dataset / sửa prompt. Lỗi: `StudioInvalidError` 400, `StudioConflictError` 409."""

    def clone(self, source_id: str, new_id: str) -> DatasetClone: ...
    def tasks(self, dataset_id: str) -> DatasetTasks: ...
    def set_tasks(self, dataset_id: str, edits: dict[int, str]) -> DatasetTasks: ...
    def delete(self, dataset_id: str) -> None: ...


class RobotUploader(Protocol):
    """Thêm robot từ gói mô tả. Lỗi: `StudioInvalidError` 400, `StudioConflictError` 409, `StudioUnavailableError` 503."""

    max_bytes: int

    def incoming_path(self) -> str: ...
    def upload(self, src_path: str, *, robot_id: str, name: str | None, kind: str | None, description: str | None,
               filename: str | None = None, urdf: str | None = None, usd: str | None = None,
               state_dim: int | None = None, action_dim: int | None = None,
               cameras: list[str] | None = None) -> RobotUploadResult: ...
