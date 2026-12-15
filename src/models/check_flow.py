"""Quy trình kiểm tra (test flow) của một lần kiểm checkpoint: các bước, ngưỡng và cách dừng (màn "chọn quy trình" W1b).

Quy trình là dữ liệu, không nằm ẩn trong code: người dùng thấy từng ngưỡng trước khi chạy, và mỗi kết luận lưu bản sao
quy trình kiểm tra đã dùng (`id` + `version`), nên kết luận cũ vẫn đọc lại đúng khi quy trình đổi. Module này không import gì trong
`src` (ADR-009); phần tính kết luận nằm ở `src/services/verdict.py`.
"""
from typing import ClassVar, Literal

from pydantic import BaseModel, Field, computed_field, model_validator

LIGHT_SIM_EPISODES = 10

VerdictStatus = Literal["running", "ready", "not_ready", "needs_evidence"]
StepStatus = Literal["pass", "warn", "fail", "running", "not_run", "unavailable"]


class SimStage(BaseModel):
    """Test sim: `episodes` seed cố định từ `seed_start`, cần `min_pass` lượt đạt."""

    episodes: int = Field(ge=1, le=200)
    min_pass: int = Field(ge=0)
    seed_start: int = Field(default=100000, description="seed cố định; mọi checkpoint chạy cùng các seed này")
    early_stop: bool = Field(default=True, description="dừng khi số lượt hỏng đã vượt mức cho phép (không thể đạt nữa)")
    temporal_ensemble: float = Field(default=0.0, ge=0.0, le=1.0,
                                     description="thiết lập sim, ghi vào quy trình để cache / so sánh đúng cấu hình")

    @model_validator(mode="after")
    def _min_le_episodes(self):
        if self.min_pass > self.episodes:
            raise ValueError("min_pass lớn hơn số lượt")
        return self

    @property
    def max_fails(self) -> int:
        """Số lượt hỏng tối đa còn đạt được. Lượt hỏng thứ `max_fails + 1` là không thể đạt nữa."""
        return self.episodes - self.min_pass


class Gate2Stage(BaseModel):
    """Kiểm tra trên thiết bị: bản ONNX trên Jetson."""

    required: bool = True
    episodes: int = Field(default=50, ge=1, le=200)
    min_rate: float = Field(default=0.80, ge=0.0, le=1.0, description="PRD Evaluation Rubric")
    max_p95_ms: float = Field(default=200.0, gt=0,
                              description="Ngưỡng khi bản ghi không có thông số bundle; có thì dùng ngưỡng của bundle (ADR-026)")


class TestFlow(BaseModel):
    __test__: ClassVar[bool] = False  # tên bắt đầu bằng "Test": pytest không coi là lớp test

    id: str = Field(pattern=r"^[a-z0-9_-]{1,40}$")
    version: int = Field(ge=1)
    name: str
    description: str
    sim: SimStage
    gate2: Gate2Stage
    can_be_ready: bool = Field(default=True, description="False: quy trình thử nhanh, kết luận tốt nhất là 'cần thêm bằng chứng'")

    @computed_field(description="Quy trình nhẹ (không bắt buộc Jetson, sim ≤ 10 lượt): chạy được trên bản demo")
    @property
    def light(self) -> bool:
        return not self.gate2.required and self.sim.episodes <= LIGHT_SIM_EPISODES


BUILTIN_TEST_FLOWS: dict[str, TestFlow] = {
    "standard": TestFlow(
        id="standard", version=1, name="Tiêu chuẩn",
        description="sim ≥ 40/50 · Jetson ≥ 80%, p95 ≤ 200 ms",
        sim=SimStage(episodes=50, min_pass=40),
        gate2=Gate2Stage(),
    ),
    "quick": TestFlow(
        id="quick", version=1, name="Thử nhanh",
        description="Kiểm tra tĩnh + sim 10 seed, cần ≥ 8 · không ra 'sẵn sàng'",
        sim=SimStage(episodes=10, min_pass=8),
        gate2=Gate2Stage(required=False),
        can_be_ready=False,
    ),
}


def pipeline_test_flow(jetson: bool) -> TestFlow:
    """Quy trình của Pipeline ở màn Đánh giá (tác vụ ORCA): test sim 20 seed, cần ≥ 16; Jetson 20 lượt chỉ chạy khi sim
    đạt (không nằm trong danh sách chọn của màn Kiểm tra). `jetson=False`: máy không có Jetson / model chưa xuất được."""
    return TestFlow(
        id="pipeline" if jetson else "pipeline-sim", version=1, name="Pipeline (màn Đánh giá)",
        description="sim ≥ 16/20" + (" · Jetson 20 lượt ≥ 80%, p95 ≤ 200 ms (chạy sau khi sim đạt)" if jetson else ""),
        sim=SimStage(episodes=20, min_pass=16),
        gate2=Gate2Stage(required=jetson, episodes=20),
    )


class StepVerdict(BaseModel):
    key: Literal["gate1", "sim", "gate2"]
    label: str
    status: StepStatus
    summary: str


class SimProgress(BaseModel):
    episodes: int
    done: int
    passed: int
    failed: int
    fails_left: int = Field(description="còn được hỏng bao nhiêu lượt nữa mà vẫn đạt")
    decided: Literal["pass", "fail"] | None = Field(description="kết quả đã chắc chắn dù chưa chạy hết")
    stopped_early: bool


class Verdict(BaseModel):
    status: VerdictStatus
    headline: str
    reasons: list[str]
    steps: list[StepVerdict]
    sim: SimProgress | None
    test_flow_id: str
    test_flow_version: int
