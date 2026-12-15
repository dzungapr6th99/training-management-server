"""Một lần kiểm checkpoint từ cổng vào (ô duy nhất ở trang đầu): chọn model + quy trình kiểm tra → Kiểm tra tĩnh → test sim → Kiểm tra trên thiết bị →
kết luận → người duyệt.

Lần kiểm lưu ở `results/checks/<id>.json` (DB chỉ mục dùng chung với backend cũ nên không thêm bảng), kèm bản sao bộ
quy trình đã dùng. Kết luận tính bằng `src/services/verdict.py` từ chính các file kết quả, nên đọc lại lúc nào cũng ra cùng
kết luận. Không có đường nào ở đây gửi lệnh tới robot thật (NFR1); người duyệt ký ở màn Review như cũ.
"""
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from src.models.check_flow import TestFlow, Verdict
from src.models.review import Gate1Check

TaskId = Literal["dual_orca_pick", "dual_orca_shop"]


class CheckRequest(BaseModel):
    """`POST /api/checks`."""

    model_id: str
    task_id: TaskId
    test_flow_id: str = Field(default="standard", description="id trong GET /api/test-flows")


class SimSeed(BaseModel):
    """Một seed của test sim, cho lưới 50 ô."""

    seed: int
    success: bool
    item: str | None = None


class CheckRun(BaseModel):
    id: str
    model_id: str
    task_id: TaskId
    created: str
    test_flow: TestFlow = Field(description="bản sao quy trình kiểm tra lúc bấm kiểm; không đổi khi quy trình đổi sau đó")
    gate1_checks: list[Gate1Check] = Field(default_factory=list)
    build_job_id: int | None = Field(default=None, description="job CPU so bản nén với bản gốc (kiểm tra tĩnh chờ nó)")
    simtest_job_id: int | None = None
    gate2_job_id: int | None = None
    gate2_note: str | None = Field(default=None, description="vì sao không chạy được kiểm tra trên thiết bị (vd máy không có Jetson)")
    sim_seeds: list[SimSeed] = Field(default_factory=list)
    verdict: Verdict


class CheckSummary(BaseModel):
    id: str
    model_id: str
    task_id: TaskId
    created: str
    test_flow_name: str
    status: str
    headline: str


class CheckService(Protocol):
    """Cổng cho `api`. Lỗi: `StudioInvalidError` 400, `StudioUnavailableError` 503, `LookupError` 404."""

    def test_flows(self) -> list[TestFlow]: ...
    def create(self, req: CheckRequest, test_flow: TestFlow | None = None) -> CheckRun: ...
    def get(self, check_id: str) -> CheckRun: ...
    def list(self, limit: int = 20) -> list[CheckSummary]: ...
