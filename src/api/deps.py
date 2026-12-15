"""Dependency injection cho route (Technical Book chapter-02: `src/api/deps.py`).

Route nhận `AgentRunner` qua `Depends(get_agent_runner)` thay vì import graph
trực tiếp → test thay agent bằng `app.dependency_overrides[get_agent_runner]`,
không phải monkeypatch biến module (ADR-009).
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import HTTPException, Request

from src.agents.graph import agent
from src.agents.runner import AgentRunner
from src.config import get_settings
from src.models.access import AccessDeniedError, AccessGuard, Op, ResourceKind
from src.models.auth import (
    DEMO_HEAVY,
    AuthError,
    Identity,
    demo_disabled_reason,
    demo_heavy_train_reason,
)
from src.models.checks import CheckService
from src.models.colab import ColabWorker
from src.models.devices import DeviceManager
from src.models.eval_protocol import EvalService
from src.models.eval_runs import EvalRunStore
from src.models.flow import CiPipeline, FlowService
from src.models.gate2 import Gate2Reader
from src.models.hf_import import HfImporter
from src.models.inbox import InboxReader
from src.models.jetson_bench import JetsonBenchManager
from src.models.live import LiveSessionManager, LiveTunnel
from src.models.review import Gate1Checker, PipelineBuilder, ReviewDesk, ReviewEvidenceReader
from src.models.robot_design import RobotDesignReader
from src.models.runner import RunnerManager
from src.models.submission import SubmissionService
from src.models.training import (
    DatasetCloner,
    DatasetRepository,
    DatasetUploader,
    EpisodeReader,
    GpuTelemetry,
    JobLogReader,
    JobRunner,
    LineageReader,
    LossCurveReader,
    RobotUploader,
    StudioIndexer,
    StudioManager,
    StudioReader,
    TaskCreator,
    TrainMetricsReader,
)
from src.models.user_settings import UserSettingsStore


@lru_cache
def get_agent_runner() -> AgentRunner:
    # Một runner duy nhất bọc graph `agent` dùng chung: MemorySaver giữ state HITL
    # trong instance graph đó, nên /chat và /chat/resume BẮT BUỘC cùng một graph.
    return AgentRunner(agent)


def get_dataset_repository(request: Request) -> DatasetRepository:
    """Repository của Training app (ADR-012), do `main.py` gắn vào `app.state`.

    `api` không import `services` (ADR-009): route chỉ biết Protocol trong
    `src.models.training`; test thay bằng `app.dependency_overrides`.
    """
    return request.app.state.dataset_repository


def get_studio_reader(request: Request) -> StudioReader:
    """Đọc DB riêng của Training app (US1, spec 001) — `main.py` gắn vào `app.state.studio_reader`."""
    return request.app.state.studio_reader


def get_episode_reader(request: Request) -> EpisodeReader:
    """Episode / video của dataset LeRobot — `app.state.episode_reader`."""
    return request.app.state.episode_reader


def get_loss_curve_reader(request: Request) -> LossCurveReader:
    """Đường loss từ log huấn luyện — `app.state.loss_curve_reader`."""
    return request.app.state.loss_curve_reader


def get_job_log_reader(request: Request) -> JobLogReader:
    """Log của job — `app.state.job_log_reader`."""
    return request.app.state.job_log_reader


def get_train_metrics_reader(request: Request) -> TrainMetricsReader:
    """Chuỗi số liệu huấn luyện để vẽ biểu đồ — `app.state.train_metrics_reader`."""
    return request.app.state.train_metrics_reader


def get_gpu_telemetry(request: Request) -> GpuTelemetry:
    """Mẫu GPU trực tiếp (nvidia-smi) — `app.state.gpu_telemetry`."""
    return request.app.state.gpu_telemetry


def get_studio_indexer(request: Request) -> StudioIndexer:
    """Lập lại chỉ mục vào DB riêng (US2) — `app.state.studio_indexer`."""
    return request.app.state.studio_indexer


def get_studio_manager(request: Request) -> StudioManager:
    """Quản lý robot / model, gán (US2) — `app.state.studio_manager`."""
    return request.app.state.studio_manager


def get_colab_worker(request: Request) -> ColabWorker:
    """Google Colab remote worker — `app.state.colab_worker`."""
    return request.app.state.colab_worker


def get_runner_service(request: Request) -> RunnerManager:
    """GPU Runner phân tán — `app.state.runner_service`."""
    return request.app.state.runner_service


def get_jetson_bench(request: Request) -> JetsonBenchManager:
    """Đo bundle trên Jetson qua runner trong lab (ADR-025) — `app.state.jetson_bench`."""
    return request.app.state.jetson_bench


def get_live(request: Request) -> LiveSessionManager:
    """Phiên chạy thử trực tiếp (ADR-028) — `app.state.live_sessions`."""
    return request.app.state.live_sessions


def get_live_tunnel(request: Request) -> LiveTunnel:
    """Kết nối runner ↔ trình duyệt của phiên chạy thử (ADR-028) — `app.state.live_hub`."""
    return request.app.state.live_hub


def get_devices(request: Request) -> DeviceManager:
    """Quản lý thiết bị robot và gói VLA bundle — `app.state.devices`."""
    return request.app.state.devices


def get_bundle_max_bytes(request: Request) -> int:
    """Giới hạn dung lượng bundle tải lên — `app.state.bundle_max_bytes`."""
    return getattr(request.app.state, "bundle_max_bytes", 4 << 30)


def get_eval_service(request: Request) -> EvalService:
    """Đánh giá theo protocol (spec 003) — `app.state.eval_service`."""
    return request.app.state.eval_service


def get_flow_service(request: Request) -> FlowService:
    """Chạy cả luồng từ web (spec 005) — `app.state.flow_service`."""
    return request.app.state.flow_service


def get_check_service(request: Request) -> CheckService:
    """Cổng vào: bộ luật + lần kiểm checkpoint — `app.state.check_service`."""
    return request.app.state.check_service


def get_submission_service(request: Request) -> SubmissionService:
    """Gói sàng lọc: xuất ở máy kỹ sư, nhận ở lab (spec 005, US6) — `app.state.submission_service`."""
    return request.app.state.submission_service


class _OpenGuard:
    """App dựng trong test không nối quyền: không kiểm gì (như chế độ dev)."""

    def enforced(self, identity):
        return False

    def require(self, identity, op, kind, target):
        return None

    def claim(self, identity, kind, target):
        return None

    def note(self, **kv):
        return None

    def summary(self, kind):
        return []

    def my_groups(self, identity):
        return []

    def is_guest(self, identity):
        return False

    def can_view(self, identity, kind, target):
        return True

    def visible_ids(self, identity, kind, ids):
        return set(ids)

    def team_ids(self, identity, kind, ids):
        return set(ids)

    def can_review(self, identity, model_id):
        return identity.role == "reviewer"


def get_access_guard(request: Request) -> AccessGuard:
    """Quyền sở hữu + nhật ký (spec 006) — `app.state.access_guard`."""
    return getattr(request.app.state, "access_guard", None) or _OpenGuard()


def check_access(guard: AccessGuard, identity: Identity, op: Op, kind: ResourceKind, target: str) -> None:
    """Không phải chủ / không được chia sẻ → 403 kèm lý do (ai là chủ)."""
    try:
        guard.require(identity, op, kind, target)
    except AccessDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


class Viewer:
    """Người đang xem và bộ kiểm quyền, cho route đọc (spec 010 luật 9): lọc danh sách, 404 khi không được xem."""

    def __init__(self, identity: Identity, guard: AccessGuard):
        self.identity = identity
        self.guard = guard

    def visible(self, kind: ResourceKind, items: list, key=lambda x: x.id) -> list:
        """Giữ thứ người gọi xem được, đúng thứ tự cũ. Chế độ dev / admin: giữ hết."""
        keep = self.guard.visible_ids(self.identity, kind, [str(key(x)) for x in items])
        return [x for x in items if str(key(x)) in keep]

    def team(self, kind: ResourceKind, items: list, key=lambda x: x.id) -> list:
        """Giữ thứ của chính người gọi hoặc của nhóm người gọi (không tính thứ public của nhóm khác), đúng thứ tự cũ."""
        keep = self.guard.team_ids(self.identity, kind, [str(key(x)) for x in items])
        return [x for x in items if str(key(x)) in keep]

    def must_see(self, kind: ResourceKind, target: str | int) -> None:
        """Không xem được thì 404, không lộ là có tồn tại."""
        if not self.guard.can_view(self.identity, kind, str(target)):
            raise HTTPException(status_code=404, detail=f"{kind} not found")


def get_viewer(request: Request) -> Viewer:
    return Viewer(get_identity(request), get_access_guard(request))


def get_user_settings(request: Request) -> UserSettingsStore:
    """Cài đặt riêng của người dùng (token Hugging Face) — `app.state.user_settings`."""
    return request.app.state.user_settings


def get_hf_importer(request: Request) -> HfImporter:
    """Nhập robot, kịch bản, dataset từ Hugging Face (spec 011) — `app.state.hf_importer`."""
    return request.app.state.hf_importer


def get_inbox(request: Request) -> InboxReader:
    """Danh sách "Việc cần bạn" ở màn đầu — `app.state.inbox`."""
    return request.app.state.inbox


def get_dataset_cloner(request: Request) -> DatasetCloner:
    """Clone dataset / sửa prompt (meta riêng, data + video link tới bộ gốc) — `app.state.dataset_cloner`."""
    return request.app.state.dataset_cloner


def get_eval_runs(request: Request) -> EvalRunStore:
    """Kho eval: thống kê, video lỗi, tải gói eval lên — `app.state.eval_runs`."""
    return request.app.state.eval_runs


def get_robot_uploader(request: Request) -> RobotUploader:
    """Thêm robot từ gói mô tả tải lên — `app.state.robot_uploader`."""
    return request.app.state.robot_uploader


def get_dataset_uploader(request: Request) -> DatasetUploader:
    """Tải dataset LeRobot v3 lên (ADR-015) — `app.state.dataset_uploader`."""
    return request.app.state.dataset_uploader


def get_lineage(request: Request) -> LineageReader:
    """Dòng huấn luyện của model (ADR-016) — `app.state.lineage`."""
    return request.app.state.lineage


def get_task_creator(request: Request) -> TaskCreator:
    """Thêm tác vụ từ web — `app.state.task_store`."""
    return request.app.state.task_store


def get_job_runner(request: Request) -> JobRunner:
    """Hàng đợi job huấn luyện (US3) — `app.state.job_runner`."""
    return request.app.state.job_runner


def get_gate1_checker(request: Request) -> Gate1Checker:
    """Cổng 1 (roadmap D3, Khoa; gộp từ dev). Bản đầu kiểm metadata; Long nối script mà không đổi hợp đồng."""
    return request.app.state.gate1_checker


def get_review_desk(request: Request) -> ReviewDesk:
    """Hàng chờ và quyết định của Reviewer (roadmap D3, D4, Khoa; gộp từ dev)."""
    return request.app.state.review_desk


def get_review_evidence(request: Request) -> ReviewEvidenceReader | None:
    """Bằng chứng duyệt theo tác vụ của checkpoint — `app.state.review_evidence`; None khi app trong test không nối."""
    return getattr(request.app.state, "review_evidence", None)


def get_check_service_optional(request: Request) -> CheckService | None:
    return getattr(request.app.state, "check_service", None)


def get_ci_pipeline(request: Request) -> CiPipeline:
    """CI 3 stage đầu của Pipeline (Static → Noise Dev → Jetson) — `app.state.ci_pipeline`, dùng chung với tool agent."""
    return request.app.state.ci_pipeline


def get_pipeline_builder(request: Request) -> PipelineBuilder:
    """Pipeline checkpoint (wireframe T7, Khoa; gộp từ dev): ghép cổng 1 và quyết định duyệt, luật dừng ở backend."""
    return request.app.state.pipeline_builder


def get_gate2_results(request: Request) -> Gate2Reader:
    """Kết quả cổng 2 (sim + Jetson) đọc từ `results/gate2/` — `app.state.gate2_results`."""
    return request.app.state.gate2_results


def get_robot_design(request: Request) -> RobotDesignReader:
    """Thiết kế robot: file URDF / mesh cho trình xem 3D và bảng so URDF / USD / ghi đè — `app.state.robot_design`."""
    return request.app.state.robot_design


def get_identity(request: Request) -> Identity:
    """Người gọi và vai trò (FR7). `main.py` gắn bộ xác định vào `app.state.identity`; middleware ghi sẵn kết quả vào
    `request.state.identity` cho lệnh ghi ở chế độ cloudflare, nên không kiểm JWT hai lần."""
    known = getattr(request.state, "identity", None)
    if known is not None:
        return known
    resolver = getattr(request.app.state, "identity", None)
    if resolver is None:  # app dựng trong test không nối đăng nhập: như chế độ dev, không biết ai
        return Identity(mode="dev", role="engineer")
    try:
        return resolver.resolve(request.headers)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def forbid_in_demo() -> None:
    """Chặn tính năng tạo mới trên bản demo (`DEMO_MODE=true`): 403 kèm lý do để giao diện hiện."""
    reason = demo_disabled_reason(get_settings().demo_mode)
    if reason:
        raise HTTPException(status_code=403, detail=reason)


def forbid_heavy_train_in_demo(steps: int, batch_size: int) -> None:
    """Bản demo: train tối đa mức "Thử nhanh" của form (403 kèm lý do)."""
    reason = demo_heavy_train_reason(get_settings().demo_mode, steps, batch_size)
    if reason:
        raise HTTPException(status_code=403, detail=reason)


def forbid_heavy_flow_in_demo(light: bool) -> None:
    """Bản demo: chỉ quy trình kiểm nhẹ (`TestFlow.light`)."""
    if get_settings().demo_mode and not light:
        raise HTTPException(status_code=403, detail=f"{DEMO_HEAVY}: chọn quy trình kiểm nhẹ (Thử nhanh)")
