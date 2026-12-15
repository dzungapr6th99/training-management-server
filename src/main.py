import time
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from src.agents.rollout_annotator import annotate_with_agent
from src.agents.tools.dataset_tools import set_flow_service
from src.agents.tools.pipeline_tools import set_pipeline_tools_services
from src.agents.tools.workflow_tools import set_workflow_services
from src.api.access_routes import router as access_router
from src.api.check_routes import router as check_router
from src.api.colab_routes import router as colab_router
from src.api.dataset_upload_routes import router as dataset_upload_router
from src.api.device_routes import router as device_router
from src.api.eval_routes import router as eval_router
from src.api.eval_run_routes import router as eval_run_router
from src.api.flow_routes import router as flow_router
from src.api.import_routes import router as import_router
from src.api.inbox_routes import router as inbox_router
from src.api.jetson_bench_routes import router as jetson_bench_router
from src.api.lineage_routes import router as lineage_router
from src.api.live_routes import router as live_router
from src.api.review_routes import router as review_router
from src.api.robot_upload_routes import router as robot_upload_router
from src.api.routes import router
from src.api.runner_routes import router as runner_router
from src.api.settings_routes import router as settings_router
from src.api.submission_routes import router as submission_router
from src.api.training_routes import router as training_router
from src.config import Settings, get_settings
from src.models.auth import AuthError
from src.models.training import QuotaExceededError, StudioUnavailableError
from src.services import model_download, trace, train_configs
from src.services.access_service import AccessService, actor_of
from src.services.auth_service import identity_from_settings
from src.services.check_service import CheckJobs
from src.services.ci_pipeline import CiPipelineService
from src.services.colab_worker import ColabWorkerService
from src.services.dataset_clone import DatasetCloneService
from src.services.dataset_upload import DatasetUploadService
from src.services.eval_runs import EvalRunsService
from src.services.eval_service import EvalProtocolService
from src.services.flow_jobs import DeviceConfig, FlowJobService
from src.services.gate1_service import MetadataGate1Checker
from src.services.gate2_service import Gate2Results
from src.services.hf_files import HfSmallFiles
from src.services.hf_import import HfImportService
from src.services.inbox_service import InboxService
from src.services.jetson_bench_service import JetsonBenchService
from src.services.live_hub import LiveHub
from src.services.live_session_service import LiveSessionService
from src.services.model_lineage import LineageService
from src.services.pipeline_service import PipelineService
from src.services.quota_watch import QuotaWatcher, measurable
from src.services.review_evidence import ReviewEvidenceService
from src.services.review_service import ReviewDeskService, ReviewStore
from src.services.robot_design import RobotDesignService
from src.services.robot_upload import RobotUploadService
from src.services.runner_service import RunnerService
from src.services.screening_package import ScreeningPackageService
from src.services.studio_db import StudioPaths
from src.services.studio_devices import DeviceService
from src.services.studio_episodes import StudioEpisodes
from src.services.studio_indexer import StudioIndex, StudioLossCurves
from src.services.studio_jobs import StudioJobLogs, StudioJobs, TrainLaunch
from src.services.studio_manage import StudioManage
from src.services.studio_metadata import SqliteStudioMetadata
from src.services.studio_registry import ROBOT_TYPE_TO_ROBOT
from src.services.studio_repository import SqliteStudioRepository
from src.services.task_store import TaskStore
from src.services.train_metrics import NvidiaSmiTelemetry, StudioTrainMetrics
from src.services.train_preflight import PreflightConfig
from src.services.user_settings_service import UserSettingsService, fernet_key


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    print(f"Starting {settings.app_name} in {settings.app_env} mode")
    if settings.hf_robots_repo:
        try:
            from src.services.hf_sync import sync_robots_from_hf  # noqa: PLC0415

            if app.state.studio_paths.assets_root is not None:
                targets = [app.state.studio_paths.design]
            else:
                targets = [Path("robot-resource")]
            for dest in targets:
                sync_robots_from_hf(settings.hf_robots_repo, dest, token=settings.hf_token)
            print(f"Synced robot assets from HF ({settings.hf_robots_repo}) -> {[str(t) for t in targets]}")
            indexer = getattr(app.state, "studio_indexer", None)
            if indexer is not None and app.state.studio_paths.has_db():
                try:
                    res = indexer.reindex()
                    print(f"Reindexed studio DB after HF sync: {res.counts} ({res.seconds} s)")
                except Exception as exc:
                    print(f"[warn] Không lập chỉ mục lại được sau khi sync HF: {exc}")
        except Exception as exc:
            print(f"[warn] Không kéo được robot assets từ HF ({settings.hf_robots_repo}): {exc}")
    report_studio_db(app)
    start_job_worker(app)
    syncs = [s for s in (getattr(app.state, "result_sync", None), getattr(app.state, "user_layer_sync", None)) if s]
    for sync in syncs:  # kết quả và phần người dùng nhập, từ máy khác qua Neon; chạy ở luồng nền, không chặn khởi động
        sync.start(settings.result_sync_seconds)
    yield
    for sync in syncs:
        sync.stop()
    guard = getattr(app.state, "access_guard", None)
    if guard is not None:  # nhật ký trên Neon ghi ở luồng nền: ghi nốt trước khi tắt
        guard.flush()
    print("Shutting down...")


app = FastAPI(
    title="AI20K Agent",
    description="AI Agent built with LangGraph",
    version="1.0.0",
    lifespan=lifespan,
)

settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins.split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")

# Đăng nhập (FR7, src/services/auth_service.py). Ở chế độ cloudflare: mọi lệnh ghi dưới /api phải có JWT hợp lệ của
# Cloudflare Access, kể cả khi frontend gọi qua proxy; đọc thì không chặn (Access đã chặn người chưa đăng nhập ở rìa,
# backend chỉ nghe trên máy). Cấu hình thiếu thì dừng ở đây: không chạy "mở" khi tưởng là đã khóa.
app.state.identity = identity_from_settings(settings)
app.state.settings = settings
app.state.live_hub = LiveHub()  # kết nối runner ↔ trình duyệt của phiên chạy thử (ADR-028), trong bộ nhớ tiến trình


@app.exception_handler(QuotaExceededError)
async def _quota_exceeded(_: Request, exc: QuotaExceededError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=429)
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
# Runner hỏi việc định kỳ (vài giây một lần): không ghi nhật ký, chiếm ~98% bảng audit mà không cho biết ai làm gì.
UNAUDITED_PATHS = {"/api/runners/claim"}
PUBLIC_AUTH_PATHS = {
    "/api/auth/login",
    "/api/auth/logout",
    "/api/auth/otp/request",
    "/api/auth/otp/verify",
    "/api/runners/heartbeat",
    "/api/runners/claim",
}


def _outcome(status: int) -> str:
    return "ok" if status < 400 else "denied" if status in (401, 403) else "rejected" if status < 500 else "error"


def _audit_target(request: Request, note: dict) -> tuple[str | None, str | None]:
    if note.get("target"):
        return note.get("kind"), str(note["target"])
    params = request.scope.get("path_params") or {}
    if params:
        k, v = next(iter(params.items()))
        return k.removesuffix("_id"), str(v)
    q = request.query_params
    return None, q.get("model_id") or q.get("id")


@app.middleware("http")
async def identify_and_audit(request: Request, call_next):
    """Mỗi request có mã (`X-Request-ID`; nhận mã của proxy / Cloudflare nếu hợp lệ) để lần từ cú bấm tới job và kết quả.
    Lệnh ghi dưới /api: xác định người gọi (chế độ cloudflare bắt buộc JWT hợp lệ, như trước) và ghi một dòng nhật ký
    (ai, route, đối tượng, kết quả, thời gian) — spec 006. Chat của agent (/api/v1) không ghi."""
    path = request.url.path
    rid = trace.new_request_id(request.headers.get("x-request-id") or request.headers.get("cf-ray"))
    tok_rid = trace.request_id.set(rid)
    write = path.startswith("/api/") and not path.startswith("/api/v1/") and request.method not in SAFE_METHODS
    is_runner_worker = path.startswith("/api/runners/jobs/")
    needs_auth = write and path not in PUBLIC_AUTH_PATHS and not is_runner_worker
    resolver = request.app.state.identity
    access = getattr(request.app.state, "access_guard", None)
    identity = None
    note: dict = {}
    tok_actor = tok_note = None
    try:
        if needs_auth:
            try:
                identity = await run_in_threadpool(resolver.resolve, request.headers)
            except AuthError as exc:
                if access is not None:
                    await run_in_threadpool(access.record, actor="anonymous", action="login", outcome="denied",
                                            request_id=rid, method=request.method, path=path,
                                            status_code=exc.status_code, detail={"reason": exc.detail})
                return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers={"X-Request-ID": rid})
            request.state.identity = identity
            tok_actor = trace.actor.set(actor_of(identity))
            tok_note = trace.note.set(note)
            # Khách (đã đăng nhập, không thuộc nhóm nào) chỉ xem dữ liệu public, không tạo hay chạy gì (spec 010).
            if access is not None and await run_in_threadpool(access.is_guest, identity):
                detail = "Bạn chưa thuộc nhóm nào: chỉ xem được dữ liệu public. Nhờ admin hoặc quản lý nhóm thêm bạn vào nhóm."
                await run_in_threadpool(access.record, actor=actor_of(identity), role=identity.role, action="guest_denied",
                                        outcome="denied", request_id=rid, method=request.method, path=path,
                                        status_code=403, detail={"reason": "guest"})
                return JSONResponse({"detail": detail}, status_code=403, headers={"X-Request-ID": rid})
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            if write and access is not None and path not in UNAUDITED_PATHS:
                kind, target = _audit_target(request, note)
                route = request.scope.get("route")
                extra = {k: v for k, v in note.items() if k not in ("kind", "target")}
                query = dict(request.query_params)
                await run_in_threadpool(
                    access.record, actor=actor_of(identity), role=identity.role if identity else None,
                    action=getattr(route, "name", None) or f"{request.method} {path}", outcome=_outcome(status),
                    request_id=rid, method=request.method, path=path, kind=kind, target=target, status_code=status,
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                    detail={**({"query": query} if query else {}), **extra} or None)
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        trace.request_id.reset(tok_rid)
        if tok_actor is not None:
            trace.actor.reset(tok_actor)
        if tok_note is not None:
            trace.note.reset(tok_note)

# Training app (ADR-012): main.py là composition root, chỗ duy nhất được nối
# `services` vào `api`. Đường dẫn giữ như app cũ (/api/datasets, ...).
# Không tạo DB, không quét dữ liệu ở đây hay trong lifespan (spec FR-016): đường dẫn
# kiểm lúc gọi, thiếu thì route trả 503, app vẫn khởi động. Lifespan chỉ khởi động
# worker job khi DB đã có (`start_job_worker`).
def _hf_robot_refs(target) -> list[tuple[str, str, str, str | None]]:
    """Robot đã nhập từ Hugging Face (tên trong lab, kho, commit, embodiment): kiểm tra tĩnh đọc embodiment.yaml từ đây."""
    imp = getattr(target.state, "hf_importer", None)
    if imp is None:
        return []
    return [(r.local_id, r.repo, r.commit, r.embodiment) for r in imp.records("robot")]


def _hf_dataset_refs(target) -> list[tuple[str, str, str]]:
    """Dataset đã nhập từ Hugging Face (tên trong lab, kho, commit): kiểm tra tĩnh dùng để tìm dataset huấn luyện."""
    imp = getattr(target.state, "hf_importer", None)
    if imp is None:
        return []
    return [(r.local_id, r.repo, r.commit) for r in imp.records("dataset")]


def wire_training(
    target: FastAPI,
    paths: StudioPaths,
    review_db_path: str | None = None,
    max_steps: int = 200_000,
    max_batch: int = 64,
    preflight: PreflightConfig | None = None,
    launch: TrainLaunch | None = None,
    max_gpu_seconds: float | None = None,
    max_gpu_jobs: int | None = None,
    max_parallel_jobs: int | None = None,
    database_url: str | None = None,
    database_url_unpooled: str | None = None,
) -> None:
    """Gắn service của Training app vào `app.state` (chỗ duy nhất nối `services` vào `api`).

    Test và bộ đối chiếu gọi lại hàm này với `StudioPaths` trỏ vào dữ liệu mẫu. Cổng 1 / review / pipeline (Khoa, gộp từ
    dev 17/11) đọc metadata từ cùng DB riêng; quyết định duyệt lưu ở `review_db_path` (mặc định `REVIEW_DB_PATH`).
    `preflight`: chạy thử chặn ngân sách GPU-giờ (spec 002); None (mặc định của test và bộ đối chiếu) = như backend cũ.
    `launch`: số worker / thiết bị / GPU trống tối thiểu của job train; None = mặc định của backend cũ (4, cuda, 4 GiB).
    """
    repository = SqliteStudioRepository(paths)
    target.state.studio_paths = paths
    target.state.dataset_repository = repository
    target.state.studio_reader = repository
    target.state.episode_reader = StudioEpisodes(paths)
    target.state.loss_curve_reader = StudioLossCurves(paths)
    target.state.job_log_reader = StudioJobLogs(paths)
    target.state.train_metrics_reader = StudioTrainMetrics(paths)
    target.state.gpu_telemetry = NvidiaSmiTelemetry()
    index = StudioIndex(paths)
    target.state.studio_indexer = index
    target.state.studio_manager = StudioManage(paths, index)
    target.state.job_runner = StudioJobs(
        paths, index, max_steps=max_steps, max_batch=max_batch, preflight=preflight, launch=launch,
        max_gpu_seconds=max_gpu_seconds, max_gpu_jobs=max_gpu_jobs, max_parallel_jobs=max_parallel_jobs,
    )
    target.state.model_files = partial(model_download.resolve_model_files, paths)
    target.state.dataset_files = partial(model_download.resolve_dataset_files, paths)
    target.state.zip_size = model_download.compute_zip_size
    target.state.stream_zip = model_download.stream_zip
    target.state.bundle_max_bytes = settings.studio_submission_max_mb << 20
    target.state.train_configs = train_configs
    target.state.colab_worker = ColabWorkerService(target.state.job_runner)
    target.state.runner_service = RunnerService(
        target.state.job_runner,
        database_url=settings.database_url,
        database_url_unpooled=settings.database_url_unpooled,
    )
    # Đo bundle trên Jetson (ADR-025): kết quả lưu Neon cạnh quyền (SQLite khi không có DATABASE_URL hoặc chỉ định file).
    _bench_db = bool((settings.access_db_path or "").strip()) or not settings.database_url
    target.state.jetson_bench = JetsonBenchService(
        target.state.job_runner,
        db_path=settings.resolved_access_db_path() if _bench_db else None,
        database_url=settings.database_url,
        database_url_unpooled=settings.database_url_unpooled,
    )
    target.state.runner_service.on_bench_result = target.state.jetson_bench.record_result
    metadata = SqliteStudioMetadata(paths)
    hf_small = (HfSmallFiles(paths.data_root / ".hf-small", known_datasets=lambda: _hf_dataset_refs(target),
                             known_robots=lambda: _hf_robot_refs(target),
                             robot_alias=lambda x: ROBOT_TYPE_TO_ROBOT.get(x, x))
                if get_settings().hf_small_files and paths.data_root is not None else None)
    gate1 = MetadataGate1Checker(
        metadata,
        design_root=paths.assets_root / "design" if paths.assets_root else None,
        data_root=paths.data_root,
        hf_files=hf_small,
    )
    if hf_small is not None:  # tải trước file nhỏ của mọi checkpoint `hf:`, chạy nền, không chặn khởi động
        try:
            hf_small.prefetch([(m.path, m.id.rsplit("/", 1)[-1]) for m in metadata.list_models()])
        except Exception:  # chỉ mục chưa có (máy mới): lần kiểm đầu sẽ tự xếp tải
            pass
    gate2 = Gate2Results(paths)
    desk = ReviewDeskService(
        ReviewStore(
            review_db_path or (None if database_url else get_settings().resolved_review_db_path()),
            database_url=database_url,
            database_url_unpooled=database_url_unpooled,
        ),
        gate1,
        metadata,
        gate2=gate2,
    )
    target.state.gate1_checker = gate1
    target.state.devices = DeviceService(paths, desk, gate2)
    target.state.review_desk = desk
    target.state.studio_metadata = metadata
    target.state.robot_design = RobotDesignService(
        metadata,
        paths.assets_root / "design" if paths.assets_root else None,
        paths.data_root / "cache" / "robot-snapshots" if paths.data_root else None,
    )
    target.state.gate2_results = gate2
    target.state.pipeline_builder = PipelineService(gate1, desk, metadata, gate2=target.state.gate2_results)


def preflight_from_settings(s) -> PreflightConfig | None:
    """Cấu hình chạy thử từ `STUDIO_PREFLIGHT_*` / `STUDIO_GPU_HOURS_BUDGET`; tắt thì None (job chạy như backend cũ)."""
    if not s.studio_preflight_enabled:
        return None
    return PreflightConfig(
        steps=s.studio_preflight_steps,
        skip=s.studio_preflight_skip,
        safety=s.studio_preflight_safety,
        budget_hours=s.studio_gpu_hours_budget,
        timeout_s=s.studio_preflight_timeout_s,
    )


def _opt(v: str | None) -> Path | None:
    return Path(v) if v and str(v).strip() else None


def wire_eval(target: FastAPI, paths: StudioPaths, *, protocols_dir: Path | None = None,
              isaac_python: Path | None = None, scripts_dir: Path | None = None, budget_hours: float = 24.0,
              test_seed: int | None = None) -> None:
    """Đánh giá theo protocol (spec 003): dùng chung hàng chờ job (`app.state.job_runner`) với job train, và dùng chung
    checker cổng 1 (`app.state.gate1_checker`) với màn Review để chặn model fail cổng 1 (spec 004, X12)."""
    repo_root = Path(__file__).resolve().parents[1]
    target.state.eval_service = EvalProtocolService(
        paths, target.state.job_runner, SqliteStudioRepository(paths), SqliteStudioMetadata(paths),
        protocols_dir=protocols_dir, isaac_python=isaac_python,
        scripts_dir=scripts_dir or repo_root / "apps" / "Training-Management-Server" / "scripts",
        budget_hours=budget_hours, gate1=target.state.gate1_checker, test_seed=test_seed)
    # Pipeline có thêm bước FR3 khi có dịch vụ đánh giá (wire_training chạy trước, chưa có báo cáo).
    target.state.pipeline_builder = PipelineService(
        target.state.gate1_checker, target.state.review_desk, target.state.studio_metadata,
        reports=target.state.eval_service, gate2=target.state.gate2_results)


def wire_flow(target: FastAPI, paths: StudioPaths, *, isaac_python: Path | None = None,
              scripts_dir: Path | None = None, device: DeviceConfig | None = None, test_seed: int | None = None,
              gpu_cost_per_hour: float | None = None) -> None:
    """Chạy cả luồng từ web (spec 005): dùng chung hàng chờ job và checker cổng 1 như job đánh giá."""
    repo_root = Path(__file__).resolve().parents[1]
    if scripts_dir is not None:  # cùng thư mục script cho job `validate` của hàng chờ huấn luyện
        target.state.job_runner.scripts_dir = scripts_dir
    target.state.flow_service = FlowJobService(
        paths, target.state.job_runner, SqliteStudioRepository(paths), target.state.gate1_checker,
        isaac_python=isaac_python, scripts_dir=scripts_dir or repo_root / "apps" / "Training-Management-Server" / "scripts",
        device=device or DeviceConfig(), test_seed=test_seed,
        gpu_cost_per_hour=gpu_cost_per_hour, annotator=annotate_with_agent)
    set_flow_service(target.state.flow_service, dataset_repo=SqliteStudioRepository(paths))
    # Cổng vào: lần kiểm dùng chung job test sim / cổng 2 ở trên, kết quả cổng 2 và checker cổng 1
    target.state.check_service = CheckJobs(paths, target.state.flow_service, target.state.gate1_checker,
                                           target.state.gate2_results)
    # Bằng chứng duyệt theo tác vụ: một hàm cho nút Duyệt ở mọi màn và cho POST /reviews/decisions (tác vụ lấy hàng và bàn
    # giao nối thêm khi `app.state.shelf_local` dựng xong, cuối file)
    target.state.review_evidence = ReviewEvidenceService(
        target.state.gate1_checker, target.state.review_desk, target.state.flow_service,
        getattr(target.state, "shelf_local", None), target.state.check_service)
    # Phiên chạy thử trực tiếp (ADR-028): job trên runner có Isaac + Jetson; kết nối runner giữ trong bộ nhớ tiến trình
    target.state.live_sessions = LiveSessionService(
        target.state.job_runner, target.state.flow_service.repository,
        latest_decision=lambda mid: next(iter(target.state.review_desk.history(mid)), None),
        task_of=target.state.review_evidence.task_of, runners=getattr(target.state, "runner_service", None),
        latest_bundle=lambda mid: next((r.bundle_version for r in target.state.gate2_results.list_runs(mid)), None))
    # CI 3 stage đầu: nút "Chạy đánh giá" (POST /pipeline/ci) và tool `start_checkpoint_check` chạy cùng một chuỗi
    target.state.ci_pipeline = CiPipelineService(
        target.state.gate1_checker, target.state.flow_service, target.state.studio_reader,
        target.state.dataset_repository, target.state.check_service, getattr(target.state, "shelf_local", None))
    set_workflow_services(
        job_runner=target.state.job_runner,
        check_service=target.state.check_service,
        flow_service=target.state.flow_service,
        ci_pipeline=target.state.ci_pipeline,
    )
    set_pipeline_tools_services(
        flow_service=target.state.flow_service,
        gate1_checker=target.state.gate1_checker,
        pipeline_builder=target.state.pipeline_builder,
        review_desk=target.state.review_desk,
        studio_reader=target.state.studio_reader,
        job_log_reader=target.state.job_log_reader,
    )


def wire_submissions(target: FastAPI, paths: StudioPaths, *, device: DeviceConfig | None = None,
                     max_mb: int = 4096) -> None:
    """Gói sàng lọc (spec 005, US6): dùng chung chỉ mục, checker cổng 1, báo cáo FR3 và kết quả cổng 2 của máy này."""
    target.state.submission_service = ScreeningPackageService(
        paths, SqliteStudioRepository(paths), target.state.studio_indexer, gate1=target.state.gate1_checker,
        reports=getattr(target.state, "eval_service", None), gate2=target.state.gate2_results,
        device=device or DeviceConfig(), max_bytes=max_mb << 20)


def wire_public_users(target: FastAPI, s: Settings) -> None:
    """Người dùng phổ thông (ADR-027): tài khoản OTP mới tự vào nhóm `PUBLIC_GROUP`; job GPU của tài khoản chỉ thuộc nhóm đó
    bị giới hạn GPU-giờ mỗi tháng và số job đang xếp / chạy."""
    access = target.state.access_guard
    group = (s.public_group or "").strip()
    resolver = getattr(target.state, "identity", None)
    if group and hasattr(resolver, "on_new_account"):
        resolver.on_new_account = lambda email: access.join_public(email, group)
    jobs = getattr(target.state, "job_runner", None)
    if not group or jobs is None:
        return

    runners = getattr(target.state, "runner_service", None)

    def own(actor: str) -> set[str]:
        try:
            return runners.own_runner_ids(actor) if runners is not None else set()
        except Exception:  # Neon tạm lỗi: coi như không có runner riêng (tính hạn mức như máy lab)
            return set()

    def quota(actor: str | None, params: dict | None = None, jtype: str = "") -> None:
        if not actor or actor == "local" or not access.public_only(actor, group):
            return
        mine = own(actor)
        if jobs.self_hosted(params or {}, mine):  # gửi tới máy của chính họ: không giới hạn, như runner self-hosted
            return
        if not measurable(jtype, params or {}):  # chi phí không đo được trong lúc chạy: không chạy trên máy lab
            raise QuotaExceededError("Loại job này chưa đo được chi phí trong lúc chạy trên máy lab: chạy trên GPU runner "
                                     "của bạn (không giới hạn)")
        used, active = jobs.gpu_usage(actor, _month_start(), mine)
        if active >= s.public_max_active_jobs:
            raise QuotaExceededError(f"Tài khoản phổ thông chạy tối đa {s.public_max_active_jobs} job GPU cùng lúc: "
                                     "chờ job đang chạy xong")
        if used >= s.public_gpu_hours_per_month:
            raise QuotaExceededError(f"Đã dùng {used:.2f}/{s.public_gpu_hours_per_month:g} GPU-giờ trên máy của lab tháng "
                                     "này (hạn mức tài khoản phổ thông). Cài GPU runner trên máy của bạn để chạy không giới hạn")

    jobs.quota_check = quota
    # Đo trong lúc chạy: job dự kiến vượt phần hạn mức còn lại thì dừng sau đoạn đo (src/services/quota_watch.py)
    watcher = QuotaWatcher(jobs, limited=lambda a: access.public_only(a, group), own_runners=own,
                           quota_hours=s.public_gpu_hours_per_month, month_start=_month_start)
    target.state.quota_watcher = watcher
    if getattr(s, "public_quota_watch", True):
        watcher.start()


def _month_start() -> str:
    return time.strftime("%Y-%m-01T00:00:00")


def wire_access(target: FastAPI, s: Settings) -> None:
    """Quyền sở hữu + nhật ký (spec 006). DB riêng cạnh DB chỉ mục để mọi backend dùng chung chỉ mục cũng chung chủ /
    nhật ký; worker job ghi các bước đời của job vào cùng nhật ký."""
    # Đặt ACCESS_DB_PATH thì dùng file đó; không thì Neon khi có DATABASE_URL, cuối cùng là access.db cạnh DB chỉ mục.
    explicit = bool((s.access_db_path or "").strip())
    target.state.access_guard = AccessService(
        s.resolved_access_db_path() if explicit or not s.database_url else None,
        database_url=s.database_url,
        database_url_unpooled=s.database_url_unpooled,
    )
    # Nhóm mặc định `lab` (spec 010): tài khoản `engineer` là thành viên, `reviewer` và REVIEWER_EMAILS là người duyệt.
    defaults = {s.auth_engineer_username: "member", s.auth_reviewer_username: "reviewer"}
    defaults.update({e: "reviewer" for e in s.reviewer_emails.split(",") if e.strip()})
    try:
        target.state.access_guard.ensure_defaults(members=defaults)
    except Exception as exc:  # Neon chưa sẵn sàng lúc khởi động: app vẫn chạy, lần sau thử lại
        print(f"[warn] Không tạo được nhóm mặc định: {exc}")
    wire_public_users(target, s)
    # Token Hugging Face riêng của người dùng (lưu mã hóa, cùng nơi với quyền); ba tài khoản mặc định dùng HF_TOKEN của app.
    target.state.user_settings = UserSettingsService(
        s.resolved_access_db_path() if explicit or not s.database_url else None,
        database_url=s.database_url,
        database_url_unpooled=s.database_url_unpooled,
        app_hf_token=s.hf_token,
        key=fernet_key(s.secret_encryption_key, s.auth_session_secret),
        default_accounts=(s.auth_admin_username, s.auth_engineer_username, s.auth_reviewer_username),
    )
    runners = getattr(target.state, "runner_service", None)
    if runners is not None:  # runner riêng của một người nhận token riêng của người đó cho job của họ
        runners.user_hf_token = target.state.user_settings.user_hf_token
    # Màn đầu "Việc cần bạn": job, hàng chờ duyệt, runner của người gọi.
    target.state.inbox = InboxService(
        target.state.access_guard,
        target.state.studio_reader,
        desk=getattr(target.state, "review_desk", None),
        runners=getattr(target.state, "runner_service", None),
        evidence=getattr(target.state, "review_evidence", None),
    )
    checks = getattr(target.state, "check_service", None)

    def on_event(job, event, detail=None):
        target.state.access_guard.job_event(job, event, detail)
        if checks is not None:  # lần kiểm đi tiếp khi job của nó xong
            checks.on_job_event(job, event, detail)

    target.state.job_runner.on_event = on_event


def device_from_settings(s: Settings) -> DeviceConfig:
    return DeviceConfig(
        instance_role=s.studio_instance_role, host=s.studio_jetson_host, user=s.studio_jetson_user,
        identity_file=s.studio_jetson_identity_file, agent_url=s.studio_jetson_agent_url,
        device_label=s.studio_jetson_device_label, ros_distro=s.studio_ros_distro)


def report_studio_db(target: FastAPI) -> bool:
    """Lúc khởi động: chưa cấu hình / chưa có DB riêng thì báo host trong log máy chủ (đường dẫn, lý do, lệnh tạo DB).

    Chỉ kiểm cấu hình và file có tồn tại, không mở hay tạo DB (FR-016). Người dùng chỉ thấy mã lỗi trong 503
    (`src/STUDIO_DB.md`).
    """
    try:
        target.state.studio_paths.require_db()
    except StudioUnavailableError as exc:
        print(f"[studio] Backend Training chưa sẵn sàng ({exc.code}): {exc}")
        return False
    return True


def start_job_worker(target: FastAPI) -> bool:
    """Khởi động worker job lúc app khởi động, chỉ khi DB riêng đã có (research R3, T044).

    Việc này chỉ ghi trạng thái job (`running` → `interrupted`; DB chưa nhận thì FR-008a), không quét dữ liệu. Chưa có DB
    hoặc DB hỏng: app vẫn khởi động, worker khởi động muộn ở lần gửi job đầu tiên (`ensure_started`).
    """
    if not target.state.studio_paths.has_db():
        return False
    try:
        target.state.job_runner.start()
    except StudioUnavailableError as exc:
        print(f"Job worker chưa khởi động: {exc}")
        return False
    return True


wire_training(
    app,
    StudioPaths.from_settings(settings),
    # Đặt REVIEW_DB_PATH thì dùng file đó; không thì Neon khi có DATABASE_URL, cuối cùng là review.db trong STUDIO_HOME.
    review_db_path=(settings.review_db_path or "").strip()
    or (None if settings.database_url else settings.resolved_review_db_path()),
    database_url=settings.database_url,
    database_url_unpooled=settings.database_url_unpooled,
    max_steps=settings.studio_train_max_steps,
    max_batch=settings.studio_train_max_batch,
    preflight=preflight_from_settings(settings),
    launch=TrainLaunch(
        num_workers=settings.studio_train_num_workers,
        policy_device=settings.studio_policy_device,
        gpu_min_free_gib=settings.studio_gpu_min_free_gib,
        turbovla_python=Path(settings.studio_turbovla_python) if settings.studio_turbovla_python else None,
    ),
    max_gpu_seconds=settings.demo_gpu_minutes * 60 if settings.demo_mode else None,
    max_gpu_jobs=settings.demo_max_gpu_jobs if settings.demo_mode else None,
    max_parallel_jobs=settings.studio_max_parallel_jobs,
)
wire_eval(
    app,
    app.state.studio_paths,
    protocols_dir=_opt(settings.studio_eval_protocols_dir),
    isaac_python=_opt(settings.studio_isaac_python),
    scripts_dir=_opt(settings.studio_sim_scripts_dir),
    budget_hours=settings.studio_gpu_hours_budget,
    test_seed=settings.studio_test_seed_base,
)
wire_flow(
    app,
    app.state.studio_paths,
    isaac_python=_opt(settings.studio_isaac_python),
    scripts_dir=_opt(settings.studio_sim_scripts_dir),
    device=device_from_settings(settings),
    test_seed=settings.studio_test_seed_base,
    gpu_cost_per_hour=settings.studio_gpu_cost_per_hour,
)
wire_submissions(app, app.state.studio_paths, device=device_from_settings(settings),
                 max_mb=settings.studio_submission_max_mb)
wire_access(app, settings)
# Thêm robot từ gói mô tả tải lên (dùng chung giới hạn dung lượng với gói sàng lọc).
app.state.robot_uploader = RobotUploadService(
    app.state.studio_paths,
    app.state.studio_manager,
    max_bytes=settings.studio_submission_max_mb << 20,
    hf_robots_repo=settings.hf_robots_repo,
    hf_token=settings.hf_token,
)
# Tác vụ thêm từ web và dataset tải lên (ADR-015); dùng chung chỉ mục và giới hạn dung lượng với gói sàng lọc.
app.state.task_store = TaskStore(app.state.studio_paths, app.state.studio_indexer)
app.state.lineage = LineageService(app.state.studio_paths)  # model = dòng huấn luyện (ADR-016)
app.state.dataset_uploader = DatasetUploadService(app.state.studio_paths, app.state.studio_indexer, app.state.task_store,
                                                  max_bytes=settings.studio_submission_max_mb << 20)
# Nhập robot, kịch bản, dataset từ Hugging Face (spec 011, ADR-024): token riêng của người nhập, không có thì HF_TOKEN.
_explicit_access_db = bool((settings.access_db_path or "").strip())
app.state.hf_importer = HfImportService(
    app.state.studio_paths,
    app.state.studio_reader,
    app.state.studio_manager,
    app.state.studio_indexer,
    db_path=settings.resolved_access_db_path() if _explicit_access_db or not settings.database_url else None,
    database_url=settings.database_url,
    database_url_unpooled=settings.database_url_unpooled,
    token_for=lambda email: (app.state.user_settings.user_hf_token(email) if email else None) or settings.hf_token,
)
app.state.studio_indexer.hf_records = app.state.hf_importer.records
# Checkpoint nhập từ HF: bằng chứng duyệt và nút chạy đánh giá lấy tác vụ người nhập đã chọn khi lab không có dataset train
for _svc in ("review_evidence", "ci_pipeline"):
    if getattr(app.state, _svc, None) is not None:
        getattr(app.state, _svc).hf_task_of = app.state.hf_importer.checkpoint_task


app.state.dataset_cloner = DatasetCloneService(app.state.studio_paths, app.state.studio_indexer)
app.state.eval_runs = EvalRunsService(app.state.studio_paths, max_bytes=settings.studio_submission_max_mb << 20)
app.include_router(robot_upload_router, prefix="/api")  # trước training_router: /robots/upload là đường cố định
app.include_router(import_router, prefix="/api")  # /imports, /imports/inspect (spec 011)
app.include_router(dataset_upload_router, prefix="/api")  # /datasets/upload, POST /tasks (ADR-015)
app.include_router(lineage_router, prefix="/api")  # model = dòng huấn luyện (ADR-016)
app.include_router(device_router, prefix="/api")
app.include_router(jetson_bench_router, prefix="/api")  # đo bundle trên Jetson (ADR-025)
app.include_router(live_router, prefix="/api")  # phiên chạy thử trực tiếp (ADR-028)
app.include_router(training_router, prefix="/api")
app.include_router(eval_router, prefix="/api")
app.include_router(eval_run_router, prefix="/api")  # quản lý eval: thống kê, video lỗi, tải gói lên
app.include_router(review_router, prefix="/api")
app.include_router(flow_router, prefix="/api")
app.include_router(check_router, prefix="/api")
app.include_router(submission_router, prefix="/api")
app.include_router(access_router, prefix="/api")
app.include_router(inbox_router, prefix="/api")
app.include_router(settings_router, prefix="/api")
app.include_router(colab_router, prefix="/api")
app.include_router(runner_router, prefix="/api")


@app.get("/health")
async def health():
    return {"status": "ok", "env": settings.app_env}

# Tác vụ shelfpicking_local_data (spec 008, ADR-018): route /api/shelf-local luôn gắn (đã bỏ cờ STUDIO_EXPERIMENTAL_ROUTES khi
# đưa UI lên apps/ai-frontend; openapi.json xuất lại). Việc bỏ cờ cần Long duyệt cùng ADR-018 trong PR.
from src.agents.tools.shelf_local_tools import set_shelf_local_tools  # noqa: E402
from src.api.shelf_local_routes import router as shelf_local_router  # noqa: E402
from src.services.shelf_local_jobs import RetrainWatcher, ShelfLocalJobs  # noqa: E402

app.state.shelf_local = ShelfLocalJobs(
    app.state.flow_service, min_dr_delta=settings.studio_eval_min_dr_delta)
set_shelf_local_tools(app.state.shelf_local)  # tool agent: đọc kết quả, chạy lại (HITL), train có lọc (HITL)
RetrainWatcher(app.state.shelf_local).start()  # vòng train lại: xếp job train khi hai job dữ liệu xong
if getattr(app.state, "review_evidence", None) is not None:
    app.state.review_evidence.local = app.state.shelf_local  # Noise Check / Final Test của tác vụ lấy hàng và bàn giao
if getattr(app.state, "ci_pipeline", None) is not None:
    app.state.ci_pipeline.local = app.state.shelf_local  # Noise Check của CI cho tác vụ lấy hàng và bàn giao
app.include_router(shelf_local_router, prefix="/api")

# Đồng bộ file kết quả qua Neon (prod khác máy GPU): kéo kết quả máy khác đẩy về đúng chỗ cũ trên đĩa, đẩy kết quả của máy này.
from src.services.result_sync import ResultSync, job_lookup_for  # noqa: E402


def _reindex_after_pull() -> None:
    if app.state.studio_paths.has_db():
        app.state.studio_indexer.reindex()


app.state.result_sync = (
    ResultSync(app.state.studio_paths.data_root, database_url=settings.database_url,
               database_url_unpooled=settings.database_url_unpooled, job_lookup=job_lookup_for(app.state.studio_paths),
               on_train_pulled=_reindex_after_pull)
    if settings.database_url and app.state.studio_paths.data_root is not None and settings.result_sync_seconds > 0
    else None
)

# Phần người dùng nhập trong studio.db (sửa / ẩn robot và model, phân công) cũng qua Neon: mất ổ đĩa không mất chúng.
from src.services.user_layer_sync import UserLayerSync  # noqa: E402

app.state.user_layer_sync = (
    UserLayerSync(app.state.studio_paths, database_url=settings.database_url,
                  database_url_unpooled=settings.database_url_unpooled, on_applied=_reindex_after_pull)
    if settings.database_url and app.state.studio_paths.data_root is not None and settings.result_sync_seconds > 0
    else None
)
if app.state.user_layer_sync is not None:
    app.state.studio_manager.on_change = app.state.user_layer_sync.kick
