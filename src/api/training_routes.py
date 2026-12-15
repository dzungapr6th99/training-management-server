"""Route của Training app (ADR-012) — đường dẫn giữ y như `apps/Training-Management-Server`.

Mẫu cho các route chuyển sau (Đạt, T2):
- Một route mỏng: nhận tham số, gọi repository qua `Depends`, trả `response_model`.
- Không SQL, không đọc file ở đây; logic nằm ở `src/services/`.
- Không import `src.services` (test kiến trúc chặn); nhận Protocol từ `src.models`.
- Mỗi route có test ở `tests/test_api/test_training_routes.py`.
- Đổi `response_model` = đổi hợp đồng: sinh lại `apps/ai-frontend/openapi.json`.

Lỗi của service đổi sang HTTP tại `_studio_errors()` (một chỗ cho mọi route):
`StudioUnavailableError` → 503 (thiếu cấu hình / chưa có DB riêng, spec FR-014). Client chỉ nhận mã lỗi
(`public_message`); câu đầy đủ (đường dẫn, lý do, lệnh tạo DB) ghi vào log máy chủ cho host (`src/STUDIO_DB.md`).
"""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from src.api.deps import (
    Viewer,
    check_access,
    forbid_heavy_train_in_demo,
    forbid_in_demo,
    get_access_guard,
    get_dataset_repository,
    get_episode_reader,
    get_gate2_results,
    get_gpu_telemetry,
    get_identity,
    get_job_log_reader,
    get_job_runner,
    get_loss_curve_reader,
    get_robot_design,
    get_studio_indexer,
    get_studio_manager,
    get_studio_reader,
    get_train_metrics_reader,
    get_viewer,
)
from src.config import get_settings
from src.models.access import AccessGuard
from src.models.auth import Identity
from src.models.gate2 import Gate2Reader, Gate2Run
from src.models.robot_design import RobotDesign, RobotDesignReader
from src.models.training import (
    AssignRequest,
    AssignResult,
    DatasetDetail,
    DatasetRepository,
    DatasetSummary,
    DeleteResult,
    DesignDir,
    EpisodeDetail,
    EpisodeList,
    EpisodeReader,
    EpisodeSeries,
    EvalCompare,
    EvalRun,
    GpuLive,
    GpuTelemetry,
    Health,
    IdResult,
    JobCancelResult,
    JobDetail,
    JobEstimates,
    JobLog,
    JobLogReader,
    JobRunner,
    JobSubmitted,
    JobSummary,
    LossCurve,
    LossCurveReader,
    ModelBody,
    ModelDetail,
    ModelSummary,
    Overview,
    ReindexResult,
    RobotBody,
    RobotDetail,
    RobotSummary,
    RunDetail,
    StudioConflictError,
    StudioIncompatibleError,
    StudioIndexer,
    StudioInvalidError,
    StudioManager,
    StudioReader,
    StudioUnavailableError,
    TaskSummary,
    TrainJobRequest,
    TrainMetrics,
    TrainMetricsReader,
    TrainPreviewRequest,
    TrainRun,
)

router = APIRouter(tags=["training"])

host_log = logging.getLogger("studio")
# Câu 503 giống nhau chỉ ghi lại sau khoảng này (giây), để log của host không bị lặp mỗi lần frontend gọi lại.
HOST_LOG_EVERY_SECONDS = 60.0
_host_log_last: dict[str, float] = {}


def _log_for_host(exc: StudioUnavailableError) -> None:
    """Ghi câu đầy đủ của lỗi 503 (đường dẫn, lý do, cách sửa) vào log máy chủ; không gửi cho client."""
    message = str(exc)
    now = time.monotonic()
    last = _host_log_last.get(message)
    if last is not None and now - last < HOST_LOG_EVERY_SECONDS:
        return
    _host_log_last[message] = now
    host_log.warning("[studio] 503 %s: %s", exc.code, message)


def studio_unavailable_http(exc: StudioUnavailableError) -> HTTPException:
    """503 dùng chung cho mọi route đọc DB Training (kể cả `review_routes.py`): người dùng chỉ thấy mã lỗi, host đọc log."""
    _log_for_host(exc)
    return HTTPException(status_code=503, detail=exc.public_message)


@contextmanager
def _studio_errors() -> Iterator[None]:
    """Lỗi service → HTTP, một chỗ cho mọi route.

    Chưa có DB riêng / thiếu cấu hình / DB hỏng → 503 chỉ kèm mã lỗi (cách sửa ghi log cho host); đầu vào sai → 400; trùng → 409; không tương thích
    → 409 `{"message", "problems"}` (như `_bad()` và `assign` của bản cũ).
    """
    try:
        yield
    except StudioUnavailableError as exc:
        raise studio_unavailable_http(exc) from exc
    except StudioIncompatibleError as exc:
        raise HTTPException(status_code=409, detail={"message": "Không tương thích", "problems": exc.problems}) from exc
    except StudioConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except StudioInvalidError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/estimates", response_model=JobEstimates)
def job_estimates(reader: StudioReader = Depends(get_studio_reader)) -> JobEstimates:
    """Căn cứ ước lượng thời gian job (train / chấm validation / test sim) từ các lần chạy trước trên máy này."""
    with _studio_errors():
        return reader.estimates()


@router.get("/datasets", response_model=list[DatasetSummary])
def list_datasets(
    robot: str | None = None,
    task: str | None = None,
    include_old: bool = True,
    repo: DatasetRepository = Depends(get_dataset_repository),
    who: Viewer = Depends(get_viewer),
) -> list[DatasetSummary]:
    """Danh sách dataset người gọi xem được, dataset đang dùng (`status = ok`) lên trước."""
    with _studio_errors():
        return who.visible("dataset", repo.list_datasets(robot=robot, task=task, include_old=include_old))


@router.get("/datasets/{dataset_id}", response_model=DatasetDetail)
def get_dataset(dataset_id: str, repo: DatasetRepository = Depends(get_dataset_repository),
                who: Viewer = Depends(get_viewer)) -> DatasetDetail:
    """Chi tiết một dataset, kèm các lần huấn luyện đã dùng nó."""
    who.must_see("dataset", dataset_id)
    with _studio_errors():
        detail = repo.get_dataset(dataset_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="dataset not found")
    return detail


# ------------------------------------------------------------------------------------- US1: đọc (spec 001 Phụ lục A)
@router.get("/health", response_model=Health)
def health() -> Health:
    """Không đụng DB."""
    return Health(ok=True)


@router.get("/overview", response_model=Overview)
def overview(reader: StudioReader = Depends(get_studio_reader)) -> Overview:
    with _studio_errors():
        return reader.overview()


@router.get("/robots", response_model=list[RobotSummary])
def list_robots(include_hidden: bool = False, reader: StudioReader = Depends(get_studio_reader),
                who: Viewer = Depends(get_viewer), identity: Identity = Depends(get_identity),
                guard: AccessGuard = Depends(get_access_guard)) -> list[RobotSummary]:
    """`include_hidden`: chỉ admin xem robot đã ẩn; người khác xin cũng chỉ nhận robot đang dùng."""
    if include_hidden and guard.enforced(identity) and not identity.admin:
        include_hidden = False
    with _studio_errors():
        return who.visible("robot", reader.list_robots(include_hidden=include_hidden))


@router.get("/design/dirs", response_model=list[DesignDir])
def design_dirs(reader: StudioReader = Depends(get_studio_reader)) -> list[DesignDir]:
    """Thư mục trong design/ kèm file URDF / USD, để điền form robot. Không cần DB."""
    with _studio_errors():
        return reader.design_dirs()


@router.get("/robots/{robot_id}", response_model=RobotDetail)
def get_robot(robot_id: str, reader: StudioReader = Depends(get_studio_reader),
              who: Viewer = Depends(get_viewer)) -> RobotDetail:
    who.must_see("robot", robot_id)
    with _studio_errors():
        detail = reader.get_robot(robot_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="robot not found")
    return detail


@router.get("/gate2", response_model=list[Gate2Run])
def gate2_runs(model_id: str | None = None, runs: Gate2Reader = Depends(get_gate2_results)) -> list[Gate2Run]:
    """Các lượt cổng 2 (sim trên server, Jetson làm actor), mới nhất trước; kết luận theo ngưỡng PRD (success ≥ 80%,
    p95 ≤ 200 ms). `model_id` lọc theo checkpoint."""
    with _studio_errors():
        return runs.list_runs(model_id=model_id)


@router.get("/robots/{robot_id}/design", response_model=RobotDesign)
def robot_design(robot_id: str, design: RobotDesignReader = Depends(get_robot_design)) -> RobotDesign:
    """Khớp theo URDF, USD và giới hạn ghi đè lúc chạy sim, kèm chỗ lệch (đơn vị SI, radian)."""
    with _studio_errors():
        result = design.design(robot_id)
    if result is None:
        raise HTTPException(status_code=404, detail="robot not found")
    return result


_ASSET_TYPES = {".urdf": "application/xml", ".xacro": "application/xml", ".dae": "model/vnd.collada+xml",
                ".obj": "text/plain", ".mtl": "text/plain", ".png": "image/png", ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg"}


@router.get(
    "/robots/{robot_id}/design/files/{path:path}",
    response_class=FileResponse,
    responses={200: {"content": {"application/octet-stream": {}}, "description": "File URDF / mesh / texture của robot"}},
)
def robot_design_file(robot_id: str, path: str, design: RobotDesignReader = Depends(get_robot_design)):
    """File trong thư mục robot cho trình xem 3D; chỉ URDF, mesh, texture, không ra ngoài thư mục robot."""
    with _studio_errors():
        p = design.asset(robot_id, path)
    if p is None:
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(p, media_type=_ASSET_TYPES.get(p.suffix.lower(), "application/octet-stream"))


_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


@router.get(
    "/robots/{robot_id}/image",
    response_class=FileResponse,
    responses={200: {"content": {"image/png": {}}, "description": "Ảnh của robot (ảnh riêng hoặc ảnh chụp mô hình 3D)"}},
)
def robot_image(robot_id: str, design: RobotDesignReader = Depends(get_robot_design)):
    """Ảnh cho thẻ robot: `preview.*` trong thư mục robot nếu có, không thì ảnh chụp mô hình 3D đã lưu. Chưa có thì 404
    (trình duyệt dựng ảnh chụp rồi gửi `PUT /robots/{id}/snapshot`). Header `X-Image-Source`: own / snapshot."""
    with _studio_errors():
        found = design.image(robot_id)
    if found is None:
        raise HTTPException(status_code=404, detail="robot chưa có ảnh")
    path, source = found
    return FileResponse(path, media_type=_IMAGE_TYPES.get(path.suffix.lower(), "application/octet-stream"),
                        headers={"X-Image-Source": source, "Cache-Control": "no-cache"})


@router.put(
    "/robots/{robot_id}/snapshot",
    status_code=204,
    response_class=Response,
    openapi_extra={"requestBody": {"required": True, "content": {"image/png": {"schema": {"type": "string", "format": "binary"}}}}},
)
async def robot_snapshot(robot_id: str, request: Request, design: RobotDesignReader = Depends(get_robot_design)) -> Response:
    """Lưu ảnh chụp mô hình 3D (PNG, body là file ảnh) để thẻ robot dùng lại, GPU chỉ dựng một lần. Chỉ là ảnh cache:
    không đổi thiết kế robot. 400 ảnh sai, 404 không có robot / URDF, 503 chưa cấu hình chỗ lưu."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > 4 << 20:
        raise HTTPException(status_code=413, detail="ảnh chụp quá lớn")
    data = await request.body()
    try:
        with _studio_errors():
            design.save_snapshot(robot_id, data)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return Response(status_code=204)


@router.get("/tasks", response_model=list[TaskSummary])
def list_tasks(reader: StudioReader = Depends(get_studio_reader), who: Viewer = Depends(get_viewer)) -> list[TaskSummary]:
    with _studio_errors():
        return who.visible("task", reader.list_tasks())


@router.get("/runs", response_model=list[TrainRun])
def list_runs(reader: StudioReader = Depends(get_studio_reader), who: Viewer = Depends(get_viewer)) -> list[TrainRun]:
    with _studio_errors():
        return who.visible("run", reader.list_runs())


@router.get("/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: str, reader: StudioReader = Depends(get_studio_reader), who: Viewer = Depends(get_viewer)) -> RunDetail:
    who.must_see("run", run_id)
    with _studio_errors():
        detail = reader.get_run(run_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="run not found")
    return detail


@router.get("/runs/{run_id}/loss", response_model=LossCurve)
def run_loss(run_id: str, curves: LossCurveReader = Depends(get_loss_curve_reader)) -> LossCurve:
    """Đọc log huấn luyện, không cần DB."""
    with _studio_errors():
        return curves.loss_curve(run_id)


@router.get("/runs/{run_id}/metrics", response_model=TrainMetrics)
def run_metrics(
    run_id: str,
    checkpoint: int | None = Query(None, ge=0, description="Bước lưu của checkpoint đang xem: thêm nhận định về nó"),
    metrics: TrainMetricsReader = Depends(get_train_metrics_reader),
) -> TrainMetrics:
    """Loss (thô + EMA), accuracy / % giảm loss, grad norm, learning rate, VRAM theo bước, cộng eval trong sim của các
    checkpoint và các nhận định tóm tắt theo luật. Đọc log; chỉ mục chỉ thêm số episode của dataset và điểm eval."""
    with _studio_errors():
        return metrics.run_metrics(run_id, checkpoint)


@router.get("/gpu-live", response_model=GpuLive)
def gpu_live(gpu: str | None = None, telemetry: GpuTelemetry = Depends(get_gpu_telemetry)) -> GpuLive:
    """Một mẫu nvidia-smi (VRAM, % compute, nhiệt độ, công suất); trang job gọi lại mỗi vài giây khi đang train."""
    return telemetry.sample(gpu) if gpu is not None else telemetry.sample()


@router.get("/models", response_model=list[ModelSummary])
def list_models(
    robot: str | None = None,
    only_final: bool = False,
    include_hidden: bool = False,
    reader: StudioReader = Depends(get_studio_reader),
    who: Viewer = Depends(get_viewer),
) -> list[ModelSummary]:
    with _studio_errors():
        return who.visible("model", reader.list_models(robot=robot, only_final=only_final, include_hidden=include_hidden))


@router.get("/model-download", response_class=StreamingResponse, dependencies=[Depends(forbid_in_demo)])
def model_download_zip(request: Request, id: str, include_optimizer: bool = False,
                       identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)):
    """Stream a trained checkpoint folder as a ZIP64 archive (excludes huge optimizer states by default)."""
    check_access(guard, identity, "use", "model", id)
    try:
        zip_name, entries = request.app.state.model_files(id, include_optimizer=include_optimizer)
    except StudioUnavailableError as exc:
        raise studio_unavailable_http(exc) from exc
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    total_bytes = request.app.state.zip_size(entries)
    headers = {
        "Content-Disposition": f'attachment; filename="{zip_name}"',
        "Content-Length": str(total_bytes),
    }
    return StreamingResponse(request.app.state.stream_zip(entries), media_type="application/zip", headers=headers)


@router.get("/dataset-download", response_class=StreamingResponse, dependencies=[Depends(forbid_in_demo)])
def dataset_download_zip(request: Request, id: str, identity: Identity = Depends(get_identity),
                         guard: AccessGuard = Depends(get_access_guard)):
    """Tải cả thư mục dataset LeRobot thành một file ZIP (ZIP64, stream thẳng từ đĩa, không nén)."""
    check_access(guard, identity, "use", "dataset", id)
    try:
        zip_name, entries = request.app.state.dataset_files(id)
    except StudioUnavailableError as exc:
        raise studio_unavailable_http(exc) from exc
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    headers = {
        "Content-Disposition": f'attachment; filename="{zip_name}"',
        "Content-Length": str(request.app.state.zip_size(entries)),
    }
    return StreamingResponse(request.app.state.stream_zip(entries), media_type="application/zip", headers=headers)


@router.get("/model-detail", response_model=ModelDetail)
def model_detail(id: str, reader: StudioReader = Depends(get_studio_reader), who: Viewer = Depends(get_viewer)) -> ModelDetail:
    who.must_see("model", id)
    with _studio_errors():
        detail = reader.get_model(id)
    if detail is None:
        raise HTTPException(status_code=404, detail="model not found")
    return detail


@router.get("/evals", response_model=list[EvalRun])
def list_evals(
    kind: str | None = None,
    model: str | None = None,
    task: str | None = None,
    level: int | None = None,
    split: str | None = None,
    mine: bool = Query(False, description="Chỉ lượt đánh giá của checkpoint do người gọi hoặc nhóm của người gọi tạo"),
    reader: StudioReader = Depends(get_studio_reader),
    who: Viewer = Depends(get_viewer),
) -> list[EvalRun]:
    with _studio_errors():
        evals = reader.list_evals(kind=kind, model=model, task=task, level=level, split=split)
    if mine:
        return who.team("model", evals, key=lambda e: e.model_id)
    return who.visible("model", evals, key=lambda e: e.model_id)


@router.get("/eval/compare", response_model=EvalCompare)
def eval_compare(
    task: str = "humanoid_pallet",
    level: int | None = None,
    kind: str = "eval",
    reader: StudioReader = Depends(get_studio_reader),
) -> EvalCompare:
    """Các dòng eval của một task đặt cạnh nhau được: cùng khoảng seed, cùng độ dài episode, cùng level."""
    with _studio_errors():
        return reader.compare_evals(task=task, level=level, kind=kind)


@router.get("/datasets/{did}/episodes", response_model=EpisodeList)
def dataset_episodes(
    did: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    q: str | None = None,
    episodes: EpisodeReader = Depends(get_episode_reader),
    who: Viewer = Depends(get_viewer),
) -> EpisodeList:
    who.must_see("dataset", did)
    with _studio_errors():
        result = episodes.list_episodes(did, offset, limit, q)
    if result is None:
        raise HTTPException(status_code=404, detail="dataset not found")
    return result


@router.get("/datasets/{did}/episodes/{ep}", response_model=EpisodeDetail)
def dataset_episode(did: str, ep: int, episodes: EpisodeReader = Depends(get_episode_reader),
                    who: Viewer = Depends(get_viewer)) -> EpisodeDetail:
    who.must_see("dataset", did)
    with _studio_errors():
        result = episodes.episode_detail(did, ep)
    if result is None:
        raise HTTPException(status_code=404, detail="episode not found")
    return result


@router.get("/datasets/{did}/episodes/{ep}/series", response_model=EpisodeSeries)
def dataset_episode_series(did: str, ep: int, episodes: EpisodeReader = Depends(get_episode_reader),
                           who: Viewer = Depends(get_viewer)) -> EpisodeSeries:
    who.must_see("dataset", did)
    with _studio_errors():
        result = episodes.series(did, ep)
    if result is None:
        raise HTTPException(status_code=404, detail="episode not found")
    return result


@router.get(
    "/media/{did}/{camera}/{chunk}/{file}",
    response_class=FileResponse,
    responses={200: {"content": {"video/mp4": {}}, "description": "Video mp4, hỗ trợ HTTP Range"}},
)
def media(did: str, camera: str, chunk: int, file: int, episodes: EpisodeReader = Depends(get_episode_reader),
          who: Viewer = Depends(get_viewer)):
    who.must_see("dataset", did)
    with _studio_errors():
        p = episodes.video_path(did, camera, chunk, file)
    if p is None:
        raise HTTPException(status_code=404, detail="video not found")
    return FileResponse(p, media_type="video/mp4")  # Starlette phục vụ HTTP Range, trình duyệt tua được


@router.get("/jobs", response_model=list[JobSummary])
def list_jobs(reader: StudioReader = Depends(get_studio_reader), who: Viewer = Depends(get_viewer)) -> list[JobSummary]:
    with _studio_errors():
        return who.visible("job", reader.list_jobs())


@router.get("/jobs/{job_id}", response_model=JobDetail)
def job_detail(job_id: int, reader: StudioReader = Depends(get_studio_reader), who: Viewer = Depends(get_viewer)) -> JobDetail:
    who.must_see("job", job_id)
    with _studio_errors():
        detail = reader.get_job(job_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="job not found")
    return detail


@router.get("/jobs/{job_id}/metrics", response_model=TrainMetrics)
def job_metrics(job_id: int, metrics: TrainMetricsReader = Depends(get_train_metrics_reader),
                who: Viewer = Depends(get_viewer)) -> TrainMetrics:
    """Như `/runs/{id}/metrics` nhưng đọc cả log của job (cập nhật trong lúc job train đang chạy)."""
    who.must_see("job", job_id)
    with _studio_errors():
        out = metrics.job_metrics(job_id)
    if out is None:
        raise HTTPException(status_code=404, detail="job not found")
    return out


@router.get("/jobs/{job_id}/log", response_model=JobLog)
def job_log(
    job_id: int, tail: int = Query(80, ge=1, le=500), logs: JobLogReader = Depends(get_job_log_reader),
    who: Viewer = Depends(get_viewer),
) -> JobLog:
    """Đọc file log, không cần DB."""
    who.must_see("job", job_id)
    with _studio_errors():
        return logs.tail_log(job_id, tail)


# --------------------------------------------------------------------------------- US2: quản lý + reindex (#23–32)
@router.post("/reindex", response_model=ReindexResult)
def reindex(indexer: StudioIndexer = Depends(get_studio_indexer)) -> ReindexResult:
    """Quét lại thư mục dữ liệu, chỉ ghi DB riêng; chỉnh sửa của người dùng giữ nguyên."""
    with _studio_errors():
        return indexer.reindex()


@router.post("/robots", response_model=IdResult)
def robot_create(body: RobotBody, manager: StudioManager = Depends(get_studio_manager),
                 identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> IdResult:
    with _studio_errors():
        rid = manager.create_robot(body.model_dump())
    guard.claim(identity, "robot", rid)
    return IdResult(id=rid)


@router.put("/robots/{robot_id}", response_model=IdResult)
def robot_update(robot_id: str, body: RobotBody, manager: StudioManager = Depends(get_studio_manager),
                 identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> IdResult:
    """Chỉ field có gửi lên mới đổi (`model_fields_set`), `id` bỏ qua. Chủ robot hoặc admin (spec 006)."""
    check_access(guard, identity, "change", "robot", robot_id)
    patch = {k: v for k, v in body.model_dump().items() if k in body.model_fields_set and k != "id"}
    with _studio_errors():
        r = manager.update_robot(robot_id, patch)
    if r is None:
        raise HTTPException(status_code=404, detail="robot not found")
    return IdResult(id=r)


@router.delete("/robots/{robot_id}", response_model=DeleteResult)
def robot_delete(robot_id: str, manager: StudioManager = Depends(get_studio_manager),
                 identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> DeleteResult:
    check_access(guard, identity, "change", "robot", robot_id)
    with _studio_errors():
        mode = manager.delete_robot(robot_id)
    if mode is None:
        raise HTTPException(status_code=404, detail="robot not found")
    note = (f"Đã xoá robot và thư mục design/{robot_id} (tải lên từ web)." if mode == "removed_with_files"
            else "Chỉ bỏ khỏi studio; file URDF/USD/CAD trong design/ không bị xoá.")
    return DeleteResult(result=mode, note=note)


@router.post("/robots/{robot_id}/restore", response_model=IdResult)
def robot_restore(robot_id: str, manager: StudioManager = Depends(get_studio_manager),
                  identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> IdResult:
    if guard.enforced(identity) and not identity.admin:
        raise HTTPException(status_code=403, detail="Chỉ admin khôi phục được robot đã ẩn.")
    with _studio_errors():
        r = manager.restore_robot(robot_id)
    if r is None:
        raise HTTPException(status_code=404, detail="robot không ở trạng thái đã xoá")
    return IdResult(id=robot_id)


@router.post(
    "/robots/{robot_id}/assign",
    response_model=AssignResult,
    responses={409: {"description": 'Không tương thích: detail = {"message": "Không tương thích", "problems": [...]}'}},
)
def assign(robot_id: str, body: AssignRequest, manager: StudioManager = Depends(get_studio_manager),
           identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> AssignResult:
    check_access(guard, identity, "change", "robot", robot_id)
    if body.ref_id and body.slot in ("dataset", "model"):
        check_access(guard, identity, "use", body.slot, body.ref_id)
    with _studio_errors():
        ok = manager.assign(robot_id, body.slot, body.ref_id, body.note)
    if ok is None:
        raise HTTPException(status_code=404, detail="robot not found")
    return AssignResult(ok=True)


@router.post("/models", response_model=IdResult)
def model_register(body: ModelBody, manager: StudioManager = Depends(get_studio_manager),
                   identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> IdResult:
    with _studio_errors():
        mid = manager.register_model(body.model_dump())
    guard.claim(identity, "model", mid)
    return IdResult(id=mid)


@router.put("/model-edit", response_model=IdResult)
def model_update(id: str, body: ModelBody, manager: StudioManager = Depends(get_studio_manager),
                 identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> IdResult:
    """Chỉ field có gửi lên mới đổi (`model_fields_set`). Chủ model (chủ run) hoặc admin (spec 006)."""
    check_access(guard, identity, "change", "model", id)
    patch = {k: v for k, v in body.model_dump().items() if k in body.model_fields_set}
    with _studio_errors():
        r = manager.update_model(id, patch)
    if r is None:
        raise HTTPException(status_code=404, detail="model not found")
    return IdResult(id=r)


@router.delete("/model-edit", response_model=DeleteResult)
def model_delete(id: str, manager: StudioManager = Depends(get_studio_manager),
                 identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> DeleteResult:
    check_access(guard, identity, "change", "model", id)
    with _studio_errors():
        mode = manager.delete_model(id)
    if mode is None:
        raise HTTPException(status_code=404, detail="model not found")
    return DeleteResult(result=mode, note="Chỉ bỏ khỏi studio; checkpoint trên đĩa không bị xoá.")


@router.post("/model-restore", response_model=IdResult)
def model_restore(id: str, manager: StudioManager = Depends(get_studio_manager),
                  identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> IdResult:
    check_access(guard, identity, "change", "model", id)
    with _studio_errors():
        r = manager.restore_model(id)
    if r is None:
        raise HTTPException(status_code=404, detail="model không ở trạng thái đã xoá")
    return IdResult(id=id)


# --------------------------------------------------------------------------------- US3: job huấn luyện (#33–34)
@router.post("/jobs/train", response_model=JobSubmitted)
def start_train(body: TrainJobRequest, runner: JobRunner = Depends(get_job_runner),
                identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> JobSubmitted:
    """Đầu vào sai → 400; trùng run đang chờ / chạy → 409; chưa có DB → 503 và không ghi job. Dataset của người khác: cần
    được chia sẻ (403, spec 006); run tạo ra thuộc người bấm."""
    use_legacy_defaults = (
        body.mode_id is None
        and body.modules is None
        and body.params is None
        and body.gpu_id is None
        and body.model_type in ("act", "smolvla", "turbovla")
    )
    steps = (100 if body.steps is None else body.steps) if use_legacy_defaults else body.steps
    batch_size = (8 if body.batch_size is None else body.batch_size) if use_legacy_defaults else body.batch_size
    forbid_heavy_train_in_demo(steps if steps is not None else 100, batch_size if batch_size is not None else 8)
    check_access(guard, identity, "use", "dataset", body.dataset_id)
    check_access(guard, identity, "change", "run", body.run_name)  # không ghi chồng run của người khác
    if body.init_model_id:  # huấn luyện tiếp từ checkpoint của người khác: cần được chia sẻ (spec 006)
        check_access(guard, identity, "use", "model", body.init_model_id)
    if body.validation_dataset_id:
        check_access(guard, identity, "use", "dataset", body.validation_dataset_id)
    with _studio_errors():
        if get_settings().demo_mode and not use_legacy_defaults and (steps is None or batch_size is None):
            prev = runner.preview_train(
                dataset_id=body.dataset_id, model_type=body.model_type, steps=steps, batch_size=batch_size,
                run_name=body.run_name, mode_id=body.mode_id, modules=body.modules, params=body.params,
                gpu_id=body.gpu_id, init_model_id=body.init_model_id, target=body.target,
                **({"inputs": body.inputs} if body.inputs is not None else {}),
            )
            forbid_heavy_train_in_demo(prev["params"]["steps"], prev["params"]["batch_size"])
        kwargs = {
            "dataset_id": body.dataset_id,
            "model_type": body.model_type,
            "steps": steps,
            "batch_size": batch_size,
            "run_name": body.run_name,
        }
        for opt in ("init_model_id", "validation_dataset_id", "validation_holdout", "mode_id", "modules", "params", "gpu_id", "inputs"):
            val = getattr(body, opt)
            if val is not None:
                kwargs[opt] = val
        if body.target != "runner":
            kwargs["target"] = body.target
        if body.target == "runner":
            extra: dict[str, object] = {}
            if identity.email:
                extra["owner_email"] = identity.email
            if body.runner_id:
                extra["runner_id"] = body.runner_id
            if extra:
                kwargs["extra_params"] = extra
        jid = runner.submit_train(**kwargs)
    guard.claim(identity, "run", body.run_name)
    guard.claim(identity, "job", str(jid))
    return JobSubmitted(id=jid)


@router.post("/jobs/{job_id}/cancel", response_model=JobCancelResult)
def job_cancel(job_id: int, runner: JobRunner = Depends(get_job_runner),
               identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> JobCancelResult:
    check_access(guard, identity, "change", "job", str(job_id))
    with _studio_errors():
        r = runner.cancel(job_id)
    if r is None:
        raise HTTPException(status_code=404, detail="job not found")
    return JobCancelResult(status=r)


@router.post("/jobs/train/preview")
def train_preview(body: TrainPreviewRequest, runner: JobRunner = Depends(get_job_runner),
                  identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)):
    check_access(guard, identity, "use", "dataset", body.dataset_id)
    with _studio_errors():
        return runner.preview_train(
            dataset_id=body.dataset_id,
            model_type=body.model_type,
            steps=body.steps,
            batch_size=body.batch_size,
            run_name=body.run_name,
            mode_id=body.mode_id,
            modules=body.modules,
            params=body.params,
            gpu_id=body.gpu_id,
            init_model_id=body.init_model_id,
            target=body.target,
            **({"inputs": body.inputs} if body.inputs is not None else {}),
        )


@router.get("/train-configs")
def train_configs_list(request: Request, gpu: GpuTelemetry = Depends(get_gpu_telemetry)):
    state = request.app.state
    with _studio_errors():
        configs = state.train_configs.list_configs(state.studio_paths)
        sample = gpu.sample()
        return {"configs": configs, "gpus": sample.gpus, "gpu": sample.gpu,
                "can_train_lerobot": state.job_runner.can_train(),
                "groot_datasets": state.job_runner.presets.prepared_datasets(),
                "groot_weights": state.job_runner.presets.groot_weights_status()}


@router.get("/train-configs/{cid}")
def train_config_get(cid: str, request: Request):
    with _studio_errors():
        config = request.app.state.train_configs.get_config(request.app.state.studio_paths, cid)
    if config is None:
        raise HTTPException(404, "config not found")
    return {key: value for key, value in config.items() if not key.startswith("_")}


@router.post("/train-configs")
def train_config_upload(body: dict, request: Request, identity: Identity = Depends(get_identity)):
    if identity.mode != "dev" and not identity.admin:
        raise HTTPException(403, "Administrator required")
    with _studio_errors():
        try:
            return request.app.state.train_configs.save_config(request.app.state.studio_paths, body, trusted=identity.admin)
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc


@router.delete("/train-configs/{cid}")
def train_config_delete(cid: str, request: Request, identity: Identity = Depends(get_identity)):
    if identity.mode != "dev" and not identity.admin:
        raise HTTPException(403, "Administrator required")
    with _studio_errors():
        result = request.app.state.train_configs.delete_config(request.app.state.studio_paths, cid)
    if result is None:
        raise HTTPException(404, "uploaded config not found")
    return {"result": result}


class PrepareGrootBody(BaseModel):
    dataset_id: str


class ExportBundleBody(BaseModel):
    model_id: str
    bundle_id: str
    version: str
    robot_id: str = "yellowarm_orca_dual"
    sim_namespace: str = "yellowarm_sim"
    exec_steps: int = 16
    cameras: str | None = None
    dataset_id: str | None = None
    gpu_id: str | None = None
    overwrite: bool = False


@router.post("/jobs/export-bundle", dependencies=[Depends(forbid_in_demo)])
def start_export_bundle(body: ExportBundleBody, runner: JobRunner = Depends(get_job_runner),
                        identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)):
    check_access(guard, identity, "use", "model", body.model_id)
    with _studio_errors():
        jid, bundle_file = runner.submit_export_bundle(
            model_id=body.model_id,
            bundle_id=body.bundle_id,
            version=body.version,
            robot_id=body.robot_id,
            sim_namespace=body.sim_namespace,
            exec_steps=body.exec_steps,
            cameras=body.cameras,
            dataset_id=body.dataset_id,
            gpu_id=body.gpu_id,
            overwrite=body.overwrite,
        )
    guard.claim(identity, "job", str(jid))
    return {"id": jid, "bundle_file": bundle_file}


@router.post("/jobs/prepare-groot", dependencies=[Depends(forbid_in_demo)])
def start_prepare_groot(body: PrepareGrootBody, runner: JobRunner = Depends(get_job_runner),
                        identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)):
    check_access(guard, identity, "use", "dataset", body.dataset_id)
    with _studio_errors():
        jid = runner.submit_prepare_groot(body.dataset_id)
    guard.claim(identity, "job", str(jid))
    return {"id": jid}


class ResumeBody(BaseModel):
    batch_size: int | None = None
    steps: int | None = None


@router.post("/jobs/{jid}/resume", dependencies=[Depends(forbid_in_demo)])
def job_resume(jid: int, body: ResumeBody | None = None, runner: JobRunner = Depends(get_job_runner),
               identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)):
    check_access(guard, identity, "change", "job", str(jid))
    with _studio_errors():
        new_jid, _ = runner.submit_resume(
            jid,
            batch_size=body.batch_size if body else None,
            steps=body.steps if body else None,
        )
    guard.claim(identity, "job", str(new_jid))
    return {"id": new_jid}
