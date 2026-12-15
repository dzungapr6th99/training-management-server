"""Route chạy cả luồng từ web (spec 005): sinh dữ liệu, test sim, cổng 2, trạng thái thiết bị.

Chỉ import `src.models` (ADR-009); dịch vụ nhận qua DI (`get_flow_service`), nối ở `src/main.py`. Lỗi như route Training
(`_studio_errors`): 503 thiếu cấu hình / DB, 400 đầu vào sai (kể cả "bỏ qua: máy này không có thiết bị"), 409 trùng,
404 không có model.
"""

from __future__ import annotations

from pathlib import PurePosixPath

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from src.api.deps import check_access, forbid_in_demo, get_access_guard, get_flow_service, get_identity
from src.api.training_routes import _studio_errors
from src.models.access import AccessGuard
from src.models.auth import Identity
from src.models.flow import (
    CombineJobRequest,
    DeviceStatus,
    FlowJobSubmitted,
    FlowService,
    Gate2JobRequest,
    GenerateJobRequest,
    JobCases,
    ShelfAnnotationsResponse,
    ShelfBenchmark,
    ShelfBenchmarkRequest,
    ShelfCompareResponse,
    ShelfCurateRequest,
    ShelfCurateResponse,
    ShelfEvalRequest,
    ShelfEvalSummary,
    ShelfFinalTestRequest,
    ShelfGenerateJobRequest,
    ShelfStatus,
    Shop2BenchJobRequest,
    Shop2BenchRun,
    Shop2Inputs,
    ShopkeeperRun,
    SimTestJobRequest,
)
from src.models.shelf_local import ShelfLocalService

router = APIRouter(tags=["flow"])


def _call(fn, *args):
    try:
        with _studio_errors():
            return fn(*args)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/jobs/generate", response_model=FlowJobSubmitted, dependencies=[Depends(forbid_in_demo)])
def start_generate(body: GenerateJobRequest, svc: FlowService = Depends(get_flow_service),
                   identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> FlowJobSubmitted:
    """Sinh dataset trong Isaac (hai worker), convert sang LeRobot; dataset hiện ở màn Datasets khi job xong. Dataset thuộc
    người bấm (spec 006)."""
    out = _call(svc.submit_generate, body)
    guard.claim(identity, "dataset", PurePosixPath(out.result).name)
    guard.claim(identity, "job", str(out.id))
    return out


@router.post("/jobs/generate-shelf", response_model=FlowJobSubmitted, dependencies=[Depends(forbid_in_demo)])
def start_generate_shelf(body: ShelfGenerateJobRequest, svc: FlowService = Depends(get_flow_service),
                         identity: Identity = Depends(get_identity),
                         guard: AccessGuard = Depends(get_access_guard)) -> FlowJobSubmitted:
    """Bước Chuẩn bị của shelf picking: expert trong Isaac ghi demo theo phạm vi bốn nhóm, convert sang LeRobot, ghi độ phủ
    thực tế (`meta/scope.json`). Dataset thuộc người bấm (spec 006)."""
    out = _call(svc.submit_generate_shelf, body)
    guard.claim(identity, "dataset", PurePosixPath(out.result).name)
    guard.claim(identity, "job", str(out.id))
    return out


# ----------------------------------------------------------------------- shelf picking: benchmark, đánh giá, Final Test
@router.get("/shelf/status", response_model=ShelfStatus)
def shelf_status(svc: FlowService = Depends(get_flow_service)) -> ShelfStatus:
    """Tổng quan cho thanh bước và các trang của luồng: benchmark, lượt đánh giá đã chạy (model_id thật), bản ghi cam kết."""
    return _call(svc.shelf_status)


@router.get("/shelf/benchmarks", response_model=list[ShelfBenchmark])
def shelf_benchmarks(svc: FlowService = Depends(get_flow_service)) -> list[ShelfBenchmark]:
    """Các kịch bản cố định (manifest) của shelf picking: số kịch bản khả thi mỗi suite, đã thành development evidence
    chưa."""
    return _call(svc.shelf_benchmarks)


@router.post("/shelf/benchmarks", response_model=FlowJobSubmitted, dependencies=[Depends(forbid_in_demo)])
def start_shelf_benchmark(body: ShelfBenchmarkRequest, svc: FlowService = Depends(get_flow_service),
                          identity: Identity = Depends(get_identity),
                          guard: AccessGuard = Depends(get_access_guard)) -> FlowJobSubmitted:
    """Sinh một split của benchmark bằng sim (job GPU): kịch bản cố định mỗi suite, expert gắn nhãn khả thi. Không ghi đè."""
    out = _call(svc.submit_shelf_benchmark, body)
    guard.claim(identity, "job", str(out.id))
    return out


@router.post("/shelf/benchmarks/{version}/retire", response_model=ShelfBenchmark, dependencies=[Depends(forbid_in_demo)])
def retire_shelf_benchmark(version: str, svc: FlowService = Depends(get_flow_service),
                           identity: Identity = Depends(get_identity)) -> ShelfBenchmark:
    """Đánh dấu benchmark là development evidence (đã dùng kết quả Final Test để phát triển tiếp): không chạy Final Test
    trên nó nữa; lần nghiệm thu sau cần benchmark mới."""
    return _call(svc.retire_benchmark, version, identity.email)


@router.get("/shelf/evals", response_model=list[ShelfEvalSummary])
def shelf_evals(model_id: str | None = None, threshold: float = 80.0,
                svc: FlowService = Depends(get_flow_service)) -> list[ShelfEvalSummary]:
    """Kết quả từng suite của một checkpoint (không có model_id: expert làm mốc) trên mọi benchmark. Kết luận tính ở đây
    (Wilson 95%, năm trạng thái); `threshold` (%) dùng cho split dev, split test dùng ngưỡng đã đóng băng."""
    if not 1 <= threshold <= 100:
        raise HTTPException(status_code=400, detail="ngưỡng phải trong 1–100%")
    return _call(svc.shelf_evals, model_id, threshold / 100)


@router.post("/shelf/evals", response_model=FlowJobSubmitted)
def start_shelf_eval(body: ShelfEvalRequest, svc: FlowService = Depends(get_flow_service),
                     identity: Identity = Depends(get_identity),
                     guard: AccessGuard = Depends(get_access_guard)) -> FlowJobSubmitted:
    """Đánh giá (split dev) một checkpoint, hoặc expert, trên benchmark (job GPU)."""
    out = _call(svc.submit_shelf_eval, body)
    guard.claim(identity, "job", str(out.id))
    return out


@router.get("/shelf/compare", response_model=ShelfCompareResponse)
def shelf_compare(benchmark: str, priority: str = "success", threshold: float = 80.0,
                  svc: FlowService = Depends(get_flow_service)) -> ShelfCompareResponse:
    """So sánh các lượt dev trên cùng benchmark: biên Pareto và đề xuất theo ưu tiên."""
    if priority not in ("success", "speed", "memory", "cost"):
        raise HTTPException(status_code=400, detail="priority phải là success, speed, memory hoặc cost")
    if not 1 <= threshold <= 100:
        raise HTTPException(status_code=400, detail="ngưỡng phải trong 1–100%")
    return _call(svc.shelf_compare, benchmark, priority, threshold / 100)


@router.get("/shelf/annotations", response_model=ShelfAnnotationsResponse)
def shelf_annotations(benchmark: str, model_id: str | None = None, annotate: bool = False,
                      svc: FlowService = Depends(get_flow_service)) -> ShelfAnnotationsResponse:
    """Phân tích lỗi các rollout thất bại trên split dev (tách pha / sự kiện từ trace + gắn nhãn)."""
    return _call(svc.shelf_annotations, benchmark, model_id, annotate)


@router.post("/shelf/curate", response_model=ShelfCurateResponse, dependencies=[Depends(forbid_in_demo)])
def curate_shelf(body: ShelfCurateRequest, svc: FlowService = Depends(get_flow_service),
                 identity: Identity = Depends(get_identity),
                 guard: AccessGuard = Depends(get_access_guard)) -> ShelfCurateResponse:
    """Tuyển chọn kịch bản lỗi dev thành phạm vi sinh demo mới ở dải train (không dùng lại cảnh dev)."""
    out = _call(svc.curate_shelf_failures, body)
    if out.job is not None:
        guard.claim(identity, "dataset", out.dataset_name)
        guard.claim(identity, "job", str(out.job.id))
    return out


@router.post("/shelf/final-test", response_model=FlowJobSubmitted)
def start_final_test(body: ShelfFinalTestRequest, request: Request,
                     svc: FlowService = Depends(get_flow_service),
                     identity: Identity = Depends(get_identity),
                     guard: AccessGuard = Depends(get_access_guard)) -> FlowJobSubmitted:
    """Cam kết (checkpoint, ngưỡng, lý do, ba xác nhận) rồi chạy Final Test một lần. Kết quả là quyết định trong
    simulation, không duyệt checkpoint và không gửi gì tới robot thật: Người duyệt vẫn quyết định."""
    checker = getattr(request.app.state, "gate1_checker", None)
    if checker is not None:
        g1 = checker.check(body.model_id)
        if g1 is None or not g1.passed:
            raise HTTPException(status_code=409, detail="1. Static Check chưa đạt nên không thể chạy Final Test.")
    dev_evals = [e for e in svc.shelf_evals(body.model_id, body.threshold / 100) if e.split == "dev"]
    if dev_evals and dev_evals[-1].outcome == "fail":
        raise HTTPException(status_code=409, detail="2. Noise Check (Dev) không đạt nên không thể chạy Final Test.")
    out = _call(svc.submit_final_test, body, identity.email)
    guard.claim(identity, "job", str(out.id))
    return out


@router.get("/datasets/{dataset_id}/scope")
def dataset_scope(dataset_id: str, svc: FlowService = Depends(get_flow_service)) -> dict:
    """Độ phủ thực tế của dataset shelf picking (meta/scope.json): khoảng đã chọn, min / max và phân bố từng nhóm."""
    return _call(svc.dataset_scope, dataset_id)


@router.post("/jobs/combine", response_model=FlowJobSubmitted)
def start_combine(body: CombineJobRequest, svc: FlowService = Depends(get_flow_service),
                  identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> FlowJobSubmitted:
    """Gộp các dataset (cùng split train / validation) thành một; tùy chọn thêm mã món cho tác vụ shop. Không dùng GPU.
    Dataset của người khác: cần được chia sẻ (403, spec 006). Dataset mới thuộc người bấm."""
    for d in body.dataset_ids:
        check_access(guard, identity, "use", "dataset", d)
    out = _call(svc.submit_combine, body)
    guard.claim(identity, "dataset", PurePosixPath(out.result).name)
    guard.claim(identity, "job", str(out.id))
    return out


def _models_of(body: SimTestJobRequest | Gate2JobRequest) -> list[str]:
    return sorted({m for m in [body.model_id, *body.routes.values()] if m})


@router.get("/jobs/{job_id}/cases", response_model=JobCases)
def job_cases(job_id: int, svc: FlowService = Depends(get_flow_service)) -> JobCases:
    """Trạng thái từng cảnh của job eval shop2 bằng bộ case; job loại khác trả danh sách rỗng."""
    return _call(svc.job_cases, job_id)


@router.get("/jobs/{job_id}/cases/{case}/video", response_class=FileResponse,
            responses={200: {"content": {"video/mp4": {}}, "description": "Video mp4, hỗ trợ HTTP Range"}})
def job_case_video(job_id: int, case: str, kind: str = "single", svc: FlowService = Depends(get_flow_service)):
    """Video một cảnh lỗi của job eval shop2, có ngay khi cảnh đó chạy xong."""
    path = _call(svc.job_case_video, job_id, case, kind)
    if path is None:
        raise HTTPException(status_code=404, detail="video not found")
    return FileResponse(path, media_type="video/mp4")


@router.get("/shopkeeper/fr2", response_model=list[ShopkeeperRun])
def shopkeeper_runs(svc: FlowService = Depends(get_flow_service)) -> list[ShopkeeperRun]:
    return _call(svc.shopkeeper_runs)


@router.get("/shopkeeper/fr2-inputs", response_model=Shop2Inputs)
def shopkeeper_fr2_inputs(svc: FlowService = Depends(get_flow_service)) -> Shop2Inputs:
    """Bundle ZIP U8 và bộ case FR2 để chạy FR2 / cổng 2 bằng bundle (GR00T)."""
    return _call(svc.shop2_inputs)


@router.get("/shopkeeper/bench-runs", response_model=list[Shop2BenchRun])
def shopkeeper_bench_runs(svc: FlowService = Depends(get_flow_service)) -> list[Shop2BenchRun]:
    """Các lượt benchmark shop2: theo suite, món x tay, lớp lỗi x bước, và từng case (setup, prompt, nguyên nhân)."""
    return _call(svc.shop2_bench_runs)


@router.post("/jobs/shop2-bench", response_model=FlowJobSubmitted)
def start_shop2_bench(body: Shop2BenchJobRequest, svc: FlowService = Depends(get_flow_service),
                      identity: Identity = Depends(get_identity),
                      guard: AccessGuard = Depends(get_access_guard)) -> FlowJobSubmitted:
    """Benchmark shop2 của một bundle: các suite / món / tay đã chọn, trên máy này hoặc trên Jetson (API upload)."""
    out = _call(svc.submit_shop2_bench, body)
    guard.claim(identity, "job", str(out.id))
    return out


@router.post("/jobs/simtest", response_model=FlowJobSubmitted)
def start_simtest(body: SimTestJobRequest, svc: FlowService = Depends(get_flow_service),
                  identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> FlowJobSubmitted:
    """Test sim trên seed cố định từ 100000 (20 hoặc 50 episode); model phải qua cổng 1. Model của người khác: cần được
    chia sẻ (403, spec 006)."""
    for m in _models_of(body):
        check_access(guard, identity, "use", "model", m)
    out = _call(svc.submit_simtest, body)
    guard.claim(identity, "job", str(out.id))
    return out


@router.post("/jobs/gate2", response_model=FlowJobSubmitted)
def start_gate2(body: Gate2JobRequest, request: Request,
                svc: FlowService = Depends(get_flow_service),
                identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> FlowJobSubmitted:
    """Cổng 2: export → deploy để đánh giá (chỉ namespace sim) → sim ở máy này, model trên Jetson → kết quả cổng 2.
    Máy không cấu hình Jetson: 400 "bỏ qua: máy này không có thiết bị". Model của người khác: cần được chia sẻ (403)."""
    for m in _models_of(body):
        check_access(guard, identity, "use", "model", m)
    local = body.task_id == "shelfpicking_local_data"
    if local and (not body.model_id or body.routes):
        raise HTTPException(status_code=400, detail="Jetson Check của tác vụ lấy hàng và bàn giao cần đúng một model_id")
    checker = getattr(request.app.state, "gate1_checker", None)
    if checker is not None:
        for m in _models_of(body):
            g1 = checker.check(m)
            if g1 is None or not g1.passed:
                raise HTTPException(status_code=409, detail=f"1. Static Check chưa đạt cho '{m}' nên không thể chạy Jetson Check.")
            if local:  # Noise Check (Dev) của tác vụ này kiểm trong submit_jetson (kết quả gộp, dừng sớm = không đạt)
                continue
            dev_evals = [e for e in svc.shelf_evals(m, 0.8) if e.split == "dev"]
            if dev_evals and dev_evals[-1].outcome == "fail":
                raise HTTPException(status_code=409, detail=f"2. Noise Check (Dev) không đạt cho '{m}' nên không thể chạy Jetson Check.")
    if local:
        shelf_local: ShelfLocalService | None = getattr(request.app.state, "shelf_local", None)
        if shelf_local is None:
            raise HTTPException(status_code=503, detail="máy này chưa nối đánh giá của tác vụ lấy hàng và bàn giao")
        out = _call(shelf_local.submit_jetson, body.model_id, body.episodes)
    else:
        out = _call(svc.submit_gate2, body)
    guard.claim(identity, "job", str(out.id))
    return out


@router.get("/device", response_model=DeviceStatus)
def device(probe: bool = False, svc: FlowService = Depends(get_flow_service)) -> DeviceStatus:
    """Máy này (lab / local) và Jetson cho cổng 2: đã cấu hình chưa; `probe=true` gọi `GET /models` của backend Jetson."""
    return svc.device_status(probe)
