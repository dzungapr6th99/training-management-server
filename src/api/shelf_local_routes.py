"""Route của tác vụ shelfpicking_local_data (spec 008, contracts/api.md).

Router luôn gắn trong `src/main.py`: cờ thử nghiệm đã bỏ khi đưa UI lên `apps/ai-frontend`, `openapi.json` xuất lại; việc này
cần Long duyệt cùng ADR-018 (specs/008-shelfpicking-local-data/report.md mục 1). Chỉ import `src.models` và `src.api`
(ADR-009); dịch vụ lấy từ `app.state.shelf_local`. Lỗi như route flow: 400 đầu vào sai, 404 không có, 409 xung đột.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from src.api.deps import forbid_in_demo, get_identity
from src.api.training_routes import _studio_errors
from src.models.auth import Identity
from src.models.flow import FlowJobSubmitted
from src.models.shelf_local import (
    FilterPreview,
    FilterPreviewRequest,
    ImproveRanges,
    ImproveRangesRequest,
    RetrainPlan,
    RetrainProposal,
    RetrainRequest,
    ShelfLocalBenchmark,
    ShelfLocalBenchmarkRequest,
    ShelfLocalCompare,
    ShelfLocalDatasetRequest,
    ShelfLocalExtendRequest,
    ShelfLocalFailures,
    ShelfLocalFinalTest,
    ShelfLocalFinalTestRequest,
    ShelfLocalGenerateRequest,
    ShelfLocalMedia,
    ShelfLocalPool,
    ShelfLocalPoolRequest,
    ShelfLocalRegression,
    ShelfLocalRescoreRequest,
    ShelfLocalResult,
    ShelfLocalRun,
    ShelfLocalScreeningRequest,
    ShelfLocalService,
    ShelfLocalTrainJobRequest,
    ShelfLocalTrainRequest,
)
from src.models.training import JobSubmitted

router = APIRouter(prefix="/shelf-local", tags=["shelf-local"])


def get_shelf_local(request: Request) -> ShelfLocalService:
    svc = getattr(request.app.state, "shelf_local", None)
    if svc is None:
        raise HTTPException(status_code=503, detail="tác vụ shelfpicking_local_data chưa bật trên máy này")
    return svc


def _call(fn, *args):
    try:
        with _studio_errors():
            return fn(*args)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/benchmarks", response_model=list[ShelfLocalBenchmark])
def list_benchmarks(svc: ShelfLocalService = Depends(get_shelf_local)) -> list[ShelfLocalBenchmark]:
    return _call(svc.list_benchmarks)


@router.post("/benchmarks", response_model=FlowJobSubmitted, dependencies=[Depends(forbid_in_demo)])
def create_benchmark(body: ShelfLocalBenchmarkRequest, svc: ShelfLocalService = Depends(get_shelf_local)) -> FlowJobSubmitted:
    """Tạo kịch bản (job GPU): xét từng slot bằng expert tới khi mỗi suite đủ kịch bản khả thi."""
    return _call(svc.submit_benchmark, body)


@router.post("/screening", response_model=FlowJobSubmitted, dependencies=[Depends(forbid_in_demo)])
def start_screening(body: ShelfLocalScreeningRequest,
                    svc: ShelfLocalService = Depends(get_shelf_local)) -> FlowJobSubmitted:
    """Screening (job GPU): `trials_per_suite` trial mỗi suite trên split dev; checkpoint phải qua cổng 1."""
    return _call(svc.submit_screening, body)


@router.post("/rescore", response_model=FlowJobSubmitted, dependencies=[Depends(forbid_in_demo)])
def start_rescore(body: ShelfLocalRescoreRequest, svc: ShelfLocalService = Depends(get_shelf_local)) -> FlowJobSubmitted:
    """Chấm lại các lượt đã lưu theo luật fc-v2 (job CPU, không sim): ghi `*.fc-v2.jsonl` cạnh file gốc."""
    return _call(svc.submit_rescore, body)


@router.post("/extend", response_model=FlowJobSubmitted, dependencies=[Depends(forbid_in_demo)])
def start_extend(body: ShelfLocalExtendRequest, svc: ShelfLocalService = Depends(get_shelf_local)) -> FlowJobSubmitted:
    """Chạy thêm cho các suite được chọn, trên kịch bản chưa dùng; kết quả gộp với lượt cũ cùng khóa."""
    return _call(svc.submit_extend, body)


@router.post("/generate", response_model=FlowJobSubmitted, dependencies=[Depends(forbid_in_demo)])
def start_generate(body: ShelfLocalGenerateRequest, svc: ShelfLocalService = Depends(get_shelf_local)) -> FlowJobSubmitted:
    """Sinh dataset của tác vụ bằng expert (job GPU); `meta/run_summary.json` đếm lớp lỗi trên mọi lần thử."""
    return _call(svc.submit_generate, body)


@router.get("/runs", response_model=list[ShelfLocalRun])
def list_runs(version: str | None = None, split: str | None = None, model_id: str | None = None,
              svc: ShelfLocalService = Depends(get_shelf_local)) -> list[ShelfLocalRun]:
    return _call(svc.list_runs, version, split, model_id)


@router.get("/results", response_model=ShelfLocalResult)
def results(version: str, split: str = "dev", model_id: str | None = None, threshold: float = 0.8,
            svc: ShelfLocalService = Depends(get_shelf_local)) -> ShelfLocalResult:
    """Kết quả gộp mọi lượt cùng khóa: Σk / Σn, Wilson 95% trên tổng, lớp lỗi, ID / OOD, gợi ý."""
    if not 0 < threshold < 1:
        raise HTTPException(status_code=400, detail="ngưỡng là tỉ lệ trong (0; 1)")
    return _call(svc.results, version, split, model_id, threshold)


@router.get("/media", response_model=ShelfLocalMedia)
def media(version: str, split: str = "dev", model_id: str | None = None,
          svc: ShelfLocalService = Depends(get_shelf_local)) -> ShelfLocalMedia:
    """Video eval lấy mẫu của checkpoint: ảnh tóm tắt mọi lượt đã quay, video chỉ những lượt được giữ (mới nhất trước)."""
    return _call(svc.media, version, split, model_id)


@router.get("/media/file", response_class=FileResponse)
def media_file(version: str, run_id: str, name: str, split: str = "dev", model_id: str | None = None,
               svc: ShelfLocalService = Depends(get_shelf_local)) -> FileResponse:
    """Một file video (mp4) / ảnh tóm tắt (jpg) mà index của lượt đó ghi."""
    path = _call(svc.media_file, version, split, model_id, run_id, name)
    return FileResponse(path, media_type="video/mp4" if name.endswith(".mp4") else "image/jpeg")


@router.post("/final-test", response_model=FlowJobSubmitted, dependencies=[Depends(forbid_in_demo)])
def start_final_test(body: ShelfLocalFinalTestRequest, svc: ShelfLocalService = Depends(get_shelf_local),
                     identity: Identity = Depends(get_identity)) -> FlowJobSubmitted:
    """Kiểm tra cuối trên split test (job GPU), một lần mỗi checkpoint; đóng băng trước khi chạy. Không duyệt checkpoint và
    không gửi gì tới robot thật."""
    return _call(svc.submit_final_test, body, identity.email)


@router.get("/final-test", response_model=ShelfLocalFinalTest | None)
def get_final_test(version: str, model_id: str, svc: ShelfLocalService = Depends(get_shelf_local)):
    return _call(svc.final_test, version, model_id)


@router.post("/benchmarks/{version}/retire", response_model=list[ShelfLocalBenchmark],
             dependencies=[Depends(forbid_in_demo)])
def retire_benchmark(version: str, svc: ShelfLocalService = Depends(get_shelf_local),
                     identity: Identity = Depends(get_identity)) -> list[ShelfLocalBenchmark]:
    """Đánh dấu kịch bản đã dùng cho phát triển: kiểm tra cuối sau đó phải dùng bộ mới (FR-027)."""
    return _call(svc.retire_benchmark, version, identity.email)


@router.get("/retrain/proposal", response_model=RetrainProposal)
def retrain_proposal(version: str, model_id: str, threshold: float = 0.8,
                     svc: ShelfLocalService = Depends(get_shelf_local)) -> RetrainProposal:
    """Đề xuất phạm vi train lại từ kết quả gộp dev: nới nhóm yếu ngoài khoảng, thêm demo khi yếu trong khoảng."""
    return _call(svc.retrain_proposal, version, model_id, threshold)


@router.post("/retrain", response_model=RetrainPlan, dependencies=[Depends(forbid_in_demo)])
def start_retrain(body: RetrainRequest, svc: ShelfLocalService = Depends(get_shelf_local)) -> RetrainPlan:
    """Xếp vòng train lại: hai job sinh dữ liệu (train, validation); job train tiếp từ checkpoint được xếp khi cả hai xong."""
    return _call(svc.submit_retrain, body)


@router.get("/retrain/{plan_id}", response_model=RetrainPlan)
def retrain_plan(plan_id: str, svc: ShelfLocalService = Depends(get_shelf_local)) -> RetrainPlan:
    return _call(svc.retrain_plan, plan_id)


@router.get("/regression", response_model=ShelfLocalRegression)
def regression(version: str, model_id: str, base_model_id: str | None = None, threshold: float = 0.8, split: str = "dev",
               svc: ShelfLocalService = Depends(get_shelf_local)) -> ShelfLocalRegression:
    """Bảng điểm checkpoint mới so với checkpoint cũ (mặc định: checkpoint cha) trên cùng kịch bản: mỗi suite chênh bao
    nhiêu điểm SR, thay đổi rõ hay chưa chắc. Chỉ báo số, không duyệt checkpoint."""
    return _call(svc.regression, version, split, base_model_id, model_id, threshold)


@router.post("/train", response_model=RetrainPlan, dependencies=[Depends(forbid_in_demo)])
def start_train(body: ShelfLocalTrainRequest, svc: ShelfLocalService = Depends(get_shelf_local)) -> RetrainPlan:
    """Train model mới: sinh data train + validation theo khoảng domain randomization đã chọn rồi train (job GPU)."""
    return _call(svc.submit_train_plan, body)


@router.get("/plans", response_model=list[RetrainPlan])
def list_plans(svc: ShelfLocalService = Depends(get_shelf_local)) -> list[RetrainPlan]:
    """Mọi kế hoạch train / train lại, mới nhất trước; `run_name` để đọc đường loss, `model_id` khi train xong."""
    return _call(svc.list_plans)


@router.get("/pool", response_model=ShelfLocalPool)
def pool_status(svc: ShelfLocalService = Depends(get_shelf_local)) -> ShelfLocalPool:
    """Kho dữ liệu cố định: trạng thái, số episode đã ghi, và (khi sẵn sàng) giá trị domain randomization từng episode để
    lọc theo khoảng."""
    return _call(svc.pool_status)


@router.post("/pool", response_model=FlowJobSubmitted, dependencies=[Depends(forbid_in_demo)])
def build_pool(body: ShelfLocalPoolRequest, svc: ShelfLocalService = Depends(get_shelf_local)) -> FlowJobSubmitted:
    """Sinh kho một lần (job GPU dài): mọi nhóm 10–90; kho đã có thì không sinh lại."""
    return _call(svc.submit_pool, body)


@router.post("/filter/preview", response_model=FilterPreview)
def filter_preview(body: FilterPreviewRequest, svc: ShelfLocalService = Depends(get_shelf_local)) -> FilterPreview:
    """Bộ lọc DR ở bước Huấn luyện: số episode của dataset đã chọn khớp khoảng, số kịch bản validation mỗi suite (cảnh báo
    suite dưới 20). Chỉ đọc, không xếp job, không tạo dataset."""
    return _call(svc.filter_preview, body)


@router.get("/compare", response_model=ShelfLocalCompare)
def compare(version: str, threshold: float = 0.8, priority: str = "success",
            svc: ShelfLocalService = Depends(get_shelf_local)) -> ShelfLocalCompare:
    """So sánh các checkpoint đã screening trên bộ dev: chỉ số nghiệp vụ, biên Pareto, đề xuất theo ưu tiên."""
    if priority not in ("success", "speed", "memory", "cost"):
        raise HTTPException(status_code=400, detail="priority phải là success, speed, memory hoặc cost")
    return _call(svc.compare, version, threshold, priority)


@router.get("/failures", response_model=ShelfLocalFailures)
def failures(version: str, model_id: str, svc: ShelfLocalService = Depends(get_shelf_local)) -> ShelfLocalFailures:
    """Trial thất bại trên split dev kèm lớp lỗi FC01–FC08 (bước Cải thiện)."""
    return _call(svc.failures, version, model_id)


@router.post("/improve/ranges", response_model=ImproveRanges)
def improve_ranges(body: ImproveRangesRequest, svc: ShelfLocalService = Depends(get_shelf_local)) -> ImproveRanges:
    """Khoảng lọc DR từ các kịch bản lỗi đã chọn, để điền sẵn bộ lọc ở bước Huấn luyện (lọc dữ liệu đã sinh, không sinh mới)."""
    return _call(svc.improve_ranges, body)


@router.post("/datasets", response_model=FlowJobSubmitted, dependencies=[Depends(forbid_in_demo)])
def create_dataset(body: ShelfLocalDatasetRequest, svc: ShelfLocalService = Depends(get_shelf_local)) -> FlowJobSubmitted:
    """Bước Chuẩn bị: lọc kho cố định theo khoảng, lấy ngẫu nhiên số demo thành dataset shelf_local_<name> (job CPU)."""
    return _call(svc.submit_dataset, body)


@router.post("/jobs/train", response_model=JobSubmitted, dependencies=[Depends(forbid_in_demo)])
def start_train_job(body: ShelfLocalTrainJobRequest, svc: ShelfLocalService = Depends(get_shelf_local),
                    identity: Identity = Depends(get_identity)) -> JobSubmitted:
    """Bước Huấn luyện như POST /api/jobs/train, thêm learning rate / save_freq (Nâng cao) và bộ lọc DR (`filter`: chỉ
    episode khớp khoảng vào train). TẠM: gộp vào route chung khi tích hợp."""
    return JobSubmitted(id=_call(svc.submit_train_job, body, identity.email))
