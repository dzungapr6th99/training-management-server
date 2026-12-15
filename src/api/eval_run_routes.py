"""Quản lý eval: danh sách + thống kê, video từng ca lỗi, tải gói eval lên, xóa.

`POST /api/eval-runs/upload?id=`: body là zip của gói `grasp-eval/1`. Script trong gói chỉ lưu, không chạy.
Chỉ import `src.models` (ADR-009).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from src.api.dataset_upload_routes import _receive_archive
from src.api.deps import check_access, forbid_in_demo, get_access_guard, get_eval_runs, get_identity
from src.api.training_routes import _studio_errors
from src.models.access import AccessGuard
from src.models.auth import Identity
from src.models.eval_runs import EvalRules, EvalRunDetail, EvalRunStore, EvalRunSummary, EvalUploadResult

router = APIRouter(prefix="/eval-runs", tags=["eval-runs"])


def _found(value, what: str):
    if value is None:
        raise HTTPException(status_code=404, detail=f"không có {what}")
    return value


@router.get("", response_model=list[EvalRunSummary])
def list_eval_runs(svc: EvalRunStore = Depends(get_eval_runs)) -> list[EvalRunSummary]:
    """Mọi eval đã nhận, mới nhất trước."""
    with _studio_errors():
        return svc.list()


@router.get("/rules", response_model=EvalRules)
def eval_run_rules(svc: EvalRunStore = Depends(get_eval_runs)) -> EvalRules:
    """Quy định gói eval: mốc capture, các lớp lỗi và bước lỗi được dùng."""
    return svc.rules()


@router.post("/upload", response_model=EvalUploadResult, status_code=201, dependencies=[Depends(forbid_in_demo)],
             openapi_extra={"requestBody": {"required": True, "content": {
                 "application/zip": {"schema": {"type": "string", "format": "binary"}}}}})
async def upload_eval_run(request: Request, id: str = Query(min_length=3, max_length=160),
                          svc: EvalRunStore = Depends(get_eval_runs), identity: Identity = Depends(get_identity),
                          guard: AccessGuard = Depends(get_access_guard)) -> EvalUploadResult:
    """Kiểm cả gói trước khi nhận: ca lỗi nào thiếu video, video ngắn hơn (lỗi + 5 giây) hay thiếu phân tích lỗi thì từ
    chối kèm danh sách lỗi."""
    path = await _receive_archive(request, svc)
    guard.note(kind="eval", target=id)
    with _studio_errors():
        result = await run_in_threadpool(svc.upload, path, eval_id=id)
    guard.claim(identity, "eval", result.id)
    return result


@router.get("/{eval_id}", response_model=EvalRunDetail)
def get_eval_run(eval_id: str, svc: EvalRunStore = Depends(get_eval_runs)) -> EvalRunDetail:
    """Bảng thống kê và từng ca của một eval."""
    with _studio_errors():
        return _found(svc.get(eval_id), f"eval '{eval_id}'")


@router.get("/{eval_id}/video", response_class=FileResponse)
def eval_run_video(eval_id: str, case: str = Query(min_length=1), svc: EvalRunStore = Depends(get_eval_runs)) -> FileResponse:
    """Video của một ca lỗi: từ đầu ca đến ít nhất 5 giây sau lỗi."""
    with _studio_errors():
        return FileResponse(_found(svc.video(eval_id, case), f"video của ca '{case}'"), media_type="video/mp4")


@router.get("/{eval_id}/script", response_class=FileResponse)
def eval_run_script(eval_id: str, svc: EvalRunStore = Depends(get_eval_runs)) -> FileResponse:
    """Script đã chạy ra eval này, tải về để xem."""
    with _studio_errors():
        path = _found(svc.script(eval_id), f"script của eval '{eval_id}'")
    return FileResponse(path, media_type="application/octet-stream", filename=path.name)


@router.delete("/{eval_id}", status_code=204, dependencies=[Depends(forbid_in_demo)])
def delete_eval_run(eval_id: str, svc: EvalRunStore = Depends(get_eval_runs), identity: Identity = Depends(get_identity),
                    guard: AccessGuard = Depends(get_access_guard)) -> None:
    """Xóa hẳn một eval cùng video của nó."""
    guard.note(kind="eval", target=eval_id)
    check_access(guard, identity, "change", "eval", eval_id)
    with _studio_errors():
        if not svc.delete(eval_id):
            raise HTTPException(status_code=404, detail=f"không có eval '{eval_id}'")
