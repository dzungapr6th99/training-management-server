"""Gói sàng lọc (spec 005, US6): xuất ở máy kỹ sư, nộp lên lab server.

- `GET /api/submissions/package?model_id=`: tải zip (checkpoint + kết quả sàng lọc của máy này + manifest sha256).
- `POST /api/submissions?note=`: body là file zip (`Content-Type: application/zip`), chỉ máy `lab` nhận. Không cần
  multipart: body ghi thẳng ra đĩa theo từng đoạn, vượt giới hạn thì 413.
- `GET /api/submissions`, `GET /api/submissions/detail?id=`: gói đã nhận; kết quả trong gói chỉ để tham khảo, không phải
  cổng của lab.

Chỉ import `src.models` (ADR-009); dịch vụ nhận qua DI (`get_submission_service`).
"""

from __future__ import annotations

import os

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect

from src.api.deps import check_access, get_access_guard, get_identity, get_submission_service
from src.api.training_routes import _studio_errors
from src.models.access import AccessGuard
from src.models.auth import Identity
from src.models.submission import Submission, SubmissionDetail, SubmissionService

router = APIRouter(tags=["submissions"])


def _call(fn, *args, **kwargs):
    try:
        with _studio_errors():
            return fn(*args, **kwargs)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/submissions/package", response_class=FileResponse,
            responses={200: {"content": {"application/zip": {}}, "description": "Gói sàng lọc (zip)"}})
def export_package(model_id: str = Query(min_length=1),
                   svc: SubmissionService = Depends(get_submission_service)) -> FileResponse:
    """Xuất gói sàng lọc của một checkpoint trên máy này để nộp lên lab server."""
    path, filename = _call(svc.export_package, model_id)
    return FileResponse(path, media_type="application/zip", filename=filename,
                        background=BackgroundTask(os.remove, path))


@router.post("/submissions", response_model=Submission, status_code=201,
             openapi_extra={"requestBody": {"required": True, "content": {"application/zip": {
                 "schema": {"type": "string", "format": "binary"}}}}})
async def upload_package(request: Request, note: str | None = Query(default=None, max_length=2000),
                         svc: SubmissionService = Depends(get_submission_service),
                         identity: Identity = Depends(get_identity),
                         guard: AccessGuard = Depends(get_access_guard)) -> Submission:
    """Nhận gói sàng lọc (chỉ máy lab). Kiểm sha256 từng file checkpoint; đặt checkpoint vào outputs/ để lab tự chạy
    cổng 1 / test sim / cổng 2. Kết quả của máy kỹ sư chỉ để tham khảo."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > svc.max_bytes:
        raise HTTPException(status_code=413, detail=f"gói lớn hơn giới hạn {svc.max_bytes // (1 << 20)} MB")
    path = _call(svc.incoming_path)
    size = 0
    try:
        with open(path, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > svc.max_bytes:
                    raise HTTPException(status_code=413,
                                        detail=f"gói lớn hơn giới hạn {svc.max_bytes // (1 << 20)} MB")
                f.write(chunk)
    except ClientDisconnect as exc:  # tải lên bị ngắt giữa chừng (mạng, proxy giới hạn body): không phải lỗi máy chủ
        os.remove(path)
        raise HTTPException(status_code=400, detail="tải lên bị ngắt giữa chừng: gói chưa tới đủ, nộp lại") from exc
    except BaseException:
        os.remove(path)
        raise
    if size == 0:
        os.remove(path)
        raise HTTPException(status_code=400, detail="body rỗng: gửi file zip làm body (Content-Type: application/zip)")
    sub = _call(svc.import_package, path, submitted_by=identity.email, note=note,
                before_place=lambda run: check_access(guard, identity, "change", "run", run))
    guard.note(kind="model", target=sub.model_id, placement=sub.placement)
    if sub.placement == "new":  # checkpoint mới trên lab thuộc người nộp (spec 006)
        guard.claim(identity, "run", sub.model_id.split("/", 1)[0])
    return sub


@router.get("/submissions", response_model=list[Submission])
def list_submissions(model_id: str | None = None,
                     svc: SubmissionService = Depends(get_submission_service)) -> list[Submission]:
    """Gói đã nhận ở máy này, mới nhất trước."""
    return _call(svc.list_submissions, model_id)


@router.get("/submissions/detail", response_model=SubmissionDetail)
def submission_detail(id: str = Query(min_length=1),
                      svc: SubmissionService = Depends(get_submission_service)) -> SubmissionDetail:
    """Một gói đã nhận, kèm kết quả sàng lọc của máy kỹ sư (chỉ tham khảo)."""
    result = _call(svc.get_submission, id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"không có gói '{id}'")
    return result
