"""Tải dataset LeRobot v3 lên và thêm tác vụ từ web (ADR-015).

- `POST /api/datasets/upload?id=&task_id=&split=&synthetic=true`: body là file zip, ghi ra đĩa theo từng đoạn, vượt giới
  hạn thì 413. Dataset thuộc người tải lên (spec 006).
- `POST /api/tasks`: tác vụ mới (id, tên, robot, mô tả), chưa có sim. Tác vụ thuộc người thêm.

Chỉ import `src.models` (ADR-009).
"""

from __future__ import annotations

import os
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from src.api.deps import (
    check_access,
    forbid_in_demo,
    get_access_guard,
    get_dataset_cloner,
    get_dataset_uploader,
    get_identity,
    get_job_runner,
    get_task_creator,
)
from src.api.training_routes import _studio_errors
from src.models.access import AccessGuard
from src.models.auth import Identity
from src.models.training import (
    DatasetClone,
    DatasetCloner,
    DatasetCloneRequest,
    DatasetTasks,
    DatasetTasksUpdate,
    DatasetUploader,
    DatasetUploadResult,
    JobRunner,
    TaskCreateRequest,
    TaskCreator,
    TaskSummary,
)

router = APIRouter(tags=["training"])


@router.post("/datasets/upload", response_model=DatasetUploadResult, status_code=201,
             dependencies=[Depends(forbid_in_demo)],
             openapi_extra={"requestBody": {"required": True, "content": {
                 "application/zip": {"schema": {"type": "string", "format": "binary"}}}}})
async def dataset_upload(
    request: Request,
    id: str = Query(min_length=3, max_length=80),
    task_id: str = Query(min_length=1, max_length=64),
    split: Literal["train", "validation"] = Query(description="train: huấn luyện; validation: chọn checkpoint"),
    synthetic: bool = Query(default=False, description="Xác nhận dữ liệu tổng hợp, không có người (bắt buộc true)"),
    svc: DatasetUploader = Depends(get_dataset_uploader),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
) -> DatasetUploadResult:
    """Giải nén vào thư mục tạm, kiểm LeRobot v3 (info, stats, parquet) và thống kê chuẩn hóa, ghi split rồi mới đặt vào
    datasets/lerobot/<id>. Bộ test của lab không phải dataset nên không có split test."""
    path = await _receive_archive(request, svc)
    guard.note(kind="dataset", target=id)
    with _studio_errors():
        result = svc.upload(path, dataset_id=id, task_id=task_id, split=split, synthetic=synthetic)
    guard.claim(identity, "dataset", result.id)
    return result


@router.post("/datasets/{dataset_id}/clone", response_model=DatasetClone, status_code=201,
             dependencies=[Depends(forbid_in_demo)])
def clone_dataset(dataset_id: str, body: DatasetCloneRequest, svc: DatasetCloner = Depends(get_dataset_cloner),
                  identity: Identity = Depends(get_identity),
                  guard: AccessGuard = Depends(get_access_guard)) -> DatasetClone:
    """Clone để sửa prompt: bản mới chỉ có meta/ riêng, data/ (motion) và videos/ (RGB, depth) là link tới bộ gốc."""
    guard.note(kind="dataset", target=body.id, source=dataset_id)
    check_access(guard, identity, "use", "dataset", dataset_id)
    with _studio_errors():
        result = svc.clone(dataset_id, body.id)
    guard.claim(identity, "dataset", result.id)
    return result


@router.get("/datasets/{dataset_id}/tasks", response_model=DatasetTasks)
def dataset_tasks(dataset_id: str, svc: DatasetCloner = Depends(get_dataset_cloner)) -> DatasetTasks:
    """Các câu prompt (task) của dataset, kèm số episode mỗi câu; `editable` = bản clone."""
    with _studio_errors():
        return svc.tasks(dataset_id)


@router.put("/datasets/{dataset_id}/tasks", response_model=DatasetTasks, dependencies=[Depends(forbid_in_demo)])
def update_dataset_tasks(dataset_id: str, body: DatasetTasksUpdate, svc: DatasetCloner = Depends(get_dataset_cloner),
                         identity: Identity = Depends(get_identity),
                         guard: AccessGuard = Depends(get_access_guard)) -> DatasetTasks:
    """Sửa câu prompt của bản clone (ghi đè meta/ của clone, không tạo bản mới; bộ gốc không đổi)."""
    guard.note(kind="dataset", target=dataset_id)
    check_access(guard, identity, "change", "dataset", dataset_id)
    with _studio_errors():
        return svc.set_tasks(dataset_id, {t.task_index: t.task for t in body.tasks})


@router.delete("/datasets/{dataset_id}", status_code=204, dependencies=[Depends(forbid_in_demo)])
def delete_dataset_clone(dataset_id: str, svc: DatasetCloner = Depends(get_dataset_cloner),
                         identity: Identity = Depends(get_identity),
                         guard: AccessGuard = Depends(get_access_guard)) -> None:
    """Xóa bản clone (meta + link). Bộ gốc không xóa được từ đây."""
    guard.note(kind="dataset", target=dataset_id)
    check_access(guard, identity, "change", "dataset", dataset_id)
    with _studio_errors():
        svc.delete(dataset_id)


@router.post("/tasks", response_model=TaskSummary, status_code=201, dependencies=[Depends(forbid_in_demo)])
def create_task(body: TaskCreateRequest, svc: TaskCreator = Depends(get_task_creator),
                identity: Identity = Depends(get_identity),
                guard: AccessGuard = Depends(get_access_guard)) -> TaskSummary:
    """Tác vụ mới cho dataset tải lên: chưa có sim nên chỉ chạy được kiểm tra dữ liệu, huấn luyện, kiểm tra tĩnh.
    Chỉ admin thêm tác vụ (tác vụ quyết định kịch bản và mốc so sánh của cả lab, ADR-023); chế độ dev không kiểm."""
    if guard.enforced(identity) and not identity.admin:
        raise HTTPException(status_code=403, detail="Chỉ admin thêm được tác vụ. Nhờ admin thêm tác vụ cho robot của bạn.")
    guard.note(kind="task", target=body.id)
    with _studio_errors():
        task = svc.create(body)
    guard.claim(identity, "task", task.id)
    return task


@router.put("/foundation-models/groot", status_code=201, dependencies=[Depends(forbid_in_demo)])
async def upload_groot_weights(
    request: Request,
    component: Literal["groot", "cosmos"] = "groot",
    upload_id: UUID | None = None,
    offset: int = Query(default=0, ge=0),
    total: int | None = Query(default=None, gt=0, le=12 << 30),
    svc: DatasetUploader = Depends(get_dataset_uploader),
    runner: JobRunner = Depends(get_job_runner),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
):
    if identity.mode != "dev" and not identity.admin:
        raise HTTPException(403, "Chỉ Admin được nhập trọng số nền")
    if (upload_id is None) != (total is None):
        raise HTTPException(400, "Cần truyền cả upload_id và total khi tải từng phần")
    path = await _receive_archive(request, svc, max_bytes=(64 << 20) if upload_id else (12 << 30))
    try:
        model = "Cosmos-Reason2-2B" if component == "cosmos" else "GR00T-N1.7-3B"
        guard.note(kind="foundation_model", target=model)
        with _studio_errors():
            if upload_id is not None and total is not None:
                received = await run_in_threadpool(runner.append_groot_weights, path, component, str(upload_id), offset, total)
                return {"received": received, "complete": received == total}
            await run_in_threadpool(runner.install_groot_weights, path, component)
        return {"model": model}
    finally:
        os.remove(path)


async def _receive_archive(request, svc, *, max_bytes=None):
    max_bytes = svc.max_bytes if max_bytes is None else max_bytes
    limit_mb = max_bytes // (1 << 20)
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes:
        raise HTTPException(status_code=413, detail=f"file lớn hơn giới hạn {limit_mb} MB")
    with _studio_errors():
        path = svc.incoming_path()
    size = 0
    try:
        with open(path, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(status_code=413, detail=f"file lớn hơn giới hạn {limit_mb} MB")
                f.write(chunk)
    except ClientDisconnect as exc:
        os.remove(path)
        raise HTTPException(status_code=400, detail="tải lên bị ngắt giữa chừng: tải lại") from exc
    except BaseException:
        os.remove(path)
        raise
    if size == 0:
        os.remove(path)
        raise HTTPException(status_code=400, detail="body rỗng: gửi file .zip của dataset làm body")
    return path
