"""Thêm robot từ gói mô tả tải lên (zip URDF + mesh, USD nếu có; hoặc một file .urdf).

`POST /api/robots/upload?id=&name=&kind=&description=&filename=&urdf=&usd=&state_dim=&action_dim=&cameras=`, body là file
(`application/zip` hoặc file .urdf), ghi ra đĩa theo từng đoạn, vượt giới hạn thì 413. Robot thuộc người tải lên
(spec 006). Chỉ import `src.models` (ADR-009).
"""

from __future__ import annotations

import os

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from starlette.requests import ClientDisconnect

from src.api.deps import get_access_guard, get_identity, get_robot_uploader
from src.api.training_routes import _studio_errors
from src.models.access import AccessGuard
from src.models.auth import Identity
from src.models.training import RobotUploader, RobotUploadResult

router = APIRouter(tags=["training"])


@router.post("/robots/upload", response_model=RobotUploadResult, status_code=201,
             openapi_extra={"requestBody": {"required": True, "content": {
                 "application/zip": {"schema": {"type": "string", "format": "binary"}},
                 "application/xml": {"schema": {"type": "string", "format": "binary"}}}}})
async def robot_upload(
    request: Request,
    id: str = Query(min_length=2, max_length=41),
    name: str | None = Query(default=None, max_length=120),
    kind: str | None = Query(default=None, max_length=40),
    description: str | None = Query(default=None, max_length=2000),
    filename: str | None = Query(default=None, max_length=200, description="Tên file gốc (khi tải một file .urdf)"),
    urdf: str | None = Query(default=None, max_length=300, description="URDF trong gói, khi gói có nhiều file"),
    usd: str | None = Query(default=None, max_length=300, description="USD trong gói, khi gói có nhiều file"),
    state_dim: int | None = Query(default=None, ge=1, le=512),
    action_dim: int | None = Query(default=None, ge=1, le=512),
    cameras: str | None = Query(default=None, max_length=300, description="Tên camera, cách nhau bởi dấu phẩy"),
    svc: RobotUploader = Depends(get_robot_uploader),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
) -> RobotUploadResult:
    """Giải nén vào design/<id>, kiểm URDF (XML, có link, mesh tham chiếu có trong gói), tạo robot. USD không bắt buộc:
    thiếu thì robot chưa chạy được trong sim."""
    limit_mb = svc.max_bytes // (1 << 20)
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > svc.max_bytes:
        raise HTTPException(status_code=413, detail=f"gói lớn hơn giới hạn {limit_mb} MB")
    with _studio_errors():
        path = svc.incoming_path()
    size = 0
    try:
        with open(path, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > svc.max_bytes:
                    raise HTTPException(status_code=413, detail=f"gói lớn hơn giới hạn {limit_mb} MB")
                f.write(chunk)
    except ClientDisconnect as exc:
        os.remove(path)
        raise HTTPException(status_code=400, detail="tải lên bị ngắt giữa chừng: tải lại") from exc
    except BaseException:
        os.remove(path)
        raise
    if size == 0:
        os.remove(path)
        raise HTTPException(status_code=400, detail="body rỗng: gửi file .zip hoặc .urdf làm body")
    guard.note(kind="robot", target=id)
    cams = [c.strip() for c in (cameras or "").split(",") if c.strip()]
    with _studio_errors():
        result = svc.upload(path, robot_id=id, name=name, kind=kind, description=description, filename=filename,
                            urdf=urdf, usd=usd, state_dim=state_dim, action_dim=action_dim, cameras=cams)
    guard.claim(identity, "robot", result.id)
    return result
