"""Quản lý thiết bị robot (Robot-Agent-Monitor-Rust) và gói VLA bundle qua HTTP (ADR-009).

Phân quyền:
- Xem (`GET /devices`, `/status`, `/models`, `GET /bundles`, `/download`): mọi người dùng.
- Thao tác kỹ thuật (thêm/sửa thiết bị, tải/xóa bundle, điều khiển model trên robot, deploy bundle đã qua Gate 2):
  người dùng đã đăng nhập (Engineer / Admin).
- Xóa thiết bị (`DELETE /devices/{did}`) hoặc vượt cảnh báo Jetson Check (`force=True`): chỉ Admin (hoặc chế độ dev).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.requests import ClientDisconnect

from src.api.deps import (
    forbid_in_demo,
    get_access_guard,
    get_bundle_max_bytes,
    get_devices,
    get_identity,
)
from src.api.training_routes import _studio_errors
from src.models.access import AccessGuard
from src.models.auth import Identity
from src.models.devices import (
    DeployBody,
    DeviceBody,
    DeviceCommand,
    DeviceConflictError,
    DeviceManager,
    DeviceModelPatch,
    InvalidDeviceError,
    RemoteDeviceError,
)

router = APIRouter(tags=["devices"])


def _require_admin(identity: Identity, detail: str = "Chỉ Admin mới thực hiện được thao tác này") -> None:
    if identity.mode != "dev" and not identity.admin:
        raise HTTPException(status_code=403, detail=detail)


def _dev(devices: DeviceManager, did: str) -> dict:
    with _studio_errors():
        d = devices.get_device(did)
    if not d:
        raise HTTPException(status_code=404, detail="device not found")
    return d


def _remote(fn, *a, **kw):
    """Gọi service / robot-agent, chuyển lỗi nghiệp vụ và lỗi HTTP từ robot sang HTTPException."""
    try:
        with _studio_errors():
            return fn(*a, **kw)
    except InvalidDeviceError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except DeviceConflictError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except RemoteDeviceError as e:
        code = e.status if e.status in (400, 401, 404, 409, 413) else 502
        raise HTTPException(status_code=code, detail=str(e)) from e


@router.get("/devices")
def device_list(devices: DeviceManager = Depends(get_devices)):
    with _studio_errors():
        return devices.list_devices()


@router.post("/devices", dependencies=[Depends(forbid_in_demo)])
def device_create(
    body: DeviceBody,
    devices: DeviceManager = Depends(get_devices),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
):
    guard.note(kind="device", target=body.id or "")
    did = _remote(devices.create_device, body.model_dump())
    return {"id": did}


@router.put("/devices/{did}", dependencies=[Depends(forbid_in_demo)])
def device_update(
    did: str,
    body: DeviceBody,
    devices: DeviceManager = Depends(get_devices),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
):
    guard.note(kind="device", target=did)
    patch = {k: v for k, v in body.model_dump().items() if k in body.model_fields_set and k != "id"}
    r = _remote(devices.update_device, did, patch)
    if r is None:
        raise HTTPException(status_code=404, detail="device not found")
    return {"id": r}


@router.delete("/devices/{did}", dependencies=[Depends(forbid_in_demo)])
def device_delete(
    did: str,
    devices: DeviceManager = Depends(get_devices),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
):
    _require_admin(identity, "Chỉ Admin mới được xóa thiết bị")
    guard.note(kind="device", target=did)
    with _studio_errors():
        deleted = devices.delete_device(did)
    if not deleted:
        raise HTTPException(status_code=404, detail="device not found")
    return {"deleted": True}


@router.get("/devices/{did}/status")
def device_status(did: str, devices: DeviceManager = Depends(get_devices)):
    return devices.status(_dev(devices, did))


@router.get("/devices/{did}/models")
def device_models(did: str, devices: DeviceManager = Depends(get_devices)):
    return _remote(devices.call, _dev(devices, did), "GET", "/api/vla/bundles")


@router.post("/devices/{did}/models", dependencies=[Depends(forbid_in_demo)])
def device_deploy(
    did: str,
    body: DeployBody,
    devices: DeviceManager = Depends(get_devices),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
):
    """Cài bundle đã được duyệt. Admin có thể vượt cảnh báo Jetson Check khi ghi lý do."""
    reason = (body.reason or "").strip()
    if body.force:
        _require_admin(identity, "Chỉ Admin mới được vượt cảnh báo Jetson Check")
        if not reason:
            raise HTTPException(status_code=422, detail="Cần ghi lý do vượt cảnh báo Jetson Check")
    guard.note(kind="device", target=did, bundle=body.bundle, force=body.force, reason=reason or None)
    return _remote(
        devices.deploy, _dev(devices, did), body.bundle, body.display_name, body.notes, body.enable, body.force
    )


@router.put("/devices/{did}/models/{mid}", dependencies=[Depends(forbid_in_demo)])
def device_model_update(
    did: str,
    mid: int,
    body: DeviceModelPatch,
    devices: DeviceManager = Depends(get_devices),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
):
    guard.note(kind="device", target=did, model_index=mid)
    patch = {k: v for k, v in body.model_dump().items() if k in body.model_fields_set}
    return _remote(devices.call, _dev(devices, did), "PUT", f"/api/vla/bundles/{mid}", patch, 120)


@router.delete("/devices/{did}/models/{mid}", dependencies=[Depends(forbid_in_demo)])
def device_model_delete(
    did: str,
    mid: int,
    devices: DeviceManager = Depends(get_devices),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
):
    guard.note(kind="device", target=did, model_index=mid)
    return _remote(devices.call, _dev(devices, did), "DELETE", f"/api/vla/bundles/{mid}", None, 120)


@router.post("/devices/{did}/command", dependencies=[Depends(forbid_in_demo)])
def device_command(
    did: str,
    body: DeviceCommand,
    devices: DeviceManager = Depends(get_devices),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
):
    """Chạy thử lệnh điều khiển cho model đã deploy trên robot."""
    guard.note(kind="device", target=did, profile_id=body.profile_id)
    return _remote(
        devices.call,
        _dev(devices, did),
        "POST",
        "/api/vla/commands",
        {"profileId": body.profile_id, "task": body.task},
        780,
    )


@router.post("/devices/{did}/stop", dependencies=[Depends(forbid_in_demo)])
def device_stop(
    did: str,
    devices: DeviceManager = Depends(get_devices),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
):
    guard.note(kind="device", target=did)
    return _remote(devices.call, _dev(devices, did), "POST", "/api/vla/stop")


@router.get("/bundles")
def bundle_list(devices: DeviceManager = Depends(get_devices)):
    with _studio_errors():
        return devices.list_bundles()


@router.get("/bundles/{name}/download")
def bundle_download(name: str, devices: DeviceManager = Depends(get_devices)):
    p = _remote(devices.bundle_path, name)
    if not p.is_file():
        raise HTTPException(status_code=404, detail="bundle not found")
    return FileResponse(p, media_type="application/zip", filename=p.name)


@router.put("/bundles/{name}", dependencies=[Depends(forbid_in_demo)])
async def bundle_upload(
    name: str,
    request: Request,
    devices: DeviceManager = Depends(get_devices),
    max_bytes: int = Depends(get_bundle_max_bytes),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
):
    """Nhận gói bundle ZIP theo dòng, kiểm tra manifest & sha256 trước khi đưa vào thư mục bundles."""
    guard.note(kind="bundle", target=name)
    tmp, dest = _remote(devices.begin_bundle, name)
    try:
        size = 0
        with open(tmp, "xb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(status_code=413, detail="Bundle too large")
                f.write(chunk)
        return {"name": _remote(devices.finish_bundle, tmp, dest)}
    except ClientDisconnect as exc:
        raise HTTPException(status_code=400, detail="tải lên bị ngắt giữa chừng: tải lại") from exc
    finally:
        tmp.unlink(missing_ok=True)


@router.delete("/bundles/{name}", dependencies=[Depends(forbid_in_demo)])
def bundle_delete(
    name: str,
    devices: DeviceManager = Depends(get_devices),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
):
    guard.note(kind="bundle", target=name)
    existed = _remote(devices.delete_bundle, name)
    if not existed:
        raise HTTPException(status_code=404, detail="bundle not found")
    return {"deleted": True}
