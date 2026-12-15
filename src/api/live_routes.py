"""Phiên chạy thử trực tiếp (ADR-028): checkpoint đã duyệt chạy trên Jetson nối sim của GPU runner.

- `POST /api/live`: tạo job `live_session` (khách bị chặn ghi ở middleware; bản demo không tạo job).
- `GET /api/live/{job}`: trạng thái job, runner đã nối chưa, bước đang làm.
- `POST /api/live/{job}/stop`: dừng phiên.
- `GET|POST /api/live/{job}/api/{name}`: chuyển tiếp tới API của phiên sim (chỉ các đường trong `LIVE_GET` / `LIVE_POST`;
  không đổi executor).
- `GET /api/live/{job}/camera/{cam}.jpg | .mjpg`: ảnh mới nhất / luồng MJPEG.
- `WS /api/live/{job}/tunnel`: runner giữ job đó nối vào (header `Authorization: Bearer <token runner>`).

Chỉ import `src.models` (ADR-009).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, status
from fastapi.responses import JSONResponse, Response, StreamingResponse

from src.api.deps import forbid_in_demo, get_identity, get_live, get_live_tunnel
from src.api.training_routes import _studio_errors
from src.models.auth import Identity
from src.models.live import (
    CAMERAS,
    LIVE_GET,
    LIVE_POST,
    LiveSessionInfo,
    LiveSessionManager,
    LiveSessionRequest,
    LiveSessionStarted,
    LiveTunnel,
)

router = APIRouter(prefix="/live", tags=["live"])
BOUNDARY = "frame"


@router.post("", response_model=LiveSessionStarted, status_code=202, dependencies=[Depends(forbid_in_demo)])
def start_live(req: LiveSessionRequest, identity: Identity = Depends(get_identity),
               svc: LiveSessionManager = Depends(get_live)) -> LiveSessionStarted:
    with _studio_errors():
        try:
            return LiveSessionStarted(job_id=svc.start(identity, req))
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{job_id}", response_model=LiveSessionInfo)
def live_info(job_id: int, svc: LiveSessionManager = Depends(get_live),
              hub: LiveTunnel = Depends(get_live_tunnel)) -> LiveSessionInfo:
    info = svc.info(job_id)
    if info is None:
        raise HTTPException(status_code=404, detail="không có phiên này")
    return info.model_copy(update={"connected": hub.connected(job_id), "phase": hub.phase(job_id),
                                   "cameras": hub.cameras(job_id)})


@router.post("/{job_id}/stop", status_code=204)
async def stop_live(job_id: int, svc: LiveSessionManager = Depends(get_live),
                    hub: LiveTunnel = Depends(get_live_tunnel)) -> Response:
    try:
        svc.stop(job_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    await hub.stop(job_id)
    return Response(status_code=204)


async def _proxy(job_id: int, name: str, request: Request, hub: LiveTunnel) -> JSONResponse:
    allowed = LIVE_GET if request.method == "GET" else LIVE_POST
    if name not in allowed:
        raise HTTPException(status_code=404, detail="đường này không có trong phiên chạy thử")
    body = None
    if request.method == "POST":
        try:
            body = await request.json()
        except ValueError:
            body = None
    code, out = await hub.request(job_id, request.method, name, request.url.query, body)
    return JSONResponse(out if out is not None else {}, status_code=code)


@router.get("/{job_id}/api/{name}")
async def live_proxy_get(job_id: int, name: str, request: Request,
                         hub: LiveTunnel = Depends(get_live_tunnel)) -> JSONResponse:
    """Đọc từ phiên sim: `state`, `catalog`, `events?after=N` (chờ tối đa 20 s)."""
    return await _proxy(job_id, name, request, hub)


@router.post("/{job_id}/api/{name}")
async def live_proxy_post(job_id: int, name: str, request: Request,
                          hub: LiveTunnel = Depends(get_live_tunnel)) -> JSONResponse:
    """Lệnh tới phiên sim: `plan`, `orders`, `scene`, `demo`, `cancel` (thân JSON như API của phiên)."""
    return await _proxy(job_id, name, request, hub)


@router.get("/{job_id}/camera/{name}")
async def live_camera(job_id: int, name: str, hub: LiveTunnel = Depends(get_live_tunnel)) -> Response:
    cam, _, ext = name.partition(".")
    if cam not in CAMERAS or ext not in ("jpg", "mjpg"):
        raise HTTPException(status_code=404, detail="không có camera này")
    if ext == "jpg":
        img = hub.latest(job_id, cam)
        if img is None:
            raise HTTPException(status_code=404, detail="chưa có ảnh")
        return Response(img, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    async def stream():
        async for img in hub.frames(job_id, cam):
            yield (f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(img)}\r\n\r\n").encode() + img + b"\r\n"

    return StreamingResponse(stream(), media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.websocket("/{job_id}/tunnel")
async def live_tunnel(websocket: WebSocket, job_id: int) -> None:
    svc: LiveSessionManager = websocket.app.state.live_sessions
    hub: LiveTunnel = websocket.app.state.live_hub
    auth = websocket.headers.get("authorization") or ""
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if not token or not svc.runner_owns(job_id, token):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    await websocket.accept()
    await hub.attach(job_id, websocket)
