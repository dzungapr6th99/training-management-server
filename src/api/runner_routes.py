"""API cho GPU Runner phân tán (ADR-020): quản lý token theo `Identity` và nhận/báo kết quả job qua Runner Token."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, Header, HTTPException, Response, status
from fastapi.responses import PlainTextResponse

from src.api.deps import get_identity, get_runner_service
from src.models.auth import Identity
from src.models.runner import (
    RunnerClaimRequest,
    RunnerClaimResponse,
    RunnerCreatedResponse,
    RunnerCreateRequest,
    RunnerError,
    RunnerFinishRequest,
    RunnerHeartbeatRequest,
    RunnerLogRequest,
    RunnerManager,
    RunnerSummary,
)

router = APIRouter(prefix="/runners", tags=["runners"])
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _extract_runner_token(
    authorization: str | None = Header(default=None),
    x_runner_token: str | None = Header(default=None),
) -> str:
    if x_runner_token:
        return x_runner_token.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Thiếu runner token (Bearer hoặc X-Runner-Token)")


def _require_runner(
    raw_token: str = Depends(_extract_runner_token),
    svc: RunnerManager = Depends(get_runner_service),
) -> dict:
    try:
        return svc.authenticate(raw_token)
    except RunnerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.get("", response_model=list[RunnerSummary])
def list_runners(
    identity: Identity = Depends(get_identity),
    svc: RunnerManager = Depends(get_runner_service),
) -> list[RunnerSummary]:
    return svc.list_runners(identity)


@router.post("", response_model=RunnerCreatedResponse, status_code=status.HTTP_201_CREATED)
def create_runner(
    req: RunnerCreateRequest,
    identity: Identity = Depends(get_identity),
    svc: RunnerManager = Depends(get_runner_service),
) -> RunnerCreatedResponse:
    try:
        return svc.create_runner(identity, req)
    except RunnerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.delete("/{runner_id}", status_code=status.HTTP_204_NO_CONTENT)
def revoke_runner(
    runner_id: str,
    identity: Identity = Depends(get_identity),
    svc: RunnerManager = Depends(get_runner_service),
) -> Response:
    try:
        svc.revoke_runner(runner_id, identity)
    except RunnerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/script", response_class=PlainTextResponse)
def download_runner_script(
    _runner: dict = Depends(_require_runner),
) -> PlainTextResponse:
    """Tải `scripts/gpu_runner.py` trực tiếp từ server (xác thực bằng Runner Token, không cần clone repo private)."""
    p = _REPO_ROOT / "scripts" / "gpu_runner.py"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy scripts/gpu_runner.py trên server")
    return PlainTextResponse(p.read_text(encoding="utf-8"), media_type="text/x-python; charset=utf-8")


@router.get("/hf-sync", response_class=PlainTextResponse)
def download_hf_sync(
    _runner: dict = Depends(_require_runner),
) -> PlainTextResponse:
    """Tải `src/services/hf_sync.py` kèm theo cho runner (xác thực bằng Runner Token)."""
    p = _REPO_ROOT / "src" / "services" / "hf_sync.py"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy src/services/hf_sync.py trên server")
    return PlainTextResponse(p.read_text(encoding="utf-8"), media_type="text/x-python; charset=utf-8")


@router.get("/jetson-bench-script", response_class=PlainTextResponse)
def download_jetson_bench_script(
    _runner: dict = Depends(_require_runner),
) -> PlainTextResponse:
    """Tải `scripts/jetson_bench.py`, đặt cạnh `gpu_runner.py` trên máy có `[jetson]` (ADR-025)."""
    p = _REPO_ROOT / "scripts" / "jetson_bench.py"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy scripts/jetson_bench.py trên server")
    return PlainTextResponse(p.read_text(encoding="utf-8"), media_type="text/x-python; charset=utf-8")


@router.post("/heartbeat", response_model=RunnerSummary)
def runner_heartbeat(
    req: RunnerHeartbeatRequest,
    runner: dict = Depends(_require_runner),
    svc: RunnerManager = Depends(get_runner_service),
) -> RunnerSummary:
    return svc.heartbeat(runner, req)


@router.post("/claim", response_model=RunnerClaimResponse)
def runner_claim(
    req: RunnerClaimRequest,
    runner: dict = Depends(_require_runner),
    svc: RunnerManager = Depends(get_runner_service),
) -> RunnerClaimResponse:
    return svc.claim_job(runner, req)


@router.post("/jobs/{job_id}/log", status_code=status.HTTP_204_NO_CONTENT)
def runner_log(
    job_id: int,
    req: RunnerLogRequest,
    runner: dict = Depends(_require_runner),
    svc: RunnerManager = Depends(get_runner_service),
) -> Response:
    try:
        svc.append_log(runner, job_id, req.text)
    except RunnerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/jobs/{job_id}/finish", status_code=status.HTTP_204_NO_CONTENT)
def runner_finish(
    job_id: int,
    req: RunnerFinishRequest,
    runner: dict = Depends(_require_runner),
    svc: RunnerManager = Depends(get_runner_service),
) -> Response:
    try:
        svc.finish_job(runner, job_id, req)
    except RunnerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
