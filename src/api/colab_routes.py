"""Route cho Google Colab remote worker (nhận job train `target='colab'`, tải dataset/checkpoint, đẩy log & kết quả).

Mọi xử lý nằm ở `ColabWorker` (`app.state.colab_worker`, ADR-009); route chỉ kiểm token, stream body và đổi lỗi thành HTTP.
"""

from __future__ import annotations

import hmac
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request
from fastapi.responses import FileResponse

from src.api.deps import get_colab_worker
from src.config import get_settings
from src.models.colab import (
    MAX_PART_BYTES,
    MAX_PARTS,
    ColabError,
    ColabFinishBody,
    ColabLogBody,
    ColabNotFoundError,
    ColabUploadComplete,
    ColabWorker,
)
from src.models.training import StudioUnavailableError

router = APIRouter(prefix="/colab", tags=["colab"])


def _require_colab_token(authorization: str | None = Header(default=None)) -> None:
    expected = (os.environ.get("STUDIO_COLAB_TOKEN") or get_settings().studio_colab_token or "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="Chưa cấu hình STUDIO_COLAB_TOKEN trên backend")
    prefix = "Bearer "
    token = authorization[len(prefix):].strip() if authorization and authorization.startswith(prefix) else ""
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="Token Colab worker không hợp lệ")


@contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except ColabNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ColabError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except StudioUnavailableError as e:  # chưa cấu hình STUDIO_DATA_ROOT
        raise HTTPException(status_code=503, detail=str(e)) from e


def _bundle(path: Path, filename: str, bg: BackgroundTasks) -> FileResponse:
    bg.add_task(path.unlink, True)
    return FileResponse(path, media_type="application/gzip", filename=filename)


@router.get("/worker-script", dependencies=[Depends(_require_colab_token)])
def get_worker_script(svc: ColabWorker = Depends(get_colab_worker)) -> FileResponse:
    """Cho phép Colab tải trực tiếp `scripts/colab_worker.py` qua tunnel."""
    p = svc.worker_script()
    if p is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy scripts/colab_worker.py")
    return FileResponse(p, media_type="text/x-python", filename="colab_worker.py")


@router.post("/jobs/claim", dependencies=[Depends(_require_colab_token)])
def claim_colab_job(svc: ColabWorker = Depends(get_colab_worker)) -> dict[str, Any]:
    """Nhận một job train có `target='colab'` đang `queued`, chuyển sang `running`."""
    with _errors():
        return {"job": svc.claim()}


@router.get("/datasets/{dataset_id}/bundle", dependencies=[Depends(_require_colab_token)])
def download_dataset_bundle(dataset_id: str, bg: BackgroundTasks,
                            svc: ColabWorker = Depends(get_colab_worker)) -> FileResponse:
    """Đóng gói `.tar.gz` dataset để Colab tải qua tunnel."""
    with _errors():
        return _bundle(svc.dataset_bundle(dataset_id), f"{dataset_id}.tar.gz", bg)


@router.get("/models/{model_id:path}/bundle", dependencies=[Depends(_require_colab_token)])
def download_model_bundle(model_id: str, bg: BackgroundTasks,
                          svc: ColabWorker = Depends(get_colab_worker)) -> FileResponse:
    """Đóng gói `.tar.gz` checkpoint cha để Colab train tiếp."""
    with _errors():
        return _bundle(svc.model_bundle(model_id), f"{model_id.replace('/', '_')}.tar.gz", bg)


@router.get("/bases/{name}/bundle", dependencies=[Depends(_require_colab_token)])
def download_base_bundle(name: str, bg: BackgroundTasks, svc: ColabWorker = Depends(get_colab_worker)) -> FileResponse:
    """Đóng gói base SmolVLA đã chuyển cho robot (`models/smolvla_base_*`) cho Colab."""
    with _errors():
        return _bundle(svc.base_bundle(name), f"{name}.tar.gz", bg)


@router.post("/jobs/{job_id}/log", dependencies=[Depends(_require_colab_token)])
def append_colab_log(job_id: int, body: ColabLogBody, svc: ColabWorker = Depends(get_colab_worker)) -> dict[str, bool]:
    """Ghi nối tiếp log từ Colab vào job log local."""
    with _errors():
        svc.append_log(job_id, body.text)
    return {"ok": True}


@router.post("/jobs/{job_id}/upload", dependencies=[Depends(_require_colab_token)])
async def upload_colab_output(job_id: int, request: Request,
                              svc: ColabWorker = Depends(get_colab_worker)) -> dict[str, Any]:
    """Nhận một lần cả archive `.tar.gz` của `outputs/<run_name>` (dưới 100 MB khi đi qua Cloudflare Tunnel)."""
    fd, name = tempfile.mkstemp(prefix=f"colab_up_{job_id}_", suffix=".tar.gz")
    os.close(fd)
    tmp = Path(name)
    try:
        with open(tmp, "wb") as out:
            async for chunk in request.stream():
                out.write(chunk)
        with _errors():
            run = svc.install_upload(job_id, tmp)
    finally:
        tmp.unlink(missing_ok=True)
    return {"ok": True, "run": run}


@router.post("/jobs/{job_id}/upload-part", dependencies=[Depends(_require_colab_token)])
async def upload_colab_part(job_id: int, index: int, total: int, request: Request,
                            svc: ColabWorker = Depends(get_colab_worker)) -> dict[str, Any]:
    """Một phần (< 100 MB) của archive; gửi lại cùng `index` thì ghi đè (worker thử lại)."""
    if total > MAX_PARTS:
        raise HTTPException(status_code=400, detail="index / total không hợp lệ")
    with _errors():
        part = svc.part_path(job_id, index, total)
    tmp = part.with_suffix(".tmp")
    size = 0
    with open(tmp, "wb") as out:
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_PART_BYTES:
                out.close()
                tmp.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail=f"mỗi phần tối đa {MAX_PART_BYTES} byte")
            out.write(chunk)
    tmp.replace(part)
    return {"ok": True, "index": index, "size": size}


@router.post("/jobs/{job_id}/upload-complete", dependencies=[Depends(_require_colab_token)])
def complete_colab_upload(job_id: int, body: ColabUploadComplete,
                          svc: ColabWorker = Depends(get_colab_worker)) -> dict[str, Any]:
    """Ghép các phần, kiểm kích thước + sha256, giải nén vào `outputs/<run_name>`."""
    with _errors():
        return svc.complete_upload(job_id, body)


@router.post("/jobs/{job_id}/finish", dependencies=[Depends(_require_colab_token)])
def finish_colab_job(job_id: int, body: ColabFinishBody, svc: ColabWorker = Depends(get_colab_worker)) -> dict[str, Any]:
    """Hoàn tất job Colab: ghi tóm tắt, xếp validate và reindex (kéo từ HF nếu kết quả chưa có trên máy)."""
    with _errors():
        return svc.finish(job_id, body)
