"""Google Colab remote worker: body của các route `/api/colab/*` và Protocol phía service (ADR-009: `api` chỉ biết
Protocol này, `main.py` gắn bản thật vào `app.state.colab_worker`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

# Cloudflare Tunnel (gói free) trả 413 cho body > 100 MB: worker gửi archive kết quả theo từng phần nhỏ hơn.
MAX_PART_BYTES = 95 * 1024 * 1024
MAX_PARTS = 2000


class ColabError(ValueError):
    """Yêu cầu của worker sai (tên, đường dẫn, archive); route trả 400."""


class ColabNotFoundError(LookupError):
    """Không có job / dataset / checkpoint / base được hỏi; route trả 404."""


class ColabLogBody(BaseModel):
    text: str = Field(max_length=200_000)


class ColabFinishBody(BaseModel):
    status: Literal["succeeded", "failed", "cancelled"]
    exit_code: int = 0
    seconds: float | None = None
    hf_repo_id: str | None = None
    error: str | None = None


class ColabUploadComplete(BaseModel):
    total: int = Field(ge=1, le=MAX_PARTS)
    size: int = Field(ge=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ColabWorker(Protocol):
    def worker_script(self) -> Path | None: ...

    def claim(self) -> dict[str, Any] | None: ...

    def dataset_bundle(self, dataset_id: str) -> Path: ...

    def model_bundle(self, model_id: str) -> Path: ...

    def base_bundle(self, name: str) -> Path: ...

    def append_log(self, job_id: int, text: str) -> None: ...

    def install_upload(self, job_id: int, tar_path: Path) -> str: ...

    def part_path(self, job_id: int, index: int, total: int) -> Path: ...

    def complete_upload(self, job_id: int, body: ColabUploadComplete) -> dict[str, Any]: ...

    def finish(self, job_id: int, body: ColabFinishBody) -> dict[str, Any]: ...
