"""Đồng bộ dataset / checkpoint qua Hugging Face Hub theo `repo_id` + `revision` bất biến (ADR-020)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

HfRepoType = Literal["dataset", "model"]


@dataclass(frozen=True)
class HfArtifactRef:
    repo_id: str
    revision: str
    repo_type: HfRepoType


def _hf_api(token: str | None = None):
    try:
        from huggingface_hub import HfApi  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("Cần cài `huggingface_hub` để đồng bộ artifact qua Hugging Face Hub.") from exc
    return HfApi(token=token)


def upload_artifact(
    local_dir: Path,
    repo_id: str,
    *,
    repo_type: HfRepoType,
    path_in_repo: str = "",
    commit_message: str = "Upload artifact from gpu_runner",
    private: bool = True,
    token: str | None = None,
) -> HfArtifactRef:
    """Đẩy cả thư mục lên HF trong 1 commit (`upload_folder`) và trả về commit SHA (`revision`)."""
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Không thấy thư mục artifact: {local_dir}")
    api = _hf_api(token)
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
    info = api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type=repo_type,
        path_in_repo=path_in_repo or None,
        commit_message=commit_message,
    )
    revision = str(getattr(info, "oid", "") or getattr(info, "commit_url", "").rstrip("/").split("/")[-1])
    return HfArtifactRef(repo_id=repo_id, revision=revision, repo_type=repo_type)


def download_artifact(
    repo_id: str,
    *,
    revision: str = "main",
    repo_type: HfRepoType,
    local_dir: Path | None = None,
    allow_patterns: list[str] | str | None = None,
    token: str | None = None,
) -> Path:
    """Tải artifact từ HF theo `revision` (mặc định `main` cho assets, commit SHA cho dataset/checkpoint)."""
    try:
        from huggingface_hub import snapshot_download  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("Cần cài `huggingface_hub` để tải artifact từ Hugging Face Hub.") from exc
    downloaded = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        repo_type=repo_type,
        local_dir=str(local_dir) if local_dir else None,
        allow_patterns=allow_patterns,
        token=token,
    )
    return Path(downloaded)


def sync_robots_from_hf(repo_id: str, dest_dir: Path, *, token: str | None = None) -> Path:
    """Kéo toàn bộ mô tả robot (URDF/USD/mesh) từ Hugging Face Hub vào `dest_dir` khi deploy/khởi động."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    return download_artifact(repo_id, revision="main", repo_type="dataset", local_dir=dest_dir, token=token)


@dataclass(frozen=True)
class HfRepoState:
    """Một kho ở một commit cụ thể: loại kho, commit SHA, file → dung lượng (byte, None khi Hub không báo)."""

    repo_id: str
    repo_type: HfRepoType
    sha: str
    files: dict[str, int | None]


class HfRepoUnreadableError(Exception):
    """Không đọc được kho: không có, private mà thiếu token, hay nhánh / commit không có. Câu cho người dùng."""


def resolve_repo(repo_id: str, revision: str, repo_types: tuple[HfRepoType, ...], *,
                 token: str | None = None) -> HfRepoState:
    """Đổi nhánh / tag / commit thành commit SHA và lấy danh sách file kèm dung lượng ở commit đó.

    Thử lần lượt các loại kho trong `repo_types` (robot có thể là kho model hoặc kho dataset)."""
    from huggingface_hub.errors import (  # noqa: PLC0415
        GatedRepoError,
        HfHubHTTPError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    api = _hf_api(token)
    missing_revision = False
    for repo_type in repo_types:
        try:
            info = api.repo_info(repo_id, revision=revision, repo_type=repo_type, files_metadata=True)
        except RevisionNotFoundError:
            missing_revision = True
            continue
        except GatedRepoError as exc:
            raise HfRepoUnreadableError(f"Kho {repo_id} cần xin quyền truy cập trên Hugging Face trước.") from exc
        except RepositoryNotFoundError:
            continue
        except HfHubHTTPError as exc:
            raise HfRepoUnreadableError(f"Hugging Face trả lỗi khi đọc {repo_id}: {exc}") from exc
        files = {s.rfilename: getattr(s, "size", None) for s in (info.siblings or [])}
        return HfRepoState(repo_id=repo_id, repo_type=repo_type, sha=str(info.sha), files=files)
    if missing_revision:
        raise HfRepoUnreadableError(f"Kho {repo_id} không có nhánh hay commit '{revision}'.")
    hint = "" if token else " Nếu là kho private, thêm token Hugging Face ở Cài đặt."
    raise HfRepoUnreadableError(f"Không thấy kho {repo_id}, hoặc kho private mà token hiện tại không đọc được.{hint}")


def read_repo_file(state: HfRepoState, path: str, *, token: str | None = None) -> bytes | None:
    """Tải đúng một file của kho ở commit đã ghim; kho không có file đó → None."""
    if path not in state.files:
        return None
    try:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("Cần cài `huggingface_hub` để đọc kho Hugging Face.") from exc
    local = hf_hub_download(state.repo_id, path, revision=state.sha, repo_type=state.repo_type, token=token)
    return Path(local).read_bytes()
