"""Install a GR00T foundation checkpoint from a streamed weights-only archive."""

import errno
import json
import os
import secrets
import shutil
import stat
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from src.models.training import StudioConflictError, StudioInvalidError

MAX_BYTES = 12 << 30
ALLOWED = {".json", ".safetensors", ".txt", ".md"}


def has_groot_checkpoint(path: Path, *, cosmos: bool = False) -> bool:
    """Check that the checkpoint has its config and every referenced weight shard."""
    if not (path / "config.json").is_file():
        return False
    index = path / "model.safetensors.index.json"
    try:
        shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
    if cosmos:
        shards.update(("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"))
    return bool(shards) and all(
        isinstance(name, str) and PurePosixPath(name).name == name and "\\" not in name
        and (path / name).is_file() for name in shards
    )


def _destination(models: Path, hf_home: Path, component: str) -> Path:
    if component == "cosmos":
        return hf_home / "hub/models--nvidia--Cosmos-Reason2-2B"
    return models / "GR00T-N1.7-3B"


def append_groot_weights(
    part: Path, models: Path, hf_home: Path, component: str, upload_id: str, offset: int, total: int
) -> int:
    dest = _destination(models, hf_home, component)
    if (dest / ("refs/main" if component == "cosmos" else "config.json")).is_file():
        return total
    archive = part.parent / f"{component}-{upload_id}.partial"
    lock = archive.with_suffix(".lock")
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as exc:
        raise StudioConflictError("Đang xử lý một phần trong lượt tải này") from exc
    try:
        received = archive.stat().st_size if archive.is_file() else 0
        size = part.stat().st_size
        if total > MAX_BYTES or offset + size > total:
            raise StudioInvalidError("Phần tải lên vượt kích thước ZIP đã khai báo")
        if received == offset:
            with part.open("rb") as source, archive.open("ab") as target:
                try:
                    shutil.copyfileobj(source, target, length=1 << 20)
                except OSError:
                    target.truncate(received)
                    raise
            received += size
        elif offset + size > received or received > total:
            raise StudioConflictError(f"Đã nhận {received} byte; vị trí phần tải lên không khớp")
        if received == total:
            try:
                install_groot_weights(archive, models, hf_home, component)
            finally:
                archive.unlink(missing_ok=True)
        return received
    finally:
        lock.unlink(missing_ok=True)


def install_groot_weights(archive: Path, models: Path, hf_home: Path, component: str) -> None:
    cosmos = component == "cosmos"
    destination = _destination(models, hf_home, component)
    if (destination / ("refs/main" if cosmos else "config.json")).is_file():
        raise StudioConflictError("Đã có thư mục trọng số nền")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=destination.parent) as directory, ZipFile(archive) as source:
            staged = Path(directory) / "weights"
            staged.mkdir()
            files = [item for item in source.infolist() if not item.is_dir()]
            if len(files) > 200 or sum(item.file_size for item in files) > MAX_BYTES:
                raise StudioInvalidError("ZIP trọng số vượt giới hạn 200 file hoặc 12 GiB sau khi giải nén")
            paths = [PurePosixPath(item.filename) for item in files]
            wrapped = bool(paths) and len({p.parts[0] for p in paths if len(p.parts) == 2}) == 1 and all(
                len(p.parts) == 2 for p in paths
            )
            for item, path in zip(files, paths, strict=True):
                if (path.is_absolute() or ".." in path.parts or "\\" in item.filename
                        or ":" in item.filename or stat.S_ISLNK(item.external_attr >> 16)):
                    raise StudioInvalidError("ZIP trọng số chứa đường dẫn không hợp lệ")
                if len(path.parts) != (2 if wrapped else 1) or path.suffix.lower() not in ALLOWED:
                    continue
                target = staged / path.name
                if target.exists():
                    raise StudioInvalidError(f"ZIP có tệp trùng: {path.name}")
                with source.open(item) as reader, target.open("xb") as writer:
                    shutil.copyfileobj(reader, writer, length=1 << 20)
            config = json.loads((staged / "config.json").read_text(encoding="utf-8"))
            arch = "Qwen3VLForConditionalGeneration" if cosmos else "Gr00tN1d7"
            if not isinstance(config, dict) or arch not in config.get("architectures", []):
                raise StudioInvalidError(f"config.json phải khai báo kiến trúc {arch}")
            index = staged / "model.safetensors.index.json"
            expected = {"model.safetensors"}
            if index.exists():
                expected = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            if not expected or any(
                not isinstance(name, str) or PurePosixPath(name).name != name or "\\" in name
                or not name.endswith(".safetensors") or not (staged / name).is_file()
                for name in expected
            ):
                raise StudioInvalidError("ZIP thiếu shard trọng số safetensors")
            if cosmos:
                needed = ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json")
                if any(not (staged / name).is_file() for name in needed):
                    raise StudioInvalidError("ZIP Cosmos thiếu tokenizer hoặc cấu hình processor")
                snapshots = destination / "snapshots"
                snapshots.mkdir(parents=True, exist_ok=True)
                revision = secrets.token_hex(20)
                refs = destination / "refs"
                refs.mkdir(exist_ok=True)
                ref = Path(directory) / "ref"
                ref.write_text(revision, encoding="ascii")
                snapshot = snapshots / revision
                staged.rename(snapshot)
                try:
                    os.link(ref, refs / "main")
                except OSError as exc:
                    shutil.rmtree(snapshot)
                    if exc.errno == errno.EEXIST:
                        raise StudioConflictError("Đã có cache Cosmos-Reason2-2B") from exc
                    raise
            else:
                try:
                    staged.rename(destination)
                except OSError as exc:
                    if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                        raise
                    raise StudioConflictError("Đã có thư mục trọng số GR00T N1.7-3B") from exc
    except (BadZipFile, FileNotFoundError, json.JSONDecodeError, AttributeError, KeyError, TypeError) as exc:
        raise StudioInvalidError("ZIP phải chứa config.json và trọng số safetensors GR00T hợp lệ") from exc
