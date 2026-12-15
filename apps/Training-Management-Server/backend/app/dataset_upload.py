"""Streaming LeRobot dataset ZIP upload, safe extraction, and validation.

Streams the raw HTTP body directly to a temporary `.part` file on disk so multi-GB dataset archives
never buffer in RAM, prevents Zip-Slip path traversal, unwraps any single wrapper folder around
`meta/info.json`, swaps into `STUDIO_DATASETS_DIR/<dataset_id>`, and triggers `indexer.reindex()`."""
from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

from . import config as C
from . import db, indexer

DATASET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,79}$")
CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks


class Invalid(ValueError):
    """HTTP 400 validation error."""


class Conflict(ValueError):
    """HTTP 409 conflict error."""


def clean_dataset_id(raw_id: str) -> str:
    did = (raw_id or "").strip()
    if did.lower().endswith(".zip"):
        did = did[:-4]
    if not DATASET_ID_RE.fullmatch(did):
        raise Invalid("Tên dataset phải dài 2–80 ký tự, chỉ gồm chữ, số, dấu gạch dưới (_) hoặc gạch ngang (-).")
    return did


def begin_upload(raw_id: str, overwrite: bool = False) -> tuple[str, Path, Path]:
    """Validate target dataset ID before streaming bytes and return (dataset_id, tmp_zip_path, final_dir)."""
    did = clean_dataset_id(raw_id)
    C.DATASETS.mkdir(parents=True, exist_ok=True)
    dest = (C.DATASETS / did).resolve()
    if not C.inside(dest, C.DATASETS):
        raise Invalid("Đường dẫn dataset không hợp lệ.")
    if dest.exists() and not overwrite:
        raise Conflict(f"Dataset '{did}' đã tồn tại trên server. Chọn tên khác hoặc tích chọn 'Ghi đè dataset cũ'.")
    tmp_zip = C.DATASETS / f".upload_{did}_{uuid.uuid4().hex[:8]}.zip.part"
    return did, tmp_zip, dest


def _norm_member_path(name: str) -> str | None:
    """Normalize a ZIP member path to clean relative POSIX form, rejecting '..' and Mac metadata."""
    clean = name.replace("\\", "/").lstrip("/")
    if not clean:
        return None
    parts = PurePosixPath(clean).parts
    if not parts or parts[0] == "__MACOSX" or parts[-1] == ".DS_Store":
        return None
    if any(p in ("..", ".") for p in parts):
        raise Invalid(f"File ZIP chứa đường dẫn không an toàn: '{name}'")
    return "/".join(parts)


def _find_dataset_prefix(members: list[str]) -> str:
    """Locate `meta/info.json` inside the ZIP (either at root or inside wrapper folder(s)) and return prefix."""
    candidates: list[str] = []
    for m in members:
        if m == "meta/info.json":
            candidates.append("")
        elif m.endswith("/meta/info.json"):
            candidates.append(m[: -len("meta/info.json")])
    if not candidates:
        raise Invalid(
            "File ZIP không đúng chuẩn LeRobot dataset: không tìm thấy 'meta/info.json' "
            "(cấu trúc cần có: meta/info.json, data/, videos/)."
        )
    # Pick shallowest meta/info.json in case nested backups exist
    candidates.sort(key=lambda p: (p.count("/"), len(p)))
    return candidates[0]


def finalize_upload(did: str, tmp_zip: Path, dest: Path, overwrite: bool = False) -> dict:
    """Validate and unpack `tmp_zip` into `dest`, reindex SQLite, and return the indexed dataset record."""
    stage_dir = C.DATASETS / f".stage_{did}_{uuid.uuid4().hex[:8]}"
    backup_dir = C.DATASETS / f".backup_{did}_{uuid.uuid4().hex[:8]}"
    try:
        if not tmp_zip.is_file() or tmp_zip.stat().st_size == 0:
            raise Invalid("File tải lên rỗng.")

        try:
            with ZipFile(tmp_zip, "r") as zf:
                norm_map: list[tuple[str, str]] = []
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    norm = _norm_member_path(info.filename)
                    if norm:
                        norm_map.append((info.filename, norm))

                prefix = _find_dataset_prefix([n for _, n in norm_map])
                info_member = next(orig for orig, norm in norm_map if norm == f"{prefix}meta/info.json")
                try:
                    info_json = json.loads(zf.read(info_member).decode("utf-8"))
                except Exception as exc:
                    raise Invalid(f"Không đọc được meta/info.json trong ZIP: {exc}") from exc
                if not isinstance(info_json, dict) or "features" not in info_json:
                    raise Invalid("meta/info.json thiếu trường 'features' của chuẩn LeRobot.")

                stage_dir.mkdir(parents=True, exist_ok=True)
                stage_resolved = stage_dir.resolve()
                extracted_files = 0
                for orig_name, norm_name in norm_map:
                    if prefix and not norm_name.startswith(prefix):
                        continue
                    rel = norm_name[len(prefix):]
                    if not rel:
                        continue
                    out_path = (stage_resolved / rel).resolve()
                    if not C.inside(out_path, stage_resolved):
                        raise Invalid(f"Phát hiện đường dẫn vượt thư mục cho phép: '{rel}'")
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(orig_name, "r") as src, open(out_path, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=CHUNK_BYTES)
                    extracted_files += 1
        except BadZipFile as exc:
            raise Invalid("File tải lên không phải định dạng .zip hợp lệ hoặc bị lỗi khi truyền.") from exc

        if not (stage_dir / "meta" / "info.json").is_file():
            raise Invalid("Giải nén xong nhưng thiếu meta/info.json.")

        if dest.exists():
            if not overwrite:
                raise Conflict(f"Dataset '{did}' vừa được tạo bởi tiến trình khác.")
            dest.replace(backup_dir)
        try:
            stage_dir.replace(dest)
        except Exception:
            if backup_dir.exists() and not dest.exists():
                backup_dir.replace(dest)
            raise
        finally:
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)

        indexer.reindex()
        with db.session() as con:
            row = db.one(con, "SELECT * FROM dataset WHERE id=?", (did,))
        return {
            "id": did,
            "extracted_files": extracted_files,
            "dataset": row,
        }
    finally:
        tmp_zip.unlink(missing_ok=True)
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
