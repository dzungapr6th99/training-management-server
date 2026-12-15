"""Zero-disk-overhead streaming ZIP (ZIP_STORED + ZIP64) exporter for trained model checkpoints.

Streams multi-GB checkpoints (LeRobot SmolVLA/ACT, NVIDIA Isaac-GR00T N1.7-3B, OpenPI, etc.)
directly from disk to the HTTP response socket in 1 MiB chunks with pre-computed Content-Length
so browsers display an exact download progress bar and ETA without buffering on disk or RAM."""

from __future__ import annotations

import os
import re
import struct
import time
import zlib
from collections.abc import Iterator
from pathlib import Path

from src.services.studio_db import StudioPaths, one

CHUNK_BYTES = 1024 * 1024  # 1 MiB read chunks
MAX32 = 0xFFFFFFFF
MAX16 = 0xFFFF

# Optimizer / RNG files only needed for resuming training (often 8–20 GB); excluded by default for fast model download
OPTIMIZER_NAMES = {
    "optimizer.pt",
    "optimizer.bin",
    "scheduler.pt",
    "scheduler.bin",
    "scaler.pt",
    "rng_state.pth",
}
OPTIMIZER_PREFIXES = ("rng_state_", "zero_pp_rank_", "bf16_zero_pp_rank_", "mp_rank_")


class CheckpointNotFoundError(LookupError):
    """HTTP 404."""


class InvalidCheckpointError(ValueError):
    """HTTP 400."""


def _is_optimizer_file(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    fname = parts[-1].lower()
    if fname in OPTIMIZER_NAMES or fname.startswith(OPTIMIZER_PREFIXES):
        return True
    # DeepSpeed ZeRO optimizer dir inside checkpoint (e.g. global_step10000/*optim_states.pt)
    if any(p.startswith("global_step") for p in parts[:-1]):
        return True
    if (
        "training_state" in parts[:-1]
    ):  # LeRobot'scheckpoints/<step>/training_state (outside pretrained_model, just in case)
        return True
    return False


def _dos_datetime(mtime: float) -> tuple[int, int]:
    t = time.localtime(mtime)
    yr = max(1980, min(2107, t.tm_year))
    dos_date = ((yr - 1980) << 9) | (t.tm_mon << 5) | t.tm_mday
    dos_time = (t.tm_hour << 11) | (t.tm_min << 5) | (min(59, t.tm_sec) // 2)
    return dos_time, dos_date


def resolve_model_files(
    paths: StudioPaths, model_id: str, include_optimizer: bool = False
) -> tuple[str, list[tuple[str, Path, int, float]]]:
    """Resolve `model_id` from DB and return `(zip_filename, [(arcname, disk_path, size, mtime), ...])`."""
    with paths.session() as con:
        m = one(con, "SELECT * FROM model WHERE id=?", (model_id,))
    if not m or not m.get("path"):
        raise CheckpointNotFoundError(f"Không tìm thấy model '{model_id}'")

    root = paths.require_root().resolve()
    model_dir = (root / m["path"]).resolve()
    if not model_dir.is_relative_to(root) or not model_dir.is_dir():
        raise CheckpointNotFoundError(f"Thư mục checkpoint không tồn tại trên đĩa: {m['path']}")

    safe_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_id.strip("/"))
    suffix = "_full" if include_optimizer else ""
    zip_root = safe_slug
    zip_filename = f"{safe_slug}{suffix}.zip"

    entries: list[tuple[str, Path, int, float]] = []
    seen_arcs: set[str] = set()

    for directory, dirs, files in os.walk(model_dir):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".git"))
        for fname in sorted(files):
            fpath = Path(directory) / fname
            if not fpath.is_file() or not fpath.resolve().is_relative_to(model_dir):
                continue
            rel = fpath.relative_to(model_dir).as_posix()
            if not include_optimizer and _is_optimizer_file(rel):
                continue
            st = fpath.stat()
            arc = f"{zip_root}/{rel}"
            entries.append((arc, fpath, st.st_size, st.st_mtime))
            seen_arcs.add(rel)

    # For NVIDIA Isaac-GR00T native runs (`outputs/<run>/checkpoint-<step>`), include run-level `experiment_cfg/`
    # and `modality.json` if they sit in the parent run directory so the downloaded archive is self-contained.
    run_parent = model_dir.parent
    if model_dir.name.startswith("checkpoint-") and run_parent.is_relative_to(root):
        exp_cfg = run_parent / "experiment_cfg"
        if exp_cfg.is_dir() and exp_cfg.resolve().is_relative_to(run_parent):
            for fpath in sorted(exp_cfg.rglob("*")):
                if fpath.is_file() and fpath.resolve().is_relative_to(exp_cfg):
                    rel = "experiment_cfg/" + fpath.relative_to(exp_cfg).as_posix()
                    if rel not in seen_arcs:
                        st = fpath.stat()
                        entries.append((f"{zip_root}/{rel}", fpath, st.st_size, st.st_mtime))
                        seen_arcs.add(rel)

    if not entries:
        raise InvalidCheckpointError(f"Checkpoint '{model_id}' không có tệp nào để tải về.")

    return zip_filename, entries


def resolve_dataset_files(paths: StudioPaths, dataset_id: str) -> tuple[str, list[tuple[str, Path, int, float]]]:
    """Cả thư mục dataset LeRobot (meta/, data/, videos/) thành `(tên zip, entries)` cho `stream_zip`."""
    with paths.session() as con:
        d = one(con, "SELECT * FROM dataset WHERE id=?", (dataset_id,))
    if not d or not d.get("path"):
        raise CheckpointNotFoundError(f"Không tìm thấy dataset '{dataset_id}'")

    root = paths.require_root().resolve()
    ds_dir = (root / d["path"]).resolve()
    if not ds_dir.is_relative_to(root) or not ds_dir.is_dir():
        raise CheckpointNotFoundError(f"Thư mục dataset không tồn tại trên đĩa: {d['path']}")

    zip_root = re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_id.strip("/"))
    entries: list[tuple[str, Path, int, float]] = []
    for directory, dirs, files in os.walk(ds_dir):
        dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", ".git", ".cache"))
        for fname in sorted(files):
            fpath = Path(directory) / fname
            if not fpath.is_file() or not fpath.resolve().is_relative_to(ds_dir):
                continue
            st = fpath.stat()
            entries.append((f"{zip_root}/{fpath.relative_to(ds_dir).as_posix()}", fpath, st.st_size, st.st_mtime))

    if not entries:
        raise InvalidCheckpointError(f"Dataset '{dataset_id}' không có tệp nào để tải về.")
    return f"{zip_root}.zip", entries


def compute_zip_size(entries: list[tuple[str, Path, int, float]]) -> int:
    """Calculate the exact byte length of `stream_zip(entries)` upfront for HTTP Content-Length."""
    offset = 0
    cd_size = 0
    for arc, _, fsize, _ in entries:
        name_len = len(arc.encode("utf-8"))
        is_f64 = fsize >= MAX32
        lh_extra_len = 20 if is_f64 else 0
        dd_len = 24 if is_f64 else 16

        z64_cd_len = (16 if is_f64 else 0) + (8 if offset >= MAX32 else 0)
        cd_extra_len = (4 + z64_cd_len) if z64_cd_len else 0

        offset += 30 + name_len + lh_extra_len + fsize + dd_len
        cd_size += 46 + name_len + cd_extra_len

    need_z64_eocd = len(entries) >= MAX16 or cd_size >= MAX32 or offset >= MAX32
    tail = (56 + 20 + 22) if need_z64_eocd else 22
    return offset + cd_size + tail


def stream_zip(entries: list[tuple[str, Path, int, float]]) -> Iterator[bytes]:
    """Yield a valid PKZIP (ZIP_STORED + ZIP64) byte stream from on-disk `entries`."""
    offset = 0
    cd_records: list[bytes] = []

    for arc, fpath, fsize, mtime in entries:
        name_bytes = arc.encode("utf-8")
        dos_time, dos_date = _dos_datetime(mtime)
        gp_bits = 0x0008 | 0x0800  # bit 3: sizes/CRC in Data Descriptor; bit 11: UTF-8 filename
        is_f64 = fsize >= MAX32
        header_offset = offset

        if is_f64:
            ver_lh = 45
            lh_extra = struct.pack("<HHQQ", 0x0001, 16, 0, 0)
            lh_comp = MAX32
            lh_uncomp = MAX32
        else:
            ver_lh = 20
            lh_extra = b""
            lh_comp = 0
            lh_uncomp = 0

        local_header = (
            struct.pack(
                "<4sHHHHHIIIHH",
                b"PK\x03\x04",
                ver_lh,
                gp_bits,
                0,  # ZIP_STORED
                dos_time,
                dos_date,
                0,  # CRC-32 written in Data Descriptor
                lh_comp,
                lh_uncomp,
                len(name_bytes),
                len(lh_extra),
            )
            + name_bytes
            + lh_extra
        )
        yield local_header
        offset += len(local_header)

        crc = 0
        written = 0
        with open(fpath, "rb") as f:
            while True:
                buf = f.read(CHUNK_BYTES)
                if not buf:
                    break
                crc = zlib.crc32(buf, crc)
                written += len(buf)
                yield buf
        if written != fsize:
            raise RuntimeError(f"File size changed while streaming '{fpath}' ({written} != {fsize})")
        offset += written
        crc &= 0xFFFFFFFF

        if is_f64:
            dd = struct.pack("<4sIQQ", b"PK\x07\x08", crc, fsize, fsize)
        else:
            dd = struct.pack("<4sIII", b"PK\x07\x08", crc, fsize, fsize)
        yield dd
        offset += len(dd)

        z64_fields = b""
        if is_f64:
            cd_comp = MAX32
            cd_uncomp = MAX32
            z64_fields += struct.pack("<QQ", fsize, fsize)
        else:
            cd_comp = fsize
            cd_uncomp = fsize

        if header_offset >= MAX32:
            cd_off = MAX32
            z64_fields += struct.pack("<Q", header_offset)
        else:
            cd_off = header_offset

        cd_extra = (struct.pack("<HH", 0x0001, len(z64_fields)) + z64_fields) if z64_fields else b""
        ver_cd = 45 if z64_fields else 20
        ver_made = (3 << 8) | ver_cd  # Unix attribute compatibility
        ext_attr = (0o100644 & 0xFFFF) << 16

        cd_rec = (
            struct.pack(
                "<4sHHHHHHIIIHHHHHII",
                b"PK\x01\x02",
                ver_made,
                ver_cd,
                gp_bits,
                0,  # ZIP_STORED
                dos_time,
                dos_date,
                crc,
                cd_comp,
                cd_uncomp,
                len(name_bytes),
                len(cd_extra),
                0,  # comment length
                0,  # disk number start
                0,  # internal attrs
                ext_attr,
                cd_off,
            )
            + name_bytes
            + cd_extra
        )
        cd_records.append(cd_rec)

    cd_offset = offset
    cd_size = sum(len(r) for r in cd_records)
    yield from cd_records

    count = len(cd_records)
    if count >= MAX16 or cd_size >= MAX32 or cd_offset >= MAX32:
        z64_eocd_offset = cd_offset + cd_size
        yield struct.pack(
            "<4sQHHIIQQQQ",
            b"PK\x06\x06",
            44,
            45,
            45,
            0,
            0,
            count,
            count,
            cd_size,
            cd_offset,
        )
        yield struct.pack("<4sIQI", b"PK\x06\x07", 0, z64_eocd_offset, 1)

    yield struct.pack(
        "<4sHHHHIIH",
        b"PK\x05\x06",
        0,
        0,
        min(count, MAX16),
        min(count, MAX16),
        min(cd_size, MAX32),
        min(cd_offset, MAX32),
        0,
    )
