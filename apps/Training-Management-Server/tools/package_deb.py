"""Build a Debian (.deb) package of Training Management Studio using Python stdlib only.

Works on Windows, macOS, and Linux without dpkg-deb or Docker:

    python tools/package_deb.py [--out DIR] [--version 0.2.0] [--with-design]

Produces:
    training-studio_<version>_all.deb

Target OS:
    Ubuntu 22.04 LTS / Ubuntu 24.04 LTS / Debian 12+ (amd64 H100 servers & arm64)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # apps/Training-Management-Server
sys.path.insert(0, str(ROOT / "backend"))
from app import config as SC  # noqa: E402

PACKAGE_NAME = "training-studio"
DEFAULT_VERSION = "0.2.0"
MAX_ASSET_BYTES = 8 * 1024 * 1024

TEXT_EXTS = {
    ".py", ".sh", ".md", ".txt", ".json", ".yaml", ".yml", ".toml",
    ".html", ".css", ".js", ".jsx", ".svg", ".env", ".example", ".service",
}
TEXT_NAMES = {"Dockerfile", ".dockerignore", ".gitignore"}
EXEC_EXTS = {".sh"}


# --------------------------------------------------------------------------- Embedded Linux Templates
DEFAULT_STUDIO_ENV = """# Training Management Studio configuration (/etc/training-studio/studio.env)
# Loaded by systemd unit training-studio.service and CLI `training-studio`.
# Tip: To move all datasets, checkpoints, models, and SQLite DB onto a large NVMe/RAID disk on H100:
#      sudo training-studio set-data-dir /nvme/studio_data

STUDIO_HOST=0.0.0.0
STUDIO_PORT=8700
STUDIO_FRONTEND_DIST=/opt/training-studio/frontend/dist

# Persistent SQLite DB & data folders
STUDIO_DB=/var/lib/training-studio/studio/studio.db
STUDIO_TRAIN_CONFIGS_DIR=/var/lib/training-studio/studio/train_configs
STUDIO_DESIGN_DIR=/var/lib/training-studio/design
STUDIO_DATASETS_DIR=/var/lib/training-studio/datasets/lerobot
STUDIO_RAW_DIR=/var/lib/training-studio/datasets/raw
STUDIO_GROOT_DATASETS=/var/lib/training-studio/datasets/groot
STUDIO_OUTPUTS_DIR=/var/lib/training-studio/outputs
STUDIO_RESULTS_DIR=/var/lib/training-studio/results
STUDIO_LOGS_DIR=/var/lib/training-studio/logs
STUDIO_MODELS_DIR=/var/lib/training-studio/models
STUDIO_BUNDLES_DIR=/var/lib/training-studio/bundles
STUDIO_HF_HOME=/var/lib/training-studio/models/hf_home
STUDIO_HF_DATASETS_CACHE=/var/lib/training-studio/hfds

# 0 = allow downloading base models/tokenizers from Hugging Face; 1 = offline only
STUDIO_HF_HUB_OFFLINE=0
STUDIO_AUTO_SETUP_TRAIN_ENV=0

# GPU Training environment (created via `sudo training-studio setup-gpu`)
STUDIO_TRAIN_PYTHON=/var/lib/training-studio/train-venv/bin/python
STUDIO_POLICY_DEVICE=cuda
STUDIO_GPU_MIN_FREE_GIB=8
STUDIO_TRAIN_NUM_WORKERS=8
STUDIO_TRAIN_MAX_STEPS=200000
STUDIO_TRAIN_MAX_BATCH=256

# PyTorch CUDA wheel settings used by `sudo training-studio setup-gpu`
STUDIO_TORCH_INDEX=https://download.pytorch.org/whl/cu128
STUDIO_TORCH_VERSION=2.11.0
STUDIO_TORCHVISION_VERSION=0.26.0

# Optional native external repos (Isaac-GR00T, openpi, Xiaomi-Robotics-0, Stanford ACT)
STUDIO_GROOT_REPO=/var/lib/training-studio/repos/Isaac-GR00T
STUDIO_GROOT_BASE=/var/lib/training-studio/models/GR00T-N1.7-3B
STUDIO_GROOT_PYTHON=/var/lib/training-studio/repos/Isaac-GR00T/.venv/bin/python
STUDIO_GROOT_CONVERT_PYTHON=/var/lib/training-studio/repos/Isaac-GR00T/.venv/bin/python
STUDIO_OPENPI_REPO=
STUDIO_OPENPI_PYTHON=
STUDIO_XIAOMI_REPO=
STUDIO_XIAOMI_PYTHON=
STUDIO_XIAOMI_BASE=
STUDIO_ACT_REPO=
STUDIO_ACT_PYTHON=
"""

SYSTEMD_SERVICE = """[Unit]
Description=GraspTransfer Training Management Studio
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
WorkingDirectory=/opt/training-studio/backend
Environment=STUDIO_ENV_FILE=/etc/training-studio/studio.env
EnvironmentFile=-/etc/training-studio/studio.env
LimitMEMLOCK=infinity
LimitNOFILE=65536
ExecStartPre=/opt/training-studio/venv/bin/python -m app.init_db
ExecStart=/bin/sh -c 'exec /opt/training-studio/venv/bin/python -m uvicorn app.main:app --host "${STUDIO_HOST:-0.0.0.0}" --port "${STUDIO_PORT:-8700}"'
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
"""

CLI_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="/etc/training-studio/studio.env"
APP_ROOT="/opt/training-studio"
BACKEND_PY="$APP_ROOT/venv/bin/python"

load_env() {
  if [ -f "$ENV_FILE" ]; then
    while IFS='=' read -r k v || [ -n "$k" ]; do
      k="${k%%[[:space:]]*}"
      v="${v%$'\\r'}"
      case "$k" in ''|\\#*) continue ;; esac
      [ -n "$v" ] && export "$k=$v"
    done < "$ENV_FILE"
  fi
}

ensure_dirs() {
  local base="$1"
  mkdir -p \\
    "$base/studio" \\
    "$base/studio/train_configs" \\
    "$base/design" \\
    "$base/datasets/lerobot" \\
    "$base/datasets/raw" \\
    "$base/datasets/groot" \\
    "$base/outputs" \\
    "$base/results" \\
    "$base/logs/studio" \\
    "$base/models/hf_home" \\
    "$base/bundles" \\
    "$base/hfds" \\
    "$base/repos"
}

cmd_status() {
  load_env
  local port="${STUDIO_PORT:-8700}"
  echo "=== Training Studio ==="
  echo "Config file  : $ENV_FILE"
  echo "Web URL      : http://<server-ip>:${port}"
  echo "Database     : ${STUDIO_DB:-/var/lib/training-studio/studio/studio.db}"
  echo "Datasets dir : ${STUDIO_DATASETS_DIR:-/var/lib/training-studio/datasets/lerobot}"
  echo "Outputs dir  : ${STUDIO_OUTPUTS_DIR:-/var/lib/training-studio/outputs}"
  echo "Train Python : ${STUDIO_TRAIN_PYTHON:-not set}"
  if [ -n "${STUDIO_TRAIN_PYTHON:-}" ] && [ -x "${STUDIO_TRAIN_PYTHON}" ]; then
    "${STUDIO_TRAIN_PYTHON}" -c "import torch, importlib.metadata as m; print('Train Env    : READY | torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| lerobot', m.version('lerobot'))" 2>/dev/null \\
      || echo "Train Env    : INCOMPLETE (run: sudo training-studio setup-gpu)"
  else
    echo "Train Env    : NOT INSTALLED (run: sudo training-studio setup-gpu)"
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "GPU          : $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n1)"
  else
    echo "GPU          : nvidia-smi not found"
  fi
  echo ""
  if [ -d /run/systemd/system ]; then
    systemctl status training-studio.service --no-pager -l || true
  fi
}

cmd_set_data_dir() {
  [ "$(id -u)" -eq 0 ] || { echo "Run with sudo: sudo training-studio set-data-dir <PATH>"; exit 1; }
  local target="${1:-}"
  [ -n "$target" ] || { echo "Usage: sudo training-studio set-data-dir /nvme/studio_data"; exit 1; }
  target="${target%/}"
  ensure_dirs "$target"

  load_env
  local old_db="${STUDIO_DB:-/var/lib/training-studio/studio/studio.db}"
  local old_root
  old_root="$(dirname "$(dirname "$old_db")")"

  if [ -f "$old_db" ] && [ ! -f "$target/studio/studio.db" ]; then
    echo "[training-studio] Copying existing SQLite DB from $old_db -> $target/studio/studio.db"
    cp -a "$old_db" "$target/studio/studio.db"
  fi

  sed -i "s|$old_root|$target|g" "$ENV_FILE"
  echo "[training-studio] Updated $ENV_FILE to use data directory: $target"
  STUDIO_ENV_FILE="$ENV_FILE" "$BACKEND_PY" -m app.init_db --reset >/dev/null 2>&1 || \\
    (cd "$APP_ROOT/backend" && STUDIO_ENV_FILE="$ENV_FILE" "$BACKEND_PY" -m app.init_db)
  if [ -d /run/systemd/system ]; then
    systemctl restart training-studio.service
  fi
  echo "[training-studio] Done. Place LeRobot datasets under: $target/datasets/lerobot/"
}

cmd_setup_gpu() {
  [ "$(id -u)" -eq 0 ] || { echo "Run with sudo: sudo training-studio setup-gpu"; exit 1; }
  load_env
  local train_py="${STUDIO_TRAIN_PYTHON:-/var/lib/training-studio/train-venv/bin/python}"
  local venv_dir
  venv_dir="$(dirname "$(dirname "$train_py")")"
  local torch_idx="${STUDIO_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
  local torch_ver="${STUDIO_TORCH_VERSION:-2.11.0}"
  local tv_ver="${STUDIO_TORCHVISION_VERSION:-0.26.0}"

  # Pick newest compatible Python >= 3.10 (works on both Ubuntu 22.04 Python 3.10 and Ubuntu 24.04 Python 3.12)
  local sys_py=""
  for cand in python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null; then
        sys_py="$cand"
        break
      fi
    fi
  done
  [ -n "$sys_py" ] || { echo "[training-studio] Python 3.10+ is required."; exit 1; }

  echo "[training-studio] Using $($sys_py --version) to create GPU training venv at $venv_dir"
  if [ ! -x "$train_py" ]; then
    "$sys_py" -m venv "$venv_dir"
  fi
  "$train_py" -m pip install --upgrade pip

  local constraints
  constraints="$(mktemp)"
  printf 'torch==%s\\ntorchvision==%s\\n' "$torch_ver" "$tv_ver" > "$constraints"

  echo "[training-studio] Installing PyTorch ${torch_ver} (${torch_idx})..."
  "$train_py" -m pip install "torch==${torch_ver}" "torchvision==${tv_ver}" --index-url "$torch_idx"

  echo "[training-studio] Installing lerobot[smolvla]==0.6.1..."
  "$train_py" -m pip install "lerobot[smolvla]==0.6.1" -c "$constraints"
  rm -f "$constraints"

  "$train_py" -c "import torch; print('[training-studio] Torch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
  if [ -d /run/systemd/system ]; then
    systemctl restart training-studio.service
  fi
  echo "[training-studio] GPU training environment is ready!"
}

case "${1:-status}" in
  status)       cmd_status ;;
  set-data-dir) shift; cmd_set_data_dir "$@" ;;
  setup-gpu)    cmd_setup_gpu ;;
  reindex)      load_env; curl -fsS -X POST "http://127.0.0.1:${STUDIO_PORT:-8700}/api/reindex" && echo "" ;;
  logs)         exec journalctl -u training-studio.service -f ;;
  restart|start|stop)
    [ "$(id -u)" -eq 0 ] || { echo "Run with sudo: sudo training-studio $1"; exit 1; }
    systemctl "$1" training-studio.service
    ;;
  *)
    echo "Usage: training-studio {status | set-data-dir <DIR> | setup-gpu | reindex | logs | restart | stop | start}"
    exit 1
    ;;
esac
"""

POSTINST_SCRIPT = """#!/bin/sh
set -e

if [ "$1" = "configure" ]; then
  for d in \\
    /var/lib/training-studio/studio \\
    /var/lib/training-studio/studio/train_configs \\
    /var/lib/training-studio/design \\
    /var/lib/training-studio/datasets/lerobot \\
    /var/lib/training-studio/datasets/raw \\
    /var/lib/training-studio/datasets/groot \\
    /var/lib/training-studio/outputs \\
    /var/lib/training-studio/results \\
    /var/lib/training-studio/logs/studio \\
    /var/lib/training-studio/models/hf_home \\
    /var/lib/training-studio/bundles \\
    /var/lib/training-studio/hfds \\
    /var/lib/training-studio/repos; do
    mkdir -p "$d"
  done

  if [ ! -x /opt/training-studio/venv/bin/python ]; then
    echo "[training-studio] Creating backend Python venv in /opt/training-studio/venv ..."
    python3 -m venv /opt/training-studio/venv
  fi
  echo "[training-studio] Installing backend requirements (FastAPI, Uvicorn, PyYAML, PyArrow) ..."
  /opt/training-studio/venv/bin/pip install -q --upgrade pip
  /opt/training-studio/venv/bin/pip install -q -r /opt/training-studio/backend/requirements.txt

  (cd /opt/training-studio/backend && STUDIO_ENV_FILE=/etc/training-studio/studio.env /opt/training-studio/venv/bin/python -m app.init_db)

  if [ -d /run/systemd/system ]; then
    systemctl daemon-reload >/dev/null 2>&1 || true
    systemctl enable training-studio.service >/dev/null 2>&1 || true
    systemctl restart training-studio.service >/dev/null 2>&1 || true
  fi

  echo ""
  echo "======================================================================"
  echo " Training Management Studio installed and started on port 8700!"
  echo "   Check status      : training-studio status"
  echo "   Move to NVMe disk : sudo training-studio set-data-dir /nvme/studio_data"
  echo "   Setup H100 GPU env: sudo training-studio setup-gpu"
  echo "   View live logs    : training-studio logs"
  echo "======================================================================"
fi

exit 0
"""

PRERM_SCRIPT = """#!/bin/sh
set -e

if [ "$1" = "remove" ] || [ "$1" = "deconfigure" ]; then
  if [ -d /run/systemd/system ]; then
    systemctl stop training-studio.service >/dev/null 2>&1 || true
    systemctl disable training-studio.service >/dev/null 2>&1 || true
  fi
fi

exit 0
"""

POSTRM_SCRIPT = """#!/bin/sh
set -e

if [ "$1" = "remove" ] || [ "$1" = "purge" ]; then
  rm -rf /opt/training-studio/venv /opt/training-studio/backend/app/__pycache__
  if [ -d /run/systemd/system ]; then
    systemctl daemon-reload >/dev/null 2>&1 || true
  fi
fi

if [ "$1" = "purge" ]; then
  rm -rf /etc/training-studio
  echo "[training-studio] Kept user data in /var/lib/training-studio (remove manually if no longer needed)."
fi

exit 0
"""


# --------------------------------------------------------------------------- Helpers
def normalize_bytes(rel_name: str, data: bytes) -> bytes:
    p = Path(rel_name)
    if p.suffix.lower() in TEXT_EXTS or p.name in TEXT_NAMES:
        return data.replace(b"\r\n", b"\n")
    return data


def ar_member(name: str, data: bytes, mtime: int) -> bytes:
    header = f"{name:<16}{mtime:<12}{0:<6}{0:<6}{'100644':<8}{len(data):<10}`\n".encode("ascii")
    assert len(header) == 60, f"invalid ar header length {len(header)}"
    pad = b"\n" if (len(data) % 2 == 1) else b""
    return header + data + pad


def build_tar_gz(entries: list[tuple[str, bytes | None, int]], mtime: int) -> bytes:
    """Build a deterministic gzip-compressed GNU tar archive from (tar_path, data_or_None_for_dir, mode)."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.GNU_FORMAT) as tf:
        for path, content, mode in entries:
            ti = tarfile.TarInfo(name=path)
            ti.mtime = mtime
            ti.uid = 0
            ti.gid = 0
            ti.uname = "root"
            ti.gname = "root"
            ti.mode = mode
            if content is None:
                ti.type = tarfile.DIRTYPE
                ti.size = 0
                tf.addfile(ti)
            else:
                ti.type = tarfile.REGTYPE
                ti.size = len(content)
                tf.addfile(ti, io.BytesIO(content))
    gz_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=gz_buf, compresslevel=9, mtime=mtime) as gz:
        gz.write(raw.getvalue())
    return gz_buf.getvalue()


def collect_tree(src_dir: Path, dest_prefix: str, files: dict[str, tuple[bytes, int]], skip_dirs=(), skip_exts=()):
    for root, dirs, fnames in os.walk(src_dir):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".venv", "node_modules", ".ruff_cache") and d not in skip_dirs)
        for fname in sorted(fnames):
            if fname.endswith((".pyc", ".pyo")) or (skip_exts and fname.lower().endswith(skip_exts)):
                continue
            fpath = Path(root) / fname
            rel = fpath.relative_to(src_dir).as_posix()
            tar_rel = f"{dest_prefix}/{rel}"
            content = normalize_bytes(fname, fpath.read_bytes())
            mode = 0o755 if fpath.suffix.lower() in EXEC_EXTS else 0o644
            files[tar_rel] = (content, mode)


def collect_design_files(files: dict[str, tuple[bytes, int]]) -> list[str]:
    skipped: list[str] = []
    if not SC.DESIGN.is_dir():
        return skipped
    for d in sorted(p for p in SC.DESIGN.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for root, dirs, fnames in os.walk(d):
            dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", ".git", "cad_tools", "tasks"))
            for fname in sorted(fnames):
                fpath = Path(root) / fname
                rel = fpath.relative_to(SC.DESIGN).as_posix()
                if fpath.stat().st_size > MAX_ASSET_BYTES:
                    skipped.append(f"design/{rel}")
                    continue
                content = normalize_bytes(fname, fpath.read_bytes())
                files[f"opt/training-studio/design/{rel}"] = (content, 0o644)
    return skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "packages"), help="output folder for the .deb file")
    ap.add_argument("--version", default=DEFAULT_VERSION, help=f"package version (default {DEFAULT_VERSION})")
    ap.add_argument("--with-design", action="store_true", help="bundle small (<8 MB) robot URDF/USD files from STUDIO_DESIGN_DIR")
    args = ap.parse_args()

    dist_dir = ROOT / "frontend" / "dist"
    if not (dist_dir / "index.html").is_file():
        sys.exit("frontend/dist/index.html is missing: run `npm run build` inside frontend/ first.")

    mtime = int(time.time())
    files: dict[str, tuple[bytes, int]] = {}

    # 1) Core backend, pre-built frontend, scripts, tools, and top-level docs/helpers
    collect_tree(ROOT / "backend" / "app", "opt/training-studio/backend/app", files)
    files["opt/training-studio/backend/requirements.txt"] = (
        normalize_bytes("requirements.txt", (ROOT / "backend" / "requirements.txt").read_bytes()),
        0o644,
    )
    collect_tree(dist_dir, "opt/training-studio/frontend/dist", files)
    collect_tree(ROOT / "scripts", "opt/training-studio/scripts", files, skip_dirs=("legacy",), skip_exts=(".bat", ".ps1"))
    collect_tree(ROOT / "tools", "opt/training-studio/tools", files)

    for top_file, mode in (
        ("studio.sh", 0o755),
        ("setup_train_env.sh", 0o755),
        ("deploy.sh", 0o755),
        (".env.example", 0o644),
        ("README_STUDIO.md", 0o644),
        ("Dockerfile", 0o644),
        ("docker-compose.yml", 0o644),
        ("docker-entrypoint.sh", 0o755),
        (".dockerignore", 0o644),
    ):
        src = ROOT / top_file
        if src.is_file():
            files[f"opt/training-studio/{top_file}"] = (normalize_bytes(top_file, src.read_bytes()), mode)

    skipped_assets: list[str] = []
    if args.with_design:
        skipped_assets = collect_design_files(files)

    # 2) Linux configuration, systemd service, and CLI binary
    files["etc/training-studio/studio.env"] = (DEFAULT_STUDIO_ENV.encode("utf-8"), 0o644)
    files["lib/systemd/system/training-studio.service"] = (SYSTEMD_SERVICE.encode("utf-8"), 0o644)
    files["usr/bin/training-studio"] = (CLI_SCRIPT.encode("utf-8"), 0o755)

    # 3) Build ordered directory + file entries for data.tar.gz
    dirs: set[str] = {"."}
    for rel_path in files:
        parts = rel_path.split("/")
        for i in range(1, len(parts)):
            dirs.add("./" + "/".join(parts[:i]))
    # Empty skeleton dirs under /var/lib/training-studio
    for sub in (
        "var", "var/lib", "var/lib/training-studio",
        "var/lib/training-studio/studio",
        "var/lib/training-studio/datasets",
        "var/lib/training-studio/datasets/lerobot",
        "var/lib/training-studio/outputs",
        "var/lib/training-studio/results",
        "var/lib/training-studio/logs",
        "var/lib/training-studio/models",
        "var/lib/training-studio/bundles",
    ):
        dirs.add("./" + sub)

    data_entries: list[tuple[str, bytes | None, int]] = [(d, None, 0o755) for d in sorted(dirs)]
    md5_lines: list[str] = []
    total_bytes = 0
    for rel_path in sorted(files):
        content, mode = files[rel_path]
        data_entries.append(("./" + rel_path, content, mode))
        total_bytes += len(content)
        md5_lines.append(f"{hashlib.md5(content).hexdigest()}  {rel_path}")

    installed_kib = max(1, (total_bytes + 1023) // 1024)

    # 4) Build control.tar.gz
    control_text = (
        f"Package: {PACKAGE_NAME}\n"
        f"Version: {args.version}\n"
        "Section: science\n"
        "Priority: optional\n"
        "Architecture: all\n"
        "Depends: python3 (>= 3.10), python3-venv, python3-pip, curl, git, ffmpeg\n"
        "Recommends: build-essential, pkg-config, libavformat-dev, libavcodec-dev, libavdevice-dev, libavutil-dev, libswscale-dev\n"
        f"Installed-Size: {installed_kib}\n"
        "Maintainer: GraspTransfer Team P-005 <p005@ai20k.local>\n"
        "Description: GraspTransfer Training Management Studio (FastAPI + React + GPU Runner)\n"
        " Web studio and job runner for managing robot embodiments, LeRobot datasets,\n"
        " VLA training jobs (ACT, SmolVLA, GR00T, OpenPI), evaluations, and Jetson bundles.\n"
    ).encode()

    conffiles_text = b"/etc/training-studio/studio.env\n"
    md5sums_text = ("\n".join(md5_lines) + "\n").encode("utf-8")

    control_entries: list[tuple[str, bytes | None, int]] = [
        (".", None, 0o755),
        ("./control", control_text, 0o644),
        ("./conffiles", conffiles_text, 0o644),
        ("./md5sums", md5sums_text, 0o644),
        ("./postinst", POSTINST_SCRIPT.encode("utf-8"), 0o755),
        ("./prerm", PRERM_SCRIPT.encode("utf-8"), 0o755),
        ("./postrm", POSTRM_SCRIPT.encode("utf-8"), 0o755),
    ]

    control_tar_gz = build_tar_gz(control_entries, mtime)
    data_tar_gz = build_tar_gz(data_entries, mtime)

    # 5) Assemble Debian 2.0 `ar` archive
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    deb_path = out_dir / f"{PACKAGE_NAME}_{args.version}_all.deb"

    deb_bytes = (
        b"!<arch>\n"
        + ar_member("debian-binary", b"2.0\n", mtime)
        + ar_member("control.tar.gz", control_tar_gz, mtime)
        + ar_member("data.tar.gz", data_tar_gz, mtime)
    )
    deb_path.write_bytes(deb_bytes)

    print(
        f"[package_deb] Wrote {deb_path}\n"
        f"              Size: {len(deb_bytes) / (1024 * 1024):.2f} MB ({len(files)} files, {installed_kib} KiB unpacked)"
    )
    if skipped_assets:
        print(f"[package_deb] Skipped {len(skipped_assets)} large asset(s) (>8 MB).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
