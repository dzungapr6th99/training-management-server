#!/usr/bin/env bash
# Setup NVIDIA Isaac-GR00T N1.7-3B repo, virtualenvs, and base weights inside /data
# Run inside the container:  HF_TOKEN=hf_xxx bash /app/tools/setup_groot.sh
set -euo pipefail

if [ -z "${HF_TOKEN:-}" ]; then
  echo "[setup_groot] ERROR: HF_TOKEN is required to download gated NVIDIA models."
  echo "  1. Accept licenses on Hugging Face:"
  echo "     - https://huggingface.co/nvidia/GR00T-N1.7-3B"
  echo "     - https://huggingface.co/nvidia/Cosmos-Reason2-2B"
  echo "  2. Run with your token:"
  echo "     HF_TOKEN=hf_xxxxxxxx bash $0"
  exit 1
fi

apt-get update && apt-get install -y --no-install-recommends git-lfs
git lfs install

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
fi

mkdir -p /data/repos /data/models/hf_home
if [ ! -d /data/repos/Isaac-GR00T/.git ]; then
  echo "[setup_groot] Cloning NVIDIA/Isaac-GR00T into /data/repos/Isaac-GR00T ..."
  git clone --recurse-submodules https://github.com/NVIDIA/Isaac-GR00T.git /data/repos/Isaac-GR00T
fi

echo "[setup_groot] Installing Isaac-GR00T Python 3.12 environment (.venv)..."
cd /data/repos/Isaac-GR00T
uv sync --python 3.12

if [ -d /data/repos/Isaac-GR00T/scripts/lerobot_conversion ]; then
  echo "[setup_groot] Installing dataset converter environment (scripts/lerobot_conversion/.venv)..."
  cd /data/repos/Isaac-GR00T/scripts/lerobot_conversion
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -e .
fi

echo "[setup_groot] Downloading base weights nvidia/GR00T-N1.7-3B & caching nvidia/Cosmos-Reason2-2B ..."
HF_HOME=/data/models/hf_home HF_TOKEN="$HF_TOKEN" /data/repos/Isaac-GR00T/.venv/bin/python -c "
from huggingface_hub import snapshot_download
import os
tok = os.environ['HF_TOKEN']
snapshot_download('nvidia/GR00T-N1.7-3B', local_dir='/data/models/GR00T-N1.7-3B', token=tok)
snapshot_download('nvidia/Cosmos-Reason2-2B', token=tok)
print('[setup_groot] Weights downloaded successfully!')
"

echo "[setup_groot] ALL DONE! Ready to train NVIDIA GR00T N1.7-3B."
