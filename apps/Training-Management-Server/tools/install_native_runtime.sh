#!/usr/bin/env bash
# Each interpreter lives in the image. Jobs only write datasets, weights and outputs in /data.
set -euo pipefail
export GIT_LFS_SKIP_SMUDGE=1 UV_LINK_MODE=copy
checkout() {
    local repo="$1" revision="$2" dest="$3"
    git init -q "$dest"
    git -C "$dest" remote add origin "https://github.com/$repo.git"
    git -C "$dest" fetch --depth=1 origin "$revision"
    git -C "$dest" checkout -q --detach FETCH_HEAD
    git -C "$dest" submodule update --init --recursive --depth=1
}
case "$1" in
    groot)
        checkout NVIDIA/Isaac-GR00T 708617f5716c63fc0a327391492ea2b91977ae90 /opt/groot
        cd /opt/groot
        git lfs pull --include='scripts/deployment/dgpu/wheels/*.whl'
        uv sync --frozen --no-dev --python /usr/bin/python3
        uv venv --python 3.11 /opt/groot-convert
        uv pip install --python /opt/groot-convert/bin/python ./scripts/lerobot_conversion
        ;;
    openpi)
        checkout Physical-Intelligence/openpi 215abfb217dbac7d5f1273282331b9b1866c0479 /opt/openpi
        cd /opt/openpi
        uv sync --frozen --no-dev --python 3.11
        cp -r src/openpi/models_pytorch/transformers_replace/. .venv/lib/python3.11/site-packages/transformers/
        ;;
    xiaomi)
        checkout XiaomiRobotics/Xiaomi-Robotics-0 7c316604d43357d10b06d11fae4c39290c447da5 /opt/xiaomi
        uv venv --python 3.11 /opt/xiaomi/.venv
        uv pip install --python /opt/xiaomi/.venv/bin/python setuptools wheel torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
        cd /opt/xiaomi/xr0
        uv pip install --python ../.venv/bin/python -e .
        ;;
    turbovla)
        checkout H-EmbodVis/TurboVLA fe9f5eb94ed6b16bb2f0228533f64864c1673a05 /opt/turbovla
        uv venv --python 3.11 /opt/turbovla/.venv
        runtime=/opt/turbovla/.venv/bin/python
        uv pip install --python "$runtime" 'torch==2.9.1' 'torchvision==0.24.1' --index-url https://download.pytorch.org/whl/cu128
        # LeRobot's visualization extra in this release requires NumPy 2.
        # Its dataset reader works with the NumPy 1.x SDK used by TurboVLA.
        echo 'rerun-sdk==0.22.1' > /tmp/turbo-overrides.txt
        uv pip install --python "$runtime" --override /tmp/turbo-overrides.txt /opt/turbovla 'lerobot==0.4.4' 'pyarrow==20.0.0' av 'torchcodec==0.8.1' 'torch==2.9.1' 'torchvision==0.24.1'
        "$runtime" -c 'from turbovla.models.turbovla import TurboVLA; from lerobot.datasets.lerobot_dataset import LeRobotDataset'
        ;;
    *) exit 2 ;;
esac
