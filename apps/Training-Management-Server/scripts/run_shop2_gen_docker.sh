#!/usr/bin/env bash
# Shop2 v3 data on a Linux machine with Docker + the official Isaac Sim 6.0.1 image (same version as the Windows PC,
# 6.0.1). Needs: NVIDIA driver, Docker, nvidia-container-toolkit (see README_LINUX.md).
#
#   bash run_shop2_gen_docker.sh /data/shop2_reach_v3_depth_m1 [per_item=40] [workers=2]
#
# Runs as --machine 1 of 2: the second half of every item's seed block, never the PC's seeds.
# The container user is uid 1234: the output folder is chown'ed to it.
set -euo pipefail
OUT=$(realpath -m "${1:?output folder}")
PER_ITEM=${2:-40}
WORKERS=${3:-2}   # weak CPU: 2 sims
TARGETS=${TARGETS:-coca_cola pepsi lime_soda snack_box}   # the slowest items on the PC
MAX_VRAM=${MAX_VRAM:-13}   # GB: a new sim starts only while use + 3.5 GB stays under this
IMAGE=${ISAAC_IMAGE:-nvcr.io/nvidia/isaac-sim:6.0.1}
PKG=$(cd "$(dirname "$0")/../../.." && pwd)   # the unpacked package root (apps/, robot-resource/)
C=~/docker/isaac-sim

mkdir -p "$OUT" $C/cache/main $C/cache/computecache $C/config $C/data $C/logs $C/pkg ~/.cache/ov/hub
sudo chown -R 1234:1234 "$OUT" $C ~/.cache/ov/hub
chmod -R a+rX "$PKG"

docker run --rm --name shop2-gen --entrypoint bash --gpus all --network=host \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N -e ISAAC_PYTHON=/isaac-sim/python.sh \
    -v $C/cache/main:/isaac-sim/.cache:rw \
    -v $C/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
    -v $C/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
    -v $C/config:/isaac-sim/.nvidia-omniverse/config:rw \
    -v $C/data:/isaac-sim/.local/share/ov/data:rw \
    -v $C/pkg:/isaac-sim/.local/share/ov/pkg:rw \
    -v ~/.cache/ov/hub:/var/cache/hub:rw \
    -v "$PKG":/work:ro \
    -v "$OUT":/out:rw \
    -u 1234:1234 \
    "$IMAGE" -c "cd /work/apps/Training-Management-Server/scripts && PYTHONDONTWRITEBYTECODE=1 \
        /isaac-sim/python.sh -u shop2_generate_parallel.py --out /out --per-item $PER_ITEM --workers $WORKERS \
        --machine 1 --machines 2 --targets $TARGETS --max-vram-gb $MAX_VRAM --max-fail-streak 20 2>&1 | tee -a /out/generate.log"
