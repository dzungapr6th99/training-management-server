#!/usr/bin/env bash
# Shop2 v3 data (head RGB + depth + scene labels) on a second machine (Linux, Isaac Sim 6.0, RTX 4070 Ti class GPU).
# Same settings as the Windows PC; --machine 1 takes the second half of every item's seed block, so the two machines
# never record the same seed. Copy the whole output folder back to E:\AI-20K\datasets\raw\ when done.
#
#   ISAAC_PYTHON=~/isaacsim/python.sh ./run_shop2_gen_linux.sh /data/shop2_reach_v3_depth_m1 [per_item=40] [workers=2]
#
# Workers: one Isaac Sim uses ~6-7 GB RAM, ~3-3.5 GB VRAM and several CPU cores. Env TARGETS / MAX_VRAM override.
# An item stops after 20 failed expert runs in a row (<out>/<item>/STOPPED; delete it to resume).
set -euo pipefail
OUT=${1:?output folder}
PER_ITEM=${2:-40}
WORKERS=${3:-2}   # weak CPU: 2 sims
TARGETS=${TARGETS:-coca_cola pepsi lime_soda snack_box}   # the slowest items on the PC
MAX_VRAM=${MAX_VRAM:-13}   # GB: a new sim starts only while use + 3.5 GB stays under this
HERE=$(cd "$(dirname "$0")" && pwd)
: "${ISAAC_PYTHON:=$HOME/isaacsim/python.sh}"
export ISAAC_PYTHON
mkdir -p "$OUT"
cd "$HERE"
python3 -u shop2_generate_parallel.py --out "$OUT" --per-item "$PER_ITEM" --workers "$WORKERS" \
    --machine 1 --machines 2 --targets $TARGETS --max-vram-gb $MAX_VRAM --max-fail-streak 20 2>&1 | tee -a "$OUT/generate.log"
