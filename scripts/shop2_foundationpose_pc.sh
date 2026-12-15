#!/usr/bin/env bash
# FoundationPose on this PC's GPU next to the Jetson (shop2_perception_jetson.sh), from the last episode backwards.
# Every SYNC seconds the finished *.foundationpose.npz go both ways (PC pack <-> Jetson pack) so neither side redoes
# the other's episodes, and the PC's results are copied next to the raw episodes.
#   JETSON_BIND=192.168.1.3 bash shop2_foundationpose_pc.sh [RAW]
# PC env: E:/AI-20K/envs/perception + nvdiffrast (built with VS 2022 + CUDA 12.4), FP_ROOT=E:/AI-20K/models/foundationpose
# (repo, repo/weights/<run>, meshes, shim/ with pytorch3d transforms and a Python mycpp.cluster_poses).
set -u
RAW=${1:-E:/AI-20K/datasets/raw/shop2_reach_v3_depth}
SYNC=${SYNC:-120}
NAME=$(basename "$RAW")
PACK=E:/AI-20K/scratch/perception_pack/$NAME
PY=E:/AI-20K/envs/perception/Scripts/python.exe
HERE=$(cd "$(dirname "$0")" && pwd)
J=dzungapr6th@192.168.1.246
SSH="ssh -i $HOME/.ssh/id_ed25519_jetson ${JETSON_BIND:+-o BindAddress=$JETSON_BIND} -o BatchMode=yes $J"
REMOTE=perception/pack/$NAME
log() { echo "[$(date +%m-%d\ %H:%M)] $*"; }

sync() {
  local theirs mine push="" pull="" f
  theirs=$($SSH "cd ~/$REMOTE && ls */*.foundationpose.npz") || return
  mine=$(cd "$PACK" && ls */*.foundationpose.npz 2>/dev/null)
  for f in $mine; do echo "$theirs" | grep -qxF "$f" || push="$push $f"; done
  for f in $theirs; do echo "$mine" | grep -qxF "$f" || pull="$pull $f"; done
  [ -n "$push" ] && (cd "$PACK" && tar -cf - $push) | $SSH "tar -C ~/$REMOTE -xf -"
  [ -n "$pull" ] && $SSH "cd ~/$REMOTE && tar -cf - $pull" | tar -C "$PACK" -xf -
  for f in $mine; do [ -f "$RAW/$f" ] || cp "$PACK/$f" "$RAW/$f"; done
  log "sync: sent $(echo $push | wc -w), got $(echo $pull | wc -w), $(ls "$PACK"/*/*.foundationpose.npz | wc -l) done"
}

sync
(while true; do sleep "$SYNC"; sync; done) &
syncer=$!
(cd "$(dirname "$PACK")" && FP_ROOT=E:/AI-20K/models/foundationpose "$PY" "$HERE/shop2_foundationpose.py" \
  --batch "$NAME" --reverse 2>&1 | grep --line-buffered -E '^\[fp\]|Error|Traceback')
kill $syncer
sync
log "PC worker done"
