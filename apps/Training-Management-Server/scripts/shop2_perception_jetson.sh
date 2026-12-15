#!/usr/bin/env bash
# Perception columns while shop2 data generation runs. Each round:
#   1. packs new episodes on this PC (CPU) and sends the packs to the Jetson
#   2. LocateAnything + SAM ($SAM) on the Jetson (shop2_perception.py --batch) -> episode_XXXX.perception.npz
#   3. only when there was nothing new to pack (the Jetson would idle): FoundationPose on a few episodes
#      (shop2_foundationpose.py --batch --max N) -> episode_XXXX.foundationpose.npz
#   4. copies the sidecars back next to the raw episodes
# Stops once generation is finished and every episode has both sidecars. LocateAnything always goes first.
#   bash shop2_perception_jetson.sh [RAW] [EVERY] [FP_PER_ROUND]
# Env: SAM=mobilesam|nanosam (mask model, default mobilesam to match the episodes done so far);
#      JETSON_BIND=<this PC's LAN IP> when a VPN route hides the Jetson's subnet (ssh -o BindAddress).
set -u
RAW=${1:-E:/AI-20K/datasets/raw/shop2_reach_v3_depth}
EVERY=${2:-50}
FP_MAX=${3:-3}
NAME=$(basename "$RAW")
PACK=E:/AI-20K/scratch/perception_pack/$NAME
PY=E:/AI-20K/envs/perception/Scripts/python.exe
HERE=$(cd "$(dirname "$0")" && pwd)
J=dzungapr6th@192.168.1.246
KEY=$HOME/.ssh/id_ed25519_jetson
SAM=${SAM:-mobilesam}
BIND=${JETSON_BIND:+-o BindAddress=$JETSON_BIND}
SSH="ssh -i $KEY $BIND -o BatchMode=yes -o ServerAliveInterval=30 $J"
REMOTE=perception/pack/$NAME
log() { echo "[$(date +%m-%d\ %H:%M)] $*"; }

episodes() { (cd "$RAW" && ls */episode_*.npz 2>/dev/null | grep -E '/episode_[0-9]+\.npz$' | sed 's/\.npz$//'); }
gen_done() { "$PY" -c "
import json,sys; p=json.load(open(sys.argv[1]))
sys.exit(0 if all(v.get('stopped') or v['saved']>=v['quota'] for v in p.values()) else 1)" "$RAW/progress.json" 2>/dev/null; }
pull() {  # pull <kind>: copy back the remote *.<kind>.npz the raw dir lacks
  local have="" f
  for f in $($SSH "cd ~/$REMOTE && ls */*.$1.npz 2>/dev/null"); do [ -f "$RAW/$f" ] || have="$have $f"; done
  if [ -n "$have" ]; then
    $SSH "cd ~/$REMOTE && tar -cf - $have" | tar -C "$RAW" -xf - && log "pulled $(echo $have | wc -w) $1 sidecars"
  fi
}
count_missing() { local n=0 e; for e in $(episodes); do [ -f "$RAW/$e.$1.npz" ] || n=$((n + 1)); done; echo $n; }

scp -i "$KEY" $BIND -q "$HERE/shop2_perception.py" "$J:perception/" || exit 1
scp -i "$KEY" $BIND -q "$HERE/shop2_foundationpose.py" "$J:perception/fp/" || exit 1
while true; do
  finished=0; gen_done && finished=1
  "$PY" "$HERE/shop2_perception.py" --pack "$RAW" --out "$PACK" --every "$EVERY" 2>&1 | grep '^\[pack\]'
  sent=$($SSH "mkdir -p ~/$REMOTE && cd ~/$REMOTE && ls */*.frames.npz 2>/dev/null")
  new=$(cd "$PACK" && ls */*.frames.npz 2>/dev/null | grep -vxF -f <(echo "$sent"))
  if [ -n "$new" ]; then
    log "sending $(echo "$new" | wc -l) packs"
    (cd "$PACK" && tar -cf - $new) | $SSH "tar -C ~/$REMOTE -xf -" || log "send failed"
  fi
  $SSH "cd ~/perception && HF_HOME=\$PWD/hf_home HF_HUB_OFFLINE=1 NANOSAM_ROOT=\$PWD/nanosam PYTHONPATH=stubs \
        venv/bin/python shop2_perception.py --batch pack/$NAME --sam $SAM 2>&1 | grep --line-buffered -E '^\[batch\]|Error|Traceback'"
  pull perception
  fp_ran=0
  if [ -z "$new" ]; then  # nothing new from generation: give the idle Jetson to FoundationPose for a few episodes
    out=$($SSH "cd ~/perception/fp && venv/bin/python shop2_foundationpose.py --batch ../pack/$NAME --max $FP_MAX 2>&1 \
               | grep -E '^\[fp\]|Error|Traceback'")
    echo "$out"
    echo "$out" | grep -qE '^\[fp\] [0-9]+/' && fp_ran=1
    pull foundationpose
  fi
  mp=$(count_missing perception); mf=$(count_missing foundationpose)
  log "episodes $(episodes | wc -l), without perception $mp, without foundationpose $mf, generation finished $finished"
  if [ "$finished" = 1 ] && [ "$mp" = 0 ] && [ "$mf" = 0 ]; then log "all done"; break; fi
  [ -z "$new" ] && [ "$fp_ran" = 0 ] && sleep 600
done
