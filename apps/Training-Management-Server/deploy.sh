#!/usr/bin/env bash
# ==============================================================================
# One-command Docker builder & host launcher for Training Studio on NVIDIA H100
#
# Usage:
#   chmod +x deploy.sh && ./deploy.sh
#
# Optional flags:
#   ./deploy.sh --data-dir /nvme/studio_data   # Store SQLite DB, datasets, checkpoints on fast NVMe
#   ./deploy.sh --port 8700                    # Change listening HTTP port (default: 8700)
#   ./deploy.sh --gpu 2                        # Restrict container to specific GPU(s), e.g. 2 or 1,2 (default: all GPUs, selectable in Web UI)
#   ./deploy.sh --fast                         # Skip installing LeRobot/PyTorch inside image (UI + external repos only)
#   ./deploy.sh --logs                         # Tail live container logs
#   ./deploy.sh --down                         # Stop container (keeps all data & SQLite DB)
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

ACTION="up"
ARG_DATA_DIR=""
ARG_PORT=""
ARG_GPU=""
ARG_FAST=""

while [ $# -gt 0 ]; do
  case "$1" in
    --data-dir) ARG_DATA_DIR="${2:-}"; shift 2 ;;
    --port)     ARG_PORT="${2:-}"; shift 2 ;;
    --gpu)      ARG_GPU="${2:-}"; shift 2 ;;
    --fast)     ARG_FAST="1"; shift ;;
    --logs)     ACTION="logs"; shift ;;
    --down)     ACTION="down"; shift ;;
    --status)   ACTION="status"; shift ;;
    -h|--help)
      sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "[deploy] Unknown option: $1 (use --help)"
      exit 1
      ;;
  esac
done

# 1) Detect Docker & Compose command (auto-fallback to sudo if user is not in docker group)
if ! command -v docker >/dev/null 2>&1; then
  echo "[deploy] ERROR: Docker is not installed on this machine."
  exit 1
fi

DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then
  if sudo -n docker info >/dev/null 2>&1 || sudo docker info >/dev/null 2>&1; then
    DOCKER=(sudo docker)
  else
    echo "[deploy] ERROR: Cannot connect to Docker daemon. Start docker service: sudo systemctl start docker"
    exit 1
  fi
fi

if "${DOCKER[@]}" compose version >/dev/null 2>&1; then
  COMPOSE=("${DOCKER[@]}" compose)
elif command -v docker-compose >/dev/null 2>&1; then
  COMPOSE=(docker-compose)
  [ "${DOCKER[0]}" = "sudo" ] && COMPOSE=(sudo docker-compose)
else
  echo "[deploy] ERROR: Docker Compose plugin not found (install docker-compose-plugin)."
  exit 1
fi

case "$ACTION" in
  logs)   exec "${COMPOSE[@]}" logs -f ;;
  down)   exec "${COMPOSE[@]}" down ;;
  status) "${COMPOSE[@]}" ps; exit 0 ;;
esac

echo "======================================================================"
echo " Training Management Studio — NVIDIA H100 Docker Deploy"
echo "======================================================================"

# 2) Inspect NVIDIA GPUs on host
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[deploy] Detected NVIDIA GPU(s):"
  nvidia-smi --query-gpu=index,name,memory.free,memory.total,driver_version --format=csv,noheader \
    | awk -F',' '{printf "         GPU #%s:%s | Free:%s /%s | Driver:%s\n", $1, $2, $3, $4, $5}'
else
  echo "[deploy] WARNING: nvidia-smi not found on host. Ensure NVIDIA driver & nvidia-container-toolkit are installed."
fi

# 3) Sanitize or create .env for Linux (prevent accidental Windows D:\ / E:\ paths copied from dev PC)
if [ -f "$ROOT/.env" ] && grep -qE '^[A-Za-z0-9_]+=[A-Za-z]:[/\\]' "$ROOT/.env"; then
  echo "[deploy] Detected Windows drive paths (D:/ or E:/) in .env -> backing up to .env.windows.bak"
  mv "$ROOT/.env" "$ROOT/.env.windows.bak"
fi

set_env_kv() {
  local key="$1" val="$2" file="$ROOT/.env"
  touch "$file"
  if grep -qE "^${key}=" "$file"; then
    sed -i "s|^${key}=.*|${key}=${val}|" "$file"
  else
    printf '%s=%s\n' "$key" "$val" >> "$file"
  fi
}

get_env_kv() {
  local key="$1" file="$ROOT/.env"
  [ -f "$file" ] || return 0
  grep -E "^${key}=" "$file" | tail -n1 | cut -d'=' -f2- | tr -d '\r' || true
}

DATA_DIR="${ARG_DATA_DIR:-$(get_env_kv DOCKER_DATA_ROOT)}"
if [ -z "$DATA_DIR" ]; then
  DATA_DIR="$ROOT/studio_data"
fi
DATA_DIR="${DATA_DIR/#\~/$HOME}"
mkdir -p \
  "$DATA_DIR/studio" \
  "$DATA_DIR/studio/train_configs" \
  "$DATA_DIR/design" \
  "$DATA_DIR/datasets/lerobot" \
  "$DATA_DIR/datasets/raw" \
  "$DATA_DIR/datasets/groot" \
  "$DATA_DIR/outputs" \
  "$DATA_DIR/results" \
  "$DATA_DIR/logs/studio" \
  "$DATA_DIR/models/hf_home" \
  "$DATA_DIR/bundles" \
  "$DATA_DIR/hfds" \
  "$DATA_DIR/repos"
DATA_DIR="$(cd "$DATA_DIR" && pwd)"

PORT="${ARG_PORT:-$(get_env_kv DOCKER_PORT)}"
PORT="${PORT:-8700}"

set_env_kv "DOCKER_DATA_ROOT" "$DATA_DIR"
set_env_kv "DOCKER_DESIGN_DIR" "$DATA_DIR/design"
set_env_kv "DOCKER_PORT" "$PORT"
set_env_kv "DOCKER_SHM_SIZE" "${DOCKER_SHM_SIZE:-32gb}"

# Clean up any legacy ubuntu22.04 / torch 2.6 overrides if written by an older deploy.sh run
sed -i '/^DOCKER_CUDA_IMAGE=nvidia\/cuda:12\.4/d; /^DOCKER_TORCH_INDEX=.*cu124/d; /^DOCKER_TORCH_VERSION=2\.6/d; /^DOCKER_TORCHVISION_VERSION=0\.21/d' "$ROOT/.env" 2>/dev/null || true

if [ "$ARG_FAST" = "1" ]; then
  set_env_kv "DOCKER_INSTALL_TRAIN_ENV" "0"
fi

if [ -n "$ARG_GPU" ]; then
  set_env_kv "NVIDIA_VISIBLE_DEVICES" "$ARG_GPU"
  set_env_kv "STUDIO_DEFAULT_GPU" "${ARG_GPU%%,*}"
fi

FREE_DISK_GB="$(df -BG "$DATA_DIR" | awk 'NR==2 {gsub("G","",$4); print $4}')"
echo "[deploy] Data & SQLite volume : $DATA_DIR (free: ${FREE_DISK_GB:-?} GB)"
echo "[deploy] HTTP Port            : $PORT"
if [ -n "${FREE_DISK_GB:-}" ] && [ "$FREE_DISK_GB" -lt 25 ]; then
  echo "[deploy] WARNING: Only ${FREE_DISK_GB} GB free on $DATA_DIR. Pass --data-dir /path/to/large_disk if another NVMe/RAID mount has more space."
fi

# 4) Build & start Docker container
echo "[deploy] Building Docker image and starting container (first build downloads CUDA + PyTorch + LeRobot)..."
"${COMPOSE[@]}" up -d --build

# 5) Wait for healthcheck
echo -n "[deploy] Waiting for Training Studio API to become ready"
READY=0
for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${PORT}/api/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  echo -n "."
  sleep 1
done
echo ""

SERVER_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || echo '127.0.0.1')"
if [ "$READY" = "1" ]; then
  echo "======================================================================"
  echo " [OK] Training Studio is LIVE!"
  echo "   Web UI          : http://${SERVER_IP}:${PORT}"
  echo "   Upload Dataset  : Open tab 'Datasets' -> '+ Upload Dataset (.zip)'"
  echo "   Select H100 GPU : Open tab 'Jobs' -> dropdown 'GPU'"
  echo "   Data folder     : ${DATA_DIR}"
  echo "   View logs       : ./deploy.sh --logs"
  echo "   Stop server     : ./deploy.sh --down"
  echo "======================================================================"
else
  echo "[deploy] Container started, but /api/health did not respond within 30s. Checking logs:"
  "${COMPOSE[@]}" logs --tail=50
  exit 1
fi
