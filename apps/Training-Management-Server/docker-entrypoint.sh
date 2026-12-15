#!/usr/bin/env bash
set -euo pipefail

# Ensure persistent directories exist on the mounted volume
for dir in \
  "$(dirname "${STUDIO_DB:-/data/studio/studio.db}")" \
  "${STUDIO_TRAIN_CONFIGS_DIR:-/data/studio/train_configs}" \
  "${STUDIO_DESIGN_DIR:-/data/design}" \
  "${STUDIO_DATASETS_DIR:-/data/datasets/lerobot}" \
  "${STUDIO_RAW_DIR:-/data/datasets/raw}" \
  "${STUDIO_GROOT_DATASETS:-/data/datasets/groot}" \
  "${STUDIO_OUTPUTS_DIR:-/data/outputs}" \
  "${STUDIO_RESULTS_DIR:-/data/results}" \
  "${STUDIO_LOGS_DIR:-/data/logs}/studio" \
  "${STUDIO_MODELS_DIR:-/data/models}" \
  "${STUDIO_HF_HOME:-/data/models/hf_home}" \
  "${STUDIO_HF_DATASETS_CACHE:-/data/hfds}" \
  "${STUDIO_BUNDLES_DIR:-/data/bundles}"; do
  mkdir -p "$dir"
done

PY="/opt/studio-venv/bin/python"
cd /app/backend

case "${1:-run}" in
  resetdb)
    exec "$PY" -m app.init_db --reset
    ;;
  initdb)
    exec "$PY" -m app.init_db
    ;;
  run)
    "$PY" -m app.init_db
    HOST="${STUDIO_HOST:-0.0.0.0}"
    PORT="${STUDIO_PORT:-8700}"
    echo "[studio-docker] Starting Training Studio on http://${HOST}:${PORT}"
    exec "$PY" -m uvicorn app.main:app --host "$HOST" --port "$PORT"
    ;;
  *)
    exec "$@"
    ;;
esac
