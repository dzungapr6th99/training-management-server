# syntax=docker/dockerfile:1
# Global ARG must be declared BEFORE the first FROM so Stage 2's `FROM ${CUDA_IMAGE}` resolves it
ARG CUDA_IMAGE=nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

# ==============================================================================
# Stage 1: Build React + Vite frontend
# ==============================================================================
FROM node:20-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ==============================================================================
# Stage 2: Runtime + GPU Training Environment (CUDA 12.8 for NVIDIA H100 sm_90)
# ==============================================================================
FROM ${CUDA_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1

# System dependencies: Python 3.12 (Ubuntu 24.04 default), FFmpeg/PyAV libs for LeRobot video decoding, build tools for Triton/CUDA JIT on H100
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-venv \
    python3-dev \
    python3-pip \
    build-essential \
    pkg-config \
    git \
    curl \
    ca-certificates \
    ffmpeg \
    libavformat-dev \
    libavcodec-dev \
    libavdevice-dev \
    libavutil-dev \
    libswscale-dev \
    libswresample-dev \
    libavfilter-dev \
    && rm -rf /var/lib/apt/lists/*

# 1) Isolated backend venv (FastAPI + SQLite + PyArrow)
COPY backend/requirements.txt /tmp/backend-requirements.txt
RUN python3 -m venv /opt/studio-venv \
    && /opt/studio-venv/bin/pip install --upgrade pip \
    && /opt/studio-venv/bin/pip install -r /tmp/backend-requirements.txt \
    && rm -f /tmp/backend-requirements.txt

# 2) Isolated GPU training venv (PyTorch CUDA 12.8 + LeRobot[smolvla])
# Split into two RUN layers so the multi-GB PyTorch CUDA download stays cached across rebuilds.
ARG INSTALL_TRAIN_ENV=1
ARG INSTALL_ISAACSIM=0
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
ARG TORCH_VERSION=2.11.0
ARG TORCHVISION_VERSION=0.26.0
ARG LEROBOT_VERSION=0.6.1
ARG ISAACSIM_VERSION=6.0.1.0

RUN if [ "$INSTALL_TRAIN_ENV" = "1" ]; then \
      python3 -m venv /opt/train-venv \
      && /opt/train-venv/bin/pip install --upgrade pip \
      && /opt/train-venv/bin/pip install "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" --index-url "${TORCH_INDEX}"; \
    fi

COPY tools/install_lerobot.py /tmp/install_lerobot.py
RUN if [ "$INSTALL_TRAIN_ENV" = "1" ]; then \
      /opt/train-venv/bin/python /tmp/install_lerobot.py "${LEROBOT_VERSION}" "${TORCH_VERSION}" "${TORCHVISION_VERSION}" \
      && if [ "$INSTALL_ISAACSIM" = "1" ]; then \
           printf 'torch==%s\ntorchvision==%s\n' "$TORCH_VERSION" "$TORCHVISION_VERSION" > /tmp/constraints.txt \
           && /opt/train-venv/bin/pip install "isaacsim[all,extscache]==${ISAACSIM_VERSION}" --extra-index-url https://pypi.nvidia.com -c /tmp/constraints.txt \
           && rm -f /tmp/constraints.txt; \
         fi; \
    fi \
    && rm -f /tmp/install_lerobot.py

WORKDIR /app

# Copy application code & built frontend
COPY backend/ ./backend/
COPY scripts/ ./scripts/
COPY tools/ ./tools/
COPY .env.example README_STUDIO.md ./
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN sed -i 's/\r$//' /usr/local/bin/docker-entrypoint.sh && chmod +x /usr/local/bin/docker-entrypoint.sh

# Default paths point to /data so SQLite DB, datasets, checkpoints, logs, and HF cache persist on volume
# Matches E:\AI-20K layout (studio/studio.db, datasets/lerobot, outputs, models, results, logs, bundles, hfds)
ENV STUDIO_HOST=0.0.0.0 \
    STUDIO_PORT=8700 \
    STUDIO_FRONTEND_DIST=/app/frontend/dist \
    STUDIO_DB=/data/studio/studio.db \
    STUDIO_TRAIN_CONFIGS_DIR=/data/studio/train_configs \
    STUDIO_DESIGN_DIR=/data/design \
    STUDIO_DATASETS_DIR=/data/datasets/lerobot \
    STUDIO_RAW_DIR=/data/datasets/raw \
    STUDIO_GROOT_DATASETS=/data/datasets/groot \
    STUDIO_OUTPUTS_DIR=/data/outputs \
    STUDIO_RESULTS_DIR=/data/results \
    STUDIO_LOGS_DIR=/data/logs \
    STUDIO_MODELS_DIR=/data/models \
    STUDIO_BUNDLES_DIR=/data/bundles \
    STUDIO_HF_HOME=/data/models/hf_home \
    STUDIO_HF_DATASETS_CACHE=/data/hfds \
    STUDIO_HF_HUB_OFFLINE=0 \
    STUDIO_TRAIN_PYTHON=/opt/train-venv/bin/python \
    STUDIO_POLICY_DEVICE=cuda \
    STUDIO_TRAIN_NUM_WORKERS=8 \
    STUDIO_TRAIN_MAX_BATCH=256

VOLUME ["/data"]
EXPOSE 8700

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${STUDIO_PORT:-8700}/api/health" || exit 1

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["run"]
