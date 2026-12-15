# syntax=docker/dockerfile:1
# =============================================================================
# Multi-stage Dockerfile tối ưu cho GraspTransfer (P-005)
#
# Targets:
#   - backend : FastAPI + LangGraph AI backend (2-stage: backend-builder -> backend)
#   - web     : Next.js standalone frontend (3-stage: web-deps -> web-builder -> web)
#
# Lưu ý: Training GPU chạy độc lập qua GPU Runner (Dockerfile.runner, ADR-020).
# =============================================================================

# -----------------------------------------------------------------------------
# FRONTEND — Stage 1: web-deps (cài dependencies từ lockfile, tối ưu layer cache)
# -----------------------------------------------------------------------------
FROM node:22-alpine AS web-deps
WORKDIR /web
ENV NEXT_TELEMETRY_DISABLED=1

RUN corepack enable && corepack prepare pnpm@12.11.2 --activate
COPY apps/ai-frontend/package.json apps/ai-frontend/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile

# -----------------------------------------------------------------------------
# FRONTEND — Stage 2: web-builder (build Next.js standalone)
# -----------------------------------------------------------------------------
FROM web-deps AS web-builder
COPY apps/ai-frontend/ ./
RUN pnpm build

# -----------------------------------------------------------------------------
# FRONTEND — Stage 3: web (runtime tối gọn, không mang pnpm / devDependencies)
# -----------------------------------------------------------------------------
FROM node:22-alpine AS web
WORKDIR /web

ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    HOSTNAME=0.0.0.0 \
    PORT=3000 \
    BACKEND_URL=http://backend:8000

COPY --from=web-builder --chown=node:node /web/public ./public
COPY --from=web-builder --chown=node:node /web/.next/standalone ./
COPY --from=web-builder --chown=node:node /web/.next/static ./.next/static

USER node
EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD wget -qO- "http://127.0.0.1:${PORT:-3000}/" >/dev/null || exit 1

# Chạy trực tiếp `node server.js` làm PID 1 để nhận SIGTERM gọn khi `docker stop`.
CMD ["node", "server.js"]

# -----------------------------------------------------------------------------
# BACKEND — Stage 1: backend-builder (cài pip dependencies vào /opt/venv)
# -----------------------------------------------------------------------------
FROM python:3.11-slim AS backend-builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt ./
RUN pip install -r requirements.txt

# -----------------------------------------------------------------------------
# BACKEND — Stage 2: backend (runtime tối gọn, không apt/curl/git/pip cache)
# -----------------------------------------------------------------------------
FROM python:3.11-slim AS backend

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    APP_ENV=production \
    PORT=8000 \
    STUDIO_HOME=/data \
    HF_HOME=/data/models/hf_home \
    HF_DATASETS_CACHE=/data/hfds

RUN groupadd --system --gid 1000 studio \
    && useradd --system --uid 1000 --gid studio --no-create-home studio \
    && mkdir -p /data \
    && chown studio:studio /data

WORKDIR /app

COPY --from=backend-builder /opt/venv /opt/venv
COPY --chown=studio:studio src/ src/
COPY --chown=studio:studio scripts/gpu_runner.py scripts/gpu_runner.py
COPY --chown=studio:studio scripts/jetson_bench.py scripts/jetson_bench.py
COPY --chown=studio:studio scripts/colab_worker.py scripts/colab_worker.py
COPY --chown=studio:studio prompts/ prompts/
COPY --chown=studio:studio eval_protocols/ eval_protocols/
COPY --chown=studio:studio apps/Training-Management-Server/backend/app/config.py apps/Training-Management-Server/backend/app/config.py
COPY --chown=studio:studio apps/Training-Management-Server/backend/app/train_configs/ apps/Training-Management-Server/backend/app/train_configs/
COPY --chown=studio:studio apps/Training-Management-Server/scripts/ apps/Training-Management-Server/scripts/

USER studio
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8000'), timeout=3)" || exit 1

# `exec` thay shell bằng uvicorn -> PID 1 nhận SIGTERM trực tiếp; hỗ trợ ${PORT} cho Render/Railway.
CMD ["sh", "-ec", "mkdir -p \"$STUDIO_HOME/design\" \"$STUDIO_HOME/studio\"; if [ ! -e \"$STUDIO_HOME/studio.db\" ]; then python -m src.services.studio_init_db --reindex; fi; exec uvicorn src.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WEB_CONCURRENCY:-1} --timeout-graceful-shutdown 8"]
