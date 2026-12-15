# syntax=docker/dockerfile:1
# web — Build giao diện Next.js và chạy frontend bằng pnpm trên cổng 3000.
FROM node:22-alpine AS web
WORKDIR /web
ARG BACKEND_URL=http://backend:8000
ENV NEXT_TELEMETRY_DISABLED=1 BACKEND_URL=${BACKEND_URL}
COPY apps/ai-frontend/package.json apps/ai-frontend/pnpm-lock.yaml ./
RUN npm install -g pnpm@12.11.2 && pnpm install --frozen-lockfile
COPY apps/ai-frontend/ ./
RUN pnpm build
USER node
EXPOSE 3000
CMD ["pnpm","start"]

# cuda — Cài PyTorch CUDA và LeRobot vào /opt/train-venv. Các stage native-base, franka-smolvla-assets và backend kế thừa image này.
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04 AS cuda
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends python3-dev python3-venv build-essential pkg-config git curl ffmpeg libavformat-dev libavcodec-dev libavdevice-dev libavutil-dev libswscale-dev libswresample-dev libavfilter-dev && rm -rf /var/lib/apt/lists/*
ARG TORCH_VERSION=2.11.0
ARG TORCHVISION_VERSION=0.26.0
ARG LEROBOT_VERSION=0.6.1
COPY apps/Training-Management-Server/tools/install_lerobot.py /tmp/
RUN python3 -m venv /opt/train-venv && /opt/train-venv/bin/pip install --upgrade pip && /opt/train-venv/bin/pip install --index-url https://download.pytorch.org/whl/cu128 torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} && /opt/train-venv/bin/python /tmp/install_lerobot.py ${LEROBOT_VERSION} ${TORCH_VERSION} ${TORCHVISION_VERSION}

RUN /opt/train-venv/bin/pip install --no-cache-dir onnx onnxruntime onnxscript h5py
# native-base — Chuẩn bị uv, Python 3.11 và script install-native dùng chung cho bốn runtime bên dưới.
FROM cuda AS native-base
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
RUN apt-get update && apt-get install -y --no-install-recommends git-lfs && rm -rf /var/lib/apt/lists/*
RUN /opt/train-venv/bin/pip install --no-cache-dir uv==0.9.18 && ln -s /opt/train-venv/bin/uv /usr/local/bin/uv && uv python install 3.11
COPY apps/Training-Management-Server/tools/install_native_runtime.sh /usr/local/bin/install-native
RUN sed -i 's/\r$//' /usr/local/bin/install-native && chmod +x /usr/local/bin/install-native

# groot-runtime — Cài GR00T và công cụ chuyển đổi. Stage full lấy cả /opt/groot và /opt/groot-convert.
FROM native-base AS groot-runtime
RUN --mount=type=cache,id=p005-groot,target=/root/.cache/uv install-native groot
# openpi-runtime — Cài OpenPI cho π0 và π0.5 vào /opt/openpi để stage full sử dụng.
FROM native-base AS openpi-runtime
RUN --mount=type=cache,id=p005-openpi,target=/root/.cache/uv install-native openpi
# xiaomi-runtime — Cài môi trường Xiaomi Robotics-0 vào /opt/xiaomi để stage full sử dụng.
FROM native-base AS xiaomi-runtime
RUN --mount=type=cache,id=p005-xiaomi,target=/root/.cache/uv install-native xiaomi
# turbo-runtime — Cài môi trường TurboVLA vào /opt/turbovla để stage full sử dụng.
FROM native-base AS turbo-runtime
RUN --mount=type=cache,id=p005-turbo,target=/root/.cache/uv install-native turbovla

# franka-smolvla-assets — Tải USD của Franka FR3 và trọng số SmolVLA, kiểm SHA-256 của USD và model.safetensors trước khi backend sao chép.
FROM cuda AS franka-smolvla-assets
ARG SMOLVLA_REV=5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6
WORKDIR /opt/studio-assets
RUN set -eu; mkdir smolvla_base; \
    curl --fail --location --retry 3 -o fr3.usd \
      https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Robots/FrankaRobotics/FrankaFR3/fr3.usd; \
    for file in config.json model.safetensors policy_preprocessor.json policy_postprocessor.json \
        policy_preprocessor_step_5_normalizer_processor.safetensors policy_postprocessor_step_0_unnormalizer_processor.safetensors; do \
      curl --fail --location --retry 3 -o "smolvla_base/$file" \
        "https://huggingface.co/lerobot/smolvla_base/resolve/$SMOLVLA_REV/$file"; \
    done; \
    echo 'edd3be9975fa94a9add48a691d7daccb3725c8546d85272d528e36c16a2d2945  fr3.usd' | sha256sum -c -; \
    echo '7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb  smolvla_base/model.safetensors' | sha256sum -c -

# backend — Đóng gói API Studio và môi trường train LeRobot. Khi container khởi động, script bổ sung các asset còn thiếu vào volume /data.
FROM cuda AS backend
WORKDIR /app
ARG LEROBOT_VERSION=0.6.1
RUN /opt/train-venv/bin/pip install --no-cache-dir "lerobot[training]==${LEROBOT_VERSION}" \
    && /opt/train-venv/bin/python -c "import datasets, pyarrow, wandb; from lerobot.datasets.lerobot_dataset import LeRobotDataset"
RUN /opt/train-venv/bin/python -c "import av; from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy"
COPY --link --from=franka-smolvla-assets /opt/studio-assets /opt/studio-assets
# /data is a persistent bind mount. Publish complete assets there at startup.
COPY <<'PY' /opt/install-franka-assets.py
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil

assets = Path("/opt/studio-assets")
models = Path(os.environ["STUDIO_DATA_ROOT"]) / "models"
models.mkdir(parents=True, exist_ok=True)
base = models / "smolvla_base"
if not base.exists():
    with TemporaryDirectory(dir=models) as tmp:
        staged = shutil.copytree(assets / base.name, Path(tmp) / base.name)
        staged.rename(base)

design = Path(os.environ["STUDIO_ASSETS_ROOT"]) / "design" / "franka_fr3"
if (design / "franka_fr3.urdf").is_file() and not (design / "fr3.usd").exists():
    with TemporaryDirectory(dir=design) as tmp:
        usd = Path(tmp) / "fr3.usd"
        shutil.copyfile(assets / usd.name, usd)
        usd.rename(design / usd.name)
PY
ENV PATH=/opt/api/bin:$PATH PYTHONUNBUFFERED=1 APP_ENV=production \
    STUDIO_DB_PATH=/data/studio/catalog.db STUDIO_DATA_ROOT=/data STUDIO_ASSETS_ROOT=/data \
    STUDIO_DESIGN_DIR=/data/design STUDIO_DATASETS_DIR=/data/datasets/lerobot STUDIO_OUTPUTS_DIR=/data/outputs \
    STUDIO_MODELS_DIR=/data/models STUDIO_LOGS_DIR=/data/logs STUDIO_RESULTS_DIR=/data/results STUDIO_BUNDLES_DIR=/data/bundles \
    REVIEW_DB_PATH=/data/studio/review.db HF_HOME=/data/models/hf_home HF_DATASETS_CACHE=/data/hfds STUDIO_HF_HUB_OFFLINE=0 STUDIO_TRAIN_PYTHON=/opt/train-venv/bin/python
COPY requirements.txt ./
RUN python3 -m venv /opt/api && pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY scripts/colab_worker.py scripts/colab_worker.py
COPY apps/Training-Management-Server/backend/app/config.py apps/Training-Management-Server/backend/app/config.py
COPY apps/Training-Management-Server/backend/app/train_configs/ apps/Training-Management-Server/backend/app/train_configs/
COPY prompts/ prompts/
COPY eval_protocols/ eval_protocols/
COPY apps/Training-Management-Server/scripts/ apps/Training-Management-Server/scripts/
RUN useradd -m studio && mkdir -p /data && chown studio:studio /data
USER studio
EXPOSE 8000
HEALTHCHECK CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["sh","-ec","mkdir -p /data/design /data/datasets/lerobot /data/outputs /data/results /data/logs /data/models /data/bundles /data/studio; python /opt/install-franka-assets.py; if [ ! -e \"$STUDIO_DB_PATH\" ]; then python -m src.services.studio_init_db --reindex; fi; exec uvicorn src.main:app --host 0.0.0.0 --port 8000"]

# full — Image backend triển khai trên A100. Kế thừa API và LeRobot, rồi ghép Python của uv cùng bốn runtime GR00T, OpenPI, Xiaomi và TurboVLA.
FROM backend AS full
USER root
RUN apt-get update && apt-get install -y --no-install-recommends ninja-build && rm -rf /var/lib/apt/lists/*
USER studio
COPY --link --from=native-base /opt/uv-python /opt/uv-python
COPY --link --from=groot-runtime /opt/groot /opt/groot
COPY --link --from=groot-runtime /opt/groot-convert /opt/groot-convert
COPY --link --from=openpi-runtime /opt/openpi /opt/openpi
COPY --link --from=xiaomi-runtime /opt/xiaomi /opt/xiaomi
COPY --link --from=turbo-runtime /opt/turbovla /opt/turbovla
ENV STUDIO_GROOT_REPO=/opt/groot STUDIO_GROOT_PYTHON=/opt/groot/.venv/bin/python STUDIO_GROOT_CONVERT_PYTHON=/opt/groot-convert/bin/python \
    STUDIO_OPENPI_REPO=/opt/openpi STUDIO_OPENPI_PYTHON=/opt/openpi/.venv/bin/python \
    STUDIO_XIAOMI_REPO=/opt/xiaomi/xr0 STUDIO_XIAOMI_PYTHON=/opt/xiaomi/.venv/bin/python \
    STUDIO_TURBOVLA_PYTHON=/opt/turbovla/.venv/bin/python
RUN ninja --version && "$STUDIO_XIAOMI_PYTHON" -c "import decord, hydra, lightning, mmengine; from deepspeed.ops.op_builder import FusedAdamBuilder; assert FusedAdamBuilder().is_compatible()"
