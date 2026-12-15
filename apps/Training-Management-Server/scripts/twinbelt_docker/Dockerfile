# TwinBelt data generation: Isaac Sim 6.0.1 (same version as the Windows PC) + scripts + robot + shop scene.
ARG ISAAC_IMAGE=nvcr.io/nvidia/isaac-sim:6.0.1
FROM ${ISAAC_IMAGE}
USER root
COPY --chown=1234:1234 P-005 /work
COPY --chown=1234:1234 run.py /work/run.py
RUN mkdir -p /out /isaac-sim/.cache /isaac-sim/.nv/ComputeCache /isaac-sim/.nvidia-omniverse/logs \
        /isaac-sim/.local/share/ov/data \
    && chown 1234:1234 /work /out \
    && chown -R 1234:1234 /isaac-sim/.cache /isaac-sim/.nv /isaac-sim/.nvidia-omniverse /isaac-sim/.local
ENV ACCEPT_EULA=Y PRIVACY_CONSENT=N ISAAC_PYTHON=/isaac-sim/python.sh PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
USER 1234:1234
HEALTHCHECK NONE
WORKDIR /work
ENTRYPOINT ["/isaac-sim/python.sh", "/work/run.py"]
