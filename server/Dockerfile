# TurnPro companion server image.
#
# CPU by default. For NVIDIA GPUs, build on a Debian/Ubuntu CUDA runtime base:
#   docker build --build-arg BASE_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04 server/
# If the base has no python3, it is installed with apt (Python >= 3.10 needed).
#
# The reconstruction engine (turnpro-companion from cli/) is installed
# separately: pass its pip spec in ENGINE_PIP_SPEC, or extend this image.
# Model weights are never baked in; mount them at /weights.

ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ARG ENGINE_PIP_SPEC=""

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH=/opt/venv/bin:$PATH \
    TURNPRO_SERVER_HOST=0.0.0.0 \
    TURNPRO_SERVER_PORT=8780 \
    TURNPRO_WORK_DIR=/data \
    TURNPRO_WEIGHTS_DIR=/weights

RUN if ! command -v python3 >/dev/null || ! python3 -c "import venv, ensurepip" 2>/dev/null; then \
      apt-get update \
      && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3 python3-venv \
      && rm -rf /var/lib/apt/lists/*; \
    fi \
 && python3 -m venv /opt/venv

RUN useradd --system --create-home --uid 10001 turnpro \
 && mkdir -p /data /weights /opt/turnpro-server \
 && chown turnpro:turnpro /data

COPY pyproject.toml README.md /opt/turnpro-server/
COPY src /opt/turnpro-server/src
RUN pip install /opt/turnpro-server \
 && if [ -n "$ENGINE_PIP_SPEC" ]; then pip install "$ENGINE_PIP_SPEC"; fi

USER turnpro
VOLUME ["/data"]
EXPOSE 8780

# The server refuses to start on 0.0.0.0 without TURNPRO_API_TOKEN.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python3 -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/v1/health' % os.environ['TURNPRO_SERVER_PORT'], timeout=4)"

ENTRYPOINT ["turnpro-companion-server"]
