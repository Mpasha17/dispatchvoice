# syntax=docker/dockerfile:1
# DispatchVoice production image: core engine + streaming voice pipeline + web UI.
# Build from the repository root:  docker build -f docker/Dockerfile -t dispatchvoice .

FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && \
    pip install . "fastapi>=0.110" "uvicorn[standard]>=0.29" "python-multipart>=0.0.9" \
        "edge-tts>=6.1" "onnxruntime>=1.17" "websockets>=12"

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    DISPATCHVOICE_DB=/data/dispatchvoice.db \
    DISPATCHVOICE_STT=mock \
    DISPATCHVOICE_TTS=local \
    PORT=8000
# ffmpeg: audio decoding/resampling for uploaded or browser audio; curl: healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl && \
    rm -rf /var/lib/apt/lists/* && \
    useradd --create-home --uid 10001 dv && mkdir -p /data && chown dv:dv /data
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=dv:dv eval_data ./eval_data
USER dv
EXPOSE 8000
VOLUME ["/data"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/readyz || exit 1
CMD ["uvicorn", "dispatchvoice.web.server:app", "--host", "0.0.0.0", "--port", "8000"]
