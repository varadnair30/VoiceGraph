# Stage 8 — the VoiceGraph API (FastAPI + the graph + browser voice), for docker-compose.yml.
#
# Build context: the repo root. Your .env, data/ and local state never go into the image
# (.dockerignore); docker-compose.yml passes them in when the container starts.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv

# OpenCV (RapidOCR's image handling) needs libGL + glib; sounddevice needs PortAudio
# just to import — the server never opens a microphone, but the voice code imports it.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libportaudio2 \
 && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first: this layer is reused until uv.lock changes. uv's download cache
# lives in a BUILD cache mount, not in the image (left in, it doubled the layer: 1.2 GB
# for 609 MB of packages) — and makes rebuilds faster.
COPY pyproject.toml uv.lock README.md .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY backend ./backend
# Fail the BUILD, not the first upload, if a native library is missing.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev \
 && python -c "import cv2, onnxruntime, sounddevice, rapidocr_onnxruntime, psycopg, app.api.server"

# Not root. Only the folders the app writes to are its own (data/ and .voicegraph/
# are mounted over them); the virtualenv stays read-only.
RUN useradd --create-home --uid 10001 voicegraph \
 && mkdir -p data .voicegraph \
 && chown voicegraph:voicegraph data .voicegraph
USER voicegraph

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# The same entry point as on your machine; API_HOST=0.0.0.0 comes from docker-compose.yml.
CMD ["python", "backend/scripts/serve.py"]
