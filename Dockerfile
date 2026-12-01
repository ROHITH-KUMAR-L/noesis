# CPU-only demo image: serves the Noesis web UI and its FastAPI endpoints.
# Training and the vLLM service are deliberately out of scope (see compose).
#
#   docker build -t noesis:0.1.0 .
#   docker run --rm -p 127.0.0.1:8080:8080 noesis:0.1.0

FROM ghcr.io/astral-sh/uv:0.13.1 AS uv

# --- ui ----------------------------------------------------------------------
# The Vite bundle is built once and copied into the runtime image; node never
# ships and node_modules never reach a layer.
FROM node:22-slim AS ui
WORKDIR /ui
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# --- builder -----------------------------------------------------------------
FROM python:3.11-slim-bookworm AS builder
COPY --from=uv /uv /uvx /bin/

ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src

# CPU-only torch keeps the image small; the demo never trains.
RUN uv venv --python /usr/local/bin/python /opt/venv \
 && uv pip install --python /opt/venv/bin/python "torch>=2.4" \
      --index-url https://download.pytorch.org/whl/cpu \
 && uv pip install --python /opt/venv/bin/python ".[web]" \
 && rm -rf /opt/venv/lib/python3.11/site-packages/torch/test \
           /opt/venv/lib/python3.11/site-packages/torch/include \
 && find /opt/venv -name __pycache__ -type d -prune -exec rm -rf {} +

# --- runtime -----------------------------------------------------------------
FROM python:3.11-slim-bookworm AS runtime

# uid/gid 1000 matches the host user for the read-only bind mounts.
RUN groupadd --gid 1000 app \
 && useradd --uid 1000 --gid 1000 --create-home --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NOESIS_ROOT=/app \
    NOESIS_CONFIG_DIR=/app/configs

RUN mkdir -p /app /home/app/.cache \
 && chown -R app:app /app /home/app

WORKDIR /app
# Committed toy policies/summary make the demo work without any GPU or model.
COPY --chown=app:app demo ./demo
COPY configs ./configs
COPY --from=ui /ui/dist ./web/dist
RUN chmod -R a+rX /app/demo /app/configs /app/web

USER app

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/api/meta', timeout=3)"

CMD ["python", "-m", "memory_rl.web", "--host", "0.0.0.0", "--port", "8080"]
