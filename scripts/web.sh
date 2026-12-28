#!/usr/bin/env bash
# Live ALFWorld app only; does not start training or substitute an agent.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${NOESIS_VENV:-$HOME/.venvs/myenv}/bin/python"
if [ ! -x "$PYTHON" ]; then
  echo "Missing myenv interpreter: $PYTHON" >&2
  exit 1
fi
if [ ! -f web/dist/index.html ]; then
  echo "Build the UI first: cd web && npm ci && npm run build" >&2
  exit 1
fi
exec "$PYTHON" -u -m memory_rl.web --host 127.0.0.1 --port "${NOESIS_WEB_PORT:-8080}"
