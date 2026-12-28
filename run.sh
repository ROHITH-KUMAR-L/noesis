#!/usr/bin/env bash
# Rebuild and launch the Noesis live ALFWorld website on a fresh Ubuntu GPU VM.
#
# This is intentionally a serving/bootstrap script only. It never runs
# training or benchmark evaluation.
#
# Usage:
#   HF_TOKEN=... ./run.sh
#
# Optional overrides:
#   NOESIS_VENV, NOESIS_DATA_DIR, NOESIS_MODEL, NOESIS_HUB_REPO,
#   NOESIS_VLLM_PORT, NOESIS_WEB_PORT
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

VENV="${NOESIS_VENV:-$HOME/.venvs/myenv}"
DATA_DIR="${NOESIS_DATA_DIR:-$HOME/.cache/alfworld}"
MODEL="${NOESIS_MODEL:-Qwen/Qwen2.5-14B-Instruct-AWQ}"
HUB_REPO="${NOESIS_HUB_REPO:-rohithkumarl/noesis}"
CHECKPOINTS="$ROOT/results/alfworld_14b_actions_v1/sweep"
HUB_STAGE="${NOESIS_HUB_STAGE:-$HOME/.cache/noesis-controller-hub}"

log() { printf '\n=== %s ===\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

as_root() {
  if [ "$(id -u)" -eq 0 ]; then
    "$@"
  elif command -v sudo >/dev/null 2>&1; then
    sudo "$@"
  else
    die "root privileges or sudo are required to install system packages"
  fi
}

install_system_packages() {
  local packages=(curl ca-certificates git build-essential g++ make openssl)
  if ! command -v apt-get >/dev/null 2>&1; then
    die "this bootstrap currently supports Ubuntu/Debian GPU VMs only"
  fi
  log "installing system prerequisites"
  as_root apt-get update
  as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y "${packages[@]}"
  ensure_node
}

ensure_node() {
  local major=0
  if command -v node >/dev/null 2>&1; then
    major="$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)"
  fi
  if [ "$major" -ge 18 ] && command -v npm >/dev/null 2>&1; then
    return
  fi

  log "installing user-local Node.js 20 for the Vite web build"
  local nvm_dir="${NVM_DIR:-$HOME/.nvm}"
  export NVM_DIR="$nvm_dir"
  if [ ! -s "$NVM_DIR/nvm.sh" ]; then
    curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash
  fi
  # shellcheck disable=SC1090
  . "$NVM_DIR/nvm.sh"
  nvm install 20
  nvm alias default 20
  nvm use 20
}

ensure_python311() {
  if command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3.11)"
    if "$PYTHON_BIN" -c 'import sys; raise SystemExit(sys.version_info.releaselevel != "final")'; then
      export PATH="$(dirname "$PYTHON_BIN"):$PATH"
      return
    fi
    echo "found non-final Python $("$PYTHON_BIN" --version 2>&1); installing stable Python 3.11"
  fi

  log "installing Python 3.11"
  if as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y \
      python3.11 python3.11-venv python3.11-dev; then
    PYTHON_BIN="$(command -v python3.11)"
    if "$PYTHON_BIN" -c 'import sys; raise SystemExit(sys.version_info.releaselevel != "final")'; then
      export PATH="$(dirname "$PYTHON_BIN"):$PATH"
      return
    fi
    echo "apt provided non-final Python; using an isolated stable Python instead"
  fi

  # Ubuntu images whose repository does not contain 3.11 use uv's official
  # CPython download instead of changing the system Python.
  log "Ubuntu repositories lack Python 3.11; downloading an isolated CPython"
  local uv_bin="$HOME/.local/bin/uv"
  if [ ! -x "$uv_bin" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  "$uv_bin" python install 3.11
  local uv_python
  uv_python="$("$uv_bin" python find 3.11)"
  PYTHON_BIN="$uv_python"
  export PATH="$(dirname "$PYTHON_BIN"):$PATH"
}

check_gpu() {
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi is missing; use an NVIDIA GPU VM"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  local gpu_count
  gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
  [ "$gpu_count" -ge 1 ] || die "no NVIDIA GPU detected"
}

download_controllers() {
  log "downloading frozen ALFWorld controllers from Hugging Face: $HUB_REPO"
  mkdir -p "$HUB_STAGE" "$CHECKPOINTS"
  "$VENV/bin/python" - "$HUB_REPO" "$HUB_STAGE" "$CHECKPOINTS" <<'PY'
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

repo, stage_name, destination_name = sys.argv[1:]
stage = Path(stage_name)
destination = Path(destination_name)
snapshot_download(
    repo_id=repo,
    local_dir=stage,
    allow_patterns=[
        "runs/alfworld_14b_actions_v1/ppo_*_sweep/best.pt",
        "runs/alfworld_14b_actions_v1/ppo_*_sweep/history.json",
    ],
)
source_root = stage / "runs/alfworld_14b_actions_v1"
found = 0
for source in sorted(source_root.glob("ppo_*_sweep")):
    if (source / "best.pt").is_file() and (source / "history.json").is_file():
        target = destination / source.name
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / "best.pt", target / "best.pt")
        shutil.copy2(source / "history.json", target / "history.json")
        found += 1
if found == 0:
    raise SystemExit(f"no complete ALFWorld sweep checkpoints found in {repo}")
print(f"installed {found} controller checkpoints in {destination}")
PY
}

cleanup() {
  if [ "${NOESIS_KEEP_VLLM:-0}" != "1" ]; then
    scripts/serve.sh stop >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

install_system_packages
ensure_python311
check_gpu

log "creating Python 3.11 virtual environment at $VENV"
if [ ! -x "$VENV/bin/python" ]; then
  "$PYTHON_BIN" -m venv "$VENV"
fi
export PATH="$VENV/bin:$PATH"

log "installing Noesis serving dependencies"
"$VENV/bin/python" -m pip install --upgrade pip wheel setuptools
"$VENV/bin/python" -m pip install -e ".[rl,hf,envs,artifacts,serve]" "huggingface_hub[hf_transfer]"

log "installing ALFWorld data and downloading the Qwen model"
NOESIS_VENV="$VENV" NOESIS_DATA_DIR="$DATA_DIR" NOESIS_MODEL="$MODEL" \
  scripts/setup.sh --no-serve --venv "$VENV" --data-dir "$DATA_DIR" --model "$MODEL"

download_controllers

log "building the web interface"
(
  cd web
  npm ci
  npm run build
)

export ALFWORLD_DATA="$DATA_DIR"
export NOESIS_CHECKPOINTS="$CHECKPOINTS"
export NOESIS_VENV="$VENV"

log "starting vLLM on http://127.0.0.1:${NOESIS_VLLM_PORT:-8001}"
NOESIS_MODEL="$MODEL" scripts/serve.sh start
scripts/serve.sh wait 1200

log "starting the Noesis website on http://127.0.0.1:${NOESIS_WEB_PORT:-8080}"
printf '%s\n' "Open an SSH tunnel from your laptop:"
printf '%s\n' "  ssh -N -L 18080:127.0.0.1:${NOESIS_WEB_PORT:-8080} ubuntu@YOUR_VM_IP"
printf '%s\n' "Then open http://127.0.0.1:18080"
scripts/web.sh
