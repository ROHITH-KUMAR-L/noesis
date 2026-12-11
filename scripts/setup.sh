#!/usr/bin/env bash
# One-shot cloud setup for the ALFWorld + frozen-LLM PPO study (plan.md §7 Phases 3/8).
#
#   scripts/setup.sh                      # install, download data, prefetch, serve
#   scripts/setup.sh --no-serve           # install + data only
#   scripts/setup.sh --no-serve --no-install
#
# Target box: one 24 GB GPU (Qwen2.5-14B-Instruct-AWQ fits with room for the
# vLLM KV cache and the small CUDA PPO controller). Everything here is
# idempotent: re-running is safe and skips work that
# is already done.
#
# Secrets: an optional Hugging Face token is read with `read -s` when supplied;
# it is never written to a tracked file. Public models and ALFWorld downloads
# work without a token. `.env` is gitignored and mode 600.
#
# Expected wall time on a fresh 24 GB GPU box with a fast link:
#   pip install (torch + vllm)  ~10-15 min
#   ALFWorld data               ~5-10 min   (2.1 GB, text-only; MaskRCNN removed)
#   model weights (15 GB)       ~5-15 min
#   vLLM first start            ~3-5 min    (CUDA graphs + weight load)
#   total                       ~25-45 min
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV="${NOESIS_VENV:-$HOME/.venvs/myenv}"
DATA_DIR="${NOESIS_DATA_DIR:-$HOME/.cache/alfworld}"
MODEL="${NOESIS_MODEL:-Qwen/Qwen2.5-14B-Instruct-AWQ}"
BASE_PORT="${NOESIS_VLLM_PORT:-8001}"
DO_INSTALL=1
DO_DATA=1
DO_SERVE=1

usage() {
  cat <<'EOF'
usage: scripts/setup.sh [options]
  --venv PATH        virtualenv directory (default $HOME/.venvs/myenv)
  --data-dir PATH    ALFWorld data directory (default ~/.cache/alfworld)
  --model ID         Hugging Face model id (default Qwen/Qwen2.5-14B-Instruct-AWQ)
  --no-install       skip pip install (assume the venv is ready)
  --no-data          skip the ALFWorld download
  --no-serve         do not start vLLM
  -h, --help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --venv) VENV="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --no-install) DO_INSTALL=0; shift ;;
    --no-data) DO_DATA=0; shift ;;
    --no-serve) DO_SERVE=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

log() { printf '\n=== %s ===\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

# --- preflight ---------------------------------------------------------------
log "preflight"
command -v curl >/dev/null || die "curl is required"
PYTHON_BIN="$(command -v python3.11 || true)"
[ -n "$PYTHON_BIN" ] || die "python3.11 not found; install it (e.g. apt-get install python3.11 python3.11-venv)"
command -v g++ >/dev/null || die "g++ is required (fast-downward-textworld builds from source)"
command -v make >/dev/null || die "make is required (fast-downward-textworld builds from source)"

if command -v nvidia-smi >/dev/null; then
  GPU_OUT="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null)" || die "nvidia-smi failed; check CUDA driver"
  GPU_COUNT="$(printf '%s\n' "$GPU_OUT" | sed '/^$/d' | wc -l | tr -d ' ')"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  DRIVER_MAJOR="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)"
  [ "${DRIVER_MAJOR:-0}" -ge 550 ] || echo "warning: driver ${DRIVER_MAJOR}.x is older than 550; vLLM may refuse to start"
else
  die "nvidia-smi not found; the real training workflow requires one CUDA GPU"
fi
[ "$GPU_COUNT" -ge 1 ] || die "no CUDA GPU found; the real training workflow requires one"
if [ "$GPU_COUNT" -gt 1 ]; then
  echo "note: found $GPU_COUNT GPUs; this study intentionally serves only GPU 0"
fi

SHM_MB="$(df -m /dev/shm 2>/dev/null | awk 'NR==2 {print $2}')"
if [ -n "${SHM_MB:-}" ] && [ "$SHM_MB" -lt 4096 ]; then
  echo "warning: /dev/shm is ${SHM_MB} MB; add --shm-size=8g to docker run if you containerise serving"
fi

FREE_GB="$(df -BG "$ROOT" | awk 'NR==2 {gsub("G","",$4); print $4}')"
[ "${FREE_GB:-0}" -ge 30 ] || echo "warning: only ${FREE_GB} GB free under $ROOT; weights+data need ~25 GB"

curl -fsS --max-time 15 https://huggingface.co >/dev/null || die "cannot reach huggingface.co"
curl -fsS --max-time 15 https://pypi.org >/dev/null || die "cannot reach pypi.org"

# --- credentials -------------------------------------------------------------
# The default Qwen and controller repositories are public. A token remains
# supported for gated/private artifacts, but an interactive prompt would make
# unattended fresh-VM setup impossible.
if [ -n "${HF_TOKEN:-}" ]; then
  export HF_TOKEN
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
else
  echo "HF_TOKEN not set; continuing with public Hugging Face artifacts"
fi
export HF_HUB_ENABLE_HF_TRANSFER=1

# --- virtualenv + dependencies ----------------------------------------------
if [ ! -x "$VENV/bin/python" ]; then
  log "creating virtualenv $VENV"
  "$PYTHON_BIN" -m venv "$VENV"
fi
export PATH="$VENV/bin:$PATH"

if [ "$DO_INSTALL" = "1" ]; then
  log "installing project + extras into $VENV (torch, vllm, alfworld, transformers)"
  "$VENV/bin/python" -m pip install --upgrade pip wheel setuptools
  # CPU-only boxes cannot use the CUDA wheel; let pip resolve it normally on GPU boxes.
  EXTRAS="rl,hf,envs,artifacts,serve"
  # shellcheck disable=SC2086
  "$VENV/bin/python" -m pip install -e ".[${EXTRAS}]" "huggingface_hub[hf_transfer]"
fi

# --- ALFWorld data -----------------------------------------------------------
if [ "$DO_DATA" = "1" ]; then
  if [ -d "$DATA_DIR/json_2.1.1" ] && [ -d "$DATA_DIR/logic" ]; then
    log "ALFWorld data already present in $DATA_DIR"
  else
    log "downloading ALFWorld data into $DATA_DIR (~2.1 GB text-only)"
    "$VENV/bin/alfworld-download" --data-dir "$DATA_DIR"
    # MaskRCNN detector is only used by the THOR (visual) env, which this study
    # never runs. Removing it keeps the setup small; the text split is unaffected.
    rm -f "$DATA_DIR"/detectors/mrcnn_alfred_objects_sep13_004.pth
  fi
  [ -d "$DATA_DIR/json_2.1.1/train" ] || die "missing $DATA_DIR/json_2.1.1/train"
  [ -d "$DATA_DIR/json_2.1.1/valid_unseen" ] || die "missing $DATA_DIR/json_2.1.1/valid_unseen"
fi

# --- tokenizer + weights (fail here, not 10 minutes into training) -----------
log "verifying the HF tokenizer and its chat template"
ALFWORLD_DATA="$DATA_DIR" "$VENV/bin/python" - "$MODEL" <<'PY'
import sys
from memory_rl.memory import build_tokenizer
tok = build_tokenizer(f"hf:{sys.argv[1]}")
check = getattr(tok, "verify_prefix_stability", None)
if check is not None:
    check()
n = tok.count("Observation: you arrive at cabinet 1.")
print(f"tokenizer ok: {tok.name} (sample={n} tokens)")
PY

if [ "$GPU_COUNT" -gt 0 ]; then
  log "prefetching model weights $MODEL (the first vLLM start otherwise downloads them)"
  "$VENV/bin/python" - "$MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
path = snapshot_download(sys.argv[1])
print("weights ready:", path)
PY
fi

# --- .env (gitignored, mode 600) --------------------------------------------
if [ ! -f .env ]; then
  log "writing .env with the single local endpoint"
  umask 077
  cat > .env <<EOF
# Generated by scripts/setup.sh. Gitignored; never commit.
NOESIS_LLM_BASE_URL=http://127.0.0.1:${BASE_PORT}/v1
NOESIS_LLM_API_KEY=$(openssl rand -hex 24 2>/dev/null || echo "local-noesis")
NOESIS_LLM_MODEL=${MODEL}
NOESIS_LLM_MAX_CALLS=2000000
NOESIS_LLM_TIMEOUT_S=180
NOESIS_LLM_MAX_RETRIES=3
EOF
  chmod 600 .env
else
  echo ".env exists; leaving it untouched (edit it if the model or ports changed)"
fi

# --- serve -------------------------------------------------------------------
if [ "$DO_SERVE" = "1" ]; then
  log "starting the single vLLM service on GPU 0"
  NOESIS_MODEL="$MODEL" scripts/serve.sh start
  scripts/serve.sh wait 1200
  log "verifying one completion through the endpoint"
  # shellcheck disable=SC1091
  . ./.env
  curl -fsS --max-time 120 "http://127.0.0.1:${BASE_PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer ${NOESIS_LLM_API_KEY}" \
    -d "{\"model\":\"${NOESIS_LLM_MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: ready\"}],\"max_tokens\":8,\"temperature\":0}" \
    | "$VENV/bin/python" -c 'import json,sys; b=json.load(sys.stdin); print("endpoint ok:", b["choices"][0]["message"]["content"].strip())'
fi

log "done"
cat <<EOF
Next:
  source ${VENV}/bin/activate            # or use ${VENV}/bin/python directly
  scripts/training.sh                    # gate -> pilot -> sweep -> main -> final eval
Estimated training time is printed by scripts/training.sh (it depends on measured throughput).
EOF
