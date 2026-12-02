#!/usr/bin/env bash
# Serve the frozen 4-bit Qwen model through one local vLLM process on GPU 0.
#
#   scripts/serve.sh {start|stop|restart|status|wait [timeout_s]}
#
# A single vLLM engine continuously batches all controller requests. Running
# multiple engines on one 24 GB GPU duplicates model weights and KV caches.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

MODEL="${NOESIS_MODEL:-${NOESIS_LLM_MODEL:-Qwen/Qwen2.5-14B-Instruct-AWQ}}"
SERVED="${NOESIS_SERVED_MODEL:-$MODEL}"
PORT="${NOESIS_VLLM_PORT:-8001}"
MAX_LEN="${NOESIS_VLLM_MAX_LEN:-8192}"
GPU_UTIL="${NOESIS_VLLM_GPU_UTIL:-0.78}"
MAX_SEQS="${NOESIS_VLLM_MAX_SEQS:-12}"
BLOCK_SIZE="${NOESIS_VLLM_BLOCK_SIZE:-16}"
API_KEY="${NOESIS_LLM_API_KEY:-local-noesis}"
VLLM="${NOESIS_VENV:-$HOME/.venvs/myenv}/bin/vllm"
# vLLM 0.34.0 can resolve a CUDA 13.5 nvcc beside Torch's CUDA 13.0
# headers; FlashInfer then fails its first JIT compile. Native sampling is
# the stable default until the vLLM dependency pin is corrected.
export VLLM_USE_FLASHINFER_SAMPLER="${NOESIS_VLLM_USE_FLASHINFER_SAMPLER:-0}"
PIDFILE="logs/vllm-${PORT}.pid"
LOGFILE="logs/vllm-${PORT}.log"

healthy() {
  curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1
}

require_gpu() {
  command -v nvidia-smi >/dev/null 2>&1 || {
    echo "error: nvidia-smi is required for vLLM serving" >&2; exit 1;
  }
  nvidia-smi -i 0 --query-gpu=name --format=csv,noheader >/dev/null 2>&1 || {
    echo "error: CUDA GPU 0 is unavailable" >&2; exit 1;
  }
}

start() {
  [ -x "$VLLM" ] || {
    echo "error: vllm not found; run scripts/setup.sh" >&2; exit 1;
  }
  require_gpu
  if healthy; then
    echo "vLLM on GPU 0 port $PORT is already healthy"
    return
  fi
  echo "starting one vLLM service model=$SERVED gpu=0 port=$PORT"
  CUDA_VISIBLE_DEVICES=0 VLLM_API_KEY="$API_KEY" nohup "$VLLM" serve "$MODEL" \
    --host 127.0.0.1 --port "$PORT" \
    --served-model-name "$SERVED" \
    --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-num-seqs "$MAX_SEQS" \
    --block-size "$BLOCK_SIZE" \
    --enable-prefix-caching \
    --disable-log-requests \
    >"$LOGFILE" 2>&1 &
  echo $! >"$PIDFILE"
  echo "log: $ROOT/$LOGFILE"
}

stop() {
  [ -e "$PIDFILE" ] || return
  local pid
  pid="$(cat "$PIDFILE")"
  if kill -0 "$pid" 2>/dev/null; then
    echo "stopping vLLM pid $pid"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$PIDFILE"
}

status() {
  if healthy; then echo "port $PORT: healthy"; else echo "port $PORT: down"; fi
}

wait_ready() {
  local timeout="${1:-900}" waited=0
  echo "waiting for vLLM on port $PORT"
  while ! healthy; do
    if [ "$waited" -ge "$timeout" ]; then
      echo "error: timeout after ${timeout}s; see $LOGFILE" >&2
      return 1
    fi
    sleep 5
    waited=$((waited + 5))
  done
  echo "vLLM is healthy"
}

case "${1:-start}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) status ;;
  wait) wait_ready "${2:-900}" ;;
  *) echo "usage: $0 {start|stop|restart|status|wait [timeout_s]}" >&2; exit 2 ;;
esac
