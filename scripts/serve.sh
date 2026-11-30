#!/usr/bin/env bash
# Serve the frozen LLM with one vLLM replica per GPU.
#
#   scripts/serve.sh start     # start replicas that are not already up
#   scripts/serve.sh stop
#   scripts/serve.sh restart
#   scripts/serve.sh status
#   scripts/serve.sh wait      # block until every replica answers /health
#
# One replica per GPU (no tensor parallelism): 7B fits in 24 GB, and N replicas
# give N x the concurrent sequences, which is what 24-48 episode rollouts need.
# The client spreads requests across replicas via NOESIS_LLM_BASE_URLS.
#
# Config comes from .env (gitignored) and MAY be overridden by the environment:
#   NOESIS_MODEL, NOESIS_SERVED_MODEL, NOESIS_VLLM_PORT (first port),
#   NOESIS_VLLM_MAX_LEN, NOESIS_VLLM_GPU_UTIL, NOESIS_VLLM_MAX_SEQS,
#   NOESIS_LLM_API_KEY.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

# Load .env without exporting comments/blanks; never echo secret values.
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

MODEL="${NOESIS_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
SERVED="${NOESIS_SERVED_MODEL:-$MODEL}"
BASE_PORT="${NOESIS_VLLM_PORT:-8001}"
MAX_LEN="${NOESIS_VLLM_MAX_LEN:-12288}"
GPU_UTIL="${NOESIS_VLLM_GPU_UTIL:-0.90}"
MAX_SEQS="${NOESIS_VLLM_MAX_SEQS:-32}"
API_KEY="${NOESIS_LLM_API_KEY:-local-noesis}"

gpu_ids() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo 0
    return
  fi
  nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' ' || echo 0
}

port_for_index() { echo $((BASE_PORT + $1)); }

healthy() {
  curl -fsS --max-time 3 "http://127.0.0.1:$1/health" >/dev/null 2>&1
}

start() {
  if ! command -v vllm >/dev/null 2>&1; then
    echo "vllm not found; run scripts/setup.sh (or pip install -e '.[serve]')" >&2
    exit 1
  fi
  local i=0
  for gpu in $(gpu_ids); do
    local port; port="$(port_for_index "$i")"
    if healthy "$port"; then
      echo "replica on GPU $gpu :$port already healthy"
      i=$((i + 1)); continue
    fi
    echo "starting vLLM replica model=$SERVED gpu=$gpu port=$port"
    CUDA_VISIBLE_DEVICES="$gpu" nohup vllm serve "$MODEL" \
      --host 127.0.0.1 --port "$port" \
      --served-model-name "$SERVED" \
      --max-model-len "$MAX_LEN" \
      --gpu-memory-utilization "$GPU_UTIL" \
      --max-num-seqs "$MAX_SEQS" \
      --api-key "$API_KEY" \
      --disable-log-requests \
      > "logs/vllm-$port.log" 2>&1 &
    echo $! > "logs/vllm-$port.pid"
    i=$((i + 1))
  done
  echo "logs: $ROOT/logs/vllm-*.log"
}

stop() {
  for pidfile in logs/vllm-*.pid; do
    [ -e "$pidfile" ] || continue
    local pid; pid="$(cat "$pidfile")"
    if kill -0 "$pid" 2>/dev/null; then
      echo "stopping pid $pid ($pidfile)"
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$pidfile"
  done
}

status() {
  local i=0
  for _ in $(gpu_ids); do
    local port; port="$(port_for_index "$i")"
    if healthy "$port"; then echo "port $port: healthy"; else echo "port $port: down"; fi
    i=$((i + 1))
  done
}

wait_ready() {
  local timeout="${1:-900}" waited=0
  local -a ports=()
  local i=0
  for _ in $(gpu_ids); do ports+=("$(port_for_index "$i")"); i=$((i + 1)); done
  echo "waiting for ${#ports[@]} replica(s): ${ports[*]}"
  while :; do
    local up=0
    for port in "${ports[@]}"; do healthy "$port" && up=$((up + 1)); done
    if [ "$up" -eq "${#ports[@]}" ]; then echo "all replicas healthy"; return 0; fi
    if [ "$waited" -ge "$timeout" ]; then
      echo "timeout after ${timeout}s ($up/${#ports[@]} healthy); see logs/vllm-*.log" >&2
      return 1
    fi
    sleep 5; waited=$((waited + 5))
  done
}

case "${1:-start}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) status ;;
  wait) wait_ready "${2:-900}" ;;
  *) echo "usage: $0 {start|stop|restart|status|wait [timeout_s]}" >&2; exit 2 ;;
esac
