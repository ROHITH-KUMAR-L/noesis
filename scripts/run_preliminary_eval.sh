#!/usr/bin/env bash
# Run a bounded preliminary ALFWorld comparison:
#   15 validation tasks x seeds 0,1,2
#
# This script assumes run.sh is already running vLLM on localhost:8001.
# It does not download, train, evaluate the test split, or run balanced
# exploration. Balanced exploration is a separate rule-based method and is
# not silently included in PPO statistics.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV="${NOESIS_VENV:-$HOME/.venvs/myenv}"
PYTHON="$VENV/bin/python"
DATA_DIR="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
RESULTS="${NOESIS_RESULTS_DIR:-$ROOT/results}"
CONFIG="$ROOT/configs/baselines.yaml"
MODEL="${NOESIS_LLM_MODEL:-Qwen/Qwen2.5-14B-Instruct-AWQ}"
VLLM_PORT="${NOESIS_VLLM_PORT:-8001}"
OVERWRITE=0
INCLUDE_TOKEN=0
BASELINES=0

usage() {
  cat <<'EOF'
usage: scripts/run_preliminary_eval.sh [--include-token] [--baselines] [--overwrite]

Runs 15 validation tasks with seeds 0, 1, and 2:
  full_history -> results/preliminary_full_history_valid15
  ppo_cache    -> results/preliminary_ppo_cache_valid15

--include-token also runs the selected token PPO checkpoint.
--baselines also runs sliding_window(2), obs_masking(2),
  threshold_compaction(3500) and cadoc_rule(2) on the same tasks and seeds:
  results/preliminary_<method>_valid15
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --include-token) INCLUDE_TOKEN=1; shift ;;
    --baselines) BASELINES=1; shift ;;
    --overwrite) OVERWRITE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

die() {
  echo "error: $*" >&2
  exit 1
}

[ -x "$PYTHON" ] || die "missing venv interpreter: $PYTHON"
[ -f "$CONFIG" ] || die "missing config: $CONFIG"
[ -d "$DATA_DIR" ] || die "missing ALFWORLD_DATA: $DATA_DIR"
[ -f ".env" ] || die "missing .env; run ./run.sh first"

export PATH="$VENV/bin:$PATH"
export ALFWORLD_DATA="$DATA_DIR"
export NOESIS_LLM_MODEL="$MODEL"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

curl -fsS --max-time 5 "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null \
  || die "vLLM is not healthy on 127.0.0.1:${VLLM_PORT}"

CHECKPOINT_ROOT="${NOESIS_CHECKPOINTS:-$RESULTS/alfworld_14b_actions_v1/sweep}"
CACHE_CHECKPOINT="$CHECKPOINT_ROOT/ppo_cache_lam0.3_local-vllm-illustrative_s0_sweep/best.pt"
TOKEN_CHECKPOINT="$CHECKPOINT_ROOT/ppo_token_lam0.3_local-vllm-illustrative_s0_sweep/best.pt"
[ -f "$CACHE_CHECKPOINT" ] || die "missing cache checkpoint: $CACHE_CHECKPOINT"

run_eval() {
  local method="$1"
  local out="$2"
  shift 2
  if [ "$OVERWRITE" -ne 1 ] && [ -f "$out/records.jsonl" ]; then
    die "$out/records.jsonl exists; use --overwrite"
  fi
  mkdir -p "$out"
  echo
  echo "=== $method -> $out ==="
  "$PYTHON" -m memory_rl.evaluation.run_eval \
    --config "$CONFIG" \
    --allow-paid \
    --method "$method" \
    --tasks 15 \
    --seeds 0 1 2 \
    --out "$out" \
    "$@" \
    $([ "$OVERWRITE" -eq 1 ] && echo --overwrite)
}

run_eval full_history "$RESULTS/preliminary_full_history_valid15"
run_eval ppo_cache "$RESULTS/preliminary_ppo_cache_valid15" \
  --checkpoint "$CACHE_CHECKPOINT"

if [ "$INCLUDE_TOKEN" -eq 1 ]; then
  [ -f "$TOKEN_CHECKPOINT" ] || die "missing token checkpoint: $TOKEN_CHECKPOINT"
  run_eval ppo_token "$RESULTS/preliminary_ppo_token_valid15" \
    --checkpoint "$TOKEN_CHECKPOINT"
fi

if [ "$BASELINES" -eq 1 ]; then
  run_eval sliding_window "$RESULTS/preliminary_sliding_window_valid15" --knob 2
  run_eval obs_masking "$RESULTS/preliminary_obs_masking_valid15" --knob 2
  run_eval threshold_compaction "$RESULTS/preliminary_threshold_compaction_valid15" --knob 3500
  run_eval cadoc_rule "$RESULTS/preliminary_cadoc_rule_valid15" --knob 2
fi
echo
echo "Preliminary validation completed: 15 tasks x 3 seeds."
echo "Results are under $RESULTS/preliminary_*_valid15"
