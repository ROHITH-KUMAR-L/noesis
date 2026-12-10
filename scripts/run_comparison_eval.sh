#!/usr/bin/env bash
# Run the frozen ALFWorld validation comparisons on an already-running VM.
#
# This script does not train, download, start vLLM, or run the test split.
# Keep the terminal running scripts/run.sh in another SSH session.
#
# Usage:
#   scripts/run_comparison_eval.sh
#   scripts/run_comparison_eval.sh --quick
#   scripts/run_comparison_eval.sh --all-baselines
#   scripts/run_comparison_eval.sh --overwrite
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
ALL_BASELINES=0
QUICK=0
TASKS=60
SEED_ARGS=(0 1 2)

usage() {
  cat <<'EOF'
usage: scripts/run_comparison_eval.sh [--quick] [--all-baselines] [--overwrite]

Runs matched ALFWorld validation evaluations:
  full_history       -> results/full_history_valid
  ppo_cache          -> results/ppo_cache_valid
  ppo_token          -> results/ppo_token_valid

--quick runs one task with seed 0 and compares only full_history with ppo_cache.

--all-baselines also runs every method/knob in configs/baselines.yaml.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --quick) QUICK=1; TASKS=1; SEED_ARGS=(0); shift ;;
    --all-baselines) ALL_BASELINES=1; shift ;;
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
[ -f "$TOKEN_CHECKPOINT" ] || die "missing token checkpoint: $TOKEN_CHECKPOINT"

run_eval() {
  local method="$1"
  local out="$2"
  shift 2
  if [ "$OVERWRITE" -ne 1 ] && [ -f "$out/records.jsonl" ]; then
    die "$out/records.jsonl exists; rerun with --overwrite"
  fi
  mkdir -p "$out"
  echo
  echo "=== $method -> $out ==="
  "$PYTHON" -m memory_rl.evaluation.run_eval \
    --config "$CONFIG" \
    --allow-paid \
    --method "$method" \
    --tasks "$TASKS" \
    --seeds "${SEED_ARGS[@]}" \
    --out "$out" \
    "$@" \
    $([ "$OVERWRITE" -eq 1 ] && echo --overwrite)
}

if [ "$QUICK" -eq 1 ]; then
  FULL_OUT="$RESULTS/quick_full_history_valid"
  CACHE_OUT="$RESULTS/quick_ppo_cache_valid"
else
  FULL_OUT="$RESULTS/full_history_valid"
  CACHE_OUT="$RESULTS/ppo_cache_valid"
fi

cat <<EOF
ALFWorld validation comparison
  split: valid
  tasks: $TASKS
  seeds: ${SEED_ARGS[*]}
  model: $MODEL
  tokenizer: pinned by checkpoint/config
  data: $DATA_DIR
  results: $RESULTS
  balanced exploration: not included in the PPO benchmark; it requires the
    separate batch evaluator and must not be silently treated as learned PPO.
EOF

run_eval full_history "$FULL_OUT"
run_eval ppo_cache "$CACHE_OUT" --checkpoint "$CACHE_CHECKPOINT"
if [ "$QUICK" -eq 0 ]; then
  run_eval ppo_token "$RESULTS/ppo_token_valid" --checkpoint "$TOKEN_CHECKPOINT"
fi

if [ "$ALL_BASELINES" -eq 1 ]; then
  out="$RESULTS/all_baselines_valid"
  if [ "$OVERWRITE" -ne 1 ] && [ -f "$out/records.jsonl" ]; then
    die "$out/records.jsonl exists; rerun with --overwrite"
  fi
  echo
  echo "=== all configured baselines -> $out ==="
  "$PYTHON" -m memory_rl.evaluation.run_eval \
    --config "$CONFIG" \
    --allow-paid \
    --out "$out" \
    $([ "$OVERWRITE" -eq 1 ] && echo --overwrite)
fi

echo
echo "Validation evaluations completed."
echo "Copy these directories to your laptop:"
echo "  $FULL_OUT"
echo "  $CACHE_OUT"
if [ "$QUICK" -eq 0 ]; then
  echo "  $RESULTS/ppo_token_valid"
fi
if [ "$ALL_BASELINES" -eq 1 ]; then
  echo "  $RESULTS/all_baselines_valid"
fi
