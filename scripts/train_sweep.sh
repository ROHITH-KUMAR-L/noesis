#!/usr/bin/env bash
# Train every PPO variant x lambda x seed.
# Usage: scripts/train_sweep.sh [out_dir]
#
#   LLM=mock   (default) - deterministic, no network; runs in parallel on CPU.
#   LLM=openai             - uses .env's OpenAI-compatible endpoint; runs one job
#                            at a time so a single GPU endpoint is not overloaded.
#                            Requires ALLOW_PAID=1.
#
# Examples:
#   scripts/train_sweep.sh checkpoints
#   LLM=openai ALLOW_PAID=1 scripts/train_sweep.sh checkpoints
set -euo pipefail
OUT="${1:-checkpoints}"
LLM="${LLM:-mock}"
ALLOW_PAID="${ALLOW_PAID:-0}"
mkdir -p "$OUT/logs"

run_one() {
  local variant="$1" lam="$2" seed="$3"
  local -a args=(--config configs/ppo.yaml --variant "$variant" --lam "$lam"
                 --seed "$seed" --out "$OUT" --llm "$LLM")
  if [ "$ALLOW_PAID" = "1" ]; then args+=(--allow-paid); fi
  python -m memory_rl.controller.train "${args[@]}" \
    > "$OUT/logs/${variant}_lam${lam}_s${seed}.log" 2>&1
}

if [ "$LLM" = "mock" ]; then
  for variant in cache token; do
    for lam in 0.3 1 3; do
      for seed in 0 1 2; do run_one "$variant" "$lam" "$seed" & done
    done
  done
  wait
else
  for variant in cache token; do
    for lam in 0.3 1 3; do
      for seed in 0 1 2; do run_one "$variant" "$lam" "$seed"; done
    done
  done
fi
echo "sweep done: $OUT"
