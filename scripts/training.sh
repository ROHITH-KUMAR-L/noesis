#!/usr/bin/env bash
# Train and evaluate the PPO memory controller on ALFWorld with a frozen LLM.
#
#   scripts/training.sh                  # gate -> pilot -> sweep -> main -> final
#   scripts/training.sh --stage gate     # one stage only
#
# Stages (plan.md §7 Phase 8):
#   gate   full-history competence on 20 valid_seen tasks; stop below 20%
#   pilot  10 updates to prove the reward actually moves the policy
#   sweep  lambda in {0.3,1,3} x {cache,token}, one seed, 10 updates each,
#          validated every 2 updates, stopping after 3 non-improving checks
#   main   best lambda x {cache,token} x 3 seeds x 120 updates
#   final  baselines + both controllers on 134 valid_unseen tasks (run once)
#
# Secrets: HF_TOKEN is read with `read -s` when absent and
# only exported. Nothing secret is written to a tracked file.
#
# Tunables (env): MAIN_UPDATES, SWEEP_UPDATES, SWEEP_VALIDATE_EVERY,
#   SWEEP_PATIENCE, MAIN_PATIENCE, MAIN_SEEDS, WORKERS, GATE_TASKS,
#   GATE_THRESHOLD, ALLOW_NO_IMPROVEMENT=1, NOESIS_SKIP_SERVE=1, HF_REPO.
set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV="${NOESIS_VENV:-$HOME/.venvs/myenv}"
PY="${VENV}/bin/python"
[ -x "$PY" ] || { echo "error: $PY missing; run scripts/setup.sh" >&2; exit 1; }

STAGE="all"
while [ $# -gt 0 ]; do
  case "$1" in
    --stage) [ $# -ge 2 ] || { echo "error: --stage needs a value" >&2; exit 2; }
      STAGE="$2"; shift 2 ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$STAGE" in gate|pilot|sweep|main|final|all) ;; *)
  echo "error: unknown --stage $STAGE" >&2; exit 2 ;;
esac

MAIN_UPDATES="${MAIN_UPDATES:-120}"
SWEEP_UPDATES="${SWEEP_UPDATES:-10}"
SWEEP_VALIDATE_EVERY="${SWEEP_VALIDATE_EVERY:-2}"
SWEEP_PATIENCE="${SWEEP_PATIENCE:-3}"
MAIN_PATIENCE="${MAIN_PATIENCE:-0}"
MAIN_SEEDS="${MAIN_SEEDS:-3}"
WORKERS="${WORKERS:-12}"
GATE_TASKS="${GATE_TASKS:-20}"
GATE_THRESHOLD="${GATE_THRESHOLD:-0.20}"
TRAIN_CONFIG="configs/ppo_alfworld.yaml"
EVAL_CONFIG="configs/evaluation.yaml"
UPLOAD="${NOESIS_UPLOAD:-1}"
case "$UPLOAD" in 0|1) ;; *)
  echo "error: NOESIS_UPLOAD must be 0 or 1" >&2; exit 2 ;;
esac
# Only these stages push controller artifacts; sweeps and final evaluation do
# not, so they must never block on a token prompt.
case "$STAGE" in pilot|main|all) WANTS_UPLOAD=1 ;; *) WANTS_UPLOAD=0 ;; esac

log()  { printf '\n\033[1m=== %s ===\033[0m\n' "$*"; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }

# --- credentials + endpoint --------------------------------------------------
if [ -f .env ]; then
  set -a; . ./.env; set +a
else
  die ".env missing; run scripts/setup.sh first"
fi

if [ "$UPLOAD" = "0" ]; then
  # Public model files are already cached. A bad exported Hub token must not
  # poison tokenizer loading when the user explicitly chooses local artifacts.
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
  echo "Hub uploads disabled; checkpoints and metrics remain local."
fi
if [ "$UPLOAD" = "1" ] && [ "$WANTS_UPLOAD" = "1" ] && [ -z "${HF_TOKEN:-}" ]; then
  printf 'Hugging Face token (hidden; for checkpoint upload): '
  read -rs HF_TOKEN || true; printf '\n'
fi
if [ "$UPLOAD" = "1" ] && [ "$WANTS_UPLOAD" = "1" ]; then
  [ -n "${HF_TOKEN:-}" ] || die "HF_TOKEN is empty"
  export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi


if [ "${NOESIS_SKIP_SERVE:-0}" != "1" ]; then
  log "ensuring the frozen LLM is served"
  scripts/serve.sh start
  scripts/serve.sh wait 1200
fi

# Account lookup is not required for the fixed repository. Hub errors during
# upload leave recovery.pt intact; retrying --resume does not retrain.
HF_REPO="${HF_REPO:-rohithkumarl/noesis}"

RUN_DIR="${RUN_DIR:-results/run_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$RUN_DIR/logs" "$RUN_DIR/stages"
command -v flock >/dev/null || die "flock is required (install util-linux)"
exec 9>"$RUN_DIR/.pipeline.lock"
flock -n 9 || die "another pipeline process is using $RUN_DIR"

if ! "$PY" - <<'PY'
import torch
raise SystemExit(0 if torch.cuda.is_available() else 1)
PY
then
  die "CUDA is required for real PPO training; refusing to silently use CPU"
fi

log "run configuration"
{
  echo "run_dir: $RUN_DIR"
  echo "git_commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "model: ${NOESIS_LLM_MODEL:-unset}"
  echo "endpoints: ${NOESIS_LLM_BASE_URL:-unset} ${NOESIS_LLM_BASE_URLS:-}"
  echo "workers: $WORKERS  main_updates: $MAIN_UPDATES  seeds: $MAIN_SEEDS"
  (command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader) || echo "nvidia-smi: unavailable"
  "$PY" -c 'import torch,sys; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "gpus", torch.cuda.device_count())'
} | tee "$RUN_DIR/config.txt"

train_run() { # variant lam seed updates outdir tag upload [extra training flags...]
  local variant="$1" lam="$2" seed="$3" updates="$4" outdir="$5" tag="$6"
  local upload="${7:-0}"
  shift 7
  local -a extra_args=("$@")
  local -a upload_args=()
  if [ "$upload" = "1" ] && [ "$UPLOAD" = "1" ]; then
    upload_args=(--hf-repo "$HF_REPO" --hf-public)
  else
    upload_args=(--hf-repo "")
  fi
  "$PY" -m memory_rl.controller.train \
    --config "$TRAIN_CONFIG" --llm openai --allow-paid \
    --variant "$variant" --lam "$lam" --seed "$seed" --updates "$updates" \
    --workers "$WORKERS" --out "$outdir" --tag "$tag" --resume \
    --tokenizer "hf:${NOESIS_LLM_MODEL:?serving model missing from .env}" \
    "${extra_args[@]}" \
    "${upload_args[@]}" \
    2>&1 | tee -a "$RUN_DIR/logs/train_${variant}_lam${lam}_s${seed}${tag}.log"
}

summary_success() { # summary.json -> success_mean for the first row
  "$PY" - "$1" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))["rows"]
row = next(r for r in rows if r["method"] == "full_history")
print(f'{row["success_mean"]:.4f}')
PY
}

best_valid() { # history.json -> best valid_objective and its update
  "$PY" - "$1" <<'PY'
import json, sys
h = json.load(open(sys.argv[1]))
rows = [r for r in h["history"] if "valid_objective" in r]
if not rows:
    raise SystemExit("no validation rows in history")
best = max(rows, key=lambda r: r["valid_objective"])
print(f'{best["valid_objective"]:.6f} {best["update"]}')
PY
}

# --- gate --------------------------------------------------------------------
run_gate() {
  log "GATE: full-history competence on $GATE_TASKS valid_seen tasks"
  "$PY" -m memory_rl.evaluation.run_eval \
    --config "$EVAL_CONFIG" --llm openai --allow-paid \
    --split valid --tasks "$GATE_TASKS" --seeds 0 --workers "$WORKERS" \
    --method full_history --out "$RUN_DIR/gate" --overwrite \
    2>&1 | tee "$RUN_DIR/logs/gate.log"
  local success
  success="$(summary_success "$RUN_DIR/gate/summary.json")"
  echo "full-history success on valid_seen: $success (gate $GATE_THRESHOLD)"
  if ! "$PY" -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)' \
      "$success" "$GATE_THRESHOLD"; then
    cat >&2 <<EOF

GATE FAILED: full-history success $success < $GATE_THRESHOLD.

The frozen model is not competent enough on ALFWorld for memory comparisons to
mean anything (plan.md §8). Do one of:
  * NOESIS_MODEL=Qwen/Qwen2.5-14B-Instruct-AWQ scripts/setup.sh --no-data
  * constrain decoding to admissible commands for every method, then re-run
Do NOT proceed to training and report numbers: they would measure the model's
inability, not the controller.
EOF
    exit 3
  fi
}

# --- pilot -------------------------------------------------------------------
run_pilot() {
  log "PILOT: 10 updates; the policy must move before the full run"
  train_run cache 1.0 0 10 "$RUN_DIR/pilot" "_pilot" 1
  local history="$RUN_DIR/pilot/ppo_cache_lam1_local-vllm-illustrative_s0_pilot/history.json"
  local ok=0
  "$PY" - "$history" "$RUN_DIR/pilot/guard.json" <<'PY' || ok=1
import json, sys
h = json.load(open(sys.argv[1]))["history"]
succ = [r["train_success"] for r in h]
first, last = sum(succ[:3]) / 3, sum(succ[-3:]) / 3
delta = last - first
print(f"train_success: first3={first:.3f} last3={last:.3f} delta={delta:+.3f}")
json.dump({"first3": first, "last3": last, "delta": delta}, open(sys.argv[2], "w"))
sys.exit(0 if delta > 0.02 else 1)
PY
  if [ "$ok" -ne 0 ]; then
    if [ "${ALLOW_NO_IMPROVEMENT:-0}" != "1" ]; then
      cat >&2 <<EOF

GUARD FAILED: no measurable train-success improvement in 10 updates.

Stop and fix the reward scale/lambda before spending GPU-days. Inspect
$RUN_DIR/logs/train_cache_lam1_s0_pilot.log. Re-run with
ALLOW_NO_IMPROVEMENT=1 only after deciding the flat curve is expected.
EOF
      exit 4
    fi
    echo "guard failed but ALLOW_NO_IMPROVEMENT=1; continuing"
  fi

  # Measured throughput, not a guess: extrapolate the remaining stages.
  "$PY" - "$history" "$RUN_DIR/gate/summary.json" \
      "$MAIN_UPDATES" "$MAIN_SEEDS" "$SWEEP_UPDATES" <<'PY'
import json, sys
h = json.load(open(sys.argv[1]))["history"]
per_update = sum(row["update_s"] for row in h) / len(h)
gate = json.load(open(sys.argv[2]))
gate_tasks = gate["tasks"]
gate_per_task = gate["elapsed_s"] / gate_tasks
main_updates, main_seeds, sweep_updates = map(int, sys.argv[3:6])
sweep_h = 6 * sweep_updates * per_update / 3600
main_h = 2 * main_seeds * main_updates * per_update / 3600
final_eps = 134 * (5 + 2 * 3)
final_h = final_eps * gate_per_task / 3600
print(f"measured {per_update:.1f} s/update for rollouts + PPO (pilot, {len(h)} updates)")
print("Calibration, validation, startup, and upload time are additional; this is not a deadline guarantee.")
print(f"estimated remaining: sweep ~{sweep_h:.1f} h, main ~{main_h:.1f} h, "
      f"final eval ~{final_h:.1f} h (rough: from gate wall time)")
PY
}

# --- sweep + main ------------------------------------------------------------
run_sweep() {
  log "SWEEP: lambda {0.3,1,3} x {cache,token} x 1 seed ($SWEEP_UPDATES updates, validate every $SWEEP_VALIDATE_EVERY, patience $SWEEP_PATIENCE)"
  for variant in cache token; do
    for lam in 0.3 1 3; do
      train_run "$variant" "$lam" 0 "$SWEEP_UPDATES" "$RUN_DIR/sweep" "_sweep" 0 \
        --validate-every "$SWEEP_VALIDATE_EVERY" --patience "$SWEEP_PATIENCE"
    done
  done
  "$PY" - "$RUN_DIR/sweep" "$RUN_DIR/best_lam.json" <<'PY'
import glob, json, os, sys
best = {}
for path in glob.glob(os.path.join(sys.argv[1], "*", "history.json")):
    meta = json.load(open(path))["meta"]
    variant, lam = meta["variant"], float(meta["lam"])
    obj, update = max(
        ((r["valid_objective"], r["update"]) for r in json.load(open(path))["history"]
         if "valid_objective" in r), default=(-1e9, 0))
    if variant not in best or obj > best[variant]["objective"]:
        best[variant] = {"lam": lam, "objective": obj, "update": update}
json.dump(best, open(sys.argv[2], "w"), indent=2)
print(json.dumps(best, indent=2))
PY
}

run_main() {
  log "MAIN: best lambda x {cache,token} x $MAIN_SEEDS seeds x $MAIN_UPDATES updates"
  for variant in cache token; do
    local lam
    lam="$("$PY" -c "import json;print(json.load(open('$RUN_DIR/best_lam.json'))['$variant']['lam'])")"
    local seed=0
    while [ "$seed" -lt "$MAIN_SEEDS" ]; do
      train_run "$variant" "$lam" "$seed" "$MAIN_UPDATES" "$RUN_DIR/main" "_main" 1 \
        --patience "$MAIN_PATIENCE"
      seed=$((seed + 1))
    done
  done
  "$PY" - "$RUN_DIR/main" "$RUN_DIR/best_checkpoints.json" <<'PY'
import glob, json, os, sys
best = {}
for path in glob.glob(os.path.join(sys.argv[1], "*", "history.json")):
    h = json.load(open(path))
    variant = h["meta"]["variant"]
    rows = [r for r in h["history"] if "valid_objective" in r]
    if not rows:
        continue
    top = max(rows, key=lambda r: r["valid_objective"])
    if variant not in best or top["valid_objective"] > best[variant]["objective"]:
        best[variant] = {
            "objective": top["valid_objective"],
            "seed": h["meta"]["seed"],
            "update": top["update"],
            "checkpoint": os.path.join(os.path.dirname(path), "best.pt"),
        }
json.dump(best, open(sys.argv[2], "w"), indent=2)
print(json.dumps(best, indent=2))
PY
}

# --- final evaluation --------------------------------------------------------
run_final() {
  log "FINAL: baselines + controllers on 134 valid_unseen tasks (this is the test set)"
  mkdir -p "$RUN_DIR/final"
  # Baselines at temperature 0 are deterministic; one seed. Controllers sample,
  # so they get three seeds. Recorded in each summary.
  "$PY" -m memory_rl.evaluation.run_eval \
    --config "$EVAL_CONFIG" --llm openai --allow-paid \
    --split test --tasks 134 --seeds 0 --workers "$WORKERS" \
    --out "$RUN_DIR/final/baselines" --overwrite \
    2>&1 | tee "$RUN_DIR/logs/final_baselines.log"

  for variant in cache token; do
    local ckpt
    ckpt="$("$PY" -c "import json;print(json.load(open('$RUN_DIR/best_checkpoints.json'))['$variant']['checkpoint'])")"
    "$PY" -m memory_rl.evaluation.run_eval \
      --config "$EVAL_CONFIG" --llm openai --allow-paid \
      --split test --tasks 134 --seeds 0 1 2 --workers "$WORKERS" \
      --method "ppo_$variant" --checkpoint "$ckpt" \
      --out "$RUN_DIR/final/ppo_$variant" --overwrite \
      2>&1 | tee "$RUN_DIR/logs/final_ppo_$variant.log"
  done

  "$PY" - "$RUN_DIR/final" "$RUN_DIR/final_summary.json" <<'PY'
import glob, json, os, sys
rows = []
for path in sorted(glob.glob(os.path.join(sys.argv[1], "*", "summary.json"))):
    rows.extend(json.load(open(path))["rows"])
json.dump({"rows": rows}, open(sys.argv[2], "w"), indent=2)
print(f"merged {len(rows)} rows into {sys.argv[2]}")
PY
}

# --- run ---------------------------------------------------------------------
run_stage() {
  local name="$1"
  local function="$2"
  local marker="$RUN_DIR/stages/${name}.complete"
  if [ -f "$marker" ]; then
    echo "stage $name already complete; resuming after it"
    return
  fi
  if [ "$name" = "pilot" ] && [ ! -f "$RUN_DIR/stages/gate.complete" ]; then
    die "pilot requires a passed gate in the same RUN_DIR; run --stage gate first"
  fi
  "$function"
  date -u +%FT%TZ >"$marker"
}

case "$STAGE" in
  all)
    run_stage gate run_gate
    run_stage pilot run_pilot
    run_stage sweep run_sweep
    run_stage main run_main
    run_stage final run_final
    ;;
  gate) run_stage gate run_gate ;;
  pilot) run_stage pilot run_pilot ;;
  sweep) run_stage sweep run_sweep ;;
  main) run_stage main run_main ;;
  final) run_stage final run_final ;;
  *) die "unknown --stage $STAGE (gate|pilot|sweep|main|final|all)" ;;
esac

log "done"
echo "artifacts: $RUN_DIR"
if [ -f "$RUN_DIR/final_summary.json" ]; then
  echo "report: $RUN_DIR/final_summary.json (do not tune on it; it is the test split)"
else
  echo "completed stage: $STAGE (no final test report has been produced)"
fi
