#!/usr/bin/env bash
# Learned compaction timing at 4,000 tokens (protocol: RESULTS.md section 11).
#
#   scripts/gate_study.sh tune          # freshness check, grids, selection, go/no-go
#   scripts/gate_study.sh train SEED    # gate-only PPO with warm start (run 0, 1, 2 in parallel)
#   scripts/gate_study.sh report        # reporting set, validation tasks 61-140
#
# Every evaluation passes --split valid; the test split is never touched here.
set -euo pipefail
cd ~/noesis && source ~/.venvs/myenv/bin/activate
R=results/gate_study; mkdir -p "$R/parts" logs
LIMIT=4000
Z=0.00588325   # cost normaliser from the section 10 calibration (same env, profile, limit)
ev() { python -m memory_rl.evaluation.run_eval --config configs/evaluation.yaml --allow-paid \
  --split valid --context-limit "$LIMIT" --overwrite "$@"; }
ck() { echo "checkpoints/ppo_cache_lam0.3_local-vllm-illustrative_s$1_gate/best.pt"; }
sel() { python -c "import json;print(json.load(open('$R/selected.json'))['$1'])"; }
# count DIR N: fail loudly if a background job died and left a short record file.
count() { n=$(cat "$1"/records.jsonl 2>/dev/null | wc -l); [ "$n" -eq "$2" ] || {
  echo "FAILED: $1 has $n records, expected $2 (see logs/)" >&2; exit 1; }; }

case "${1:-}" in
tune)
  # Baseline knobs come from the section 10 records; fail before paying for the grid.
  for m in threshold_compaction obs_masking cadoc_rule sliding_window; do
    [ -s "results/c4000_eval/rep_c4000_$m/records.jsonl" ] || {
      echo "missing section 10 records for $m" >&2; exit 1; }
  done
  # 1. The reporting tasks (61-140) must be unused by every earlier record.
  python - <<'PY'
import glob, json
from memory_rl.envs.agent_loop import build_env
ids = list(build_env("alfworld").task_ids("valid"))
fresh = set(ids[60:140])
seen = set()
for path in glob.glob("results/**/records.jsonl", recursive=True):
    if "QUARANTINE" in path:
        continue
    for line in open(path):
        r = json.loads(line)
        if r.get("split") == "valid":
            seen.add(r["task_id"])
used = fresh & seen
print(f"valid tasks: {len(ids)}; reporting tasks 61-140 already in records: {len(used)}")
if used:
    raise SystemExit("reporting set is not fresh; stop and revise the protocol")
PY
  # 2. Grids. Fixed-trigger compaction and full history on tasks 1-30; break-even on 1-15
  #    (the other baselines reuse the section 10 records on tasks 1-15).
  for trig in 3000 3500 4000; do for tgt in 1000 1500 2000; do
    ev --method timed_compaction --knob "[$trig, $tgt]" --tasks 30 --seeds 0 1 2 --workers 4 \
      --out "$R/parts/tune_timed_${trig}_${tgt}" > "logs/gs_tune_timed_${trig}_${tgt}.log" 2>&1 &
  done; done
  ev --method full_history --tasks 30 --seeds 0 1 2 --workers 4 --out "$R/tune_full_history" \
    > logs/gs_tune_fh.log 2>&1 &
  for t in 2500 3000 3500 4000; do
    ev --method break_even --knob "[$t, 1.0, 0.5]" --tasks 15 --seeds 0 1 2 --workers 4 \
      --out "$R/parts/tune_be_$t" > "logs/gs_tune_be_$t.log" 2>&1 &
  done
  wait
  for trig in 3000 3500 4000; do for tgt in 1000 1500 2000; do
    count "$R/parts/tune_timed_${trig}_${tgt}" 90; done; done
  count "$R/tune_full_history" 90
  for t in 2500 3000 3500 4000; do count "$R/parts/tune_be_$t" 45; done
  # 3. Selection (objective = success - 0.3 cost/Z - 0.5 overflow) and the headroom check.
  python - "$R" "$Z" <<'PY'
import collections, glob, json, statistics as st, sys
R, Z = sys.argv[1], float(sys.argv[2])
def obj(r):
    ov = r.get("terminal_reason") == "context_overflow"
    return r["success"] - 0.3 * r["total_cost"] / Z - 0.5 * ov
def rows(pattern):
    out = []
    for p in glob.glob(pattern):
        out += [json.loads(l) for l in open(p)]
    return out
def best_knob(records):
    by = collections.defaultdict(list)
    for r in records:
        by[r["knob"]].append(obj(r))
    scores = {k: st.mean(v) for k, v in by.items()}
    return max(scores, key=scores.get), scores
timed = rows(f"{R}/parts/tune_timed_*/records.jsonl")
knob, scores = best_knob(timed)
trigger, target = (int(float(x)) for x in knob.strip("()").split(","))
sel = {"timed_knob": [trigger, target], "trigger": trigger, "target": target,
       "timed_scores": scores}
for m, pattern in (("threshold_compaction", "results/c4000_eval/rep_c4000_threshold_compaction"),
                   ("obs_masking", "results/c4000_eval/rep_c4000_obs_masking"),
                   ("cadoc_rule", "results/c4000_eval/rep_c4000_cadoc_rule"),
                   ("sliding_window", "results/c4000_eval/rep_c4000_sliding_window"),
                   ("break_even", f"{R}/parts/tune_be_*")):
    k, s = best_knob(rows(f"{pattern}/records.jsonl"))
    sel[m] = k
    sel[f"{m}_scores"] = s
# Headroom (rough guide): at PPO's fixed target, choose the trigger per task from the other
# two seeds and score it on the third, against the best single trigger at that target.
d = collections.defaultdict(dict)
knobs = sorted(k for k in scores if int(float(k.strip("()").split(",")[1])) == target)
for r in timed:
    if r["knob"] in knobs:
        d[(r["task_id"], r["seed"])][r["knob"]] = obj(r)
tasks = sorted({t for t, _ in d})
adapt, single = [], []
for h in (0, 1, 2):
    tr = [s for s in (0, 1, 2) if s != h]
    g = max(knobs, key=lambda k: st.mean(d[(t, s)][k] for t in tasks for s in tr))
    for t in tasks:
        k = max(knobs, key=lambda k: st.mean(d[(t, s)][k] for s in tr))
        adapt.append(d[(t, h)][k]); single.append(d[(t, h)][g])
sel["headroom"] = {"adaptive": st.mean(adapt), "single": st.mean(single)}
sel["go"] = st.mean(adapt) > st.mean(single) + 0.02
json.dump(sel, open(f"{R}/selected.json", "w"), indent=1)
print(json.dumps({k: v for k, v in sel.items() if not k.endswith("_scores")}))
print("GO" if sel["go"] else "NO_GO: no headroom for learned timing; stop (protocol section 11)")
PY
  echo TUNE_DONE
  ;;
train)
  s=${2:?seed}
  [ "$(sel go)" = "True" ] || { echo "selection says NO_GO; not training" >&2; exit 1; }
  RESUME_FLAG=${RESUME:+--resume}
  exec python -m memory_rl.controller.train --config configs/ppo_alfworld.yaml --allow-paid \
    --variant cache --lam 0.3 --context-limit "$LIMIT" --overflow-penalty 0.5 \
    --valid-start 30 --valid-tasks 30 --updates 30 --validate-every 5 --lr 1e-4 \
    --no-edit-bias 0.0 --compaction-target "$(sel target)" --compaction-min-gain 1000 \
    --warm-start-trigger "$(sel trigger)" --warm-start-episodes 48 --warm-start-epochs 200 \
    --seed "$s" --tag _gate --hf-repo "" $RESUME_FLAG
  ;;
report)
  TK=$(python -c "import json;print(json.dumps(json.load(open('$R/selected.json'))['timed_knob']))")
  TGT=$(sel target)
  rep() { name=$1; shift; ev "$@" --task-start 60 --tasks 80 --out "$R/rep_$name" \
    > "logs/gs_rep_$name.log" 2>&1 & }
  for s in 0 1 2; do
    ev --method ppo_cache_gate --checkpoint "$(ck $s)" --task-start 60 --tasks 80 --seeds "$s" \
      --workers 8 --out "$R/parts/rep_ppo_s$s" > "logs/gs_rep_ppo_s$s.log" 2>&1 &
  done
  rep timed --method timed_compaction --knob "$TK" --seeds 0 1 2 --workers 6
  # The safeguard alone; identical to the tuned rule when its trigger is the limit.
  [ "$(sel trigger)" = "$LIMIT" ] || \
    rep backstop --method timed_compaction --knob "[$LIMIT, $TGT]" --seeds 0 1 2 --workers 4
  rep full_history --method full_history --seeds 0 1 2 --workers 4
  for m in threshold_compaction obs_masking cadoc_rule sliding_window break_even; do
    K=$(python -c "import json,ast;k=json.load(open('$R/selected.json'))['$m'];v=ast.literal_eval(k);print(json.dumps(list(v) if isinstance(v,tuple) else v))")
    rep "$m" --method "$m" --knob "$K" --seeds 0 1 2 --workers 4
  done
  wait
  for s in 0 1 2; do count "$R/parts/rep_ppo_s$s" 80; done
  for d in "$R"/rep_*/; do count "${d%/}" 240; done
  mkdir -p "$R/rep_ppo"; cat "$R"/parts/rep_ppo_s*/records.jsonl > "$R/rep_ppo/records.jsonl"
  python -m memory_rl.evaluation.compare "$R"/rep_*/records.jsonl --objective-z "$Z" \
    --out "$R/cmp_vs_full.md" --json "$R/cmp_vs_full.json"
  python -m memory_rl.evaluation.compare "$R"/rep_*/records.jsonl --reference ppo_cache_gate \
    --objective-z "$Z" --out "$R/cmp_vs_ppo.md" --json "$R/cmp_vs_ppo.json"
  echo REPORT_DONE
  ;;
*) echo "usage: $0 tune | train SEED | report" >&2; exit 2 ;;
esac
