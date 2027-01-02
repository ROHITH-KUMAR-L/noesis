# Next steps: making the learned controller win

This is the plan for turning the current tie into a measured improvement. It follows from the results
in [`RESULTS.md`](RESULTS.md) (sections 2 and 9).

**Update 2027-01-02.** The 4,000-token retrain in the Steps section below was run under the protocol
in RESULTS.md §10 and **missed its target**; see §10.1. At 4,000 tokens PPO reached 66.7% success
against 60.0% for full history, an interval that includes zero. Threshold compaction (3000) reached
84.4% at a cost not distinguishable from PPO's. Training was unstable: every seed ended at 0 greedy
edits.

A next attempt should push the policy towards rare, large compactions, for example by warm-starting
from threshold compaction. It needs a new protocol written before running and a fresh reporting set,
because tasks 1 to 15 have now been seen. Validation tasks 61 to 140 appear unused.

## Where things stand

- At a 6,000-token budget the trained PPO controller **never edits**, so it sends the same prompts as
  full history and ties it (80.0% vs 80.0% success, +1.9% cost, interval includes zero).
- Every hand-written editing rule **costs more** than full history at both budgets (+20% to +110%),
  because each edit breaks the cached prefix.
- At a 4,000-token budget full history fails 19 of 45 episodes by **context overflow**. Observation
  masking and threshold compaction rescue them (82.2% and 80.0% success) but cost 71% and 85% more.
- Lowering the gate threshold at evaluation does not help: the gate only opens at 0.1, and those
  edits do not improve success or cost.

The gap a learned, cache-aware controller can fill: **get the success of the editing rules at a
4,000-token budget for close to the cost of full history**, by editing rarely and only when an
overflow is coming.

## Target (what "ours is best" means)

On validation tasks 1 to 15, 3 seeds, 4,000-token budget, paired by task against each method:

1. Success at least that of full history, with the interval excluding zero (the controller must
   prevent overflows, not tie).
2. Cost lower than observation masking, threshold compaction and CADOC, with each interval
   excluding zero.
3. Ideally success within a few points of observation masking. If it is clearly lower, the claim
   is "a better success/cost trade-off", not "best success".

Write the target down in `RESULTS.md` before the run, in the same way as section 9.

## Steps

### 1. Make the budget and overflow penalty trainable (code, about 1 hour, no GPU)

- `src/memory_rl/controller/train.py` has no way to set the context limit or the overflow penalty.
  Add `--context-limit` (as in `run_eval.py`, overriding `context_limit_tokens`) and
  `--overflow-penalty` (passed to `RewardConfig`; it is `0.0` today).
- Both values must go into the run signature so that `--resume` refuses a mismatched run.
- Add tests next to `tests/test_real_training_config.py`.

Why: at 6,000 tokens editing almost never pays off, so the policy learned to never edit. At 4,000
tokens an overflow costs the whole task reward; a penalty of about 0.5 makes that loss explicit.

### 2. Retrain at 4,000 tokens (GPU, several hours)

```bash
# on the VM, with vLLM running (scripts/serve.sh start)
python -m memory_rl.controller.train --config configs/ppo_alfworld.yaml --allow-paid \
  --variant cache --context-limit 4000 --overflow-penalty 0.5 --seed 0 --tag c4000
# same command with --variant token, so the cache-vs-token comparison stays fair
```

- Start with a pilot of 10 updates and check that the edit rate moves away from 0.
- If it stays at 0, lower `--no-edit-bias` (1.0 today) to 0.0 for the pilot.
- Then 3 seeds per variant. Select checkpoints on the validation sample used in training, never on
  tasks 1 to 15.

### 3. Tune the gate threshold on the tuning tasks only

Repeat the section 9 protocol with the new checkpoints: thresholds 0.5, 0.3, 0.2, 0.1 on validation
tasks 16 to 30, with the same selection rule.

### 4. Report on tasks 1 to 15

Run every method together in one batch at 4,000 tokens (and at 6,000 as a check), so load and
latency are comparable:

```bash
python -m memory_rl.evaluation.run_eval --split valid --method <m> --context-limit 4000 --tasks 15 --seeds 0 1 2 ...
python -m memory_rl.evaluation.compare results/rep_c4000_*/records.jsonl --out cmp_c4000.md
```

Report all thresholds and all methods, including any where ours loses.

### 5. If it works: widen and confirm

- All 30 validation tasks and 5 seeds.
- Re-bill with `memory_rl.evaluation.reprice` at 0.05x to 1.0x to check the ranking holds across
  cache prices.
- Then, once and only with the team's agreement, the test split (`valid_unseen` is the final set).

### 6. If it does not work

Report it as a negative result. The supported finding is then: "at this scale, every edit costs more
than it saves once caching is priced in, and the learned controller correctly learns not to edit."
That is still a valid, honest result and matches the "Context Has a Price" measurement study.

## Further ideas (after the above)

- **N1, price-adaptive policy:** train on randomised cache-read prices (0.05x to 1.0x), test at fixed
  prices. At 1.0x (no caching discount) editing should pay off, so the policy should edit more.
- **Edit only near the limit:** give the policy the remaining-context fraction as an explicit
  feature, if it is not already strong enough (`controller/features.py`).
- **Larger edits, fewer times:** reward one large compaction over many small ones, since each edit
  breaks the cache once.

## Rules that stay in force

- Tune only on validation tasks 16 to 30; report on tasks 1 to 15; touch the test split once.
- Report every seed and threshold; no dropped runs.
- Never point the agent at a paid API without approval.
