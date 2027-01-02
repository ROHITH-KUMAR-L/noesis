# Results

All measured numbers for Noesis so far, in one place, for writing the paper, report, poster and slides.
Every number below comes from a real run. Nothing is estimated or filled in. Where a result is weak or
negative, it is reported as it is.

Status: **preliminary validation results**. The test split has not been touched.

Last updated: 2026-12-28.

## 1. Setup

| Item | Value |
|---|---|
| Benchmark | ALFWorld, `valid_seen` split, first 15 tasks |
| Seeds | 0, 1, 2 (45 episodes per method) |
| Agent LLM | Qwen/Qwen2.5-14B-Instruct-AWQ, frozen, served by vLLM on one NVIDIA H200 |
| Tokenizer | Qwen2.5-14B-Instruct-AWQ, pinned revision `539535859b13` |
| Pricing profile | `local-vllm-illustrative`: input 1.0 and output 1.0 per M tokens, cache read 0.1×, cache write 1.0×, 16-token blocks, automatic caching |
| Context budget | 6,000 prompt tokens; an episode that exceeds it stops (`context_overflow`) |
| Step limit | 50 environment steps (`step_limit`) |
| Cost | Simulated, cache-weighted units from the prefix-cache simulator (`memory_rl/cost`). Not USD, and not vLLM's own cache hits |
| Code | commit `25169a5`; all seven methods ran at the same time with 6 episodes in parallel each, so latency is measured under the same load |
| Statistics | Means over 45 episodes. Differences against *No controller* are paired by task, with 95% bootstrap intervals. An interval that includes 0 is not a measured difference |

Methods:

| Method | What it does |
|---|---|
| No controller (full history) | Every past step is resent unchanged. The reference |
| PPO controller, cache-aware reward | Noesis: trained PPO gate + KEEP/COMPRESS/PRUNE head, reward = success − λ·(cache-adjusted cost), λ = 0.3 |
| PPO controller, token reward | Same network and training, reward penalises prompt tokens instead of billed cost, λ = 0.3 |
| Sliding window (2) | Keeps only the last 2 turns |
| Observation masking (2) | Replaces observations older than 2 turns with a placeholder |
| Threshold compaction (3500) | Above 3,500 prompt tokens, compresses and prunes old observations |
| CADOC-style rule (2) | Analytical cache-aware compaction rule after CADOC |

## 2. Main result: with vs without a memory controller

| Method | Success | Prompt tokens / episode | Cost / episode | Cached share | Edits / episode | Model calls / episode |
|---|---|---|---|---|---|---|
| **No controller (full history)** | 80.0% | 41,279 | 0.00797 | 90.7% | 0.00 | 13.8 |
| **PPO controller, cache-aware reward** | 80.0% | 42,387 | 0.00812 | 90.8% | 0.00 | 14.0 |
| PPO controller, token reward | 77.8% | 44,188 | 0.00839 | 91.0% | 0.00 | 14.4 |
| CADOC-style rule (2) | 77.8% | 43,086 | 0.00956 | 87.5% | 1.42 | 14.1 |
| Threshold compaction (3500) | 82.2% | 55,660 | 0.01155 | 89.2% | 1.91 | 22.2 |
| Observation masking (2) | 75.6% | 45,731 | 0.01252 | 82.0% | 16.22 | 19.2 |
| Sliding window (2) | 68.9% | 40,109 | 0.01244 | 78.7% | 21.76 | 24.8 |

Difference against No controller (paired by task, mean [95% CI]):

| Method | Success (pp) | Prompt tokens / episode | Cost / episode |
|---|---|---|---|
| PPO controller, cache-aware reward | +0.0 [+0.0, +0.0] | +1,108 [−285, +3,100] | **+1.9% [−0.6, +5.4]** (no measured difference) |
| PPO controller, token reward | −2.2 [−6.7, +0.0] | +2,909 [−272, +7,262] | +5.3% [−0.5, +13.3] (no measured difference) |
| CADOC-style rule (2) | −2.2 [−6.7, +0.0] | +1,807 [−785, +4,929] | **+19.9% [+5.8, +35.3]** |
| Threshold compaction (3500) | +2.2 [−13.3, +20.0] | +14,381 [+1,037, +28,985] | **+44.8% [+13.8, +79.3]** |
| Observation masking (2) | −4.4 [−24.4, +15.6] | +4,452 [−21,155, +27,724] | +57.0% [−9.5, +124.9] |
| Sliding window (2) | −11.1 [−33.3, +11.1] | −1,170 [−21,733, +15,212] | +56.0% [−0.9, +110.8] |

How episodes ended (out of 45):

| Method | Success | Context overflow | Step limit |
|---|---|---|---|
| No controller | 36 | 9 | 0 |
| PPO, cache reward | 36 | 9 | 0 |
| PPO, token reward | 35 | 10 | 0 |
| CADOC-style rule | 35 | 10 | 0 |
| Threshold compaction | 37 | 0 | 8 |
| Observation masking | 34 | 0 | 11 |
| Sliding window | 31 | 0 | 14 |

### What this shows

1. **Every hand-written rule that edits memory raised the simulated bill**, by 20% to 57% per episode at a
   0.1× cache-read price. For CADOC-style compaction and threshold compaction the 95% interval excludes zero.
   None of the rules reduced prompt tokens in a way the interval supports either. This replicates, on
   ALFWorld with a local model, the finding of *Context Has a Price* (arXiv 2611.22238) that removing old
   context can raise cost under prefix caching.
2. **Edits made episodes longer.** The rules that edit most (sliding window, observation masking,
   threshold compaction) needed 19 to 25 model calls per episode against 13.8 for full history, because
   the agent loses track of what it has already done. The extra calls, plus the cache misses after each
   edit, are where the cost increase comes from.
3. **Full history fails only by running out of context.** All 9 of its failures are context overflows at
   6,000 tokens. The rules that edit avoid every overflow but fail on the step limit instead, so success
   does not improve: threshold compaction is the only method above full history (+2.2 pp), and its
   interval crosses zero.
4. **The learned controller matches full history and is the cheapest controller, but only because it
   never edits.** Both PPO controllers made 0 edits in all 45 evaluation episodes: with greedy decisions and
   a 0.5 gate threshold, the gate never produced an edit. The cache-aware PPO controller is therefore
   behaving as full history, and its +1.9% cost difference is run-to-run noise (see section 6).

### What this does not show

- It does not show that the learned controller beats full history. It ties it by not acting.
- It does not test the gate's timing against CADOC (claim N2), because the gate never opens.
- 15 tasks and one training seed are not enough for a final claim. These are validation numbers.

## 3. Latency

Measured in the same run, with all seven methods sharing one H200 (42 episodes in flight).

| Method | Qwen time / call | Episode wall time | Controller CPU time / decision |
|---|---|---|---|
| No controller | 0.66 s | 9.0 s | 0.00 ms (no decision work) |
| PPO controller, cache reward | 0.64 s | 9.0 s | **2.75 ms** |
| PPO controller, token reward | 0.64 s | 9.3 s | 3.03 ms |
| CADOC-style rule | 0.66 s | 9.3 s | 0.02 ms |
| Threshold compaction | 0.54 s | 12.0 s | 0.01 ms |
| Observation masking | 0.55 s | 10.6 s | 0.02 ms |
| Sliding window | 0.53 s | 13.2 s | 0.01 ms |

- **The controller adds about 2.8 ms per turn against about 640 ms for the Qwen call, roughly 0.4% of the
  time per turn.** It runs on CPU and needs no GPU.
- Rules that shorten the prompt make each Qwen call faster (0.53 to 0.55 s against 0.66 s), but their
  episodes take longer overall (10.6 to 13.2 s against 9.0 s) because they need more calls.
- Controller time is per-thread CPU time (`time.thread_time`). An earlier run timed it as wall-clock time
  and reported 99 to 173 ms. That figure was mostly time spent waiting for Python's GIL while other
  episode threads ran, not controller work. Timed alone on the VM with small test states, one decision takes about 1.2 ms.
- Qwen time per call depends on how many episodes share the GPU. Compare latencies only within one run.

## 4. Sensitivity to the cache-read price

The same 315 episodes re-billed at other cache-read multipliers (`memory_rl.evaluation.reprice`; no new
runs). Cost per episode, with the change against No controller.

| Method | 0.05× | 0.1× | 0.25× | 0.5× | 0.75× | 1.0× (no discount) |
|---|---|---|---|---|---|---|
| No controller | 0.00610 | 0.00797 | 0.01359 | 0.02294 | 0.03230 | 0.04165 |
| PPO, cache reward | +2% | +2% | +2% | +3% | +3% | +3% |
| PPO, token reward | +5% | +5% | +6% | +7% | +7% | +7% |
| CADOC-style rule | +26% | +20% | +12% | +7% | +5% | +4% |
| Threshold compaction | +49% | +45% | +40% | +37% | +36% | +35% |
| Observation masking | +75% | +57% | +34% | +20% | +14% | +11% |
| Sliding window | +78% | +56% | +26% | +9% | +2% | **−2%** |

- **The cheaper cached tokens are, the more an edit costs relative to keeping history.** Sliding window
  goes from +78% at 0.05× to −2% with no cache discount, which is the only setting where any rule is
  cheaper than full history.
- This is the effect the price-adaptive policy (N1) is meant to exploit: the best editing behaviour
  depends on the provider's cache price, so one fixed rule cannot be right for every price.

## 5. Controller training (PPO sweep)

One training seed per setting, `local-vllm-illustrative` profile, 3,553 training tasks, validation on 30
tasks every 2 updates, early stopping after 3 validations without improvement. Checkpoint chosen by
validation objective.

| Variant | λ | Updates | Training time | Edits / episode during training (first → last update) | Selected update | Validation success | Validation cost | Validation edits |
|---|---|---|---|---|---|---|---|---|
| Cache reward | 0.3 | 10 | 1.2 h | 7.46 → 2.29 | 6 | 73.3% | 0.00910 | 0.0 |
| Cache reward | 1 | 10 | 1.1 h | 7.46 → 0.54 | 8 | 70.0% | 0.00943 | 0.0 |
| Cache reward | 3 | 8 | 0.9 h | 7.58 → 0.50 | 2 | 73.3% | 0.00915 | 0.0 |
| Token reward | 0.3 | 10 | 1.5 h | 7.12 → 9.50 | 4 | 73.3% | 0.00905 | 0.0 |
| Token reward | 1 | 10 | 1.3 h | 7.46 → 3.33 | 8 | 73.3% | 0.00925 | 0.0 |
| Token reward | 3 | 10 | 1.4 h | 7.25 → 4.75 | 8 | 73.3% | 0.00899 | 0.0 |

- **The cache-aware reward taught the controller to edit less.** Edits during training fell from about 7.5
  to between 0.5 and 2.3 per episode under the cache reward, and fell less (to 3.3 to 9.5) under the
  token reward. This is the direction the cache-cost argument predicts.
- **At evaluation every selected checkpoint makes 0 edits.** Training samples actions stochastically;
  evaluation is greedy with a 0.5 gate threshold, and the greedy gate never produced an edit.
  Learning *not* to edit is consistent with section 2, where every editing rule cost more.
- The validation numbers here (30 tasks, 1 seed, during training) are not comparable to section 2
  (15 tasks, 3 seeds).

## 6. Run-to-run variation

The same 7 methods were run twice on the same tasks and seeds (the first run at commit `570d943`; its PPO
rows were rerun later under different load and are left out here). Model sampling under concurrent vLLM batching is not bit-exact,
so the same policy can produce different episodes.

| Method | Success, run 1 | Success, final | Cost / episode, run 1 | Cost / episode, final |
|---|---|---|---|---|
| No controller | 80.0% | 80.0% | 0.00770 | 0.00797 |
| CADOC-style rule | 75.6% | 77.8% | 0.01002 | 0.00956 |
| Observation masking | 73.3% | 75.6% | 0.01298 | 0.01252 |
| Sliding window | 66.7% | 68.9% | 0.01272 | 0.01244 |
| Threshold compaction | 82.2% | 82.2% | 0.01095 | 0.01155 |

- Between runs, costs moved by 3% to 6% and success by up to 2.2 pp. Differences of that size are noise.
- Because both PPO controllers make no edits, they send the same prompts as full history, so their gap to
  full history in section 2 (+1.9% and +5.3%) is a direct measure of this noise.
- The ordering of the rules and the sign of every cost difference held across both runs.

## 7. Claims supported so far

Supported:
- Under prefix caching, removing or rewriting old context raised the bill for every rule tested (20% to
  57% at 0.1×), with intervals excluding zero for CADOC-style and threshold compaction.
- The size of that penalty depends on the cache price (section 4).
- A cache-aware RL reward drives a learned controller towards editing less than a token reward does
  (section 5).
- The controller's overhead is about 3 ms of CPU per turn, about 0.4% of a turn.

Not yet supported:
- That the learned controller lowers cost or raises success against full history.
- That the learned gate edits at better times than CADOC (N2).
- That one policy adapts to different cache prices (N1): not trained yet.
- Anything on the test split.

## 8. What would strengthen these results

The step-by-step plan, with the target and commands, is in [`NEXT_STEPS.md`](NEXT_STEPS.md).

These need GPU time and the team's approval (see `docs/vm-runbook.md`):
1. A tighter context budget (for example 4,000 tokens), so that full history overflows more often and an
   edit has a real benefit to learn.
2. A lower gate threshold or a no-edit bias sweep at evaluation, to see whether the trained gate's timing
   is useful when it is allowed to open.
3. Training over randomised cache prices (N1), then evaluating at 0.05× to 1.0×.
4. More training seeds (3 or more) and all 30 validation tasks.

## Files

| File | Contents |
|---|---|
| `web/public/benchmark.json` | Section 2 as JSON, shown on the website's Compare tab |
| `results_from_vm/preliminary_*_valid15/records.jsonl` | Per-episode records (not in git) |
| `results_from_vm/comparison.md`, `reprice.md`, `reprice.csv` | Generated tables (not in git) |
| `results_from_vm/sweep/*/history.json` | Training histories (not in git) |

Regenerate the tables:

```bash
python -m memory_rl.evaluation.compare results_from_vm/preliminary_*/records.jsonl --json web/public/benchmark.json
python -m memory_rl.evaluation.reprice results_from_vm/preliminary_*/records.jsonl --csv reprice.csv
```

## 9. Gate threshold and context budget study (protocol fixed before running)

Written before these runs, so the choice cannot follow the results.

- **Question.** Does the trained cache-aware controller do better when its gate is allowed to open
  (lower edit threshold), and when the context budget is tight enough that full history runs out of room?
- **Budgets.** 6,000 tokens (the training budget) and 4,000 tokens.
- **Thresholds.** 0.5 (default), 0.3, 0.2, 0.1, for the cache-aware PPO controller only.
- **Tuning set.** Validation tasks 16 to 30, seeds 0, 1, 2. These tasks are not in the tables above.
- **Selection rule.** For each budget, pick the threshold with the lowest mean cost per episode among
  those whose success on the tuning set is at least full history's success on the same tasks. If none
  qualifies, keep 0.5.
- **Reporting set.** Validation tasks 1 to 15, seeds 0, 1, 2, every method, at both budgets. The selected
  threshold is the headline; the other thresholds are reported as well, not hidden.

### 9.1 Results (run 2026-12-28, commit `aa59d24`, all runs in one batch)

**Threshold selection on the tuning set (validation tasks 16 to 30), using the rule above:**

| Budget | Full history success | t = 0.5 | t = 0.3 | t = 0.2 | t = 0.1 | Selected |
|---|---|---|---|---|---|---|
| 6,000 | 71.1% | 73.3%, 0 edits | 73.3%, 0 edits | 71.1%, 0 edits | 73.3%, 14.2 edits | **0.3** |
| 4,000 | 53.3% | 53.3%, 0 edits | 51.1%, 0 edits | 48.9%, 0 edits | 48.9%, 10.9 edits | **0.5** |

The gate only opens at a threshold of 0.1; at 0.2 and above the trained controller still makes no edits.

**Reporting set (validation tasks 1 to 15), 6,000-token budget, against full history run in the same batch:**

| Method | Success | Cost / episode | Δ success (pp) | Δ cost | Edits / episode |
|---|---|---|---|---|---|
| No controller | 75.6% | 0.00866 | reference | reference | 0.00 |
| PPO cache, t = 0.5 | 75.6% | 0.00843 | +0.0 [+0.0, +0.0] | −2.6% [−7.7, +1.6] | 0.00 |
| **PPO cache, t = 0.3 (selected)** | 80.0% | 0.00827 | +4.4 [+0.0, +11.1] | −4.5% [−10.9, +0.3] | 0.00 |
| PPO cache, t = 0.2 | 77.8% | 0.00840 | +2.2 [+0.0, +6.7] | −3.0% [−8.1, +1.2] | 0.00 |
| PPO cache, t = 0.1 | 73.3% | 0.00850 | −2.2 [−6.7, +0.0] | −1.8% [−5.0, +0.5] | 13.80 |

**Reporting set, 4,000-token budget:**

| Method | Success | Cost / episode | Δ success (pp) | Δ cost | Edits / episode | Context overflows |
|---|---|---|---|---|---|---|
| No controller | 57.8% | 0.00610 | reference | reference | 0.00 | 19 |
| **PPO cache, t = 0.5 (selected)** | 62.2% | 0.00606 | +4.4 [+0.0, +11.1] | −0.5% [−3.8, +2.8] | 0.00 | 17 |
| PPO cache, t = 0.3 | 57.8% | 0.00604 | +0.0 [−6.7, +6.7] | −0.9% [−3.7, +1.6] | 0.00 | 19 |
| PPO cache, t = 0.2 | 57.8% | 0.00599 | −0.0 [−6.7, +6.7] | −1.7% [−5.3, +2.2] | 0.00 | 19 |
| PPO cache, t = 0.1 | 57.8% | 0.00616 | +0.0 [+0.0, +0.0] | +1.1% [−0.4, +3.3] | 10.58 | 19 |
| PPO token, t = 0.5 | 57.8% | 0.00609 | +0.0 [+0.0, +0.0] | −0.1% [−1.9, +2.3] | 0.00 | 19 |
| CADOC-style rule | 64.4% | 0.00752 | +6.7 [+0.0, +20.0] | **+23.3% [+11.1, +35.1]** | 1.51 | 16 |
| Observation masking | **82.2%** | 0.01044 | **+24.4 [+6.7, +44.4]** | +71.4% [−1.5, +160.3] | 13.42 | 0 |
| Threshold compaction | 80.0% | 0.01129 | +22.2 [−0.0, +44.4] | **+85.2% [+32.4, +143.8]** | 1.80 | 0 |
| Sliding window | 68.9% | 0.01282 | +11.1 [−13.4, +35.6] | **+110.3% [+45.0, +175.2]** | 22.42 | 0 |

**What this shows:**

1. **The selected controllers look slightly better than full history, but this is not a measured win.**
   At 6,000 tokens the selected threshold gives +4.4 pp success and −4.5% cost, and at 4,000 tokens
   +4.4 pp and −0.5%. Every interval reaches zero, and both selected controllers made **no edits**, so
   they send the same prompts as full history. These gaps are run-to-run variation (section 6), not an
   effect of the controller. They must not be reported as improvements.
2. **When the gate is forced open (t = 0.1), the learned edits do not help:** success is unchanged or
   lower and cost is within ±2% of full history.
3. **A tight budget creates a real success/cost trade-off.** At 4,000 tokens, full history fails 19 of 45
   episodes by running out of context. Rules that edit rescue many of them: observation masking reaches
   82.2% success (+24.4 pp, interval excludes zero), threshold compaction 80.0%. They pay for it with
   71% to 110% higher cost.
4. **This trade-off is what the controller should learn and currently does not.** The controllers were
   trained at 6,000 tokens, where editing rarely paid off, so they learned never to edit. Retraining at
   a 4,000-token budget, where an edit can save an episode, is the experiment that can show whether a
   learned, cache-aware gate gets the success of the editing rules at a lower cost. It needs several GPU
   hours and has not been run.

### 9.2 Bottom line

- The learned controller **does not yet beat full history**. At both budgets the selected
  controller makes no edits, so it sends the same prompts; the small gains in the tables are
  run-to-run variation.
- Every editing rule costs more than full history, at both budgets.
- At 4,000 tokens there is a real success/cost trade-off (masking +24 pp success for +71% cost).
  A controller retrained at that budget is the experiment that can turn the tie into a win.
  The plan is in [`NEXT_STEPS.md`](NEXT_STEPS.md).
- Study records are in `results_from_vm/study/` (not in git): `tune_*` (tasks 16 to 30),
  `rep_c6000_*` and `rep_c4000_*` (tasks 1 to 15), `selected.json`, `cmp_c6000.md`, `cmp_c4000.md`.

### 9.3 Cache-price sensitivity and cost per success at 4,000 tokens (no new runs)

The section 9.1 records (validation tasks 1 to 15, seeds 0, 1, 2) re-billed with
`memory_rl.evaluation.reprice` at other cache-read prices. Same episodes, so success does not change.

| Method | Success | read ×0.05 | read ×0.1 | read ×0.25 | read ×0.5 | read ×1 |
|---|---|---|---|---|---|---|
| No controller | 57.8% | 0.00487 | 0.00610 | 0.00976 | 0.01588 | 0.02810 |
| PPO cache, t = 0.5 | 62.2% | −0% | −1% | −1% | −1% | −1% |
| CADOC-style rule | 64.4% | +29% | +23% | +14% | +9% | +5% |
| Observation masking | 82.2% | +84% | +71% | +53% | +41% | +33% |
| Threshold compaction | 80.0% | +82% | +85% | +90% | +94% | +96% |
| Sliding window | 68.9% | +130% | +110% | +81% | +63% | +50% |

Cost per successful episode at the default price (×0.1): no controller 0.0106, PPO cache 0.0097,
CADOC 0.0117, observation masking 0.0127, threshold compaction 0.0141, sliding window 0.0186.

- The ranking by cost is the same at every price. The extra cost of masking and sliding window shrinks
  as caching gets less valuable (from +84% at ×0.05 to +33% at ×1), as expected: their edits break the
  cache, and that matters less when cached tokens are nearly full price.
- Full history looks cheap partly because 19 of its 45 episodes end early by overflow. Per successful
  episode, masking costs about 20% more than full history, not 71%.
- The PPO numbers are those of a controller that made no edits (section 9.1), so its small gap is not
  an effect of the controller.

## 10. Retraining at a 4,000-token budget (protocol fixed before running)

Written on 2027-01-01, before any training run of this study. The numbers in section 9 were known when
this was written; the target below is fixed now and will not be changed after seeing results.

- **Code.** `controller/train.py` gained `--context-limit`, `--overflow-penalty` and `--valid-start`.
  All three enter the run signature, so a resumed run cannot silently change them.
- **Checkpoint selection set.** Validation tasks 31 to 60 (`--valid-start 30 --valid-tasks 30`). These
  are disjoint from the tuning set (16 to 30) and the reporting set (1 to 15). **Disclosure:** the
  controllers in sections 2, 5 and 9 were selected on validation tasks 1 to 30, which overlap the
  reporting set; those earlier numbers carry that caveat.
- **Training settings.** Context limit 4,000, overflow penalty 0.5, `lam` 0.3 (from the sweep declared
  in `configs/ppo_alfworld.yaml`; at `lam` 1.0 the reward ranks never editing above every editing rule
  at this budget, so the policy would be right to learn not to edit). Everything else as in
  `configs/ppo_alfworld.yaml`. No Hub upload.
- **Runs (reduced for compute cost, decided before any run).** Cache variant only, `keep_bias` 1.0
  (at 3.0 each item starts at about 91% KEEP, so an edit breaks the cache but frees almost nothing),
  seeds 0, 1, 2, run in parallel. No pilot.
- **Amendment (2027-01-02, before any main run).** A 5-update pipeline test (seed 9, selection tasks
  31 to 40, not used for any result) showed the policy edits when sampling (about 4 edits per episode)
  but makes 0 edits when greedy, because `no_edit_bias` 1.0 starts the gate at about 27% edit. Updates
  also took about 75 s, not the assumed 5.5 min. The main runs therefore use `no_edit_bias` 0.0 (gate
  starts at 50%) and 40 updates. Nothing else changes. The checkpoint is `best.pt` (best objective
  on the selection set). The token variant is not retrained; this is a stated limitation, and the
  cache-vs-token comparison at 4,000 tokens is not claimed.
- **Gate threshold.** Chosen per variant on the tuning set with the rule of section 9.
- **Reporting.** Validation tasks 1 to 15, seeds 0, 1, 2, 4,000 tokens (6,000 as a check), every method
  in one batch, paired bootstrap intervals against each method.
- **Target (the cache-aware controller).**
  1. Success above full history, with the interval excluding zero.
  2. Cost below observation masking and threshold compaction, each interval excluding zero.
  3. Secondary: cost per successful episode; CADOC is reported as a trade-off comparison.
  If the target is not met, the result is reported as it is, including a negative result.
- **Test-split incident (2027-01-01).** A planned sanity check of full history and observation masking
  at 4,000 tokens ran by mistake on the **test split** (`valid_unseen`, test tasks 16 to 30, 90
  episodes), because `configs/evaluation.yaml` defaults to it. The records were moved unread to
  `results_from_vm/QUARANTINE_test_split_2027-01-01/` and are not used for any decision. `lam` 0.3 was
  chosen from the section 9 numbers, not from these runs. `run_eval` now refuses the test split unless
  `--split test` is passed explicitly.

### 10.1 Result (run 2027-01-02): target not met

The target was not met: at 4,000 tokens the retrained controller does not beat threshold compaction.
This is a negative result for the main claim.

Each of the three seeds ran 40 updates. The checkpoints are `best.pt`, chosen on selection tasks 31 to 60:

| Seed | Selection success at updates 10 / 20 / 30 / 40 | Greedy edits per episode at the same updates |
|---|---|---|
| 0 | 40.0 / 43.3 / 40.0 / 40.0% | 0 / 0 / 0 / 0 |
| 1 | 36.7 / 40.0 / **70.0** / 43.3% | 9.3 / 0 / 23.1 / 0 |
| 2 | **56.7** / 43.3 / 40.0 / 40.0% | 12.9 / 0 / 0 / 0 |

Training is unstable. Every seed ends at 0 greedy edits. Seed 1's best checkpoint comes from update 30
and seed 2's from update 10.

The gate threshold was chosen on tuning tasks 16 to 30 with the section 9 rule: the cheapest threshold
whose success is at least that of full history (42.2%). It came out at 0.5, where PPO reached 57.8%.

**Reporting set, tasks 1 to 15, seeds 0 to 2, 45 episodes per method, 4,000 tokens.** Intervals are
95% paired bootstrap intervals over tasks. They do not include training-seed variance.

| Method | Success | Cost / episode | Cost / success | Overflows | Edits / episode |
|---|---|---|---|---|---|
| Full history | 60.0% | 0.00606 | 0.0101 | 18 | 0 |
| **PPO, cache reward (gate 0.5)** | 66.7% | 0.00826 | 0.0124 | 11 | 10.8 |
| Threshold compaction (3000) | 84.4% | 0.00879 | 0.0104 | 0 | 2.2 |
| Threshold compaction (3500) | 86.7% | 0.01009 | 0.0116 | 0 | 1.5 |
| Observation masking (1) | 77.8% | 0.00907 | 0.0117 | 0 | 16.1 |
| CADOC-style rule (3) | 62.2% | 0.00743 | 0.0119 | 17 | 1.5 |
| Sliding window (4) | 80.0% | 0.01747 | 0.0218 | 0 | 15.6 |

Every knob is in `results_from_vm/c4000_eval/cmp_c4000.md`, with PPO as the reference in
`cmp_c4000_vs_ppo.md`.

The baseline knobs were not tuned on tasks 16 to 30. Picking a best knob on the reporting set
therefore favours the baselines. The threshold-compaction conclusion does not depend on that choice:
it holds at three of its four knobs.

- **Target 1 (success above full history): missed.** The gain is +6.7 pp [−4.4, +17.8].
- **Target 2 (cost below masking and threshold compaction, intervals excluding zero): missed.** PPO is
  reliably cheaper only than masking (3), which costs 98% more [+38, +165], threshold compaction
  (2500), 43% more [+12, +76], and threshold compaction (4000), 34% more [+2, +67]. Against threshold
  compaction (3000) the cost difference is +6.4% [−24, +37], which is not distinguishable.
- **Threshold compaction beats PPO on success.** The margins are +17.8 pp [+2.2, +35.6] at 3000,
  +20.0 pp [+6.7, +35.6] at 3500 and +15.6 pp [+6.7, +26.7] at 4000.
- **Secondary (cost per success): PPO is behind.** It is at 0.0124 against 0.0101 for full history,
  0.0104 for threshold compaction (3000) and 0.0117 for masking (1). It is still ahead of CADOC (1)
  and (2), and of sliding window at every knob.
- **Per seed:**

  | Seed | Success | Cost / episode | Edits / episode | Overflows |
  |---|---|---|---|---|
  | 0 | 66.7% | 0.00600 | 0 | 5 of 15 |
  | 1 | 73.3% | 0.01106 | 20.1 | 0 of 15 |
  | 2 | 60.0% | 0.00771 | 12.2 | 6 of 15 |

  Seed 0 never edits, so it is full history. Full history's own seed 0 scores 60.0% at 0.00611, so seed
  0's higher success is episode noise, not a controller effect. Seed 1 is the only seed that learned to
  avoid overflow, but it is still worse than threshold compaction (3000) on both success and cost.
- **6,000-token check.** PPO scores 77.8% against 80.0% for full history, a difference of −2.2 pp
  [−6.7, +0.0]. Its cost is 16.6% higher [+0.3, +34.5].
- **Reading.** The rule that wins makes about 2 large edits per episode. The PPO seed that avoids
  overflow makes about 20 small ones, and each edit breaks the cached prefix. This fits hypothesis H3
  (rare, large compactions are what pay off under caching), but the learned gate did not find that
  behaviour here.
- **Holdout status.** Reporting tasks 1 to 15 have now been seen with this controller. Any further
  attempt needs a new protocol written before running and a fresh reporting set. Validation tasks 61 to
  140 appear unused by this study.

Records are in `results_from_vm/c4000_eval/`, logs in `results_from_vm/c4000_logs/`, and checkpoints
in `results_from_vm/c4000_ckpt/`.

## 11. Learned compaction timing at 4,000 tokens (protocol fixed before running)

Written on 2027-01-02, after section 10.1 and before any run of this study. The targets below
will not be changed after seeing results.

**Motivation (from existing records only).** In section 10.1 the winning rule makes about 2
large edits per episode. The per-item PPO controller made about 20 small ones, or none at all.
On the section 10 threshold-compaction records (tasks 1 to 15), choosing the trigger per task
from two seeds and scoring it on the third gave 91.1% success at 0.00793 per episode. The best
single trigger gave 84.4% at 0.00879. This check knows the task identity, so it is only a rough
guide to what timing can gain.

- **Method (code: `controller/compaction.py`, `controller/warm_start.py`).**
  - The controller decides only *when* to edit. An EDIT applies one fixed compaction:
    `CompactionMode`, which compresses every compressible item and then prunes the oldest tool
    outputs down to a target.
  - EDIT is allowed only if the compaction frees at least 1,000 tokens.
  - The item masks are one-hot, so the PPO objective is over the gate alone.
  - An overflow safeguard applies the compaction when the prompt exceeds the limit. It is
    counted as a forced edit.
  - The gate is warm-started by behaviour cloning the fixed-trigger rule on 48 train-split
    episodes (labels smoothed to 0.9). The value head is fitted to those episodes' returns.
  - The warm-started policy (update 0) is a checkpoint candidate.
- **Baselines.**
  - `timed_compaction` (the same operator with a fixed trigger) isolates learned timing from the
    operator.
  - The same operator with the safeguard alone (trigger at the limit).
  - Full history.
  - Threshold compaction, observation masking, CADOC, sliding window and break-even.
- **Tuning.**
  - Fixed-trigger compaction: grid of trigger {3000, 3500, 4000} × target {1000, 1500, 2000},
    plus full history, on validation tasks 1 to 30 (already seen), seeds 0 to 2.
  - Other baselines: knobs from the section 10 records on tasks 1 to 15. Break-even is run on
    tasks 1 to 15 for T in {2500, 3000, 3500, 4000}, with margin 1.0 and horizon 0.5.
  - The knob with the highest mean objective (success − 0.3 × cost / Z − 0.5 × overflow,
    Z = 0.00588325 from section 10) is chosen for every method.
  - The chosen fixed trigger and target also set PPO's operator target and warm-start trigger.
- **Go/no-go.** At the selected target (PPO's fixed operator), stop before training if the
  cross-seed per-task choice among the three triggers does not beat the best single trigger by
  more than 0.02 objective on tasks 1 to 30. After the warm start, stop if the cloned gate agrees
  with the rule on fewer than 90% of editable turns, or if the update-0 selection objective is
  clearly below the rule's, and fix the warm start first.
- **Training.**
  - Cache reward with `lam` 0.3, overflow penalty 0.5, context limit 4,000.
  - 30 updates with validation every 5, learning rate 1e-4.
  - Seeds 0, 1 and 2, run in parallel.
  - The checkpoint is `best.pt`, chosen on validation tasks 31 to 60.
  - The gate threshold is fixed at 0.5 (not tuned).
  - Stop rule: if no seed beats its own update-0 selection objective by update 20, the result is
    reported as a cloned rule, not a learned improvement.
- **Reporting.**
  - Validation tasks 61 to 140 (80 tasks). The script checks first that no earlier record uses
    them, and aborts otherwise.
  - Seeds 0, 1 and 2 (training seed s is run with episode seed s), 240 episodes per method.
  - Every method runs in one batch, with paired bootstrap intervals.
  - Per-seed results and the selected update are reported.
- **Primary targets.**
  1. Success above full history, with the interval excluding zero.
  2. Objective (success − 0.3 × cost / Z − 0.5 × overflow, the quantity PPO is trained on)
     above fixed-trigger compaction at its tuned knob, paired by task, with the interval
     excluding zero. This replaces a cost-only target before any run: with about ±13% cost
     intervals on 80 tasks, a roughly 10% cost gain could be real and still miss. The claim it
     supports is "a better success–cost trade-off than the tuned fixed trigger", not "cheaper".
- **Secondary.**
  - Cost and success against fixed-trigger compaction, reported separately.
  - Forced (safeguard) edits reported apart from gate-chosen edits for PPO and the rule.
  - Cost per success and objective against every method.
  - Cost and success against threshold compaction, masking, CADOC and break-even.
  - If a target is missed, the result is reported as it is.
- **Claims.**
  - Target 1 alone is not evidence of learning, because the safeguard helps any method.
  - Only target 2 supports "learned timing beats a tuned fixed trigger".
- **Split discipline.**
  - The test split is not touched.
  - Every `run_eval` call passes `--split valid`.
  - Command: `scripts/gate_study.sh tune | train SEED | report`.

### 11.1 Result (run 2027-01-02): target 1 met, target 2 not met (tie)

**Tuning and go/no-go (tasks 1 to 30).**
- Fixed-trigger compaction was best at trigger 3,000 with target 2,000 (objective 0.284). Second was trigger 4,000 with target 2,000 (0.257).
- Go/no-go: the per-task choice of trigger scored 0.282 against 0.250 for the best single trigger, a gap of 0.032. This cleared the 0.02 bar, so the check said GO.
- Knobs selected for the other baselines:
  - threshold compaction 3000
  - masking 1
  - CADOC 3
  - sliding window 1
  - break-even (3000, 1.0, 0.5)

**Warm start and training.**
- The cloned gate agreed with the rule on 97 to 99% of editable turns.
- Selection objective on tasks 31 to 60:

  | Seed | Updates 0 / 5 / 10 / 15 / 20 | Selected checkpoint |
  |---|---|---|
  | 0 | 0.146 / **0.212** / 0.083 / 0.109 / 0.060 | update 5 |
  | 1 | 0.097 / 0.044 / 0.010 / **0.123** / −0.008 | update 15 |
  | 2 | **0.248** / 0.077 / 0.142 / 0.092 / 0.016 | update 0 (the cloned rule) |

- Later updates were lower for every seed; seed 0 reached −0.100 at update 25 and −0.018 at update 30.
- Two seeds improved on their own update 0 before update 20, so the stop rule did not trigger. The gain is small and the trend after it is downward.

**Reporting set: tasks 61 to 140, 240 episodes per method, 4,000 tokens.**
- Tasks 1 to 60 are "look at" and "pick and place" tasks, while tasks 61 to 140 are clean, heat, cool and two-object tasks, because the split is ordered by task type.
- So the trigger and the checkpoints were chosen on easier task types than the ones reported. This is a confound.

| Method | Success | Cost / episode | Cost / success | Objective | Overflows | Edits / episode |
|---|---|---|---|---|---|---|
| Full history | 16.7% | 0.00628 | 0.0377 | −0.570 | 200 | 0 |
| **PPO compaction timing (ours)** | **65.0%** | 0.01820 | 0.0280 | −0.278 | 0 | 6.0 |
| Fixed-trigger compaction (3000, 2000), tuned | 63.7% | 0.01786 | 0.0280 | −0.273 | 0 | 5.8 |
| Same operator, compact only at the limit (4000, 2000) | 71.7% | 0.01778 | 0.0248 | −0.190 | 0 | 3.1 |
| Threshold compaction (3000) | 64.6% | 0.01698 | 0.0263 | −0.220 | 0 | 7.7 |
| Break-even rule | 63.7% | 0.01727 | 0.0271 | −0.243 | 0 | 7.7 |
| Observation masking (1) | 46.2% | 0.01977 | 0.0427 | −0.558 | 0* | 31.9 |
| CADOC-style rule (3) | 18.3% | 0.00903 | 0.0492 | −0.685 | 196 | 2.6 |
| Sliding window (1) | 17.5% | 0.01715 | 0.0980 | −0.699 | 0* | 42.4 |

\* Masking and sliding window never overflow, but they mostly fail by reaching the step limit.

**Against the targets.**
- **Target 1 (success above full history): met.** The gain is +48.3 pp [+38.3, +58.8].
- **Target 2 (objective above the tuned fixed trigger): not met.** The difference (rule − PPO) is +0.004 [−0.072, +0.083], which is a tie.
- **Secondary results, paired against PPO:**
  - PPO has a reliably higher objective than full history (by 0.293 [0.120, 0.472]), CADOC (0.408), masking (0.280) and sliding window (0.422).
  - It ties threshold compaction, break-even, the tuned fixed trigger and the compact-at-the-limit variant. None of these differences excludes zero.
  - Threshold compaction is 6.7% cheaper than PPO [1.1, 12.4] at the same success.
- **Per seed (success, cost):**

  | Seed | Success | Cost / episode |
  |---|---|---|
  | 0 | 67.5% | 0.01798 |
  | 1 | 62.5% | 0.01854 |
  | 2 | 65.0% | 0.01807 |

- **Forced edits.** The safeguard never fired for PPO (0 forced edits), so every PPO edit was chosen by the gate.

**Reading.**
- Almost all of the gain over full history comes from one large compaction done before the context limit, which is this project's operator and safeguard.
- Learned timing did not beat a tuned fixed trigger.
- On these task types, compacting as late as possible (at the limit) had the best point estimates for success and cost per success. This was observed on the reporting set and not pre-selected: it was second on the tuning tasks. Its +6.7 pp over PPO has an interval of [−1.2, +14.6], which includes zero.
- The claim supported here is "one cache-aware large compaction before overflow, learned or rule-timed, beats per-item editing methods under cache pricing". "Learned timing beats tuned rules" is not supported.

**Limitations.**
- One 14B model and one benchmark.
- A 4,000-token budget and illustrative cache prices.
- About 770 training episodes per seed.
- The selection sets differ in task type from the reporting set.

Records are in `results_from_vm/gate_study/`, logs in `results_from_vm/gate_logs/`, and checkpoints in `results_from_vm/gate_ckpt/`.
