# Handoff (2027-01-02, evening)

**Goal:** get a learned, cache-aware PPO memory controller that beats the rule baselines on ALFWorld.

**Done:** the 4,000-token retrain and its evaluation ran under the RESULTS.md §10 protocol. The result is negative and is written up in §10.1.
- PPO reached 66.7% success against 60.0% for full history; the interval includes zero.
- Threshold compaction (3000) reached 84.4% at a cost not distinguishable from PPO's.
- Every seed ended at 0 greedy edits.

**Files:**
- RESULTS.md §10.1 and the NEXT_STEPS.md update.
- Records: `results_from_vm/c4000_eval/` (gitignored).
- Logs: `results_from_vm/c4000_logs/`.
- Checkpoints: `results_from_vm/c4000_ckpt/`.

**Rules:**
- Tasks 1–15 have now been seen with this controller.
- Do not reuse them as a fresh holdout.
- Never use the quarantined test-split records.
- Always pass `--split valid` to run_eval.

**Open:** the winning rule makes about 2 large edits per episode, while PPO makes about 20 small ones or none.

**Next step (only if the user wants another attempt):**
1. Write a new protocol first, for example a warm start from threshold compaction or a per-edit cost.
2. Report on validation tasks 61+, which appear unused; verify this first.
3. Keep VM time minimal.
