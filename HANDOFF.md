# Handoff (2027-01-02)

**Goal:** finish the 4,000-token cache-PPO retrain and evaluate it under the protocol in RESULTS.md §10 (target: success above full history and cost below masking and threshold compaction, with intervals excluding zero).

**Decisions:** lam 0.3, overflow penalty 0.5, keep_bias 1.0, no_edit_bias 0.0, 40 updates, seeds 0/1/2, cache variant only, checkpoint selection on valid tasks 31–60, threshold tuning on 16–30, reporting on 1–15. Amendments are already written into §10. Do not change them after seeing results.

**Files:** commit 45dd055 pushed (train.py flags, run_eval test-split guard, RESULTS.md §9.3/§10). Uncommitted: RESULTS.md §10 amendment (no_edit_bias 0, 40 updates). The VM's `~/noesis/c4000_train.sh` and `eval_c4000.sh` are untracked; backups and checkpoints are in `results_from_vm/c4000_ckpt/`.

**State:** training paused with recovery.pt saved. Seeds 0/1/2 are at 18/16/15 of 40 updates. At update 10 (held out), seed 0 made 0 edits with 40% success, seed 1 9.3 edits with 36.7%, seed 2 12.9 edits with 56.7%. 43–63% of episodes still overflow.

**Open problems:** edits may remove too little to prevent overflows, so a win is not guaranteed; if it misses, report a negative result. Test-split runs from 2027-01-01 are quarantined; never use them. Always pass `--split valid` to run_eval.

**Next step:**
1. Get the new VM IP from the user (it changes on every start). SSH in with `-i ./jarvislabs`.
2. If `~/noesis/checkpoints/*c4000_kb1_nb0` is missing, copy it back from `results_from_vm/c4000_ckpt/`.
3. Start vLLM: `NOESIS_VLLM_MAX_SEQS=36 scripts/serve.sh start`, then `scripts/serve.sh wait 900`.
4. Resume the seeds: `RESUME=1 ./c4000_train.sh cache 1.0 $s` for s in 0 1 2, with setsid nohup. This takes about 45 min.
5. Run `./eval_c4000.sh`, about 25 min.
6. Copy `results/c4000_eval` back, write the results into RESULTS.md §10, then commit and push (no co-author line).
