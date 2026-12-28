# VM runbook: work that needs the GPU

Everything here needs the Jarvislabs GPU VM running Qwen through vLLM. Work that
needs no GPU (website, comparison and repricing tools, README) is already done.
Do the steps in order. Check one off by deleting it from this file in the commit
that finishes it.

Ground rules (from CLAUDE.md): validation split only, never `--split test`; at
least 3 seeds; never invent or round up numbers; illustrative values are
labelled. The `--allow-paid` flag in the scripts is required by the
OpenAI-compatible client even for the local vLLM endpoint. Never point
`NOESIS_LLM_BASE_URL` at a paid provider.

## 0. Start the VM and pull

Jarvislabs usually gives a resumed instance a new IP. Take the SSH line from the
dashboard.

```bash
ssh -o IdentitiesOnly=yes -i ./jarvislabs ubuntu@NEW_IP
cd ~/noesis && git pull
scripts/serve.sh start && scripts/serve.sh wait 1200      # vLLM healthy on 127.0.0.1:8001
```

## 1. Back up the existing records (no GPU time)

The local copies were lost in a reboot. Copy the preliminary records off the VM
before anything overwrites them. From the laptop:

```bash
mkdir -p results_from_vm
scp -i ./jarvislabs -r 'ubuntu@NEW_IP:~/noesis/results/preliminary_*_valid15' results_from_vm/
```

`results_from_vm/` is git-ignored. Then, with no GPU needed:

```bash
python -m memory_rl.evaluation.compare results_from_vm/*/records.jsonl --out results_from_vm/comparison.md
python -m memory_rl.evaluation.reprice results_from_vm/*/records.jsonl --csv results_from_vm/price_sensitivity.csv
```

The repricing table is the price-sensitivity result: the same episodes billed at
cache-read multipliers 0.05 to 1.0. With zero edits in the PPO runs, PPO should
equal full history at every price; the rule baselines from step 2 are the ones
whose ranking can flip with price.

## 2. With vs without the controller (main result for the review)

The 15 validation tasks × seeds 0, 1, 2, with full history, PPO (cache and token
reward) and four rule baselines, all on the same tasks and seeds:

```bash
scripts/run_preliminary_eval.sh --include-token --baselines --overwrite
```

Drop `--overwrite` if step 1's records should be kept rather than re-run. Then,
on the laptop after copying the new `results/preliminary_*_valid15` folders:

```bash
python -m memory_rl.evaluation.compare results_from_vm/*/records.jsonl --out results_from_vm/comparison.md
```

**GPU time.** Estimate it before launching: each existing
`results/preliminary_*_valid15/summary.json` has `elapsed_s` for one method (45
episodes). The new run is 7 methods, so roughly 7 × that, less what step 1 keeps.
Tell the user the estimate and get an OK before starting.

What to expect: PPO made zero edits before, so it should tie full history on
success, tokens and cost. It differs only by controller time (now recorded as
`controller_latency_s`, a fraction of a millisecond per decision on CPU). The rule
baselines edit, so they are where token and cost differences show up.

## 3. Real sample episodes for the website

The public preview artifact currently shows a hand-written sample. Replace it with
real runs:

1. Start the website (`scripts/web.sh`) and open it through the SSH tunnel.
2. On one task and seed, run **Noesis controller**, then **No controller**, then
   **Observation masking**. Press **Download JSON** after each.
3. Build the preview from those files instead of the hand-written sample: put
   them in one `{"note": ..., "episodes": [...]}` file next to the built page as
   `sample-episodes.json` (built with `VITE_SAMPLE=1 npx vite build --base=./`).
   Change the sample notice in `web/src/App.jsx` to say the episodes are real
   recorded runs, with task, seed and date.

Downloaded episodes contain real ALFWorld observations. Keep them out of git.

## 4. Make the controller edit (retraining; optional, costs GPU hours)

The selected checkpoints never edit, so they can at best tie full history. The
4 tasks that overflow the 6,000-token context are where editing could win.
Options, cheapest first:

- Train with a tighter context limit (for example 4,000 tokens) so overflow is
  common during training and the controller must learn to edit to finish.
- Lower the initial `no_edit_bias` (currently 1.0) and `keep_bias` (3.0) so early
  policies explore editing.
- A penalty on context overflow is already implied by failure (no success
  reward). An explicit extra penalty is a reward change: record it as a new
  variant, never as the old checkpoint.

Use `scripts/training.sh --stage sweep` with a new run name. Select on
validation, then re-run step 2 with the new checkpoint. Get the user's OK on
GPU hours first.

## 5. Final test evaluation (once, at the end)

Only after the protocol and checkpoints are frozen: `configs/evaluation.yaml`
(134 test tasks × 3 seeds). This is run once and is the user's decision.
