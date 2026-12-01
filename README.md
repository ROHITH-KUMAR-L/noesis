# Noesis: Cache-Aware RL Memory Controller for LLM Agents

Research prototype for our AIML EL project. A frozen LLM agent works in **ALFWorld** (core)
and **WebShop** (stretch). Before every LLM call, a small **PPO** controller decides whether to edit the
agent's history at all, and if so chooses **KEEP / COMPRESS / PRUNE** for each past step.

The twist: the reward is **task success minus the real API cost after prompt-caching
discounts**, not the raw token count. Pruning an old message breaks the cached prefix and
re-bills everything after it, so *fewer tokens does not always mean a smaller bill*. An
extension (stretch) adds **budget-constrained** control (PPO-Lagrangian, budget-conditioned policy).

> **Status: Phases 0–6 done (140 tests pass, 1 skipped). Phase 8 (final evaluation) is next.**
> PPO has only been trained on the toy KeyHunt env with a mock LLM, judged on the validation
> split. No test-split, ALFWorld or real-LLM result exists, so all hypotheses (prd.md §4) are
> untested. Nothing here may be reported as a measured result until it comes from a real run.
> Details and next steps: [`state.md`](state.md).

| Document | Purpose |
|---|---|
| [`CLAUDE.md`](CLAUDE.md) | Agent guidance; authoritative on **scope, novelty claims and prior art** |
| [`prd.md`](prd.md) | Requirements: problem, goals, hypotheses, metrics, **phases and work split** |
| [`plan.md`](plan.md) | Implementation contract: invariants, interfaces, per-phase tests and exit gates |

## Requirements

- Python **3.11+**; use **3.11** to match CI. On 3.12+, uv resolves numpy ≥ 2.5, whose type
  stubs make `mypy` (checking as 3.11) fail on `ndarray.max()`/`.min()`.
- [`uv`](https://docs.astral.sh/uv/) for installs
- Docker + `docker compose` (optional, for the image workflow)
- Later phases: a GPU for the vLLM-served frozen LLM (see prd.md §9)

Install into your virtualenv (editable, with dev tools):

```bash
uv venv .venv --python 3.11      # or reuse an existing env
uv pip install -e ".[dev,web]"
uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # [rl] extra, CPU
```

Without installing, prefix commands with `PYTHONPATH=src`.

## Commands

Run in this order; each exits nonzero on failure (CI does the same):

```bash
python -m memory_rl.smoke     # smoke: installation is usable
ruff check .                  # lint
mypy                          # typecheck
python -m pytest              # tests
```

Entry points (see plan.md §11):

```bash
python -m memory_rl.cost.cache_sim --demo                                    # cost simulator demo
python -m memory_rl.envs.agent_loop --env toy --llm mock                     # agent episodes
python -m memory_rl.evaluation.run_eval --config configs/baselines.yaml      # baselines
python -m memory_rl.controller.train --config configs/ppo.yaml               # PPO (needs torch)
scripts/train_sweep.sh checkpoints                                           # 18 PPO runs

# Train the controller against a real frozen LLM (any OpenAI-compatible endpoint,
# configured in .env). --allow-paid is required because a real endpoint can bill.
python -m memory_rl.controller.train --config configs/ppo.yaml --llm openai --allow-paid
python -m memory_rl.web                    # demo UI on :8000; build first: cd web && npm i && npm run build
```

### Training against a real LLM

`--llm mock` (the default) is deterministic and needs no network. `--llm openai`
uses `NOESIS_LLM_BASE_URL`, `NOESIS_LLM_API_KEY` and `NOESIS_LLM_MODEL` from `.env`
(vLLM, Ollama, llama.cpp, OpenRouter, OpenAI, …) for **both** the calibration pass
(which sets `Z`) and every training/validation episode. Two things to know:

- `NOESIS_LLM_MAX_CALLS` is a hard per-process cap; raise it well above
  `calibration_tasks + updates × episodes_per_update + validation` or training stops.
- Set `tokenizer: hf:<served-model-id>` (aliases: `tiktoken:<encoding>`,
  `test:char`) so token counts come from the served model's vocabulary and chat
  template. The HF adapter verifies that per-message rendering is prefix-stable
  and refuses to run otherwise.

### ALFWorld on a GPU box

```bash
scripts/setup.sh        # venv + torch/vLLM/ALFWorld, data, weights, serve, health check
scripts/training.sh     # gate -> pilot -> lambda sweep -> main -> final eval
```

`setup.sh` installs text-only ALFWorld (no THOR/MaskRCNN), downloads the
~2.1 GB splits, prefetches the HF tokenizer and weights, writes a mode-600
`.env`, and starts one quantized vLLM service on GPU 0 (`scripts/serve.sh`).
The ALFWorld controller configuration now explicitly selects `device: cuda`;
this device is recorded in checkpoints.

`training.sh` enforces the plan gates, in order:

1. **gate** — full-history success on 20 `valid_seen` tasks must reach 20%, or it
   exits 3 and tells you to change models rather than train on an incompetent one.
2. **pilot** — 10 updates; if train success does not move, it exits 4 before
   spending GPU-days. It prints measured `s/update` and an extrapolated estimate.
3. **sweep** — λ ∈ {0.3, 1, 3} × {cache, token}, one seed, 10 updates each;
   validation every 2 updates with patience 3; λ picked on validation. A run with
   no validation-objective improvement for 3 checks stops early, saving the
   remaining rollout budget.
4. **main** — best λ per variant × 3 seeds × 120 updates; early stopping is off
   by default (`MAIN_PATIENCE=0`). Controller checkpoints upload to public HF
   repository `rohithkumarl/noesis` in run-specific folders.

```bash
SWEEP_UPDATES=10 scripts/training.sh --stage sweep
```

Both limits are overridable: `SWEEP_UPDATES`, `SWEEP_VALIDATE_EVERY`,
`SWEEP_PATIENCE`, `MAIN_PATIENCE`. Early stopping is judged only on the fixed
validation tasks, never on the noisier sampled training episodes. The sweep and
final evaluation never upload, so they do not ask for an HF token.
5. **final** — baselines and both controllers on all 134 `valid_unseen` tasks.
   Run this once; it is the test split.

There is no W&B dependency. Metrics remain in `history.json` / `metrics.csv`.
The model, tokenizer revision, git commit, feature schema, device, and seed are
recorded in checkpoint metadata. Modeled local costs are illustrative units,
not measured GPU rental savings.

#### Pilot-only demonstration and interruption recovery

After a passed gate, run just the pilot inside tmux:

```bash
RUN_DIR=results/alfworld_14b_actions_v1 WORKERS=12 scripts/training.sh --stage pilot
```

The script passes `--resume` automatically. Repeating that exact command
restores the last completed optimizer update, RNGs, history, calibration, and
any pending validation. An unfinished rollout is repeated; earlier completed
updates are not. Validation or Hub failures do not discard the saved controller.
Direct Python invocation must explicitly pass `--resume` for an existing run.
Incompatible config/model/tokenizer/prompt/schema changes are rejected.

`run_eval --edit-threshold 0.3` lowers the greedy `p(EDIT)` boundary without
retraining; the result label records `@t0.3`. Tune it on validation only.

An ALFWorld simulator exception (for example its internal handcoded expert
raising `IndexError`) now ends only that episode as `fatal_error`; it no longer
aborts the update. The episode is counted as a failure.

A local engine shared by 12 workers can queue a request for minutes. The client
allows 180 s per attempt and 3 retries (`NOESIS_LLM_TIMEOUT_S`,
`NOESIS_LLM_MAX_RETRIES`); a timeout aborts only the in-flight rollout and
resumes from the last completed update. If timeouts repeat, check
`vllm:num_requests_waiting` and KV-cache use before lowering `WORKERS`.

Every update saves `recovery.pt` and a deployable `last.pt` **before validation**.
`best.pt` is selected only after successful validation. The recovery file is
trusted local state (including optimizer/RNG); never load untrusted PyTorch files.
Phase/episode events print immediately; a heartbeat prints every 30 seconds.
`status.json` describes the last phase, and `history.json` contains completed
updates even before the entire run finishes.

The controller supports 128 items, covering the full no-edit 50-step ALFWorld
episode. Old 64-item checkpoints are intentionally rejected rather than silently
truncating history. The old crashed pilot with no saved checkpoint cannot be
recovered, but its passed gate and model downloads do not need to be repeated.

Exit code 4 means the pilot's improvement guard failed **after training**:
checkpoints and validation results still exist. A trained pilot demonstrates the
pipeline; it does not automatically establish superiority over baselines.

Hub account lookup is not a training prerequisite. If Hub authentication is
unavailable, choose local artifacts explicitly (no token prompt or Hub upload):

```bash
NOESIS_UPLOAD=0 RUN_DIR=results/alfworld_14b_actions_v1 WORKERS=12 scripts/training.sh --stage pilot
```

This disables implicit Hugging Face authentication for public model/tokenizer
loading and keeps checkpoints/results locally. Upload them separately once
credentials are repaired; a completed stage marker does not trigger a later upload.

Upload an existing run without retraining or reloading the model:

```bash
HF_TOKEN=hf_... ~/.venvs/myenv/bin/python -m memory_rl.controller.tracking \
  --run results/alfworld_14b_actions_v1/pilot/ppo_cache_lam1_local-vllm-illustrative_s0_pilot \
  --repo rohithkumarl/noesis
```

Only controller artifacts (`best.pt`, `last.pt`, `history.json`, `metrics.csv`)
are pushed; the frozen LLM never is.

| Split | ALFWorld dir | Use |
|---|---|---|
| `train` | `json_2.1.1/train` | training + reward calibration |
| `valid` | `json_2.1.1/valid_seen` | gates, λ sweep, checkpoint selection |
| `test` | `json_2.1.1/valid_unseen` | one final evaluation only |

## Phases

| Phase | Name | Status |
|---|---|---|
| 0 | Setup (package, Docker, CI) | ✅ |
| 1 | Memory engine + token accounting | ✅ |
| 2 | Cache-aware cost model (pricing profiles, prefix-cache simulator) | ✅ |
| 3 | Frozen-LLM agent harness (vLLM, test fixtures, ALFWorld; WebShop is stretch) | Operator-reported ALFWorld validation gate: 13/20; see `state.md` |
| 4 | Controller MDP + cache/token reward | ✅ |
| 5 | Baselines (window, obs masking, LLMLingua, threshold compaction, CADOC-style, …) | ◐ LLMLingua not wired into `run_eval` |
| 6 | PPO controller (cache-reward and token-reward variants) | Toy/CUDA recovery tests; real ALFWorld training result still pending |
| 7 | Budget-constrained extension (PPO-Lagrangian, budget-conditioned), *stretch* | ☐ |
| 8 | Final evaluation (success vs modeled-cost Pareto) | No final ALFWorld test results yet; illustrative costs are not real bills |
| 9 | Ablations, novelty re-check, report | ☐ |

## Web demo

The demo is **model-free and offline**: a deterministic scripted LLM, the toy
`keyhunt` environment, the prefix-cache simulator and two small trained
controllers. It needs no GPU, no vLLM and no API key, so it behaves identically
on a laptop and on stage.

```bash
docker compose up --build        # UI + API on http://127.0.0.1:8080
```

or, without Docker:

```bash
cd web && npm ci && npm run build && cd ..
python -m memory_rl.web --port 8000
```

What it shows, all computed live by the same harness used for evaluation:

- **Episode replay** — two policies on the same task, prompt-token ledger split
  by how the provider bills cached, written, uncached and output tokens, plus
  the verdict (`success`, `context_overflow`, `step_limit`, `env_done`).
- **Published controllers** — the real ALFWorld sweep checkpoints (frozen 4-bit
  Qwen) are selectable next to the toy ones and are labelled with their
  environment and model. Selecting one on a toy task is explicitly marked as
  zero-shot transfer; it behaves like full history there because it learned
  `NO_EDIT` on ALFWorld.
- **Guided scenarios** — four measured walkthroughs: full history overflowing
  the budget, a blind window losing a key, edits that shrink tokens but raise
  the bill, and the token-reward controller over-editing. Regenerate after any
  change with `python scripts/build_demo_scenarios.py`.
- **Cache playground** — the same call sequence under `never_prune` versus
  windowing / compaction, with the break-even visible.
- **Results** — a measured toy comparison (three seeds, scripted LLM), plus a
  table of every controller's real validation rows read from its `history.json`
  (ALFWorld: single seed, 10 updates, 30 `valid_seen` tasks).

The image is CPU-only: multi-stage build, Vite bundle built with Node and then
discarded, CPU torch pruned of headers and tests. `checkpoints/` and `results/`
are not mounted or baked; only the small committed `demo/` artifacts travel with
the image, and `configs/` is mounted read-only.

## Docker

```bash
docker compose build
docker compose up -d            # demo on http://127.0.0.1:8080
docker compose run --rm app python -m memory_rl.smoke
```

- Docker is limited to the CPU web demo; training, vLLM and the frozen LLM are
  not in the image or Compose file.
- CI builds the image, waits for `/api/meta`, checks `/api/scenarios`, runs the
  smoke module, and enforces a 1.3 GiB size budget (CPU torch is the floor).

## Layout

```text
pyproject.toml     packaging, ruff/mypy/pytest config
src/memory_rl/     memory/, cost/, llm/, envs/, controller/, baselines/, evaluation/, web/
                   (plan.md §5); environment/ + answering/ are the legacy DQN QA env (tests only)
web/               React + Vite demo UI (FastAPI backend is src/memory_rl/web/)
demo/              committed toy policies, summary and guided scenarios for the web demo
tests/             pytest suite; no test may be skipped to make a phase "pass"
configs/           run configs and pricing profiles (YAML); edit these, not constants
data/              raw/ is gitignored; never commit benchmark data
results/           generated output, ignored except .gitkeep
```

## Ground rules

- Never present illustrative or placeholder numbers as measured results.
- Simulator-only labels stay out of policy observations, features and prompts.
- No silent prompt truncation; context overflow and over-budget are recorded failures.
- Prices live only in pricing-profile configs with a source and date.
- Tune on validation only; never on the test split.
- No paid-API spending without explicit approval and a recorded cap.
- Keep credentials, benchmark data, checkpoints, caches and local paths out of git.
