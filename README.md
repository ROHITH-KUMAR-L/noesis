# Noesis

**Cache-aware memory management for LLM agents, learned with reinforcement learning.**

Noesis is a lightweight memory controller for multi-turn LLM agents. Before every model call it decides
whether to edit the agent's history and, if it edits, whether to keep, compress or prune each past step.
It is trained with PPO on the cost that a provider actually bills after prompt-cache discounts, not on a
token count. The agent model stays frozen; only the controller has trainable weights.

## Contents

- [Motivation](#motivation)
- [How it works](#how-it-works)
- [Results](#results)
- [Quick start](#quick-start)
- [Web interface](#web-interface)
- [Evaluation](#evaluation)
- [Training](#training)
- [Configuration](#configuration)
- [Repository layout](#repository-layout)
- [Development](#development)
- [Docker](#docker)
- [Limitations](#limitations)

## Motivation

A multi-turn agent resends its whole, growing history on every call, so each call costs more than the
last. The usual fix is to prune or summarise old context. Model servers, however, bill a prompt start
they have already seen (the cached prefix) at a steep discount. Removing or rewriting an early step
breaks that prefix: every token after the edit is billed at the full price again. A method that sends
fewer tokens can therefore produce a larger bill.

Noesis treats memory editing as a decision with a price. It learns *what* to remove and also *when*
removing anything is worth breaking the cache.

## How it works

```mermaid
flowchart LR
    H[Agent history] --> C{Memory controller<br/>PPO policy}
    C -- "gate: no edit" --> P[Prompt]
    C -- "gate: edit<br/>KEEP / COMPRESS / PRUNE per step" --> P
    P --> L[Frozen LLM<br/>Qwen2.5-14B-Instruct-AWQ on vLLM]
    L --> E[ALFWorld environment]
    E -- observation --> H
    P --> S[Prefix-cache cost simulator]
    S -- "cache-adjusted cost" --> R[Reward:<br/>success − λ · cost]
    E -- "task success" --> R
    R -. trains .-> C
```

- **Controller.** A small network with three heads: an edit gate (edit this turn or not), a masked
  per-step action head (KEEP, COMPRESS or PRUNE, with invalid actions given probability zero), and a value
  head. It reads per-step features (age, size, type, share of the prompt that follows it) and per-call
  features (context fill, last turn's cached fraction, the provider's cache-read price).
- **Cost simulator.** Every prompt is priced by a prefix-cache simulator configured from versioned
  pricing profiles (`configs/pricing/`): uncached input, cache reads, cache writes and output, using the
  frozen model's own tokenizer.
- **Reward.** Task success minus λ times the cache-adjusted cost of the episode. A token-reward variant,
  which penalises prompt tokens instead, is trained the same way as a comparison.
- **Environment.** ALFWorld, a text-based household simulator. Only validation tasks are used for tuning
  and checkpoint selection; the test split is reserved for a single final run.

## Results

Preliminary validation results: 15 ALFWorld validation tasks × 3 seeds (45 episodes per method), with all
methods run under the same load on one NVIDIA H200. Costs are simulated units at a 0.1× cache-read price.
Differences are paired by task with 95% bootstrap intervals; an interval that includes zero is not a
measured difference.

| Method | Success | Cost / episode | Δ cost vs no controller | Edits / episode |
|---|---|---|---|---|
| No controller (full history) | 80.0% | 0.00797 | reference | 0.00 |
| Noesis, cache-aware reward | 80.0% | 0.00812 | +1.9% [−0.6, +5.4] | 0.00 |
| Noesis, token reward | 77.8% | 0.00839 | +5.3% [−0.5, +13.3] | 0.00 |
| CADOC-style rule | 77.8% | 0.00956 | +19.9% [+5.8, +35.3] | 1.42 |
| Threshold compaction | 82.2% | 0.01155 | +44.8% [+13.8, +79.3] | 1.91 |
| Observation masking | 75.6% | 0.01252 | +57.0% [−9.5, +124.9] | 16.22 |
| Sliding window | 68.9% | 0.01244 | +56.0% [−0.9, +110.8] | 21.76 |

- Every hand-written rule that edits memory raised the bill, by 20% to 57%. Editing also made episodes
  longer (19 to 25 model calls against 13.8 for full history).
- The cache-aware reward taught the controller to edit less than the token reward did. At evaluation
  both trained controllers make no edits, so they currently match full history rather than improve on it.
- The controller adds about 2.8 ms of CPU time per turn, against about 640 ms for the model call.

Full tables, latency, price sensitivity, the training sweep and run-to-run variation are in
[RESULTS.md](RESULTS.md).

## Quick start

Requirements: Ubuntu or Debian, an NVIDIA GPU with enough memory for the 14B AWQ model, Python 3.11,
internet access and about 30 GB of disk.

```bash
git clone https://github.com/ROHITH-KUMAR-L/noesis.git ~/noesis && cd ~/noesis
./run.sh                                       # installs, downloads, starts vLLM and the website
```

From your own machine, forward the port and open `http://127.0.0.1:18080`:

```bash
ssh -N -L 18080:127.0.0.1:8080 ubuntu@<vm-ip>
```

On a machine that is already set up:

```bash
scripts/serve.sh start && scripts/serve.sh wait 1200 && scripts/web.sh
```

`run.sh` does not train or run the final evaluation. Ctrl-C stops the website and vLLM;
`NOESIS_KEEP_VLLM=1` keeps vLLM running. For a gated Hugging Face model, pass `HF_TOKEN` in the
environment and never commit it.

## Web interface

| Tab | What it shows |
|---|---|
| Overview | The problem, an interactive prompt-stack illustration of how an edit changes the bill, and the memory managers |
| Run | Runs one episode live: per-turn model output, environment response, memory decision, edit-gate probability, prompt size, a cost chart split by cache outcome, model time and controller time |
| Compare | The validation benchmark table, and every finished live run on the same task and seed side by side |
| Guide | The terms used, what each memory manager keeps, and the commands to run everything |

Memory managers available in the live runner:

| Option | What it does |
|---|---|
| Noesis controller | The trained PPO checkpoint, unchanged |
| No controller | Full history; the reference |
| Sliding window | Drops steps older than the last 2 turns |
| Observation masking | Replaces observations older than 2 turns with a placeholder |
| Threshold compaction | Above 3,500 prompt tokens, compresses then prunes old observations |
| Forced edits | Above 80% prompt fill, compresses or prunes the oldest observation at random, so that edits are visible; not a learned result |

One episode runs at a time, only validation tasks are exposed, and browsing never starts inference.
Episodes can be downloaded as JSON and reopened later without the model server.

## Evaluation

Run every method on the validation split (15 tasks × seeds 0, 1, 2):

```bash
scripts/run_preliminary_eval.sh --include-token --baselines --overwrite
```

Then compare and re-price the saved records. Neither command needs a GPU:

```bash
python -m memory_rl.evaluation.compare results/preliminary_*/records.jsonl \
    --out comparison.md --json web/public/benchmark.json
python -m memory_rl.evaluation.reprice results/preliminary_*/records.jsonl --csv reprice.csv
```

`compare` pairs every method with full history by task and reports success, prompt tokens, cost, cached
share, edits, model latency per call and controller time per decision. `reprice` bills the same episodes
again at cache-read multipliers from 0.05× to 1.0×. [docs/vm-runbook.md](docs/vm-runbook.md) lists the
GPU runs that remain.

## Training

```bash
scripts/setup.sh
scripts/training.sh --stage gate
scripts/training.sh --stage sweep
```

`--stage all` also runs the larger training stage and the final test evaluation; do not run it by
accident. [docs/training-reliability.md](docs/training-reliability.md) covers recovery, early stopping,
inference timeouts and uploading controllers to the Hugging Face Hub.

## Configuration

The model client reads `.env`. Never commit credentials.

```dotenv
NOESIS_LLM_BASE_URL=http://127.0.0.1:8001/v1
NOESIS_LLM_MODEL=Qwen/Qwen2.5-14B-Instruct-AWQ
NOESIS_LLM_API_KEY=local-noesis
NOESIS_LLM_MAX_CALLS=200
```

| Variable | Purpose | Default |
|---|---|---|
| `NOESIS_CHECKPOINTS` | Directory with `<run>/best.pt` and `<run>/history.json` | `results/alfworld_14b_actions_v1/sweep` |
| `ALFWORLD_DATA` | Installed ALFWorld dataset | the ALFWorld cache |
| `NOESIS_VENV` | Python virtual environment | `$HOME/.venvs/myenv` |
| `NOESIS_WEB_PORT` | Port for `scripts/web.sh` | `8080` |

The live runner accepts only a loopback model endpoint, so no paid API can be called from the website.
It checks each checkpoint's environment, model, tokenizer revision, feature schema and loop
configuration before use, and never accepts file paths from the browser.

## Repository layout

```text
src/memory_rl/
  controller/   PPO controller: features, network, environment, reward, training
  cost/         pricing profiles, prefix-cache simulator, cost meters
  memory/       memory store and KEEP / COMPRESS / PRUNE operations
  envs/         ALFWorld adapter and the agent loop
  llm/          OpenAI-compatible client for the frozen model
  baselines/    rule-based memory managers
  evaluation/   evaluation runner, records, metrics, compare and reprice
  web/          FastAPI backend for the web interface
web/            React + Vite front end
configs/        pricing profiles, baselines, PPO and evaluation settings
scripts/        setup, model server, website, training and evaluation scripts
docs/           design notes, novelty check, runbooks
tests/          unit and integration tests
RESULTS.md      all measured results
```

## Development

```bash
uv pip install -e ".[dev,web]"
python -m memory_rl.smoke && ruff check . && mypy && python -m pytest
cd web && npm ci && npm run build
```

CI runs ruff, mypy and pytest on Python 3.11 with CPU-only PyTorch. Unit tests use protocol doubles
under `tests/` for the model and environment, so they need no network or GPU; these doubles cannot be
selected from any application configuration. Tests against the real ALFWorld dataset require its assets
and an explicit opt-in.

## Docker

The image contains the CPU controller runtime, the ALFWorld adapter, tokenizer support and the built web
interface. It does not contain or serve the LLM, train, download benchmark data or bundle checkpoints.
Set `ALFWORLD_DATA`, `NOESIS_CHECKPOINTS` and `HF_HOME` to absolute host paths, then:

```bash
docker compose up --build
```

Compose uses host networking to reach the local model endpoint, and the web application binds to
loopback. Configuration, checkpoints and dataset mounts are read-only.

## Limitations

- Results so far are preliminary: one training seed, up to 10 PPO updates per run, and validation tasks
  only. The test split has not been used.
- The trained controllers make no edits at evaluation, so they do not yet show savings over full
  history. [RESULTS.md](RESULTS.md) lists the experiments that would test this further.
- Costs are simulated units from the cache simulator under an illustrative pricing profile. They are not
  US dollars and not measured vLLM cache hits.
- Model sampling under concurrent batching is not bit-exact between runs; cost differences of about 3% to
  6% are within run-to-run variation.

Generated results, checkpoints, datasets, caches and credentials are kept out of git.
