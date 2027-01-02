# Noesis

**Cache-aware memory management for multi-turn LLM agents, learned with reinforcement learning.**

Noesis is a lightweight memory controller for LLM agents. Before every model call it decides whether
to edit the agent's history. It is trained with PPO on the cost a provider actually bills after
prompt-cache discounts, not on a token count. The agent model stays frozen; only the controller has
trainable weights.

## Contents

- [Motivation](#motivation)
- [System architecture](#system-architecture)
- [Method](#method)
- [Results](#results)
- [Quick start](#quick-start)
- [Training](#training)
- [Evaluation](#evaluation)
- [Web interface](#web-interface)
- [Configuration](#configuration)
- [Repository layout](#repository-layout)
- [Development](#development)
- [Docker](#docker)
- [Limitations](#limitations)

## Motivation

A multi-turn agent resends its whole, growing history on every call. Each call costs more than the last,
and long tasks eventually exceed the model's context limit and fail. The usual fix is to prune or mask
old context.

Model servers, however, bill a prompt prefix they have already seen at a steep discount. Editing an early
step breaks that cached prefix, so every token after the edit is billed at full price again. A method
that sends fewer tokens can therefore produce a larger bill.

Noesis treats memory editing as a decision with a price. It learns *when* an edit is worth breaking
the cache, and it is evaluated on billed cost after caching alongside task success.

## System architecture

```mermaid
flowchart BT
    subgraph ON["ONLINE · one agent turn"]
        direction BT
        ENV["<b>ALFWorld</b><br/>text household tasks<br/>50-step limit"]
        LOOP["<b>Agent loop</b><br/>one LLM call per turn"]
        STORE["<b>Memory store</b><br/>instruction, actions,<br/>observations"]
        subgraph CTRL["Memory controller · ≈121k parameters"]
            direction LR
            FEAT["<b>Features</b><br/>12 per item · 11 per call"]
            GATE["<b>PPO gate</b><br/>EDIT / NO_EDIT<br/>before each call"]
            COMP["<b>Compaction</b><br/>frees ≥ 1,000 tokens<br/>+ overflow safeguard"]
            FEAT --> GATE --> COMP
        end
        LLM["<b>Frozen LLM</b><br/>Qwen2.5-14B-Instruct AWQ<br/>on vLLM · never trained"]
        SIM["<b>Prefix-cache simulator</b><br/>cache reads · writes<br/>versioned pricing profile"]
        ENV -- observation --> LOOP
        LOOP -- action --> ENV
        LOOP -- append --> STORE
        STORE -- state --> CTRL
        CTRL -- edit plan --> STORE
        STORE -- prompt --> LLM
        LLM -- reply --> LOOP
        STORE -- prompt --> SIM
    end

    subgraph OFF["OFFLINE · learning and evaluation"]
        direction LR
        REC["<b>Episode records</b><br/>success, end reason,<br/>tokens, billed cost"]
        REW["<b>Reward</b><br/>success − λ·cost/Z − β·overflow"]
        BC["<b>Warm start</b><br/>behaviour cloning of<br/>a fixed-trigger rule"]
        PPO["<b>PPO training</b><br/>30 updates × 24 episodes<br/>best checkpoint on validation"]
        EVAL["<b>Evaluation</b><br/>run_eval · compare · reprice"]
        WEB["<b>Web interface</b><br/>FastAPI + React"]
        REC --> REW --> BC --> PPO
        REC --> EVAL --> WEB
    end

    ON == "success + billed cost" ==> OFF
    OFF -. "trained gate weights" .-> ON

    classDef learned fill:#fff3e6,stroke:#c2410c,stroke-width:2px,color:#7c2d12
    classDef frozen fill:#eef1f6,stroke:#475569,stroke-width:2px
    classDef cost fill:#e9f8f5,stroke:#0f766e,stroke-width:2px,color:#134e4a
    class GATE,PPO learned
    class LLM frozen
    class SIM cost
    style CTRL fill:#fffaf5,stroke:#c2410c,stroke-width:1.5px
```

## Method

- **Controller.** The network reads per-item features (age, size, type, the share of the prompt that
  follows the item) and per-call features (context fill, last turn's cached fraction, cache prices).
  - A gate head decides whether to edit this turn.
  - A masked item head picks KEEP, COMPRESS or PRUNE for each step; invalid actions get probability
    exactly zero.
  - A value head serves PPO.
- **Compaction mode (the main configuration).** The controller decides only *when* to edit. An edit is
  one large compaction: compress what can be compressed, then prune the oldest tool outputs down to a
  target size.
  - Edits that would free fewer than 1,000 tokens are masked out, so small cache-breaking edits are
    impossible.
  - A safeguard compacts when the prompt would exceed the context limit.
  - The gate is warm-started by behaviour cloning a tuned fixed-trigger rule, then trained with PPO.
- **Cost model.** Every prompt is priced by a prefix-cache simulator using the frozen model's own
  tokenizer. It separates uncached input, cache reads, cache writes and output, with prices from
  versioned pricing profiles.
- **Reward.** Task success minus λ times the cache-adjusted cost (normalised by the cost of full
  history), minus a penalty when the episode ends in a context overflow.
- **Protocol.** Knobs are tuned and checkpoints selected on validation tasks only, on sets disjoint from
  the reporting tasks. Each study's targets are written into [RESULTS.md](RESULTS.md) before it runs.

## Results

ALFWorld, context budget of 4,000 tokens, Qwen2.5-14B-Instruct-AWQ. The reporting set is validation
tasks 61 to 140 (clean, heat, cool and two-object tasks), with 3 seeds, giving 240 episodes per method.
Costs are simulated units at an illustrative 0.1× cache-read price. Intervals are 95% paired bootstrap
intervals over tasks.

| Method | Success | Cost / success | Context overflows | Edits / episode |
|---|---|---|---|---|
| No memory management (full history) | 16.7% | 0.0377 | 200 / 240 | 0.0 |
| CADOC-style rule | 18.3% | 0.0492 | 196 / 240 | 2.6 |
| Sliding window | 17.5% | 0.0980 | 0 | 42.4 |
| Observation masking | 46.2% | 0.0427 | 6 / 240 | 31.9 |
| Threshold compaction | 64.6% | 0.0263 | 0 | 7.7 |
| Break-even rule | 63.7% | 0.0271 | 0 | 7.7 |
| Compaction operator, tuned fixed trigger | 63.7% | 0.0280 | 0 | 5.8 |
| Compaction operator, trigger at the context limit | **71.7%** | **0.0248** | 0 | 3.1 |
| **Noesis PPO, learned compaction timing** | 65.0% | 0.0280 | 0 | 6.0 |

- **Large gain over full history.** A few large, cache-aware compactions per episode (3 to 8) raise
  success from 16.7% to 64–72% and remove every context overflow. The learned controller beats full history by
  **+48.3 points** [+38.3, +58.8].
- **Clear wins over several baselines.** On the combined success–cost objective, the learned controller
  is reliably better than full history, the CADOC-style rule, observation masking and sliding window.
- **Frequent editing costs more per solved task.** Masking and sliding window edit 32 to 42 times per
  episode, solve fewer tasks and run longer episodes (34 to 44 turns against 30 for the learned
  controller), so each solved task costs 0.043 to 0.098 against 0.025 to 0.028 for the compaction
  methods. Cached share is similar (85 to 87%) across these methods.
- **Learned timing ties tuned rules.** On success and on the objective, the controller matches threshold
  compaction, the break-even rule and the tuned fixed trigger; none of those differences excludes zero.
  Threshold compaction is measurably cheaper, by 6.7% [1.1, 12.4]. Compacting only at the limit had
  the best point estimates, but it was not the configuration selected on the tuning tasks.
- **Checkpoint selection.** Validation picked updates 5, 15 and 0 for seeds 0, 1 and 2. For seed 2 that is
  the behaviour-cloned warm start, before any PPO update; later updates lowered the validation objective.
- **Earlier design.** A per-item controller that chose an action for every step learned to stop editing
  altogether (RESULTS.md section 10). That result motivated the compaction mode.

Every table, the pre-registered protocols, the per-seed numbers, cache-price sensitivity and the
negative results are in [RESULTS.md](RESULTS.md).

## Quick start

Requirements: Ubuntu or Debian, an NVIDIA GPU with enough memory for the 14B AWQ model, Python 3.11,
internet access and about 30 GB of disk.

```bash
git clone https://github.com/ROHITH-KUMAR-L/noesis.git ~/noesis && cd ~/noesis
./run.sh                      # installs, downloads the model, starts vLLM and the website
```

Forward the port from your own machine and open `http://127.0.0.1:18080`:

```bash
ssh -N -L 18080:127.0.0.1:8080 ubuntu@<vm-ip>
```

On a machine that is already set up:

```bash
scripts/serve.sh start && scripts/serve.sh wait 1200 && scripts/web.sh
```

`run.sh` serves the model and website only; it does not train or evaluate. For a gated Hugging Face
model, pass `HF_TOKEN` in the environment.

## Training

The compaction-timing study (tuning, go/no-go check, training and reporting) is one script:

```bash
scripts/gate_study.sh tune          # tune fixed-trigger rules, select knobs, go/no-go check
scripts/gate_study.sh train 0       # run seeds 0, 1 and 2 in parallel
scripts/gate_study.sh report        # held-out report, validation tasks 61–140
```

Training a controller directly:

```bash
python -m memory_rl.controller.train --config configs/ppo_alfworld.yaml --allow-paid \
  --variant cache --lam 0.3 --context-limit 4000 --overflow-penalty 0.5 \
  --compaction-target 2000 --warm-start-trigger 3000 --seed 0
```

Runs write `recovery.pt` after every update and resume with `--resume`. A resume with a changed
configuration, model, tokenizer or task set is refused.

## Evaluation

```bash
python -m memory_rl.evaluation.run_eval --config configs/evaluation.yaml --allow-paid \
  --split valid --method timed_compaction --knob "[3000, 2000]" --context-limit 4000 \
  --task-start 60 --tasks 80 --seeds 0 1 2 --out results/timed
python -m memory_rl.evaluation.compare results/*/records.jsonl --objective-z 0.00588325 --out cmp.md
python -m memory_rl.evaluation.reprice results/*/records.jsonl --csv reprice.csv
```

- `run_eval` refuses the test split unless `--split test` is passed explicitly.
- `compare` pairs every method with a reference by task. It reports success, tokens, cost, cached
  share, edits, latency and, with `--objective-z`, the training objective and forced edits.
- `reprice` bills the same episodes again at other cache-read prices. Neither `compare` nor `reprice`
  needs a GPU.

## Web interface

| Tab | What it shows |
|---|---|
| Overview | The problem, an interactive illustration of how an edit changes the bill, and the memory managers |
| Run | One live episode: model output, environment response, memory decision, edit-gate probability, prompt size and cost split by cache outcome |
| Compare | The benchmark table and finished live runs side by side |
| Guide | Terms, what each memory manager keeps, and the commands |

One episode runs at a time, only validation tasks are exposed, and the live runner accepts only a
loopback model endpoint, so no paid API can be called from the website. Each checkpoint's environment,
model, tokenizer revision, feature schema and loop configuration are checked before use.

## Configuration

The model client reads `.env`, which is never committed (see `.env.example`):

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
| `NOESIS_VLLM_MAX_SEQS` | Concurrent sequences for vLLM | `12` |
| `NOESIS_WEB_PORT` | Port for `scripts/web.sh` | `8080` |

## Repository layout

```text
src/memory_rl/
  controller/   features, network, compaction mode, warm start, PPO, training
  cost/         pricing profiles, prefix-cache simulator, cost meters
  memory/       memory store, KEEP / COMPRESS / PRUNE operations, prompt rendering
  envs/         ALFWorld adapter and the agent loop
  llm/          OpenAI-compatible client and tokenizers for the frozen model
  baselines/    rule-based memory managers
  evaluation/   evaluation runner, records, metrics, compare, reprice, robustness
  web/          FastAPI backend for the web interface
web/            React + Vite front end
configs/        pricing profiles, environment, PPO and evaluation settings
scripts/        setup, model server, website, training and study scripts
docs/           requirements (prd.md), implementation plan (plan.md), baselines
tests/          unit and integration tests
RESULTS.md      every measured result and the protocols fixed before each run
```

## Development

```bash
uv pip install -e ".[dev,web]"
python -m memory_rl.smoke && ruff check . && mypy && python -m pytest
cd web && npm ci && npm run build
```

CI runs ruff, mypy and pytest on Python 3.11 with CPU-only PyTorch. Unit tests use test doubles for the
model and environment, so they need no network or GPU. Tests against the real ALFWorld dataset require
its assets and an explicit opt-in.

## Docker

The image contains the CPU controller runtime, the ALFWorld adapter, tokenizer support and the built web
interface. It does not serve the LLM, train, download benchmark data or bundle checkpoints. Set
`ALFWORLD_DATA`, `NOESIS_CHECKPOINTS` and `HF_HOME` to absolute host paths, then:

```bash
docker compose up --build
```

## Limitations

- **One setup.** One benchmark (ALFWorld), one 14B model, a 4,000-token budget and about 770 training
  episodes per seed, all limited by compute.
- **Simulated cost.** Costs come from the cache simulator under an illustrative pricing profile. They
  are not US dollars and not measured vLLM cache hits.
- **Task-type confound.** Tuning and checkpoint selection used easier task types (validation tasks 1–60)
  than the reporting set (61–140), because the split is ordered by task type.
- **Validation only.** Validation tasks 1–140 have all been used. The test split has not been evaluated.

Generated results, checkpoints, datasets, caches and credentials are kept out of git.
