# Noesis

**Cache-aware memory management for LLM agents, learned with reinforcement learning.**

An LLM agent resends its whole history on every step, so prompts and bills grow
each turn. Model servers bill a repeated prompt start (the cached prefix) at a
discount, so deleting or shortening an early step can make the bill *larger*:
everything after the edit loses the cache discount. Noesis trains a small PPO
controller that decides, before every model call, whether to edit the history
and, if so, whether to KEEP, COMPRESS or PRUNE each past step. It is rewarded for
task success minus the cache-adjusted cost. The agent model (Qwen2.5-14B-Instruct-AWQ
served by vLLM) stays frozen; only the controller learns. The benchmark is ALFWorld,
a text-based household simulator.

Current status: the selected checkpoints reach 73.3% on 15 validation tasks × 3
seeds and make **zero memory edits**, so they match full history. This is a
preliminary result, not a claim of savings. See [docs/vm-runbook.md](docs/vm-runbook.md)
for the runs still to do.

## Quick start (GPU VM)

```bash
git clone <this repo> ~/noesis && cd ~/noesis
./run.sh                                         # first time: installs, downloads, starts vLLM and the demo
ssh -N -L 18080:127.0.0.1:8080 ubuntu@VM_IP      # on your laptop, then open http://127.0.0.1:18080
```

On a VM that is already set up, `scripts/serve.sh start && scripts/serve.sh wait 1200 && scripts/demo.sh`
starts vLLM and the demo without reinstalling. For a gated Hugging Face artifact, run
`HF_TOKEN='hf_...' ./run.sh`; never commit the token.

`run.sh` needs Ubuntu/Debian, an NVIDIA GPU with enough VRAM for the 14B AWQ
model, internet access and about 30 GB of disk. It does not train or run the
final evaluation. Keep its terminal open while the demo runs; Ctrl-C stops the
demo and vLLM (`NOESIS_KEEP_VLLM=1` keeps vLLM running).

## What the website shows

The page has four tabs under a sticky top bar:

- **Overview**: what the project does and what happens on each turn.
- **Run**: pick a task, a memory manager and a seed, then press **Run episode**.
  Each real Qwen call appears as it finishes: the model output, the ALFWorld
  response, the memory decision, the edit-gate probability, prompt size, a
  per-turn cost chart split by cache outcome, Qwen time and controller time.
- **Compare**: every finished run on the same task and seed, side by side:
  tokens, simulated cost and its change against no controller, cached share,
  edits, Qwen time per call and controller time per decision.
- **Guide**: a glossary and a description of each memory manager.

Memory managers you can run on the same task and seed:

| Option | What it does |
|---|---|
| Noesis controller | The trained PPO checkpoint, unchanged |
| No controller | Full history; the baseline |
| Sliding window | Drops steps older than the last 2 turns |
| Observation masking | Replaces observations older than 2 turns with a placeholder |
| Threshold compaction | Above 3,500 prompt tokens, compresses then prunes old observations |
| Forced edits (demo) | Above 80% prompt fill, compresses or prunes the oldest observation by coin flip, so edits are visible; not a learned result |

Only one episode runs at a time. Browsing never triggers inference, and only
validation tasks are exposed. Downloaded episodes (JSON) can be reopened on the
page without the model server. Costs use the `local-vllm-illustrative` profile:
simulated normalized units, not money or measured vLLM cache hits.

## Comparing methods offline

Both commands read saved `records.jsonl` files and need no GPU:

```bash
python -m memory_rl.evaluation.compare results/*/records.jsonl   # every method vs full history, paired 95% CIs
python -m memory_rl.evaluation.reprice results/*/records.jsonl   # same episodes re-billed at other cache-read prices
```

## Configuration

The existing `.env` is read by the model client. Never commit credentials.

```dotenv
NOESIS_LLM_BASE_URL=http://127.0.0.1:8001/v1
NOESIS_LLM_MODEL=Qwen/Qwen2.5-14B-Instruct-AWQ
NOESIS_LLM_API_KEY=local-noesis
NOESIS_LLM_MAX_CALLS=200
```

Optional environment overrides:

- `NOESIS_CHECKPOINTS`: directory containing `<run>/best.pt` and
  `<run>/history.json`. Default: `results/alfworld_14b_actions_v1/sweep`.
- `ALFWORLD_DATA`: installed dataset directory; otherwise the ALFWorld cache.
- `NOESIS_VENV`: virtual environment path; default: `$HOME/.venvs/myenv`.
- `NOESIS_WEB_PORT`: web port for `scripts/demo.sh`; default: `8080`.

The live runner checks the checkpoint's environment, model, exact tokenizer
revision, schema and saved loop configuration. It does not accept arbitrary
paths from browser requests. The tokenizer must already be cached locally.
Checkpoint selection is not retuned by the application, and the final test
split is not exposed.

## Measured limitations

The completed sweep is preliminary: one seed, up to 10 updates per run, and
30 validation tasks. Both selected λ=0.3 controllers recorded 73.3% success
with **zero memory edits** in their best validation rows. This does not
establish better memory management than full history.

The web demonstration uses those actual policies unchanged. A run may succeed
or fail; it is not a guaranteed-success animation. Costs under
`local-vllm-illustrative` are **simulated normalized units**, not measured USD,
GPU rental savings, or actual vLLM prefix-cache hits.

## Training and evaluation

Use the existing `myenv` environment for all Python operations:

```bash
~/.venvs/myenv/bin/python -m memory_rl.smoke
~/.venvs/myenv/bin/python -m pytest
~/.venvs/myenv/bin/python -m ruff check src tests
~/.venvs/myenv/bin/python -m mypy
```

Provisioning and resumable training remain separate from the web application:

```bash
scripts/setup.sh
scripts/training.sh --stage gate
scripts/training.sh --stage sweep
```

Do not accidentally run `--stage all`: it includes the larger training stage
and final evaluation. See `docs/training-reliability.md` for recovery, early
stopping, inference timeouts and controller-only Hub upload procedures.

## Docker

The image contains only the CPU controller runtime, ALFWorld/TextWorld adapter,
HF tokenizer support, and built web interface. It does not serve or contain the
frozen LLM, train anything, download benchmark data, or bundle checkpoints.

On a Linux GPU host with the existing inference service, configure
`ALFWORLD_DATA`, `NOESIS_CHECKPOINTS`, and `HF_HOME` as **absolute host paths**,
then:

```bash
docker compose up --build
```

Compose uses host networking to reach the existing loopback model endpoint;
the web application itself binds to loopback. Configs, controllers and dataset
mounts are read-only; the HF cache is a separate mount. The native
`scripts/demo.sh` path is recommended on the already-provisioned VM.

## Testing policy

Application code supports only ALFWorld and real OpenAI-compatible inference.
Unit tests explicitly inject protocol doubles under `tests/` to test masks,
accounting, errors and recovery without network calls; those doubles cannot be
selected through any application configuration. Real dataset integration tests
require ALFWorld assets and explicit opt-in.

Keep secrets, raw datasets, generated results, caches, and checkpoints out of
git. Research claims must match measurements; a negative result is valid.
