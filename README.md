# Noesis

**Cache-aware PPO memory management for a frozen LLM solving ALFWorld tasks.**

The trained MLP decides whether to edit memory, then chooses KEEP, COMPRESS or
PRUNE for eligible history items. The frozen Qwen model reads the resulting
prompt and chooses an ALFWorld action. Only the controller was trained here;
Qwen is still required for live agent inference. No retraining is needed to
demonstrate a saved controller.

## Live demonstration

Run the application on the GPU VM that already contains the dataset, model
cache, virtual environment, `.env`, and trained controller results.

### Fresh GPU VM

If the VM has only this GitHub checkout, run the root bootstrap. It installs
Python 3.11 when necessary, creates `$HOME/.venvs/myenv`, installs the serving
dependencies, downloads ALFWorld, downloads the public Qwen model and frozen
ALFWorld controller checkpoints from Hugging Face, builds the UI, starts vLLM,
and launches the demo:

```bash
chmod +x run.sh
./run.sh
```

For a private or gated Hugging Face artifact, provide the token without
committing it:

```bash
HF_TOKEN='hf_...' ./run.sh
```

The bootstrap does not train controllers or run the final evaluation. It
requires an Ubuntu/Debian VM with an NVIDIA GPU, internet access, roughly
30 GB free disk space, and enough VRAM for Qwen2.5-14B-Instruct-AWQ. Keep the
terminal running while the web demo is in use; press Ctrl-C to stop the demo
and vLLM. Set `NOESIS_KEEP_VLLM=1` if vLLM should remain running after the
web process exits.

```bash
cd ~/noesis
scripts/serve.sh start
scripts/serve.sh wait 1200
scripts/demo.sh
```

The application binds only to `127.0.0.1:8080`. From your laptop, open a second
terminal:

```bash
ssh -N -L 18080:127.0.0.1:8080 ubuntu@YOUR_VM_IP
```

Open **http://127.0.0.1:18080**. Use your SSH identity with `-i` if required.
Keep that terminal open while demonstrating.

### What the webpage does

1. Select one ALFWorld **valid_seen** task and one trained PPO checkpoint.
2. Press **Run live episode**. Browsing the page never generates inference.
3. Watch the actual Qwen output and the actual ALFWorld observation appear
   after each call. Select any completed turn to inspect its memory decisions.
4. Inspect full serialized prompt tokens, protected/fixed tokens, memory
   tokens, the application budget, simulated cache costs and provider-reported
   usage separately.
5. See the honest terminal outcome: solved, context overflow, step limit, or
   error. There is no silent truncation, action repair, or substitute backend.

Only one episode runs at a time to avoid resource contention. Stop takes effect
after any in-flight inference call returns. Job snapshots are held in memory;
the latest eight remain available until the server restarts. Full prompts and
dataset observations are not written to git or uploaded by the application.

### Balanced exploration (optional demonstration mode)

The default **Trained controller** mode executes checkpoint decisions unchanged.
The separate **Balanced exploration** option adds a labelled automatic rule:
at >=80% of the full serialized prompt budget, choose the oldest eligible tool
observation supporting both valid COMPRESS and PRUNE, then sample one operation
with equal 50/50 probability. All other items are kept. Below the threshold, or
when no such observation exists, use the trained recommendation unchanged.

This does not retrain the model or turn random choices into learned behavior.
Each turn shows the executed decision, its source, prompt fill, and the original
trained recommendation. The episode seed and derived sampling seed are displayed
and recorded. Identical states and seeds reproduce the draws; Qwen trajectories
can still vary. Both operations and successful task completion are not guaranteed
in any single run. These results use a separate method name and must not be
reported as unchanged PPO benchmark results.

### Configuration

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

### Measured limitations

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
