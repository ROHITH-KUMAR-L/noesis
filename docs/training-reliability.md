# Training recovery audit (2026-12-01)

Scope: the 50-step ALFWorld pilot, PPO train/evaluate interfaces, persistence,
progress, and its shell entrypoint. No remote GPU run or benchmark success is
claimed by local tests.

## Confirmed defects

- A no-edit 50-step episode can require 99 active items before its last action;
  the fixed controller schema supported only 64.
- Validation ran before any checkpoint/history save. A validation exception
  discarded completed optimizer updates.
- Calibration and validation were sequential. Training printed nothing until
  validation, leaving hours of invisible work.
- No optimizer/RNG recovery or explicit resume existed; rerunning overwrote runs.
- The rollout sampler restarted its action RNG sequence at every update.
- CUDA availability was printed, but the controller itself actually stayed on
  CPU. Earlier statements saying it was training on CUDA were incorrect.

## Implementation and verification checklist

- [x] Expand the item schema to 128 and preflight the episode's worst-case bound;
      reject incompatible checkpoints, never truncate memory to fit.
- [x] Atomic per-update recovery saves before validation, with optimizer, RNG,
      calibration, history, and pending-validation state. Explicit resume must
      retry pending validation without repeating finished updates.
- [x] Progress at calibration, rollout, optimizer, save, and validation stages,
      plus a periodic heartbeat and durable status/history files.
- [x] Parallel calibration/validation with independent envs and policies,
      deterministic ordered aggregation and the existing TextWorld lock.
- [x] Explicit CPU/CUDA device handling throughout policy sampling and updates.
- [x] Validate numeric config and destination before expensive work; refuse
      incompatible resumes and accidental overwrites.
- [x] Shell entrypoint opts into recovery; preserve the passed gate.
- [x] Tests: 50-turn no-edit path; save failure; interrupted validation + resume
      identical to uninterrupted training; config mismatch; invalid config;
      parallel/sequential equivalence; CUDA test where hardware is available.

Recovery checkpoints are trusted local PyTorch files, not arbitrary downloads.
Only completed optimizer updates are recoverable: a crash during a rollout
repeats that unfinished update. External model-serving output may not be bitwise
reproducible even when controller RNG state is restored.

## Review findings and coverage

A separate reviewer identified three additional important issues. Each received
a regression test that failed before the fix:

1. Resume now fingerprints the effective episode limit, task IDs, environment
   config, and task-type selection, not just the controller configuration.
   Numerical runtime versions are included as well.
2. Biases outside finite float32 range are rejected before calibration; loading
   non-finite recovery network weights is rejected before saving them again.
3. Calibration/validation and rollout workers stop starting additional episodes
   after another worker fails (including progress/export callback failures).
   Already-running episodes may finish; HTTP requests are not forcibly killed.

The real ALFWorld integration test uses four parallel environments and forces
50 turns with a **test-only** constant answerer, through both greedy deployment
and the training wrapper: 400 actual TextWorld steps, reaching 99 active items.
This validates the boundary/parser paths, not real-Qwen success.
CPU and CUDA interrupted-validation tests compare final weights against
uninterrupted deterministic runs. Atomic-save injection leaves the previous
checkpoint intact; Hub/export failures retry without repeating saved updates.
Prowl graph checks were unavailable because the checkout has no Prowl index.
The serving script also now takes its default model from `NOESIS_LLM_MODEL`:
an automatic restart does not silently revert the configured 14B model to 7B.

## Gate threshold diagnostic

Greedy deployment edits only when `p(EDIT) >= 0.5`. The sweep's training logs
show edit-turns, but all six best checkpoints made zero edits at validation, so
their learned edit probability sits below that argmax boundary. `--edit-threshold`
(also `PPOMemoryPolicy(edit_threshold=...)`) lowers the boundary without
retraining. The evaluated knob label records it, for example `best@t0.3`, and
the value is copied through `evaluate_policy`, so a tuned threshold is never
confused with 0.5. This is validation-time decoding selection; it does not change
any weights. Report it as such, and choose it on `valid` only.

## ALFWorld's expert raising inside `step`

Upstream ALFWorld computes a handcoded-expert diagnostic action on every step.
For some valid game states it raises (observed: `IndexError: Cannot choose from
an empty sequence` in `random.choice`). That exception came from the simulator,
not the controller, and previously aborted an entire update.

The adapter now catches failures from the underlying TextWorld/ALFWorld
`step()` only, ends that episode with `success: false`, and records
`env_error: <ExceptionType>` so the episode's terminal reason becomes
`fatal_error`. The error type is kept; the message is not embedded in the
observation. Reward for that turn is the LLM cost already paid, with no success
credit, and PPO treats it as terminal. Aggregate metrics therefore count it as
a failure, not as success or a silent retry-out. A failure inside `reset()` is
not contained and still aborts the rollout.

## LLM timeouts under one shared engine

A rollout failure of `LLMError: ... timed out` is a client-side deadline, not a
controller or checkpoint failure. Twelve workers share one vLLM process; long
6k-token prefills and KV-cache pressure can queue a request. The client now
defaults to **180 s per attempt, 3 retries**, with capped exponential backoff
and jitter so retries do not re-queue in lockstep. Override with
`NOESIS_LLM_TIMEOUT_S` and `NOESIS_LLM_MAX_RETRIES`; invalid values fail before
paid work. The final error names the attempt count (never the API key).

If timeouts repeat, measure before changing anything:

```bash
curl -fsS http://127.0.0.1:8001/metrics | grep -E \
  'num_requests_waiting|num_requests_running|gpu_cache_usage_perc'
tail -50 logs/vllm-8001.log
```

High waiting with near-100% KV cache means the batch is oversubscribed: lower
`WORKERS` (for example 8) or raise `NOESIS_VLLM_GPU_UTIL` deliberately. A wedged
engine needs `scripts/serve.sh restart`, but a completed update is already in
`recovery.pt`; rerunning the same sweep command resumes from it.

## Early stopping and sweep budget

The sweep now defaults to 10 updates per run (60 across six runs), validation
every 2 updates, and patience 3. Patience counts **consecutive validations
without a higher fixed-validation objective**; training-episode success is not
used because it samples different tasks each update. Reaching the limit marks
the last history row with `early_stop: true`, emits an `early_stop` event, and
saves the stopped state in `recovery.pt`. Resuming an early-stopped run does
not collect more rollouts; it reuses the saved controller and retries only
exports/uploads. Runs written before this feature resume with patience 0 until
their next validation. `patience` is excluded from the resume identity because
it changes no optimizer step; changing the stopping rule cannot corrupt weights.

Uploads are a separate, retraining-free step:

```bash
python -m memory_rl.controller.tracking --run <finished-run-dir> --repo rohithkumarl/noesis
```

It needs `HF_TOKEN` (or `--token`) and refuses a directory without
`history.json`. Only the controller-artifact allowlist is uploaded.

Local verification in the configured `myenv`: 196 tests passed, one optional
LLMLingua test skipped; an existing tensor-to-scalar warning remains in an older
test. Ruff, mypy (72 files), shell syntax, and Compose validation passed. The
CPU-only demo image built and passed its smoke check at approximately 275 MiB.
The CUDA tests used the local RTX 3050, not the remote L4 or the Qwen server.

## Operator handoff

After the repair branch has been pushed and pulled, the existing passed gate
and model service may be reused. Do not rerun setup or the gate just for this
controller repair. In the VM's tmux session:

```bash
git pull --ff-only origin model/train-val && RUN_DIR=results/alfworld_14b_actions_v1 WORKERS=12 scripts/training.sh --stage pilot
```

The old pilot has no recovery file, so this first repaired invocation starts
the pilot from zero. Further failures resume from the most recently saved
optimizer update when this exact command is repeated. No repeat of the gate,
fresh output directory, or manual virtualenv activation is needed. A complete
controller is still saved even if the pilot's improvement guard exits 4.
