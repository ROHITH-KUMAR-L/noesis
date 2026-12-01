# ALFWorld gate repair — 2026-12-01

The operator measured full-history success of 1/20 with Qwen 7B AWQ and 0/20
with Qwen 14B AWQ on validation. These runs do not establish *why* the agent
failed: aggregate records showed step-limit termination but did not record
whether actions were unparseable, invalid, repeated, or strategically poor.
Earlier statements attributing failure solely to the model were unsupported.

## Changes

- Expose TextWorld's `admissible_commands` in each observation, including reset.
  These are available environment actions, not expert plans or gold labels.
- Ask the frozen model to copy one currently available command. This is
  **prompt assistance**, not enforced constrained decoding. No output is
  silently repaired. All compared methods receive the same observations and
  their tokens are counted.
- Add measured per-episode `unparseable_actions`, `unique_commands`, and
  `nothing_happens_turns` diagnostics without logging raw task text.
- Print per-episode progress with flushing.
- Resolve the evaluation/training tokenizer from the configured serving model,
  avoiding 14B inference being recorded against the fixed 7B tokenizer spec.
- Use `local-vllm-illustrative`: normalized simulated cache weights, not an
  Anthropic call, measured vLLM cache usage, or a real rental bill.
- Fix the shell's unbound stage-name variable and resolve the vLLM executable
  directly from the configured virtualenv.
- Main controller uploads target public `rohithkumarl/noesis` under run-specific
  subdirectories instead of creating separate seed repositories.

## Rerun

Use a **new output directory**: the prompt and cost protocol changed. Do not
mix the previous gate records into this run. Leave the existing 14B service
running; model downloads and a server restart are not necessary for this patch.

```bash
RUN_DIR=results/alfworld_14b_actions_v1 WORKERS=12 scripts/training.sh --stage gate
```

The competence gate remains 20%; do not start PPO if it fails. If this assisted
prompt still fails, use the new diagnostics to decide the next intervention.
Real-model success after this change is not yet measured.
