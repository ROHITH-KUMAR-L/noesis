# Live ALFWorld demonstration

Approved direction: live ALFWorld validation tasks, published PPO controllers,
and the same frozen Qwen/tokenizer used in training. No substitute environment,
scripted agent, generated showcase, or fabricated outcome. The UI runs on the
GPU VM, bound to loopback, accessed with an SSH tunnel. Training is not restarted.

## Implementation checklist

- [x] Replace the demo API with ALFWorld-only configuration and checkpoint
  provenance checks (environment, model, tokenizer, schema, loop, profile).
- [x] Add bounded background episodes with per-turn snapshots, progress,
  cancellation, resource cleanup, and explicit startup/inference errors.
  Browsing tasks never generates model calls; only Run starts inference.
- [x] Replace the web interface with task selection, controller selection,
  live actions/observations, memory decisions, token/cache accounting and
  honest terminal outcomes. Remove previous showcase and generated assets.
- [x] Remove the retired runtime environment and scripted backend; migrate
  generic unit coverage to test-only injected doubles and ALFWorld contracts.
- [x] Update runtime defaults, Docker, CI, documentation and launcher scripts.
- [x] Verify unit checks locally; deploy to the existing VM; start its existing
  Qwen service; run a real validation episode; verify the tunnel endpoint.

## Safety and verification

Each episode owns its mutable environment, policy RNG, and tokenizer. One
inference job runs at a time by default. Requests may select only opaque
validation task IDs and known checkpoints, never filesystem paths or test data.
The final test split remains untouched. Dataset paths and goals are not policy
features. Simulated cost/cache reuse is labelled as such, not a provider bill or
measured vLLM cache hit. Checkpoint selection is not retuned during the demo.
Unit tests use injected fakes solely to test contracts without network calls;
the application has no fake backend or fallback.

## Implementation record

The original environment-specific showcase tests were replaced by live API
contracts; general PPO/mask/recovery/accounting coverage was migrated to explicit
test-only protocol doubles rather than shipping an alternative runtime.
The app is executed in the existing feature branch to preserve the ongoing
operator workflow; no main-branch reset or unrelated rollback is performed.

Fresh review identified three important issues, covered by failing-then-passing
tests: pricing drift (training snapshot now validated), post-cancellation retries
(disabled in the live runner), and stale provider usage when a response omits
measurements (usage append count now checked per call). Setup errors on POST
also have explicit sanitized 503 responses.

Legacy checkpoints lack profile snapshots. Their pricing was recovered from the
three recorded training commits, verified identical, and pinned in
configs/live_training_profile.yaml. Unknown legacy provenance fails closed.
New checkpoints embed profile_config. Model identity checks compare configured
model IDs; they do not attest a remote service's weights cryptographically.

## Verification

- Local: 230 passed, 2 optional skips; Ruff, mypy, package smoke and shell
  syntax checks passed. The Vite production build passed.
- VM: 16 focused tests passed with actual ALFWorld integration enabled.
- Deployed commit 7ae9860: validation task `valid-0002`, cache λ=0.3 checkpoint,
  actual Qwen2.5-14B-Instruct-AWQ, exact pinned tokenizer revision, five model
  calls, `success=true`, zero memory edits. No benchmark claim is inferred.
- Native server and SSH-forwarded HTTP API verified. The retired local
  container was stopped to avoid serving a different interface by accident.
- Docker image rebuilt from the final sources: 1,581,012,169 bytes (1.47 GiB).
  ALFWorld/TextWorld imports, health handler and pinned legacy pricing passed
  inside the image. The live demonstration uses the verified native VM launcher.
- Automated browser capture was unavailable because no Chromium executable
  is installed. The production bundle and API were checked, but no visual
  screenshot verification is claimed.
