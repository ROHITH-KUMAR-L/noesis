# Balanced exploration — approved design and implementation plan

The user approved a separate automatic exploration option. Default trained
inference stays unchanged. At >=80% of the full prompt budget, select the oldest
eligible tool observation for which BOTH COMPRESS and PRUNE are valid and
compression_gain > 0. Draw one operation with equal 50/50 probability; modify
only that item. With no such item, use the trained recommendation unchanged.
Never bypass masks or modify protected instructions/current task.

This is a demonstration rule, not learned behavior or a new benchmark result.
Display the mode, per-turn decision source, original trained recommendation,
threshold and effective random seed. Reproducibility covers decisions given
identical states; Qwen trajectories can still vary.

## Checklist

- [x] RED/GREEN: add pure decision-selection tests for threshold boundaries,
  masks, item types, one-item edits, equal sampling and seeded reproducibility.
- [x] Add a validated request mode, source audit per turn, and distinct result
  method/config metadata. Test default trained behavior and invalid modes.
- [x] Add mode/seed controls and unmistakable exploration disclosure to the
  existing live interface. Show KEEP/COMPRESS/PRUNE counts without promising
  all operations or a successful task in any single run.
- [x] Verify full suite, Ruff, mypy, UI build and Docker; deploy to existing VM
  without interrupting any user-started episode. Verify actual ALFWorld calls.

Implementation stays in the existing feature branch and myenv environment.
No training, checkpoint alteration, test-split evaluation, or provider spending.
The optional live smoke uses the existing loopback Qwen service.

Local verification: 241 tests passed, 2 optional skips; Ruff/mypy and Vite build
passed. Fresh review found no important issues; the suggested integration test
was added and verifies an actual memory-engine override with source audit and
distinct result method. Existing validated CPU image was incrementally updated
with the new web runtime and production UI; no dependencies changed.

Deployment checks: no active episode was found before restart. VM checks passed
27 tests including actual ALFWorld integration. A live validation task 1 run,
episode seed 0 / derived sampling seed 1613964293, produced 13 KEEP-history
turns, 5 COMPRESS and 9 PRUNE operations in its first 27 turns. This is a
measured demonstration of the automatic rule, not a trained-policy result or
a guarantee of success. Each sampled turn retains the unchanged MLP
recommendation in its audit.

The completed 30-turn check contained 13 KEEP-history turns, 7 COMPRESS and
10 PRUNE operations. Its honest terminal outcome was context_overflow
(success=false). The distinct result method was balanced_exploration_cache.
Snapshot status checks confirmed sampled COMPRESS/PRUNE reached the real
memory engine. These edits demonstrate the mechanism, not improved accuracy.
