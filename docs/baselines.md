# Baselines (Phase 5)

All baselines implement `MemoryPolicy` (`src/memory_rl/envs/policy_api.py`), run through the
same `AgentEpisode` harness, and only choose actions inside the masks. Grids live in
`configs/baselines.yaml`.

| Method | Rule | Knob (grid) |
|---|---|---|
| `full_history` | never edit | — |
| `sliding_window` | prune items older than the last *K* turns | K ∈ {1,2,3,4} |
| `obs_masking` (must-beat) | replace tool outputs older than *M* turns with `[old observation omitted]`; keep thoughts/actions | M ∈ {0,1,2,3} |
| `threshold_compaction` | no edits until the prompt exceeds *T* tokens; then compress every compressible item and prune the oldest tool outputs down to ≈ *T/2* | T ∈ {2500,3000,3500,4000} |
| `cadoc_rule` | CADOC online commit rule (below) on tool outputs older than *M* turns | M ∈ {1,2,3} |
| `break_even` | threshold-compaction candidate edit, committed only if saving >= (1 + margin) x cache-rebuild cost (below) | (T, margin, horizon_frac), grid T ∈ {2500..4000} × margin ∈ {0,1,2} × frac ∈ {0.5,0.25} |
| `random` | random gate (p) and random valid per-item actions | p ∈ {0.1,0.3} |
| `llmlingua` | LLMLingua-2 once on tool outputs older than *M* turns | optional extra, not installed by default |

Observation masking needs a different "compressor" (a fixed placeholder). It is passed
to the harness as that policy's `compressor`. Every other method uses the shared
`LineTruncationCompressor`.

## CADOC-style rule: re-implementation notes

Source: J. Yao, Z. Zhou, Z.-Q. J. Xu, *CADOC: Cache-Aware Dynamic Object Context for
Long-Horizon Agents*, arXiv:2609.37012v1 (29 Sep 2026), Section 3. The equations below
were read from the arXiv HTML on 2026-11-06. Appendices A, B and F were not read; check them
against the PDF before the report.

Costs are in uncached-token units, and cached tokens are weighted by `w_r` (Eq. 1:
`C = Σ_t N_t + w_r R_t`). We set `w_r` to the pricing profile's cache-read multiplier.

| Paper | Here |
|---|---|
| pending objects | tool outputs older than `M` turns that the fixed compressor can still shorten |
| `G_t = L_keep − L_commit` (Eq. 11) | Σ `compression_gain` of the pending items |
| ledger `ΔW_t = w_r G_t` (Eq. 12) | added after every request that still carries them raw; reset on commit |
| `Q_t = F_0 + (1 − w_r) H_t` (Eq. 13) | `F_0 = 0` (as in the paper's replay); `H_t` = tokens after the newest pending item and before the cache frontier (the end of the previous prompt) |
| commit iff `W_t + w_r G_t ≥ Q_t` (Eq. 14) | identical; commit = COMPRESS all pending items |

Deviations:

1. CADOC replaces objects with retrievable *Cards*. This environment has no retrieval, so
   the replacement is the shared fixed compressor. The originals stay only in the archive.
2. The paper notes that hard capacity limits can force an earlier commit. We force one when
   the prompt exceeds `guard_fill = 0.9` of the context limit.
3. The paper's stationary analysis (Eqs. 3–9: optimal batch `b* = √(2Q_h/r)`) is not used
   directly. The online rule (Eq. 14) is what runs.

`tests/test_baselines.py::test_cadoc_rule_follows_eq14_ledger` checks the ledger and the
commit condition turn by turn.

## Break-even commit rule (`break_even`)

Candidate edit: the same plan as `threshold_compaction` (shared helper `threshold_plan`,
trigger `T`, compress everything compressible, prune oldest tool outputs down to `T/2`,
only actions the masks allow). The rule commits it only if the saving beats the cache-rebuild cost.
Prices are ratios to the base input price taken from the profile multipliers exposed in
`ControllerState`; billing is still done by the cache simulator.

- `N` = expected remaining calls = `max(1, round(horizon_frac * (max_turns - turn)))`, default
  `horizon_frac = 0.5`. (`frac = 1` is the old upper bound and makes the rule identical to
  threshold compaction on the toy env; `frac <= 0.1` blocks every edit.) Optional
  `empirical=True`: `max(1, round(mean_len) - turn)` with `mean_len` the running mean of
  episode lengths finished under this instance; it needs a reused instance, so under
  `run_eval` (fresh policy per episode) it falls back to `horizon_frac`. Both use only the turn
  counter and step budget, which the policy sees.
- `R` = tokens removed by the plan; saving = `N * R * w_r` (removed tokens would otherwise be
  cache-read on every later call; `w_r = 1` if `cache_mode == "none"`).
- `S` = cached tokens after the first edited item that survive the edit
  = `max(F - s - R, 0)`, `s` = start of the earliest edited item, `F` = cache frontier
  (start of the newest turns, as in `CadocRule`).
- rebuild = `S * max(w_w - w_r, 0)` (re-billed at write price instead of read price; 0 with no cache).
- **Commit iff saving > 0 and saving >= (1 + margin) * rebuild.** Stateless, deterministic.

Relation to Self-GC (arXiv:2607.00692v1): its commit rule is stated as
`CommitBenefit ~ N_future (C - C') - L_cache_break - L_GC` with an operating threshold of 0.3
that the authors call "an operating policy rather than a universal constant"; `L_cache_break`
is not defined in the paper (per `docs/gaps_and_novelty.md`). This baseline is a
re-implementation in spirit, not the paper's code: no planner LLM, no fold/recover cards, no
`L_GC` term; `L_cache_break` is our explicit write-vs-read re-billing of the surviving
suffix, and the `margin` plays the role of the threshold. Only the abstract rule is borrowed;
check details against the PDF before the report.

Tests: `tests/test_baselines.py::test_break_even_*`.
