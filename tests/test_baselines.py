"""Phase 5 baseline tests (plan.md §7 Phase 5)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memory_rl.baselines import (
    BASELINES,
    BreakEven,
    CadocRule,
    ObservationMasking,
    SlidingWindow,
    ThresholdCompaction,
    build_baseline,
)
from memory_rl.baselines.llmlingua import llmlingua_available
from memory_rl.baselines.rules import PLACEHOLDER
from memory_rl.cost import CacheAwareCostMeter, get_profile
from memory_rl.envs.agent_loop import AgentEpisode, LoopConfig
from memory_rl.envs.policy_api import ControllerState, Decision, ItemView, MemoryPolicy
from memory_rl.evaluation.metrics import aggregate, bootstrap_ci, paired_difference_ci
from memory_rl.evaluation.records import read_jsonl, validate_record
from memory_rl.evaluation.run_eval import main as eval_main
from memory_rl.memory import MemoryStatus, MemoryType, OperationKind, TestTokenizer
from tests.fakes import ContractEnv, FixtureLLM

PROFILE = get_profile("anthropic-sonnet-5-5")
TOKENIZER = TestTokenizer()


class Recorder:
    """Wraps a policy and records (state, decision) pairs."""

    def __init__(self, inner: MemoryPolicy) -> None:
        self.inner = inner
        self.name = inner.name
        self.compressor = getattr(inner, "compressor", None)
        self.log: list[tuple[ControllerState, Decision]] = []

    def reset(self, seed: int) -> None:
        self.inner.reset(seed)

    def decide(self, state: ControllerState) -> Decision:
        decision = self.inner.decide(state)
        self.log.append((state, decision))
        return decision


def run(policy: MemoryPolicy, task_id: str = "valid/fixture-1", limit: int = 100_000):
    episode = AgentEpisode(
        ContractEnv(), task_id, seed=0, llm=FixtureLLM(),
        meter=CacheAwareCostMeter(PROFILE), tokenizer=TOKENIZER, profile=PROFILE,
        compressor=getattr(policy, "compressor", None),
        config=LoopConfig(context_limit_tokens=limit),
    )  # fmt: skip
    return episode.run(policy)


def test_sliding_window_boundary() -> None:
    rec = Recorder(SlidingWindow(k=2))
    run(rec)
    for state, decision in rec.log:
        for item in state.candidates:
            pruned = decision.actions.get(item.memory_id) is OperationKind.PRUNE
            assert pruned == (state.turn - item.turn_index > 2)


def test_obs_masking_keeps_actions_and_protected_content() -> None:
    rec = Recorder(ObservationMasking(m=1))
    episode = run(rec)
    for _, decision in rec.log:
        assert set(decision.actions.values()) <= {OperationKind.COMPRESS}
    for item in episode.store.archived_items():
        if item.memory_type is MemoryType.ASSISTANT:
            assert item.compression_count == 0  # thoughts/actions untouched
        elif item.compression_count:
            assert item.text == PLACEHOLDER
    prompt = episode.current_prompt()
    assert prompt.messages[0].content == episode.env.system_prompt()
    assert episode.success


def test_threshold_compaction_triggers_exactly_above_t() -> None:
    rec = Recorder(ThresholdCompaction(t=8000))
    run(rec)
    for state, decision in rec.log:
        assert decision.edit == (state.prompt_tokens > 8000 and bool(state.candidates))


def test_cadoc_rule_follows_eq14_ledger() -> None:
    """Commit iff W + w_r*G >= Q; otherwise the ledger grows by w_r*G (Eqs. 12-14)."""
    rule = CadocRule(m=1, guard_fill=10.0)
    rec = Recorder(rule)
    run(rec)
    ledger = 0.0
    for state, decision in rec.log:
        pending = rule.pending(state)
        if not pending:
            assert not decision.edit
            continue
        w_r = state.cache_read_multiplier
        gain = sum(item.compression_gain for item in pending)
        newest = max(item.span_end for item in pending)
        frontier = min(
            (i.span_start for i in state.items if i.turn_index >= state.turn - 1),
            default=state.prompt_tokens,
        )
        q = (1 - w_r) * max(frontier - newest, 0)
        commit = ledger + w_r * gain >= q
        assert decision.edit == commit
        ledger = 0.0 if commit else ledger + w_r * gain


def _be_state(
    *, turn: int = 3, max_turns: int = 20, w_r: float = 0.1, w_w: float = 1.25,
    mode: str = "automatic", masked: bool = False, mid: int = 6000, tail: int = 100,
) -> ControllerState:  # fmt: skip
    """Synthetic: two 2000-token tool outputs (compressible by 1500), protected mid, tail."""
    items = []
    for i in range(2):
        valid = () if masked else (OperationKind.KEEP, OperationKind.COMPRESS, OperationKind.PRUNE)
        items.append(ItemView(
            memory_id=f"m{i}", memory_type=MemoryType.TOOL_RESULT, status=MemoryStatus.ACTIVE,
            text="x", token_count=2000, turn_index=0, compression_count=0,
            span_start=i * 2000, span_end=(i + 1) * 2000, valid_actions=valid,
            compression_gain=0 if masked else 1500,
        ))  # fmt: skip
    items.append(ItemView(
        memory_id="mid", memory_type=MemoryType.ASSISTANT, status=MemoryStatus.ACTIVE,
        text="x", token_count=mid, turn_index=0, compression_count=0,
        span_start=4000, span_end=4000 + mid, valid_actions=(), compression_gain=0,
    ))  # fmt: skip
    items.append(ItemView(
        memory_id="tail", memory_type=MemoryType.ASSISTANT, status=MemoryStatus.ACTIVE,
        text="x", token_count=tail, turn_index=turn, compression_count=0,
        span_start=4000 + mid, span_end=4000 + mid + tail, valid_actions=(), compression_gain=0,
    ))  # fmt: skip
    return ControllerState(
        turn=turn, max_turns=max_turns, instruction="", items=tuple(items),
        prompt_tokens=4000 + mid + tail, prefix_tokens=0, context_limit=100_000,
        last_cached_fraction=0.9, cache_read_multiplier=w_r, cache_write_multiplier=w_w,
        cache_mode=mode,
    )  # fmt: skip


def test_break_even_never_edits_when_rebuild_exceeds_saving() -> None:
    # one remaining call: saving = 1 * R * 0.1; rebuild = ~6000 surviving * 1.15
    state = _be_state(turn=19, w_r=0.1, w_w=1.25)
    assert not BreakEven(t=1000).decide(state).edit
    # a huge margin blocks even a long horizon
    assert not BreakEven(t=1000, margin=1000.0).decide(_be_state(turn=3)).edit
    # below the trigger threshold: no plan, no edit
    assert not BreakEven(t=10_000).decide(_be_state()).edit


def test_break_even_edits_when_saving_dominates_and_formula_is_exact() -> None:
    state = _be_state(turn=3, max_turns=40, w_r=0.1, w_w=1.0)
    d = BreakEven(t=1000).decide(state)
    assert d.edit and d.actions  # saving 38*removed*0.1 >> rebuild
    # exact boundary with an explicit horizon: removed R=3000 (2 compress) then prune oldest
    rule = BreakEven(t=1000, horizon_frac=0.0)
    from memory_rl.baselines.rules import threshold_plan

    _, removed = threshold_plan(state, 1000)
    survivors = max(10_000 - 0 - removed, 0)  # frontier = tail start, first item at 0
    rebuild = survivors * (1.0 - 0.1)
    saving = removed * 0.1
    assert rule.decide(state).edit == (saving >= rebuild)
    # no-cache provider: rebuild is free, any saving commits
    assert BreakEven(t=1000, horizon_frac=0.0).decide(_be_state(mode="none")).edit


def test_break_even_respects_masks_and_only_uses_valid_actions() -> None:
    assert not BreakEven(t=1000).decide(_be_state(masked=True)).edit
    state = _be_state(turn=3, max_turns=40)
    d = BreakEven(t=1000).decide(state)
    valid = {i.memory_id: i.valid_actions for i in state.items}
    assert all(a in valid[mid] for mid, a in d.actions.items())
    assert not {"mid", "tail"} & set(d.actions)  # protected / non-candidate content untouched


def test_break_even_end_to_end_valid_and_deterministic() -> None:
    records = []
    for _ in range(2):
        episode = run(BreakEven(margin=0.5, t=300), limit=40_000)
        record = episode.record(method="break_even", knob="0.5")
        validate_record(record)
        records.append(record)
    for key in ("cost", "success", "turns", "edit_turns"):
        if key in records[0]:
            assert records[0][key] == records[1][key]
    a, b = BreakEven(margin=0.5), BreakEven(margin=0.5)
    st = _be_state(turn=3, max_turns=40)
    assert a.decide(st) == b.decide(st)


def test_every_baseline_respects_masks_and_produces_valid_records() -> None:
    for method, (_, grid) in BASELINES.items():
        for knob in grid or [None]:
            policy = build_baseline(method, knob)
            episode = run(policy, limit=40_000)  # type: ignore[arg-type]
            record = episode.record(method=method, knob=str(knob))
            validate_record(record)  # masks are enforced by the loop (raises otherwise)


def test_unknown_baseline_is_an_error() -> None:
    with pytest.raises(ValueError, match="unknown baseline"):
        build_baseline("magic")


@pytest.mark.skipif(not llmlingua_available(), reason="optional extra [llmlingua] not installed")
def test_llmlingua_policy_runs() -> None:  # pragma: no cover - needs the optional extra
    from memory_rl.baselines.llmlingua import LLMLinguaPolicy

    run(LLMLinguaPolicy(m=2, rate=0.5))


# --- metrics and runner ----------------------------------------------------------


def test_bootstrap_ci_brackets_mean() -> None:
    mean, lo, hi = bootstrap_ci([[1.0], [2.0], [3.0], [4.0]])
    assert lo <= mean <= hi and mean == 2.5
    diff, dlo, dhi = paired_difference_ci({"a": 2.0, "b": 3.0}, {"a": 1.0, "b": 1.0})
    assert diff == 1.5 and dlo <= diff <= dhi


def test_run_eval_writes_records_and_summary(tmp_path: Path, monkeypatch) -> None:
    from memory_rl.evaluation import run_eval
    monkeypatch.setattr(run_eval, "build_env", lambda *a, **kw: ContractEnv())
    monkeypatch.setattr(run_eval, "build_llm", lambda *a, **kw: FixtureLLM())
    monkeypatch.setattr(run_eval, "build_tokenizer", lambda *a, **kw: TestTokenizer())
    out = tmp_path / "eval"
    args = ["--method", "obs_masking", "--knob", "1", "--tasks", "3", "--seeds", "0", "1",
            "--profiles", "openai-gpt-5-4", "--out", str(out)]  # fmt: skip
    assert eval_main(args) == 0
    records = read_jsonl(out / "records.jsonl")
    assert len(records) == 6 and {r["seed"] for r in records} == {0, 1}
    summary = json.loads((out / "summary.json").read_text())
    assert summary["rows"][0]["method"] == "obs_masking"
    assert aggregate(records)[0]["episodes"] == 6
    with pytest.raises(SystemExit, match="overwrite"):
        eval_main(args)


def test_break_even_horizon_frac_and_empirical_estimate() -> None:
    st = _be_state(turn=3, max_turns=43)
    assert BreakEven(horizon_frac=0.5).expected_calls(st) == 20
    assert BreakEven(horizon_frac=0.0).expected_calls(st) == 1
    rule = BreakEven(empirical=True, horizon_frac=0.5)
    assert rule.expected_calls(st) == 20  # no history: falls back to horizon_frac
    for length in (10, 12):  # two finished episodes (mean 11)
        rule.reset(0)
        for turn in range(length):
            rule.decide(_be_state(turn=turn, max_turns=43))
    rule.reset(0)
    assert rule.expected_calls(_be_state(turn=3, max_turns=43)) == 8
    assert rule.expected_calls(_be_state(turn=30, max_turns=43)) == 1  # floor
    # shrinking the horizon can only block edits, never add them
    for frac in (1.0, 0.5, 0.25, 0.0):
        edit = BreakEven(t=1000, horizon_frac=frac).decide(_be_state(turn=3, max_turns=40)).edit
        if not BreakEven(t=1000, horizon_frac=1.0).decide(_be_state(turn=3, max_turns=40)).edit:
            assert not edit


def test_build_baseline_break_even_tuple_knob() -> None:
    rule = build_baseline("break_even", [2500, 1.0, 0.25])
    assert (rule.t, rule.margin, rule.horizon_frac) == (2500, 1.0, 0.25)  # type: ignore[attr-defined]


def test_config_default_test_split_requires_explicit_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from memory_rl.evaluation import run_eval

    def forbidden(*args: object, **kwargs: object) -> object:
        pytest.fail("test split reached environment creation without --split test")

    monkeypatch.setattr(run_eval, "build_env", forbidden)
    with pytest.raises(SystemExit, match="--split test"):
        run_eval.main(["--config", "configs/evaluation.yaml", "--method", "full_history"])
