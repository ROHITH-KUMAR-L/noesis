"""Gate-only compaction mode: operator, masks, safeguard, warm start (RESULTS.md §11)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from memory_rl.baselines import (  # noqa: E402
    CompactionMode,
    ThresholdCompaction,
    TimedCompaction,
    build_baseline,
)
from memory_rl.baselines.rules import compaction_plan, threshold_plan  # noqa: E402
from memory_rl.controller import train as training  # noqa: E402
from memory_rl.controller.compaction import (  # noqa: E402
    finalize,
    mode_from_meta,
    observe,
)
from memory_rl.controller.env import decision_from_arrays  # noqa: E402
from memory_rl.controller.features import build_observation  # noqa: E402
from memory_rl.controller.policy import (  # noqa: E402
    ControllerNet,
    ObsBatch,
    evaluate_actions,
    load_checkpoint,
    load_policy,
)
from memory_rl.controller.ppo import PPOConfig  # noqa: E402
from memory_rl.envs.policy_api import AlwaysKeepPolicy, Decision  # noqa: E402
from memory_rl.evaluation.run_eval import _parse_knob  # noqa: E402
from tests.test_baselines import Recorder, _be_state, run  # noqa: E402


def test_threshold_plan_is_the_compaction_plan_at_half_the_trigger() -> None:
    state = _be_state()
    assert threshold_plan(state, 8000) == compaction_plan(state, 4000)
    assert threshold_plan(state, state.prompt_tokens) == ({}, 0)


def test_threshold_compaction_behaviour_is_unchanged() -> None:
    rec = Recorder(ThresholdCompaction(t=3000))
    run(rec)
    for state, decision in rec.log:
        assert decision.edit == (state.prompt_tokens > 3000 and bool(state.candidates))


def test_compaction_mode_allows_only_large_edits() -> None:
    state = _be_state()
    actions, gain = compaction_plan(state, 1500)
    assert actions and gain > 0
    assert CompactionMode(1500, min_gain=gain).allowed(state) == actions
    assert CompactionMode(1500, min_gain=gain + 1).allowed(state) == {}


def test_compaction_mode_rejects_invalid_settings() -> None:
    with pytest.raises(ValueError, match="target"):
        CompactionMode(-1)
    with pytest.raises(ValueError, match="min_gain"):
        CompactionMode(1500, min_gain=0)


def test_observation_is_one_hot_and_item_log_prob_is_exactly_zero() -> None:
    state = _be_state()
    mode = CompactionMode(1500, min_gain=1)
    obs = observe(state, mode)
    plan = mode.allowed(state)
    assert obs.action_mask.sum(axis=1).max() == 1
    assert set(obs.candidate.nonzero()[0]) == {
        i for i, mid in enumerate(obs.item_ids) if mid in plan
    }
    net = ControllerNet()
    batch = ObsBatch.from_observations([obs])
    items = torch.as_tensor(obs.action_mask.argmax(axis=1)).unsqueeze(0)
    with torch.no_grad():
        joint = evaluate_actions(net(batch), batch, torch.tensor([1]), items)
    assert float(joint.item_log_prob_mean[0]) == 0.0
    assert float(joint.log_prob[0]) == pytest.approx(float(joint.gate_log_prob[0]))
    decision = decision_from_arrays(obs, 1, items[0].numpy())
    assert dict(decision.actions) == plan


def test_edit_is_masked_when_the_compaction_is_too_small() -> None:
    state = _be_state()
    obs = observe(state, CompactionMode(1500, min_gain=10**9))
    assert not obs.candidate.any()
    with torch.no_grad():
        out = ControllerNet()(ObsBatch.from_observations([obs]))
    assert float(torch.softmax(out.gate_logits, -1)[0, 1]) == 0.0
    # Without a mode the observation is the per-item one.
    assert (observe(state, None).action_mask == build_observation(state).action_mask).all()


def test_safeguard_forces_compaction_only_over_the_limit() -> None:
    mode = CompactionMode(1500, min_gain=1)
    under = _be_state()
    assert finalize(Decision.no_edit(), under, mode) == Decision.no_edit()
    over = replace(under, context_limit=under.prompt_tokens - 1)
    forced = finalize(Decision.no_edit(), over, mode)
    assert forced.edit and forced.forced
    assert finalize(Decision.no_edit(), over, None) == Decision.no_edit()
    assert finalize(Decision.no_edit(), over, replace(mode, backstop=False)) == Decision.no_edit()


def test_timed_compaction_end_to_end_and_forced_edits_are_counted() -> None:
    rec = Recorder(TimedCompaction(trigger=3000, target=1500))
    episode = run(rec)
    assert episode.counters.edits > 0 and episode.counters.forced_edits == 0
    for state, decision in rec.log:
        if decision.edit:
            assert state.prompt_tokens > 3000
    full = run(AlwaysKeepPolicy(), limit=5000)
    assert str(full.terminal_reason).endswith("context_overflow")
    guarded = run(TimedCompaction(trigger=10**9, target=1500), limit=5000)
    assert guarded.success and guarded.counters.forced_edits == 1


def test_timed_compaction_knob_parsing() -> None:
    policy = build_baseline("timed_compaction", (3500, 2000))
    assert isinstance(policy, TimedCompaction)
    assert (policy.trigger, policy.target) == (3500, 2000)
    with pytest.raises(ValueError, match="trigger, target"):
        build_baseline("timed_compaction", 3000)
    assert _parse_knob("[3000, 1500]") == (3000, 1500)
    assert _parse_knob("2") == 2.0


def test_mode_from_meta_keeps_old_checkpoints_per_item() -> None:
    assert mode_from_meta({}) is None
    assert mode_from_meta({"compaction": None}) is None
    assert mode_from_meta({"compaction": CompactionMode(1000).to_dict()}) == CompactionMode(1000)


def _config(out: Path, **kwargs: Any) -> training.TrainConfig:
    return training.TrainConfig(
        llm="unit-test",
        updates=2, validate_every=1, valid_tasks=2, calibration_tasks=2,
        tokenizer="tiktoken:o200k_base", out=str(out), workers=2, **kwargs,
    )  # fmt: skip


PPO = PPOConfig(episodes_per_update=2, epochs=1, minibatch_size=16)


def test_gate_training_with_warm_start_records_mode_and_update_zero(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    cfg = _config(
        tmp_path, compaction_target=500, compaction_min_gain=200, context_limit=3000,
        warm_start_trigger=1500, warm_start_episodes=2, warm_start_epochs=5,
    )  # fmt: skip
    best = training.train(cfg, PPO, log=lambda *_: None)
    _, meta = load_checkpoint(best)
    assert meta["compaction"] == {"target": 500, "min_gain": 200, "backstop": True}
    assert meta["warm_start"] == {"trigger": 1500, "episodes": 2, "epochs": 5}
    history = json.loads((best.parent / "history.json").read_text())["history"]
    assert history[0]["update"] == 0
    assert "valid_objective" in history[0]
    assert 0.0 <= history[0]["warm_start_gate_agreement"] <= 1.0
    policy = load_policy(best)
    assert policy.mode == CompactionMode(500, 200)
    assert policy.name == "ppo_cache_gate"
    with pytest.raises(ValueError, match="mismatch"):
        training.train(replace(cfg, compaction_target=600, resume=True), PPO, log=lambda *_: None)


def test_warm_start_needs_compaction_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="warm_start_trigger"):
        training.train(_config(tmp_path, warm_start_trigger=3000), PPO)
    with pytest.raises(ValueError, match="compaction_min_gain"):
        training.train(_config(tmp_path, compaction_target=1500, compaction_min_gain=0), PPO)


def test_cli_passes_compaction_and_warm_start_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_train(cfg: training.TrainConfig, ppo: PPOConfig, **_: Any) -> Path:
        seen["cfg"], seen["ppo"] = cfg, ppo
        return Path("best.pt")

    monkeypatch.setattr(training, "train", fake_train)
    training.main([
        "--compaction-target", "1500", "--compaction-min-gain", "800",
        "--warm-start-trigger", "3000", "--warm-start-episodes", "32",
        "--warm-start-epochs", "150", "--lr", "1e-4",
    ])
    cfg = seen["cfg"]
    assert (cfg.compaction_target, cfg.compaction_min_gain) == (1500, 800)
    assert (cfg.warm_start_trigger, cfg.warm_start_episodes, cfg.warm_start_epochs) == (
        3000, 32, 150,
    )
    assert seen["ppo"].lr == 1e-4


def test_gate_checkpoint_and_timed_rule_run_through_run_eval_and_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from memory_rl.evaluation import compare, run_eval
    from memory_rl.evaluation.records import read_jsonl
    from memory_rl.memory import TestTokenizer
    from tests.fakes import ContractEnv, FixtureLLM

    torch.set_num_threads(1)
    best = training.train(
        _config(tmp_path / "ck", compaction_target=500, compaction_min_gain=200),
        PPO, log=lambda *_: None,
    )
    monkeypatch.setattr(run_eval, "build_env", lambda *a, **kw: ContractEnv())
    monkeypatch.setattr(run_eval, "build_llm", lambda *a, **kw: FixtureLLM())
    monkeypatch.setattr(run_eval, "build_tokenizer", lambda *a, **kw: TestTokenizer())
    common = ["--tasks", "2", "--seeds", "0", "--profiles", "openai-gpt-5-4",
              "--context-limit", "3000"]  # fmt: skip
    ppo_out, timed_out = tmp_path / "ppo", tmp_path / "timed"
    assert run_eval.main(["--method", "ppo_cache_gate", "--checkpoint", str(best),
                          "--out", str(ppo_out), *common]) == 0  # fmt: skip
    assert run_eval.main(["--method", "timed_compaction", "--knob", "[1500, 500]",
                          "--out", str(timed_out), *common]) == 0  # fmt: skip
    ppo_rows = read_jsonl(ppo_out / "records.jsonl")
    timed_rows = read_jsonl(timed_out / "records.jsonl")
    assert {r["method"] for r in ppo_rows} == {"ppo_cache_gate"}
    assert {r["knob"] for r in timed_rows} == {"(1500, 500)"}
    assert all(r["terminal_reason"] != "context_overflow" for r in ppo_rows + timed_rows)
    assert compare.main([
        str(ppo_out / "records.jsonl"), str(timed_out / "records.jsonl"),
        "--reference", "ppo_cache_gate",
    ]) == 0


def test_objective_table_pairs_by_task_and_counts_forced_edits() -> None:
    from memory_rl.evaluation.compare import objective, objective_table

    def rec(method: str, task: str, success: bool, cost: float, forced: int = 0) -> dict:
        return {
            "method": method, "knob": "-", "variant": "-", "env": "e", "split": "valid",
            "pricing_profile": "p", "task_id": task, "seed": 0, "success": success,
            "total_cost": cost, "terminal_reason": "success" if success else "context_overflow",
            "edits": 1 + forced, "forced_edits": forced, "prompt_tokens_total": 100,
            "cached_tokens_total": 50, "llm_calls": 2, "latency_s": 1.0, "tokens_removed": 0,
            "controller_decisions": 2, "controller_latency_s": 0.0,
        }  # fmt: skip

    failed = rec("a", "t", False, 0.01)
    assert objective(failed, z=0.01, lam=0.3, penalty=0.5) == pytest.approx(-0.8)
    records = [rec("ref", f"t{i}", i % 2 == 0, 0.01) for i in range(6)]
    records += [rec("new", f"t{i}", True, 0.01, forced=1) for i in range(6)]
    table = objective_table(records, "ref", z=0.01)
    new_row = next(line for line in table.splitlines() if line.startswith("| new"))
    assert "+0.750" in new_row and "(1.00)" in new_row  # 0.7 − mean(0.7, −0.8)
    with pytest.raises(ValueError, match="exactly one"):
        objective_table(records, "missing", z=0.01)
