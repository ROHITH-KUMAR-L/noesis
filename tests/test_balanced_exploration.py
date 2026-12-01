"""Automatic exploration is explicit, seeded and respects the existing masks."""

from __future__ import annotations

import random
from typing import Any

import pytest

from memory_rl.envs.policy_api import ControllerState, Decision, ItemView
from memory_rl.memory import MemoryStatus, MemoryType, OperationKind


def observation(memory_id="m1", **overrides) -> ItemView:
    values = dict(
        memory_id=memory_id, memory_type=MemoryType.TOOL_RESULT,
        status=MemoryStatus.ACTIVE, text="previous observation", token_count=100,
        turn_index=0, compression_count=0, span_start=1000, span_end=1100,
        valid_actions=(OperationKind.KEEP, OperationKind.COMPRESS, OperationKind.PRUNE),
        compression_gain=50,
    )
    values.update(overrides)
    return ItemView(**values)


def state(tokens=4800, items=None) -> ControllerState:
    return ControllerState(
        turn=10, max_turns=50, instruction="household task",
        items=tuple(items if items is not None else [observation()]),
        prompt_tokens=tokens, prefix_tokens=1000, context_limit=6000,
        last_cached_fraction=0.9, cache_read_multiplier=0.1,
        cache_write_multiplier=1.0, cache_mode="automatic",
    )


def test_trained_mode_and_below_threshold_leave_decision_unchanged() -> None:
    from memory_rl.web.exploration import select_decision

    trained = Decision.no_edit()
    for mode, tokens in (("trained", 5900), ("balanced_exploration", 4799)):
        rng = random.Random(0)
        before = rng.getstate()
        selected, audit = select_decision(state(tokens), trained, mode=mode, rng=rng)
        assert selected is trained
        assert audit["decision_source"] == "trained_controller"
        assert rng.getstate() == before


def test_threshold_is_inclusive_and_only_one_old_tool_observation_is_edited() -> None:
    from memory_rl.web.exploration import select_decision

    items = [
        observation("assistant", memory_type=MemoryType.ASSISTANT),
        observation("new", turn_index=8),
        observation("old", turn_index=1),
        observation("protected", valid_actions=()),
    ]
    trained = Decision.no_edit()
    selected, audit = select_decision(
        state(4800, items), trained, mode="balanced_exploration", rng=random.Random(0),
    )
    assert selected.edit
    assert len(selected.actions) == 1 and "old" in selected.actions
    assert selected.actions["old"] in (OperationKind.COMPRESS, OperationKind.PRUNE)
    assert audit["decision_source"] == "balanced_exploration"
    assert audit["trained_decision"] == {"edit": False, "actions": {}}
    assert audit["prompt_fill_before"] == 0.8
    assert trained == Decision.no_edit()


@pytest.mark.parametrize("item", [
    observation(valid_actions=(OperationKind.KEEP, OperationKind.PRUNE)),
    observation(valid_actions=()),
    observation(memory_type=MemoryType.ASSISTANT),
    observation(compression_gain=0),
])
def test_no_balanced_candidate_falls_back_without_bypassing_masks(item) -> None:
    from memory_rl.web.exploration import select_decision

    trained = Decision.no_edit()
    selected, audit = select_decision(
        state(5900, [item]), trained, mode="balanced_exploration", rng=random.Random(0),
    )
    assert selected is trained
    assert audit["decision_source"] == "trained_controller"
    assert audit["selection_reason"] == "no_eligible_observation"


def test_equal_probability_sampling_is_seeded_without_forcing_both_outcomes() -> None:
    from memory_rl.web.exploration import select_decision

    def sample(seed):
        rng = random.Random(seed)
        return [
            select_decision(
                state(), Decision.no_edit(), mode="balanced_exploration", rng=rng,
            )[0].actions["m1"]
            for _ in range(2000)
        ]

    actions = sample(12)
    assert actions == sample(12)
    assert actions != sample(13)
    assert 900 < actions.count(OperationKind.COMPRESS) < 1100
    assert set(actions) == {OperationKind.COMPRESS, OperationKind.PRUNE}


def test_request_defaults_to_trained_and_rejects_arbitrary_modes() -> None:
    pytest.importorskip("fastapi")
    from pydantic import ValidationError

    from memory_rl.web.live import LiveRequest

    assert LiveRequest(task_id="valid-0000", checkpoint="trained").mode == "trained"
    request = LiveRequest(
        task_id="valid-0000", checkpoint="trained", mode="balanced_exploration", seed=5,
    )
    assert request.mode == "balanced_exploration" and request.seed == 5
    with pytest.raises(ValidationError):
        LiveRequest.model_validate({"task_id": "t", "checkpoint": "c", "mode": "fake"})


def test_live_runner_executes_and_audits_an_above_threshold_override(tmp_path, monkeypatch) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("torch")
    import threading

    from memory_rl.controller.policy import ControllerNet, NetConfig, save_checkpoint
    from memory_rl.cost import get_profile
    from memory_rl.envs.agent_loop import LoopConfig
    from memory_rl.llm.backend import LLMConfig
    from memory_rl.memory import TestTokenizer
    from memory_rl.web import live
    from tests.fakes import ContractEnv, FixtureLLM

    env = ContractEnv()
    monkeypatch.setattr(live, "build_env", lambda *a, **kw: env)
    monkeypatch.setattr(live, "HFTokenizer", lambda *a, **kw: TestTokenizer(name="hf:fixture@abc"))
    monkeypatch.setattr(live, "OpenAICompatibleBackend", lambda *a: FixtureLLM())
    profile = get_profile("local-vllm-illustrative")
    path = tmp_path / "best.pt"
    save_checkpoint(path, ControllerNet(NetConfig(no_edit_bias=100)), {
        "env": "alfworld", "llm": "openai-compatible:fixture", "variant": "cache",
        "tokenizer": "hf:fixture@abc", "profile": profile.name,
        "profile_config": profile.to_dict(), "env_max_steps": 12,
        "loop": LoopConfig(context_limit_tokens=6000).to_dict(),
    })
    published: list[dict[str, Any]] = []
    result = live.run_episode(
        live.LiveRequest(
            task_id="valid-0000", checkpoint="trained", mode="balanced_exploration",
        ),
        {"path": path}, "valid/fixture-0", LLMConfig("http://127.0.0.1:8001/v1", "k", "fixture"),
        published.append, threading.Event(),
    )
    overrides = [t for t in result["turns"] if t["decision_source"] == "balanced_exploration"]
    assert overrides, "above-threshold selection must reach the actual memory engine"
    for turn in overrides:
        assert turn["edit"] and len(turn["actions"]) == 1
        assert set(turn["actions"].values()) <= {"compress", "prune"}
        assert turn["trained_decision"] == {"edit": False, "actions": {}}
    record = result["record"]
    assert record["method"] == "balanced_exploration_cache"
    assert record["actions_compress"] + record["actions_prune"] == len(overrides)
    assert any("turns" in snapshot and snapshot["turns"] for snapshot in published)
    assert env.closed
