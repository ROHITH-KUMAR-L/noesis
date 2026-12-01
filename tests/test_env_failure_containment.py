"""One broken ALFWorld game must not kill a multi-hour sweep."""

from __future__ import annotations

from typing import Any

import pytest

from memory_rl.cost import CacheAwareCostMeter, get_profile
from memory_rl.envs.agent_loop import AgentEpisode, LoopConfig
from memory_rl.envs.alfworld import AlfWorldEnv
from memory_rl.envs.base import AgentObservation, TerminalReason
from memory_rl.envs.policy_api import AlwaysKeepPolicy
from memory_rl.llm import ScriptedKeyHuntLLM
from memory_rl.memory import TestTokenizer

PROFILE = get_profile("anthropic-sonnet-5-5")


class BoomStep:
    """Stands in for TextWorld/ALFWorld's Filter wrapper."""

    def step(self, action: str) -> Any:
        del action
        raise IndexError("Cannot choose from an empty sequence")


def test_alfworld_step_exception_becomes_a_failed_terminal_turn() -> None:
    env = AlfWorldEnv.__new__(AlfWorldEnv)
    env._active = BoomStep()
    env._done = False
    env._steps = 0
    env.max_steps = 50

    observation, reward, done, info = env.step("look")

    assert done is True
    assert reward == 0.0
    assert info["success"] is False
    assert info["env_error"] == "IndexError"
    assert "environment" in observation.text.lower()
    with pytest.raises(RuntimeError, match="already finished"):
        env.step("look")


class BrokenEnv:
    name = "broken"
    max_steps = 5

    def reset(self, task_id: str, seed: int) -> AgentObservation:
        del task_id, seed
        return AgentObservation(text="a room", instruction="find the key")

    def step(self, action_text: str) -> tuple[AgentObservation, float, bool, dict[str, Any]]:
        del action_text
        return AgentObservation(text="env failed"), 0.0, True, {
            "success": False, "env_error": "IndexError",
        }

    def task_ids(self, split: str) -> list[str]:
        del split
        return ["broken/task"]

    def system_prompt(self) -> str:
        return "You are an agent."

    def few_shot(self) -> str:
        return ""


def test_episode_records_env_error_as_fatal_error_not_success() -> None:
    episode = AgentEpisode(
        BrokenEnv(), "broken/task", seed=0, llm=ScriptedKeyHuntLLM(),
        meter=CacheAwareCostMeter(PROFILE), tokenizer=TestTokenizer(), profile=PROFILE,
        config=LoopConfig(context_limit_tokens=100_000),
    )
    episode.run(AlwaysKeepPolicy())
    record = episode.record(method="full_history")
    assert record["success"] is False
    assert record["terminal_reason"] == TerminalReason.FATAL_ERROR
    assert record["terminal_reason"] == "fatal_error"
