"""The controller must handle the complete 50-step history without hidden pruning."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from memory_rl.controller.features import MAX_ITEMS, build_observation
from memory_rl.cost import CacheAwareCostMeter, get_profile
from memory_rl.envs.agent_loop import AgentEpisode, LoopConfig
from memory_rl.envs.base import AgentObservation
from memory_rl.envs.policy_api import Decision
from memory_rl.envs.toy import KeyHuntEnv
from memory_rl.llm import ScriptedKeyHuntLLM
from memory_rl.memory import TestTokenizer


def test_observation_preserves_all_101_items_without_truncation() -> None:
    profile = get_profile("local-vllm-illustrative")
    episode = AgentEpisode(
        KeyHuntEnv(), "keyhunt-train-0000", seed=0, llm=ScriptedKeyHuntLLM(),
        meter=CacheAwareCostMeter(profile), tokenizer=TestTokenizer(),
        config=LoopConfig(context_limit_tokens=100_000),
    )  # fmt: skip
    episode.begin()
    state, _ = episode.advance(Decision.no_edit())
    assert state is not None
    items = tuple(replace(state.items[0], memory_id=f"item-{i}") for i in range(101))
    obs = build_observation(replace(state, items=items, max_turns=50))
    assert len(obs.item_ids) == 101
    assert obs.item_present.sum() == 101
    assert MAX_ITEMS >= 101
    with pytest.raises(ValueError, match="exceed"):
        build_observation(replace(state, items=items + items))


def test_unsupported_horizon_rejected_on_first_controller_observation() -> None:
    profile = get_profile("local-vllm-illustrative")
    episode = AgentEpisode(
        KeyHuntEnv(), "keyhunt-train-0000", seed=0, llm=ScriptedKeyHuntLLM(),
        meter=CacheAwareCostMeter(profile), tokenizer=TestTokenizer(),
    )  # fmt: skip
    state = episode.begin()
    with pytest.raises(ValueError, match="capacity"):
        build_observation(replace(state, max_turns=65))


def test_greedy_no_edit_policy_survives_all_50_environment_steps() -> None:
    torch = pytest.importorskip("torch")
    from memory_rl.controller.env import ControllerEnv
    from memory_rl.controller.policy import ControllerNet, NetConfig, PPOMemoryPolicy
    from memory_rl.controller.reward import RewardConfig

    class LongEnv(KeyHuntEnv):
        max_steps = 50

        def reset(self, task_id: str, seed: int) -> AgentObservation:
            self.n = 0
            self.max_steps = 50
            return AgentObservation(text="room", instruction="continue")

        def step(self, action_text: str) -> tuple[AgentObservation, float, bool, dict]:
            self.n += 1
            return AgentObservation(text="room"), 0.0, self.n == 50, {"step_limit": True}

    def make_episode(task_id: str, seed: int) -> AgentEpisode:
        profile = get_profile("local-vllm-illustrative")
        return AgentEpisode(
            LongEnv(), task_id, seed=seed, llm=ScriptedKeyHuntLLM(),
            meter=CacheAwareCostMeter(profile), tokenizer=TestTokenizer(),
            config=LoopConfig(context_limit_tokens=1_000_000),
        )  # fmt: skip

    torch.set_num_threads(1)
    policy = PPOMemoryPolicy(ControllerNet(NetConfig(no_edit_bias=100)))
    episode = make_episode("keyhunt-train-0000", 0).run(policy)
    assert len(episode.turns) == 50
    assert episode.counters.edits == 0
    cenv = ControllerEnv(make_episode, RewardConfig("cache", z=1))
    cenv.reset("keyhunt-train-0000", 0)
    for _ in range(50):
        obs, _, done, _ = cenv.step(0, np.zeros(MAX_ITEMS, dtype=int))
    assert done and obs is None
