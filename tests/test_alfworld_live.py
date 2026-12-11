"""Opt-in actual TextWorld/ALFWorld boundary soak, without LLM/network calls.

Run with NOESIS_ALFWORLD_INTEGRATION=1 and an existing ALFWORLD_DATA directory.
The constant answerer is a test fixture, never a selectable production backend.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("NOESIS_ALFWORLD_INTEGRATION") != "1",
    reason="set NOESIS_ALFWORLD_INTEGRATION=1 with [envs] and ALFWorld data for live soak",
)


def test_actual_alfworld_parallel_50_step_controller_boundary() -> None:
    pytest.importorskip("alfworld")
    torch = pytest.importorskip("torch")
    from memory_rl.controller.env import ControllerEnv
    from memory_rl.controller.features import MAX_ITEMS, Observation
    from memory_rl.controller.policy import ControllerNet, NetConfig, PPOMemoryPolicy
    from memory_rl.controller.reward import RewardConfig
    from memory_rl.cost import CacheAwareCostMeter, get_profile
    from memory_rl.envs.agent_loop import AgentEpisode, LoopConfig
    from memory_rl.envs.alfworld import AlfWorldEnv
    from memory_rl.llm.backend import LLMResponse
    from memory_rl.memory import TestTokenizer

    class LookOnlyFixture:
        name = "test-only:look"

        def generate(
            self, messages: object, *, max_tokens: int, stop: object = ()
        ) -> LLMResponse:
            return LLMResponse(text="Thought: inspect.\nAction: look", latency_s=0)

    profile = get_profile("local-vllm-illustrative")
    torch.set_num_threads(1)
    net = ControllerNet(NetConfig(no_edit_bias=100))
    environments = [AlfWorldEnv(max_steps=50) for _ in range(4)]
    ids = environments[0].task_ids("valid")[:4]

    def run(worker: int) -> int:
        env = environments[worker]

        def episode(task_id: str, seed: int) -> AgentEpisode:
            return AgentEpisode(
                env, task_id, seed=seed, llm=LookOnlyFixture(),
                meter=CacheAwareCostMeter(profile), tokenizer=TestTokenizer(),
                profile=profile, config=LoopConfig(context_limit_tokens=1_000_000),
            )  # fmt: skip

        # Greedy deployable policy (the path that crashed on the VM).
        evaluated = episode(ids[worker], 0).run(PPOMemoryPolicy(net))
        assert len(evaluated.turns) == 50
        assert evaluated.counters.edits == 0
        # Training wrapper must survive the same boundary.
        cenv = ControllerEnv(episode, RewardConfig("cache", z=1))
        obs: Observation | None = cenv.reset(ids[worker], 0)
        maximum = 0
        for _ in range(50):
            assert obs is not None
            maximum = max(maximum, int(obs.item_present.sum()))
            obs, _, done, _ = cenv.step(0, np.zeros(MAX_ITEMS, dtype=int))
        assert obs is None and done
        assert maximum == 99
        return len(evaluated.turns)

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(run, range(4))) == [50] * 4
