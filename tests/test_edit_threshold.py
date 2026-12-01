"""A learned edit value below 0.5 must be testable without retraining."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="optional extra [rl] (torch) not installed")

from memory_rl.controller import train as training  # noqa: E402
from memory_rl.controller.env import ControllerEnv  # noqa: E402
from memory_rl.controller.features import MAX_ITEMS, Observation  # noqa: E402
from memory_rl.controller.policy import (  # noqa: E402
    ControllerNet,
    ObsBatch,
    PPOMemoryPolicy,
    act,
)
from memory_rl.controller.reward import RewardConfig  # noqa: E402
from memory_rl.cost import CacheAwareCostMeter, get_profile  # noqa: E402
from memory_rl.envs.agent_loop import AgentEpisode, LoopConfig  # noqa: E402
from memory_rl.envs.toy import KeyHuntEnv  # noqa: E402
from memory_rl.llm import ScriptedKeyHuntLLM  # noqa: E402
from memory_rl.memory import TestTokenizer  # noqa: E402

PROFILE = get_profile("anthropic-sonnet-5-5")


def factory(task_id: str, seed: int) -> AgentEpisode:
    return AgentEpisode(
        KeyHuntEnv(), task_id, seed=seed, llm=ScriptedKeyHuntLLM(),
        meter=CacheAwareCostMeter(PROFILE), tokenizer=TestTokenizer(), profile=PROFILE,
        config=LoopConfig(context_limit_tokens=20_000),
    )  # fmt: skip


def mid_episode_obs(turns: int = 4) -> Observation:
    cenv = ControllerEnv(factory, RewardConfig("cache", z=0.01))
    obs = cenv.reset("keyhunt-train-0002", 0)
    for _ in range(turns):
        nxt, *_ = cenv.step(0, np.zeros(MAX_ITEMS, dtype=int))
        assert nxt is not None
        obs = nxt
    return obs


def test_threshold_below_learned_edit_probability_selects_edit() -> None:
    obs = mid_episode_obs()
    net = ControllerNet()
    with torch.no_grad():
        p_edit = float(
            torch.softmax(net(ObsBatch.from_observations([obs])).gate_logits, -1)[0, 1]
        )
    assert 0.0 < p_edit < 0.5, "initial no-edit bias should sit below the 0.5 argmax"
    at_half, _, _, _ = act(net, obs, greedy=True, generator=None, edit_threshold=0.5)
    below, _, _, _ = act(
        net, obs, greedy=True, generator=None, edit_threshold=max(0.0, p_edit - 1e-6)
    )
    assert at_half == 0
    assert below == 1


def test_threshold_is_validated() -> None:
    net = ControllerNet()
    with pytest.raises(ValueError, match="edit_threshold"):
        PPOMemoryPolicy(net, edit_threshold=0.0)
    with pytest.raises(ValueError, match="edit_threshold"):
        PPOMemoryPolicy(net, edit_threshold=1.5)


def test_no_candidates_still_never_edit() -> None:
    cenv = ControllerEnv(factory, RewardConfig("cache", z=0.01))
    first = cenv.reset("keyhunt-train-0002", 0)
    assert not first.candidate.any()
    gate, _, _, _ = act(
        ControllerNet(), first, greedy=True, generator=None, edit_threshold=0.01
    )
    assert gate == 0


def test_evaluate_policy_preserves_the_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run_episodes(
        factories: Any, task_ids: Any, make_policy: Any, progress: Any = None
    ) -> list[Any]:
        captured["policy"] = make_policy()
        raise RuntimeError("episodes captured")

    monkeypatch.setattr(training, "run_episodes", fake_run_episodes)
    policy = PPOMemoryPolicy(ControllerNet(), edit_threshold=0.2)
    with pytest.raises(RuntimeError, match="captured"):
        training.evaluate_policy(
            policy, lambda *_: None, ["task"], RewardConfig("cache", z=1.0),
        )
    assert captured["policy"].edit_threshold == 0.2


def test_eval_factory_labels_the_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from memory_rl.evaluation import run_eval

    seen: dict[str, Any] = {}
    sentinel = object()

    def fake_load(checkpoint: Any, *, greedy: bool = True, edit_threshold: float = 0.5) -> Any:
        seen.update(checkpoint=checkpoint, greedy=greedy, edit_threshold=edit_threshold)
        return sentinel

    monkeypatch.setattr("memory_rl.controller.policy.load_policy", fake_load)
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"placeholder")
    make, labels = run_eval._policy_factory("ppo_cache", None, str(ckpt), 0.3)
    assert labels == ["best@t0.3"]
    assert make(None) is sentinel
    assert seen == {"checkpoint": str(ckpt), "greedy": True, "edit_threshold": 0.3}
