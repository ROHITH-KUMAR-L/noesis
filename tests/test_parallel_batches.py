"""Parallel evaluation must not start extra episodes after another worker fails."""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import pytest

from memory_rl.controller import batches
from memory_rl.envs.policy_api import AlwaysKeepPolicy


@pytest.mark.parametrize("failure_site", ["episode", "progress"])
def test_failure_cancels_not_yet_started_validation_episodes(
    monkeypatch: pytest.MonkeyPatch, failure_site: str,
) -> None:
    active = threading.Event()
    failed_worker_done = threading.Event()
    started: list[str] = []

    class ObservedPool(ThreadPoolExecutor):
        def submit(self, *args: Any, **kwargs: Any) -> Future[Any]:
            future = super().submit(*args, **kwargs)

            def completed(done: Future[Any]) -> None:
                if done.exception() is not None:
                    failed_worker_done.set()

            future.add_done_callback(completed)
            return future

    class Episode:
        turns: list[Any] = []
        success = False
        terminal_reason = "step_limit"

        def __init__(self, task_id: str) -> None:
            self.task_id = task_id

        def run(self, policy: Any) -> Episode:
            started.append(self.task_id)
            if self.task_id == "0":
                assert active.wait(timeout=2)
                if failure_site == "episode":
                    raise RuntimeError("injected worker failure")
                return self
            active.set()
            assert failed_worker_done.wait(timeout=2)
            return self

    monkeypatch.setattr(batches, "ThreadPoolExecutor", ObservedPool)
    def factory(task_id: str, seed: int) -> Any:
        return Episode(task_id)

    factories = [factory] * 2

    def progress(**values: Any) -> None:
        if values["episode"] == 1:
            raise RuntimeError("injected worker failure")

    with pytest.raises(RuntimeError, match="injected worker"):
        batches.run_episodes(
            factories, [str(i) for i in range(6)],
            AlwaysKeepPolicy,
            progress=progress if failure_site == "progress" else None,
        )
    assert sorted(started) == ["0", "1"], "only in-flight episodes may finish after failure"


@pytest.mark.parametrize("failure_site", ["episode", "progress"])
def test_failure_cancels_not_yet_started_rollout_episodes(
    monkeypatch: pytest.MonkeyPatch, failure_site: str,
) -> None:
    import numpy as np
    import torch

    from memory_rl.controller import ppo
    from memory_rl.controller.policy import ControllerNet

    active = threading.Event()
    failed_worker_done = threading.Event()
    started: list[int] = []

    class ObservedPool(ThreadPoolExecutor):
        def submit(self, *args: Any, **kwargs: Any) -> Future[Any]:
            future = super().submit(*args, **kwargs)
            future.add_done_callback(
                lambda done: failed_worker_done.set() if done.exception() else None,
            )
            return future

    def run_episode(worker: Any, *args: Any) -> ppo.Rollout:
        started.append(worker)
        if worker == 0:
            assert active.wait(timeout=2)
            if failure_site == "episode":
                raise RuntimeError("injected rollout worker failure")
            return ppo.Rollout(episode_success=[False])
        active.set()
        assert failed_worker_done.wait(timeout=2)
        return ppo.Rollout(episode_success=[False])

    monkeypatch.setattr(ppo, "ThreadPoolExecutor", ObservedPool)
    monkeypatch.setattr(ppo, "_run_episode", run_episode)

    def progress(**values: Any) -> None:
        if values["episode"] == 1:
            raise RuntimeError("injected rollout worker failure")

    with pytest.raises(RuntimeError, match="injected rollout worker"):
        ppo.collect(
            [0, 1], ControllerNet(), ["task"],  # type: ignore[list-item]
            rng=np.random.default_rng(0), generator=torch.Generator(), episodes=6,
            progress=progress if failure_site == "progress" else None,
        )
    assert started == [0, 1]
