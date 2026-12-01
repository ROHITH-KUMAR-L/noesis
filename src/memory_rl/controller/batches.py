"""Bounded episode batches; independent env and policy per worker."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any

from memory_rl.controller.env import EpisodeFactory
from memory_rl.envs.agent_loop import AgentEpisode
from memory_rl.envs.policy_api import MemoryPolicy


def run_episodes(
    factories: Sequence[EpisodeFactory],
    task_ids: Sequence[str],
    make_policy: Callable[[], MemoryPolicy],
    progress: Callable[..., Any] | None = None,
) -> list[AgentEpisode]:
    if not factories or not task_ids:
        raise ValueError("episode batch needs nonempty factories and task_ids")
    workers = min(len(factories), len(task_ids))
    cancelled = Event()

    def bucket(worker: int) -> list[tuple[int, AgentEpisode]]:
        results = []
        for index in range(worker, len(task_ids), workers):
            if cancelled.is_set():
                break
            try:
                episode = factories[worker](task_ids[index], 0).run(make_policy())
                if progress:
                    progress(
                        episode=index + 1, episodes=len(task_ids), turns=len(episode.turns),
                        success=episode.success, terminal=str(episode.terminal_reason),
                    )
            except BaseException:
                cancelled.set()
                raise
            results.append((index, episode))
        return results

    if workers == 1:
        results = bucket(0)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = [entry for entries in pool.map(bucket, range(workers)) for entry in entries]
    return [episode for _, episode in sorted(results, key=lambda entry: entry[0])]
