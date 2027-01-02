"""Gate-only control over a fixed large compaction (RESULTS.md section 11).

In this mode the controller decides only *when* to edit; the edit itself is
``CompactionMode``'s single large compaction. The observation encodes that:
each item the compaction touches gets a one-hot action mask (its planned
action), every other item gets no candidate mask, and when the compaction would
free fewer than ``min_gain`` tokens no item is a candidate, so EDIT is masked.
A one-hot mask gives that action probability exactly 1, so the item log-prob
is exactly 0 and the PPO objective reduces to the gate alone, without any
change to the network or the PPO update.

The overflow safeguard is part of the environment: when the prompt exceeds the
context limit and the gate chose NO_EDIT, the compaction is applied anyway and
counted as a forced edit.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import numpy as np

from memory_rl.baselines.rules import CompactionMode
from memory_rl.controller.features import ACTIONS, Observation, build_observation
from memory_rl.envs.policy_api import ControllerState, Decision
from memory_rl.memory import OperationKind


def restrict_observation(obs: Observation, actions: Mapping[str, OperationKind]) -> Observation:
    """One-hot masks for the planned items; no candidates when ``actions`` is empty."""
    mask = np.zeros_like(obs.action_mask)
    for slot, memory_id in enumerate(obs.item_ids):
        op = actions.get(memory_id)
        if op is None:
            continue
        a = ACTIONS.index(op)
        if not obs.action_mask[slot, a]:
            raise ValueError(f"planned {op} is masked for {memory_id!r}")
        mask[slot, a] = True
    return dataclasses.replace(obs, action_mask=mask)


def observe(state: ControllerState, mode: CompactionMode | None) -> Observation:
    obs = build_observation(state)
    return obs if mode is None else restrict_observation(obs, mode.allowed(state))


def finalize(decision: Decision, state: ControllerState, mode: CompactionMode | None) -> Decision:
    """Apply the overflow safeguard to a NO_EDIT decision."""
    if mode is None or decision.edit:
        return decision
    return mode.forced(state) or decision


def mode_from_meta(meta: Mapping[str, Any]) -> CompactionMode | None:
    """The checkpoint's compaction mode; ``None`` for per-item controllers (older runs)."""
    data = meta.get("compaction")
    return None if not data else CompactionMode(**dict(data))
