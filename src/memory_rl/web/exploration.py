"""Explicit demonstration intervention, separate from learned policy inference."""

from __future__ import annotations

import random
from typing import Any

from memory_rl.envs.policy_api import ControllerState, Decision
from memory_rl.memory import MemoryType, OperationKind

EXPLORATION_FILL = 0.8


def select_decision(
    state: ControllerState, trained: Decision, *, mode: str, rng: random.Random,
) -> tuple[Decision, dict[str, Any]]:
    if mode not in ("trained", "balanced_exploration"):
        raise ValueError("unknown decision mode")
    fill = state.prompt_tokens / state.context_limit
    audit: dict[str, Any] = {
        "decision_source": "trained_controller",
        "trained_decision": {
            "edit": trained.edit,
            "actions": {key: value.value for key, value in trained.actions.items()},
        },
        "prompt_fill_before": fill,
        "selection_reason": "trained_mode" if mode == "trained" else "below_threshold",
    }
    if mode == "trained" or fill < EXPLORATION_FILL:
        return trained, audit
    eligible = [
        item for item in state.candidates
        if item.memory_type is MemoryType.TOOL_RESULT
        and item.turn_index < state.turn
        and item.compression_gain > 0
        and OperationKind.COMPRESS in item.valid_actions
        and OperationKind.PRUNE in item.valid_actions
    ]
    if not eligible:
        audit["selection_reason"] = "no_eligible_observation"
        return trained, audit
    target = min(eligible, key=lambda item: (item.turn_index, item.memory_id))
    action = rng.choice((OperationKind.COMPRESS, OperationKind.PRUNE))
    audit.update({
        "decision_source": "balanced_exploration",
        "selection_reason": "budget_pressure",
        "sampling_probabilities": {"compress": 0.5, "prune": 0.5},
        "selected_item": target.memory_id,
    })
    return Decision(edit=True, actions={target.memory_id: action}), audit
