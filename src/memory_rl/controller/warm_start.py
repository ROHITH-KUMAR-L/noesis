"""Behaviour-clone the gate from a fixed compaction trigger before PPO (RESULTS.md §11).

PPO from a neutral gate drifted to never editing (section 10.1). Here the gate
starts as a copy of a fixed-trigger rule, fitted on that rule's own train-split
demonstrations with smoothed labels, so PPO can still explore away from it. The
value head is fitted to the demonstrations' Monte-Carlo returns at the same time;
otherwise the first PPO updates would run on an untrained critic and undo the
warm start.
"""

from __future__ import annotations

import numpy as np
import torch

from memory_rl.controller.policy import ControllerNet, ObsBatch
from memory_rl.controller.ppo import NonFiniteError, Rollout, compute_gae


def clone_gate(
    net: ControllerNet,
    demos: Rollout,
    *,
    epochs: int = 200,
    lr: float = 1e-3,
    smoothing: float = 0.1,
) -> dict[str, float]:
    """Fit the gate (cross-entropy, labels smoothed to 1 - ``smoothing``) and the value
    head (MSE to returns) on ``demos``. Rows where EDIT is masked carry no gate label."""
    if len(demos) == 0:
        raise ValueError("warm start needs at least one demonstration transition")
    if not 0.0 <= smoothing < 0.5:
        raise ValueError("smoothing must be in [0, 0.5)")
    device = next(net.parameters()).device
    rewards = np.asarray(demos.reward, dtype=np.float64)
    _, returns = compute_gae(
        rewards, np.zeros_like(rewards), np.asarray(demos.done, dtype=bool), 1.0, 1.0
    )
    batch = ObsBatch.from_observations(demos.obs).to(device)
    label = torch.as_tensor(demos.gate, dtype=torch.long, device=device)
    ret = torch.as_tensor(returns, dtype=torch.float32, device=device)
    can_edit = batch.candidate.any(dim=1)
    target = torch.full((len(demos), 2), smoothing, device=device)
    target[torch.arange(len(demos), device=device), label] = 1.0 - smoothing
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    gate_loss = value_loss = torch.zeros((), device=device)
    for _ in range(epochs):
        out = net(batch)
        if bool(can_edit.any()):
            logp = torch.log_softmax(out.gate_logits[can_edit], dim=-1)
            gate_loss = -(target[can_edit] * logp).sum(-1).mean()
        value_loss = 0.5 * (out.value - ret).pow(2).mean()
        loss = gate_loss + value_loss
        if not torch.isfinite(loss):
            raise NonFiniteError("non-finite warm-start loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    net.eval()
    with torch.no_grad():
        p_edit = torch.softmax(net(batch).gate_logits, dim=-1)[:, 1]
    decided = can_edit.float().sum().clamp(min=1.0)
    agree = (((p_edit >= 0.5).long() == label) & can_edit).float().sum() / decided
    return {
        "warm_start_transitions": float(len(demos)),
        "warm_start_editable": float(can_edit.float().sum()),
        "warm_start_teacher_edit_rate": float(
            ((label == 1) & can_edit).float().sum() / decided
        ),
        "warm_start_gate_agreement": float(agree),
        "warm_start_gate_loss": float(gate_loss.detach()),
        "warm_start_value_loss": float(value_loss.detach()),
    }
