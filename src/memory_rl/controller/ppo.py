"""PPO-clip with GAE for the memory controller (plan.md §7 Phase 6).

Starting hyper-parameters (pipeline validation values, not tuned optima):
ε = 0.2, γ = 1.0 (episodic), λ_GAE = 0.95, entropy 0.01, value 0.5, Adam 3e-4,
grad-norm 0.5, 4 epochs, minibatches over turns. Fails loudly on non-finite
losses, advantages or weights.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from threading import Event
from typing import Any

import numpy as np
import torch

from memory_rl.controller.env import ControllerEnv
from memory_rl.controller.features import Observation
from memory_rl.controller.policy import (
    ControllerNet,
    ObsBatch,
    _act_joint,
    evaluate_actions,
)
from memory_rl.envs.policy_api import ControllerState

#: Fixed gate for demonstrations (behaviour cloning): ControllerState -> 0 / 1.
Teacher = Callable[[ControllerState], int]


class NonFiniteError(FloatingPointError):
    pass


@dataclass(frozen=True, slots=True)
class PPOConfig:
    episodes_per_update: int = 32
    epochs: int = 4
    minibatch_size: int = 128
    clip: float = 0.2
    gamma: float = 1.0
    gae_lambda: float = 0.95
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    lr: float = 3e-4
    max_grad_norm: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        for name in ("episodes_per_update", "epochs", "minibatch_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("clip", "gamma", "gae_lambda", "entropy_coef", "value_coef",
                     "lr", "max_grad_norm"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 < self.clip < 1 or not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("clip, gamma, gae_lambda outside valid range")
        if self.lr <= 0 or self.max_grad_norm <= 0:
            raise ValueError("lr and max_grad_norm must be positive")


@dataclass(slots=True)
class Rollout:
    obs: list[Observation] = field(default_factory=list)
    gate: list[int] = field(default_factory=list)
    items: list[np.ndarray] = field(default_factory=list)
    log_prob: list[float] = field(default_factory=list)
    gate_log_prob: list[float] = field(default_factory=list)
    item_log_prob_mean: list[float] = field(default_factory=list)
    value: list[float] = field(default_factory=list)
    reward: list[float] = field(default_factory=list)
    done: list[bool] = field(default_factory=list)
    episode_returns: list[float] = field(default_factory=list)
    episode_success: list[bool] = field(default_factory=list)
    episode_edits: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.reward)


def compute_gae(
    rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, gamma: float, lam: float
) -> tuple[np.ndarray, np.ndarray]:
    """Episodic GAE; a terminal step never bootstraps from the next state."""
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float64)
    last = 0.0
    for t in range(n - 1, -1, -1):
        nonterminal = 0.0 if dones[t] else 1.0
        next_value = values[t + 1] if t + 1 < n else 0.0
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    returns = adv + values
    if not (np.isfinite(adv).all() and np.isfinite(returns).all()):
        raise NonFiniteError("non-finite advantages or returns")
    return adv, returns


def _run_episode(
    cenv: ControllerEnv,
    net: ControllerNet,
    task_id: str,
    seed: int,
    generator: torch.Generator,
    teacher: Teacher | None = None,
) -> Rollout:
    rollout = Rollout()
    obs: Observation | None = cenv.reset(task_id, seed=seed)
    done = False
    info: dict[str, Any] = {}
    while not done:
        assert obs is not None
        gate, items, joint = _act_joint(net, obs, greedy=False, generator=generator)
        if teacher is not None:
            # Demonstration for behaviour cloning (compaction mode: one-hot masks, so
            # argmax is the planned action). The recorded log-probs are the net's own
            # sample and must not be used for a PPO update.
            gate = int(teacher(cenv.state)) if bool(obs.candidate.any()) else 0
            items = obs.action_mask.argmax(axis=1).astype(np.int64)
        next_obs, reward, done, info = cenv.step(gate, items)
        rollout.obs.append(obs)
        rollout.gate.append(gate)
        rollout.items.append(items)
        rollout.log_prob.append(float(joint.log_prob[0]))
        rollout.gate_log_prob.append(float(joint.gate_log_prob[0]))
        rollout.item_log_prob_mean.append(float(joint.item_log_prob_mean[0]))
        rollout.value.append(float(joint.value[0]))
        rollout.reward.append(reward)
        rollout.done.append(done)
        obs = next_obs
    rollout.episode_returns.append(float(info["episode_return"]))
    rollout.episode_success.append(bool(info["success"]))
    assert cenv.episode is not None
    rollout.episode_edits.append(cenv.episode.counters.edits)
    return rollout


def _merge(parts: list[Rollout]) -> Rollout:
    merged = Rollout()
    for part in parts:
        merged.obs.extend(part.obs)
        merged.gate.extend(part.gate)
        merged.items.extend(part.items)
        merged.log_prob.extend(part.log_prob)
        merged.gate_log_prob.extend(part.gate_log_prob)
        merged.item_log_prob_mean.extend(part.item_log_prob_mean)
        merged.value.extend(part.value)
        merged.reward.extend(part.reward)
        merged.done.extend(part.done)
        merged.episode_returns.extend(part.episode_returns)
        merged.episode_success.extend(part.episode_success)
        merged.episode_edits.extend(part.episode_edits)
    return merged


def collect(
    cenvs: ControllerEnv | Sequence[ControllerEnv],
    net: ControllerNet,
    task_ids: list[str],
    *,
    rng: np.random.Generator,
    generator: torch.Generator,
    episodes: int,
    progress: Callable[..., Any] | None = None,
    teacher: Teacher | None = None,
) -> Rollout:
    """Sample ``episodes`` rollouts, optionally one thread per ``ControllerEnv``.

    With ``teacher`` (state -> gate), the gate follows the teacher instead of the net:
    demonstrations for ``warm_start.clone_gate``, not a PPO batch.

    LLM calls are I/O bound, so independent episodes run in parallel and vLLM
    batches them; the PPO update stays single-threaded. Each worker owns its
    ``ControllerEnv`` (and therefore its agent env), so no mutable state is
    shared. Episode order, task sampling and per-episode RNG are fixed before
    dispatch, so the merged rollout is identical to a sequential run.
    """
    pool = [cenvs] if isinstance(cenvs, ControllerEnv) else list(cenvs)
    if not pool:
        raise ValueError("collect() needs at least one ControllerEnv")
    net.eval()

    # Sample the plan sequentially: one RNG, one deterministic task order.
    plan = [
        (task_ids[int(rng.integers(len(task_ids)))], int(rng.integers(2**31)))
        for _ in range(episodes)
    ]
    # Consume RNG state, rather than repeating initial_seed() at each update.
    base_seed = int(torch.randint(2**31, (1,), generator=generator, device=generator.device).item())
    generators = [
        torch.Generator(device=next(net.parameters()).device).manual_seed(
            (base_seed + i) % (2**63 - 1)
        ) for i in range(episodes)
    ]
    cancelled = Event()

    def run_bucket(worker: int) -> list[tuple[int, Rollout]]:
        cenv = pool[worker]
        results = []
        for i in range(worker, episodes, len(pool)):
            if cancelled.is_set():
                break
            try:
                part = _run_episode(
                    cenv, net, plan[i][0], plan[i][1], generators[i], teacher
                )
                if progress:
                    progress(
                        episode=i + 1, episodes=episodes, turns=len(part),
                        success=part.episode_success[0],
                    )
            except BaseException:
                cancelled.set()
                raise
            results.append((i, part))
        return results

    if len(pool) == 1 or episodes == 1:
        parts = run_bucket(0)
    else:
        workers = min(len(pool), episodes)
        # One task per env: a cenv is never touched by two threads at once.
        with ThreadPoolExecutor(max_workers=workers) as executor:
            buckets = list(executor.map(run_bucket, range(workers)))
        parts = [item for bucket in buckets for item in bucket]

    ordered = [rollout for _, rollout in sorted(parts, key=lambda pair: pair[0])]
    return _merge(ordered)


def _minibatch_slices(n: int, minibatch_size: int) -> list[tuple[int, int]]:
    """Split ``n`` samples into slices, merging a tiny trailing remainder into the previous one."""
    if n <= minibatch_size:
        return [(0, n)]
    slices = [(start, min(start + minibatch_size, n)) for start in range(0, n, minibatch_size)]
    min_tail = max(2, minibatch_size // 4)
    if len(slices) >= 2 and (slices[-1][1] - slices[-1][0]) < min_tail:
        prev_start, _ = slices[-2]
        _, last_end = slices.pop()
        slices[-1] = (prev_start, last_end)
    return slices


def update(
    net: ControllerNet,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    config: PPOConfig,
    *,
    rng: np.random.Generator,
) -> dict[str, float]:
    adv, returns = compute_gae(
        np.asarray(rollout.reward, dtype=np.float64),
        np.asarray(rollout.value, dtype=np.float64),
        np.asarray(rollout.done, dtype=bool),
        config.gamma,
        config.gae_lambda,
    )
    adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
    device = next(net.parameters()).device
    batch = ObsBatch.from_observations(rollout.obs).to(device)
    gate = torch.as_tensor(rollout.gate, dtype=torch.long, device=device)
    items = torch.as_tensor(np.stack(rollout.items), dtype=torch.long, device=device)
    if len(rollout.gate_log_prob) == len(rollout):
        old_gate_lp = torch.as_tensor(rollout.gate_log_prob, dtype=torch.float32, device=device)
        old_item_lp = torch.as_tensor(
            rollout.item_log_prob_mean, dtype=torch.float32, device=device
        )
    else:
        with torch.no_grad():
            old_joint = evaluate_actions(net(batch), batch, gate, items)
        old_gate_lp = old_joint.gate_log_prob
        old_item_lp = old_joint.item_log_prob_mean
    adv_t = torch.as_tensor(adv_n, dtype=torch.float32, device=device)
    ret_t = torch.as_tensor(returns, dtype=torch.float32, device=device)

    net.train()
    stats: dict[str, list[float]] = {"policy_loss": [], "value_loss": [], "entropy": [], "kl": []}
    n = len(rollout)
    slices = _minibatch_slices(n, config.minibatch_size)
    for _ in range(config.epochs):
        order = rng.permutation(n)
        for start, end in slices:
            idx = torch.as_tensor(order[start:end], device=device)
            mb = batch.index(idx)
            out = net(mb)
            joint = evaluate_actions(out, mb, gate[idx], items[idx])
            a = adv_t[idx]
            # Clip gate and mean-item ratios separately so high-candidate EDIT turns
            # do not saturate PPO clipping or scale item gradients by O(N_cand).
            gate_ratio = torch.exp(joint.gate_log_prob - old_gate_lp[idx])
            gate_surr = torch.min(
                gate_ratio * a, torch.clamp(gate_ratio, 1 - config.clip, 1 + config.clip) * a
            )
            item_ratio = torch.exp(joint.item_log_prob_mean - old_item_lp[idx])
            edit = (gate[idx] == 1).float()
            item_surr = edit * torch.min(
                item_ratio * a, torch.clamp(item_ratio, 1 - config.clip, 1 + config.clip) * a
            )
            policy_loss = -(gate_surr + item_surr).mean()
            value_loss = 0.5 * (joint.value - ret_t[idx]).pow(2).mean()
            entropy = joint.entropy.mean()
            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy
            if not torch.isfinite(loss):
                raise NonFiniteError("non-finite PPO loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), config.max_grad_norm)
            optimizer.step()
            stats["policy_loss"].append(policy_loss.item())
            stats["value_loss"].append(value_loss.item())
            stats["entropy"].append(entropy.item())
            stats["kl"].append(
                (
                    (old_gate_lp[idx] - joint.gate_log_prob)
                    + (old_item_lp[idx] - joint.item_log_prob_mean)
                )
                .mean()
                .item()
            )
    for param in net.parameters():
        if not torch.isfinite(param).all():
            raise NonFiniteError("non-finite network weights after update")
    return {k: float(np.mean(v)) for k, v in stats.items()}
