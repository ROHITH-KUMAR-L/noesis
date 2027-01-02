"""Hand-written memory policies (plan.md §7 Phase 5).

Every baseline implements ``MemoryPolicy`` and only picks actions inside the
masks it is given. None of them sees anything a real agent could not.

| name                 | rule                                                        | knob |
|----------------------|-------------------------------------------------------------|------|
| full_history         | never edit                                                  | —    |
| sliding_window       | prune items older than the last K turns                     | K    |
| obs_masking          | replace tool outputs older than M turns with a placeholder  | M    |
| threshold_compaction | once the prompt exceeds T: compress, then prune the oldest  | T    |
|                      | tool outputs down to T/2                                    |      |
| cadoc_rule           | CADOC online commit rule (Eq. 14), see ``CadocRule``        | M    |
| timed_compaction     | once the prompt exceeds T: one compaction down to G tokens, | T, G |
|                      | only if it frees >= 1,000; overflow safeguard at the limit  |      |
| break_even           | threshold plan, committed only if saving >= (1+m) x rebuild | m    |
| random               | random gate and actions under the masks                     | p    |
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from memory_rl.envs.policy_api import AlwaysKeepPolicy, ControllerState, Decision, ItemView
from memory_rl.memory import MemoryType, OperationKind

PLACEHOLDER = "[old observation omitted]"


@dataclass(frozen=True, slots=True)
class PlaceholderCompressor:
    """Observation masking: replace the whole text with a fixed placeholder."""

    placeholder: str = PLACEHOLDER
    name: str = "placeholder-mask"

    def compress(self, text: str) -> str | None:
        return self.placeholder


def _age(state: ControllerState, item: ItemView) -> int:
    return state.turn - item.turn_index


@dataclass
class SlidingWindow:
    k: int = 2
    name: str = "sliding_window"

    def reset(self, seed: int) -> None:
        return None

    def decide(self, state: ControllerState) -> Decision:
        actions = {
            item.memory_id: OperationKind.PRUNE
            for item in state.candidates
            if _age(state, item) > self.k
        }
        return Decision(edit=bool(actions), actions=actions)


@dataclass
class ObservationMasking:
    """Must-beat baseline (arXiv 2508.21433): keep thoughts/actions, mask old outputs."""

    m: int = 2
    name: str = "obs_masking"
    compressor: PlaceholderCompressor = field(default_factory=PlaceholderCompressor)

    def reset(self, seed: int) -> None:
        return None

    def decide(self, state: ControllerState) -> Decision:
        actions = {
            item.memory_id: OperationKind.COMPRESS
            for item in state.candidates
            if item.memory_type is MemoryType.TOOL_RESULT
            and _age(state, item) > self.m
            and OperationKind.COMPRESS in item.valid_actions
        }
        return Decision(edit=bool(actions), actions=actions)


def threshold_plan(state: ControllerState, t: int) -> tuple[dict[str, OperationKind], int]:
    """Threshold-compaction candidate edit and its estimated token reduction.

    Empty plan while the prompt is at most ``t``. Otherwise compress every compressible item,
    then prune the oldest tool outputs until the estimate reaches ``t // 2``. Only actions that
    are valid for the item (masks) are chosen. Shared by ``ThresholdCompaction`` and ``BreakEven``.
    """
    if state.prompt_tokens <= t:
        return {}, 0
    return compaction_plan(state, t // 2)


def compaction_plan(state: ControllerState, target: int) -> tuple[dict[str, OperationKind], int]:
    """One large compaction: compress every compressible item, then prune the oldest tool
    outputs until the estimated prompt is at most ``target``. Returns the plan and its
    estimated token reduction; only actions valid for the item (masks) are chosen."""
    actions: dict[str, OperationKind] = {}
    estimate = state.prompt_tokens
    for item in state.candidates:
        if OperationKind.COMPRESS in item.valid_actions and item.compression_gain > 0:
            actions[item.memory_id] = OperationKind.COMPRESS
            estimate -= item.compression_gain
    for item in state.candidates:  # oldest first
        if estimate <= target:
            break
        if item.memory_type is MemoryType.TOOL_RESULT and OperationKind.PRUNE in item.valid_actions:
            gain = item.compression_gain if item.memory_id in actions else 0
            actions[item.memory_id] = OperationKind.PRUNE
            estimate -= (item.span_end - item.span_start) - gain
    return actions, state.prompt_tokens - estimate


@dataclass(frozen=True, slots=True)
class CompactionMode:
    """A fixed large-compaction operator; a gate (learned or fixed) decides only *when*.

    An edit is allowed only when ``compaction_plan(state, target)`` frees at least
    ``min_gain`` tokens, so small cache-breaking edits are impossible. With ``backstop``,
    a prompt over the context limit is compacted even if the gate chose NO_EDIT (an
    overflow safeguard, counted as a forced edit).
    """

    target: int = 1500
    min_gain: int = 1000
    backstop: bool = True

    def __post_init__(self) -> None:
        if type(self.target) is not int or self.target < 0:
            raise ValueError("compaction target must be a nonnegative integer")
        if type(self.min_gain) is not int or self.min_gain < 1:
            raise ValueError("compaction min_gain must be a positive integer")
        if type(self.backstop) is not bool:
            raise ValueError("compaction backstop must be a bool")

    def allowed(self, state: ControllerState) -> dict[str, OperationKind]:
        """The compaction an EDIT applies now, or ``{}`` when EDIT is not allowed."""
        actions, gain = compaction_plan(state, self.target)
        return actions if gain >= self.min_gain else {}

    def forced(self, state: ControllerState) -> Decision | None:
        """The safeguard edit for a prompt over the context limit, if any."""
        if not self.backstop or state.prompt_tokens <= state.context_limit:
            return None
        actions, gain = compaction_plan(state, self.target)
        return Decision(edit=True, actions=actions, forced=True) if actions and gain > 0 else None

    def to_dict(self) -> dict[str, Any]:
        return {"target": self.target, "min_gain": self.min_gain, "backstop": self.backstop}


@dataclass
class TimedCompaction:
    """``CompactionMode`` with a fixed trigger: compact once the prompt exceeds ``trigger``.

    The same operator as the gate-only PPO controller, so comparing the two isolates the
    learned timing. ``trigger`` at the context limit is the overflow safeguard alone.
    """

    trigger: int = 3000
    target: int = 1500
    min_gain: int = 1000
    name: str = "timed_compaction"
    mode: CompactionMode = field(init=False)

    def __post_init__(self) -> None:
        self.mode = CompactionMode(self.target, self.min_gain, backstop=True)

    def reset(self, seed: int) -> None:
        return None

    def decide(self, state: ControllerState) -> Decision:
        if state.prompt_tokens > self.trigger:
            actions = self.mode.allowed(state)
            if actions:
                return Decision(edit=True, actions=actions)
        return self.mode.forced(state) or Decision.no_edit()


@dataclass
class ThresholdCompaction:
    t: int = 3000
    name: str = "threshold_compaction"

    def reset(self, seed: int) -> None:
        return None

    def decide(self, state: ControllerState) -> Decision:
        actions, _ = threshold_plan(state, self.t)
        return Decision(edit=bool(actions), actions=actions)


@dataclass
class BreakEven:
    """Break-even commit rule: edit only when the saving beats the cache-rebuild cost.

    Re-implementation in spirit of the Self-GC commit rule (arXiv:2607.00692,
    ``CommitBenefit ~ N_future (C - C') - L_cache_break - L_GC``), not the paper's code.
    Candidate edit = ``threshold_plan(state, t)``. Prices are in units of the base input
    price, taken from the multipliers in ``ControllerState`` (the pricing profile).
    Billing itself still goes through the cache simulator.

    * ``N`` = expected remaining calls, counting this one (see below);
    * ``R`` = tokens removed by the plan; ``w_s`` = ``cache_read_multiplier`` (removed tokens
      would be read from cache on every later call), or 1 when ``cache_mode == "none"``;
    * saving = ``N * R * w_s``;
    * ``s`` = first prompt token of the earliest edited item; ``F`` = start of the newest
      turns (cache frontier, as in ``CadocRule``); surviving cached suffix
      ``S = max(F - s - R, 0)``;
    * rebuild = ``S * max(w_w - w_r, 0)`` with ``w_w``/``w_r`` the write/read multipliers
      (0 when ``cache_mode == "none"``);
    * **commit iff saving > 0 and saving >= (1 + margin) * rebuild**.

    Horizon ``N``: ``max(1, round(horizon_frac * (max_turns - turn)))`` (default). With
    ``empirical=True`` and at least one finished episode seen by this instance:
    ``max(1, round(mean_len) - turn)``, ``mean_len`` the running mean of completed-episode
    lengths (turns). Both use only the turn counter and step budget, which the policy
    sees. ``run_eval`` builds a fresh policy per episode, so there the empirical option
    always falls back to ``horizon_frac``. Deterministic given episode order.
    """

    margin: float = 0.0
    t: int = 3000
    horizon_frac: float = 0.5
    empirical: bool = False
    name: str = "break_even"
    _lengths: list[int] = field(default_factory=list)
    _last_turn: int = -1

    def reset(self, seed: int) -> None:
        if self._last_turn >= 0:
            self._lengths.append(self._last_turn + 1)
        self._last_turn = -1

    def expected_calls(self, state: ControllerState) -> int:
        if self.empirical and self._lengths:
            mean_len = sum(self._lengths) / len(self._lengths)
            return max(1, round(mean_len) - state.turn)
        return max(1, round(self.horizon_frac * (state.max_turns - state.turn)))

    def decide(self, state: ControllerState) -> Decision:
        self._last_turn = state.turn
        actions, removed = threshold_plan(state, self.t)
        if not actions or removed <= 0:
            return Decision.no_edit()
        by_id = {item.memory_id: item for item in state.items}
        first_start = min(by_id[mid].span_start for mid in actions)
        new_items = [item for item in state.items if item.turn_index >= state.turn - 1]
        frontier = min((i.span_start for i in new_items), default=state.prompt_tokens)
        n_calls = self.expected_calls(state)
        cached = state.cache_mode != "none"
        w_r = state.cache_read_multiplier
        saving = n_calls * removed * (w_r if cached else 1.0)
        survivors = max(frontier - first_start - removed, 0)
        rebuild = survivors * max(state.cache_write_multiplier - w_r, 0.0) if cached else 0.0
        if saving > 0 and saving >= (1.0 + self.margin) * rebuild:
            return Decision(edit=True, actions=actions)
        return Decision.no_edit()


@dataclass
class CadocRule:
    """CADOC-style analytical commit rule, re-implemented from Yao, Zhou & Xu (2026),
    "CADOC: Cache-Aware Dynamic Object Context for Long-Horizon Agents",
    arXiv:2609.37012, Sec. 3 (Eqs. 11–14).

    Costs are in uncached-token units with cached tokens weighted by ``w_r`` (Eq. 1);
    ``w_r`` is the pricing profile's cache-read multiplier.

    * pending objects: tool outputs older than ``m`` turns that the fixed compressor
      can still shorten; ``G_t = Σ (L_keep − L_commit)`` (Eq. 11);
    * waiting ledger: after every request that still carries them raw,
      ``W ← W + w_r · G_t`` (Eq. 12); reset to 0 after a commit;
    * shared reconstruction cost: ``Q_t = F_0 + (1 − w_r) · H_t``, with ``H_t`` the
      cached tokens after the newest pending object and before the cache frontier
      (Eq. 13); the frontier is the end of the previous prompt;
    * **commit all pending replacements if ``W_t + w_r · G_t ≥ Q_t``** (Eq. 14).

    Deviations (documented): CADOC replaces objects with retrievable "Cards"; this
    environment has no retrieval, so the replacement is the shared fixed compressor
    (originals stay in the archive only). ``F_0 = 0`` as in the paper's replay. An
    optional hard guard forces a commit when the prompt exceeds ``guard_fill`` of the
    context limit ("hard capacity limits can force an earlier commit").
    """

    m: int = 1
    f0: float = 0.0
    guard_fill: float = 0.9
    name: str = "cadoc_rule"
    ledger: float = 0.0

    def reset(self, seed: int) -> None:
        self.ledger = 0.0

    def pending(self, state: ControllerState) -> list[ItemView]:
        return [
            item
            for item in state.candidates
            if item.memory_type is MemoryType.TOOL_RESULT
            and _age(state, item) > self.m
            and OperationKind.COMPRESS in item.valid_actions
            and item.compression_gain > 0
        ]

    def decide(self, state: ControllerState) -> Decision:
        pending = self.pending(state)
        if not pending:
            return Decision.no_edit()
        w_r = state.cache_read_multiplier
        gain = float(sum(item.compression_gain for item in pending))
        newest_pending_end = max(item.span_end for item in pending)
        new_items = [item for item in state.items if item.turn_index >= state.turn - 1]
        frontier = min((i.span_start for i in new_items), default=state.prompt_tokens)
        shared = max(frontier - newest_pending_end, 0)
        q = self.f0 + (1.0 - w_r) * shared
        forced = state.prompt_tokens > self.guard_fill * state.context_limit
        if self.ledger + w_r * gain >= q or forced:
            self.ledger = 0.0
            return Decision(
                edit=True, actions={item.memory_id: OperationKind.COMPRESS for item in pending}
            )
        self.ledger += w_r * gain
        return Decision.no_edit()


@dataclass
class RandomPolicy:
    p_edit: float = 0.3
    name: str = "random"
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def decide(self, state: ControllerState) -> Decision:
        if not state.candidates or self.rng.random() >= self.p_edit:
            return Decision.no_edit()
        actions = {
            item.memory_id: item.valid_actions[int(self.rng.integers(len(item.valid_actions)))]
            for item in state.candidates
        }
        return Decision(edit=True, actions=actions)


#: method -> (constructor taking the knob, default knob grid)
BASELINES: dict[str, tuple[type, tuple[Any, ...]]] = {
    "full_history": (AlwaysKeepPolicy, ()),
    "sliding_window": (SlidingWindow, (1, 2, 3, 4)),
    "obs_masking": (ObservationMasking, (0, 1, 2, 3)),
    "threshold_compaction": (ThresholdCompaction, (2500, 3000, 3500, 4000)),
    "timed_compaction": (  # knob = (trigger, target); min_gain 1000
        TimedCompaction,
        tuple((t, g) for t in (3000, 3500, 4000) for g in (1000, 1500, 2000)),
    ),
    "cadoc_rule": (CadocRule, (1, 2, 3)),
    "break_even": (  # knob = (T, margin, horizon_frac)
        BreakEven,
        tuple(
            (t, m, f)
            for t in (2500, 3000, 3500, 4000)
            for m in (0.0, 1.0, 2.0)
            for f in (0.5, 0.25)
        ),
    ),
    "random": (RandomPolicy, (0.1, 0.3)),
}


def build_baseline(method: str, knob: Any = None) -> object:
    try:
        cls, grid = BASELINES[method]
    except KeyError as exc:
        raise ValueError(f"unknown baseline {method!r}; choose from {sorted(BASELINES)}") from exc
    if not grid:
        return cls()
    value = grid[0] if knob is None else knob
    if method == "random":
        return cls(p_edit=float(value))

    def _int(v: Any) -> int:
        if isinstance(v, float) and not v.is_integer():
            raise ValueError(f"{method} knob must be an integer, got {v!r}")
        return int(v)

    if method in ("sliding_window",):
        return cls(k=_int(value))
    if method == "threshold_compaction":
        return cls(t=_int(value))
    if method == "timed_compaction":
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError("timed_compaction knob must be (trigger, target)")
        return cls(trigger=_int(value[0]), target=_int(value[1]))
    if method == "break_even":
        if isinstance(value, (list, tuple)):  # (t, margin, horizon_frac)
            t, margin, frac = value
            return cls(t=int(t), margin=float(margin), horizon_frac=float(frac))
        return cls(margin=float(value))
    return cls(m=_int(value))
