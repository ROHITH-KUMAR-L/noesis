"""The agent loop (plan.md §4.1, §6.5).

``AgentEpisode`` is stepwise so both a ``MemoryPolicy`` (baselines, evaluation)
and the PPO trainer can drive it::

    episode = AgentEpisode(env, task_id, seed=0, llm=..., meter=..., tokenizer=...)
    state = episode.begin()
    while state is not None:
        state, turn = episode.advance(policy.decide(state))
    record = episode.record(method="full_history")

Per turn: controller decision → memory edits → serialize → context check →
frozen LLM → cost meter → env step. Cost is summed over every call.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import yaml

from memory_rl.cost import (
    CacheAwareCostMeter,
    CallCost,
    CostMeter,
    EpisodeCostAccumulator,
    PricingProfile,
    TokenCostMeter,
    config_dir,
    get_profile,
)
from memory_rl.envs.agent_prompt import AgentPrompt, AgentPromptSerializer
from memory_rl.envs.base import AgentEnv, TerminalReason
from memory_rl.envs.policy_api import (
    AlwaysKeepPolicy,
    ControllerState,
    Decision,
    ItemView,
    MemoryPolicy,
)
from memory_rl.evaluation.records import config_hash, git_commit, validate_record
from memory_rl.llm.backend import LLMBackend, LLMResponse
from memory_rl.memory import (
    Compressor,
    EncodingTokenizer,
    MemoryItem,
    MemoryStatus,
    MemoryStore,
    MemoryType,
    OperationKind,
)
from memory_rl.memory.compressors import LineTruncationCompressor


class InvalidDecisionError(ValueError):
    """A policy chose an action outside the mask (never silently repaired)."""


@dataclass(frozen=True, slots=True)
class LoopConfig:
    context_limit_tokens: int = 16384
    max_output_tokens: int = 256
    env_step_seconds: float = 0.2
    #: breakpoint-mode profiles: also cache the protected prefix (robust agent-loop layout)
    prefix_breakpoint: bool = True
    #: newest N items are never candidates (the agent has not acted on them yet)
    protect_latest: int = 1
    #: optional stop sequences forwarded to the LLM backend when non-empty
    stop_sequences: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.stop_sequences, list):
            object.__setattr__(self, "stop_sequences", tuple(self.stop_sequences))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TurnTrace:
    """Per-turn inspection held in memory; never persisted as benchmark raw data."""

    turn: int
    edit: bool
    actions: dict[str, str]
    items: list[dict[str, Any]]
    prompt_tokens: int
    cost: dict[str, float | int] | None
    token_cost: float | None
    llm_text: str
    observation: str
    reward: float
    terminal_reason: str | None = None
    time_s: float = 0.0


@dataclass(slots=True)
class _Counters:
    edits: int = 0
    forced_edits: int = 0
    keep: int = 0
    compress: int = 0
    prune: int = 0
    tokens_removed: int = 0
    truncated_replies: int = 0
    #: Max |provider prompt_tokens - simulator prompt_tokens| over calls. A stable
    #: small value is the chat template's generation prompt; drift means the
    #: simulator's tokenization disagrees with what the server billed.
    provider_prompt_delta_max: int | None = None
    edit_turns: list[int] = field(default_factory=list)


class AgentEpisode:
    def __init__(
        self,
        env: AgentEnv,
        task_id: str,
        *,
        seed: int,
        llm: LLMBackend,
        meter: CostMeter,
        tokenizer: EncodingTokenizer,
        profile: PricingProfile | None = None,
        compressor: Compressor | None = None,
        config: LoopConfig | None = None,
        split: str = "valid",
    ) -> None:
        self.env = env
        self.task_id = task_id
        self.seed = seed
        self.llm = llm
        self.meter = meter
        self.tokenizer = tokenizer
        self.profile = profile
        self.compressor = compressor or LineTruncationCompressor()
        self.config = config or LoopConfig()
        self.split = split
        self.serializer = AgentPromptSerializer(tokenizer, env.system_prompt())
        # The token meter is always run alongside so both costs are recorded.
        self._token_meter = TokenCostMeter()
        self.costs = EpisodeCostAccumulator()
        self.token_costs: list[float] = []
        self.turns: list[TurnTrace] = []
        self.store = MemoryStore(tokenizer=tokenizer)
        self.counters = _Counters()
        self.terminal_reason: TerminalReason | None = None
        self.success = False
        self.score = 0.0
        self.now = 0.0
        self.latency_s = 0.0
        # Wall time spent inside the memory policy (controller overhead), separate
        # from LLM response latency.
        self.controller_s = 0.0
        self.controller_decisions = 0
        self.provider_usage: list[dict[str, Any]] = []
        self._instruction = ""
        self._few_shot = env.few_shot()
        self._turn = 0
        self._last_cached_fraction = 0.0
        self._next_id = 0
        self._started = False
        self._state_cache: (
            tuple[tuple[Any, ...], tuple[MemoryItem, ...], AgentPrompt, ControllerState] | None
        ) = None
        self._mask_cache: dict[
            str, tuple[MemoryItem, Any, Any, tuple[OperationKind, ...], int]
        ] = {}
        self._supports_stop = "stop" in inspect.signature(llm.generate).parameters
        if self.config.stop_sequences and not self._supports_stop:
            raise ValueError(
                f"stop_sequences configured but {type(llm).__name__}.generate has no `stop` "
                "parameter; they would be silently ignored"
            )

    # --- public API ---------------------------------------------------------

    @property
    def done(self) -> bool:
        return self.terminal_reason is not None

    @property
    def instruction(self) -> str:
        return self._instruction

    def begin(self) -> ControllerState:
        if self._started:
            raise RuntimeError("episode already started")
        self._started = True
        obs = self.env.reset(self.task_id, self.seed)
        if not obs.instruction:
            raise RuntimeError("env.reset must return the task instruction")
        self._instruction = obs.instruction
        self.meter.reset()
        if obs.text:
            self._add_item(obs.text, MemoryType.TOOL_RESULT)
        return self.state()

    def current_prompt(self) -> AgentPrompt:
        return self.serializer.serialize(
            self._instruction, self._few_shot, self.store.active_items()
        )

    def _get_state_and_prompt(self) -> tuple[ControllerState, AgentPrompt]:
        # advance() needs the state its caller was just handed; rebuilding it
        # re-serialises the prompt. Reuse it only if every input is unchanged
        # (store items are immutable and replaced on edit, so identity suffices).
        active = self.store.active_items()
        key = self._state_key()
        cached = self._state_cache
        if (
            cached is not None
            and cached[0] == key
            and len(cached[1]) == len(active)
            and all(a is b for a, b in zip(cached[1], active, strict=True))
        ):
            return cached[3], cached[2]
        prompt, state = self._build_state(active)
        self._state_cache = (key, active, prompt, state)
        return state, prompt

    def state(self) -> ControllerState:
        state, _ = self._get_state_and_prompt()
        return state

    def _state_key(self) -> tuple[Any, ...]:
        serializer = self.serializer
        return (
            self._turn,
            self._last_cached_fraction,
            self._instruction,
            self._few_shot,
            self.env.max_steps,
            self.config,
            # Objects, not id(): the key keeps them alive, so identities can't be reused.
            self.profile,
            self.compressor,
            self.tokenizer,
            serializer,
            serializer.tokenizer,
            serializer.system_prompt,
        )

    def _mask_and_gain(self, item: MemoryItem) -> tuple[tuple[OperationKind, ...], int]:
        cached = self._mask_cache.get(item.memory_id)
        if (
            cached is not None
            and cached[0] is item
            and cached[1] is self.compressor
            and cached[2] is self.tokenizer
        ):
            return cached[3], cached[4]
        if item.status is MemoryStatus.PRUNED or item.memory_type is MemoryType.SYSTEM:
            mask: tuple[OperationKind, ...] = ()
            gain = 0
        else:
            actions = [OperationKind.KEEP]
            gain = 0
            if item.compression_count == 0:
                candidate = self.compressor.compress(item.text)
                if candidate is not None and candidate.strip() and candidate != item.text:
                    new_count = self.tokenizer.count(candidate)
                    if new_count < item.token_count:
                        actions.append(OperationKind.COMPRESS)
                        gain = item.token_count - new_count
            actions.append(OperationKind.PRUNE)
            mask = tuple(actions)
        self._mask_cache[item.memory_id] = (item, self.compressor, self.tokenizer, mask, gain)
        return mask, gain

    def _build_state(self, active: tuple[MemoryItem, ...]) -> tuple[AgentPrompt, ControllerState]:
        prompt = self.current_prompt()
        protected_start = max(0, len(active) - self.config.protect_latest)
        protected = {item.memory_id for item in active[protected_start:]}
        views = []
        for item in active:
            start, end = prompt.item_spans[item.memory_id]
            mask: tuple[OperationKind, ...] = ()
            gain = 0
            if item.memory_id not in protected:
                mask, gain = self._mask_and_gain(item)
            views.append(
                ItemView(
                    memory_id=item.memory_id,
                    memory_type=item.memory_type,
                    status=item.status,
                    text=item.text,
                    token_count=item.token_count,
                    turn_index=item.turn_index,
                    compression_count=item.compression_count,
                    span_start=start,
                    span_end=end,
                    valid_actions=mask,
                    compression_gain=gain,
                )
            )
        profile = self.profile
        return prompt, ControllerState(
            turn=self._turn,
            max_turns=self.env.max_steps,
            instruction=self._instruction,
            items=tuple(views),
            prompt_tokens=prompt.total_prompt_tokens,
            prefix_tokens=prompt.prefix_tokens,
            context_limit=self.config.context_limit_tokens,
            last_cached_fraction=self._last_cached_fraction,
            cache_read_multiplier=profile.cache_read_multiplier if profile else 1.0,
            cache_write_multiplier=profile.cache_write_multiplier if profile else 1.0,
            cache_mode=profile.mode if profile else "none",
        )

    def item_mask(self, item: MemoryItem) -> tuple[OperationKind, ...]:
        """Engine mask plus the compress-at-most-once rule (plan.md §6.3)."""
        mask, _ = self._mask_and_gain(item)
        return mask

    def advance(self, decision: Decision) -> tuple[ControllerState | None, TurnTrace]:
        if not self._started or self.done:
            raise RuntimeError("advance() needs a started, unfinished episode")
        state, cached_prompt = self._get_state_and_prompt()
        self._apply(decision, state)

        prompt = self.current_prompt() if decision.edit else cached_prompt
        items_snapshot = self._snapshot()
        if prompt.total_prompt_tokens > self.config.context_limit_tokens:
            return None, self._finish_turn(
                decision, items_snapshot, prompt, None, None, "", "", 0.0,
                TerminalReason.CONTEXT_OVERFLOW,
            )  # fmt: skip

        if self.config.stop_sequences and self._supports_stop:
            gen: Any = self.llm.generate
            response = gen(
                prompt.messages,
                max_tokens=self.config.max_output_tokens,
                stop=self.config.stop_sequences,
            )
        else:
            response = self.llm.generate(
                prompt.messages, max_tokens=self.config.max_output_tokens
            )
        output_tokens = self.tokenizer.count(response.text)
        cost = self.meter.call(
            prompt.token_ids, output_tokens, self.now, breakpoints=self._breakpoints(prompt)
        )
        token_cost = self._token_meter.call(prompt.token_ids, output_tokens, self.now).total_cost
        self._account(cost, token_cost, response)

        self._add_item(response.text, MemoryType.ASSISTANT)
        obs, reward, done, info = self.env.step(response.text)
        self.now += self.config.env_step_seconds
        self.score += reward
        terminal: TerminalReason | None = None
        if done:
            if info.get("success"):
                self.success = True
                terminal = TerminalReason.SUCCESS
            elif info.get("env_error"):
                terminal = TerminalReason.FATAL_ERROR
            elif info.get("step_limit"):
                terminal = TerminalReason.STEP_LIMIT
            else:
                terminal = TerminalReason.ENV_DONE
        else:
            self._add_item(obs.text, MemoryType.TOOL_RESULT)
        trace = self._finish_turn(
            decision, items_snapshot, prompt, cost, token_cost, response.text, obs.text,
            reward, terminal,
        )  # fmt: skip
        return (None if self.done else self.state()), trace

    @property
    def policy_seed(self) -> int:
        """Seed for stochastic policies: distinct per (seed, task), reproducible."""
        digest = hashlib.sha256(f"{self.seed}:{self.task_id}".encode()).digest()
        return int.from_bytes(digest[:4], "big")

    def run(self, policy: MemoryPolicy) -> AgentEpisode:
        policy.reset(self.policy_seed)
        state: ControllerState | None = self.begin()
        while state is not None:
            state, _ = self.advance(self.decide(policy, state))
        return self

    def decide(self, policy: MemoryPolicy, state: ControllerState) -> Decision:
        """Ask the policy for a decision and time it as controller overhead.

        CPU time of this thread, not wall time: evaluation runs several episodes in
        threads, and wall time there mostly measures waiting for the GIL while other
        episodes tokenize or parse replies (measured ~1 ms CPU vs 100+ ms wall).
        """
        started = time.thread_time()
        decision = policy.decide(state)
        self.controller_s += time.thread_time() - started
        self.controller_decisions += 1
        return decision

    def record(
        self,
        *,
        method: str,
        variant: str = "-",
        knob: str = "-",
        extra_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.done:
            raise RuntimeError("episode is not finished")
        summary = self.costs.summary()
        counters = self.counters
        config = {
            "loop": self.config.to_dict(),
            "profile": self.profile.to_dict() if self.profile else None,
            "compressor": self.compressor.name,
            "meter": self.meter.variant,
            **(extra_config or {}),
        }
        record: dict[str, Any] = {
            "method": method,
            "variant": variant,
            "knob": knob,
            "env": self.env.name,
            "split": self.split,
            "task_id": self.task_id,
            "seed": self.seed,
            "llm": self.llm.name,
            "tokenizer": self.tokenizer.name,
            "pricing_profile": self.profile.name if self.profile else "none",
            "success": self.success,
            "score": self.score,
            "turns": len(self.turns),
            "llm_calls": summary["llm_calls"],
            "terminal_reason": str(self.terminal_reason),
            "prompt_tokens_total": summary["prompt_tokens_total"],
            "cached_tokens_total": summary["cached_tokens_total"],
            "written_tokens_total": summary["written_tokens_total"],
            "uncached_tokens_total": summary["uncached_tokens_total"],
            "output_tokens_total": summary["output_tokens_total"],
            "input_cost": summary["input_cost"],
            "cache_read_cost": summary["cache_read_cost"],
            "cache_write_cost": summary["cache_write_cost"],
            "output_cost": summary["output_cost"],
            "total_cost": summary["total_cost"],
            "token_cost": float(sum(self.token_costs)),
            "edits": counters.edits,
            "forced_edits": counters.forced_edits,
            "actions_keep": counters.keep,
            "actions_compress": counters.compress,
            "actions_prune": counters.prune,
            "tokens_removed": counters.tokens_removed,
            "edit_turns": list(counters.edit_turns),
            "latency_s": self.latency_s,
            "controller_latency_s": self.controller_s,
            "controller_decisions": self.controller_decisions,
            "truncated_replies": counters.truncated_replies,
            "provider_prompt_delta_max": counters.provider_prompt_delta_max,
            "budget": None,
            "budget_compliant": None,
            "git_commit": git_commit(),
            "config_hash": config_hash(config),
            "cost_unit": "usd" if self.meter.variant == "cache" else "tokens",
            "provider_usage_available": bool(self.provider_usage),
        }
        if self.env.name == "alfworld":
            from memory_rl.envs.alfworld import parse_action

            commands = [parse_action(turn.llm_text) for turn in self.turns]
            record["unparseable_actions"] = sum(command is None for command in commands)
            record["unique_commands"] = len({command for command in commands if command})
            record["nothing_happens_turns"] = sum(
                "nothing happens" in turn.observation.lower() for turn in self.turns
            )
        if self.profile and self.profile.illustrative:
            record["cost_unit"] = "illustrative_cost_units"
            record["cost_is_illustrative"] = True
        validate_record(record)
        return record

    # --- internals ----------------------------------------------------------

    def _breakpoints(self, prompt: AgentPrompt) -> list[int] | None:
        if self.profile is None or self.profile.mode != "breakpoint":
            return None
        points = {prompt.total_prompt_tokens}
        if self.config.prefix_breakpoint and 0 < prompt.prefix_tokens:
            points.add(prompt.prefix_tokens)
        return sorted(points)

    def _apply(self, decision: Decision, state: ControllerState) -> None:
        if not decision.edit:
            if any(op is not OperationKind.KEEP for op in decision.actions.values()):
                raise InvalidDecisionError("NO_EDIT decision must not carry non-KEEP actions")
            return
        candidates = {item.memory_id: item for item in state.candidates}
        for memory_id, op in decision.actions.items():
            view = candidates.get(memory_id)
            if view is None:
                raise InvalidDecisionError(f"{memory_id!r} is not a candidate this turn")
            if op not in view.valid_actions:
                raise InvalidDecisionError(f"{op} is masked for {memory_id!r}")
        counters = self.counters
        counters.edits += 1
        counters.forced_edits += int(decision.forced)
        counters.edit_turns.append(self._turn)
        for memory_id in candidates:
            op = decision.actions.get(memory_id, OperationKind.KEEP)
            result = self.store.apply(op, memory_id, compressor=self.compressor)
            if not result.success:
                raise InvalidDecisionError(f"{op} failed for {memory_id!r}: {result.reason}")
            if op is OperationKind.KEEP:
                counters.keep += 1
            elif op is OperationKind.COMPRESS:
                counters.compress += 1
            else:
                counters.prune += 1
            counters.tokens_removed += result.active_token_savings

    def _account(self, cost: CallCost, token_cost: float, response: LLMResponse) -> None:
        self.costs.add(cost)
        self.token_costs.append(token_cost)
        self._last_cached_fraction = cost.cached_fraction
        self.now += response.latency_s
        self.latency_s += response.latency_s
        if response.finish_reason == "length":
            self.counters.truncated_replies += 1
        if response.usage:
            self.provider_usage.append(dict(response.usage))
            provider_prompt = response.usage.get("prompt_tokens")
            if isinstance(provider_prompt, int):
                delta = abs(provider_prompt - cost.prompt_tokens)
                prev = self.counters.provider_prompt_delta_max
                self.counters.provider_prompt_delta_max = (
                    delta if prev is None else max(prev, delta)
                )

    def _add_item(self, text: str, memory_type: MemoryType) -> None:
        self._next_id += 1
        self.store.add(
            MemoryItem.create(
                memory_id=f"m{self._next_id:03d}",
                text=text,
                tokenizer=self.tokenizer,
                turn_index=self._turn,
                memory_type=memory_type,
            )
        )

    def _snapshot(self) -> list[dict[str, Any]]:
        return [
            {
                "id": item.memory_id,
                "type": item.memory_type.value,
                "status": item.status.value,
                "tokens": item.token_count,
                "turn": item.turn_index,
                "text": item.text,
            }
            for item in self.store.archived_items()
        ]

    def _finish_turn(
        self,
        decision: Decision,
        items: list[dict[str, Any]],
        prompt: AgentPrompt,
        cost: CallCost | None,
        token_cost: float | None,
        llm_text: str,
        observation: str,
        reward: float,
        terminal: TerminalReason | None,
    ) -> TurnTrace:
        trace = TurnTrace(
            turn=self._turn,
            edit=decision.edit,
            actions={k: v.value for k, v in decision.actions.items() if v != OperationKind.KEEP},
            items=items,
            prompt_tokens=prompt.total_prompt_tokens,
            cost=cost.to_dict() if cost else None,
            token_cost=token_cost,
            llm_text=llm_text,
            observation=observation,
            reward=reward,
            terminal_reason=str(terminal) if terminal else None,
            time_s=self.now,
        )
        self.turns.append(trace)
        self._turn += 1
        if terminal is not None:
            self.terminal_reason = terminal
        return trace


def pruned_text_absent(prompt: AgentPrompt, store: MemoryStore) -> bool:
    """Invariant check used by tests: no pruned item's text is in any message."""
    pruned = [item for item in store.archived_items() if item.status is MemoryStatus.PRUNED]
    return all(item.memory_id not in prompt.included_ids for item in pruned)


def prompt_digest(prompt: AgentPrompt) -> str:
    return hashlib.sha256(json.dumps(prompt.token_ids).encode()).hexdigest()[:16]


# --- CLI ------------------------------------------------------------------------


def build_meter(variant: str, profile: PricingProfile) -> CostMeter:
    if variant == "cache":
        return CacheAwareCostMeter(profile)
    if variant == "token":
        return TokenCostMeter()
    raise ValueError(f"unknown cost variant {variant!r}")


def build_llm(kind: str, *, allow_paid: bool) -> LLMBackend:
    if kind == "openai":
        if not allow_paid:
            raise SystemExit("--llm openai may spend money; re-run with --allow-paid")
        from memory_rl.llm.backend import LLMConfig, OpenAICompatibleBackend

        return OpenAICompatibleBackend(LLMConfig.from_env())
    raise SystemExit(f"unknown --llm {kind!r}")


#: Import-time snapshot; ``load_env_settings`` re-resolves it per call.
ENV_CONFIG_DIR = config_dir() / "env"


def load_env_settings(name: str) -> dict[str, Any]:
    """``configs/env/<name>.yaml`` -> {"env": {...}, "loop": {...}} (empty if absent)."""
    path = config_dir() / "env" / f"{name}.yaml"
    if not path.exists():
        return {"env": {}, "loop": {}}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {"env": dict(data.get("env") or {}), "loop": dict(data.get("loop") or {})}


def build_env(name: str, **overrides: Any) -> AgentEnv:
    if name == "alfworld":
        from memory_rl.envs.alfworld import AlfWorldEnv

        kwargs = {**load_env_settings(name)["env"], **overrides}
        return AlfWorldEnv(**kwargs)
    raise SystemExit(f"unknown --env {name!r}; only 'alfworld' is supported")


def build_loop_config(name: str, **overrides: Any) -> LoopConfig:
    return LoopConfig(**{**load_env_settings(name)["loop"], **overrides})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run agent episodes with a memory policy")
    parser.add_argument("--env", default="alfworld", choices=["alfworld"])
    parser.add_argument("--llm", default="openai", choices=["openai"])
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--profile", default="local-vllm-illustrative")
    parser.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="one short episode")
    args = parser.parse_args(argv)

    llm = build_llm(args.llm, allow_paid=args.allow_paid)
    env = build_env(args.env)
    loop_config = build_loop_config(args.env)
    profile = get_profile(args.profile)
    from memory_rl.llm.backend import LLMConfig
    from memory_rl.llm.hf_tokenizer import HFTokenizer

    tokenizer = HFTokenizer(LLMConfig.from_env().model)
    episodes = 1 if args.smoke else args.episodes
    for task_id in list(env.task_ids(args.split))[:episodes]:
        episode = AgentEpisode(
            env, task_id, seed=args.seed, llm=llm, meter=CacheAwareCostMeter(profile),
            tokenizer=tokenizer, profile=profile, config=loop_config, split=args.split,
        )  # fmt: skip
        record = episode.run(AlwaysKeepPolicy()).record(method="full_history")
        print(
            json.dumps(
                {k: record[k] for k in ("task_id", "success", "turns", "total_cost",
                                        "prompt_tokens_total", "cached_tokens_total",
                                        "terminal_reason")}  # fmt: skip
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
