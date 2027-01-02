"""Live ALFWorld execution; no alternative agent or environment is available."""

from __future__ import annotations

import json
import logging
import random
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field

from memory_rl.cost import CacheAwareCostMeter, get_profile
from memory_rl.cost.pricing import PricingProfile, config_dir, profile_from_mapping
from memory_rl.envs.agent_loop import AgentEpisode, LoopConfig, build_env
from memory_rl.envs.policy_api import ControllerState
from memory_rl.llm.backend import LLMConfig, OpenAICompatibleBackend
from memory_rl.llm.hf_tokenizer import HFTokenizer
from memory_rl.web.exploration import EXPLORATION_FILL, select_decision

LOG = logging.getLogger(__name__)


class LiveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(min_length=1, max_length=256)
    checkpoint: str = Field(min_length=1, max_length=160)
    seed: int = Field(default=0, ge=0, le=2147483647)
    mode: Literal[
        "trained", "balanced_exploration",
        "full_history", "sliding_window", "obs_masking", "threshold_compaction",
    ] = "trained"


# Comparison methods with the knobs used in configs/evaluation.yaml. They run on
# the same task, seed, model and loop settings as the selected checkpoint.
BASELINE_MODES: dict[str, Any] = {
    "full_history": None,
    "sliding_window": 2,
    "obs_masking": 2,
    "threshold_compaction": 3500,
}


def checkpoint_catalog(root: Path) -> dict[str, dict[str, Any]]:
    """Only explicitly ALFWorld-trained, locally configured artifacts."""
    found = {}
    for path in sorted(root.glob("*/best.pt")):
        history_path = path.parent / "history.json"
        if not history_path.is_file():
            continue
        history = json.loads(history_path.read_text(encoding="utf-8"))
        meta = history.get("meta", {})
        if meta.get("env") == "alfworld":
            found[path.parent.name] = {"path": path, "meta": meta, "history": history}
    return found


def validate_identity(meta: dict[str, Any], model: str, tokenizer: str) -> None:
    if meta.get("env") != "alfworld":
        raise ValueError("checkpoint environment must be alfworld")
    if meta.get("llm") != f"openai-compatible:{model}":
        raise ValueError("served model differs from the checkpoint training model")
    if meta.get("tokenizer") != tokenizer:
        raise ValueError("tokenizer identity/revision differs from the training checkpoint")
    if not isinstance(meta.get("loop"), dict):
        raise ValueError("checkpoint lacks training loop configuration")


def validate_local_endpoint(config: LLMConfig) -> None:
    for url in config.urls:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or parsed.hostname not in (
            "127.0.0.1", "localhost", "::1",
        ):
            raise ValueError("live runs require a loopback Qwen endpoint; paid endpoints disabled")


def validate_profile(meta: dict[str, Any], profile: PricingProfile) -> None:
    snapshot = meta.get("profile_config")
    if snapshot is None:
        protocol = yaml.safe_load(
            (config_dir() / "live_training_profile.yaml").read_text(encoding="utf-8")
        )
        if meta.get("git_commit") not in protocol["training_commits"]:
            raise ValueError("training pricing snapshot unavailable for this checkpoint")
        snapshot = protocol["profile"]
        if meta.get("profile") != snapshot["name"]:
            raise ValueError("training pricing profile does not match the pinned protocol")
    if profile_from_mapping(snapshot).to_dict() != profile.to_dict():
        raise ValueError("configured pricing differs from the checkpoint training snapshot")


class JobStore:
    """One active job; bounded snapshots, no prompt persistence, no shared env."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._cancels: dict[str, threading.Event] = {}

    def start(
        self, execute: Callable[..., dict[str, Any]], *, initial: dict[str, Any] | None = None,
    ) -> str:
        with self._lock:
            if any(job["status"] == "running" for job in self._jobs.values()):
                raise RuntimeError("an episode is already running; stop it or wait")
            while len(self._jobs) >= 8:
                oldest = next(iter(self._jobs))
                self._jobs.pop(oldest)
                self._threads.pop(oldest, None)
                self._cancels.pop(oldest, None)
            key = uuid.uuid4().hex
            cancelled = threading.Event()
            self._cancels[key] = cancelled
            self._jobs[key] = {
                **(initial or {}),
                "id": key, "status": "running", "turns": [], "record": None,
                "error": None, "phase": "loading",
            }

            def publish(data: dict[str, Any]) -> None:
                # Shallow: published values are never mutated afterwards (turn lists are
                # passed as fresh copies), and deep-copying every turn on every publish and
                # poll made each poll cost grow with the episode.
                with self._lock:
                    self._jobs[key].update(data)

            def worker() -> None:
                try:
                    result = execute(publish, cancelled)
                    publish(result)
                    # Stop pressed during the last turn still leaves a full record.
                    stopped = cancelled.is_set() and result.get("phase") != "finished"
                    publish({"status": "cancelled" if stopped else "complete"})
                except Exception as exc:
                    LOG.exception("ALFWorld live episode %s failed", key)
                    publish({
                        "status": "error", "phase": "failed",
                        "error": f"{type(exc).__name__}: episode failed. "
                        "Check the model service, dataset and server log; no fallback was used.",
                    })

            thread = threading.Thread(target=worker, name=f"alfworld-{key[:8]}", daemon=True)
            self._threads[key] = thread
            thread.start()
            return key

    def get(self, key: str, since: int = 0) -> dict[str, Any]:
        """Job snapshot; ``since`` drops turns the client already has."""
        with self._lock:
            job = dict(self._jobs[key])
        since = max(0, min(since, len(job["turns"])))
        job["turns"] = job["turns"][since:]
        job["turns_from"] = since
        return job

    def cancel(self, key: str) -> None:
        with self._lock:
            self._cancels[key].set()

    def wait(self, key: str, timeout: float) -> None:
        self._threads[key].join(timeout)


def task_catalog() -> dict[str, str]:
    """Opaque IDs keep game filenames and simulator labels out of UI requests."""
    env = build_env("alfworld")
    return {f"valid-{i:04d}": task for i, task in enumerate(env.task_ids("valid"))}


_TASK_TYPES = {
    "pick_and_place_simple": "Pick and place",
    "look_at_obj_in_light": "Examine in light",
    "pick_clean_then_place_in_recep": "Clean and place",
    "pick_heat_then_place_in_recep": "Heat and place",
    "pick_cool_then_place_in_recep": "Cool and place",
    "pick_two_obj_and_place": "Pick two and place",
}


def task_type(task: str) -> str:
    """ALFWorld category from a game path. Only the category is exposed; the goal
    text shown in the UI already names it."""
    for part in task.split("/"):
        label = _TASK_TYPES.get(part.split("-", 1)[0])
        if label:
            return label
    return "Household task"


def run_episode(
    request: LiveRequest,
    artifact: dict[str, Any],
    task_id: str,
    config: LLMConfig,
    publish: Callable[[dict[str, Any]], None],
    cancelled: threading.Event,
) -> dict[str, Any]:
    from memory_rl.controller.policy import PPOMemoryPolicy, load_checkpoint

    started = time.monotonic()
    validate_local_endpoint(config)
    net, meta = load_checkpoint(artifact["path"])
    # Resolve and pin the original tokenizer revision, not a moving "main".
    identity = str(meta.get("tokenizer", ""))
    model, separator, revision = identity.removeprefix("hf:").rpartition("@")
    if not separator:
        raise ValueError("checkpoint lacks a pinned HF tokenizer")
    tokenizer = HFTokenizer(model, revision=revision, local_files_only=True)
    validate_identity(meta, config.model, tokenizer.name)
    if meta.get("variant") not in ("cache", "token"):
        raise ValueError("unsupported controller variant")
    from memory_rl.controller.compaction import mode_from_meta

    mode = mode_from_meta(meta)
    policy = PPOMemoryPolicy(
        net, name=f"ppo_{meta['variant']}" + ("_gate" if mode else ""), greedy=True,
        mode=mode,
    )
    profile = get_profile(meta["profile"])
    validate_profile(meta, profile)
    loop = LoopConfig(**meta["loop"])
    env = build_env("alfworld", max_steps=int(meta["env_max_steps"]))
    baseline: Any = None
    if request.mode in BASELINE_MODES:
        from memory_rl.baselines.rules import build_baseline

        baseline = build_baseline(request.mode, BASELINE_MODES[request.mode])
    try:
        # Index only validation before reset: never enumerate test data.
        if task_id not in env.task_ids("valid"):
            raise ValueError("task is not in ALFWorld valid_seen")
        episode = AgentEpisode(
            env, task_id, seed=request.seed,
            # Cancellation is checked between turns, so a stalled server must fail fast.
            llm=OpenAICompatibleBackend(
                replace(config, max_retries=0, timeout_s=min(config.timeout_s, 120.0))),
            meter=CacheAwareCostMeter(profile), tokenizer=tokenizer, profile=profile,
            config=loop, split="valid",
            compressor=getattr(baseline, "compressor", None),
        )
        policy.reset(episode.policy_seed)
        if baseline is not None:
            baseline.reset(episode.policy_seed)
        exploration_rng = random.Random(episode.policy_seed)
        state: ControllerState | None = episode.begin()
        assert state is not None
        fixed_tokens = episode.current_prompt().prefix_tokens
        publish({
            "phase": "running", "task": {"id": request.task_id, "instruction": episode.instruction},
            "initial_observation": "\n".join(item.text for item in state.items),
            "checkpoint": request.checkpoint, "model": config.model,
            "tokenizer": tokenizer.name, "profile": profile.name,
            "context_limit": loop.context_limit_tokens,
            "mode": request.mode, "seed": request.seed,
            "exploration_seed": episode.policy_seed,
            "exploration_threshold": EXPLORATION_FILL,
            "cost_note": "Simulated cache-weighted cost units; not USD or actual vLLM cache hits.",
        })
        turns: list[dict[str, Any]] = []
        while state is not None:
            if cancelled.is_set():
                return {"phase": "cancelled", "elapsed_s": time.monotonic() - started}
            controller_before = episode.controller_s
            p_edit = policy.edit_probability(state)
            if baseline is None:
                decision, audit = select_decision(
                    state, episode.decide(policy, state), mode=request.mode,
                    rng=exploration_rng,
                )
            else:
                # The controller's choice is kept for reference only; the rule acts.
                _, audit = select_decision(
                    state, policy.decide(state), mode="trained", rng=exploration_rng,
                )
                decision = episode.decide(baseline, state)
                audit.update({"decision_source": request.mode, "selection_reason": "baseline"})
            publish({"phase": "waiting_for_qwen", "next_turn": len(turns) + 1})
            usage_count = len(episode.provider_usage)
            truncated_before = episode.counters.truncated_replies
            latency_before = episode.latency_s
            state, trace = episode.advance(decision)
            turn = asdict(trace)
            turn.update(audit)
            turn.update({
                "memory_tokens": trace.prompt_tokens - fixed_tokens,
                "fixed_prompt_tokens": fixed_tokens,
                "total_prompt_tokens": trace.prompt_tokens,
                "p_edit": p_edit,
                "edit_threshold": policy.edit_threshold,
                "truncated": episode.counters.truncated_replies > truncated_before,
                "llm_latency_s": episode.latency_s - latency_before,
                "controller_latency_s": episode.controller_s - controller_before,
                "provider_usage": (
                    episode.provider_usage[-1]
                    if len(episode.provider_usage) > usage_count else None
                ),
            })
            turns.append(turn)
            publish({
                "phase": "running", "turns": list(turns),
                "elapsed_s": time.monotonic() - started,
            })
        record = episode.record(
            method=(
                policy.name if request.mode == "trained"
                else request.mode if baseline is not None
                else f"balanced_exploration_{meta['variant']}"
            ),
            variant="-" if baseline is not None else meta["variant"],
            knob=(
                str(BASELINE_MODES[request.mode]) if baseline is not None
                else request.checkpoint
            ),
            extra_config={
                "decision_mode": request.mode,
                "exploration_threshold": EXPLORATION_FILL,
                "exploration_seed": episode.policy_seed,
            },
        )
        # Avoid local absolute paths/task filenames in browser metadata.
        record["task_id"] = request.task_id
        record["decision_mode"] = request.mode
        record["exploration_seed"] = episode.policy_seed
        record["exploration_threshold"] = EXPLORATION_FILL
        return {
            "phase": "finished", "turns": list(turns), "record": record,
            "elapsed_s": time.monotonic() - started,
        }
    finally:
        close = getattr(env, "close", None)
        if close is not None:
            close()
