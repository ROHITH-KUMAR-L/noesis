"""Train the PPO memory controller (plan.md §7 Phase 6).

    python -m memory_rl.controller.train --config configs/ppo_alfworld.yaml --allow-paid

Training uses TRAIN tasks only; checkpoint selection uses deterministic (argmax)
evaluation on VALID tasks, scored by the variant's own training objective. The
test split is never touched here.

The frozen LLM uses an OpenAI-compatible ``/chat/completions`` endpoint,
configured through ``.env``; it requires ``--allow-paid`` because a real endpoint can
spend money. The same backend is used for calibration and for every episode, so
``Z`` and the trajectory costs come from one consistent LLM.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from memory_rl.baselines.rules import CompactionMode
from memory_rl.controller.batches import run_episodes
from memory_rl.controller.env import ControllerEnv
from memory_rl.controller.features import MAX_ITEMS, SCHEMA_VERSION
from memory_rl.controller.persistence import run_lock, save_json, save_torch
from memory_rl.controller.policy import (
    ControllerNet,
    NetConfig,
    PPOMemoryPolicy,
    save_checkpoint,
)
from memory_rl.controller.ppo import PPOConfig, collect, update
from memory_rl.controller.progress import Progress, print_progress
from memory_rl.controller.reward import (
    CALIBRATION_TASKS,
    RewardConfig,
    step_cost,
)
from memory_rl.controller.tracking import push_run, write_run_table
from memory_rl.controller.warm_start import clone_gate
from memory_rl.cost import CacheAwareCostMeter, get_profile
from memory_rl.envs.agent_loop import (
    AgentEpisode,
    build_env,
    build_llm,
    build_loop_config,
)
from memory_rl.envs.base import TerminalReason
from memory_rl.envs.policy_api import AlwaysKeepPolicy
from memory_rl.evaluation.records import config_hash, git_commit
from memory_rl.memory import build_tokenizer


@dataclass(frozen=True, slots=True)
class TrainConfig:
    env: str = "alfworld"
    llm: str = "openai"
    profile: str = "local-vllm-illustrative"
    variant: str = "cache"
    lam: float = 1.0
    seed: int = 0
    updates: int = 150
    validate_every: int = 10
    valid_tasks: int = 30
    #: Offset into the validation split for checkpoint selection; keeps the
    #: selection sample disjoint from the evaluation's reporting tasks.
    valid_start: int = 0
    calibration_tasks: int = CALIBRATION_TASKS
    tokenizer: str = "hf:Qwen/Qwen2.5-14B-Instruct-AWQ"
    out: str = "checkpoints"
    keep_bias: float = 3.0
    no_edit_bias: float = 1.0
    #: Per-call context budget in tokens; 0 keeps the env config's value.
    context_limit: int = 0
    #: Extra terminal penalty when an episode ends in context overflow.
    overflow_penalty: float = 0.0
    #: Gate-only compaction mode (``controller.compaction``): EDIT applies one fixed
    #: compaction down to this many tokens. 0 keeps the per-item controller.
    compaction_target: int = 0
    #: Smallest token saving for which EDIT is allowed in compaction mode.
    compaction_min_gain: int = 1000
    #: Behaviour-clone the gate from a fixed trigger (compaction mode only); 0 disables.
    warm_start_trigger: int = 0
    warm_start_episodes: int = 48
    warm_start_epochs: int = 200
    tag: str = ""
    #: Consecutive validations without objective improvement before stopping.
    #: Zero disables early stopping; the run always executes every update.
    patience: int = 0
    #: Independent episode workers (each owns its env). LLM calls are I/O bound,
    #: so this is the main throughput knob when serving the model locally.
    workers: int = 1
    #: Public controller-artifact repository; empty disables the Hub upload.
    hf_repo: str = ""
    hf_private: bool = False
    resume: bool = False
    device: str = "cpu"


def _load(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"{path} must be a YAML mapping")
    return data


def evaluate_policy(
    policy: PPOMemoryPolicy,
    make_episode: Any,
    task_ids: Sequence[str],
    reward: RewardConfig,
    *,
    episode_factories: Sequence[Any] | None = None,
    progress: Any = None,
) -> dict[str, float]:
    successes, returns, costs, edits = [], [], [], []
    overflows, noop_edits = [], []
    episodes = run_episodes(
        episode_factories or [make_episode], task_ids,
        lambda: PPOMemoryPolicy(
            policy.net, name=policy.name, greedy=policy.greedy,
            edit_threshold=policy.edit_threshold, mode=policy.mode,
        ),
        progress,
    )
    for episode in episodes:
        cost_variant = sum(step_cost(t, reward.variant) for t in episode.turns)
        real_cost = sum(float(t.cost["total_cost"]) for t in episode.turns if t.cost)
        successes.append(float(episode.success))
        task_term = float(episode.success) * reward.task_reward
        overflow_term = (
            -reward.overflow_penalty
            if episode.terminal_reason == TerminalReason.CONTEXT_OVERFLOW
            else 0.0
        )
        returns.append(task_term - reward.lam * cost_variant / reward.z + overflow_term)
        costs.append(real_cost)
        edits.append(episode.counters.edits)
        overflows.append(float(episode.terminal_reason == TerminalReason.CONTEXT_OVERFLOW))
        # Diagnostic: the gate chose EDIT but every item decoded to KEEP.
        noop_edits.append(
            float(episode.counters.edits > 0 and episode.counters.tokens_removed == 0)
        )
    return {
        "success": float(np.mean(successes)),
        "objective": float(np.mean(returns)),
        "real_cost": float(np.mean(costs)),
        "edits": float(np.mean(edits)),
        "overflow_rate": float(np.mean(overflows)),
        "noop_edit_episodes": float(np.mean(noop_edits)),
    }


def train(
    config: TrainConfig, ppo: PPOConfig, *, allow_paid: bool = False, log: Any = print_progress
) -> Path:
    # These checks must precede expensive env/model creation and all LLM calls.
    for field in ("updates", "validate_every", "valid_tasks", "calibration_tasks", "workers"):
        value = getattr(config, field)
        if type(value) is not int or value < 1:
            raise ValueError(f"{field} must be a positive integer")
    if type(config.patience) is not int or config.patience < 0:
        raise ValueError("patience must be a nonnegative integer")
    for field in ("lam", "keep_bias", "no_edit_bias"):
        if not np.isfinite(getattr(config, field)):
            raise ValueError(f"{field} must be finite")
        if abs(getattr(config, field)) > float(np.finfo(np.float32).max):
            raise ValueError(f"{field} must be representable as finite float32")
    if config.lam < 0:
        raise ValueError("lam must be nonnegative")
    if type(config.valid_start) is not int or config.valid_start < 0:
        raise ValueError("valid_start must be a nonnegative integer")
    if type(config.context_limit) is not int or config.context_limit < 0:
        raise ValueError("context_limit must be a nonnegative integer")
    if not (math.isfinite(config.overflow_penalty) and config.overflow_penalty >= 0):
        raise ValueError("overflow_penalty must be finite and nonnegative")
    for field in ("compaction_target", "warm_start_trigger"):
        if type(getattr(config, field)) is not int or getattr(config, field) < 0:
            raise ValueError(f"{field} must be a nonnegative integer")
    for field in ("compaction_min_gain", "warm_start_episodes", "warm_start_epochs"):
        if type(getattr(config, field)) is not int or getattr(config, field) < 1:
            raise ValueError(f"{field} must be a positive integer")
    if config.warm_start_trigger and not config.compaction_target:
        raise ValueError("warm_start_trigger needs compaction mode (compaction_target > 0)")
    if config.variant not in ("cache", "token"):
        raise ValueError("variant must be cache or token")
    if config.device not in ("cpu", "cuda", "auto"):
        raise ValueError("device must be cpu, cuda or auto")
    ppo.validate()
    if config.llm == "openai" and not allow_paid:
        raise SystemExit("real LLM training requires --allow-paid")
    run_name = f"ppo_{config.variant}_lam{config.lam:g}_{config.profile}_s{config.seed}{config.tag}"
    out_dir = Path(config.out) / run_name
    with run_lock(out_dir):
        with Progress(out_dir, log) as progress:
            try:
                return _train(config, ppo, out_dir, progress, allow_paid=allow_paid)
            except BaseException as exc:
                # Avoid writing exception text, which can contain endpoint credentials.
                progress.emit("failed", error_type=type(exc).__name__,
                              recovery_available=(out_dir / "recovery.pt").is_file())
                raise


def _train(
    config: TrainConfig, ppo: PPOConfig, out_dir: Path, progress: Progress, *,
    allow_paid: bool,
) -> Path:
    recovery_path = out_dir / "recovery.pt"
    previous: dict[str, Any] | None = None
    if recovery_path.exists():
        if not config.resume:
            raise ValueError(f"{out_dir} exists; use --resume to preserve completed updates")
        previous = torch.load(recovery_path, map_location="cpu", weights_only=False)
        if previous.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("recovery schema mismatch; start a new run directory")
    elif any((out_dir / name).exists() for name in ("last.pt", "best.pt", "history.json")):
        raise ValueError("run has artifacts but no recovery checkpoint; use a new directory")

    device = torch.device(
        "cuda" if config.device == "auto" and torch.cuda.is_available()
        else "cpu" if config.device == "auto" else config.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA device requested but unavailable")
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    generator = torch.Generator(device=device).manual_seed(config.seed)

    env = build_env(config.env)
    loop = build_loop_config(
        config.env,
        **({"context_limit_tokens": config.context_limit} if config.context_limit else {}),
    )
    if 1 + 2 * env.max_steps > MAX_ITEMS:
        raise ValueError(
            f"max_steps={env.max_steps} can require {1 + 2 * env.max_steps} items; "
            f"controller capacity is {MAX_ITEMS}; unsupported episode configuration"
        )
    profile = get_profile(config.profile)
    tokenizer = build_tokenizer(config.tokenizer)
    llm = build_llm(config.llm, allow_paid=allow_paid)

    def episode_for(
        worker_env: Any, task_id: str, seed: int, split: str = "train"
    ) -> AgentEpisode:
        return AgentEpisode(
            worker_env, task_id, seed=seed, llm=llm, meter=CacheAwareCostMeter(profile),
            tokenizer=tokenizer, profile=profile, config=loop, split=split,
        )  # fmt: skip

    # Each worker owns one env: ALFWorld keeps a live TextWorld game per env and
    # would corrupt it if two episodes shared one. envs[0] also validates.
    workers = max(1, int(config.workers))
    envs = [env] + [build_env(config.env) for _ in range(workers - 1)]

    train_ids = list(env.task_ids("train"))
    valid_ids = list(env.task_ids("valid"))[
        config.valid_start : config.valid_start + config.valid_tasks
    ]
    if not train_ids or not valid_ids:
        raise ValueError("training and validation task lists must be nonempty")

    # Only inference-available content enters this identity. Paths and Hub
    # credentials do not. Changing model, prompt, reward or PPO settings refuses resume.
    signature = config_hash({
        # `patience` only decides when to stop; it does not change any optimizer
        # step, so it stays out of the identity and older recoveries still resume.
        "train": {k: v for k, v in asdict(config).items()
                  if k not in ("out", "resume", "workers", "hf_repo", "hf_private",
                               "patience", "device")},
        "ppo": ppo.to_dict(), "loop": loop.to_dict(), "profile": profile.to_dict(),
        "tokenizer": tokenizer.name, "llm": llm.name, "device": str(device),
        "system": env.system_prompt(), "few_shot": env.few_shot(),
        "schema": SCHEMA_VERSION,
        "env_max_steps": env.max_steps,
        "train_tasks": config_hash({"ids": train_ids}),
        "valid_tasks": config_hash({"ids": valid_ids}),
        "env_config": (
            config_hash({"content": Path(env.config_path).read_text()})
            if hasattr(env, "config_path") else None
        ),
        "task_types": getattr(env, "task_types", None),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    })
    if previous and previous["signature"] != signature:
        raise ValueError("resume configuration/model/tokenizer/prompt mismatch; use a new run")

    def factories(split: str) -> list[Any]:
        def bind(worker_env: Any) -> Any:
            return lambda task_id, seed: episode_for(worker_env, task_id, seed, split)
        return [bind(worker_env) for worker_env in envs]

    if previous:
        z = previous["meta"]["z"]
        progress.emit("resume", update=previous["update"],
                      pending_validation=previous["pending_validation"], device=str(device))
    else:
        calibration_ids = train_ids[:config.calibration_tasks]
        progress.emit("calibration", episodes=len(calibration_ids), workers=workers)
        episodes = run_episodes(
            factories("train"), calibration_ids, AlwaysKeepPolicy,
            lambda **values: progress.emit("calibration", **values),
        )
        for episode in episodes:
            if not episode.turns or episode.terminal_reason == TerminalReason.FATAL_ERROR:
                raise ValueError(
                    f"calibration episode {episode.task_id!r} aborted "
                    f"({episode.terminal_reason})"
                )
        z = float(np.mean([
            sum(step_cost(turn, config.variant) for turn in episode.turns)
            for episode in episodes
        ]))
        if not (math.isfinite(z) and z > 0):
            raise ValueError(f"calibration produced non-positive Z={z!r}")
    reward = RewardConfig(
        config.variant, z=z, lam=config.lam, overflow_penalty=config.overflow_penalty
    )

    mode = (
        CompactionMode(config.compaction_target, config.compaction_min_gain, backstop=True)
        if config.compaction_target else None
    )

    def make_cenv(worker_env: Any) -> ControllerEnv:
        def make_episode(task_id: str, seed: int) -> AgentEpisode:
            return episode_for(worker_env, task_id, seed)

        return ControllerEnv(make_episode, reward, mode)

    cenvs = [make_cenv(e) for e in envs]
    net = ControllerNet(NetConfig(
        keep_bias=config.keep_bias, no_edit_bias=config.no_edit_bias,
    )).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=ppo.lr)
    run_name = out_dir.name
    meta: dict[str, Any] = {
        "variant": config.variant,
        "lam": config.lam,
        "z": z,
        "context_limit_tokens": loop.context_limit_tokens,
        "overflow_penalty": config.overflow_penalty,
        "compaction": mode.to_dict() if mode else None,
        "warm_start": (
            {"trigger": config.warm_start_trigger, "episodes": config.warm_start_episodes,
             "epochs": config.warm_start_epochs}
            if config.warm_start_trigger else None
        ),
        "profile": config.profile,
        "profile_config": profile.to_dict(),
        "seed": config.seed,
        "env": config.env,
        "llm": llm.name,
        "tokenizer": tokenizer.name,
        "tokenizer_version": getattr(tokenizer, "version", "unknown"),
        "workers": workers,
        "device": str(device),
        "patience": config.patience,
        "validate_every": config.validate_every,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "max_items": MAX_ITEMS,
        "env_max_steps": env.max_steps,
        "train_task_count": len(train_ids),
        "valid_task_count": len(valid_ids),
        "schema_version": SCHEMA_VERSION,
        "loop": loop.to_dict(),
        "ppo": ppo.to_dict(),
        "git_commit": git_commit(),
    }
    meta["config_hash"] = config_hash({**meta, "train": asdict(config)})
    history: list[dict[str, Any]] = []
    best = -float("inf")
    best_path = out_dir / "best.pt"

    completed = 0
    pending = False
    stale = 0
    stopped = False
    elapsed_before = 0.0
    if previous:
        net.load_state_dict(previous["network"])
        optimizer.load_state_dict(previous["optimizer"])
        rng.bit_generator.state = previous["numpy_rng"]
        generator.set_state(previous["generator_rng"])
        torch.set_rng_state(previous["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(previous["cuda_rng"])
        if not all(torch.isfinite(parameter).all() for parameter in net.parameters()):
            raise ValueError("recovery contains non-finite network weights")
        meta = previous["meta"]
        history = previous["history"]
        best = previous["best"]
        completed = previous["update"]
        pending = previous["pending_validation"]
        # Older recoveries predate early stopping and resume with it disabled
        # until the next validation decides otherwise.
        stale = int(previous.get("stale", 0))
        stopped = bool(previous.get("stopped", False))
        elapsed_before = previous["elapsed_s"]
    started = time.monotonic()

    def persist() -> None:
        # Authoritative recovery snapshot first. If a subsequent derived export
        # fails, --resume reconstructs it without repeating this optimizer update.
        save_torch(recovery_path, {
            "schema_version": SCHEMA_VERSION, "signature": signature,
            "network": net.state_dict(), "optimizer": optimizer.state_dict(),
            "numpy_rng": rng.bit_generator.state, "generator_rng": generator.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "meta": meta, "history": history, "best": best, "update": completed,
            "pending_validation": pending, "stale": stale, "stopped": stopped,
            "elapsed_s": elapsed_before + time.monotonic() - started,
        })
        save_checkpoint(out_dir / "last.pt", net, {**meta, "update": completed})
        save_json(out_dir / "history.json", {"meta": meta, "history": history})
        write_run_table(history, out_dir)
        progress.emit("checkpoint", update=completed, pending_validation=pending,
                      file="recovery.pt")

    def validate() -> None:
        nonlocal best, pending, stale, stopped
        net.eval()
        progress.emit("validation", update=completed, episodes=len(valid_ids))
        val = evaluate_policy(
            PPOMemoryPolicy(net, name=run_name, mode=mode), factories("valid")[0], valid_ids,
            reward,
            episode_factories=factories("valid"),
            progress=lambda **values: progress.emit("validation", update=completed, **values),
        )
        history[-1].update({f"valid_{k}": v for k, v in val.items()})
        if val["objective"] > best:
            best = val["objective"]
            stale = 0
            save_checkpoint(best_path, net, {**meta, "update": completed, "valid": val})
        else:
            stale += 1
        history[-1]["stale_validations"] = stale
        if config.patience and stale >= config.patience and completed < config.updates:
            stopped = True
            history[-1]["early_stop"] = True
            progress.emit(
                "early_stop", update=completed, patience=config.patience,
                stale_validations=stale,
            )
        pending = False
        history[-1]["elapsed_s"] = elapsed_before + time.monotonic() - started
        persist()

    if not previous and config.warm_start_trigger:
        trigger = config.warm_start_trigger
        progress.emit("warm_start", trigger=trigger, episodes=config.warm_start_episodes)
        teacher = collect(
            cenvs, net, train_ids, rng=rng, generator=generator,
            episodes=config.warm_start_episodes,
            teacher=lambda state: int(state.prompt_tokens > trigger),
            progress=lambda **values: progress.emit("warm_start", **values),
        )
        stats = clone_gate(net, teacher, epochs=config.warm_start_epochs)
        history.append({
            "update": 0,
            "teacher_return": float(np.mean(teacher.episode_returns)),
            "teacher_success": float(np.mean(teacher.episode_success)),
            "teacher_edits": float(np.mean(teacher.episode_edits)),
            **stats,
            "elapsed_s": time.monotonic() - started,
        })
        pending = True  # the cloned gate (update 0) is a checkpoint candidate
    # Save the calibrated initial state as well, allowing a failed first rollout
    # to resume without paying for calibration again.
    persist()
    if pending:
        validate()
    # A saved early stop is final: resuming only retries uploads/exports instead
    # of spending more GPU time on a flat validation curve.
    steps = () if stopped else range(completed + 1, config.updates + 1)
    for step in steps:
        update_started = time.monotonic()
        progress.emit("rollout", update=step, updates=config.updates,
                      episodes=ppo.episodes_per_update, device=str(device))
        rollout = collect(
            cenvs,
            net,
            train_ids,
            rng=rng,
            generator=generator,
            episodes=ppo.episodes_per_update,
            progress=lambda step=step, **values: progress.emit("rollout", update=step, **values),
        )
        progress.emit("optimization", update=step, transitions=len(rollout))
        stats = update(net, optimizer, rollout, ppo, rng=rng)
        row: dict[str, Any] = {
            "update": step,
            "train_return": float(np.mean(rollout.episode_returns)),
            "train_success": float(np.mean(rollout.episode_success)),
            "train_edits": float(np.mean(rollout.episode_edits)),
            **stats,
            "elapsed_s": elapsed_before + time.monotonic() - started,
            "update_s": time.monotonic() - update_started,
        }
        history.append(row)
        completed = step
        pending = step % config.validate_every == 0 or step == config.updates
        persist()
        if pending:
            validate()
        if stopped:
            break
    if config.hf_repo:
        progress.emit("upload", repo=config.hf_repo)
        url = push_run(out_dir, repo_id=config.hf_repo, meta=meta, private=config.hf_private)
        progress.emit("upload", url=url)
    progress.emit("complete", update=completed, checkpoint=str(best_path),
                  early_stop=stopped)
    return best_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the PPO memory controller")
    parser.add_argument("--config")
    parser.add_argument("--env")
    parser.add_argument("--llm", choices=["openai"])
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--variant", choices=["cache", "token"])
    parser.add_argument("--lam", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--profile")
    parser.add_argument("--calibration-tasks", dest="calibration_tasks", type=int)
    parser.add_argument("--valid-tasks", dest="valid_tasks", type=int)
    parser.add_argument("--valid-start", dest="valid_start", type=int)
    parser.add_argument("--validate-every", dest="validate_every", type=int)
    parser.add_argument(
        "--patience", type=int,
        help="stop after N validations without objective improvement (0 disables)",
    )
    parser.add_argument("--tokenizer")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--out")
    parser.add_argument("--keep-bias", dest="keep_bias", type=float)
    parser.add_argument("--no-edit-bias", dest="no_edit_bias", type=float)
    parser.add_argument(
        "--context-limit", dest="context_limit", type=int,
        help="per-call context budget in tokens (default: env config)",
    )
    parser.add_argument(
        "--overflow-penalty", dest="overflow_penalty", type=float,
        help="terminal penalty for context overflow (default 0)",
    )
    parser.add_argument(
        "--compaction-target", dest="compaction_target", type=int,
        help="gate-only mode: EDIT compacts down to this many tokens (0: per-item actions)",
    )
    parser.add_argument("--compaction-min-gain", dest="compaction_min_gain", type=int)
    parser.add_argument(
        "--warm-start-trigger", dest="warm_start_trigger", type=int,
        help="clone the gate from a fixed trigger before PPO (compaction mode; 0 disables)",
    )
    parser.add_argument("--warm-start-episodes", dest="warm_start_episodes", type=int)
    parser.add_argument("--warm-start-epochs", dest="warm_start_epochs", type=int)
    parser.add_argument("--lr", type=float, help="override the PPO learning rate")
    parser.add_argument("--tag")
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--hf-repo", dest="hf_repo", help="controller checkpoint repo id")
    parser.add_argument(
        "--hf-public",
        dest="hf_private",
        action="store_false",
        default=None,
        help="upload publicly",
    )
    parser.add_argument("--smoke", action="store_true", help="2 tiny updates for CI")
    args = parser.parse_args(argv)
    cfg = _load(args.config)
    train_cfg = {k: v for k, v in cfg.items() if k in TrainConfig.__dataclass_fields__}
    cli_overrides = (
        "env", "llm", "variant", "lam", "seed", "updates", "profile",
        "calibration_tasks", "valid_tasks", "valid_start", "validate_every", "patience",
        "tokenizer",
        "workers", "out", "keep_bias", "no_edit_bias", "context_limit", "overflow_penalty",
        "compaction_target", "compaction_min_gain", "warm_start_trigger",
        "warm_start_episodes", "warm_start_epochs", "tag",
        "hf_repo", "hf_private", "resume", "device",
    )  # fmt: skip
    for key in cli_overrides:
        value = getattr(args, key)
        if value is not None:
            train_cfg[key] = value
    ppo_cfg = PPOConfig(**cfg.get("ppo", {}))
    if args.lr is not None:
        ppo_cfg = dataclasses.replace(ppo_cfg, lr=args.lr)
    if args.smoke:
        train_cfg.update(
            updates=2,
            validate_every=1,
            valid_tasks=2,
            calibration_tasks=2,
            workers=1,
            patience=0,
            hf_repo="",
        )
        ppo_cfg = PPOConfig(episodes_per_update=2, epochs=1, minibatch_size=16)
    torch.set_num_threads(1)
    path = train(TrainConfig(**train_cfg), ppo_cfg, allow_paid=args.allow_paid)
    print(f"best checkpoint: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
