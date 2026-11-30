"""Train the PPO memory controller (plan.md §7 Phase 6).

    python -m memory_rl.controller.train --config configs/ppo.yaml --variant cache --seed 0
    python -m memory_rl.controller.train --smoke

Training uses TRAIN tasks only; checkpoint selection uses deterministic (argmax)
evaluation on VALID tasks, scored by the variant's own training objective. The
test split is never touched here.

The frozen LLM is selected with ``--llm``: ``mock`` (default, deterministic, no
network) or ``openai`` (any OpenAI-compatible ``/chat/completions`` endpoint,
configured through ``.env``; requires ``--allow-paid`` because a real endpoint can
spend money). The same backend is used for calibration and for every episode, so
``Z`` and the trajectory costs come from one consistent LLM.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from memory_rl.controller.env import ControllerEnv
from memory_rl.controller.features import SCHEMA_VERSION
from memory_rl.controller.policy import (
    ControllerNet,
    NetConfig,
    PPOMemoryPolicy,
    save_checkpoint,
)
from memory_rl.controller.ppo import PPOConfig, collect, update
from memory_rl.controller.reward import (
    CALIBRATION_TASKS,
    RewardConfig,
    calibrate_z,
    step_cost,
)
from memory_rl.controller.tracking import Tracker, push_run
from memory_rl.cost import CacheAwareCostMeter, get_profile
from memory_rl.envs.agent_loop import (
    AgentEpisode,
    build_env,
    build_llm,
    build_loop_config,
)
from memory_rl.evaluation.records import config_hash, git_commit
from memory_rl.memory import build_tokenizer


@dataclass(frozen=True, slots=True)
class TrainConfig:
    env: str = "toy"
    llm: str = "mock"  # "mock" | "openai" (any OpenAI-compatible endpoint via .env)
    profile: str = "anthropic-sonnet-5-5"
    variant: str = "cache"
    lam: float = 1.0
    seed: int = 0
    updates: int = 150
    validate_every: int = 10
    valid_tasks: int = 30
    calibration_tasks: int = CALIBRATION_TASKS
    tokenizer: str = "tiktoken:o200k_base"
    out: str = "checkpoints"
    keep_bias: float = 3.0
    no_edit_bias: float = 1.0
    tag: str = ""
    #: Independent episode workers (each owns its env). LLM calls are I/O bound,
    #: so this is the main throughput knob when serving the model locally.
    workers: int = 1
    #: Optional run tracking; empty disables W&B.
    wandb_project: str = ""
    wandb_entity: str = ""
    wandb_group: str = ""
    #: Optional controller-checkpoint upload; empty disables the Hub.
    hf_repo: str = ""
    hf_private: bool = True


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
) -> dict[str, float]:
    successes, returns, costs, edits = [], [], [], []
    for task_id in task_ids:
        episode: AgentEpisode = make_episode(task_id, 0)
        episode.run(policy)
        cost_variant = sum(step_cost(t, reward.variant) for t in episode.turns)
        real_cost = sum(float(t.cost["total_cost"]) for t in episode.turns if t.cost)
        successes.append(float(episode.success))
        task_term = float(episode.success) * reward.task_reward
        returns.append(task_term - reward.lam * cost_variant / reward.z)
        costs.append(real_cost)
        edits.append(episode.counters.edits)
    return {
        "success": float(np.mean(successes)),
        "objective": float(np.mean(returns)),
        "real_cost": float(np.mean(costs)),
        "edits": float(np.mean(edits)),
    }


def train(
    config: TrainConfig, ppo: PPOConfig, *, allow_paid: bool = False, log: Any = print
) -> Path:
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    generator = torch.Generator().manual_seed(config.seed)

    env = build_env(config.env)
    loop = build_loop_config(config.env)
    profile = get_profile(config.profile)
    tokenizer = build_tokenizer(config.tokenizer)
    llm = build_llm(config.llm, allow_paid=allow_paid)

    if config.workers < 1:
        raise SystemExit(f"--workers must be >= 1, got {config.workers}")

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

    calibration_ids = list(env.task_ids("train"))[: config.calibration_tasks]
    z = calibrate_z(
        env, llm=llm, tokenizer=tokenizer, profile=profile, variant=config.variant,
        task_ids=calibration_ids, loop_config=loop,
    )  # fmt: skip
    reward = RewardConfig(config.variant, z=z, lam=config.lam)

    def make_cenv(worker_env: Any) -> ControllerEnv:
        def make_episode(task_id: str, seed: int) -> AgentEpisode:
            return episode_for(worker_env, task_id, seed)

        return ControllerEnv(make_episode, reward)

    cenvs = [make_cenv(e) for e in envs]
    train_ids = list(env.task_ids("train"))
    valid_ids = list(env.task_ids("valid"))[: config.valid_tasks]

    net = ControllerNet(NetConfig(keep_bias=config.keep_bias, no_edit_bias=config.no_edit_bias))
    optimizer = torch.optim.Adam(net.parameters(), lr=ppo.lr)
    run_name = f"ppo_{config.variant}_lam{config.lam:g}_{config.profile}_s{config.seed}{config.tag}"
    out_dir = Path(config.out) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "variant": config.variant,
        "lam": config.lam,
        "z": z,
        "profile": config.profile,
        "seed": config.seed,
        "env": config.env,
        "llm": llm.name,
        "tokenizer": tokenizer.name,
        "tokenizer_version": getattr(tokenizer, "version", "unknown"),
        "workers": workers,
        "schema_version": SCHEMA_VERSION,
        "loop": loop.to_dict(),
        "ppo": ppo.to_dict(),
        "git_commit": git_commit(),
    }
    meta["config_hash"] = config_hash({**meta, "train": asdict(config)})
    history: list[dict[str, Any]] = []
    best = -float("inf")
    best_path = out_dir / "best.pt"

    def valid_episode(task_id: str, seed: int) -> AgentEpisode:
        return episode_for(env, task_id, seed, split="valid")

    tracker = Tracker(
        enabled=bool(config.wandb_project),
        project=config.wandb_project or "noesis",
        run_name=run_name,
        config={**meta, "train": asdict(config)},
        entity=config.wandb_entity or None,
        tags=[t for t in (config.env, config.llm, config.variant) if t],
        group=config.wandb_group or None,
    )

    started = time.time()
    try:
        for step in range(1, config.updates + 1):
            rollout = collect(
                cenvs,
                net,
                train_ids,
                rng=rng,
                generator=generator,
                episodes=ppo.episodes_per_update,
            )
            stats = update(net, optimizer, rollout, ppo, rng=rng)
            row: dict[str, Any] = {
                "update": step,
                "train_return": float(np.mean(rollout.episode_returns)),
                "train_success": float(np.mean(rollout.episode_success)),
                "train_edits": float(np.mean(rollout.episode_edits)),
                **stats,
                "elapsed_s": round(time.time() - started, 1),
            }
            if step % config.validate_every == 0 or step == config.updates:
                policy = PPOMemoryPolicy(net, name=run_name)
                val = evaluate_policy(policy, valid_episode, valid_ids, reward)
                row.update({f"valid_{k}": v for k, v in val.items()})
                if val["objective"] > best:
                    best = val["objective"]
                    save_checkpoint(best_path, net, {**meta, "update": step, "valid": val})
                log(json.dumps(row))
            tracker.log(row, step=step)
            history.append(row)
        save_checkpoint(out_dir / "last.pt", net, {**meta, "update": config.updates})
        (out_dir / "history.json").write_text(
            json.dumps({"meta": meta, "history": history}, indent=2)
        )
        tracker.summary(
            {
                "best_valid_objective": best,
                "final_train_success": history[-1]["train_success"] if history else None,
                "elapsed_s": round(time.time() - started, 1),
            }
        )
        if config.hf_repo:
            url = push_run(
                out_dir, repo_id=config.hf_repo, meta=meta, private=config.hf_private
            )
            log(f"uploaded controller checkpoint: {url}")
        return best_path
    finally:
        tracker.finish()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the PPO memory controller")
    parser.add_argument("--config")
    parser.add_argument("--env")
    parser.add_argument("--llm", choices=["mock", "openai"])
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--variant", choices=["cache", "token"])
    parser.add_argument("--lam", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--profile")
    parser.add_argument("--calibration-tasks", dest="calibration_tasks", type=int)
    parser.add_argument("--valid-tasks", dest="valid_tasks", type=int)
    parser.add_argument("--validate-every", dest="validate_every", type=int)
    parser.add_argument("--tokenizer")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--out")
    parser.add_argument("--keep-bias", dest="keep_bias", type=float)
    parser.add_argument("--tag")
    parser.add_argument("--wandb-project", dest="wandb_project")
    parser.add_argument("--wandb-entity", dest="wandb_entity")
    parser.add_argument("--wandb-group", dest="wandb_group")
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
        "calibration_tasks", "valid_tasks", "validate_every", "tokenizer", "workers",
        "out", "keep_bias", "tag", "wandb_project", "wandb_entity", "wandb_group",
        "hf_repo", "hf_private",
    )  # fmt: skip
    for key in cli_overrides:
        value = getattr(args, key)
        if value is not None:
            train_cfg[key] = value
    ppo_cfg = PPOConfig(**cfg.get("ppo", {}))
    if args.smoke:
        train_cfg.update(
            updates=2,
            validate_every=1,
            valid_tasks=2,
            calibration_tasks=2,
            workers=1,
            wandb_project="",
            hf_repo="",
        )
        ppo_cfg = PPOConfig(episodes_per_update=2, epochs=1, minibatch_size=16)
    torch.set_num_threads(1)
    path = train(TrainConfig(**train_cfg), ppo_cfg, allow_paid=args.allow_paid)
    print(f"best checkpoint: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
