"""Common evaluation runner (plan.md §7 Phases 5 and 8).

    python -m memory_rl.evaluation.run_eval --config configs/baselines.yaml --overwrite
    python -m memory_rl.evaluation.run_eval --method obs_masking --knob 1 --split valid

Every method runs through the same harness: same tasks, LLM, prompt layout,
tokenizer, cost model and pricing profile. Writes ``records.jsonl`` and
``summary.json`` to the output directory and refuses to overwrite without
``--overwrite``. Tune on ``valid``; touch ``test`` once.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from memory_rl.baselines import BASELINES, build_baseline
from memory_rl.controller.tracking import render_final_plots, write_run_table
from memory_rl.cost import CacheAwareCostMeter, PricingProfile, get_profile
from memory_rl.envs.agent_loop import (
    AgentEpisode,
    LoopConfig,
    build_env,
    build_llm,
    build_loop_config,
)
from memory_rl.envs.base import AgentEnv
from memory_rl.envs.policy_api import MemoryPolicy
from memory_rl.evaluation.metrics import aggregate, format_table
from memory_rl.evaluation.records import git_commit, write_jsonl
from memory_rl.llm.backend import LLMBackend
from memory_rl.memory import Compressor, EncodingTokenizer, build_tokenizer

DEFAULT_TOKENIZER = "tiktoken:o200k_base"


def run_policy_on_tasks(
    make_policy: Callable[[], MemoryPolicy],
    *,
    method: str,
    knob: Any,
    env: AgentEnv,
    task_ids: Sequence[str],
    seeds: Sequence[int],
    split: str,
    profile: PricingProfile,
    llm: LLMBackend,
    tokenizer: EncodingTokenizer,
    loop_config: LoopConfig | None = None,
    variant: str = "-",
    keep_episodes: bool = False,
    workers: int = 1,
    env_factory: Callable[[], AgentEnv] | None = None,
    envs: Sequence[AgentEnv] | None = None,
) -> tuple[list[dict[str, Any]], list[AgentEpisode]]:
    """Run one method over (seed, task) pairs; one env per thread when possible.

    LLM calls dominate, so independent episodes run concurrently. The plan is
    fixed up front, so ``records`` order and contents match a sequential run.
    """
    plan = [(seed, task_id) for seed in seeds for task_id in task_ids]
    workers = max(1, int(workers))
    if envs is not None:
        pool = list(envs)[: max(1, min(len(envs), len(plan)))]
    elif workers == 1 or env_factory is None:
        pool = [env]
    else:
        pool = [env] + [env_factory() for _ in range(min(workers, len(plan)) - 1)]

    def run_bucket(worker: int) -> list[tuple[int, dict[str, Any], AgentEpisode]]:
        out: list[tuple[int, dict[str, Any], AgentEpisode]] = []
        worker_env = pool[worker]
        for index in range(worker, len(plan), len(pool)):
            seed, task_id = plan[index]
            policy = make_policy()
            compressor: Compressor | None = getattr(policy, "compressor", None)
            episode = AgentEpisode(
                worker_env, task_id, seed=seed, llm=llm, meter=CacheAwareCostMeter(profile),
                tokenizer=tokenizer, profile=profile, compressor=compressor,
                config=loop_config, split=split,
            )  # fmt: skip
            episode.run(policy)
            record = episode.record(method=method, variant=variant, knob=str(knob))
            print(
                f"[episode {index + 1}/{len(plan)}] {method} "
                f"success={episode.success} turns={len(episode.turns)} "
                f"terminal={episode.terminal_reason}",
                flush=True,
            )
            out.append((index, record, episode))
        return out

    if len(pool) == 1 or len(plan) == 1:
        results = run_bucket(0)
    else:
        with ThreadPoolExecutor(max_workers=len(pool)) as executor:
            buckets = list(executor.map(run_bucket, range(len(pool))))
        results = [item for bucket in buckets for item in bucket]

    results.sort(key=lambda item: item[0])
    records = [record for _, record, _ in results]
    episodes = [episode for _, _, episode in results] if keep_episodes else []
    return records, episodes


def _load_config(path: str | None) -> dict[str, Any]:
    if path is None:
        return {}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"{path} must be a YAML mapping")
    return data


def _parse_knob(text: str) -> Any:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"knob must be a number or JSON list: {text!r}") from exc
    if isinstance(value, list) and all(isinstance(v, (int, float)) for v in value):
        return tuple(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    raise argparse.ArgumentTypeError(f"knob must be a number or JSON list: {text!r}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate memory policies on the agent harness")
    parser.add_argument("--config")
    parser.add_argument("--method", help="single method (overrides config methods)")
    parser.add_argument(
        "--knob", type=_parse_knob,
        help="one knob: a number, or a JSON list for tuple knobs such as [3000, 1500]",
    )
    parser.add_argument("--checkpoint", help="PPO checkpoint for --method ppo")
    parser.add_argument(
        "--edit-threshold", dest="edit_threshold", type=float, default=0.5,
        help="greedy gate threshold: edit when p(EDIT) >= this value (default 0.5)",
    )
    parser.add_argument("--env")
    parser.add_argument("--llm", choices=["openai"])
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--split", choices=["train", "valid", "test"])
    parser.add_argument("--profiles", nargs="+")
    parser.add_argument("--tasks", type=int, help="first N tasks of the split")
    parser.add_argument(
        "--task-start", type=int, default=0,
        help="skip this many tasks first (e.g. tune on tasks 16-30 with --task-start 15)",
    )
    parser.add_argument(
        "--context-limit", type=int, help="override the loop's context budget (prompt tokens)",
    )
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--workers", type=int, help="concurrent episodes (one env each)")
    parser.add_argument("--out")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="2 tasks, 1 seed, one profile")
    args = parser.parse_args(argv)

    cfg = _load_config(args.config)
    split = args.split or cfg.get("split", "valid")
    if split == "test" and args.split != "test":
        # The test split is touched once (plan.md §8); a config default (even one
        # with confirm_test) must not select it silently.
        raise SystemExit("the config selects the TEST split; pass --split test explicitly "
                         "or --split valid")
    if split == "test":
        print("note: running on the TEST split; this should happen once (plan.md §8)")
    env_name = args.env or cfg.get("env", "alfworld")
    llm_name = args.llm or cfg.get("llm", "openai")
    env = build_env(env_name, **cfg.get("env_overrides", {}))
    llm = build_llm(llm_name, allow_paid=args.allow_paid)
    profiles = args.profiles or cfg.get("profiles", ["anthropic-sonnet-5-5"])
    n_tasks = args.tasks or cfg.get("tasks", 60)
    seeds = args.seeds or cfg.get("seeds", [0, 1, 2])
    loop_overrides = dict(cfg.get("loop", {}))
    if args.context_limit:
        loop_overrides["context_limit_tokens"] = args.context_limit
    loop_config = build_loop_config(env_name, **loop_overrides)
    workers = max(1, int(args.workers or cfg.get("workers", 1)))
    if args.smoke:
        n_tasks, seeds, profiles = 2, [0], profiles[:1]
        workers = 1
    start = max(0, int(args.task_start))
    task_ids = list(env.task_ids(split))[start:start + n_tasks]

    if args.method:
        grid = {args.method: [args.knob] if args.knob is not None else None}
    else:
        grid = cfg.get("methods") or {m: None for m in BASELINES}
    tokenizer_spec = cfg.get("tokenizer", DEFAULT_TOKENIZER)
    if env_name == "alfworld" and llm_name == "openai":
        served_model = os.environ.get("NOESIS_LLM_MODEL")
        if served_model:
            tokenizer_spec = f"hf:{served_model}"
    tokenizer = build_tokenizer(tokenizer_spec)

    out_dir = Path(args.out or cfg.get("out", f"results/eval_{split}"))
    records_path = out_dir / "records.jsonl"
    if records_path.exists() and not args.overwrite:
        raise SystemExit(f"{records_path} exists; pass --overwrite to replace it")

    env_pool = [env] + [
        build_env(env_name, **cfg.get("env_overrides", {}))
        for _ in range(min(workers, max(1, len(seeds) * len(task_ids))) - 1)
    ]

    started = time.time()
    all_records: list[dict[str, Any]] = []
    for profile_name in profiles:
        profile = get_profile(profile_name)
        for method, knobs in grid.items():
            checkpoint = args.checkpoint or cfg.get("checkpoint")
            make, knob_list = _policy_factory(
                method, knobs, checkpoint, args.edit_threshold
            )
            for knob in knob_list:
                records, _ = run_policy_on_tasks(
                    functools.partial(make, knob),
                    method=method, knob=knob if knob is not None else "-",
                    env=env, task_ids=task_ids, seeds=seeds, split=split, profile=profile,
                    llm=llm, tokenizer=tokenizer, loop_config=loop_config,
                    variant=_variant(method),
                    workers=workers,
                    envs=env_pool,
                )  # fmt: skip
                all_records.extend(records)
                print(f"done {profile_name} {method} knob={knob} ({len(records)} episodes)")

    write_jsonl(records_path, all_records, overwrite=args.overwrite)
    write_run_table(all_records, out_dir)
    rows = aggregate(all_records)
    summary = {
        "split": split,
        "profiles": profiles,
        "tasks": n_tasks,
        "task_start": start,
        "context_limit_tokens": loop_config.context_limit_tokens,
        "seeds": seeds,
        "workers": workers,
        "llm": llm.name,
        "tokenizer": tokenizer.name,
        "git_commit": git_commit(),
        "elapsed_s": round(time.time() - started, 1),
        "note": (
            "measured on the configured env/LLM; see env/llm/tokenizer fields"
        ),
        "rows": rows,
        "cost_interpretation": {
            name: (
                "illustrative simulated cost units; not measured USD or actual vLLM cache hits"
                if get_profile(name).illustrative
                else "provider-profile counterfactual cost; not a measured invoice"
            )
            for name in profiles
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    if split == "test":
        render_final_plots(out_dir / "summary.json", out_dir / "plots")
    if any(get_profile(name).illustrative for name in profiles):
        print(
            "COST WARNING: the legacy '$' table header below is NOT a measured dollar bill. "
            "local-vllm-illustrative uses simulated normalized cache weights.",
            flush=True,
        )
    print(format_table(rows))
    print(f"wrote {records_path} and {out_dir / 'summary.json'}")
    return 0


def _variant(method: str) -> str:
    if method.startswith("ppo"):
        return method.split("_", 1)[1] if "_" in method else "cache"
    return "-"


def _policy_factory(
    method: str, knobs: Sequence[Any] | None, checkpoint: str | None,
    edit_threshold: float = 0.5,
) -> tuple[Callable[[Any], MemoryPolicy], list[Any]]:
    if method.startswith("ppo"):
        from memory_rl.controller.policy import load_policy

        if not checkpoint:
            raise SystemExit("--method ppo needs --checkpoint")
        loaded = load_policy(checkpoint, greedy=True, edit_threshold=edit_threshold)
        if hasattr(loaded, "net"):
            def _make_ppo(_knob: Any) -> MemoryPolicy:
                return type(loaded)(
                    loaded.net,
                    name=loaded.name,
                    greedy=loaded.greedy,
                    edit_threshold=loaded.edit_threshold,
                    mode=loaded.mode,
                )
        else:
            def _make_ppo(_knob: Any) -> MemoryPolicy:
                return loaded
        return _make_ppo, [f"{Path(checkpoint).stem}@t{edit_threshold:g}"]
    if method not in BASELINES:
        raise SystemExit(f"unknown method {method!r}")
    default_grid: list[Any] = list(BASELINES[method][1]) or [None]
    knob_list = list(knobs) if knobs else default_grid
    return (lambda knob: build_baseline(method, knob)), knob_list  # type: ignore[return-value]


if __name__ == "__main__":
    sys.exit(main())
