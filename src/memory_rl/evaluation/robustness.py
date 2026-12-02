"""N4: cache-model robustness of method rankings.

    python -m memory_rl.evaluation.robustness --config configs/robustness.yaml --overwrite

Question: do rankings (by mean real cost, and the success-vs-cost Pareto set)
stay the same when the cache model changes (TTL, write premium, automatic vs
breakpoint mode, minimum cacheable length)?

Design choice: every (method, knob) is **re-run** under each variant profile
rather than re-priced from stored prompt traces. Records only hold per-episode
totals (no per-call prompts), and cache-aware policies (CADOC, the cache-reward
PPO) pick different edits under different prices, so re-pricing a stored trace
would be wrong for exactly the methods that matter. Re-running is exact and
cheap with the mock LLM.

Variants are derived from real profiles by overriding cache-model fields only;
they are labelled ``illustrative`` and never contain provider prices of their own.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from memory_rl.cost import PricingProfile, get_profile
from memory_rl.envs.agent_loop import build_env, build_llm, build_loop_config
from memory_rl.evaluation.metrics import aggregate, pareto_front, ranking_agreement
from memory_rl.evaluation.records import git_commit, write_jsonl
from memory_rl.evaluation.run_eval import DEFAULT_TOKENIZER, _policy_factory, run_policy_on_tasks
from memory_rl.memory import build_tokenizer

#: Cache-model fields a variant may override. Prices are deliberately excluded.
OVERRIDABLE = (
    "ttl_seconds",
    "cache_write_multiplier",
    "cache_read_multiplier",
    "mode",
    "min_cacheable_tokens",
    "block_size",
)


def derive_variant(spec: Mapping[str, Any]) -> PricingProfile:
    """Build an illustrative variant profile from ``{name, base, set: {...}}``."""
    overrides = dict(spec.get("set") or {})
    bad = sorted(set(overrides) - set(OVERRIDABLE))
    if bad:
        raise ValueError(
            f"variant {spec.get('name')!r}: cannot override {bad}; allowed {OVERRIDABLE}"
        )
    if not overrides:
        raise ValueError(f"variant {spec.get('name')!r}: 'set' is empty")
    base = get_profile(str(spec["base"]))
    changes = ", ".join(f"{k} {getattr(base, k)!r} -> {v!r}" for k, v in overrides.items())
    return dataclasses.replace(
        base,
        name=f"{base.name}~{spec['name']}",
        illustrative=True,
        notes=(
            f"ILLUSTRATIVE variant of {base.name} (source {base.source}, retrieved "
            f"{base.retrieved}); changed {changes}. Not a provider price schedule."
        ),
        **overrides,
    )


def _key(row: Mapping[str, Any]) -> str:
    return f"{row['method']}:{row['knob']}"


def summarize(
    rows: Sequence[Mapping[str, Any]],
    reference_of: Mapping[str, str | None],
    profiles: Mapping[str, PricingProfile],
) -> dict[str, Any]:
    """Per-profile rankings and agreement with each variant's own real base profile.

    ``reference_of[name]`` is the real profile a variant was derived from (``None``
    for a real profile itself); variants are never compared across providers.
    """
    by_profile: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_profile.setdefault(row["pricing_profile"], []).append(row)
    cost = {p: {_key(r): r["cost_mean"] for r in rs} for p, rs in by_profile.items()}
    cps = {p: {_key(r): r["cost_per_success"] for r in rs} for p, rs in by_profile.items()}
    front = {
        p: pareto_front({_key(r): (r["success_mean"], r["cost_mean"]) for r in rs})
        for p, rs in by_profile.items()
    }
    out: dict[str, Any] = {}
    for name, rs in by_profile.items():
        order = sorted(cost[name], key=lambda m: cost[name][m])
        entry: dict[str, Any] = {
            "illustrative": profiles[name].illustrative,
            "mode": profiles[name].mode,
            "rank_by_cost": order,
            "cost_mean": {m: cost[name][m] for m in order},
            "success_mean": {_key(r): r["success_mean"] for r in rs},
            "pareto_front": front[name],
        }
        reference = reference_of[name]
        if reference is not None:
            ref_seed = {_key(r): r["per_seed_cost"] for r in by_profile[reference]}
            entry["reference"] = reference
            entry["vs_reference_cost"] = ranking_agreement(cost[reference], cost[name])
            entry["vs_reference_cost_per_success"] = ranking_agreement(cps[reference], cps[name])
            per_seed = []
            for s in sorted(set.intersection(*(set(v) for v in ref_seed.values()))):
                a = {m: v[s] for m, v in ref_seed.items()}
                b = {_key(r): r["per_seed_cost"][s] for r in rs}
                per_seed.append(ranking_agreement(a, b)["tau_b"])
            entry["per_seed_tau_b_cost"] = per_seed
            fa, fb = set(front[reference]), set(front[name])
            entry["pareto_front_changed"] = fa != fb
            entry["pareto_front_jaccard"] = len(fa & fb) / len(fa | fb) if fa | fb else 1.0
        out[name] = entry
    taus = [
        e["vs_reference_cost"]["tau_b"]
        for n, e in out.items()
        if "vs_reference_cost" in e and not math.isnan(e["vs_reference_cost"]["tau_b"])
    ]
    flips: dict[str, int] = {}
    for e in out.values():
        if "vs_reference_cost" in e:
            for a_, b_ in e["vs_reference_cost"]["flips"]:
                key = f"{a_} cheaper than {b_} under reference"
                flips[key] = flips.get(key, 0) + 1
    return {
        "profiles": out,
        "min_tau_b_cost": min(taus) if taus else None,
        "flip_counts": dict(sorted(flips.items(), key=lambda kv: -kv[1])),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="N4 cache-model robustness of method rankings")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out")
    parser.add_argument("--tasks", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    split = cfg.get("split", "valid")
    env_name = cfg.get("env", "alfworld")
    env = build_env(env_name, **cfg.get("env_overrides", {}))
    llm = build_llm(cfg.get("llm", "openai"), allow_paid=args.allow_paid)
    loop_config = build_loop_config(env_name, **cfg.get("loop", {}))
    task_ids = list(env.task_ids(split))[: args.tasks or cfg.get("tasks", 20)]
    seeds = args.seeds or cfg.get("seeds", [0, 1, 2])
    workers = max(1, int(args.workers or cfg.get("workers", 1)))
    tokenizer = build_tokenizer(cfg.get("tokenizer", DEFAULT_TOKENIZER))
    out_dir = Path(args.out or cfg.get("out", "results/robustness"))
    records_path = out_dir / "records.jsonl"
    if records_path.exists() and not args.overwrite:
        raise SystemExit(f"{records_path} exists; pass --overwrite to replace it")

    # Real base profiles first, then each variant, compared only with its own base.
    base_names = [cfg["reference_profile"], *(str(v["base"]) for v in cfg["variants"])]
    profiles: dict[str, PricingProfile] = {}
    reference_of: dict[str, str | None] = {}
    for base_name in dict.fromkeys(base_names):
        profiles[base_name] = get_profile(base_name)
        reference_of[base_name] = None
    for spec in cfg["variants"]:
        variant = derive_variant(spec)
        if variant.name in profiles:
            raise SystemExit(f"duplicate variant {variant.name}")
        profiles[variant.name] = variant
        reference_of[variant.name] = str(spec["base"])

    env_pool = [env] + [
        build_env(env_name, **cfg.get("env_overrides", {}))
        for _ in range(min(workers, max(1, len(seeds) * len(task_ids))) - 1)
    ]

    records: list[dict[str, Any]] = []
    for profile in profiles.values():
        for method, knobs in cfg["methods"].items():
            make, knob_list = _policy_factory(method, knobs, None)
            for knob in knob_list:
                recs, _ = run_policy_on_tasks(
                    functools.partial(make, knob),
                    method=method, knob=knob if knob is not None else "-",
                    env=env, task_ids=task_ids, seeds=seeds, split=split, profile=profile,
                    llm=llm, tokenizer=tokenizer, loop_config=loop_config,
                    workers=workers, envs=env_pool,
                )  # fmt: skip
                records.extend(recs)
        print(f"done {profile.name}")

    write_jsonl(records_path, records, overwrite=args.overwrite)
    summary = {
        "question": "N4: do method rankings survive cache-model changes?",
        "approach": "re-run every method per variant profile (not re-priced); see module docstring",
        "env": env_name,
        "split": split,
        "tasks": len(task_ids),
        "seeds": list(seeds),
        "llm": llm.name,
        "tokenizer": tokenizer.name,
        "git_commit": git_commit(),
        "note": f"{env_name} + {llm.name}; variants are illustrative",
        "variant_profiles": {n: p.to_dict() for n, p in profiles.items() if p.illustrative},
        **summarize(aggregate(records), reference_of, profiles),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "robustness.json").write_text(json.dumps(summary, indent=2, default=str))
    for name, entry in summary["profiles"].items():
        if "vs_reference_cost" not in entry:
            print(f"{name} (real) ranking by cost: {entry['rank_by_cost']}")
        else:
            agr = entry["vs_reference_cost"]
            print(f"{name:<40} tau_b={agr['tau_b']:.3f} flips={len(agr['flips'])}")
    print(f"wrote {out_dir / 'robustness.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
