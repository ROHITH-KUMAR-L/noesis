#!/usr/bin/env python3
"""Build local preliminary statistics and figures from copied VM records.

This script is intentionally model/data-free: it reads only records.jsonl files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean

METHOD_DIRS = {
    "full_history": "preliminary_full_history_valid15",
    "ppo_cache": "preliminary_ppo_cache_valid15",
    "ppo_token": "preliminary_ppo_token_valid15",
}


def load_records(path: Path) -> list[dict]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def bootstrap_ci(records: list[dict], field: str, seed: int = 7) -> tuple[float, float]:
    """Task-clustered percentile bootstrap; each task retains its 3 seed rows."""
    groups: dict[str, list[dict]] = {}
    for row in records:
        groups.setdefault(row["task_id"], []).append(row)
    task_rows = list(groups.values())
    if len(task_rows) < 2:
        return math.nan, math.nan
    rng = random.Random(seed)
    samples = []
    for _ in range(4000):
        picked = [task_rows[rng.randrange(len(task_rows))] for _ in task_rows]
        flat = [row for group in picked for row in group]
        samples.append(mean(float(row[field]) for row in flat))
    return percentile(samples, 0.025), percentile(samples, 0.975)


def aggregate(method: str, records: list[dict]) -> dict:
    success = [float(r["success"]) for r in records]
    costs = [float(r["total_cost"]) for r in records]
    tokens = [float(r["prompt_tokens_total"]) for r in records]
    calls = [float(r["llm_calls"]) for r in records]
    edits = [float(r["edits"]) for r in records]
    success_lo, success_hi = bootstrap_ci(records, "success")
    cost_lo, cost_hi = bootstrap_ci(records, "total_cost")
    token_lo, token_hi = bootstrap_ci(records, "prompt_tokens_total")
    cost_per_success = sum(costs) / sum(success) if sum(success) else math.nan
    return {
        "method": method,
        "episodes": len(records),
        "tasks": len({r["task_id"] for r in records}),
        "seeds": sorted({r["seed"] for r in records}),
        "success_rate": mean(success),
        "success_ci95_lo": success_lo,
        "success_ci95_hi": success_hi,
        "cost_mean_illustrative_units": mean(costs),
        "cost_ci95_lo": cost_lo,
        "cost_ci95_hi": cost_hi,
        "cost_per_success_illustrative_units": cost_per_success,
        "prompt_tokens_mean": mean(tokens),
        "prompt_tokens_ci95_lo": token_lo,
        "prompt_tokens_ci95_hi": token_hi,
        "cache_fraction_mean": mean(
            float(r["cached_tokens_total"]) / float(r["prompt_tokens_total"])
            if r["prompt_tokens_total"]
            else math.nan
            for r in records
        ),
        "llm_calls_mean": mean(calls),
        "edits_mean": mean(edits),
        "terminal_reasons": dict(sorted(Counter(r["terminal_reason"] for r in records).items())),
        "cost_is_illustrative": all(bool(r.get("cost_is_illustrative")) for r in records),
        "llm": records[0].get("llm"),
        "tokenizer": records[0].get("tokenizer"),
        "git_commit": records[0].get("git_commit"),
        "split": records[0].get("split"),
    }


def paired(rows: dict[str, list[dict]]) -> list[dict]:
    base = {(r["task_id"], r["seed"]): r for r in rows["full_history"]}
    out = []
    for method in ("ppo_cache", "ppo_token"):
        other = {(r["task_id"], r["seed"]): r for r in rows[method]}
        common = sorted(set(base) & set(other))
        ds = [float(other[k]["success"]) - float(base[k]["success"]) for k in common]
        dc = [float(other[k]["total_cost"]) - float(base[k]["total_cost"]) for k in common]
        out.append(
            {
                "comparison": f"{method}_vs_full_history",
                "paired_episodes": len(common),
                "success_difference_mean": mean(ds) if ds else math.nan,
                "cost_difference_mean_illustrative_units": mean(dc) if dc else math.nan,
                "all_success_differences": ds,
                "all_cost_differences_illustrative_units": dc,
            }
        )
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def make_figures(stats: list[dict], rows: dict[str, list[dict]], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Full history", "PPO cache", "PPO token"]
    methods = ["full_history", "ppo_cache", "ppo_token"]
    colors = ["#243447", "#2A9D8F", "#E9C46A"]
    lookup = {row["method"]: row for row in stats}

    def save(name: str) -> None:
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=180)
        fig.savefig(out / f"{name}.svg")
        plt.close(fig)

    vals = [lookup[m]["success_rate"] for m in methods]
    lo = [vals[i] - lookup[m]["success_ci95_lo"] for i, m in enumerate(methods)]
    hi = [lookup[m]["success_ci95_hi"] - vals[i] for i, m in enumerate(methods)]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, vals, yerr=[lo, hi], color=colors, capsize=5)
    ax.set(title="Preliminary ALFWorld validation success", ylabel="Success rate", ylim=(0, 1))
    save("01_success_rate_ci")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, [lookup[m]["cost_mean_illustrative_units"] for m in methods], color=colors)
    ax.set(title="Illustrative cost per episode", ylabel="Illustrative cost units")
    save("02_cost_per_episode")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, [lookup[m]["prompt_tokens_mean"] for m in methods], color=colors)
    ax.set(title="Mean serialized prompt tokens", ylabel="Tokens")
    save("03_prompt_tokens")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, [lookup[m]["cache_fraction_mean"] for m in methods], color=colors)
    ax.set(title="Mean cached-token fraction", ylabel="Fraction", ylim=(0, 1))
    save("04_cache_fraction")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, [lookup[m]["llm_calls_mean"] for m in methods], color=colors)
    ax.set(title="Mean LLM calls per episode", ylabel="Calls")
    save("05_llm_calls")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, [lookup[m]["edits_mean"] for m in methods], color=colors)
    ax.set(title="Mean memory edits per episode", ylabel="Edits")
    save("06_memory_edits")

    fig, ax = plt.subplots(figsize=(8, 5))
    for method, label, color in zip(methods, labels, colors, strict=False):
        counts = Counter(r["terminal_reason"] for r in rows[method])
        keys = ["success", "context_overflow", "step_limit", "error"]
        ax.bar(label, [counts.get(k, 0) for k in keys], color=color, label=label)
    ax.set(title="Terminal-reason counts", ylabel="Episodes")
    ax.legend(["success", "context_overflow", "step_limit", "error"], fontsize=8)
    save("07_terminal_reasons")

    fig, ax = plt.subplots(figsize=(8, 5))
    paired_success = []
    for method in ("ppo_cache", "ppo_token"):
        lookup_base = {(r["task_id"], r["seed"]): r for r in rows["full_history"]}
        lookup_other = {(r["task_id"], r["seed"]): r for r in rows[method]}
        paired_success.append(
            [
                float(lookup_other[k]["success"]) - float(lookup_base[k]["success"])
                for k in sorted(set(lookup_base) & set(lookup_other))
            ]
        )
    ax.boxplot(paired_success, showmeans=True)
    ax.set_xticks([1, 2], ["PPO cache", "PPO token"])
    ax.axhline(0, color="#666", linewidth=1)
    ax.set(title="Paired success difference vs full history", ylabel="Difference")
    save("08_paired_success_difference")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("results_from_vm"))
    parser.add_argument("--output", type=Path, default=Path("comparison_artifacts/preliminary15"))
    args = parser.parse_args()
    stats_dir = args.output / "stats"
    figures_dir = args.output / "figures"
    stats_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    rows = {}
    missing = []
    for method, directory in METHOD_DIRS.items():
        path = args.results_root / directory / "records.jsonl"
        if not path.exists():
            missing.append(str(path))
        else:
            rows[method] = load_records(path)
    if missing:
        raise SystemExit("Missing required records:\n" + "\n".join(missing))

    stats = [aggregate(method, rows[method]) for method in METHOD_DIRS]
    paired_rows = paired(rows)
    protocol = {
        "analysis": "preliminary",
        "protocol": "ALFWorld valid split, 15 tasks x seeds 0/1/2",
        "methods": list(METHOD_DIRS),
        "episodes_per_method": 45,
        "cost_units": "local-vllm-illustrative simulated normalized units, not USD",
        "balanced_exploration": "unavailable; no batch records supplied and excluded",
        "bootstrap": "4000 task-clustered percentile resamples, seed 7",
        "source_records": {
            m: str(args.results_root / d / "records.jsonl") for m, d in METHOD_DIRS.items()
        },
    }
    with (stats_dir / "summary.json").open("w") as fh:
        json.dump({"methods": stats, "paired": paired_rows}, fh, indent=2, allow_nan=True)
    with (stats_dir / "manifest.json").open("w") as fh:
        json.dump(protocol, fh, indent=2)
    write_csv(stats_dir / "method_summary.csv", stats)
    write_csv(stats_dir / "paired_comparisons.csv", paired_rows)
    make_figures(stats, rows, figures_dir)
    digest = hashlib.sha256(json.dumps(stats, sort_keys=True).encode()).hexdigest()
    print(f"wrote {args.output} (summary digest {digest[:12]})")


if __name__ == "__main__":
    main()
