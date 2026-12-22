"""With-vs-without-controller comparison from saved evaluation records.

Reads one or more ``records.jsonl`` files (as written by ``run_eval``) and prints a
Markdown table: every method next to the reference (``full_history`` by default,
the agent with no memory controller). Differences are paired by task and carry a
95% bootstrap CI, so a gap whose interval crosses zero is not a measured win.

    python -m memory_rl.evaluation.compare results/*/records.jsonl
    python -m memory_rl.evaluation.compare results/*/records.jsonl --out comparison.md

Model- and GPU-free: it only reads records.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from memory_rl.evaluation.metrics import aggregate, paired_difference_ci

LABELS = {
    "full_history": "No controller (full history)",
    "ppo_cache": "PPO controller, cache-aware reward",
    "ppo_token": "PPO controller, token reward",
    "sliding_window": "Sliding window",
    "obs_masking": "Observation masking",
    "threshold_compaction": "Threshold compaction",
    "cadoc_rule": "CADOC-style rule",
    "break_even": "Break-even rule",
    "random": "Random edits",
}


def load(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        with Path(path).open(encoding="utf-8") as fh:
            records.extend(json.loads(line) for line in fh if line.strip())
    return records


def _label(row: Mapping[str, Any]) -> str:
    name = LABELS.get(str(row["method"]), str(row["method"]))
    knob = row.get("knob")
    if knob not in (None, "-", "") and not str(row["method"]).startswith("ppo"):
        name += f" ({knob})"
    return name


def _per_task(records: Sequence[Mapping[str, Any]], key: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for r in records:
        grouped[str(r["task_id"])].append(float(r[key]))
    return {t: float(np.mean(v)) for t, v in grouped.items()}


def _delta(value: tuple[float, float, float], scale: float = 1.0, digits: int = 1) -> str:
    mean, lo, hi = (x * scale for x in value)
    if math.isnan(mean):
        return "n/a"
    return f"{mean:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def compare(records: Sequence[Mapping[str, Any]], reference: str = "full_history") -> str:
    rows = aggregate(records)
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(r["method"], r["knob"])].append(r)
    ref = [r for r in records if r["method"] == reference]
    lines = [
        "| Method | Episodes | Success | Prompt tokens / episode | Cost / episode "
        "| Cached share | Edits / episode | LLM s / call | Controller ms / decision |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        ctrl = row.get("controller_ms_per_decision")
        lines.append(
            f"| {_label(row)} | {row['episodes']} | {row['success_mean']:.1%} "
            f"| {row['tokens_mean']:,.0f} | {row['cost_mean']:.5f} "
            f"| {row['cached_fraction']:.1%} | {row['edits_mean']:.2f} "
            f"| {row['latency_per_call_s']:.2f} | {'n/a' if ctrl is None else f'{ctrl:.2f}'} |"
        )
    if not ref:
        lines.append(f"\nNo `{reference}` records found, so no paired differences.")
        return "\n".join(lines)
    lines += [
        "",
        f"Difference vs {LABELS.get(reference, reference)}, paired by task "
        "(mean [95% bootstrap CI]; negative tokens/cost = cheaper):",
        "",
        "| Method | Success (pp) | Prompt tokens / episode | Cost / episode (%) |",
        "|---|---|---|---|",
    ]
    ref_cost = float(np.mean([r["total_cost"] for r in ref])) or math.nan
    for row in rows:
        if row["method"] == reference:
            continue
        recs = groups[(row["method"], row["knob"])]
        success = paired_difference_ci(
            _per_task(recs, "success"), _per_task(ref, "success"))
        tokens = paired_difference_ci(
            _per_task(recs, "prompt_tokens_total"), _per_task(ref, "prompt_tokens_total"))
        cost = paired_difference_ci(
            _per_task(recs, "total_cost"), _per_task(ref, "total_cost"))
        lines.append(
            f"| {_label(row)} | {_delta(success, 100)} | {_delta(tokens, digits=0)} "
            f"| {_delta(cost, 100 / ref_cost)} |"
        )
    seeds = sorted({r["seed"] for r in records})
    lines.append(
        f"\nSeeds: {seeds}. Single-seed or few-task numbers are preliminary, not results."
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("records", nargs="+", help="records.jsonl files")
    parser.add_argument("--reference", default="full_history")
    parser.add_argument("--out", help="also write the Markdown table here")
    args = parser.parse_args(argv)
    text = compare(load(args.records), args.reference)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
