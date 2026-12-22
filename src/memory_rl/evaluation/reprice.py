"""Price sensitivity: re-bill saved episodes at other cache-read prices.

Each record stores its token totals split by cache outcome (uncached, cached,
written, output). Those counts depend on the prompts sent, not on prices, so the
bill under another price is exact arithmetic on the same episodes:

    cost = in * (uncached + read_mult * cached + write_mult * written) + out * output

This answers "at which cache-read price does editing memory stop paying?" for
fixed trajectories. It does not say how a policy *trained* at another price would
behave; that needs new runs.

    python -m memory_rl.evaluation.reprice results/*/records.jsonl
    python -m memory_rl.evaluation.reprice results/*/records.jsonl \
        --read-multipliers 0.05 0.1 0.25 0.5 1.0 --csv price_sensitivity.csv

Model- and GPU-free: it only reads records.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from memory_rl.cost.pricing import PricingProfile, get_profile
from memory_rl.evaluation.compare import LABELS, load

DEFAULT_MULTIPLIERS = (0.05, 0.1, 0.25, 0.5, 0.75, 1.0)


def rebill(record: Mapping[str, Any], profile: PricingProfile, read_multiplier: float) -> float:
    """Total cost of one recorded episode with the cache-read multiplier replaced."""
    unit_in = profile.input_per_token
    return (
        unit_in * record["uncached_tokens_total"]
        + unit_in * read_multiplier * record["cached_tokens_total"]
        + unit_in * profile.cache_write_multiplier * record["written_tokens_total"]
        + profile.output_per_token * record["output_tokens_total"]
    )


def sensitivity(
    records: Sequence[Mapping[str, Any]],
    multipliers: Sequence[float] = DEFAULT_MULTIPLIERS,
) -> list[dict[Any, Any]]:
    """Mean cost per episode for each (method, knob) at each read multiplier."""
    profiles: dict[str, PricingProfile] = {}
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(str(r["method"]), str(r["knob"]))].append(r)
    rows = []
    for (method, knob), recs in sorted(groups.items()):
        row: dict[Any, Any] = {"method": method, "knob": knob, "episodes": len(recs)}
        for m in multipliers:
            total = 0.0
            for r in recs:
                name = str(r["pricing_profile"])
                profile = profiles.setdefault(name, get_profile(name))
                total += rebill(r, profile, m)
            row[m] = total / len(recs)
        rows.append(row)
    return rows


def to_markdown(rows: Sequence[Mapping[Any, Any]], multipliers: Sequence[float],
                reference: str = "full_history") -> str:
    ref = next((r for r in rows if r["method"] == reference), None)
    head = "| Method | Episodes | " + " | ".join(f"read x{m:g}" for m in multipliers) + " |"
    lines = [head, "|---|---|" + "---|" * len(multipliers)]
    for row in rows:
        name = LABELS.get(row["method"], row["method"])
        if row["knob"] not in ("-", "None", "") and not row["method"].startswith("ppo"):
            name += f" ({row['knob']})"
        cells = []
        for m in multipliers:
            cell = f"{row[m]:.5f}"
            if ref is not None and row is not ref and ref[m]:
                cell += f" ({100 * (row[m] - ref[m]) / ref[m]:+.0f}%)"
            cells.append(cell)
        lines.append(f"| {name} | {row['episodes']} | " + " | ".join(cells) + " |")
    lines.append(
        "\nMean cost per episode in the profile's units; % is vs "
        f"{LABELS.get(reference, reference)}. Same episodes re-billed, not new runs."
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("records", nargs="+", help="records.jsonl files")
    parser.add_argument("--read-multipliers", type=float, nargs="+",
                        default=list(DEFAULT_MULTIPLIERS))
    parser.add_argument("--reference", default="full_history")
    parser.add_argument("--csv", help="also write the table as CSV")
    args = parser.parse_args(argv)
    if any(m < 0 for m in args.read_multipliers):
        parser.error("read multipliers must be >= 0")
    rows = sensitivity(load(args.records), args.read_multipliers)
    print(to_markdown(rows, args.read_multipliers, args.reference))
    if args.csv:
        with Path(args.csv).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["method", "knob", "episodes",
                             *[f"read_x{m:g}" for m in args.read_multipliers]])
            for row in rows:
                writer.writerow([row["method"], row["knob"], row["episodes"],
                                 *[row[m] for m in args.read_multipliers]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
