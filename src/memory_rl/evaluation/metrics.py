"""Aggregate per-episode records (plan.md §7 Phase 8, prd.md §8 metrics).

Every number here is computed from records; nothing is estimated. Confidence
intervals are percentile bootstrap over tasks (episodes are resampled with
their seeds kept together per task).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

GROUP_KEYS = ("method", "variant", "knob", "env", "split", "pricing_profile")


def bootstrap_ci(
    values_by_task: Sequence[Sequence[float]],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean and (1-alpha) percentile CI of the per-task means, resampling tasks."""
    task_means = np.array([float(np.mean(v)) for v in values_by_task], dtype=float)
    if task_means.size == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, task_means.size, size=(n_boot, task_means.size))
    boots = task_means[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(task_means.mean()), float(lo), float(hi)


def paired_difference_ci(
    a: Mapping[str, float], b: Mapping[str, float], *, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of (a − b) over shared tasks with a bootstrap CI (paired by task)."""
    shared = sorted(set(a) & set(b))
    diffs = [[a[t] - b[t]] for t in shared]
    return bootstrap_ci(diffs, n_boot=n_boot, seed=seed)


def _by_task(records: Sequence[Mapping[str, Any]], key: str) -> list[list[float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for record in records:
        grouped[record["task_id"]].append(float(record[key]))
    return [grouped[t] for t in sorted(grouped)]


def aggregate(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        groups[tuple(record[k] for k in GROUP_KEYS)].append(record)
    rows = []
    for key, recs in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        row: dict[str, Any] = dict(zip(GROUP_KEYS, key, strict=True))
        n = len(recs)
        successes = sum(bool(r["success"]) for r in recs)
        row["episodes"] = n
        row["tasks"] = len({r["task_id"] for r in recs})
        row["seeds"] = sorted({r["seed"] for r in recs})
        for name, field in (
            ("success", "success"),
            ("cost", "total_cost"),
            ("tokens", "prompt_tokens_total"),
        ):
            mean, lo, hi = bootstrap_ci(_by_task(recs, field))
            row[f"{name}_mean"], row[f"{name}_lo"], row[f"{name}_hi"] = mean, lo, hi
        prompt = sum(r["prompt_tokens_total"] for r in recs)
        # Episodes that overflow before their first call bill zero prompt tokens.
        cached = sum(r["cached_tokens_total"] for r in recs)
        row["cached_fraction"] = cached / prompt if prompt else 0.0
        row["llm_calls_mean"] = float(np.mean([r["llm_calls"] for r in recs]))
        edits = sum(r["edits"] for r in recs)
        row["edits_mean"] = edits / n
        row["tokens_removed_per_edit"] = (
            sum(r["tokens_removed"] for r in recs) / edits if edits else 0.0
        )
        total_cost = sum(r["total_cost"] for r in recs)
        row["cost_per_success"] = total_cost / successes if successes else math.inf
        reasons: dict[str, int] = defaultdict(int)
        for r in recs:
            reasons[r["terminal_reason"]] += 1
        row["terminal_reasons"] = dict(reasons)
        # Optional fields: absent from records written before they existed.
        row["truncated_replies"] = sum(r.get("truncated_replies", 0) for r in recs)
        deltas = [d for r in recs if (d := r.get("provider_prompt_delta_max")) is not None]
        row["provider_prompt_delta_max"] = max(deltas) if deltas else None
        calls = sum(r["llm_calls"] for r in recs)
        latency = sum(r["latency_s"] for r in recs)
        row["latency_episode_mean_s"] = latency / n
        row["latency_per_call_s"] = latency / calls if calls else 0.0
        timed = [r for r in recs if r.get("controller_decisions")]
        decisions = sum(r["controller_decisions"] for r in timed)
        row["controller_ms_per_decision"] = (
            1000 * sum(r["controller_latency_s"] for r in timed) / decisions
            if decisions else None
        )
        per_seed: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
        for r in recs:
            per_seed[r["seed"]].append(r)
        row["per_seed_success"] = {
            s: sum(bool(r["success"]) for r in rs) / len(rs) for s, rs in sorted(per_seed.items())
        }
        row["per_seed_cost"] = {
            s: float(np.mean([r["total_cost"] for r in rs])) for s, rs in sorted(per_seed.items())
        }
        rows.append(row)
    return rows


def format_table(rows: Sequence[Mapping[str, Any]]) -> str:
    header = (
        f"{'method':<22}{'knob':>7}{'profile':>22}{'success':>16}{'cost $ (95% CI)':>28}"
        f"{'tokens':>9}{'cache%':>8}{'edits':>7}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r['method']:<22}{str(r['knob']):>7}{r['pricing_profile']:>22}"
            f"{r['success_mean']:>9.2f} ±{(r['success_hi'] - r['success_lo']) / 2:4.2f}"
            f"{r['cost_mean']:>14.5f} [{r['cost_lo']:.5f},{r['cost_hi']:.5f}]"
            f"{r['tokens_mean']:>9.0f}{100 * r['cached_fraction']:>7.1f}%{r['edits_mean']:>7.2f}"
        )
    return "\n".join(lines)


# --- ranking agreement (N4: cache-model robustness) --------------------------


def _signs(values: np.ndarray, atol: float) -> np.ndarray:
    """Pairwise sign matrix of ``values[i] - values[j]``; differences within ``atol`` are ties."""
    diff = values[:, None] - values[None, :]
    return np.where(np.abs(diff) <= atol, 0, np.sign(diff)).astype(int)


def kendall_tau_b(x: Sequence[float], y: Sequence[float], *, atol: float = 0.0) -> dict[str, Any]:
    """Kendall tau-b between two score vectors, with the pair counts behind it.

    Direct numpy implementation (no scipy). Ties in either vector are handled by
    the tau-b denominator ``sqrt((n0 - tied_x) * (n0 - tied_y))``; the result is
    NaN when either vector is constant (denominator 0) or ``len < 2``. Entries are
    paired by position; ``atol`` is the largest difference still counted as a tie.
    """
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xa.shape != ya.shape or xa.ndim != 1:
        raise ValueError("x and y must be 1-D sequences of equal length")
    n = xa.size
    iu = np.triu_indices(n, k=1)
    sx, sy = _signs(xa, atol)[iu], _signs(ya, atol)[iu]
    prod = sx * sy
    concordant, discordant = int((prod > 0).sum()), int((prod < 0).sum())
    n0 = n * (n - 1) // 2
    tied_x, tied_y = int((sx == 0).sum()), int((sy == 0).sum())
    denom = math.sqrt((n0 - tied_x) * (n0 - tied_y))
    tau = (concordant - discordant) / denom if denom > 0 else math.nan
    return {
        "tau_b": tau,
        "n": n,
        "pairs": n0,
        "concordant": concordant,
        "discordant": discordant,
        "tied_x": tied_x,
        "tied_y": tied_y,
    }


def ranking_agreement(
    scores_a: Mapping[str, float], scores_b: Mapping[str, float], *, atol: float = 0.0
) -> dict[str, Any]:
    """Compare two method rankings (lower score = better, e.g. cost) over shared methods.

    Returns tau-b plus ``flips``: the method pairs strictly ordered one way under
    ``a`` and the opposite way under ``b``, as ``[better_under_a, better_under_b]``.
    """
    names = sorted(set(scores_a) & set(scores_b))
    a = np.array([float(scores_a[m]) for m in names], dtype=float)
    b = np.array([float(scores_b[m]) for m in names], dtype=float)
    result = kendall_tau_b(a.tolist(), b.tolist(), atol=atol)
    sa, sb = _signs(a, atol), _signs(b, atol)
    flips = [
        [names[i], names[j]] if sa[i, j] < 0 else [names[j], names[i]]
        for i in range(len(names))
        for j in range(i + 1, len(names))
        if sa[i, j] * sb[i, j] < 0
    ]
    result["methods"] = names
    result["flips"] = flips
    return result


def pareto_front(points: Mapping[str, tuple[float, float]]) -> list[str]:
    """Names not dominated in (success: higher better, cost: lower better)."""
    front = []
    for name, (s, c) in points.items():
        dominated = any(
            s2 >= s and c2 <= c and (s2 > s or c2 < c)
            for other, (s2, c2) in points.items()
            if other != name
        )
        if not dominated:
            front.append(name)
    return sorted(front)
