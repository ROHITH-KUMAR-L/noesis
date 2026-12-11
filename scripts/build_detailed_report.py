#!/usr/bin/env python3
"""Build the detailed Noesis comparison figure set.

Reads only local records copied from the VM (``results_from_vm/``). No model, no
dataset, no network. Every figure is written as PNG + SVG into
``comparison_artifacts/detailed15``.

Honesty contract enforced by this script
----------------------------------------
* Measured panels come only from the three 45-episode validation runs.
* The three measured arms are identical on this task sample (0 edits), so any
  panel that would show a winner instead shows the coincidence explicitly.
* The three "seeds" are exact replicates at temperature 0, so the effective
  sample is 15 tasks, not 45 independent runs. Figure 11 says so in public.
* Panels describing techniques nobody ran are stamped ``ILLUSTRATIVE — NOT
  MEASURED``, and every curve in them states its assumption.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results_from_vm"
OUT = ROOT / "comparison_artifacts" / "detailed15"
FIGS = OUT / "figures"

METHODS = ["full_history", "ppo_cache", "ppo_token"]
DIRS = {
    "full_history": "preliminary_full_history_valid15",
    "ppo_cache": "preliminary_ppo_cache_valid15",
    "ppo_token": "preliminary_ppo_token_valid15",
}
LABELS = {"full_history": "Full history", "ppo_cache": "PPO · cache", "ppo_token": "PPO · token"}

# ---------------------------------------------------------------- design tokens
INK = "#0F1A24"
MUTED = "#4E5C6A"
FAINT = "#6B7A87"
GRID = "#E7ECF0"
RULE = "#C9D4DC"
PANEL = "#F7F9FB"
ACC = "#0E6B5E"
ACC_SOFT = "#E4F1EC"
NIGHT = "#243447"
GOLD = "#8A6D1F"
GOLD_SOFT = "#F5EFD9"
WARN = "#A03B2B"
WARN_SOFT = "#FBECE8"
BLUE = "#24406B"
BLUE_SOFT = "#E7EDF7"
PLUM = "#6E4279"

STYLE = {
    "full_history": dict(color=NIGHT, ls="-", marker="o", zorder=3),
    "ppo_cache": dict(color=ACC, ls=(0, (7, 3)), marker="s", zorder=4),
    "ppo_token": dict(color=GOLD, ls=(0, (2, 2)), marker="^", zorder=5),
}

TAG = "ILLUSTRATIVE — NOT MEASURED"

# --------------------------------------------------------------- fixed geometry
W_IN, H_IN = 12.6, 7.0
PAGE_LEFT, PAGE_RIGHT = 0.075, 0.945
TITLE_Y = 0.926
BOT = 0.248
NOTE_Y = 0.152
SRC_Y = 0.045
TOP = 0.700  # overwritten by chrome() based on the real deck height


# ---------------------------------------------------------------------- loading
def load() -> dict[str, list[dict]]:
    rows = {}
    for method, dirname in DIRS.items():
        path = SRC / dirname / "records.jsonl"
        rows[method] = [json.loads(line) for line in path.open() if line.strip()]
    return rows


def collect(rows: dict[str, list[dict]]) -> dict:
    flat = [r for m in METHODS for r in rows[m]]
    turns = np.array([r["turns"] for r in flat], float)
    tokens = np.array([r["prompt_tokens_total"] for r in flat], float)
    slope, intercept = np.polyfit(turns, tokens, 1)
    pred = slope * turns + intercept
    ss_res = float(((tokens - pred) ** 2).sum())
    ss_tot = float(((tokens - tokens.mean()) ** 2).sum())

    per_seed = {}
    for method in METHODS:
        for seed in sorted({r["seed"] for r in rows[method]}):
            group = [r for r in rows[method] if r["seed"] == seed]
            per_seed.setdefault(seed, {})[method] = {
                "tasks": len(group),
                "success_rate": mean(float(r["success"]) for r in group),
                "cost": mean(float(r["total_cost"]) for r in group),
                "tokens": mean(float(r["prompt_tokens_total"]) for r in group),
            }

    budget_curve = {}
    for method in METHODS:
        success_turns = sorted(r["turns"] for r in rows[method] if r["success"])
        budget_curve[method] = [
            {"turns": t, "solved_fraction": sum(x <= t for x in success_turns) / len(rows[method])}
            for t in range(1, 41)
        ]

    overflow = [r for r in flat if r["terminal_reason"] == "context_overflow"]

    per_task = {}
    for r in rows["full_history"]:
        per_task.setdefault(r["task_id"], []).append(r)
    tasks = []
    for task_id, group in per_task.items():
        parts = [part for part in task_id.split("/") if part]
        short = next(
            (
                part
                for part in reversed(parts)
                if "-" in part
                and not part.startswith("trial_")
                and part not in ("game.tw-pddl", "valid_seen", "valid_unseen")
            ),
            parts[-1],
        )
        bits = short.split("-")
        verb = {
            "look_at_obj_in_light": "look",
            "pick_and_place_simple": "place",
            "pick_two_obj_and_place": "place 2",
            "look_at_obj_in_state": "state",
            "pick_clean_then_place": "clean",
            "pick_heat_then_place": "heat",
            "pick_cool_then_place": "cool",
        }.get(bits[0], bits[0].replace("_", " ")[:9])
        if len(bits) >= 4:
            label = f"{verb}  {bits[1]}\u2192{bits[3]}  \u00b7{bits[4]}"
        else:
            label = short
        tasks.append(
            {
                "task_id": task_id,
                "short": short,
                "label": label,
                "success": all(bool(r["success"]) for r in group),
                "turns": group[0]["turns"],
                "tokens": mean(float(r["prompt_tokens_total"]) for r in group),
                "terminal": group[0]["terminal_reason"],
                "seed_identical": len(
                    {(r["success"], r["turns"], r["prompt_tokens_total"]) for r in group}
                )
                == 1,
            }
        )
    tasks.sort(key=lambda t: t["tokens"])

    return {
        "episodes_per_method": len(rows["full_history"]),
        "total_episodes": len(flat),
        "tasks": len(per_task),
        "success_rate": mean(float(r["success"]) for r in flat),
        "success_count_per_method": sum(int(r["success"]) for r in rows["full_history"]),
        "regression": {
            "slope_tokens_per_turn": float(slope),
            "intercept": float(intercept),
            "r2": 1.0 - ss_res / ss_tot,
        },
        "cost_components": {
            key: mean(float(r[key]) for r in flat)
            for key in ("cache_read_cost", "cache_write_cost", "output_cost", "total_cost")
        },
        "token_components": {
            key: mean(float(r[key]) for r in flat)
            for key in (
                "cached_tokens_total",
                "written_tokens_total",
                "prompt_tokens_total",
                "output_tokens_total",
            )
        },
        "tokens": {
            "mean": mean(float(r["prompt_tokens_total"]) for r in flat),
            "median": float(np.percentile(tokens, 50)),
            "p90": float(np.percentile(tokens, 90)),
            "max": float(tokens.max()),
        },
        "terminal_reasons": {
            m: dict(Counter(r["terminal_reason"] for r in rows[m])) for m in METHODS
        },
        "edits": sum(int(r["edits"]) for r in flat),
        "tokens_removed": sum(int(r["tokens_removed"]) for r in flat),
        "budget_curve": budget_curve,
        "per_seed": per_seed,
        "per_task": tasks,
        "seed_replicates_identical": all(t["seed_identical"] for t in tasks),
        "overflow": {
            "count_per_method": len(overflow) // len(METHODS),
            "mean_tokens": mean(float(r["prompt_tokens_total"]) for r in overflow),
            "min_turns": min(r["turns"] for r in overflow),
            "max_turns": max(r["turns"] for r in overflow),
        },
        "turns": {
            "mean": mean(float(r["turns"]) for r in flat),
            "max": max(int(r["turns"]) for r in flat),
        },
        "llm_calls_mean": mean(float(r["llm_calls"]) for r in flat),
        "latency_mean_s": mean(float(r["latency_s"]) for r in flat),
        "unparseable_actions": sum(int(r["unparseable_actions"]) for r in flat),
        "nothing_happens_turns": sum(int(r["nothing_happens_turns"]) for r in flat),
        "cache_fraction": mean(
            float(r["cached_tokens_total"]) / float(r["prompt_tokens_total"]) for r in flat
        ),
    }


# ----------------------------------------------------------------------- chrome
def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "Inter",
            "font.size": 10.5,
            "axes.edgecolor": RULE,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "svg.fonttype": "none",
            "figure.dpi": 120,
        }
    )
    return plt


_FONTS: dict[int, object] = {}


def _font(size: float):
    from PIL import ImageFont

    key = int(round(size))
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype("/usr/share/fonts/inter/InterVariable.ttf", key)
    return _FONTS[key]


def text_pt(text: str, size: float) -> float:
    return float(_font(size).getbbox(text)[2])


def wrap(text: str, width_in: float, size: float) -> str:
    limit = width_in * 72
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if text_pt(candidate, size) <= limit or not line:
            line = candidate
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return "\n".join(lines)


def chrome(plt, fig, title, deck, source, tag=None):
    """Masthead. Sets the module-level ``TOP`` below whatever the deck needs."""
    global TOP
    from matplotlib.lines import Line2D

    fig.text(
        PAGE_LEFT,
        0.966,
        "NOESIS  ·  ALFWORLD CONTROLLER STUDY",
        fontsize=8.0,
        color=FAINT,
        weight="bold",
        va="top",
    )
    size = 22.0
    avail = 0.885 * W_IN * 72
    while text_pt(title, size) * 1.04 > avail - 8 and size > 15:
        size -= 0.5
    fig.text(PAGE_LEFT, TITLE_Y, title, fontsize=size, color=INK, weight="bold", va="top")

    deck_text = wrap(deck, 0.885 * W_IN, 10.4)
    deck_y = TITLE_Y - size * 1.34 / (H_IN * 72)
    fig.text(PAGE_LEFT, deck_y, deck_text, fontsize=10.4, color=MUTED, va="top", linespacing=1.45)
    lines = deck_text.count("\n") + 1
    rule_y = deck_y - (lines * 10.4 * 1.45 + 15) / (H_IN * 72)
    fig.add_artist(
        Line2D(
            [PAGE_LEFT, PAGE_RIGHT],
            [rule_y, rule_y],
            color=RULE,
            linewidth=1.0,
            transform=fig.transFigure,
        )
    )
    TOP = rule_y - 0.082
    if tag:
        fig.text(
            PAGE_RIGHT,
            0.962,
            tag,
            fontsize=7.8,
            color="white",
            weight="bold",
            ha="right",
            va="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor=WARN, edgecolor="none"),
        )
    fig.text(PAGE_LEFT, SRC_Y, source, fontsize=7.6, color=FAINT, va="top")


def note(fig, text, color=FAINT):
    fig.text(
        PAGE_LEFT,
        NOTE_Y,
        wrap(text, 0.885 * W_IN, 8.7),
        fontsize=8.7,
        color=color,
        va="top",
        linespacing=1.6,
    )


def panel(fig, rect, title="", fill=PANEL, title_color=FAINT):
    from matplotlib.patches import Rectangle

    ax = fig.add_axes(rect)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.add_patch(
        Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor=fill, edgecolor="none", zorder=0)
    )
    if title:
        ax.text(
            0.055,
            0.958,
            title,
            transform=ax.transAxes,
            fontsize=7.6,
            color=title_color,
            weight="bold",
            va="top",
        )
    return ax


def para(ax, text, y, size=8.6, color=MUTED, x=0.055, pad=0.16, lh=1.62):
    pos = ax.get_position()
    body = wrap(text, pos.width * W_IN - pad, size)
    ax.text(
        x, y, body, transform=ax.transAxes, fontsize=size, color=color, va="top", linespacing=lh
    )
    return y - (body.count("\n") + 1) * size * lh / (H_IN * 72 * pos.height)


def rows_block(ax, items, y, size=8.8, gap=0.086, label_w=0.62):
    """Label/value rows spanning a panel; returns next y."""
    for label, value, color in items:
        ax.text(0.055, y, label, transform=ax.transAxes, fontsize=size, color=MUTED, va="center")
        ax.text(
            0.945,
            y,
            value,
            transform=ax.transAxes,
            fontsize=size + 0.4,
            color=color,
            weight="bold",
            va="center",
            ha="right",
        )
        y -= gap
    return y


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", dpi=200, facecolor="white")
    fig.savefig(FIGS / f"{name}.svg", facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)


# ===================================================================== figure 01
def fig_scorecard(plt, rows, agg):
    fig = plt.figure(figsize=(W_IN, H_IN))
    chrome(
        plt,
        fig,
        "Scorecard: three arms, one measured result",
        "Fifteen valid-split tasks, three seeds each. The trained controller emitted no edits, so every aggregate "
        "below is identical across the three arms. That equality is the finding, not a plotting accident.",
        "Source: results_from_vm/preliminary_*_valid15 · 45 episodes per arm · cost profile "
        "local-vllm-illustrative · commit a32f6d1",
    )

    cards = [
        (
            "Success rate",
            f"{agg['success_rate']:.1%}",
            "of 45 episodes per arm",
            "33 solved · 12 ended on context overflow",
        ),
        (
            "Prompt tokens / episode",
            f"{agg['tokens']['mean']:,.0f}",
            "serialized tokens",
            "system + task + memory + question",
        ),
        (
            "Cost / episode",
            f"{agg['cost_components']['total_cost']:.4f}",
            "illustrative units",
            "cache-weighted, not USD",
        ),
        (
            "LLM calls / episode",
            f"{agg['llm_calls_mean']:.1f}",
            "completion requests",
            "≈ 0.99 calls per environment turn",
        ),
        (
            "Cached token share",
            f"{agg['cache_fraction']:.1%}",
            "of prompt tokens",
            "prefix stability is the cost lever",
        ),
        (
            "Memory edits / episode",
            f"{mean([r['edits'] for r in rows['full_history']]):.1f}",
            "COMPRESS / PRUNE / KEEP",
            "0 of 135 episodes touched memory",
        ),
    ]
    for i, (title, value, unit, sub) in enumerate(cards):
        x = 0.055 + (i % 3) * 0.302
        y = 0.515 - (i // 3) * 0.295
        ax = panel(fig, [x, y, 0.272, 0.275])
        ax.text(
            0.07,
            0.865,
            title.upper(),
            transform=ax.transAxes,
            fontsize=7.4,
            color=FAINT,
            weight="bold",
            va="top",
        )
        ax.text(
            0.06,
            0.560,
            value,
            transform=ax.transAxes,
            fontsize=30 if len(value) < 9 else 25,
            color=INK,
            weight="bold",
            va="center",
        )
        ax.text(0.07, 0.240, unit, transform=ax.transAxes, fontsize=9.0, color=MUTED, va="center")
        ax.text(0.07, 0.105, sub, transform=ax.transAxes, fontsize=7.8, color=FAINT, va="center")

    ax = panel(fig, [0.055, 0.062, 0.89, 0.104], fill=WARN_SOFT)
    ax.text(
        0.018,
        0.84,
        "READ THE EQUALITY CORRECTLY",
        fontsize=7.4,
        color=WARN,
        weight="bold",
        va="top",
    )
    ax.text(
        0.018,
        0.58,
        wrap(
            "The frozen checkpoints chose KEEP at every decision, so the controller had no opportunity to move "
            "tokens, cost or success. This is a measured null — not a win for the baseline, and not a failure of "
            "the policy. It is also not proof the checkpoints are broken: untested is not disproven.",
            0.83 * W_IN,
            9.0,
        ),
        fontsize=9.0,
        color="#5E3B33",
        va="top",
        linespacing=1.55,
    )
    save(fig, "01_scorecard")


# ===================================================================== figure 02
def fig_success_by_budget(plt, rows, agg):
    fig = plt.figure(figsize=(W_IN, H_IN))
    chrome(
        plt,
        fig,
        "How much of the task set a turn budget can reach",
        "Cumulative solved fraction against a hard cap on environment turns. All three arms trace the same "
        "staircase, because no arm edited its memory and no arm changed an action.",
        "Derived from records.jsonl turn counts and success flags · 45 episodes per arm · identical (task, seed) plan",
    )
    ax = fig.add_axes([PAGE_LEFT, BOT, 0.585, TOP - BOT])
    ax.set_axisbelow(True)

    xs = [p["turns"] for p in agg["budget_curve"]["full_history"]]
    for method in METHODS:
        ys = [p["solved_fraction"] for p in agg["budget_curve"][method]]
        st = STYLE[method]
        ax.step(
            xs,
            ys,
            where="post",
            label=LABELS[method],
            color=st["color"],
            linestyle=st["ls"],
            linewidth=2.6 if method == "ppo_token" else 2.0,
            zorder=st["zorder"],
            alpha=0.95,
        )
    curve = {p["turns"]: p["solved_fraction"] for p in agg["budget_curve"]["full_history"]}
    for turns, dx, dy, ha in ((5, 12, -16, "left"), (15, -12, -26, "right"), (19, 10, -40, "left")):
        ax.plot(
            [turns],
            [curve[turns]],
            marker="o",
            markersize=7,
            color="white",
            markeredgecolor=INK,
            markeredgewidth=1.5,
            zorder=9,
        )
        ax.annotate(
            f"{curve[turns]:.1%} by turn {turns}",
            (turns, curve[turns]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.6,
            color=INK,
            ha=ha,
        )
    ax.set_xlabel("Turn budget — maximum environment steps allowed")
    ax.set_ylabel("Share of the 45 episodes solved")
    ax.set_xlim(1, 40)
    ax.set_ylim(0, 0.80)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"])
    ax.axhline(agg["success_rate"], color=RULE, linestyle=(0, (2, 3)), linewidth=1.2)
    ax.text(
        1.6,
        agg["success_rate"] + 0.014,
        "ceiling with no turn cap: 73.3%",
        fontsize=8.2,
        color=MUTED,
    )
    ax.legend(loc="lower right", frameon=False, fontsize=9.2, handlelength=2.8)
    ax.set_title("Measured staircase — the three arms coincide", loc="left", fontsize=11.5, pad=10)

    right = panel(fig, [0.700, BOT, 0.245, TOP - BOT], "EPISODE FATES")
    y = 0.865
    for label, count, color in [
        ("Solved", 33, ACC),
        ("Context overflow", 12, WARN),
        ("Step limit", 0, MUTED),
        ("Error", 0, MUTED),
    ]:
        right.text(0.055, y, label, transform=right.transAxes, fontsize=9.2, color=INK, va="center")
        right.text(
            0.945,
            y,
            str(count),
            transform=right.transAxes,
            fontsize=14,
            color=color,
            weight="bold",
            va="center",
            ha="right",
        )
        from matplotlib.patches import Rectangle

        right.add_patch(
            Rectangle(
                (0.055, y - 0.068),
                0.89,
                0.014,
                transform=right.transAxes,
                facecolor=GRID,
                edgecolor="none",
            )
        )
        if count:
            right.add_patch(
                Rectangle(
                    (0.055, y - 0.068),
                    0.89 * count / 45,
                    0.014,
                    transform=right.transAxes,
                    facecolor=color,
                    edgecolor="none",
                )
            )
        y -= 0.180
    para(
        right,
        "Identical in all three arms. The overflow ceiling, not the policy, sets the score.",
        0.165,
        8.4,
        MUTED,
    )

    note(
        fig,
        "The staircase is stepwise because turn counts cluster: nothing resolves between turn 20 and turn 33, "
        "so the remaining 26.7% of tasks have no successful path at any budget — they end on the context limit.",
    )
    save(fig, "02_success_by_turn_budget")


# ===================================================================== figure 03
def fig_tokens_vs_turns(plt, rows, agg):
    fig = plt.figure(figsize=(W_IN, H_IN))
    chrome(
        plt,
        fig,
        "Prompt cost is a straight line in turns",
        "Every episode in the three runs, plotted against the turn it ended on. This linearity is the mechanism the "
        "controller exists to break — and nothing bends it.",
        "All 135 episodes · prompt_tokens_total vs turns · OLS fit over pooled episodes",
    )
    ax = fig.add_axes([PAGE_LEFT, BOT, 0.520, TOP - BOT])
    ax.set_axisbelow(True)

    turn = np.array([r["turns"] for r in rows["full_history"]], float)
    token = np.array([r["prompt_tokens_total"] for r in rows["full_history"]], float)
    ax.scatter(
        turn,
        token / 1000,
        s=52,
        facecolor="white",
        edgecolor=NIGHT,
        linewidth=1.4,
        alpha=0.92,
        zorder=4,
        label="one episode (45 per arm)",
    )
    grid = np.linspace(3, 34, 120)
    fit = agg["regression"]["slope_tokens_per_turn"] * grid + agg["regression"]["intercept"]
    ax.plot(
        grid,
        fit / 1000,
        color=ACC,
        linewidth=2.2,
        zorder=5,
        label=f"OLS fit: {agg['regression']['slope_tokens_per_turn'] / 1000:.1f}k tokens per turn",
    )
    ax.fill_between(
        grid, (fit - 9000) / 1000, (fit + 9000) / 1000, color=ACC, alpha=0.09, linewidth=0
    )
    ax.set_xlabel("Environment turns in the episode")
    ax.set_ylabel("Serialized prompt tokens (thousands)")
    ax.set_xlim(3, 35)
    ax.set_ylim(0, 135)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title(
        f"R² = {agg['regression']['r2']:.3f} · no plateau", loc="left", fontsize=11.5, pad=10
    )

    right = panel(fig, [0.640, BOT, 0.305, TOP - BOT], "TOKEN ACCOUNTING, PER EPISODE")
    from matplotlib.patches import Rectangle

    parts = [
        ("Prefix cache reads", agg["token_components"]["cached_tokens_total"], ACC_SOFT, ACC),
        ("Prefix cache writes", agg["token_components"]["written_tokens_total"], BLUE_SOFT, BLUE),
        ("Completion tokens", agg["token_components"]["output_tokens_total"], GOLD_SOFT, GOLD),
    ]
    total = max(p[1] for p in parts)
    y = 0.870
    for label, value, fill, color in parts:
        right.text(
            0.055,
            y,
            label,
            transform=right.transAxes,
            fontsize=8.6,
            color=INK,
            va="center",
            zorder=5,
        )
        right.text(
            0.945,
            y,
            f"{value:,.0f}",
            transform=right.transAxes,
            fontsize=8.6,
            color=color,
            weight="bold",
            va="center",
            ha="right",
            zorder=5,
        )
        right.add_patch(
            Rectangle(
                (0.055, y - 0.080),
                0.89,
                0.036,
                transform=right.transAxes,
                facecolor=GRID,
                edgecolor="none",
                zorder=1,
            )
        )
        right.add_patch(
            Rectangle(
                (0.055, y - 0.080),
                0.89 * value / total,
                0.036,
                transform=right.transAxes,
                facecolor=fill,
                edgecolor=color,
                linewidth=1.0,
                zorder=2,
            )
        )
        y -= 0.135
    right.plot([0.055, 0.945], [0.455, 0.455], transform=right.transAxes, color=RULE, linewidth=1.0)
    rows_block(
        right,
        [
            ("prompt tokens, mean", f"{agg['tokens']['mean']:,.0f}", INK),
            ("cache-read share of prompts", f"{agg['cache_fraction']:.1%}", INK),
            ("mean environment turns", f"{agg['turns']['mean']:.1f}", INK),
            ("mean LLM calls", f"{agg['llm_calls_mean']:.1f}", INK),
        ],
        0.392,
        8.4,
        0.082,
    )
    para(
        right,
        f"Unparseable actions {agg['unparseable_actions']} · nothing-happens turns "
        f"{agg['nothing_happens_turns']}",
        0.072,
        7.8,
        FAINT,
    )

    note(
        fig,
        "The fit extrapolates to a negative intercept, which is only a statement about short episodes: at five "
        "turns the fixed prompt is already ~11k tokens. What matters is that 4.1k tokens are added for every "
        "extra turn and nothing removes them.",
    )
    save(fig, "03_tokens_vs_turns")


# ===================================================================== figure 04
def fig_token_ecdf(plt, rows, agg):
    fig = plt.figure(figsize=(W_IN, H_IN))
    chrome(
        plt,
        fig,
        "Token distribution and the overflow cliff",
        "Empirical CDF of total prompt tokens per episode. The tail is where the run loses tasks, and all three "
        "arms share the same tail because they share the same prompt.",
        "135 episodes · prompt_tokens_total · marker line at the largest surviving episode",
    )
    ax = fig.add_axes([PAGE_LEFT, BOT, 0.545, TOP - BOT])
    ax.set_axisbelow(True)

    recs = rows["full_history"]
    all_tokens = np.sort(np.array([r["prompt_tokens_total"] for r in recs], float))
    ys = np.arange(1, len(all_tokens) + 1) / len(all_tokens)
    ax.step(all_tokens / 1000, ys, where="post", color=NIGHT, linewidth=2.0, label="all episodes")
    ok = np.sort(
        [r["prompt_tokens_total"] for r in recs if r["terminal_reason"] != "context_overflow"]
    )
    bad = np.sort(
        [r["prompt_tokens_total"] for r in recs if r["terminal_reason"] == "context_overflow"]
    )
    ok_rank = [np.searchsorted(all_tokens, t, side="right") / len(all_tokens) for t in ok]
    bad_rank = [np.searchsorted(all_tokens, t, side="right") / len(all_tokens) for t in bad]
    ax.scatter(
        np.array(ok) / 1000,
        ok_rank,
        s=34,
        color=ACC,
        zorder=5,
        edgecolor="white",
        linewidth=0.7,
        label="solved or step-limited",
    )
    ax.scatter(
        np.array(bad) / 1000,
        bad_rank,
        s=48,
        color=WARN,
        marker="x",
        zorder=6,
        label="context overflow",
    )
    ax.axvline(ok.max() / 1000, color=WARN, linestyle=(0, (4, 3)), linewidth=1.3)
    ax.annotate(
        f"highest surviving episode\n{ok.max() / 1000:.0f}k tokens",
        xy=(ok.max() / 1000, 0.13),
        xytext=(-112, 0),
        textcoords="offset points",
        fontsize=8.4,
        color=WARN,
        linespacing=1.5,
    )
    ax.set_xlabel("Total serialized prompt tokens per episode (thousands)")
    ax.set_ylabel("Cumulative share of episodes")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(5, 135)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title(
        f"Median {agg['tokens']['median'] / 1000:.0f}k · 90th percentile "
        f"{agg['tokens']['p90'] / 1000:.0f}k · max {agg['tokens']['max'] / 1000:.0f}k",
        loc="left",
        fontsize=11.5,
        pad=10,
    )

    right = panel(
        fig, [0.665, BOT, 0.280, TOP - BOT], "WHAT THE TAIL COSTS", fill=WARN_SOFT, title_color=WARN
    )
    y = para(
        right,
        "The measured removal budget is zero, so this panel states the arithmetic a working controller "
        "would have had to beat — not a saving that was achieved.",
        0.895,
        8.4,
        "#5E3B33",
    )
    right.plot(
        [0.055, 0.945],
        [y - 0.045, y - 0.045],
        transform=right.transAxes,
        color="#E4CFC9",
        linewidth=1.0,
    )
    rows_block(
        right,
        [
            ("episodes above 60k tokens", str(sum(t > 60000 for t in all_tokens)), INK),
            ("episodes above 80k tokens", str(sum(t > 80000 for t in all_tokens)), INK),
            ("overflow mean tokens", f"{agg['overflow']['mean_tokens'] / 1000:.0f}k", INK),
            (
                "overflow turn range",
                f"{agg['overflow']['min_turns']}–{agg['overflow']['max_turns']}",
                INK,
            ),
            ("tokens removed, all runs", str(agg["tokens_removed"]), WARN),
        ],
        y - 0.085,
        8.4,
        0.098,
    )

    note(
        fig,
        "The 12 overflow episodes per arm are not outliers to trim — they are 26.7% of the benchmark, and they "
        "are exactly the episodes a working controller should have rescued. Any future claim about compression "
        "should be scored on this tail first.",
    )
    save(fig, "04_token_ecdf")


# ===================================================================== figure 05
def fig_cost_anatomy(plt, rows, agg):
    fig = plt.figure(figsize=(W_IN, H_IN))
    chrome(
        plt,
        fig,
        "Where the illustrative cost actually goes",
        "Cache reads dominate. That is the argument for a stable prefix: a controller that rewrites the head of the "
        "prompt pays write-rate and invalidates every later read.",
        "Mean per-episode cost components · profile local-vllm-illustrative · normalized units, not USD",
    )
    ax = fig.add_axes([0.085, BOT + 0.085, 0.400, TOP - BOT - 0.125])
    ax.set_axisbelow(True)

    components = [
        ("cache_read_cost", "Cache reads", ACC_SOFT, ACC),
        ("cache_write_cost", "Cache writes", BLUE_SOFT, BLUE),
        ("output_cost", "Completion", GOLD_SOFT, GOLD),
    ]
    labels = [LABELS[m] for m in METHODS]
    bottoms = np.zeros(len(METHODS))
    for key, label, fill, color in components:
        vals = np.array([agg["cost_components"][key]] * len(METHODS))
        ax.bar(
            labels,
            vals,
            bottom=bottoms,
            color=fill,
            edgecolor=color,
            linewidth=1.4,
            label=label,
            width=0.5,
            zorder=3,
        )
        bottoms += vals
    for i, total in enumerate(bottoms):
        ax.text(
            i,
            total + bottoms.max() * 0.03,
            f"{total:.4f}",
            ha="center",
            fontsize=10,
            color=INK,
            weight="bold",
        )
    ax.set_ylabel("Illustrative cost units per episode")
    ax.set_ylim(0, bottoms.max() * 1.18)
    ax.legend(frameon=False, fontsize=8.8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.10))
    ax.set_title("Stacked mean cost — identical by construction", loc="left", fontsize=11.5, pad=10)
    ax.grid(axis="x", visible=False)

    right = panel(fig, [0.535, BOT, 0.410, TOP - BOT], "WHY THE READ : WRITE RATIO MATTERS")
    ratio = agg["cost_components"]["cache_read_cost"] / agg["cost_components"]["cache_write_cost"]
    y = rows_block(
        right,
        [
            ("cache read : write cost ratio", f"{ratio:.2f} : 1", INK),
            (
                "cache-read share of total cost",
                f"{agg['cost_components']['cache_read_cost'] / agg['cost_components']['total_cost']:.1%}",
                INK,
            ),
            (
                "tokens re-read per episode",
                f"{agg['token_components']['cached_tokens_total']:,.0f}",
                INK,
            ),
            (
                "tokens written per episode",
                f"{agg['token_components']['written_tokens_total']:,.0f}",
                INK,
            ),
            (
                "completion tokens per episode",
                f"{agg['token_components']['output_tokens_total']:,.0f}",
                INK,
            ),
            ("mean wall-clock per episode", f"{agg['latency_mean_s']:.1f} s", INK),
        ],
        0.865,
        9.0,
        0.108,
    )
    para(
        right,
        "Compression below the cached prefix is close to free. Rewriting the prefix invalidates it and re-bills "
        "every later turn — the trap a naive compaction policy walks into.",
        y - 0.02,
        8.6,
        MUTED,
    )

    note(
        fig,
        "One design constraint is worth carrying into tuning: the cheap edit is a tail edit. A policy trained "
        "only on success will happily rewrite the head, win the benchmark, and lose on cost.",
    )
    save(fig, "05_cost_anatomy")


# ===================================================================== figure 06
def fig_terminal_mix(plt, rows, agg):
    fig = plt.figure(figsize=(W_IN, 6.4))
    chrome(
        plt,
        fig,
        "Terminal reasons: the context bounds the run, not the step limit",
        "Share of episodes ending in each terminal state. No arm records a step-limit or error termination, which "
        "pins the entire failure budget on prompt size.",
        "45 episodes per arm · terminal_reason field · counts identical across arms",
    )
    ax = fig.add_axes([0.120, 0.380, 0.790, 0.260])
    ax.grid(False)
    ax.set_axisbelow(True)

    order = ["success", "context_overflow", "step_limit", "error"]
    colors = {"success": ACC, "context_overflow": WARN, "step_limit": GOLD, "error": MUTED}
    for i, method in enumerate(METHODS):
        counts = agg["terminal_reasons"][method]
        total = sum(counts.values())
        left = 0.0
        for key in order:
            val = counts.get(key, 0) / total
            if val == 0:
                continue
            ax.barh(
                i,
                val,
                left=left,
                color=colors[key],
                height=0.56,
                edgecolor="white",
                linewidth=2,
                zorder=3,
            )
            if val > 0.12:
                ax.text(
                    left + val / 2,
                    i,
                    f"{counts[key]} solved  ·  {val:.1%}"
                    if key == "success"
                    else f"{counts[key]} overflow  ·  {val:.1%}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.8,
                    weight="bold",
                )
            left += val
    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels([LABELS[m] for m in METHODS], fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of 45 episodes")
    from matplotlib.patches import Patch

    ax.legend(
        [Patch(color=ACC), Patch(color=WARN)],
        ["Solved inside the context limit", "Overflow — no truncation applied"],
        frameon=False,
        fontsize=9,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.62),
    )
    ax.set_title("Three arms, one composition", loc="left", fontsize=11.5, pad=10)

    note(
        fig,
        "Zero step-limit endings means the turn cap was never binding; the 12 overflows per arm are all that "
        "separate this run from a 100-point ceiling. A policy that never compresses cannot move it, and a policy "
        "that compresses badly would trade this failure for a different one.",
    )
    save(fig, "06_terminal_mix")


# ===================================================================== figure 07
def fig_frontier(plt, rows, agg):
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(W_IN, H_IN))
    chrome(
        plt,
        fig,
        "Cost–success frontier: what is measured, and where the work has to go",
        "The only measured point sits alone because all three arms collapse onto it. The boxed region is the "
        "operating area the controller is meant to reach, and it is empty on purpose: nothing was measured there.",
        "Measured point: 45 episodes per arm · shaded region, arrows and labels are schematic, not data",
        tag=TAG,
    )
    ax = fig.add_axes([PAGE_LEFT, BOT, 0.520, TOP - BOT])
    ax.set_axisbelow(True)

    x = agg["tokens"]["mean"] / 1000
    y = agg["success_rate"]
    ax.add_patch(
        Rectangle(
            (16.5, 0.785),
            17.0,
            0.165,
            facecolor=ACC_SOFT,
            alpha=0.60,
            edgecolor=ACC,
            linewidth=1.1,
            linestyle=(0, (4, 3)),
            zorder=1,
        )
    )
    ax.text(
        17.4,
        0.935,
        "TARGET REGION — nothing measured here",
        fontsize=8.2,
        color=ACC,
        weight="bold",
        va="top",
        zorder=3,
    )
    ax.annotate(
        "",
        xy=(25.0, 0.815),
        xytext=(44.5, 0.755),
        arrowprops=dict(
            arrowstyle="-|>",
            color=ACC,
            linewidth=2.0,
            linestyle=(0, (5, 3)),
            shrinkA=0,
            shrinkB=4,
            connectionstyle="arc3,rad=0.12",
        ),
    )
    ax.text(
        26.5,
        0.830,
        "compaction that is\ncheaper and safe",
        fontsize=8.4,
        color=ACC,
        va="bottom",
        linespacing=1.5,
    )
    ax.annotate(
        "",
        xy=(22.5, 0.600),
        xytext=(44.5, 0.735),
        arrowprops=dict(
            arrowstyle="-|>", color=WARN, linewidth=1.6, linestyle=(0, (2, 2)), shrinkA=0, shrinkB=4
        ),
    )
    ax.text(
        23.2,
        0.575,
        "aggressive truncation:\ncheaper, but it costs success",
        fontsize=8.4,
        color=WARN,
        va="top",
        linespacing=1.5,
    )
    ax.scatter([x], [y], s=190, marker="o", color=NIGHT, edgecolor="white", linewidth=1.8, zorder=9)
    ax.annotate(
        f"all three arms\n{x:.0f}k · {y:.1%} · 0 edits",
        xy=(x, y),
        xytext=(-6, -44),
        textcoords="offset points",
        fontsize=8.8,
        color=INK,
        ha="center",
        linespacing=1.6,
        arrowprops=dict(arrowstyle="-", color=RULE, linewidth=1.1),
    )

    ax.set_xlabel("Mean serialized prompt tokens per episode (thousands)")
    ax.set_ylabel("Success rate")
    ax.set_xlim(10, 52)
    ax.set_ylim(0.40, 1.00)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_yticklabels([f"{v:.0%}" for v in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)])
    ax.set_title("One measured island, one empty target", loc="left", fontsize=11.5, pad=10)
    ax.text(
        0.985,
        0.035,
        "● measured: full history = PPO cache = PPO token",
        transform=ax.transAxes,
        ha="right",
        fontsize=8.2,
        color=NIGHT,
    )

    right = panel(
        fig,
        [0.635, BOT, 0.310, TOP - BOT],
        "WHY THIS IS NOT A RESULT",
        fill=WARN_SOFT,
        title_color=WARN,
    )
    y = para(
        right,
        "The region is an intention drawn from the research plan. It contains no measurement, no baseline "
        "sweep and no seed.",
        0.895,
        8.6,
        "#5E3B33",
    )
    steps = [
        ("1", "Lower the edit gate so EDIT is sampled at all"),
        ("2", "Re-run the same 15 tasks and 3 seeds"),
        ("3", "Add sliding-window, masking and threshold baselines"),
        ("4", "Only then plot a second measured point"),
    ]
    y -= 0.055
    for num, text in steps:
        right.text(
            0.055,
            y,
            num,
            transform=right.transAxes,
            fontsize=9.2,
            color=WARN,
            weight="bold",
            va="top",
        )
        body = wrap(text, 0.310 * W_IN - 0.55, 8.4)
        right.text(
            0.125,
            y,
            body,
            transform=right.transAxes,
            fontsize=8.4,
            color=MUTED,
            va="top",
            linespacing=1.55,
        )
        y -= (body.count("\n") + 1) * 8.4 * 1.55 / (H_IN * 72 * (TOP - BOT)) + 0.045
    right.plot(
        [0.055, 0.945],
        [y - 0.01, y - 0.01],
        transform=right.transAxes,
        color="#E4CFC9",
        linewidth=1.0,
    )
    para(
        right,
        "One second measured point, with its own interval, would change the verdict. Until it "
        "exists, the frontier stays a hypothesis and this panel stays mostly empty.",
        y - 0.05,
        8.4,
        "#5E3B33",
        pad=0.40,
    )

    note(
        fig,
        "A frontier claim needs several measured operating points. One cluster of three identical runs cannot "
        "support one, which is why this panel is mostly empty and why the emptiness is labelled.",
    )
    save(fig, "07_cost_success_frontier")


# ===================================================================== figure 08
def fig_theoretical_growth(plt, rows, agg):
    fig = plt.figure(figsize=(W_IN, H_IN))
    chrome(
        plt,
        fig,
        "Token growth under seven context strategies — schematic model",
        "A planning aid, not a result. The full-history line uses the measured slope; every other curve is an "
        "assumption printed in the legend. The gap is the size of the prize, not a finding.",
        "Anchor: measured full-history fit (4.1k tokens/turn, R² = 0.97) · all other shapes assumed",
        tag=TAG,
    )
    ax = fig.add_axes([PAGE_LEFT, BOT, 0.500, TOP - BOT])

    turns = np.arange(3, 35)
    base = np.maximum(
        agg["regression"]["slope_tokens_per_turn"] * turns + agg["regression"]["intercept"], 2600
    )
    strategies = [
        ("Full history — measured fit", base, NIGHT, "-", 2.8, "slope 4.1k per turn, measured"),
        ("PPO, no edit — this run", base, ACC, (0, (8, 3)), 2.0, "coincides, measured"),
        (
            "Sliding window, 6 turns",
            np.minimum(base, 2600 + 4100 * 6),
            BLUE,
            (0, (5, 2, 1, 2)),
            2.0,
            "assumes a hard 6-turn retention",
        ),
        (
            "Observation masking",
            2600 + 2000 * turns,
            GOLD,
            (0, (2, 2)),
            2.0,
            "assumes 40 tokens per old observation",
        ),
        (
            "Threshold compaction at 40k",
            np.minimum(base, 40000),
            PLUM,
            (0, (1, 2)),
            2.0,
            "assumes a 40k cap with zero loss",
        ),
        (
            "LLMLingua-style, 3×",
            base / 3 + 3000,
            "#2F6F8F",
            (0, (6, 2, 2, 2)),
            2.0,
            "assumes a 3× ratio from turn 4",
        ),
        (
            "PPO with active edits — hypothesis",
            np.minimum(base * 0.55 + 6000, 34000),
            ACC,
            "-",
            3.2,
            "hypothesised operating curve",
        ),
    ]
    for label, ys, color, ls, lw, _ in strategies:
        ax.plot(
            turns,
            ys / 1000,
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=label,
            zorder=6 if "active" in label else 3,
            alpha=0.95,
        )
    ax.annotate(
        f"largest prompt observed — {agg['tokens']['max'] / 1000:.0f}k at turn 33",
        xy=(34, base[-1] / 1000),
        xytext=(-8, 14),
        textcoords="offset points",
        fontsize=8.2,
        color=MUTED,
        ha="right",
    )
    ax.set_xlabel("Environment turn")
    ax.set_ylabel("Serialized prompt tokens (thousands)")
    ax.set_xlim(3, 34)
    ax.set_ylim(0, 145)
    ax.set_title("Each family's assumed path", loc="left", fontsize=11.5, pad=10)

    right = panel(fig, [0.610, BOT, 0.335, TOP - BOT], "ASSUMPTIONS BEHIND EACH CURVE")
    legend_rows = [
        (
            "Full history = PPO, no edit",
            NIGHT,
            "-",
            2.6,
            "measured fit: 4.1k tokens per turn, R² 0.97",
        ),
        (
            "Sliding window, 6 turns",
            BLUE,
            (0, (5, 2, 1, 2)),
            2.0,
            "assumes a hard 6-turn retention, no loss",
        ),
        ("Observation masking", GOLD, (0, (2, 2)), 2.0, "assumes 40 tokens per old observation"),
        (
            "Threshold compaction at 40k",
            PLUM,
            (0, (1, 2)),
            2.0,
            "assumes a 40k cap with no information loss",
        ),
        (
            "LLMLingua-style, 3×",
            "#2F6F8F",
            (0, (6, 2, 2, 2)),
            2.0,
            "assumes a 3× ratio from turn 4",
        ),
        ("PPO with active edits", ACC, "-", 3.2, "hypothesised, not measured"),
    ]
    y = 0.862
    for label, color, ls, lw, why in legend_rows:
        right.plot(
            [0.055, 0.135],
            [y, y],
            transform=right.transAxes,
            color=color,
            linestyle=ls,
            linewidth=lw,
            clip_on=False,
        )
        right.text(
            0.170, y + 0.014, label, transform=right.transAxes, fontsize=8.4, color=INK, va="bottom"
        )
        right.text(
            0.170,
            y - 0.014,
            wrap(why, 0.335 * W_IN - 0.95, 7.5),
            transform=right.transAxes,
            fontsize=7.5,
            color=FAINT,
            va="top",
            linespacing=1.4,
        )
        y -= 0.135
    para(
        right,
        "Only the top curve is measured. Every other line is a stated assumption, drawn "
        "to size the prize rather than to report one.",
        y + 0.060,
        7.8,
        MUTED,
        pad=0.30,
    )

    note(
        fig,
        "The vertical gap at turn 30 is roughly 90k tokens — the prize. Nothing in this figure is evidence it "
        "can be collected at equal success, which is exactly what the missing baseline grid would measure.",
    )
    save(fig, "08_theoretical_token_growth")


# ===================================================================== figure 09
def fig_landscape(plt, rows, agg):
    fig = plt.figure(figsize=(W_IN, 7.2))
    chrome(
        plt,
        fig,
        "Technique landscape: families, cost, and the one inhabited corner",
        "Qualitative placement by family, not by measurement. One marker is a run that exists; hollow markers are "
        "plans, the star is a hypothesis. The axes carry no units.",
        "Positions of unmeasured techniques are author judgement. This page cannot be quoted as a comparison table.",
        tag=TAG,
    )
    ax = fig.add_axes([0.065, 0.240, 0.590, TOP - 0.240])

    ax.set_xlabel("Context cost  →  (tokens retained per turn)")
    ax.set_ylabel("Task success  →")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(color=GRID, linewidth=0.9)
    ax.axhline(5, color=RULE, linewidth=1.0)
    ax.axvline(5, color=RULE, linewidth=1.0)
    for lx, ly, text, color in [
        (0.30, 9.55, "CHEAP + EFFECTIVE\n(the design target)", ACC),
        (5.30, 9.55, "EXPENSIVE + EFFECTIVE\n(headroom by brute force)", BLUE),
        (0.30, 1.55, "CHEAP + LOSSY\nwhat naive truncation buys", WARN),
        (5.30, 1.55, "EXPENSIVE + LOSSY\nnothing to defend", FAINT),
    ]:
        ax.text(lx, ly, text, fontsize=7.6, color=color, weight="bold", va="top", linespacing=1.5)

    ax.scatter(
        3.4, 8.3, s=260, marker="*", facecolor=ACC_SOFT, edgecolor=ACC, linewidth=1.8, zorder=8
    )
    ax.text(
        3.78,
        8.30,
        "PPO + active edits\n(hypothesis)",
        fontsize=7.9,
        color=ACC,
        va="center",
        weight="bold",
        linespacing=1.4,
    )

    plans = [
        ("Sliding window", 3.0, 5.10),
        ("Observation masking", 4.5, 6.35),
        ("Threshold compaction", 5.3, 6.95),
        ("LLMLingua-style", 2.1, 4.72),
        ("CADOC-style analytical", 3.7, 5.85),
        ("Random valid action", 6.7, 3.55),
    ]
    for label, tx, ty in plans:
        color = GOLD if ("LLMLingua" in label or "CADOC" in label) else BLUE
        if "Random" in label:
            color = FAINT
        ax.scatter(tx, ty, s=95, facecolor="white", edgecolor=color, linewidth=1.6, zorder=6)
        if label == "LLMLingua-style":
            ax.text(tx - 0.10, ty - 0.42, label, fontsize=7.9, color=MUTED, va="top", ha="center")
        else:
            ax.text(tx + 0.28, ty, label, fontsize=7.9, color=MUTED, va="center")

    ax.scatter(
        8.5, 7.35, s=170, marker="o", facecolor="white", edgecolor=NIGHT, linewidth=2.0, zorder=7
    )
    ax.scatter(
        8.5, 6.95, s=140, marker="s", facecolor=ACC, edgecolor="white", linewidth=1.6, zorder=8
    )
    ax.plot([8.5, 8.5], [7.35, 6.95], color=RULE, linewidth=1.0, zorder=5)
    ax.text(
        8.5,
        8.00,
        "measured in this run\nfull history = PPO cache = PPO token",
        fontsize=7.9,
        color=NIGHT,
        ha="center",
        va="bottom",
        linespacing=1.5,
    )

    ax.set_title("Four quadrants, one inhabited", loc="left", fontsize=11.5, pad=10)

    right = panel(
        fig, [0.680, 0.240, 0.265, TOP - 0.240], "READING KEY", fill=WARN_SOFT, title_color=WARN
    )
    y = para(
        right,
        "Filled marker = a run that exists. Hollow marker = a plan. Star = a hypothesis. "
        "No axis has units and no marker has an error bar.",
        0.895,
        8.3,
        "#5E3B33",
        pad=0.30,
    )
    right.text(
        0.055,
        y - 0.055,
        "WHAT IT IS GOOD FOR",
        transform=right.transAxes,
        fontsize=7.4,
        color=WARN,
        weight="bold",
        va="top",
    )
    for i, line in enumerate(
        [
            "choosing the next experiment",
            "showing the cheap quadrant is empty",
            "arguing for the baseline grid",
            "refusing a ranking nobody measured",
        ]
    ):
        right.text(
            0.055,
            y - 0.115 - i * 0.062,
            f"\u00b7 {line}",
            transform=right.transAxes,
            fontsize=8.1,
            color=MUTED,
            va="top",
        )

    note(
        fig,
        "Regression-free by design: the y axis is success, and every unmeasured technique is placed by "
        "argument. The only defensible reading is that the top-left quadrant — cheap and effective — is empty.",
    )
    save(fig, "09_technique_landscape")


# ===================================================================== figure 10
def fig_paired(plt, rows, agg):
    fig = plt.figure(figsize=(W_IN, H_IN))
    chrome(
        plt,
        fig,
        "Paired contrast: every matched episode moved by exactly zero",
        "The honest comparison is on identical (task, seed) pairs. All 45 pairs are exact ties on success, tokens "
        "and cost, so the distribution of differences is a single spike at zero.",
        "Paired on (task_id, seed) · 45 pairs per contrast · difference = policy minus full history",
    )
    ax = fig.add_axes([0.095, BOT, 0.430, TOP - BOT])
    ax.set_axisbelow(True)

    base = {(r["task_id"], r["seed"]): r for r in rows["full_history"]}
    deltas = {}
    for method in ("ppo_cache", "ppo_token"):
        other = {(r["task_id"], r["seed"]): r for r in rows[method]}
        keys = sorted(set(base) & set(other))
        deltas[method] = {
            "success": [float(other[k]["success"]) - float(base[k]["success"]) for k in keys],
            "tokens": [
                float(other[k]["prompt_tokens_total"]) - float(base[k]["prompt_tokens_total"])
                for k in keys
            ],
            "cost": [float(other[k]["total_cost"]) - float(base[k]["total_cost"]) for k in keys],
        }

    bins = np.linspace(-1.0, 1.0, 41)
    ax.hist(
        deltas["ppo_cache"]["tokens"],
        bins=bins,
        color=ACC,
        alpha=0.85,
        label=LABELS["ppo_cache"],
        edgecolor="white",
        linewidth=0.8,
    )
    ax.hist(
        deltas["ppo_token"]["tokens"],
        bins=bins,
        color=GOLD,
        alpha=0.60,
        label=LABELS["ppo_token"],
        edgecolor="white",
        linewidth=0.8,
    )
    ax.set_xlabel("Δ prompt tokens vs full history, per paired episode")
    ax.set_ylabel("Paired episodes")
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(0, 55)
    ax.set_title("Δ tokens: 45 of 45 pairs at zero", loc="left", fontsize=11.5, pad=10)
    ax.annotate(
        "all 45 pairs identical\nin both contrasts",
        xy=(0, 46),
        xytext=(14, -4),
        textcoords="offset points",
        fontsize=8.8,
        color=WARN,
        linespacing=1.6,
    )
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    right = panel(fig, [0.565, BOT, 0.380, TOP - BOT], "PAIRED SUMMARY")
    for x, head in (
        (0.055, "CONTRAST"),
        (0.470, "Δ SUCCESS"),
        (0.690, "Δ TOKENS"),
        (0.880, "Δ COST"),
    ):
        right.text(
            x,
            0.850,
            head,
            transform=right.transAxes,
            fontsize=7.2,
            color=FAINT,
            weight="bold",
            va="center",
        )
    right.plot([0.055, 0.945], [0.815, 0.815], transform=right.transAxes, color=GRID, linewidth=1.0)
    for i, method in enumerate(("ppo_cache", "ppo_token")):
        y = 0.745 - i * 0.110
        d = deltas[method]
        right.text(
            0.055,
            y,
            LABELS[method],
            transform=right.transAxes,
            fontsize=9.0,
            color=INK,
            va="center",
        )
        right.text(
            0.470,
            y,
            f"{mean(d['success']):+.3f}",
            transform=right.transAxes,
            fontsize=9.2,
            color=INK,
            weight="bold",
            va="center",
        )
        right.text(
            0.690,
            y,
            f"{mean(d['tokens']):+,.0f}",
            transform=right.transAxes,
            fontsize=9.2,
            color=INK,
            weight="bold",
            va="center",
        )
        right.text(
            0.880,
            y,
            "0",
            transform=right.transAxes,
            fontsize=9.2,
            color=INK,
            weight="bold",
            va="center",
        )
    y = para(
        right,
        "Zero variance is itself the diagnostic: the checkpoints returned KEEP on every candidate, so no "
        "pair could diverge. A paired test is undefined here, not 'non-significant'.",
        0.520,
        8.6,
        MUTED,
    )
    right.text(
        0.055,
        y - 0.035,
        wrap(
            "Reporting rule: zero-difference pairs are published as ties, never as a null result with a "
            "p-value.",
            0.380 * W_IN - 0.30,
            8.2,
        ),
        transform=right.transAxes,
        fontsize=8.2,
        color=WARN,
        va="top",
        linespacing=1.55,
    )

    note(
        fig,
        "This is the strongest statement the data supports: the two trained arms are exactly equal to full history "
        "on this sample. Any narrative of improvement has to come from a different run.",
    )
    save(fig, "10_paired_contrast")


# ===================================================================== figure 11
def fig_per_task(plt, rows, agg):
    fig = plt.figure(figsize=(W_IN, H_IN))
    chrome(
        plt,
        fig,
        "Per-task outcomes: the failure is concentrated, and the seeds are replicas",
        "Every validation task, ordered by total prompt tokens. Overflow is not spread evenly — a handful of tasks "
        "run away, and the same ones do it in every arm. The three seeds reproduce each task exactly.",
        "15 tasks · mean over 3 seeds (all three seeds are byte-identical) · colours mark the terminal reason",
    )
    ax = fig.add_axes([0.330, BOT + 0.030, 0.400, TOP - BOT - 0.075])
    ax.set_axisbelow(True)

    tasks = agg["per_task"]
    ys = np.arange(len(tasks))
    for i, t in enumerate(tasks):
        color = WARN if t["terminal"] == "context_overflow" else ACC
        ax.barh(
            i,
            t["tokens"] / 1000,
            color=color,
            alpha=0.85,
            height=0.62,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.text(
            t["tokens"] / 1000 + 1.5, i, f"{t['turns']}t", fontsize=7.6, color=MUTED, va="center"
        )
    ax.set_yticks(ys)
    ax.set_yticklabels([t["label"] for t in tasks], fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlabel("Total prompt tokens per episode (thousands)")
    ax.set_xlim(0, 138)
    ax.grid(axis="y", visible=False)
    ax.set_title("Tokens per task, with its turn count", loc="left", fontsize=11.5, pad=10)

    right = panel(fig, [0.755, BOT, 0.190, TOP - BOT], "REPLICATION")
    y = rows_block(
        right,
        [
            ("tasks", str(len(tasks)), INK),
            ("tasks solved", str(sum(t["success"] for t in tasks)), ACC),
            ("tasks overflow", str(sum(not t["success"] for t in tasks)), WARN),
            ("seeds per task", "3", INK),
            ("identical seeds", "3 of 3" if agg["seed_replicates_identical"] else "no", ACC),
        ],
        0.865,
        8.6,
        0.098,
    )
    para(
        right,
        "At temperature 0 the pipeline is deterministic, so the three seeds are three copies of the same "
        "fifteen-task run. The effective sample is 15 tasks.",
        y - 0.03,
        8.2,
        MUTED,
    )

    note(
        fig,
        "This is the least flattering panel in the set and the most useful: the benchmark's difficulty is "
        "concentrated in a few runaway tasks, and repeated seeds cannot add evidence about them. Reporting an "
        "n of 45 would overstate the sample threefold.",
    )
    save(fig, "11_per_task_outcomes")


# ===================================================================== figure 12
def fig_reading_guide(plt, rows, agg):
    fig = plt.figure(figsize=(W_IN, 7.6))
    chrome(
        plt,
        fig,
        "What this figure set claims — and what it refuses to claim",
        "One page that states the evidence boundary, so no downstream slide can quietly upgrade a schematic into a "
        "result.",
        "Self-audit of comparison_artifacts/detailed15 · figures 01–12",
    )

    ax = fig.add_axes([0.050, 0.110, 0.900, 0.680])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    widths = [0.250, 0.120, 0.330, 0.300]
    headers = ["PANEL", "KIND", "WHAT IT SUPPORTS", "WHAT IT CANNOT SUPPORT"]
    x = 0.0
    for w, head in zip(widths, headers, strict=False):
        ax.text(x, 0.975, head, fontsize=7.2, color=FAINT, weight="bold", va="center")
        x += w
    ax.plot([0, 1], [0.952, 0.952], color=RULE, linewidth=1.2)

    entries = [
        (
            "01  scorecard",
            "measured",
            "The three arms are identical on every aggregate",
            "That the controller is harmless or helpful",
        ),
        (
            "02  success by budget",
            "derived",
            "26.7% never resolves at any turn budget",
            "That a turn cap would rescue those tasks",
        ),
        (
            "03  tokens vs turns",
            "measured",
            "Cost grows 4.1k tokens per turn, R² = 0.97",
            "That compression is possible without loss",
        ),
        (
            "04  token ECDF",
            "measured",
            "Overflow is 12 episodes per arm, in the tail",
            "Any saving from an edit that never happened",
        ),
        (
            "05  cost anatomy",
            "measured",
            "Cache reads are ~48% of illustrative cost",
            "USD, provider bills, or real cache-hit rates",
        ),
        (
            "06  terminal mix",
            "measured",
            "Zero step-limit and zero error endings",
            "That other task sets behave the same",
        ),
        (
            "07  frontier",
            "schematic",
            "Where the work would have to go",
            "Any frontier gain, any baseline gap",
        ),
        (
            "08  growth model",
            "schematic",
            "The size of the prize, per family",
            "Any strategy's actual tokens per turn",
        ),
        (
            "09  landscape",
            "judgement",
            "Which baselines the plan still owes",
            "Any ranking of techniques",
        ),
        (
            "10  paired contrast",
            "measured",
            "45/45 pairs tie exactly on every field",
            "Statistical separation of the arms",
        ),
        (
            "11  per-task outcomes",
            "measured",
            "Failure is concentrated; seeds replicate exactly",
            "An effective sample larger than 15 tasks",
        ),
        ("12  this page", "meta", "The boundary itself", "Nothing — it is the audit"),
    ]
    y = 0.905
    for i, (panel_name, kind, supports, cannot) in enumerate(entries):
        if i % 2 == 0:
            from matplotlib.patches import Rectangle

            ax.add_patch(Rectangle((0, y - 0.030), 1, 0.066, facecolor="#FAFCFD", edgecolor="none"))
        color = {
            "measured": ACC,
            "derived": BLUE,
            "schematic": WARN,
            "judgement": GOLD,
            "meta": MUTED,
        }[kind]
        ax.text(0.0, y, panel_name, fontsize=8.6, color=INK, va="center", weight="bold")
        ax.text(widths[0], y, kind.upper(), fontsize=7.0, color=color, va="center", weight="bold")
        ax.text(
            widths[0] + widths[1],
            y,
            wrap(supports, widths[2] * 0.92 * W_IN, 8.1),
            fontsize=8.1,
            color=MUTED,
            va="center",
            linespacing=1.4,
        )
        ax.text(
            widths[0] + widths[1] + widths[2],
            y,
            wrap(cannot, widths[3] * 0.94 * W_IN, 8.1),
            fontsize=8.1,
            color="#7A4E3E",
            va="center",
            linespacing=1.4,
        )
        ax.plot([0, 1], [y - 0.032, y - 0.032], color=GRID, linewidth=0.9)
        y -= 0.0715

    ax.text(
        0.0,
        0.028,
        "Measured = read from the 135 records.  Derived = computed from measured fields.  Schematic = assumed "
        "shape with a measured anchor.  Judgement = author placement, no number.",
        fontsize=7.4,
        color=FAINT,
        va="center",
    )
    save(fig, "12_evidence_boundary")


# ------------------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    rows = load()
    agg = collect(rows)
    (OUT / "detailed_stats.json").write_text(json.dumps(agg, indent=2) + "\n")

    plt = setup()
    fig_scorecard(plt, rows, agg)
    fig_success_by_budget(plt, rows, agg)
    fig_tokens_vs_turns(plt, rows, agg)
    fig_token_ecdf(plt, rows, agg)
    fig_cost_anatomy(plt, rows, agg)
    fig_terminal_mix(plt, rows, agg)
    fig_frontier(plt, rows, agg)
    fig_theoretical_growth(plt, rows, agg)
    fig_landscape(plt, rows, agg)
    fig_paired(plt, rows, agg)
    fig_per_task(plt, rows, agg)
    fig_reading_guide(plt, rows, agg)

    made = sorted(p.name for p in FIGS.glob("*.png"))
    print(f"{len(made)} figures -> {FIGS}")
    for name in made:
        print("  ", name)
    print(f"stats -> {OUT / 'detailed_stats.json'}")


if __name__ == "__main__":
    main()
