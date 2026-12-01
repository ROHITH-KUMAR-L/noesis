"""Measure the demo's edge-case scenarios and write ``demo/scenarios.json``.

Every entry is a real pair of episodes produced by the same harness the web API
serves, so the guided tour cannot drift from the code. Regenerate after any
change to the toy environment, policies, checkpoints or pricing profiles:

    python scripts/build_demo_scenarios.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from memory_rl.baselines import build_baseline
from memory_rl.controller.policy import load_policy
from memory_rl.cost import CacheAwareCostMeter, get_profile
from memory_rl.envs.agent_loop import AgentEpisode, build_env, build_loop_config
from memory_rl.llm.mock import ScriptedKeyHuntLLM
from memory_rl.memory import TiktokenTokenizer
from memory_rl.web.app import ROOT, _checkpoints

OUT = ROOT / "demo" / "scenarios.json"
TASKS = 40
#: Two policies per candidate; the runner picks the first task exhibiting the
#: property named in ``wanted``.
CANDIDATES: list[dict[str, Any]] = [
    {
        "id": "overflow",
        "title": "Full history overflows the budget",
        "question": "What happens when nothing is ever pruned?",
        "wanted": "left:context_overflow,right:success",
        "left": ("full_history", None, None),
        "right": ("obs_masking", 2, None),
    },
    {
        "id": "lost_key",
        "title": "A blind window forgets the key",
        "question": "Is dropping the oldest turns always safe?",
        "wanted": "left:step_limit,right:success",
        "left": ("sliding_window", 2, None),
        "right": ("cadoc_rule", 2, None),
    },
    {
        "id": "cache_tax",
        "title": "Fewer tokens, bigger bill",
        "question": "Does a shorter prompt always cost less?",
        "wanted": "left:success,right:success",
        "left": ("full_history", None, None),
        "right": ("obs_masking", 2, None),
    },
    {
        "id": "forced_edit",
        "title": "A learned policy that edits too much",
        "question": "What does the token-reward controller do when it edits?",
        "wanted": "left:success,right:success",
        "left": ("ppo_token", None, "token"),
        "right": ("ppo_cache", None, "cache"),
    },
]


def _checkpoint_name(variant: str | None, checkpoints: dict[str, Path]) -> str | None:
    if not variant:
        return None
    return next(n for n in checkpoints if n.startswith(f"ppo_{variant}_"))


def _policy(spec: tuple[str, Any, str | None], checkpoints: dict[str, Path]) -> Any:
    method, knob, variant = spec
    name = _checkpoint_name(variant, checkpoints)
    if name:
        return load_policy(checkpoints[name])
    return build_baseline(method, knob)


def main() -> int:
    checkpoints = _checkpoints()
    tokenizer = TiktokenTokenizer("o200k_base")
    profile = get_profile("anthropic-sonnet-5-5")
    env = build_env("toy")
    loop = build_loop_config("toy")
    task_ids = list(env.task_ids("valid"))[:TASKS]

    def run(task_id: str, spec: tuple[str, Any, str | None]) -> dict[str, Any]:
        method, knob, _ = spec
        episode = AgentEpisode(
            env, task_id, seed=0, llm=ScriptedKeyHuntLLM(),
            meter=CacheAwareCostMeter(profile), tokenizer=tokenizer,
            profile=profile, compressor=getattr(_policy(spec, checkpoints), "compressor", None),
            config=loop, split="valid",
        )  # fmt: skip
        episode.run(_policy(spec, checkpoints))
        record = episode.record(method=method, knob=str(knob))
        return {
            "method": method,
            "knob": knob,
            "success": record["success"],
            "terminal_reason": record["terminal_reason"],
            "cost": record["total_cost"],
            "edits": record["edits"],
            "turns": len(episode.turns),
        }

    scenarios = []
    for candidate in CANDIDATES:
        want = dict(part.split(":", 1) for part in candidate["wanted"].split(","))
        for task_id in task_ids:
            left = run(task_id, candidate["left"])
            if left["terminal_reason"] != want["left"]:
                continue
            right = run(task_id, candidate["right"])
            if right["terminal_reason"] != want["right"]:
                continue
            if candidate["id"] == "cache_tax" and not right["cost"] > left["cost"]:
                continue
            if candidate["id"] == "forced_edit" and not left["edits"] > right["edits"]:
                continue
            scenarios.append(
                {
                    "id": candidate["id"],
                    "title": candidate["title"],
                    "question": candidate["question"],
                    "task_id": task_id,
                    "profile": profile.name,
                    "left": {
                        "method": left["method"],
                        "knob": left["knob"],
                        "checkpoint": _checkpoint_name(candidate["left"][2], checkpoints),
                    },
                    "right": {
                        "method": right["method"],
                        "knob": right["knob"],
                        "checkpoint": _checkpoint_name(candidate["right"][2], checkpoints),
                    },
                    "measured": {"left": left, "right": right},
                }
            )
            break
        else:
            raise SystemExit(f"no task reproduced scenario {candidate['id']!r}")

    OUT.write_text(json.dumps(scenarios, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(scenarios)} scenarios)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
