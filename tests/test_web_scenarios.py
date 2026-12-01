"""The guided demo scenarios must point at real tasks, policies and checkpoints."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi", reason="optional extra [web] not installed")

from fastapi.testclient import TestClient  # noqa: E402

from memory_rl.web.app import SCENARIOS, app  # noqa: E402


def test_scenarios_endpoint_returns_measured_runs() -> None:
    payload = TestClient(app).get("/api/scenarios").json()["scenarios"]
    assert payload, "run scripts/build_demo_scenarios.py"
    for scenario in payload:
        left, right = scenario["measured"]["left"], scenario["measured"]["right"]
        assert left["terminal_reason"] and right["terminal_reason"]
        assert left["cost"] >= 0 and right["cost"] >= 0
        for side in ("left", "right"):
            assert scenario[side]["method"] in {
                "full_history",
                "sliding_window",
                "obs_masking",
                "threshold_compaction",
                "cadoc_rule",
                "random",
                "ppo_cache",
                "ppo_token",
            }


def test_scenarios_use_validation_tasks_served_by_the_api() -> None:
    client = TestClient(app)
    tasks = {task["id"] for task in client.get("/api/meta").json()["tasks"]}
    payload = json.loads(SCENARIOS.read_text())
    assert {scenario["task_id"] for scenario in payload} <= tasks


def test_scenario_checkpoints_exist() -> None:
    client = TestClient(app)
    known = {c["id"] for c in client.get("/api/meta").json()["checkpoints"]}
    for scenario in json.loads(SCENARIOS.read_text()):
        for side in ("left", "right"):
            checkpoint = scenario[side].get("checkpoint")
            assert checkpoint is None or checkpoint in known
