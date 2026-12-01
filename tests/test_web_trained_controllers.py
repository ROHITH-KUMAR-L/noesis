"""The real (ALFWorld) controllers are served alongside the toy demo policies."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi", reason="optional extra [web] not installed")

from fastapi.testclient import TestClient  # noqa: E402

from memory_rl.web.app import app


def test_training_runs_expose_recorded_validation_rows() -> None:
    runs = TestClient(app).get("/api/training-runs").json()["runs"]
    assert runs
    for run in runs:
        assert run["updates"] >= 1
        assert run["best"] is not None
        assert 0.0 <= run["best"]["success"] <= 1.0
        assert run["best"]["edits"] >= 0.0
        assert run["rows"][0]["update"] >= 1


def test_alfworld_controllers_are_offered_with_provenance() -> None:
    checkpoints = TestClient(app).get("/api/meta").json()["checkpoints"]
    alfworld = [c for c in checkpoints if c.get("env") == "alfworld"]
    assert alfworld, "the published controllers should be selectable"
    for checkpoint in alfworld:
        assert "Qwen" in str(checkpoint["llm"])
        assert checkpoint["schema_version"] == "memory-ctrl-v2-128"


def test_alfworld_controller_runs_zero_shot_without_editing() -> None:
    client = TestClient(app)
    meta = client.get("/api/meta").json()
    checkpoint = next(c["id"] for c in meta["checkpoints"] if c.get("env") == "alfworld")
    task = meta["tasks"][0]["id"]
    record = client.post(
        "/api/episode",
        json={"task_id": task, "method": "ppo_cache", "checkpoint": checkpoint},
    ).json()["record"]
    # Out of distribution, it behaves like full history: no edits.
    assert record["edits"] == 0
