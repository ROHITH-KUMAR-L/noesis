"""Live ALFWorld API: explicit start, safe validation scope, progress and errors."""

from __future__ import annotations

import threading

import pytest

pytest.importorskip("fastapi")
try:
    import httpx2  # noqa: F401
except ModuleNotFoundError:
    pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from memory_rl.web import app as web  # noqa: E402
from memory_rl.web.live import JobStore  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web, "task_catalog", lambda: {"valid-0000": "valid/game"})
    monkeypatch.setattr(web, "checkpoint_catalog", lambda _: {
        "trained": {"meta": {"variant": "cache", "env": "alfworld"}, "path": "local"},
    })
    monkeypatch.setattr(web.LLMConfig, "from_env", lambda: object())
    monkeypatch.setattr(web, "jobs", JobStore())
    return TestClient(web.app)


def test_health_does_not_require_model_or_dataset() -> None:
    result = TestClient(web.app).get("/api/health")
    assert result.status_code == 200
    assert result.json()["environment"] == "alfworld"


def test_browsing_meta_does_not_start_inference(client, monkeypatch) -> None:
    monkeypatch.setattr(web.LLMConfig, "from_env", lambda: type("Config", (), {"model": "Qwen"})())
    monkeypatch.setattr(web, "run_episode", lambda *args: pytest.fail("unexpected inference"))
    data = client.get("/api/meta").json()
    assert data["env"] == "alfworld"
    assert data["tasks"] == [{"id": "valid-0000", "label": "Validation task 1 · Household task"}]


def test_unknown_task_and_checkpoint_cannot_start_inference(client) -> None:
    assert client.post("/api/episodes", json={
        "task_id": "test/secret", "checkpoint": "trained",
    }).status_code == 404
    assert client.post("/api/episodes", json={
        "task_id": "valid-0000", "checkpoint": "../../file",
    }).status_code == 404


def test_start_publish_cancel_and_no_simultaneous_environment(client, monkeypatch) -> None:
    entered, release = threading.Event(), threading.Event()

    def execute(request, artifact, task, config, publish, cancelled):
        publish({"turns": [{"turn": 0, "llm_text": "Action: look"}]})
        entered.set()
        assert release.wait(5)
        return {"record": None}

    monkeypatch.setattr(web, "run_episode", execute)
    payload = {"task_id": "valid-0000", "checkpoint": "trained"}
    response = client.post("/api/episodes", json=payload)
    assert response.status_code == 202
    key = response.json()["id"]
    try:
        assert entered.wait(5)
        assert client.get(f"/api/episodes/{key}").json()["turns"]
        assert client.get(f"/api/episodes/{key}").json()["mode"] == "trained"
        assert client.post("/api/episodes", json=payload).status_code == 409
        assert client.delete(f"/api/episodes/{key}").status_code == 202
    finally:
        release.set()
        web.jobs.wait(key, 5)
    assert client.get(f"/api/episodes/{key}").json()["status"] == "cancelled"


def test_missing_setup_is_explicit_503(client, monkeypatch) -> None:
    monkeypatch.setattr(web, "checkpoint_catalog", lambda _: {})
    result = client.get("/api/meta")
    assert result.status_code == 503
    assert "ALFWorld demo is not configured" in result.json()["detail"]


def test_start_with_missing_dataset_returns_actionable_503(client, monkeypatch) -> None:
    def missing():
        raise RuntimeError("dataset unavailable")
    monkeypatch.setattr(web, "task_catalog", missing)
    result = client.post("/api/episodes", json={
        "task_id": "valid-0000", "checkpoint": "trained",
    })
    assert result.status_code == 503
    assert "ALFWORLD_DATA" in result.json()["detail"]
