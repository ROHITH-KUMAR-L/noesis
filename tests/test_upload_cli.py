"""Upload an already-finished local run without retraining it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from memory_rl.controller import tracking


def finished_run(tmp_path: Path) -> Path:
    run = tmp_path / "results" / "demo" / "pilot" / "ppo_cache_lam1_s0_pilot"
    run.mkdir(parents=True)
    (run / "best.pt").write_bytes(b"not-a-real-checkpoint")
    (run / "last.pt").write_bytes(b"not-a-real-checkpoint")
    (run / "history.json").write_text(
        json.dumps({"meta": {"variant": "cache", "lam": 1.0}, "history": []})
    )
    (run / "metrics.csv").write_text("update,train_success\n1,0.5\n")
    return run


def test_upload_cli_pushes_existing_controller_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = finished_run(tmp_path)
    calls: dict[str, Any] = {}

    def fake_push(out: Any, **kwargs: Any) -> str:
        calls["out"] = Path(out)
        calls.update(kwargs)
        return "https://huggingface.co/rohithkumarl/noesis"

    monkeypatch.setattr(tracking, "push_run", fake_push)
    code = tracking.main([
        "--run", str(run), "--repo", "rohithkumarl/noesis", "--token", "test-token",
    ])
    assert code == 0
    assert calls["out"] == run
    assert calls["repo_id"] == "rohithkumarl/noesis"
    assert calls["private"] is False
    assert calls["token"] == "test-token"
    assert calls["meta"] == {"variant": "cache", "lam": 1.0}


def test_upload_cli_requires_a_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = finished_run(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="HF_TOKEN"):
        tracking.main(["--run", str(run)])


def test_upload_cli_refuses_a_missing_run(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="history.json"):
        tracking.main([
            "--run", str(tmp_path / "missing"), "--token", "test-token",
        ])
