"""Early stopping must be measured on validation and must survive resume."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from memory_rl.controller import train as training  # noqa: E402
from memory_rl.controller.persistence import save_torch  # noqa: E402
from memory_rl.controller.ppo import PPOConfig  # noqa: E402


def config(out: Path, **kwargs: Any) -> training.TrainConfig:
    defaults: dict[str, Any] = dict(
        llm="unit-test",
        updates=2, validate_every=1, valid_tasks=2, calibration_tasks=2,
        tokenizer="tiktoken:o200k_base", out=str(out), workers=2,
    )
    defaults.update(kwargs)
    return training.TrainConfig(**defaults)


PPO = PPOConfig(episodes_per_update=2, epochs=1, minibatch_size=16)
CONSTANT = {"success": 0.5, "objective": 0.0, "real_cost": 0.0, "edits": 0.0}


def constant_validation(*args: Any, **kwargs: Any) -> dict[str, float]:
    del args, kwargs
    return dict(CONSTANT)


def history(best: Path) -> list[dict[str, Any]]:
    return json.loads((best.parent / "history.json").read_text())["history"]


def test_patience_stops_after_consecutive_non_improving_validations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    monkeypatch.setattr(training, "evaluate_policy", constant_validation)
    best = training.train(
        config(tmp_path, updates=6, validate_every=1, patience=2),
        PPO, log=lambda *_: None,
    )
    rows = history(best)
    # Update 1 establishes the best; updates 2 and 3 do not improve and stop it.
    assert [row["update"] for row in rows] == [1, 2, 3]
    assert rows[-1]["stale_validations"] == 2
    assert rows[-1]["early_stop"] is True
    assert (best.parent / "best.pt").is_file()
    recovery = torch.load(best.parent / "recovery.pt", weights_only=False)
    assert recovery["stopped"] is True


def test_early_stop_event_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    monkeypatch.setattr(training, "evaluate_policy", constant_validation)
    events: list[str] = []
    training.train(
        config(tmp_path, updates=4, validate_every=1, patience=1),
        PPO, log=events.append,
    )
    phases = [json.loads(event).get("phase") for event in events]
    assert "early_stop" in phases
    status = json.loads(next(tmp_path.iterdir()).joinpath("status.json").read_text())
    assert status["phase"] == "complete"


def test_resuming_an_early_stopped_run_does_not_train_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    monkeypatch.setattr(training, "evaluate_policy", constant_validation)
    cfg = config(tmp_path, updates=6, validate_every=1, patience=1)
    best = training.train(cfg, PPO, log=lambda *_: None)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("an early-stopped run must not collect more rollouts")

    monkeypatch.setattr(training, "collect", forbidden)
    assert training.train(replace(cfg, resume=True), PPO, log=lambda *_: None) == best
    assert [row["update"] for row in history(best)] == [1, 2]


def test_patience_zero_keeps_running_every_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    monkeypatch.setattr(training, "evaluate_policy", constant_validation)
    best = training.train(
        config(tmp_path, updates=3, validate_every=1, patience=0),
        PPO, log=lambda *_: None,
    )
    assert [row["update"] for row in history(best)] == [1, 2, 3]


def test_resume_accepts_recovery_written_before_patience_existed(
    tmp_path: Path,
) -> None:
    torch.set_num_threads(1)
    cfg = config(tmp_path)
    best = training.train(cfg, PPO, log=lambda *_: None)
    recovery = best.parent / "recovery.pt"
    state = torch.load(recovery, weights_only=False)
    state.pop("stale", None)
    state.pop("stopped", None)
    save_torch(recovery, state)
    assert training.train(replace(cfg, resume=True), PPO, log=lambda *_: None) == best


def test_invalid_patience_fails_before_environment_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("invalid patience reached environment initialization")

    monkeypatch.setattr(training, "build_env", forbidden)
    with pytest.raises(ValueError, match="patience"):
        training.train(replace(config(tmp_path), patience=-1), PPO)
