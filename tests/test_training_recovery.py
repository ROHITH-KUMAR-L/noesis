"""Cheap real PPO updates with deterministic test fixtures; no remote LLM calls."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from memory_rl.controller import train as training  # noqa: E402
from memory_rl.controller.policy import load_checkpoint  # noqa: E402
from memory_rl.controller.ppo import PPOConfig  # noqa: E402


def config(out: Path, **kwargs: Any) -> training.TrainConfig:
    return training.TrainConfig(
        llm="unit-test",
        updates=2, validate_every=1, valid_tasks=2, calibration_tasks=2,
        tokenizer="tiktoken:o200k_base", out=str(out), workers=2, **kwargs,
    )  # fmt: skip


PPO = PPOConfig(episodes_per_update=2, epochs=1, minibatch_size=16)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA hardware unavailable",
    )),
])
def test_validation_crash_preserves_update_and_resume_matches_uninterrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str,
) -> None:
    torch.set_num_threads(1)
    baseline = training.train(
        config(tmp_path / "baseline", device=device), PPO, log=lambda *_: None,
    )
    cfg = config(tmp_path / "interrupted", device=device)
    original = training.evaluate_policy

    def fail_validation(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("injected validation failure")

    monkeypatch.setattr(training, "evaluate_policy", fail_validation)
    with pytest.raises(RuntimeError, match="injected validation"):
        training.train(cfg, PPO, log=lambda *_: None)

    run = next((tmp_path / "interrupted").iterdir())
    assert (run / "last.pt").is_file(), "updated policy must survive failed validation"
    recovery = torch.load(run / "recovery.pt", weights_only=False)
    assert recovery["update"] == 1
    assert recovery["pending_validation"] is True
    assert recovery["optimizer"]["state"], "Adam state must be saved, not just weights"
    assert json.loads((run / "history.json").read_text())["history"][0]["update"] == 1

    monkeypatch.setattr(training, "evaluate_policy", original)
    events: list[str] = []
    resumed = training.train(replace(cfg, resume=True), PPO, log=events.append)
    assert any("resume" in event for event in events)
    assert not any('"phase": "calibration"' in event for event in events)
    expected_net, _ = load_checkpoint(baseline)
    actual_net, _ = load_checkpoint(resumed)
    for key, expected in expected_net.state_dict().items():
        assert torch.equal(actual_net.state_dict()[key], expected), key
    rows = json.loads((run / "history.json").read_text())["history"]
    assert [row["update"] for row in rows] == [1, 2]
    assert all("valid_objective" in row for row in rows)


def test_existing_run_requires_resume_and_completed_resume_does_not_collect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    cfg = config(tmp_path)
    best = training.train(cfg, PPO, log=lambda *_: None)
    with pytest.raises(ValueError, match="resume"):
        training.train(cfg, PPO, log=lambda *_: None)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("completed resume must not repeat calibration or training")

    monkeypatch.setattr(training, "collect", forbidden)
    assert training.train(replace(cfg, resume=True), PPO, log=lambda *_: None) == best
    with pytest.raises(ValueError, match="mismatch"):
        training.train(replace(cfg, resume=True, keep_bias=9), PPO, log=lambda *_: None)


@pytest.mark.parametrize("field", ["updates", "validate_every", "valid_tasks", "workers",
                                  "calibration_tasks"])
def test_invalid_config_fails_before_environment_creation(
    field: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("invalid config reached environment initialization")

    monkeypatch.setattr(training, "build_env", forbidden)
    overrides: dict[str, Any] = {field: 0}
    with pytest.raises(ValueError, match=field):
        training.train(replace(config(tmp_path), **overrides), PPO)


def test_training_reports_every_phase_and_update(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    events: list[str] = []
    best = training.train(config(tmp_path), PPO, log=events.append)
    phases = {json.loads(event).get("phase") for event in events}
    assert {"calibration", "rollout", "optimization", "checkpoint", "validation"} <= phases
    rows = json.loads((best.parent / "history.json").read_text())["history"]
    assert len(rows) == 2
    assert all(row["update_s"] > 0 for row in rows)
    assert json.loads((best.parent / "status.json").read_text())["phase"] == "complete"


def test_invalid_ppo_fails_before_environment_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("invalid PPO config reached environment initialization")

    monkeypatch.setattr(training, "build_env", forbidden)
    with pytest.raises(ValueError, match="episodes_per_update"):
        training.train(config(tmp_path), replace(PPO, episodes_per_update=0))


def test_unsupported_episode_capacity_fails_before_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.fakes import ContractEnv

    env = ContractEnv()
    env.max_steps = 65
    monkeypatch.setattr(training, "build_env", lambda *_: env)
    with pytest.raises(ValueError, match="capacity"):
        training.train(config(tmp_path), PPO, log=lambda *_: None)


def test_resume_rejects_changed_environment_step_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    cfg = config(tmp_path)
    training.train(cfg, PPO, log=lambda *_: None)
    original = training.build_env

    def changed(*args: Any, **kwargs: Any) -> Any:
        env = original(*args, **kwargs)
        env.max_steps += 1
        return env

    monkeypatch.setattr(training, "build_env", changed)
    with pytest.raises(ValueError, match="mismatch"):
        training.train(replace(cfg, resume=True), PPO, log=lambda *_: None)


def test_float32_overflow_bias_rejected_before_paid_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("invalid float32 bias reached environment/calibration")

    monkeypatch.setattr(training, "build_env", forbidden)
    with pytest.raises(ValueError, match="float32"):
        training.train(replace(config(tmp_path), keep_bias=1e40), PPO)


def test_resume_rejects_changed_task_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    cfg = config(tmp_path)
    training.train(cfg, PPO, log=lambda *_: None)
    original = training.build_env

    def changed(*args: Any, **kwargs: Any) -> Any:
        env = original(*args, **kwargs)
        task_ids = env.task_ids
        monkeypatch.setattr(env, "task_ids", lambda split: list(task_ids(split))[1:])
        return env

    monkeypatch.setattr(training, "build_env", changed)
    with pytest.raises(ValueError, match="mismatch"):
        training.train(replace(cfg, resume=True), PPO, log=lambda *_: None)


def test_resume_rejects_changed_numerical_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    cfg = config(tmp_path)
    training.train(cfg, PPO, log=lambda *_: None)
    monkeypatch.setattr(np, "__version__", "changed-runtime")
    with pytest.raises(ValueError, match="mismatch"):
        training.train(replace(cfg, resume=True), PPO, log=lambda *_: None)


def test_save_failure_preserves_previous_atomic_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from memory_rl.controller.persistence import save_torch

    path = tmp_path / "recovery.pt"
    save_torch(path, {"update": 1})
    original_bytes = path.read_bytes()

    def fail_after_partial_write(data: Any, handle: Any) -> None:
        handle.write(b"partial broken checkpoint")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail_after_partial_write)
    with pytest.raises(OSError, match="disk full"):
        save_torch(path, {"update": 2})
    assert path.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [path]


def test_exclusive_run_lock_rejects_second_writer(tmp_path: Path) -> None:
    from memory_rl.controller.persistence import run_lock

    with run_lock(tmp_path):
        with pytest.raises(ValueError, match="another training"):
            with run_lock(tmp_path):
                pytest.fail("second writer acquired run")


def test_interrupted_rollout_resumes_without_repeating_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    cfg = config(tmp_path)
    original = training.collect

    def failed_rollout(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("injected rollout failure")

    monkeypatch.setattr(training, "collect", failed_rollout)
    with pytest.raises(RuntimeError, match="rollout failure"):
        training.train(cfg, PPO, log=lambda *_: None)
    run = next(tmp_path.iterdir())
    assert torch.load(run / "recovery.pt", weights_only=False)["update"] == 0
    monkeypatch.setattr(training, "collect", original)
    events: list[str] = []
    assert training.train(replace(cfg, resume=True), PPO, log=events.append).exists()
    assert not any('"phase": "calibration"' in event for event in events)


def test_committed_update_survives_failure_exporting_deployable_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    cfg = config(tmp_path)
    original = training.save_checkpoint

    def fail_export(path: Any, net: Any, meta: dict[str, Any]) -> None:
        if meta["update"] == 1:
            raise OSError("injected deployment export failure")
        original(path, net, meta)

    monkeypatch.setattr(training, "save_checkpoint", fail_export)
    with pytest.raises(OSError, match="export failure"):
        training.train(cfg, PPO, log=lambda *_: None)
    run = next(tmp_path.iterdir())
    assert torch.load(run / "recovery.pt", weights_only=False)["update"] == 1
    monkeypatch.setattr(training, "save_checkpoint", original)
    events: list[str] = []
    assert training.train(replace(cfg, resume=True), PPO, log=events.append).exists()
    assert not any('"phase": "rollout", "update": 1,' in event for event in events)


def test_heartbeat_exposes_long_running_phase_without_waiting_for_episode_end(
    tmp_path: Path,
) -> None:
    from memory_rl.controller.progress import Progress

    heartbeat = threading.Event()

    def record(message: str) -> None:
        if json.loads(message).get("heartbeat"):
            heartbeat.set()

    with Progress(tmp_path, record, interval=0.01) as progress:
        progress.emit("rollout", update=3)
        assert heartbeat.wait(timeout=2)
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["phase"] == "rollout" and status["update"] == 3
    assert not progress.thread.is_alive()


def test_upload_failure_keeps_local_result_and_retry_does_not_retrain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    cfg = config(tmp_path, hf_repo="test/not-a-real-repo")

    def failed_upload(*args: Any, **kwargs: Any) -> str:
        raise OSError("injected hub failure")

    monkeypatch.setattr(training, "push_run", failed_upload)
    with pytest.raises(OSError, match="hub failure"):
        training.train(cfg, PPO, log=lambda *_: None)
    run = next(tmp_path.iterdir())
    assert (run / "best.pt").exists() and (run / "metrics.csv").exists()

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("upload retry performed more training")

    monkeypatch.setattr(training, "collect", forbidden)
    monkeypatch.setattr(training, "push_run", lambda *a, **k: "https://example.invalid")
    assert training.train(replace(cfg, resume=True), PPO, log=lambda *_: None).exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware unavailable")
def test_cuda_sampling_optimizer_and_recovery(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    cfg = config(tmp_path, device="cuda")
    best = training.train(cfg, PPO, log=lambda *_: None)
    state = torch.load(best.parent / "recovery.pt", weights_only=False)
    assert state["meta"]["device"] == "cuda"
    assert all(tensor.device.type == "cuda" for tensor in state["network"].values())
    assert training.train(replace(cfg, resume=True), PPO, log=lambda *_: None) == best


@pytest.mark.parametrize("overrides", [
    {"context_limit": -1}, {"valid_start": -1}, {"overflow_penalty": -0.5},
    {"overflow_penalty": float("nan")},
])
def test_invalid_budget_or_overflow_penalty_rejected_before_env(
    overrides: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("invalid budget config reached environment initialization")

    monkeypatch.setattr(training, "build_env", forbidden)
    with pytest.raises(ValueError, match=next(iter(overrides))):
        training.train(replace(config(tmp_path), **overrides), PPO)


def test_context_limit_and_overflow_penalty_reach_checkpoint_and_block_resume(
    tmp_path: Path,
) -> None:
    torch.set_num_threads(1)
    cfg = config(tmp_path, context_limit=3000, overflow_penalty=0.5)
    best = training.train(cfg, PPO, log=lambda *_: None)
    _, meta = load_checkpoint(best)
    assert meta["context_limit_tokens"] == 3000
    assert meta["loop"]["context_limit_tokens"] == 3000
    assert meta["overflow_penalty"] == 0.5
    with pytest.raises(ValueError, match="mismatch"):
        training.train(replace(cfg, context_limit=3500, resume=True), PPO, log=lambda *_: None)
    with pytest.raises(ValueError, match="mismatch"):
        training.train(replace(cfg, overflow_penalty=0.0, resume=True), PPO, log=lambda *_: None)


def test_cli_passes_context_limit_and_overflow_penalty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_train(cfg: training.TrainConfig, ppo: PPOConfig, **_: Any) -> Path:
        seen["cfg"] = cfg
        return Path("best.pt")

    monkeypatch.setattr(training, "train", fake_train)
    training.main(["--context-limit", "4000", "--overflow-penalty", "0.5", "--valid-start", "30"])
    assert seen["cfg"].valid_start == 30
    assert seen["cfg"].context_limit == 4000
    assert seen["cfg"].overflow_penalty == 0.5


def test_valid_start_selects_a_disjoint_validation_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.fakes import ContractEnv

    env = ContractEnv()
    seen: list[str] = []
    original = training.run_episodes

    def spy(factories: Any, task_ids: Any, *args: Any, **kwargs: Any) -> Any:
        seen.extend(task_ids)
        return original(factories, task_ids, *args, **kwargs)

    monkeypatch.setattr(training, "build_env", lambda *_: env)
    monkeypatch.setattr(training, "run_episodes", spy)
    torch.set_num_threads(1)
    training.train(config(tmp_path, valid_start=1), PPO, log=lambda *_: None)
    valid = list(env.task_ids("valid"))
    assert valid[0] not in seen
    assert valid[1] in seen
