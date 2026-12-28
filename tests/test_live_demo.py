"""Live demo contracts; network/ALFWorld dependencies are injected only in tests."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")


def test_only_alfworld_checkpoints_are_listed(tmp_path: Path) -> None:
    import json

    from memory_rl.web.live import checkpoint_catalog

    for name, env in (("real", "alfworld"), ("unrelated", "other")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "best.pt").touch()
        (folder / "history.json").write_text(json.dumps({"meta": {"env": env}}))
    assert list(checkpoint_catalog(tmp_path)) == ["real"]


def test_checkpoint_identity_mismatch_is_not_silently_accepted() -> None:
    from memory_rl.web.live import validate_identity

    meta = {
        "env": "alfworld", "llm": "openai-compatible:Qwen/model",
        "tokenizer": "hf:Qwen/model@abc", "profile": "local-vllm-illustrative",
        "loop": {"context_limit_tokens": 6000},
    }
    validate_identity(meta, "Qwen/model", "hf:Qwen/model@abc")
    with pytest.raises(ValueError, match="model"):
        validate_identity(meta, "different/model", "hf:Qwen/model@abc")
    with pytest.raises(ValueError, match="tokenizer"):
        validate_identity(meta, "Qwen/model", "hf:Qwen/model@different")


def test_live_inference_refuses_nonlocal_paid_endpoints() -> None:
    from memory_rl.llm.backend import LLMConfig
    from memory_rl.web.live import validate_local_endpoint

    validate_local_endpoint(LLMConfig("http://127.0.0.1:8001/v1", "secret", "Qwen"))
    with pytest.raises(ValueError, match="loopback"):
        validate_local_endpoint(LLMConfig("https://api.example.com/v1", "secret", "Qwen"))


def test_pricing_changes_are_rejected_against_the_training_snapshot() -> None:
    from dataclasses import replace

    from memory_rl.cost import get_profile
    from memory_rl.web.live import validate_profile

    profile = get_profile("local-vllm-illustrative")
    meta = {"profile_config": profile.to_dict()}
    validate_profile(meta, profile)
    with pytest.raises(ValueError, match="pricing"):
        validate_profile(meta, replace(profile, cache_read_multiplier=0.9))


def test_jobs_publish_progress_reject_overlap_and_allow_cancel() -> None:
    from memory_rl.web.live import JobStore

    entered, release = threading.Event(), threading.Event()

    def execute(publish, cancelled):
        publish({"turns": [{"turn": 0, "llm_text": "Action: look"}]})
        entered.set()
        assert release.wait(5)
        return {"cancelled": cancelled.is_set()}

    jobs = JobStore()
    job = jobs.start(execute)
    try:
        assert entered.wait(5)
        assert jobs.get(job)["turns"][0]["llm_text"] == "Action: look"
        later = jobs.get(job, since=1)
        assert later["turns"] == [] and later["turns_from"] == 1
        with pytest.raises(RuntimeError, match="running"):
            jobs.start(execute)
        jobs.cancel(job)
    finally:
        release.set()
        jobs.wait(job, timeout=5)
    assert jobs.get(job)["status"] == "cancelled"


def test_failed_job_is_not_reported_as_a_success() -> None:
    from memory_rl.web.live import JobStore

    def execute(publish, cancelled):
        raise ConnectionError("private credential must not be returned")

    jobs = JobStore()
    job = jobs.start(execute)
    jobs.wait(job, timeout=5)
    result = jobs.get(job)
    assert result["status"] == "error"
    assert "ConnectionError" in result["error"]
    assert "credential" not in result["error"]


def test_unknown_jobs_and_request_extras_are_rejected() -> None:
    from pydantic import ValidationError

    from memory_rl.web.live import JobStore, LiveRequest

    with pytest.raises(KeyError):
        JobStore().get("missing")
    with pytest.raises(ValidationError):
        LiveRequest.model_validate({"task_id": "t", "checkpoint": "c", "method": "arbitrary"})


@pytest.mark.parametrize("first_usage", [False, True])
@pytest.mark.parametrize("mode", ["trained", "balanced_exploration"])
def test_live_runner_uses_loaded_weights_and_cleans_up_with_missing_usage(
    tmp_path, monkeypatch, first_usage, mode,
) -> None:
    from dataclasses import replace
    torch = pytest.importorskip("torch")
    from memory_rl.controller.policy import ControllerNet, NetConfig, save_checkpoint
    from memory_rl.cost import get_profile
    from memory_rl.envs.agent_loop import LoopConfig
    from memory_rl.llm.backend import LLMConfig
    from memory_rl.memory import TestTokenizer
    from memory_rl.web import live
    from tests.fakes import ContractEnv, FixtureLLM

    env = ContractEnv()
    class Responses(FixtureLLM):
        calls = 0

        def generate(self, messages, *, max_tokens, stop=()):
            self.calls += 1
            response = super().generate(messages, max_tokens=max_tokens)
            return replace(response, usage={"completion_tokens": 10}
                           if first_usage and self.calls == 1 else {})

    seen_configs = []

    def backend(config):
        seen_configs.append(config)
        return Responses()

    monkeypatch.setattr(live, "build_env", lambda *a, **kw: env)
    monkeypatch.setattr(live, "HFTokenizer", lambda *a, **kw: TestTokenizer(name="hf:fixture@abc"))
    monkeypatch.setattr(live, "OpenAICompatibleBackend", backend)
    meta = {
        "env": "alfworld", "llm": "openai-compatible:fixture",
        "tokenizer": "hf:fixture@abc", "profile": "local-vllm-illustrative",
        "loop": LoopConfig(context_limit_tokens=100_000).to_dict(),
        "variant": "cache", "env_max_steps": 12,
        "profile_config": get_profile("local-vllm-illustrative").to_dict(),
    }
    path = tmp_path / "best.pt"
    torch.manual_seed(0)
    save_checkpoint(path, ControllerNet(NetConfig(no_edit_bias=100)), meta)
    snapshots: list[dict[str, Any]] = []
    result = live.run_episode(
        live.LiveRequest(task_id="valid-0000", checkpoint="trained", mode=mode),
        {"path": path}, "valid/fixture-0",
        LLMConfig("http://127.0.0.1:8001/v1", "secret", "fixture"),
        snapshots.append, threading.Event(),
    )
    assert env.closed
    assert result["record"]["success"]
    assert result["record"]["edits"] == 0
    assert result["record"]["task_id"] == "valid-0000"
    assert result["record"]["decision_mode"] == mode
    assert result["record"]["method"] == (
        "ppo_cache" if mode == "trained" else "balanced_exploration_cache"
    )
    assert all(turn["decision_source"] == "trained_controller" for turn in result["turns"])
    assert result["turns"][-1]["provider_usage"] is None
    assert result["turns"][1]["provider_usage"] is None
    assert bool(result["turns"][0]["provider_usage"]) is first_usage
    assert seen_configs[0].max_retries == 0
    assert any(snapshot.get("phase") == "waiting_for_qwen" for snapshot in snapshots)
    for turn in result["turns"]:
        assert turn["total_prompt_tokens"] == turn["fixed_prompt_tokens"] + turn["memory_tokens"]
        assert turn["p_edit"] is None or 0.0 <= turn["p_edit"] <= 1.0
        assert turn["truncated"] is False
        assert turn["llm_latency_s"] >= 0.0


def test_task_type_labels_alfworld_categories_only() -> None:
    from memory_rl.web.live import task_type

    assert task_type("valid_seen/pick_heat_then_place_in_recep-Egg-None-Fridge-1/trial_1") == (
        "Heat and place"
    )
    assert task_type("valid_seen/unknown-thing/trial") == "Household task"
