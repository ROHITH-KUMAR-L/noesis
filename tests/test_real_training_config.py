"""Static contract tests for the real single-GPU ALFWorld workflow."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]


def _read(path: str) -> str:
    return (ROOT / path).read_text()


def test_real_training_configs_use_openai_and_the_awq_tokenizer() -> None:
    ppo = yaml.safe_load(_read("configs/ppo_alfworld.yaml"))
    evaluation = yaml.safe_load(_read("configs/evaluation.yaml"))

    for config in (ppo, evaluation):
        assert config["llm"] == "openai"
        assert config["tokenizer"] == "hf:Qwen/Qwen2.5-14B-Instruct-AWQ"


def test_serve_script_runs_exactly_one_awq_vllm_process() -> None:
    script = _read("scripts/serve.sh")

    assert "Qwen/Qwen2.5-14B-Instruct-AWQ" in script
    assert "CUDA_VISIBLE_DEVICES=0" in script
    assert "for gpu in $(gpu_ids)" not in script
    assert "NOESIS_VLLM_MAX_SEQS:-12" in script
    assert "--enable-prefix-caching" in script
    assert "--block-size" in script
    assert "VLLM_API_KEY=" in script
    assert "--api-key" not in script


def test_training_script_requires_cuda_and_resumable_stage_markers() -> None:
    script = _read("scripts/training.sh")

    assert "torch.cuda.is_available()" in script
    assert "RUN_DIR" in script
    assert ".complete" in script
    assert "--llm mock" not in script


def test_sweep_defaults_to_ten_updates_with_early_stopping() -> None:
    script = _read("scripts/training.sh")

    assert 'SWEEP_UPDATES="${SWEEP_UPDATES:-10}"' in script
    assert 'SWEEP_VALIDATE_EVERY="${SWEEP_VALIDATE_EVERY:-2}"' in script
    assert 'SWEEP_PATIENCE="${SWEEP_PATIENCE:-3}"' in script
    assert '--validate-every "$SWEEP_VALIDATE_EVERY"' in script
    assert '--patience "$SWEEP_PATIENCE"' in script


def test_main_training_keeps_early_stopping_off_by_default() -> None:
    script = _read("scripts/training.sh")

    assert 'MAIN_PATIENCE="${MAIN_PATIENCE:-0}"' in script
    assert '--patience "$MAIN_PATIENCE"' in script


def test_service_restart_uses_the_model_configured_for_the_answerer() -> None:
    script = _read("scripts/serve.sh")
    assignment = next(line for line in script.splitlines() if line.startswith("MODEL="))
    env = {key: value for key, value in os.environ.items() if key != "NOESIS_MODEL"}
    env["NOESIS_LLM_MODEL"] = "Qwen/Qwen2.5-14B-Instruct-AWQ"
    result = subprocess.run(
        ["bash", "-c", assignment + '\nprintf "%s" "$MODEL"'],
        env=env, text=True, capture_output=True, check=True,
    )
    assert result.stdout == "Qwen/Qwen2.5-14B-Instruct-AWQ"
