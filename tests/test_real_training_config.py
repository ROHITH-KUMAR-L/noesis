"""Static contract tests for the real single-GPU ALFWorld workflow."""

from __future__ import annotations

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
        assert config["tokenizer"] == "hf:Qwen/Qwen2.5-7B-Instruct-AWQ"


def test_serve_script_runs_exactly_one_awq_vllm_process() -> None:
    script = _read("scripts/serve.sh")

    assert 'MODEL="${NOESIS_MODEL:-Qwen/Qwen2.5-7B-Instruct-AWQ}"' in script
    assert "CUDA_VISIBLE_DEVICES=0" in script
    assert "for gpu in $(gpu_ids)" not in script
    assert "NOESIS_VLLM_MAX_SEQS:-12" in script


def test_training_script_requires_cuda_and_resumable_stage_markers() -> None:
    script = _read("scripts/training.sh")

    assert "torch.cuda.is_available()" in script
    assert "RUN_DIR" in script
    assert ".complete" in script
    assert "--llm mock" not in script
