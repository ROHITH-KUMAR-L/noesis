"""Docker is intentionally limited to the CPU web-demo workflow."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_compose_has_no_training_or_gpu_runtime() -> None:
    compose = (ROOT / "docker-compose.yaml").read_text().lower()
    assert "vllm" not in compose
    assert "gpu" not in compose
    assert "checkpoints" not in compose
    assert "results" not in compose
    assert "host.docker.internal" not in compose
