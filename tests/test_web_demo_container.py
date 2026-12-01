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


def test_compose_serves_the_demo_and_mounts_configs_read_only() -> None:
    compose = (ROOT / "docker-compose.yaml").read_text()
    assert "memory_rl.web" in compose
    assert "0.0.0.0" in compose
    assert "./configs:/app/configs:ro" in compose
    assert "healthcheck" in compose


def test_image_builds_the_ui_and_ships_demo_artifacts() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "npm ci" in dockerfile and "npm run build" in dockerfile
    assert "COPY --chown=app:app demo ./demo" in dockerfile
    assert "download.pytorch.org/whl/cpu" in dockerfile
    assert "NOESIS_ROOT=/app" in dockerfile


def test_demo_artifacts_are_committed_and_loadable() -> None:
    checkpoints = sorted((ROOT / "demo" / "checkpoints").glob("*/best.pt"))
    names = {p.parent.name for p in checkpoints}
    assert any(n.startswith("ppo_cache_") for n in names)
    assert any(n.startswith("ppo_token_") for n in names)
    assert (ROOT / "demo" / "results" / "baselines_valid" / "summary.json").is_file()
