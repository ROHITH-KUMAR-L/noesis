"""Container serves the ALFWorld app, never starts training or model serving."""

from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_compose_has_no_training_or_gpu_runtime() -> None:
    compose = (ROOT / "docker-compose.yaml").read_text()
    assert "memory_rl.web" in compose
    assert "CUDA_VISIBLE_DEVICES" not in compose
    assert "vllm serve" not in compose
    assert "controller.train" not in compose
    assert "network_mode: host" in compose
    assert '"127.0.0.1"' in compose


def test_image_builds_ui_and_supports_actual_alfworld() -> None:
    image = (ROOT / "Dockerfile").read_text()
    assert "npm ci" in image and "npm run build" in image
    assert ".[web,envs,hf]" in image
    assert "COPY demo" not in image
    assert "/api/health" in image
