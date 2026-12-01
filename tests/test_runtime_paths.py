"""An installed package (the Docker image) must find configs by environment."""

from __future__ import annotations

from pathlib import Path

from memory_rl.cost import pricing
from memory_rl.envs.agent_loop import load_env_settings


def test_config_dir_defaults_to_the_checkout(monkeypatch) -> None:
    monkeypatch.delenv("NOESIS_CONFIG_DIR", raising=False)
    assert pricing.config_dir().name == "configs"
    assert pricing.pricing_dir().name == "pricing"


def test_config_dir_honours_the_environment(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("NOESIS_CONFIG_DIR", str(tmp_path))
    assert pricing.config_dir() == tmp_path
    assert pricing.pricing_dir() == tmp_path / "pricing"
    # Resolved per call, so an import that happened earlier still sees the mount.
    assert pricing.available_profiles() == {}


def test_env_settings_follow_the_environment(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "env").mkdir()
    (tmp_path / "env" / "alfworld.yaml").write_text("loop:\n  context_limit_tokens: 1234\n")
    monkeypatch.setenv("NOESIS_CONFIG_DIR", str(tmp_path))
    assert load_env_settings("alfworld")["loop"] == {"context_limit_tokens": 1234}
