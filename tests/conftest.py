from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def isolated_training_dependencies(request, monkeypatch):
    """Recovery tests exercise PPO with explicit test-only dependencies."""
    names = {
        "test_training_recovery", "test_controller_patience", "test_ppo",
        "test_tracking", "test_training_upload_switch", "test_compaction_mode",
    }
    if request.module.__name__.split(".")[-1] not in names:
        return
    if request.node.name == "test_train_openai_requires_explicit_opt_in":
        return
    from memory_rl.controller import train
    from memory_rl.envs.agent_loop import LoopConfig
    from memory_rl.memory import TestTokenizer
    from tests.fakes import ContractEnv, FixtureLLM

    monkeypatch.setattr(train, "build_env", lambda *a, **kw: ContractEnv())
    monkeypatch.setattr(train, "build_llm", lambda *a, **kw: FixtureLLM())
    monkeypatch.setattr(train, "build_loop_config", lambda *a, **kw: LoopConfig(
        **{"context_limit_tokens": 100_000, **kw},
    ))
    monkeypatch.setattr(train, "build_tokenizer", lambda *a, **kw: TestTokenizer())
