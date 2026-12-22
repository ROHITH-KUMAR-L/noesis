"""Agent-loop contracts with explicitly injected unit-only dependencies."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memory_rl.cost import CacheAwareCostMeter, TokenCostMeter, get_profile
from memory_rl.envs.agent_loop import AgentEpisode, InvalidDecisionError, LoopConfig
from memory_rl.envs.agent_loop import main as loop_main
from memory_rl.envs.agent_prompt import AgentPromptSerializer
from memory_rl.envs.base import TerminalReason
from memory_rl.envs.policy_api import AlwaysKeepPolicy, ControllerState, Decision
from memory_rl.evaluation.records import read_jsonl, validate_record, write_jsonl
from memory_rl.llm import (
    LLMCallCapExceeded,
    LLMConfig,
    LLMError,
    OpenAICompatibleBackend,
    load_dotenv,
)
from memory_rl.memory import MemoryItem, MemoryType, OperationKind, TestTokenizer
from tests.fakes import ContractEnv, FixtureLLM

PROFILE = get_profile("local-vllm-illustrative")
TOKENIZER = TestTokenizer()


def episode(**kwargs) -> AgentEpisode:
    kwargs.setdefault("config", LoopConfig(context_limit_tokens=100_000))
    return AgentEpisode(
        ContractEnv(), "valid/fixture-0", seed=0, llm=FixtureLLM(),
        meter=CacheAwareCostMeter(PROFILE), tokenizer=TOKENIZER, profile=PROFILE, **kwargs,
    )


def test_injected_episode_is_deterministic_and_records_its_backend() -> None:
    first = episode().run(AlwaysKeepPolicy()).record(method="full_history")
    second = episode().run(AlwaysKeepPolicy()).record(method="full_history")
    # Controller wall time is a measurement, not part of the deterministic outcome.
    assert first.pop("controller_latency_s") >= 0 and second.pop("controller_latency_s") >= 0
    assert first == second
    assert first["success"] is True
    assert first["llm"] == FixtureLLM.name
    assert first["env"] == ContractEnv.name
    validate_record(first)


def test_cost_is_accumulated_over_every_call() -> None:
    ep = episode().run(AlwaysKeepPolicy())
    record = ep.record(method="full_history")
    assert record["llm_calls"] == record["turns"] == len(ep.turns)
    assert record["total_cost"] == pytest.approx(sum(
        t.cost["total_cost"] for t in ep.turns if t.cost
    ))
    assert record["cached_tokens_total"] > 0
    assert record["token_cost"] == record["prompt_tokens_total"]


def test_token_meter_variant_reports_tokens() -> None:
    ep = AgentEpisode(
        ContractEnv(), "valid/fixture-1", seed=0, llm=FixtureLLM(),
        meter=TokenCostMeter(), tokenizer=TOKENIZER,
        profile=get_profile("anthropic-sonnet-5-5"),
        config=LoopConfig(context_limit_tokens=100_000),
    )
    record = ep.run(AlwaysKeepPolicy()).record(method="fh", variant="token")
    assert record["cost_unit"] == "tokens"
    assert record["total_cost"] == record["prompt_tokens_total"]


def test_context_overflow_is_recorded_without_sending_or_truncating() -> None:
    ep = episode(config=LoopConfig(context_limit_tokens=1500)).run(AlwaysKeepPolicy())
    record = ep.record(method="full_history")
    assert record["terminal_reason"] == TerminalReason.CONTEXT_OVERFLOW
    assert not record["success"]
    assert ep.turns[-1].prompt_tokens > 1500
    assert ep.turns[-1].cost is None


def test_serializer_prefix_is_protected_and_stable() -> None:
    serializer = AgentPromptSerializer(TOKENIZER, "SYSTEM")
    items = [
        MemoryItem.create(
            memory_id=f"m{i}", text=f"observation {i}", tokenizer=TOKENIZER,
            turn_index=i, memory_type=MemoryType.TOOL_RESULT,
        ) for i in range(6)
    ]
    full = serializer.serialize("Task: t.", "EXAMPLE", items)
    shorter = serializer.serialize("Task: t.", "EXAMPLE", items[:3])
    assert [m.role for m in full.messages[:2]] == ["system", "user"]
    assert full.messages[0].content == "SYSTEM"
    assert full.token_ids[:shorter.total_prompt_tokens] == shorter.token_ids
    start, end = full.item_spans["m3"]
    assert full.suffix_tokens_after("m3") == full.total_prompt_tokens - start
    assert end > start >= full.prefix_tokens


def test_pruning_removes_item_from_prompt_but_preserves_archive() -> None:
    ep = episode()
    state: ControllerState | None = ep.begin()
    for _ in range(3):
        state, _ = ep.advance(Decision.no_edit())
    assert state is not None
    target = next(item for item in state.candidates if item.memory_type is MemoryType.TOOL_RESULT)
    ep.advance(Decision(edit=True, actions={target.memory_id: OperationKind.PRUNE}))
    prompt = ep.current_prompt()
    assert target.memory_id not in prompt.included_ids
    assert all(target.text not in message.content for message in prompt.messages)
    assert ep.store.get(target.memory_id).original_text == target.text


def test_masks_newest_and_disallows_repeated_compression() -> None:
    ep = episode()
    state: ControllerState | None = ep.begin()
    for _ in range(2):
        state, _ = ep.advance(Decision.no_edit())
    assert state is not None and not state.items[-1].is_candidate
    target = next(i for i in state.candidates if OperationKind.COMPRESS in i.valid_actions)
    assert target.compression_gain > 0
    state, _ = ep.advance(Decision(edit=True, actions={target.memory_id: OperationKind.COMPRESS}))
    assert state is not None
    again = next(i for i in state.items if i.memory_id == target.memory_id)
    assert OperationKind.COMPRESS not in again.valid_actions


def test_invalid_decisions_are_rejected() -> None:
    ep = episode()
    ep.begin()
    with pytest.raises(InvalidDecisionError):
        ep.advance(Decision(edit=True, actions={"unknown": OperationKind.PRUNE}))
    with pytest.raises(InvalidDecisionError):
        ep.advance(Decision(edit=False, actions={"m001": OperationKind.PRUNE}))


def test_gold_state_never_reaches_prompt_or_metadata() -> None:
    ep = episode()
    ep.env.private_gold = {"required_fact_ids": ["SECRET_GOLD"]}  # type: ignore[attr-defined]
    ep.run(AlwaysKeepPolicy())
    assert "SECRET_GOLD" not in str(ep.current_prompt().messages)
    assert all(dict(item.metadata) == {} for item in ep.store.archived_items())
    assert "SECRET_GOLD" not in json.dumps(ep.record(method="fh"))


def test_records_roundtrip_and_refuse_overwrite(tmp_path: Path) -> None:
    record = episode().run(AlwaysKeepPolicy()).record(method="fh")
    path = tmp_path / "r.jsonl"
    assert write_jsonl(path, [record], overwrite=False) == 1
    assert read_jsonl(path) == [record]
    with pytest.raises(FileExistsError):
        write_jsonl(path, [record], overwrite=False)


def test_dotenv_and_config(tmp_path: Path, monkeypatch) -> None:
    for name in ("NOESIS_LLM_BASE_URL", "NOESIS_LLM_API_KEY", "NOESIS_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(LLMError, match="missing"):
        LLMConfig.from_env(tmp_path / "absent.env")
    path = tmp_path / ".env"
    path.write_text("NOESIS_LLM_BASE_URL=http://x/v1/\nNOESIS_LLM_API_KEY='k'\n"
                    "export NOESIS_LLM_MODEL=m\nNOESIS_LLM_MAX_CALLS=1\n")
    assert load_dotenv(path)["NOESIS_LLM_API_KEY"] == "k"
    config = LLMConfig.from_env(path)
    assert (config.base_url, config.model, config.max_calls) == ("http://x/v1", "m", 1)
    assert "api_key" not in config.redacted()


def test_backend_call_cap_and_response_parsing() -> None:
    backend = OpenAICompatibleBackend(LLMConfig("http://127.0.0.1:9", "k", "m", max_calls=0))
    with pytest.raises(LLMCallCapExceeded):
        backend.generate([], max_tokens=5)
    parsed = OpenAICompatibleBackend._parse(
        {"choices": [{"message": {"content": "hi"}}], "usage": {"completion_tokens": 3}}, .5,
    )
    assert (parsed.text, parsed.output_tokens) == ("hi", 3)
    with pytest.raises(LLMError):
        OpenAICompatibleBackend._parse({"oops": 1}, .1)


def test_real_llm_requires_explicit_cli_opt_in() -> None:
    with pytest.raises(SystemExit, match="allow-paid"):
        loop_main(["--smoke"])


def test_serializer_cache_skips_render_on_hit_and_episode_avoids_double_compress() -> None:
    class _CountingCompressor:
        name = "counting"

        def __init__(self) -> None:
            self.calls = 0

        def compress(self, text: str) -> str | None:
            self.calls += 1
            return "obs" if len(text) > 5 else text

    class _CountingTokenizer:
        name = "test:counting"
        version = "1"

        def __init__(self) -> None:
            self.render_calls = 0

        @property
        def renders_with_system_prompt(self) -> bool:
            return True

        def count(self, text: str) -> int:
            return len(text)

        def encode(self, text: str) -> list[int]:
            return list(map(ord, text))

        def render_message(self, role: str, content: str, system: str | None = None) -> str:
            self.render_calls += 1
            return f"<{role}>{content}</{role}>"

    tok = _CountingTokenizer()
    ser = AgentPromptSerializer(tok, "SYS")
    item = MemoryItem.create(
        memory_id="m001", text="long observation text", tokenizer=tok,
        turn_index=0, memory_type=MemoryType.TOOL_RESULT,
    )
    ser.serialize("Task", "Ex", [item])
    first_renders = tok.render_calls
    ser.serialize("Task", "Ex", [item])
    assert tok.render_calls == first_renders

    comp = _CountingCompressor()
    ep = AgentEpisode(
        ContractEnv(), "valid/fixture-0", seed=0, llm=FixtureLLM(),
        meter=CacheAwareCostMeter(PROFILE), tokenizer=tok, profile=PROFILE,
        compressor=comp, config=LoopConfig(context_limit_tokens=100_000, protect_latest=5),
    )
    state: ControllerState | None = ep.begin()
    assert state is not None and not state.candidates  # protect_latest=5 > len(active)=1
    for _ in range(6):
        state, _ = ep.advance(Decision.no_edit())
        assert state is not None
    # In 6 turns (2 items/turn = 12 items, protect_latest=5 -> 7 candidates), each
    # unique candidate is compressed and cached once (vs 2x per turn without cache).
    assert comp.calls == len(state.candidates) == 7
