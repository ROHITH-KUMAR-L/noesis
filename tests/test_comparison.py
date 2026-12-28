"""With-vs-without-controller comparison: timing, aggregation, CLI, live baselines."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from memory_rl.baselines import SlidingWindow
from memory_rl.cost import CacheAwareCostMeter, get_profile
from memory_rl.envs.agent_loop import AgentEpisode, LoopConfig
from memory_rl.envs.policy_api import AlwaysKeepPolicy
from memory_rl.evaluation.compare import compare
from memory_rl.evaluation.compare import main as compare_main
from memory_rl.evaluation.metrics import aggregate
from memory_rl.evaluation.records import validate_record, write_jsonl
from memory_rl.memory import TestTokenizer
from tests.fakes import ContractEnv, FixtureLLM

PROFILE = get_profile("anthropic-sonnet-5-5")


def _records(policy, method: str, tasks: int = 3) -> list[dict]:
    out = []
    for i in range(tasks):
        episode = AgentEpisode(
            ContractEnv(), f"valid/fixture-{i}", seed=0, llm=FixtureLLM(),
            meter=CacheAwareCostMeter(PROFILE), tokenizer=TestTokenizer(), profile=PROFILE,
            config=LoopConfig(context_limit_tokens=100_000),
        )  # fmt: skip
        out.append(episode.run(policy).record(method=method))
    return out


def test_controller_time_is_measured_separately_from_llm_latency() -> None:
    record = _records(SlidingWindow(k=1), "sliding_window", tasks=1)[0]
    validate_record(record)
    assert record["controller_decisions"] == record["llm_calls"] > 0
    assert 0.0 <= record["controller_latency_s"] < 1.0


def test_aggregate_reports_latency_per_call_and_per_decision() -> None:
    row = aggregate(_records(SlidingWindow(k=1), "sliding_window"))[0]
    assert row["latency_per_call_s"] >= 0.0
    assert row["controller_ms_per_decision"] is not None
    # Records written before controller timing existed still aggregate.
    old = [{k: v for k, v in r.items() if not k.startswith("controller_")}
           for r in _records(AlwaysKeepPolicy(), "full_history")]
    assert aggregate(old)[0]["controller_ms_per_decision"] is None


def test_compare_pairs_every_method_with_full_history(tmp_path: Path) -> None:
    records = _records(AlwaysKeepPolicy(), "full_history") + _records(
        SlidingWindow(k=1), "sliding_window")
    text = compare(records)
    assert "No controller (full history)" in text and "Sliding window" in text
    assert "Difference vs No controller" in text
    path = tmp_path / "records.jsonl"
    write_jsonl(path, records, overwrite=False)
    out = tmp_path / "comparison.md"
    assert compare_main([str(path), "--out", str(out)]) == 0
    assert out.read_text().startswith("| Method |")
    assert "No `full_history` records" in compare(records[3:])
    js = tmp_path / "benchmark.json"
    assert compare_main([str(path), "--json", str(js)]) == 0
    data = json.loads(js.read_text())
    by_method = {m["method"]: m for m in data["methods"]}
    assert "vs_reference" not in by_method["full_history"]
    assert len(by_method["sliding_window"]["vs_reference"]["cost_pct"]) == 3


@pytest.mark.parametrize("mode", ["full_history", "sliding_window", "obs_masking"])
def test_live_runner_can_run_comparison_baselines(tmp_path, monkeypatch, mode) -> None:
    torch = pytest.importorskip("torch")
    from memory_rl.controller.policy import ControllerNet, NetConfig, save_checkpoint
    from memory_rl.llm.backend import LLMConfig
    from memory_rl.web import live

    env = ContractEnv()
    monkeypatch.setattr(live, "build_env", lambda *a, **kw: env)
    monkeypatch.setattr(live, "HFTokenizer", lambda *a, **kw: TestTokenizer(name="hf:fixture@abc"))
    monkeypatch.setattr(live, "OpenAICompatibleBackend", lambda config: FixtureLLM())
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
    result = live.run_episode(
        live.LiveRequest(task_id="valid-0000", checkpoint="trained", mode=mode),
        {"path": path}, "valid/fixture-0",
        LLMConfig("http://127.0.0.1:8001/v1", "secret", "fixture"),
        lambda _: None, threading.Event(),
    )
    record = result["record"]
    assert record["method"] == mode and env.closed
    assert record["controller_decisions"] == len(result["turns"])
    assert all(turn["decision_source"] == mode for turn in result["turns"])
    assert all(turn["controller_latency_s"] >= 0.0 for turn in result["turns"])
    assert all("trained_decision" in turn for turn in result["turns"])
    if mode == "full_history":
        assert record["edits"] == 0


def test_reprice_at_the_recorded_price_reproduces_the_bill(tmp_path: Path) -> None:
    from memory_rl.evaluation.reprice import main as reprice_main
    from memory_rl.evaluation.reprice import rebill, sensitivity, to_markdown

    records = _records(AlwaysKeepPolicy(), "full_history") + _records(
        SlidingWindow(k=1), "sliding_window")
    for r in records:
        assert rebill(r, PROFILE, PROFILE.cache_read_multiplier) == pytest.approx(r["total_cost"])
    rows = sensitivity(records, [0.0, PROFILE.cache_read_multiplier, 1.0])
    for row in rows:  # cost can only rise as cached tokens get dearer
        assert row[0.0] <= row[PROFILE.cache_read_multiplier] <= row[1.0]
    assert "Sliding window" in to_markdown(rows, [0.0, 1.0])
    path = tmp_path / "records.jsonl"
    write_jsonl(path, records, overwrite=False)
    out = tmp_path / "prices.csv"
    assert reprice_main([str(path), "--read-multipliers", "0.1", "1", "--csv", str(out)]) == 0
    assert out.read_text().splitlines()[0] == "method,knob,episodes,read_x0.1,read_x1"
