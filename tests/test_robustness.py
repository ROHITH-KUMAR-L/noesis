"""N4 tests: ranking-agreement metric and the cache-model robustness runner."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import yaml

from memory_rl.evaluation.metrics import kendall_tau_b, pareto_front, ranking_agreement
from memory_rl.evaluation.robustness import derive_variant
from memory_rl.evaluation.robustness import main as robustness_main
from memory_rl.memory import TestTokenizer
from tests.fakes import ContractEnv, FixtureLLM


def test_tau_identical_and_reversed() -> None:
    assert kendall_tau_b([1, 2, 3, 4], [10, 20, 30, 40])["tau_b"] == pytest.approx(1.0)
    assert kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1])["tau_b"] == pytest.approx(-1.0)


def test_tau_b_with_ties_matches_hand_value() -> None:
    # x has one tie, y has one tie: pairs=6; C=4, D=0, tied_x=1, tied_y=1.
    r = kendall_tau_b([1, 1, 2, 3], [1, 2, 2, 3])
    assert (r["concordant"], r["discordant"], r["tied_x"], r["tied_y"]) == (4, 0, 1, 1)
    assert r["tau_b"] == pytest.approx(4 / math.sqrt(5 * 5))


def test_tau_b_constant_is_nan_and_atol_makes_ties() -> None:
    assert math.isnan(kendall_tau_b([1, 1, 1], [1, 2, 3])["tau_b"])
    assert math.isnan(kendall_tau_b([1.0], [2.0])["tau_b"])
    assert kendall_tau_b([1.0, 1.0001], [2, 1], atol=0.001)["tied_x"] == 1
    with pytest.raises(ValueError):
        kendall_tau_b([1, 2], [1, 2, 3])


def test_ranking_agreement_flips() -> None:
    a = {"x": 1.0, "y": 2.0, "z": 3.0, "only_a": 9.0}
    b = {"x": 2.0, "y": 1.0, "z": 3.0}
    r = ranking_agreement(a, b)
    assert r["methods"] == ["x", "y", "z"]
    assert r["flips"] == [["x", "y"]]  # x cheaper under a, y cheaper under b
    assert r["tau_b"] == pytest.approx(1 / 3)
    assert ranking_agreement(a, a)["flips"] == []


def test_ranking_agreement_tie_is_not_a_flip() -> None:
    r = ranking_agreement({"x": 1.0, "y": 2.0}, {"x": 5.0, "y": 5.0})
    assert r["flips"] == []
    assert math.isnan(r["tau_b"])


def test_pareto_front() -> None:
    pts = {"a": (1.0, 5.0), "b": (0.9, 6.0), "c": (0.5, 1.0), "d": (0.5, 1.0)}
    assert pareto_front(pts) == ["a", "c", "d"]


def test_derive_variant_is_illustrative_and_keeps_prices() -> None:
    spec = {"name": "w", "base": "anthropic-sonnet-5-5", "set": {"cache_write_multiplier": 2.0}}
    v = derive_variant(spec)
    assert v.illustrative and v.cache_write_multiplier == 2.0
    assert v.input_per_mtok == 2.00 and v.name == "anthropic-sonnet-5-5~w"
    assert "ILLUSTRATIVE" in v.notes and "anthropic-sonnet-5-5" in v.notes
    assert "cache_write_multiplier 1.25 -> 2.0" in v.notes


def test_derive_variant_rejects_price_override() -> None:
    base = "anthropic-sonnet-5-5"
    with pytest.raises(ValueError):
        derive_variant({"name": "p", "base": base, "set": {"input_per_mtok": 1.0}})
    with pytest.raises(ValueError):
        derive_variant({"name": "p", "base": base, "set": {}})


def test_robustness_cli_tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from memory_rl.evaluation import robustness

    monkeypatch.setattr(robustness, "build_env", lambda *a, **kw: ContractEnv())
    monkeypatch.setattr(robustness, "build_llm", lambda *a, **kw: FixtureLLM())
    monkeypatch.setattr(robustness, "build_tokenizer", lambda *a, **kw: TestTokenizer())
    cfg = {
        "env": "alfworld", "llm": "openai", "split": "valid", "tasks": 2, "seeds": [0],
        "loop": {"context_limit_tokens": 5000, "max_output_tokens": 256},
        "methods": {"full_history": None, "obs_masking": [1], "cadoc_rule": [1]},
        "reference_profile": "anthropic-sonnet-5-5",
        "variants": [
            {"name": "w2", "base": "anthropic-sonnet-5-5", "set": {"cache_write_multiplier": 2.0}},
            {"name": "auto", "base": "anthropic-sonnet-5-5", "set": {"mode": "automatic"}},
        ],
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    assert robustness_main(["--config", str(path), "--out", str(out)]) == 0
    summary = json.loads((out / "robustness.json").read_text())
    assert set(summary["profiles"]) == {
        "anthropic-sonnet-5-5", "anthropic-sonnet-5-5~w2", "anthropic-sonnet-5-5~auto",
    }
    assert summary["profiles"]["anthropic-sonnet-5-5"]["illustrative"] is False
    var = summary["profiles"]["anthropic-sonnet-5-5~w2"]
    assert var["reference"] == "anthropic-sonnet-5-5"
    assert var["illustrative"] is True and "vs_reference_cost" in var
    assert len(var["rank_by_cost"]) == 3
    assert summary["variant_profiles"]["anthropic-sonnet-5-5~w2"]["notes"]
    with pytest.raises(SystemExit):  # refuses to overwrite
        robustness_main(["--config", str(path), "--out", str(out)])
