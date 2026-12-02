"""Measured local-artifact and controller-only Hub upload tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memory_rl.controller.tracking import (
    model_card,
    render_final_plots,
    upload_manifest,
    write_run_table,
)


def test_write_run_table_creates_sorted_csv_from_measured_rows(tmp_path: Path) -> None:
    path = write_run_table([{"update": 1, "success": 0.5}], tmp_path)
    assert path.read_text().splitlines() == ["success,update", "0.5,1"]


def test_upload_manifest_excludes_frozen_model(tmp_path: Path) -> None:
    for name in ("best.pt", "last.pt", "history.json", "metrics.csv"):
        (tmp_path / name).write_text("{}")
    manifest = upload_manifest(tmp_path)
    assert "Qwen" not in json.dumps(manifest)
    assert manifest["paths"] == ["best.pt", "history.json", "last.pt", "metrics.csv"]
    assert "frozen LLM" in model_card({"llm": "real-endpoint"})


def test_render_final_plots_writes_png_and_svg(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps({
            "rows": [
                {"method": "full_history", "knob": "-", "success_mean": 0.5, "cost_mean": 0.2},
                {"method": "sliding_window", "knob": "2", "success_mean": 0.4, "cost_mean": 0.1},
            ]
        })
    )
    plots = render_final_plots(summary, tmp_path / "plots")
    assert {path.suffix for path in plots} == {".png", ".svg"}
    assert all(path.exists() for path in plots)
