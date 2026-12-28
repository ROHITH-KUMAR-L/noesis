"""ALFWorld-only web API, served on loopback and accessed through SSH."""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from memory_rl.llm.backend import LLMConfig
from memory_rl.web.live import (
    JobStore,
    LiveRequest,
    checkpoint_catalog,
    run_episode,
    task_catalog,
    task_type,
)

ROOT = Path(os.environ.get("NOESIS_ROOT", Path(__file__).resolve().parents[3]))
CHECKPOINTS = Path(os.environ.get(
    "NOESIS_CHECKPOINTS", ROOT / "results/alfworld_14b_actions_v1/sweep",
))
DIST = Path(os.environ.get("NOESIS_DIST", ROOT / "web/dist"))
app = FastAPI(title="Noesis · Live ALFWorld", version="0.2.0")
jobs = JobStore()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "environment": "alfworld"}


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    try:
        config = LLMConfig.from_env()
        catalog = checkpoint_catalog(CHECKPOINTS)
        if not catalog:
            raise ValueError("no ALFWorld checkpoints found; set NOESIS_CHECKPOINTS")
        tasks = task_catalog()
        return {
            "env": "alfworld", "split": "valid_seen", "model": config.model,
            "tasks": [
                {"id": key, "label": f"Validation task {i + 1} · {task_type(task)}"}
                for i, (key, task) in enumerate(tasks.items())
            ],
            "checkpoints": [
                {
                    "id": key, "variant": value["meta"].get("variant"),
                    "lam": value["meta"].get("lam"), "seed": value["meta"].get("seed"),
                    "model": value["meta"].get("llm"),
                }
                for key, value in catalog.items()
            ],
            "cost_note": "Simulated cache-weighted units, not USD or measured vLLM cache hits.",
        }
    except Exception as exc:
        raise HTTPException(
            503, "ALFWorld demo is not configured. Check ALFWORLD_DATA, "
            f"NOESIS_CHECKPOINTS and the Qwen endpoint ({type(exc).__name__}).",
        ) from exc


@app.post("/api/episodes", status_code=202)
def start_episode(request: LiveRequest) -> dict[str, str]:
    try:
        catalog = checkpoint_catalog(CHECKPOINTS)
        if request.checkpoint not in catalog:
            raise HTTPException(404, "unknown ALFWorld controller")
        tasks = task_catalog()
        if request.task_id not in tasks:
            raise HTTPException(404, "select a valid_seen task from the task list")
        config = LLMConfig.from_env()
        execute = functools.partial(
            run_episode, request, catalog[request.checkpoint], tasks[request.task_id], config,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            503, "Cannot start ALFWorld: check ALFWORLD_DATA, NOESIS_CHECKPOINTS "
            f"and the Qwen endpoint ({type(exc).__name__}).",
        ) from exc
    try:
        key = jobs.start(execute, initial={
            "mode": request.mode, "seed": request.seed, "checkpoint": request.checkpoint,
        })
        return {"id": key}
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/episodes/{key}")
def episode_status(key: str, since: int = 0) -> dict[str, Any]:
    try:
        return jobs.get(key, since)
    except KeyError as exc:
        raise HTTPException(404, "episode not found or expired") from exc


@app.delete("/api/episodes/{key}", status_code=202)
def cancel_episode(key: str) -> dict[str, str]:
    try:
        jobs.cancel(key)
        return {"status": "cancellation_requested"}
    except KeyError as exc:
        raise HTTPException(404, "episode not found or expired") from exc


if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="ui")
