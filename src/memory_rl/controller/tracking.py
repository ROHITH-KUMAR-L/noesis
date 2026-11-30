"""Optional run tracking: Weights & Biases and the Hugging Face Hub.

Both are optional. Without the ``[logging]`` extra, ``Tracker`` is a no-op and
``push_run`` raises only when explicitly called. Credentials come from the
environment (``WANDB_API_KEY``, ``HF_TOKEN``) or the interactive login helpers;
nothing is written to a tracked file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class Tracker:
    """Thin W&B wrapper; ``enabled=False`` makes every method a no-op."""

    def __init__(
        self,
        *,
        enabled: bool,
        project: str,
        run_name: str,
        config: dict[str, Any],
        entity: str | None = None,
        tags: list[str] | None = None,
        group: str | None = None,
    ) -> None:
        self.enabled = enabled
        self._run: Any = None
        if not enabled:
            return
        try:
            import wandb
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise SystemExit(
                "W&B logging requested but wandb is not installed: pip install -e '.[logging]'"
            ) from exc
        self._wandb = wandb
        self._run = wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            config=config,
            tags=tags or [],
            group=group,
            reinit=True,
        )

    def log(self, row: dict[str, Any], *, step: int | None = None) -> None:
        if self._run is not None:
            self._wandb.log(row, step=step)

    def summary(self, values: dict[str, Any]) -> None:
        if self._run is not None:
            self._wandb.summary.update(values)

    def finish(self) -> None:
        if self._run is not None:
            self._wandb.finish()
            self._run = None


def model_card(meta: dict[str, Any]) -> str:
    return (
        "# Noesis PPO memory controller\n\n"
        "A small PPO policy that decides, before each frozen-LLM call, whether to\n"
        "KEEP, COMPRESS or PRUNE items in the agent's memory. **The LLM is frozen;\n"
        "this repository contains the controller checkpoint only.**\n\n"
        "## Training metadata\n\n"
        "```json\n"
        f"{json.dumps(meta, indent=2, sort_keys=True)}\n"
        "```\n\n"
        "Load with `memory_rl.controller.policy.load_checkpoint`.\n"
    )


def push_run(
    out_dir: str | Path,
    *,
    repo_id: str,
    meta: dict[str, Any],
    private: bool = True,
    token: str | None = None,
) -> str:
    """Upload ``best.pt``, ``last.pt`` and ``history.json`` to a Hub repo."""
    out = Path(out_dir)
    best, last, history = out / "best.pt", out / "last.pt", out / "history.json"
    for path in (best, last, history):
        if not path.exists():
            raise FileNotFoundError(f"cannot upload {repo_id}: {path} is missing")
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise SystemExit(
            "HF Hub upload requested but huggingface_hub is not installed: "
            "pip install -e '.[logging]'"
        ) from exc

    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set; export it or pass --hf-token-file")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
    for path in (best, last, history):
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=path.name,
            repo_id=repo_id,
            commit_message=f"upload {path.name}",
        )
    readme = out / "README.md"
    readme.write_text(model_card(meta), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(readme),
        path_in_repo="README.md",
        repo_id=repo_id,
        commit_message="model card",
    )
    return f"https://huggingface.co/{repo_id}"
