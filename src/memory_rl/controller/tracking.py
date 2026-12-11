"""Local, reproducible run artifacts and controller-only Hugging Face upload."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def write_run_table(records: Sequence[Mapping[str, Any]], directory: str | Path) -> Path:
    """Write measured records as a deterministic CSV table."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "metrics.csv"
    fields = sorted({key for row in records for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return path


def upload_manifest(out_dir: str | Path) -> dict[str, list[str]]:
    """Return the explicitly allowed, controller-only files in a run directory."""
    out = Path(out_dir)
    allowed = (
        "best.pt",
        "last.pt",
        "history.json",
        "metrics.csv",
        "summary.json",
        "records.jsonl",
        "README.md",
        "upload_manifest.json",
    )
    paths = sorted(path.name for path in out.iterdir() if path.is_file() and path.name in allowed)
    return {"paths": paths}


def model_card(meta: Mapping[str, Any]) -> str:
    return (
        "# Noesis PPO memory controller\n\n"
        "This repository contains controller checkpoints and measured run artifacts only. "
        "The frozen LLM is not included.\n\n"
        "## Training metadata\n\n```json\n"
        f"{json.dumps(dict(meta), indent=2, sort_keys=True)}\n```\n"
    )


def render_final_plots(summary_path: str | Path, output_dir: str | Path) -> list[Path]:
    """Render measured success-versus-cost points in PNG and SVG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    rows = summary["rows"]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(7, 4.5))
    for row in rows:
        cost_val = row.get("cost_mean", row.get("real_cost_mean"))
        knob = row.get("knob")
        label = str(row["method"]) if knob in (None, "", "-") else f"{row['method']}({knob})"
        axis.scatter(cost_val, row["success_mean"], label=label)
    axis.set(
        xlabel="Mean modeled cost (see run cost interpretation)",
        ylabel="Success rate",
        title="Noesis ALFWorld results",
    )
    axis.legend(loc="best")
    fig.tight_layout()
    paths = [out / "success_vs_cost.png", out / "success_vs_cost.svg"]
    for path in paths:
        fig.savefig(path)
    plt.close(fig)
    return paths


def push_run(
    out_dir: str | Path,
    *,
    repo_id: str,
    meta: Mapping[str, Any],
    private: bool = False,
    token: str | None = None,
) -> str:
    """Upload explicit controller artifacts; frozen-model files are never scanned."""
    out = Path(out_dir)
    for required in (out / "best.pt", out / "last.pt", out / "history.json"):
        if not required.exists():
            raise FileNotFoundError(f"cannot upload {repo_id}: {required} is missing")
    readme = out / "README.md"
    readme.write_text(model_card(meta), encoding="utf-8")
    manifest = upload_manifest(out)
    (out / "upload_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit("HF Hub upload needs the [artifacts] extra") from exc
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
    for name in upload_manifest(out)["paths"]:
        api.upload_file(
            path_or_fileobj=str(out / name),
            path_in_repo=f"runs/{out.parent.parent.name}/{out.name}/{name}",
            repo_id=repo_id,
            commit_message=f"upload {name}",
        )
    return f"https://huggingface.co/{repo_id}"


def main(argv: Sequence[str] | None = None) -> int:
    """Upload an existing local run. This never loads a model or retrains."""
    parser = argparse.ArgumentParser(description="Upload controller run artifacts")
    parser.add_argument("--run", required=True, help="finished run directory")
    parser.add_argument("--repo", default="rohithkumarl/noesis")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--token", help="defaults to HF_TOKEN")
    args = parser.parse_args(argv)

    out = Path(args.run)
    history = out / "history.json"
    if not history.is_file():
        raise SystemExit(f"cannot upload {out}: history.json is missing")
    token = args.token or os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit(
            "HF_TOKEN is not set; export a write token or pass --token "
            "(a token is not printed or stored)"
        )
    meta = json.loads(history.read_text(encoding="utf-8")).get("meta", {})
    url = push_run(
        out, repo_id=args.repo, meta=meta, private=args.private, token=token,
    )
    print(url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
