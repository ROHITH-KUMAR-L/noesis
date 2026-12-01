"""Exercise the real shell entrypoint without a GPU, Hub, or model calls."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def test_no_upload_reaches_training_even_when_hub_authentication_is_broken(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    script = scripts / "training.sh"
    script.write_text((Path(__file__).parents[1] / "scripts/training.sh").read_text())
    (root / ".env").write_text(
        "NOESIS_LLM_MODEL=Qwen/Qwen2.5-14B-Instruct-AWQ\n"
        "NOESIS_LLM_BASE_URL=http://127.0.0.1:8001/v1\n"
    )
    run = root / "results" / "run"
    (run / "stages").mkdir(parents=True)
    (run / "stages" / "gate.complete").touch()
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    python = bin_dir / "python"
    python.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *memory_rl.controller.train* ]]; then\n"
        "  printf '%s\\n' \"$@\" > \"$TEST_TRAIN_ARGS\"\n"
        "  exit 19\n"  # stop before any actual training; preserve pipeline exit code
        "fi\n"
        "if [ \"$#\" = 1 ] && [ \"$1\" = - ]; then\n"
        "  body=$(cat)\n"
        "  if [[ \"$body\" == *whoami* ]]; then exit 77; fi\n"
        "fi\n"
        "exit 0\n"
    )
    python.chmod(0o755)
    invocation = tmp_path / "train.args"
    env = {
        **os.environ,
        "NOESIS_UPLOAD": "0",
        "NOESIS_SKIP_SERVE": "1",
        "NOESIS_VENV": str(bin_dir.parent),
        "HF_TOKEN": "test-invalid-token-not-a-secret",
        "RUN_DIR": str(run),
        "TEST_TRAIN_ARGS": str(invocation),
    }
    result = subprocess.run(
        ["bash", str(script), "--stage", "pilot"],
        cwd=root, env=env, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 19, result.stdout + result.stderr
    args = invocation.read_text().splitlines()
    assert args[args.index("--hf-repo") + 1] == ""
    assert "--resume" in args
    assert not (run / "stages" / "pilot.complete").exists()
