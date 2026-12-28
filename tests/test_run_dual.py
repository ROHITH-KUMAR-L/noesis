"""Offline contract tests for the Kaggle dual-T4 launcher."""

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "run-dual.sh"


def bash(code, **env):
    return subprocess.run(
        ["bash", "-c", f'source "{SCRIPT}" && {{ {code}; }}'],
        env={**os.environ, **env}, text=True, capture_output=True, check=False,
    )


def test_help_has_no_install_side_effects():
    result = subprocess.run(
        ["bash", str(SCRIPT), "--help"], text=True, capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--tunnel" in result.stdout
    assert "public" in result.stdout


def test_t4_command_preserves_model_context_and_uses_both_gpus():
    result = bash('vllm_command; printf "%s\\n" "${VLLM_CMD[@]}"')
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    for flag, value in (
        ("--tensor-parallel-size", "2"), ("--dtype", "half"),
        ("--quantization", "awq"), ("--max-model-len", "8192"),
        ("--max-num-seqs", "2"), ("--host", "127.0.0.1"),
        ("--distributed-executor-backend", "mp"),
    ):
        assert args[args.index(flag) + 1] == value
    assert "--enforce-eager" in args
    assert "--disable-custom-all-reduce" in args
    assert "--enable-prefix-caching" in args
    assert "Qwen/Qwen2.5-14B-Instruct-AWQ" in args


def test_t4_environment():
    result = bash('printf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$VLLM_USE_V1" '
                  '"$VLLM_ATTENTION_BACKEND" "$NCCL_P2P_DISABLE"')
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["0,1", "0", "XFORMERS", "1"]


def test_rejects_p100_before_install(tmp_path):
    executable = tmp_path / "nvidia-smi"
    executable.write_text("#!/bin/sh\necho '0, Tesla P100-PCIE-16GB, 16384, 550.90.07'\n")
    executable.chmod(0o755)
    result = bash("check_gpus", PATH=f"{tmp_path}:{os.environ['PATH']}")
    assert result.returncode != 0
    assert "two T4" in result.stderr


def test_accepts_two_t4_and_rejects_old_driver(tmp_path):
    executable = tmp_path / "nvidia-smi"
    executable.write_text(
        "#!/bin/sh\nprintf '%s\\n' '0, Tesla T4, 15360, 550.90.07' "
        "'1, Tesla T4, 15360, 550.90.07'\n"
    )
    executable.chmod(0o755)
    path = f"{tmp_path}:{os.environ['PATH']}"
    assert bash("check_gpus", PATH=path).returncode == 0
    executable.write_text(executable.read_text().replace("550.90.07", "535.104.05"))
    result = bash("check_gpus", PATH=path)
    assert result.returncode != 0
    assert "550.54.14" in result.stderr


def test_pins_do_not_select_modern_serve_extra():
    result = bash("constraints")
    assert result.returncode == 0, result.stderr
    assert "vllm==0.8.5.post1" in result.stdout
    assert "torch==2.6.0" in result.stdout
    assert "transformers==4.51.3" in result.stdout
    assert "xformers==0.0.29.post2" in result.stdout


def test_python_blocks_compile():
    blocks = re.findall(r"<<'PY'\n(.*?)\nPY", SCRIPT.read_text(), re.DOTALL)
    assert len(blocks) == 4
    for block in blocks:
        compile(block, str(SCRIPT), "exec")


def test_wait_detects_dead_service_and_reports_log(tmp_path):
    executable = tmp_path / "curl"
    executable.write_text("#!/bin/sh\nexit 1\n")
    executable.chmod(0o755)
    log = tmp_path / "server.log"
    log.write_text("test-only service failure\n")
    result = bash(f'wait_http http://127.0.0.1:1 999999999 "{log}" 60',
                  PATH=f"{tmp_path}:{os.environ['PATH']}")
    assert result.returncode != 0
    assert "test-only service failure" in result.stderr
    assert "service failed or timed out" in result.stderr
