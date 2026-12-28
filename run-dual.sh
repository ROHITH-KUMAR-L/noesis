#!/usr/bin/env bash
# Kaggle T4 x2: isolated Python + V0 vLLM + ALFWorld + live demo, never training.
# Compatibility sources:
# github.com/vllm-project/vllm/blob/v0.8.5.post1/requirements/cuda.txt
# github.com/vllm-project/vllm/blob/v0.8.5.post1/vllm/platforms/cuda.py
# Run in a foreground Kaggle %%bash cell, or over an already-working SSH session.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE="${NOESIS_DUAL_HOME:-/kaggle/working/noesis-runtime}"
VENV="${NOESIS_VENV:-$STATE/myenv}"
UV="$STATE/bin/uv"
export HF_HOME="${HF_HOME:-$STATE/huggingface}"
export ALFWORLD_DATA="${NOESIS_DATA_DIR:-$STATE/alfworld}"
export NOESIS_VENV="$VENV"
export NOESIS_CHECKPOINTS="${NOESIS_CHECKPOINTS:-$ROOT/results/alfworld_14b_actions_v1/sweep}"
export NOESIS_LLM_MODEL="Qwen/Qwen2.5-14B-Instruct-AWQ"
export NOESIS_LLM_BASE_URL="http://127.0.0.1:${NOESIS_VLLM_PORT:-8001}/v1"
export NOESIS_LLM_BASE_URLS=""
export NOESIS_LLM_MAX_CALLS=2000000
export NOESIS_LLM_TIMEOUT_S=600
export CUDA_VISIBLE_DEVICES=0,1
export VLLM_USE_V1=0
export VLLM_ATTENTION_BACKEND=XFORMERS
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# Kaggle's virtualised PCIe topology does not guarantee GPU peer access.
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export UV_PYTHON_INSTALL_DIR="$STATE/python"
export UV_CACHE_DIR="$STATE/uv-cache"
export UV_LINK_MODE=copy
VLLM_PID="" WEB_PID="" TUNNEL_PID=""

die() { printf 'error: %s\n' "$*" >&2; exit 1; }
log() { printf '\n=== %s ===\n' "$*"; }

usage() {
    cat <<'EOF'
Usage: bash run-dual.sh [--tunnel]
Kaggle: enable Internet and select GPU T4 x2 (not P100).
Installs a separate Python 3.11 environment under /kaggle/working/noesis-runtime.
Starts Qwen 14B AWQ across both T4s, then the live demo on loopback port 8080.
Keep the cell/session running; Ctrl-C stops this launcher's child services.

--tunnel   Publish the demo via an unauthenticated, public Cloudflare HTTP
           Quick Tunnel. Anyone with its URL can run episodes. No SSH setup.
Default: private loopback only; forward port 8080 using your existing SSH access:
  ssh -N -L 18080:127.0.0.1:8080 USER@HOST
Then browse http://127.0.0.1:18080.
cloudflared access tcp requires a configured named/Access tunnel, not an HTTP
Quick Tunnel. This script does not enable root/password SSH or bypass host checks.

Overrides: NOESIS_DUAL_HOME, NOESIS_VENV, NOESIS_DATA_DIR, HF_HOME,
NOESIS_CHECKPOINTS, NOESIS_HUB_REPO, NOESIS_VLLM_PORT, NOESIS_WEB_PORT.
Kaggle session/quota limits still apply; /kaggle/working is not a durable backup.
EOF
}

constraints() {
    cat <<'EOF'
vllm==0.8.5.post1
torch==2.6.0
torchaudio==2.6.0
torchvision==0.21.0
xformers==0.0.29.post2
transformers==4.51.3
tokenizers==0.21.1
huggingface-hub==0.30.2
numpy==1.26.4
opencv-python-headless==4.11.0.86
mistral-common==1.5.4
pydantic==2.11.5
fastapi==0.115.12
EOF
}

check_gpus() {
    command -v nvidia-smi >/dev/null || die "nvidia-smi missing; select GPU T4 x2"
    local rows count=0 index name memory driver minimum=550.54.14
    rows="$(nvidia-smi --query-gpu=index,name,memory.total,driver_version \
        --format=csv,noheader,nounits)" || die "NVIDIA driver is unavailable"
    while IFS=, read -r index name memory driver; do
        [[ "$name" == *T4* ]] || die "requires two T4 GPUs; P100 is unsupported"
        driver="${driver//[[:space:]]/}"
        [[ "$(printf '%s\n%s\n' "$minimum" "$driver" | sort -V | head -1)" == "$minimum" ]] \
            || die "driver $driver is older than required $minimum; Kaggle owns the driver"
        count=$((count + 1))
    done <<< "$rows"
    [[ "$count" == 2 ]] || die "requires exactly two T4 GPUs; found $count"
    printf '%s\n' "$rows"
}

vllm_command() {
    VLLM_CMD=("$VENV/bin/python" -m vllm.entrypoints.openai.api_server
        --model "$NOESIS_LLM_MODEL" --served-model-name "$NOESIS_LLM_MODEL"
        --revision "${MODEL_REVISION:-main}" --tokenizer-revision "${MODEL_REVISION:-main}"
        --host 127.0.0.1 --port "${NOESIS_VLLM_PORT:-8001}"
        --tensor-parallel-size 2 --distributed-executor-backend mp
        --dtype half --quantization awq --max-model-len 8192
        --gpu-memory-utilization 0.85 --max-num-seqs 2 --block-size 16
        --enforce-eager --disable-custom-all-reduce --enable-prefix-caching
        --disable-log-requests)
}

bootstrap() {
    [[ "$(uname -m)" == x86_64 ]] || die "requires Linux x86_64 CUDA wheels"
    command -v apt-get >/dev/null || die "this launcher targets Kaggle Ubuntu/Debian"
    [[ "$(id -u)" == 0 ]] || die "run inside Kaggle as root (system build dependencies)"
    mkdir -p "$STATE/bin" "$STATE/logs"
    # Refuse a second launcher without killing any existing service.
    exec 9>"$STATE/launcher.lock"
    flock -n 9 || die "another dual launcher is active in $STATE"
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
        curl ca-certificates git build-essential cmake pkg-config libssl-dev \
        libffi-dev libgl1 libglib2.0-0 autoconf automake libtool xz-utils
    if [[ ! -x "$UV" ]]; then
        curl -fsSL https://astral.sh/uv/0.7.13/install.sh -o "$STATE/install-uv.sh"
        UV_INSTALL_DIR="$STATE/bin" UV_NO_MODIFY_PATH=1 sh "$STATE/install-uv.sh"
    fi
    "$UV" python install 3.11.12
    if [[ ! -x "$VENV/bin/python" ]]; then
        "$UV" venv --seed --python 3.11.12 "$VENV"
    fi
    "$VENV/bin/python" -c \
        'import sys; assert sys.version_info[:3] == (3, 11, 12), "Use a fresh NOESIS_VENV for Python 3.11.12"'
    constraints > "$STATE/t4-constraints.txt"
    # Deliberately NOT .[serve]: that extra selects the newer, incompatible stack.
    # Disable inherited Kaggle/system Python libraries without modifying them.
    unset PYTHONPATH PYTHONHOME
    export PYTHONNOUSERSITE=1
    "$UV" pip install --python "$VENV/bin/python" --no-cache \
        -c "$STATE/t4-constraints.txt" -e "$ROOT[rl,hf,envs,artifacts,web]" \
        vllm==0.8.5.post1 'setuptools<81' wheel
    "$UV" pip check --python "$VENV/bin/python"
    "$UV" pip freeze --python "$VENV/bin/python" > "$STATE/installed.txt"
    "$VENV/bin/python" - <<'PY'
import torch
import vllm._C
import xformers.ops
assert torch.cuda.device_count() == 2, "Both GPUs must be visible to PyTorch"
for i in range(2):
    assert torch.cuda.get_device_capability(i) == (7, 5), "Expected Turing T4"
    free, total = torch.cuda.mem_get_info(i)
    assert free >= total * .85, f"GPU {i} occupied; release notebook GPU allocations first"
    x = torch.ones(2, device=f"cuda:{i}", dtype=torch.float16)
    assert (x + x).sum().item() == 4
print("CUDA, vLLM extension and XFormers imports passed")
PY
    # Official standalone Node archive includes npm; leave system Node untouched.
    local node_version=20.19.0 archive="$STATE/node.tar.xz"
    if [[ ! -x "$STATE/node/bin/node" ]]; then
        curl -fsSL "https://nodejs.org/dist/v$node_version/node-v$node_version-linux-x64.tar.xz" -o "$archive"
        curl -fsSL "https://nodejs.org/dist/v$node_version/SHASUMS256.txt" -o "$STATE/node-sha.txt"
        local expected
        expected="$(awk '$2=="node-v20.19.0-linux-x64.tar.xz" {print $1}' "$STATE/node-sha.txt")"
        [[ -n "$expected" ]] || die "Node checksum missing"
        printf '%s  %s\n' "$expected" "$archive" | sha256sum --check -
        mkdir -p "$STATE/node"
        tar -xJf "$archive" --strip-components=1 -C "$STATE/node"
        rm -f "$archive"
    fi
    export PATH="$STATE/node/bin:$VENV/bin:$PATH"
    (cd "$ROOT/web"; npm ci --no-audit --no-fund; npm run build)
}

artifacts() {
    if [[ ! -d "$ALFWORLD_DATA/json_2.1.1/train" || ! -d "$ALFWORLD_DATA/logic" ]]; then
        "$VENV/bin/alfworld-download" --data-dir "$ALFWORLD_DATA"
    fi
    "$VENV/bin/python" - <<'PY'
import os
import shutil
from pathlib import Path
from huggingface_hub import snapshot_download
from memory_rl.controller.policy import load_checkpoint
from memory_rl.cost import get_profile
from memory_rl.llm.hf_tokenizer import HFTokenizer
from memory_rl.web.live import (
    checkpoint_catalog, task_catalog, validate_identity, validate_profile,
)

destination = Path(os.environ["NOESIS_CHECKPOINTS"])
if not checkpoint_catalog(destination):
    stage = Path(os.environ["HF_HOME"]) / "controller-stage"
    snapshot_download(
        os.environ.get("NOESIS_HUB_REPO", "rohithkumarl/noesis"),
        local_dir=stage,
        allow_patterns=["runs/alfworld_14b_actions_v1/ppo_*_sweep/best.pt",
                        "runs/alfworld_14b_actions_v1/ppo_*_sweep/history.json"],
    )
    for source in (stage / "runs/alfworld_14b_actions_v1").glob("ppo_*_sweep"):
        if all((source / name).is_file() for name in ("best.pt", "history.json")):
            target = destination / source.name
            target.mkdir(parents=True, exist_ok=True)
            for name in ("best.pt", "history.json"):
                shutil.copy2(source / name, target / name)
catalog = checkpoint_catalog(destination)
if not catalog:
    raise SystemExit("No ALFWorld controllers found; set NOESIS_CHECKPOINTS")
model = os.environ["NOESIS_LLM_MODEL"]
revisions = set()
for artifact in catalog.values():
    _, meta = load_checkpoint(artifact["path"])
    name, sep, revision = meta["tokenizer"].removeprefix("hf:").rpartition("@")
    if not sep:
        raise SystemExit("Checkpoint tokenizer is not revision-pinned")
    tokenizer = HFTokenizer(name, revision=revision)
    validate_identity(meta, model, tokenizer.name)
    validate_profile(meta, get_profile(meta["profile"]))
    revisions.add(revision)
    loop = meta["loop"]
    if loop["context_limit_tokens"] + loop["max_output_tokens"] > 8192:
        raise SystemExit("Checkpoint input + output exceed the 8192-token server limit")
if not task_catalog():
    raise SystemExit("No ALFWorld validation tasks available")
if len(revisions) != 1:
    raise SystemExit("Controllers require different tokenizer revisions; use one matching catalog")
revision = revisions.pop()
path = snapshot_download(model, revision=revision,
                         allow_patterns=["*.json", "*.safetensors", "*.txt",
                                         "*.model", "*.jinja"])
(Path(os.environ["HF_HOME"]) / "dual-model-revision").write_text(revision)
print("Model snapshot:", path)
print("Validated controllers:", len(catalog))
PY
}

wait_http() {
    local url="$1" pid="$2" logfile="$3" timeout="$4" start=$SECONDS
    until curl -fsS --max-time 3 "$url" >/dev/null 2>&1; do
        if ! kill -0 "$pid" 2>/dev/null || (( SECONDS - start >= timeout )); then
            tail -n 60 "$logfile" >&2
            die "service failed or timed out: $url (log: $logfile)"
        fi
        sleep 3
    done
}

cleanup() {
    local pid
    # Only groups started by this invocation, including tensor-parallel workers.
    for pid in "$TUNNEL_PID" "$WEB_PID" "$VLLM_PID"; do
        if [[ -n "$pid" ]]; then kill -TERM -- "-$pid" 2>/dev/null || true; fi
    done
}

start_tunnel() {
    # Explicit --tunnel opt-in only: HTTP Quick Tunnel, never insecure root SSH.
    if ! command -v cloudflared >/dev/null; then
        "$VENV/bin/python" - "$STATE/bin/cloudflared" <<'PY'
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path
req = urllib.request.Request(
    "https://api.github.com/repos/cloudflare/cloudflared/releases/latest",
    headers={"User-Agent": "noesis-dual-launcher"},
)
with urllib.request.urlopen(req, timeout=60) as response:
    release = json.load(response)
asset = next(a for a in release["assets"] if a["name"] == "cloudflared-linux-amd64")
digest = asset.get("digest", "")
if not digest.startswith("sha256:"):
    raise SystemExit("Cloudflared release lacks a SHA256 digest; install it manually")
target = Path(sys.argv[1])
temporary = target.with_suffix(".download")
urllib.request.urlretrieve(asset["browser_download_url"], temporary)
if hashlib.file_digest(temporary.open("rb"), "sha256").hexdigest() != digest[7:]:
    raise SystemExit("Cloudflared checksum mismatch")
os.chmod(temporary, 0o755)
temporary.replace(target)
print("Verified cloudflared", release["tag_name"])
PY
    fi
    export PATH="$STATE/bin:$PATH"
    setsid cloudflared tunnel --no-autoupdate \
        --url "http://127.0.0.1:${NOESIS_WEB_PORT:-8080}" \
        > "$STATE/logs/cloudflared.log" 2>&1 &
    TUNNEL_PID=$!
    local start=$SECONDS url
    while (( SECONDS - start < 90 )); do
        url="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$STATE/logs/cloudflared.log" | head -1 || true)"
        if [[ -n "$url" ]]; then
            printf '\nPUBLIC demo (unauthenticated; anyone with URL can run episodes): %s\n' "$url"
            return
        fi
        kill -0 "$TUNNEL_PID" 2>/dev/null || break
        sleep 2
    done
    die "Cloudflare tunnel failed; see $STATE/logs/cloudflared.log"
}

main() {
    local tunnel=0
    case "${1:-}" in
        --help|-h) usage; return ;;
        --tunnel) tunnel=1 ;;
        "") ;;
        *) usage >&2; return 2 ;;
    esac
    [[ $# -le 1 ]] || die "unexpected arguments"
    check_gpus
    # Check ports before installations/downloads; never reuse somebody else's API.
    for port in "${NOESIS_VLLM_PORT:-8001}" "${NOESIS_WEB_PORT:-8080}"; do
        if (echo >/dev/tcp/127.0.0.1/"$port") 2>/dev/null; then
            die "port $port already occupied; stop its owner or choose another port"
        fi
    done
    bootstrap
    artifacts
    MODEL_REVISION="$(cat "$HF_HOME/dual-model-revision")"
    export NOESIS_LLM_API_KEY="$("$VENV/bin/python" -c 'import secrets; print(secrets.token_hex(24))')"
    export VLLM_API_KEY="$NOESIS_LLM_API_KEY"
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    vllm_command
    log "starting TP=2 FP16 AWQ, V0/XFormers, context 8192"
    setsid "${VLLM_CMD[@]}" > "$STATE/logs/vllm.log" 2>&1 &
    VLLM_PID=$!
    wait_http "http://127.0.0.1:${NOESIS_VLLM_PORT:-8001}/health" "$VLLM_PID" "$STATE/logs/vllm.log" 1200
    # Execute a real generation before declaring inference ready.
    "$VENV/bin/python" - <<'PY'
import json
import os
import urllib.request
payload = {"model": os.environ["NOESIS_LLM_MODEL"],
           "messages": [{"role": "user", "content": "Reply with ready."}],
           "temperature": 0, "max_tokens": 8}
request = urllib.request.Request(
    os.environ["NOESIS_LLM_BASE_URL"] + "/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json",
             "Authorization": "Bearer " + os.environ["NOESIS_LLM_API_KEY"]},
)
with urllib.request.urlopen(request, timeout=180) as response:
    answer = json.load(response)["choices"][0]["message"]["content"]
    assert answer and answer.strip(), "Inference returned no text"
    print("Real inference probe passed:", answer.strip())
PY
    setsid "$VENV/bin/python" -m memory_rl.web --host 127.0.0.1 \
        --port "${NOESIS_WEB_PORT:-8080}" > "$STATE/logs/web.log" 2>&1 &
    WEB_PID=$!
    wait_http "http://127.0.0.1:${NOESIS_WEB_PORT:-8080}/api/meta" "$WEB_PID" "$STATE/logs/web.log" 180
    log "ready: http://127.0.0.1:${NOESIS_WEB_PORT:-8080}; logs: $STATE/logs"
    if [[ "$tunnel" == 1 ]]; then start_tunnel; fi
    # Foreground supervision, not an inactivity/quota bypass. No orphaned engines.
    local children=("$VLLM_PID" "$WEB_PID")
    [[ -z "$TUNNEL_PID" ]] || children+=("$TUNNEL_PID")
    wait -n "${children[@]}" || return $?
    die "a service exited; inspect $STATE/logs"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then main "$@"; fi
