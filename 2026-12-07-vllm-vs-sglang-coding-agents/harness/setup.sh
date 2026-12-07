#!/usr/bin/env bash
set -euxo pipefail
exec > >(tee -a ~/study6/raw/logs/setup.log) 2>&1

export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME=${WORKDIR:-.}/hf
mkdir -p ${WORKDIR:-.}/hf ${WORKDIR:-.}/study6/{raw/env,raw/bench,raw/logs,harness,results}

# Install uv and CLI tools
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="${WORKDIR:-.}/.local/bin:$PATH"

# Install harnesses in isolated venvs via uv tool
uv tool install --python 3.12 "agentx-harness==1.0.7" &
uv tool install --python 3.12 "agentperf-local==0.4.0" &
uv venv --python 3.12 ${WORKDIR:-.}/study6/.venv
uv pip install --python ${WORKDIR:-.}/study6/.venv/bin/python "huggingface_hub[cli,hf_transfer]" datasets aiohttp requests numpy scipy &

# Pull exact pinned Docker images in parallel
docker pull vllm/vllm-openai:v0.34.0 &
docker pull vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d &
docker pull lmsysorg/sglang:v1.0.0-cu130 &
docker pull lmsysorg/sglang:inkling-2-mini &

wait

# Download models + pin commit SHAs
${WORKDIR:-.}/study6/.venv/bin/python - <<'PY'
import os, json
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import snapshot_download, HfApi
from concurrent.futures import ThreadPoolExecutor

api = HfApi()
targets = [
    ("Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8", None),
    ("thinkingmachines/Inkling-2-Mini", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"),
]
meta = {}
def dl(item):
    repo, rev = item
    info = api.model_info(repo, revision=rev)
    path = snapshot_download(repo_id=repo, revision=info.sha, local_dir_use_symlinks=False)
    return repo, {"sha": info.sha, "path": path}

with ThreadPoolExecutor(max_workers=2) as ex:
    for repo, m in ex.map(dl, targets):
        meta[repo] = m

with open("${WORKDIR:-.}/study6/raw/env/models.json", "w") as f:
    json.dump(meta, f, indent=2)
print("MODELS_DOWNLOADED", json.dumps(meta, indent=2))
PY

# Capture full environment metadata
{
  echo "=== DATE ==="
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  echo "=== UNAME ==="
  uname -a
  echo "=== GPU ==="
  nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv
  echo "=== DOCKER IMAGES ==="
  for img in \
    "vllm/vllm-openai:v0.34.0" \
    "vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d" \
    "lmsysorg/sglang:v1.0.0-cu130" \
    "lmsysorg/sglang:inkling-2-mini"; do
    echo -n "$img -> "
    docker image inspect "$img" --format '{{index .RepoDigests 0}}' || echo "MISSING"
  done
  echo "=== HARNESS VERSIONS ==="
  ${WORKDIR:-.}/.local/bin/agentx --help | head -n 5 || true
  ${WORKDIR:-.}/.local/bin/agentperf-local --version || true
  ${WORKDIR:-.}/study6/.venv/bin/pip freeze
} > ${WORKDIR:-.}/study6/raw/env/env_summary.txt

df -h /
echo "SETUP_ALL_DONE"
