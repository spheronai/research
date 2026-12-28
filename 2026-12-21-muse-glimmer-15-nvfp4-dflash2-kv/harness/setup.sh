#!/usr/bin/env bash
# Study 10 one-time machine setup on 1x RTX PRO 6000 Blackwell (Ubuntu 24.04).
set -euo pipefail
R=${STUDY_ROOT:-$HOME/study10}
mkdir -p "$R/raw/env" "$R/models" "$R/harness" "$R/datasets"
export HF_HUB_DISABLE_XET=1
export DEBIAN_FRONTEND=noninteractive

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$R/raw/env/setup.log"; }

log "system check"
sudo -E apt-get update -qq
sudo -E apt-get install -y -qq jq bc git cmake build-essential curl libcurl4-openssl-dev ninja-build ccache

if ! command -v docker >/dev/null 2>&1; then
  log "installing docker.io"
  sudo -E apt-get install -y -qq docker.io
  sudo systemctl enable --now docker
fi
if ! docker info 2>/dev/null | grep -qi nvidia; then
  log "installing nvidia-container-toolkit"
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo -E apt-get update -qq
  sudo -E apt-get install -y -qq nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
fi
sudo usermod -aG docker "$USER" || true

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

if [ ! -d "$R/venv-eval" ]; then
  uv venv "$R/venv-eval" --python 3.12
  uv pip install --python "$R/venv-eval/bin/python" \
    "openai>=1.55" "datasets>=3.0" "huggingface_hub>=0.26" "transformers>=4.48" \
    "pandas" "pyarrow" "aiohttp" "jinja2" "math-verify" "numpy"
fi

# Build ggml-org/llama.cpp at pinned SHA (includes Muse Glimmer 1.5 PR #35153)
LLAMA_SHA="d0a75b311e636c2aee571ba7ef0b555a60370523"
if [ ! -x "$R/llama.cpp/build/bin/llama-server" ]; then
  log "cloning & building llama.cpp @ $LLAMA_SHA"
  rm -rf "$R/llama.cpp"
  git clone https://github.com/ggml-org/llama.cpp.git "$R/llama.cpp"
  cd "$R/llama.cpp"
  git checkout "$LLAMA_SHA"
  cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=ON
  cmake --build build --config Release -j"$(nproc)" --target llama-server llama-cli
  cd "$R"
fi

# Pull pinned SGLang Muse Glimmer 1.5 image
SGLANG_IMG="lmsysorg/sglang:dev-cu13-muse-glimmer-15"
log "pulling $SGLANG_IMG"
sudo docker pull "$SGLANG_IMG"

# Build frozen 240-item long-context dataset
if [ ! -f "$R/datasets/glimmer15_longctx_eval.jsonl" ]; then
  log "building frozen long-context dataset"
  "$R/venv-eval/bin/python" "$R/harness/build_datasets.py" --out-dir "$R/datasets"
fi

# Record environment facts
nvidia-smi -q > "$R/raw/env/nvidia_smi_q.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total,pci.bus_id --format=csv > "$R/raw/env/gpu.csv"
lscpu > "$R/raw/env/lscpu.txt"
free -h > "$R/raw/env/free.txt"
df -h > "$R/raw/env/df.txt"
sudo docker images --digests > "$R/raw/env/docker_images.txt"
sudo docker inspect --format '{{json .RepoDigests}}' "$SGLANG_IMG" > "$R/raw/env/sglang_digest.json" || true
"$R/llama.cpp/build/bin/llama-server" --version > "$R/raw/env/llama_server_version.txt" 2>&1 || true
uv pip freeze --python "$R/venv-eval/bin/python" > "$R/raw/env/venv_eval_freeze.txt"
log "SETUP_DONE"
