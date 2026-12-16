#!/usr/bin/env bash
# Node setup for Study 8 (KV cache quantization at long context).
set -euo pipefail
R=${STUDY_ROOT:-$HOME/study8}
MODELS_DIR=${MODELS_DIR:-$HOME/models}
mkdir -p "$R/raw/env" "$R/raw/logs" "$R/raw/datasets" "$MODELS_DIR"
exec > >(tee -a "$R/raw/logs/setup.log") 2>&1

echo "[$(date -u +%FT%TZ)] setup start"
sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv python3-dev build-essential jq curl bc ninja-build >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

VENV_VLLM="$R/venv-vllm"
VENV_SGLANG="$R/venv-sglang"
VENV_EVAL="$R/venv-eval"

if [ ! -x "$VENV_VLLM/bin/vllm" ]; then
  uv venv -q --python 3.12 "$VENV_VLLM"
  VIRTUAL_ENV="$VENV_VLLM" uv pip install -q "vllm==0.35.0" "huggingface_hub[hf_xet]" hf_transfer ninja
fi

if [ ! -x "$VENV_SGLANG/bin/python" ]; then
  uv venv -q --python 3.12 "$VENV_SGLANG"
  VIRTUAL_ENV="$VENV_SGLANG" uv pip install -q "sglang==1.0.0" "huggingface_hub[hf_xet]" hf_transfer ninja
fi

if [ ! -x "$VENV_EVAL/bin/python" ]; then
  uv venv -q --python 3.12 "$VENV_EVAL"
  VIRTUAL_ENV="$VENV_EVAL" uv pip install -q openai aiohttp datasets pandas pyarrow transformers huggingface_hub hf_transfer numpy tqdm jinja2
fi

# Environment record
nvidia-smi -q > "$R/raw/env/nvidia-smi-q.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv > "$R/raw/env/gpu.csv"
VIRTUAL_ENV="$VENV_VLLM" uv pip freeze > "$R/raw/env/pip-freeze-vllm.txt"
VIRTUAL_ENV="$VENV_SGLANG" uv pip freeze > "$R/raw/env/pip-freeze-sglang.txt"
VIRTUAL_ENV="$VENV_EVAL" uv pip freeze > "$R/raw/env/pip-freeze-eval.txt"
{ uname -a; lsb_release -a 2>/dev/null || true; nvcc --version 2>/dev/null || true; lscpu | head -20; free -g; df -h "$MODELS_DIR"; } > "$R/raw/env/system.txt"

# Build frozen per-family datasets (RULER 32K + 128K + OpenAI MRCR 8-needle 64K-124K)
"$VENV_EVAL/bin/python" "$R/harness/build_datasets.py" --out-dir "$R/raw/datasets"

echo "[$(date -u +%FT%TZ)] SETUP_DONE"
