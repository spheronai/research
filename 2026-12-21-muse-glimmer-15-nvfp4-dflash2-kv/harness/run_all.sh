#!/usr/bin/env bash
# Master Study 10 runner on 1x RTX PRO 6000 (96 GB VRAM, 218 GB RAM).
# Runs smallest/fastest arms first and cleans up weights between arms to keep NVMe usage safe.
set -euo pipefail
R=${STUDY_ROOT:-$HOME/study10}
export HF_HUB_DISABLE_XET=1
export PATH="$HOME/.local/bin:$PATH"
H="$R/harness"

bash "$H/setup.sh"

# 1. Arm B (NVFP4, BF16 KV) + DFlash-2 (~19.3 GB total weights)
bash "$H/run_arm.sh" B_nvfp4 all

# 2. Arm C (NVFP4, hybrid NVFP4 global / BF16 SWA KV) - reuses NVFP4 weights
bash "$H/run_arm.sh" C_nvfp4_kv4 all

# Clean NVFP4 weights before pulling BF16 + DFlash (~65 GB)
rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4"*

# 3. Arm A (BF16 reference + DFlash-2)
bash "$H/run_arm.sh" A_bf16 all

# Clean BF16 weights before pulling GGUF (~17.6 GB)
rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--meta-models--Muse-Glimmer-1.5-30B"*

# 4. Arm D (INT4-Q4_K GGUF + DFlash-2 in llama.cpp)
mkdir -p "$R/models/gguf"
"$R/venv-eval/bin/huggingface-cli" download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  --revision 916bf4e6737f6e99751310a7d4c569f21da516aa \
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --local-dir "$R/models/gguf"
bash "$H/run_arm.sh" D_gguf_q4k all

echo "STUDY10_ALL_DONE"
