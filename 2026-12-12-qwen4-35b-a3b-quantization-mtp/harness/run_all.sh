#!/usr/bin/env bash
# Master runner for Study 7 on 1x RTX PRO 6000 (manages disk budget across arms).
set -euo pipefail
R=${STUDY_ROOT:-$HOME/study7}
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"

bash "$R/harness/setup.sh"

# Run Arm B (FP8) + Arm C (NVFP4) first as pilot & speed check
bash "$R/harness/run_arm.sh" B_fp8 all
bash "$R/harness/run_arm.sh" C_nvfp4 all
# Clean NVFP4 cache after C finishes (keep FP8 briefly for Arm F or re-pull)
rm -rf "$HF_CACHE"/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4

# Arm F (vLLM engine control on FP8)
bash "$R/harness/run_arm.sh" F_fp8_vllm all
rm -rf "$HF_CACHE"/hub/models--Qwen--Qwen4-35B-A3B-FP8

# Arm A (BF16 reference, 114 GB)
bash "$R/harness/run_arm.sh" A_bf16 all
rm -rf "$HF_CACHE"/hub/models--Qwen--Qwen4-35B-A3B

# Arm D (Unsloth UD-Q4_K_XL GGUF)
bash "$R/harness/run_arm.sh" D_gguf_udq4 all
rm -rf "$R/models/udq4"

# Arm E (ISTA-DASLab GSQ-RCO IQ3_XXS GGUF)
bash "$R/harness/run_arm.sh" E_gguf_gsq_iq3xxs all
rm -rf "$R/models/gsq"

echo "ALL_ARMS_DONE"
