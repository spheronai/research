#!/usr/bin/env bash
# Run all Study 4 arms sequentially; stops immediately on any server failure.
set -euo pipefail
R=${STUDY_ROOT:-$HOME/study4}
MODELS_DIR=${MODELS_DIR:-$HOME/models}
mkdir -p "$R/raw/logs"

echo "[$(date -u +%FT%TZ)] RUN_ALL start" | tee -a "$R/raw/logs/run_all.log"
GPU_UTIL=0.90 bash "$R/harness/run_arm.sh" A "$MODELS_DIR/A" bfloat16 full
GPU_UTIL=0.90 bash "$R/harness/run_arm.sh" B "$MODELS_DIR/B" bfloat16 full
GPU_UTIL=0.85 bash "$R/harness/run_arm.sh" C "$MODELS_DIR/C" bfloat16 full
GPU_UTIL=0.90 bash "$R/harness/run_arm.sh" D "$MODELS_DIR/D" bfloat16 full
GPU_UTIL=0.85 bash "$R/harness/run_arm.sh" F "$MODELS_DIR/C" auto kvonly
echo "[$(date -u +%FT%TZ)] RUN_ALL_DONE" | tee -a "$R/raw/logs/run_all.log"
