#!/usr/bin/env bash
set -euo pipefail

GPU_TAG="${1:?Usage: run_gpu.sh <l4|l40s|h100> [quality_limit]}"
QUALITY_LIMIT="${2:-180}"

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HARNESS_DIR="$STUDY_DIR/harness"
VENV_ROOT="${VENV_ROOT:-$STUDY_DIR/.venvs}"
OUT_DIR="$STUDY_DIR/raw"
mkdir -p "$OUT_DIR"

export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false

run_arm() {
  local venv="$1"
  local script="$2"
  shift 2
  echo "=== Running $script ($*) on $GPU_TAG ==="
  "$VENV_ROOT/$venv/bin/python" "$HARNESS_DIR/$script" --gpu "$GPU_TAG" --out "$OUT_DIR" --quality-limit "$QUALITY_LIMIT" "$@" || {
    echo "WARN: $script exited non-zero on $GPU_TAG; continuing"
  }
}

run_arm kokoro arm_kokoro.py
run_arm chatterbox arm_chatterbox.py
run_arm qwen_tts arm_qwen_tts.py --arm C_qwen3_tts_0_6b
run_arm qwen_tts arm_qwen_tts.py --arm D_qwen3_tts_1_7b
run_arm f5 arm_f5.py
run_arm orpheus arm_orpheus.py

if [ "$QUALITY_LIMIT" -ge 180 ]; then
  echo "=== Scoring all WAVs on $GPU_TAG ==="
  "$VENV_ROOT/eval/bin/python" "$HARNESS_DIR/score_audio.py" --raw-gpu-dir "$OUT_DIR/$GPU_TAG"
fi

echo "=== Completed $GPU_TAG ==="
