#!/usr/bin/env bash
# Orchestrate all Study 8 arms with disk hygiene and Method Rule 8 error capture.
set -euo pipefail
R=${STUDY_ROOT:-$HOME/study8}
MODELS_DIR=${MODELS_DIR:-$HOME/models}
export PATH="$R/venv-vllm/bin:$HOME/.local/bin:$PATH"

download_model() {
  local key=$1 repo=$2 sha=$3
  if [ ! -f "$MODELS_DIR/$key/.download_done" ]; then
    echo "[$(date -u +%FT%TZ)] downloading $key ($repo @ $sha)"
    HF_HUB_ENABLE_HF_TRANSFER=1 "$R/venv-vllm/bin/hf" download "$repo" --revision "$sha" --local-dir "$MODELS_DIR/$key" --quiet >/dev/null
    touch "$MODELS_DIR/$key/.download_done"
  fi
}

cleanup_model() {
  local key=$1
  echo "[$(date -u +%FT%TZ)] deleting cached weights $MODELS_DIR/$key to preserve NVMe headroom"
  rm -rf "${MODELS_DIR:?}/$key"
}

run_safe() {
  local arm=$1
  shift
  if ! bash "$R/harness/run_arm.sh" "$arm" "$@"; then
    echo "[$(date -u +%FT%TZ)] WARN: arm $arm exited non-zero (recorded in raw/$arm/status.txt)"
  fi
}

# Group 1: Qwen3-14B-FP8 (Dense full attention, YaRN 4x -> 128K)
download_model q14 "Qwen/Qwen3-14B-FP8" "9a283b4a5efbc09ce247e0ae5b02b744739e525a"
run_safe Q14-BF16    "$MODELS_DIR/q14" "$R/raw/datasets/q14_eval.jsonl" vllm   bfloat16 1 1
run_safe Q14-FP8     "$MODELS_DIR/q14" "$R/raw/datasets/q14_eval.jsonl" vllm   fp8      1 1
run_safe Q14-NVFP4   "$MODELS_DIR/q14" "$R/raw/datasets/q14_eval.jsonl" vllm   nvfp4    1 1
run_safe Q14-SG-BF16 "$MODELS_DIR/q14" "$R/raw/datasets/q14_eval.jsonl" sglang bfloat16 1 0
run_safe Q14-SG-FP8  "$MODELS_DIR/q14" "$R/raw/datasets/q14_eval.jsonl" sglang fp8_e4m3 1 0
cleanup_model q14

# Group 2: Gemma-4-26B-A4B-it-FP8-dynamic (5:1 sliding/global unified K=V MoE, global_hd=512)
download_model g26 "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic" "24225d6fc3613bb4367d1b48953d2c35722c9135"
run_safe G26-BF16    "$MODELS_DIR/g26" "$R/raw/datasets/g26_eval.jsonl" vllm   bfloat16 0 1
run_safe G26-FP8     "$MODELS_DIR/g26" "$R/raw/datasets/g26_eval.jsonl" vllm   fp8      0 1
run_safe G26-NVFP4   "$MODELS_DIR/g26" "$R/raw/datasets/g26_eval.jsonl" vllm   nvfp4    0 1
cleanup_model g26

# Group 3: Qwen3.8-27B-FP8 (Hybrid 3:1 Gated DeltaNet + Full Attention, native 262K)
download_model q27 "Qwen/Qwen3.8-27B-FP8" "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
run_safe Q27-BF16    "$MODELS_DIR/q27" "$R/raw/datasets/q27_eval.jsonl" vllm   bfloat16 0 0
run_safe Q27-FP8     "$MODELS_DIR/q27" "$R/raw/datasets/q27_eval.jsonl" vllm   fp8      0 0
run_safe Q27-NVFP4   "$MODELS_DIR/q27" "$R/raw/datasets/q27_eval.jsonl" vllm   nvfp4    0 0
cleanup_model q27

echo "[$(date -u +%FT%TZ)] ALL_ARMS_FINISHED"
