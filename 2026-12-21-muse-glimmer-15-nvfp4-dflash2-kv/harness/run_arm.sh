#!/usr/bin/env bash
# Run one Study 10 arm on 1x RTX PRO 6000 (96 GB VRAM, 218 GB RAM).
# Usage: run_arm.sh <arm_id> <mode>
#   arm_id: A_bf16 | B_nvfp4 | C_nvfp4_kv4 | D_gguf_q4k
#   mode:   smoke | evals | longctx | bench_none | bench_dflash | all
set -euo pipefail
ARM=$1
MODE=${2:-all}
R=${STUDY_ROOT:-$HOME/study10}
export HF_HUB_DISABLE_XET=1
export PATH="$HOME/.local/bin:$PATH"
VENV_EVAL="$R/venv-eval"
LLAMA_BIN="$R/llama.cpp/build/bin/llama-server"
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_CACHE"

PORT=8000
NAME="muse-glimmer-1.5-30b"
SGLANG_IMG="lmsysorg/sglang:dev-cu13-muse-glimmer-15"
O="$R/raw/$ARM"
mkdir -p "$O/evals" "$O/bench" "$O/logs"
log() { echo "[$(date -u +%FT%TZ)] [$ARM/$MODE] $*" | tee -a "$O/logs/timeline.log"; }

cleanup() {
  sudo docker rm -f study10-srv >/dev/null 2>&1 || true
  pkill -f "[l]lama-server" >/dev/null 2>&1 || true
  kill "${SMI:-}" 2>/dev/null || true
}
trap cleanup EXIT

sudo docker rm -f study10-srv >/dev/null 2>&1 || true
pkill -f "[l]lama-server" >/dev/null 2>&1 || true
sleep 2

# Append-only 1s GPU power & utilization log
nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,memory.used,temperature.gpu,clocks.sm \
  --format=csv,nounits -lms 1000 >> "$O/logs/power.csv" &
SMI=$!

start_server() {
  local sub=$1  # none | dflash
  local ctx_mode=${2:-eval}  # eval | sweep
  sudo docker rm -f study10-srv >/dev/null 2>&1 || true
  pkill -f "[l]lama-server" >/dev/null 2>&1 || true
  sleep 2

  local LOG="$O/logs/server_${sub}_${ctx_mode}.log"
  log "starting server variant=$sub ctx_mode=$ctx_mode"
  local T0
  T0=$(date +%s.%N)

  case "$ARM" in
    A_bf16)
      local SPEC_ARGS=""
      if [ "$sub" = "dflash" ]; then
        SPEC_ARGS="--speculative-algorithm DFLASH --speculative-draft-model-path meta-models/Muse-Glimmer-1.5-30B-assistant --speculative-draft-model-revision f8417c127ef82fd30337acd210ea2a89c9f9f65c --speculative-draft-kv-cache-dtype bf16 --speculative-num-draft-tokens 16"
      fi
      sudo docker run -d --name study10-srv --gpus all --ipc=host --network host \
        -v "$HF_CACHE:$HF_CACHE_CONTAINER" \
        -e HF_HUB_DISABLE_XET=1 \
        "$SGLANG_IMG" \
        python3 -m sglang.launch_server \
          --model-path meta-models/Muse-Glimmer-1.5-30B --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa \
          --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
          --tp 1 --mem-fraction-static 0.88 --context-length 65536 \
          --kv-cache-dtype bf16 --disable-radix-cache --enable-metrics $SPEC_ARGS >/dev/null
      sudo docker logs -f study10-srv >> "$LOG" 2>&1 &
      ;;
    B_nvfp4)
      local SPEC_ARGS=""
      if [ "$sub" = "dflash" ]; then
        SPEC_ARGS="--speculative-algorithm DFLASH --speculative-draft-model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --speculative-draft-model-revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 --speculative-draft-model-quantization modelopt_fp4 --speculative-draft-kv-cache-dtype bf16 --speculative-num-draft-tokens 16"
      fi
      sudo docker run -d --name study10-srv --gpus all --ipc=host --network host \
        -v "$HF_CACHE:$HF_CACHE_CONTAINER" \
        -e HF_HUB_DISABLE_XET=1 \
        "$SGLANG_IMG" \
        python3 -m sglang.launch_server \
          --model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 \
          --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
          --tp 1 --mem-fraction-static 0.88 --context-length 131072 \
          --kv-cache-dtype bf16 --disable-radix-cache --enable-metrics $SPEC_ARGS >/dev/null
      sudo docker logs -f study10-srv >> "$LOG" 2>&1 &
      ;;
    C_nvfp4_kv4)
      sudo docker run -d --name study10-srv --gpus all --ipc=host --network host \
        -v "$HF_CACHE:$HF_CACHE_CONTAINER" \
        -e HF_HUB_DISABLE_XET=1 \
        "$SGLANG_IMG" \
        python3 -m sglang.launch_server \
          --model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 \
          --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
          --tp 1 --mem-fraction-static 0.88 --context-length 131072 \
          --kv-cache-dtype nvfp4 --disable-radix-cache --enable-metrics >/dev/null
      sudo docker logs -f study10-srv >> "$LOG" 2>&1 &
      ;;
    D_gguf_q4k)
      local MPATH="$R/models/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
      local DPATH="$R/models/gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
      local SPEC_ARGS=""
      if [ "$sub" = "dflash" ]; then
        SPEC_ARGS="--model-draft $DPATH --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999"
      fi
      local CTX_ARGS="-c 262144 -np 8"
      if [ "$ctx_mode" = "sweep" ]; then
        CTX_ARGS="-c 65536 -np 32"
      fi
      "$LLAMA_BIN" -m "$MPATH" --alias "$NAME" \
        --host 127.0.0.1 --port "$PORT" \
        -ngl 999 -fa on $CTX_ARGS --jinja --no-cache-prompt \
        --metrics $SPEC_ARGS >> "$LOG" 2>&1 &
      ;;
    *)
      echo "Unknown ARM: $ARM" >&2; exit 1 ;;
  esac

  local WAIT=0
  until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
    sleep 3
    WAIT=$((WAIT + 3))
    if [ "$ARM" != "D_gguf_q4k" ]; then
      if ! sudo docker ps --filter "name=study10-srv" --format "{{.Names}}" | grep -q study10-srv; then
        log "ERROR: server container exited early (sub=$sub)"
        tail -n 60 "$LOG" | tee -a "$O/logs/timeline.log"
        echo "STATUS=START_FAILED" > "$O/status_${sub}.txt"
        return 1
      fi
    else
      if ! pgrep -f "[l]lama-server" >/dev/null 2>&1; then
        log "ERROR: llama-server exited early (sub=$sub)"
        tail -n 60 "$LOG" | tee -a "$O/logs/timeline.log"
        echo "STATUS=START_FAILED" > "$O/status_${sub}.txt"
        return 1
      fi
    fi
    if [ "$WAIT" -ge 900 ]; then
      log "ERROR: server startup timed out after 900s (sub=$sub)"
      echo "STATUS=START_TIMEOUT" > "$O/status_${sub}.txt"
      return 1
    fi
  done
  local T1
  T1=$(date +%s.%N)
  echo "$T1 - $T0" | bc > "$O/logs/load_time_${sub}_${ctx_mode}.txt"
  log "server ready in $(cat "$O/logs/load_time_${sub}_${ctx_mode}.txt")s"
  return 0
}

run_evals() {
  start_server none eval
  log "running aime60 k=2"
  "$VENV_EVAL/bin/python" "$R/harness/eval_thinking.py" \
    --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" \
    --benchmark aime60 --k 2 --max-tokens 32768 --concurrency 16 \
    --out "$O/evals/aime60.jsonl"
  log "running lcb_v6"
  "$VENV_EVAL/bin/python" "$R/harness/eval_thinking.py" \
    --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" \
    --benchmark lcb_v6 --k 1 --max-tokens 24576 --concurrency 16 \
    --out "$O/evals/lcb_v6.jsonl"
  if [ "$ARM" != "C_nvfp4_kv4" ]; then
    log "running mmlu_pro_hard"
    "$VENV_EVAL/bin/python" "$R/harness/eval_thinking.py" \
      --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" \
      --mmlu-path "$R/harness/mmlu_pro_hard393.jsonl" \
      --benchmark mmlu_pro_hard --k 1 --max-tokens 16384 --concurrency 24 \
      --out "$O/evals/mmlu_pro_hard.jsonl"
  fi
}

run_longctx() {
  start_server none eval
  log "running frozen long-context eval suite (240 items)"
  "$VENV_EVAL/bin/python" "$R/harness/eval_longctx.py" \
    --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" \
    --dataset "$R/datasets/glimmer15_longctx_eval.jsonl" \
    --conc-32k 8 --conc-128k 3 \
    --out "$O/evals/longctx.jsonl"

  log "running 32K and 128K throughput stress"
  for c in 1 4 8; do
    n=$((c * 2)); [ "$n" -lt 4 ] && n=4
    for r in 1 2; do
      t0=$(date +%s.%N)
      "$VENV_EVAL/bin/python" "$R/harness/bench_longctx.py" \
        --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" \
        --tokenizer "meta-models/Muse-Glimmer-1.5-30B-NVFP4" \
        --input-len 32768 --output-len 256 --concurrency "$c" --num-prompts "$n" --seed "$r" \
        --out "$O/bench/lctx_32k_c${c}_r${r}.json"
      t1=$(date +%s.%N)
      echo "lctx_32k c=$c r=$r t0=$t0 t1=$t1" >> "$O/logs/bench_windows.txt"
    done
  done
  for c in 1 2 4; do
    n=$c; [ "$n" -lt 2 ] && n=2
    t0=$(date +%s.%N)
    "$VENV_EVAL/bin/python" "$R/harness/bench_longctx.py" \
      --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" \
      --tokenizer "meta-models/Muse-Glimmer-1.5-30B-NVFP4" \
      --input-len 126976 --output-len 128 --concurrency "$c" --num-prompts "$n" --seed 1 \
      --out "$O/bench/lctx_128k_c${c}_r1.json"
    t1=$(date +%s.%N)
    echo "lctx_128k c=$c r=1 t0=$t0 t1=$t1" >> "$O/logs/bench_windows.txt"
  done
}

run_sweep() {
  local sub=$1
  local concs=$2
  start_server "$sub" sweep || return 0
  for c in $concs; do
    local n=$((c * 2))
    [ "$n" -lt 4 ] && n=4
    [ "$n" -gt 64 ] && n=64
    for r in 1 2; do
      local t0=$(date +%s.%N)
      "$VENV_EVAL/bin/python" "$R/harness/bench_serve.py" \
        --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" \
        --num-prompts "$n" --max-concurrency "$c" --prompt-words 390 --output-len 1024 --seed "$r" \
        --out "$O/bench/serve_${sub}_c${c}_r${r}.json"
      local t1=$(date +%s.%N)
      echo "serve sub=$sub c=$c r=$r t0=$t0 t1=$t1" >> "$O/logs/bench_windows.txt"
    done
  done
}

if [ "$MODE" = "smoke" ]; then
  start_server none eval
  "$VENV_EVAL/bin/python" "$R/harness/eval_thinking.py" \
    --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" \
    --benchmark aime60 --k 1 --limit 2 --max-tokens 4096 --concurrency 2 \
    --out "$O/evals/smoke_aime.jsonl"
elif [ "$MODE" = "evals" ]; then
  run_evals
elif [ "$MODE" = "longctx" ]; then
  run_longctx
elif [ "$MODE" = "bench_none" ]; then
  if [ "$ARM" = "A_bf16" ]; then
    run_sweep none "1 4 16 32"
  elif [ "$ARM" = "B_nvfp4" ]; then
    run_sweep none "1 2 4 8 16 32 64"
  elif [ "$ARM" = "D_gguf_q4k" ]; then
    run_sweep none "1 2 4 8 16 32"
  fi
elif [ "$MODE" = "bench_dflash" ]; then
  if [ "$ARM" = "A_bf16" ]; then
    run_sweep dflash "1 4 16 32"
  elif [ "$ARM" = "B_nvfp4" ]; then
    run_sweep dflash "1 2 4 8 16 32 64"
  elif [ "$ARM" = "D_gguf_q4k" ]; then
    run_sweep dflash "1 2 4 8 16 32"
  fi
elif [ "$MODE" = "all" ]; then
  run_evals
  if [ "$ARM" = "B_nvfp4" ] || [ "$ARM" = "C_nvfp4_kv4" ]; then
    run_longctx
  fi
  if [ "$ARM" = "A_bf16" ]; then
    run_sweep none "1 4 16 32"
    run_sweep dflash "1 4 16 32"
  elif [ "$ARM" = "B_nvfp4" ]; then
    run_sweep none "1 2 4 8 16 32 64"
    run_sweep dflash "1 2 4 8 16 32 64"
  elif [ "$ARM" = "D_gguf_q4k" ]; then
    run_sweep none "1 2 4 8 16 32"
    run_sweep dflash "1 2 4 8 16 32"
  fi
fi
log "ARM_DONE"
