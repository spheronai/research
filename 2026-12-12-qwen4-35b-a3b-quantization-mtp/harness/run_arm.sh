#!/usr/bin/env bash
# Run one Study 7 arm on 1x RTX PRO 6000 (96 GB VRAM, 218 GB RAM).
# Usage: run_arm.sh <arm_id> <mode>
#   arm_id: A_bf16 | B_fp8 | C_nvfp4 | D_gguf_udq4 | E_gguf_gsq_iq3xxs | F_fp8_vllm
#   mode:   evals | bench_none | bench_mtp | bench_dflash2 | all
set -euo pipefail
ARM=$1
MODE=${2:-all}
R=${STUDY_ROOT:-$HOME/study7}
export HF_HUB_DISABLE_XET=1
export PATH="$HOME/.local/bin:$PATH"
VENV_EVAL="$R/venv-eval"
LLAMA_BIN="$R/llama.cpp/build/bin/llama-server"
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_CACHE"

PORT=8000
NAME="qwen4-35b-a3b"
O="$R/raw/$ARM"
mkdir -p "$O/evals" "$O/bench" "$O/logs"
log() { echo "[$(date -u +%FT%TZ)] [$ARM/$MODE] $*" | tee -a "$O/logs/timeline.log"; }

cleanup() {
  sudo docker rm -f study7-srv >/dev/null 2>&1 || true
  pkill -f "[l]lama-server" >/dev/null 2>&1 || true
  kill "${SMI:-}" 2>/dev/null || true
}
trap cleanup EXIT

# Ensure clean port
sudo docker rm -f study7-srv >/dev/null 2>&1 || true
pkill -f "[l]lama-server" >/dev/null 2>&1 || true
sleep 2

# Append-only 1s GPU power & utilization log
nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,memory.used,temperature.gpu,clocks.sm \
  --format=csv,nounits -lms 1000 >> "$O/logs/power.csv" &
SMI=$!

start_server() {
  local sub=$1  # none | mtp | dflash2
  sudo docker rm -f study7-srv >/dev/null 2>&1 || true
  pkill -f "[l]lama-server" >/dev/null 2>&1 || true
  sleep 2

  local LOG="$O/logs/server_${sub}.log"
  log "starting server variant=$sub"
  local T0
  T0=$(date +%s.%N)

  case "$ARM" in
    A_bf16)
      local SPEC_ARGS=""
      if [ "$sub" = "mtp" ]; then
        SPEC_ARGS="--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4"
      fi
      sudo docker run -d --name study7-srv --gpus all --ipc=host --network host \
        -e HF_HOME=/opt/hf -v "$HF_CACHE:/opt/hf" \
        -e HF_HUB_DISABLE_XET=1 \
        lmsysorg/sglang:qwen4 \
        python3 -m sglang.launch_server \
          --model-path Qwen/Qwen4-35B-A3B --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
          --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
          --trust-remote-code --tp 1 --mem-fraction-static 0.85 \
          --ple-offload-backend file \
          --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer \
          --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16 \
          --reasoning-parser qwen4 --tool-call-parser qwen4 \
          --enable-metrics $SPEC_ARGS >/dev/null
      sudo docker logs -f study7-srv >> "$LOG" 2>&1 &
      ;;
    B_fp8)
      local SPEC_ARGS=""
      if [ "$sub" = "mtp" ]; then
        SPEC_ARGS="--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4"
      elif [ "$sub" = "dflash2" ]; then
        SPEC_ARGS="--speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 --speculative-draft-model-revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --speculative-use-block-verification"
      fi
      sudo docker run -d --name study7-srv --gpus all --ipc=host --network host \
        -e HF_HOME=/opt/hf -v "$HF_CACHE:/opt/hf" \
        -e HF_HUB_DISABLE_XET=1 \
        lmsysorg/sglang:qwen4 \
        python3 -m sglang.launch_server \
          --model-path Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e \
          --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
          --trust-remote-code --tp 1 --mem-fraction-static 0.65 \
          --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer \
          --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16 \
          --reasoning-parser qwen4 --tool-call-parser qwen4 \
          --enable-metrics $SPEC_ARGS >/dev/null
      sudo docker logs -f study7-srv >> "$LOG" 2>&1 &
      ;;
    C_nvfp4)
      local SPEC_ARGS=""
      if [ "$sub" = "mtp" ]; then
        SPEC_ARGS="--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4"
      elif [ "$sub" = "dflash2" ]; then
        SPEC_ARGS="--speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 --speculative-draft-model-revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --speculative-use-block-verification"
      fi
      sudo docker run -d --name study7-srv --gpus all --ipc=host --network host \
        -e HF_HOME=/opt/hf -v "$HF_CACHE:/opt/hf" \
        -e HF_HUB_DISABLE_XET=1 \
        lmsysorg/sglang:qwen4 \
        python3 -m sglang.launch_server \
          --model-path RadixArk/Qwen4-35B-A3B-NVFP4 --revision b5e5f103d0413640b83981af5b9cb932fd0e6d53 \
          --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
          --trust-remote-code --tp 1 --mem-fraction-static 0.85 \
          --no-ple-offload-embedding --chunked-prefill-size 8192 \
          --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer \
          --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16 \
          --reasoning-parser qwen4 --tool-call-parser qwen4 \
          --enable-metrics $SPEC_ARGS >/dev/null
      sudo docker logs -f study7-srv >> "$LOG" 2>&1 &
      ;;
    D_gguf_udq4)
      local MPATH="$R/models/udq4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
      local SPEC_ARGS=""
      if [ "$sub" = "mtp" ]; then
        SPEC_ARGS="--spec-type draft-mtp --spec-draft-n-max 3"
      elif [ "$sub" = "dflash2" ]; then
        SPEC_ARGS="-md $R/models/udq4/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 8"
      fi
      "$LLAMA_BIN" -m "$MPATH" --alias "$NAME" \
        --host 127.0.0.1 --port "$PORT" \
        -ngl 99 -c 131072 -np 32 --jinja --reasoning-format deepseek \
        --metrics $SPEC_ARGS >> "$LOG" 2>&1 &
      ;;
    E_gguf_gsq_iq3xxs)
      local MPATH="$R/models/gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
      local SPEC_ARGS=""
      if [ "$sub" = "mtp" ]; then
        SPEC_ARGS="--spec-type draft-mtp --spec-draft-n-max 3"
      fi
      "$LLAMA_BIN" -m "$MPATH" --alias "$NAME" \
        --host 127.0.0.1 --port "$PORT" \
        -ngl 99 -c 131072 -np 32 --jinja --reasoning-format deepseek \
        --metrics $SPEC_ARGS >> "$LOG" 2>&1 &
      ;;
    F_fp8_vllm)
      local SPEC_ARGS=""
      if [ "$sub" = "mtp" ]; then
        SPEC_ARGS="--speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":3,\"index_share_for_mtp_iteration\":true}"
      fi
      sudo docker run -d --name study7-srv --gpus all --ipc=host --network host \
        -e HF_HOME=/opt/hf -v "$HF_CACHE:/opt/hf" \
        -e HF_HUB_DISABLE_XET=1 \
        vllm/vllm-openai:qwen4 \
        Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e \
        --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
        --trust-remote-code --tensor-parallel-size 1 --max-model-len 65536 \
        --disable-flashinfer-autotune --enable-prefix-caching \
        --reasoning-parser qwen4 --tool-call-parser qwen4 \
        $SPEC_ARGS >/dev/null
      sudo docker logs -f study7-srv >> "$LOG" 2>&1 &
      ;;
    *)
      echo "Unknown ARM: $ARM" >&2; exit 1 ;;
  esac

  local WAIT=0
  until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; do
    sleep 3
    WAIT=$((WAIT+3))
    if [ "$WAIT" -gt 1200 ]; then
      log "TIMEOUT waiting for server health after 1200s"
      tail -n 60 "$LOG" | tee -a "$O/logs/timeline.log"
      exit 2
    fi
    if [[ "$ARM" == A_* || "$ARM" == B_* || "$ARM" == C_* || "$ARM" == F_* ]]; then
      if ! sudo docker ps -q -f name=study7-srv | grep -q .; then
        log "CONTAINER CRASHED during startup"
        tail -n 60 "$LOG" | tee -a "$O/logs/timeline.log"
        exit 2
      fi
    else
      if ! pgrep -f "[l]lama-server" >/dev/null; then
        log "LLAMA-SERVER CRASHED during startup"
        tail -n 60 "$LOG" | tee -a "$O/logs/timeline.log"
        exit 2
      fi
    fi
  done
  local T1
  T1=$(date +%s.%N)
  local LOAD
  LOAD=$(echo "$T1 - $T0" | bc)
  log "healthy variant=$sub load_s=$LOAD"
  echo "$LOAD" > "$O/logs/load_${sub}_seconds.txt"
}

run_evals() {
  local ENGINE="sglang"
  [[ "$ARM" == D_* || "$ARM" == E_* ]] && ENGINE="llamacpp"
  [[ "$ARM" == F_* ]] && ENGINE="vllm"

  local CONC_AIME=20
  local CONC_LCB=24
  local CONC_MMLU=32
  if [ "$ENGINE" = "llamacpp" ]; then
    CONC_AIME=12
    CONC_LCB=16
    CONC_MMLU=16
  fi

  log "sanity thinking check"
  curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Put the answer in \\\\boxed{}.\"}],\"max_tokens\":1024,\"temperature\":1.0,\"top_p\":0.95}" \
    > "$O/logs/sanity.json"

  log "eval aime60 start"
  "$VENV_EVAL/bin/python" "$R/harness/eval_qwen4.py" \
    --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" --engine "$ENGINE" \
    --benchmark aime60 --k 4 --max-tokens 32768 --concurrency "$CONC_AIME" \
    --out "$O/evals/aime60.jsonl" >> "$O/logs/eval-aime60.log" 2>&1
  log "eval aime60 done $(tail -n 1 "$O/logs/eval-aime60.log")"

  log "eval lcb_v6 start"
  "$VENV_EVAL/bin/python" "$R/harness/eval_qwen4.py" \
    --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" --engine "$ENGINE" \
    --benchmark lcb_v6 --k 1 --max-tokens 24576 --concurrency "$CONC_LCB" \
    --out "$O/evals/lcb_v6.jsonl" >> "$O/logs/eval-lcb_v6.log" 2>&1
  log "eval lcb_v6 done $(tail -n 1 "$O/logs/eval-lcb_v6.log")"

  log "eval mmlu_pro_hard start"
  "$VENV_EVAL/bin/python" "$R/harness/eval_qwen4.py" \
    --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" --engine "$ENGINE" \
    --benchmark mmlu_pro_hard --mmlu-path "$R/harness/mmlu_pro_hard393_ids.json" \
    --k 1 --max-tokens 16384 --concurrency "$CONC_MMLU" \
    --out "$O/evals/mmlu_pro_hard.jsonl" >> "$O/logs/eval-mmlu.log" 2>&1
  log "eval mmlu_pro_hard done $(tail -n 1 "$O/logs/eval-mmlu.log")"
}

run_bench() {
  local sub=$1
  local CS="$2"
  for C in $CS; do
    local N=$(( C*2 ))
    [ "$N" -lt 4 ] && N=4
    [ "$N" -gt 64 ] && N=64
    for REP in 1 2; do
      local OUTJSON="$O/bench/${sub}_c${C}_r${REP}.json"
      if [ -f "$OUTJSON" ]; then
        log "bench $sub c=$C r=$REP exists, skip"
        continue
      fi
      echo "$sub,$C,$REP,start,$(date +%s.%N)" >> "$O/bench/windows.csv"
      "$VENV_EVAL/bin/python" "$R/harness/bench_serve.py" \
        --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" \
        --num-prompts "$N" --max-concurrency "$C" --output-len 1024 --seed "$REP" \
        --out "$OUTJSON" >> "$O/logs/bench_${sub}.log" 2>&1
      echo "$sub,$C,$REP,end,$(date +%s.%N)" >> "$O/bench/windows.csv"
      log "bench $sub c=$C r=$REP $(cat "$OUTJSON" | jq -c '{out_tps:.output_throughput,tpot50:.median_tpot_ms,ttft95:.p95_ttft_ms}')"
    done
  done
}

# Pre-download GGUFs if needed
if [ "$ARM" = "D_gguf_udq4" ] && [ ! -d "$R/models/udq4/UD-Q4_K_XL" ]; then
  log "downloading unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL + dflash"
  "$VENV_EVAL/bin/huggingface-cli" download unsloth/Qwen4-35B-A3B-GGUF \
    --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
    --include "UD-Q4_K_XL/*.gguf" "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf" \
    --local-dir "$R/models/udq4"
fi
if [ "$ARM" = "E_gguf_gsq_iq3xxs" ] && [ ! -d "$R/models/gsq" ]; then
  log "downloading ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF IQ3_XXS + ngram-BF16"
  "$VENV_EVAL/bin/huggingface-cli" download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
    --revision 5ad37d0645bfce69cab202c1077fad1243e25bed \
    --include "*IQ3_XXS*.gguf" "ngram/Qwen4-35B-A3B-ngram-BF16.gguf" \
    --local-dir "$R/models/gsq"
  ln -sf "$R/models/gsq/ngram/Qwen4-35B-A3B-ngram-BF16.gguf" \
    "$R/models/gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
fi

case "$ARM" in
  A_bf16)
    if [[ "$MODE" == "all" || "$MODE" == "evals" ]]; then start_server none; run_evals; run_bench none "1 4 16 32"; fi
    if [[ "$MODE" == "all" || "$MODE" == "bench_mtp" ]]; then start_server mtp; run_bench mtp "1 4 16 32"; fi
    ;;
  B_fp8)
    if [[ "$MODE" == "all" || "$MODE" == "evals" ]]; then start_server none; run_evals; run_bench none "1 2 4 8 16 32 64"; fi
    if [[ "$MODE" == "all" || "$MODE" == "bench_mtp" ]]; then start_server mtp; run_bench mtp "1 2 4 8 16 32 64"; fi
    if [[ "$MODE" == "all" || "$MODE" == "bench_dflash2" ]]; then start_server dflash2; run_bench dflash2 "1 2 4 8 16 32 64"; fi
    ;;
  C_nvfp4)
    if [[ "$MODE" == "all" || "$MODE" == "evals" ]]; then start_server none; run_evals; run_bench none "1 2 4 8 16 32 64"; fi
    if [[ "$MODE" == "all" || "$MODE" == "bench_mtp" ]]; then start_server mtp; run_bench mtp "1 2 4 8 16 32 64"; fi
    if [[ "$MODE" == "all" || "$MODE" == "bench_dflash2" ]]; then start_server dflash2; run_bench dflash2 "1 2 4 8 16 32 64"; fi
    ;;
  D_gguf_udq4)
    if [[ "$MODE" == "all" || "$MODE" == "evals" ]]; then start_server none; run_evals; run_bench none "1 2 4 8 16 32"; fi
    if [[ "$MODE" == "all" || "$MODE" == "bench_mtp" ]]; then start_server mtp; run_bench mtp "1 2 4 8 16 32"; fi
    ;;
  E_gguf_gsq_iq3xxs)
    if [[ "$MODE" == "all" || "$MODE" == "evals" ]]; then start_server none; run_evals; run_bench none "1 4 16 32"; fi
    if [[ "$MODE" == "all" || "$MODE" == "bench_mtp" ]]; then start_server mtp; run_bench mtp "1 4 16 32"; fi
    ;;
  F_fp8_vllm)
    sudo docker pull vllm/vllm-openai:qwen4
    if [[ "$MODE" == "all" || "$MODE" == "bench_none" ]]; then start_server none; run_bench none "1 4 16 32"; fi
    if [[ "$MODE" == "all" || "$MODE" == "bench_mtp" ]]; then start_server mtp; run_bench mtp "1 4 16 32"; fi
    ;;
esac
log "ARM_DONE $ARM $MODE"
