#!/usr/bin/env bash
# Run one Study 4 arm: start vLLM 0.34.0 on 127.0.0.1 with thinking ON and --reasoning-parser qwen3,
# sample GPU power/utilization (append mode!), run thinking evals and dense SLA throughput sweep.
# Usage: run_arm.sh <arm> <model_dir> <kv_cache_dtype> <steps>
# steps: full = aime60,math500,mmlu_pro_hard,bench   kvonly = aime60,math500
set -euo pipefail
ARM=$1; MODEL=$2; KV=$3; MODE=${4:-full}
case "$MODE" in
  full) STEPS="aime60,math500,mmlu_pro_hard,bench" ;;
  kvonly) STEPS="aime60,math500" ;;
  *) STEPS="$MODE" ;;
esac
has() { [[ ",$STEPS," == *",$1,"* ]]; }

R=${STUDY_ROOT:-$HOME/study4}
O="$R/raw/$ARM"
mkdir -p "$O/evals" "$O/bench" "$O/logs"
VENV_VLLM="$R/venv-vllm"
VENV_EVAL="$R/venv-eval"
export PATH="$VENV_VLLM/bin:$HOME/.local/bin:$PATH"

PORT=8000
NAME=qwen38-27b
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$O/logs/timeline.log"; }

# Ensure no stale vllm process
if pgrep -f "[v]llm serve" >/dev/null 2>&1; then
  log "killing stale vllm process"
  pkill -f "[v]llm serve" || true
  sleep 3
fi

# Append GPU power & utilization log (Study 1 lesson: never overwrite!)
nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,memory.used,temperature.gpu,clocks.sm \
  --format=csv,nounits -lms 1000 >> "$O/logs/power.csv" &
SMI=$!
cleanup() {
  kill "${SRV:-}" 2>/dev/null || true
  wait "${SRV:-}" 2>/dev/null || true
  kill "${SMI:-}" 2>/dev/null || true
}
trap cleanup EXIT

log "serve start arm=$ARM model=$MODEL kv=$KV mode=$MODE gpu_util=${GPU_UTIL:-0.90}"
T0=$(date +%s.%N)
"$VENV_VLLM/bin/vllm" serve "$MODEL" \
  --served-model-name "$NAME" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --max-model-len 40960 \
  --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
  --max-num-seqs 256 \
  --seed 0 \
  --kv-cache-dtype "$KV" \
  --disable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": true}' \
  >> "$O/logs/server.log" 2>&1 &
SRV=$!

until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
  if ! kill -0 "$SRV" 2>/dev/null; then
    log "SERVER DIED during load - stopping run (Study 1 rule)"
    tail -n 60 "$O/logs/server.log" | tee -a "$O/logs/timeline.log"
    exit 2
  fi
  sleep 2
done
T1=$(date +%s.%N)
LOAD=$(echo "$T1 - $T0" | bc)
log "healthy load_s=$LOAD"
echo "$LOAD" > "$O/load_seconds.txt"

# Thinking-ON sanity check: verify reasoning field is populated and answer is clean
curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Put the answer in \\\\boxed{}.\"}],\"max_tokens\":1024,\"temperature\":0.6,\"top_p\":0.95}" \
  > "$O/logs/sanity.json"
log "sanity: $(jq -c '{finish:.choices[0].finish_reason, has_reasoning:((.choices[0].message.reasoning_content // .choices[0].message.reasoning // "") | length), content:(.choices[0].message.content // "" | .[0:120])}' "$O/logs/sanity.json")"

if has aime60; then
  log "eval aime60 start"
  "$VENV_EVAL/bin/python" "$R/harness/eval_thinking.py" \
    --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" \
    --benchmark aime60 --k 2 --max-tokens 32768 --concurrency 20 \
    --out "$O/evals/aime60.jsonl" >> "$O/logs/eval-aime60.log" 2>&1
  log "eval aime60 done $(tail -n 1 "$O/logs/eval-aime60.log")"
fi

if has math500; then
  log "eval math500 start"
  "$VENV_EVAL/bin/python" "$R/harness/eval_thinking.py" \
    --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" \
    --benchmark math500 --k 1 --max-tokens 16384 --concurrency 48 \
    --out "$O/evals/math500.jsonl" >> "$O/logs/eval-math500.log" 2>&1
  log "eval math500 done $(tail -n 1 "$O/logs/eval-math500.log")"
fi

if has mmlu_pro_hard; then
  log "eval mmlu_pro_hard start"
  "$VENV_EVAL/bin/python" "$R/harness/eval_thinking.py" \
    --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" \
    --benchmark mmlu_pro_hard --mmlu-path "$R/harness/mmlu_pro_hard393.jsonl" \
    --k 1 --max-tokens 16384 --concurrency 48 \
    --out "$O/evals/mmlu_pro_hard.jsonl" >> "$O/logs/eval-mmlu_pro_hard.log" 2>&1
  log "eval mmlu_pro_hard done $(tail -n 1 "$O/logs/eval-mmlu_pro_hard.log")"
fi

if has bench; then
  # Dense SLA concurrency sweep on thinking-mode shape (512 in / 2048 out)
  for C in 1 2 4 8 12 16 24 32 48 64 128; do
    N=$(( C*2 > 8 ? C*2 : 8 ))
    for REP in 1 2; do
      OUTJSON="$O/bench/c${C}_r${REP}.json"
      if [ -f "$OUTJSON" ]; then
        log "bench c=$C rep=$REP already exists, skipping"
        continue
      fi
      log "bench c=$C rep=$REP start (N=$N)"
      echo "$C,$REP,start,$(date +%s.%N)" >> "$O/bench/windows.csv"
      "$VENV_VLLM/bin/vllm" bench serve \
        --backend vllm --base-url "http://127.0.0.1:$PORT" --model "$NAME" \
        --tokenizer "$MODEL" --dataset-name random --random-input-len 512 --random-output-len 2048 \
        --ignore-eos --num-prompts "$N" --max-concurrency "$C" --seed "$REP" \
        --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
        --save-result --result-dir "$O/bench" --result-filename "c${C}_r${REP}.json" \
        > "$O/logs/bench-c${C}-r${REP}.log" 2>&1
      echo "$C,$REP,end,$(date +%s.%N)" >> "$O/bench/windows.csv"
      log "bench c=$C rep=$REP done $(jq -c '{o:.output_throughput,ttft_p95:.p95_ttft_ms,tpot50:.median_tpot_ms,dur:.duration}' "$OUTJSON" 2>/dev/null)"
    done
  done
fi

log "ARM_DONE $ARM"
