#!/usr/bin/env bash
# Run one Study 8 arm (vLLM 0.35.0 or SGLang 1.0.0) on 127.0.0.1:8000.
# Usage: run_arm.sh <arm_id> <model_dir> <dataset_jsonl> <engine:vllm|sglang> <kv_dtype> <yarn:0|1> <run_bench:0|1>
set -euo pipefail
ARM=$1; MODEL=$2; DATASET=$3; ENGINE=$4; KV=$5; YARN=${6:-0}; RUN_BENCH=${7:-0}

R=${STUDY_ROOT:-$HOME/study8}
O="$R/raw/$ARM"
mkdir -p "$O/evals" "$O/bench" "$O/logs"
VENV_VLLM="$R/venv-vllm"
VENV_SGLANG="$R/venv-sglang"
VENV_EVAL="$R/venv-eval"
export PATH="$VENV_VLLM/bin:$HOME/.local/bin:$PATH"

PORT=8000
NAME="study8-model"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$O/logs/timeline.log"; }

for pat in "[v]llm serve" "[s]glang.launch_server"; do
  if pgrep -f "$pat" >/dev/null 2>&1; then
    pkill -f "$pat" || true
    sleep 3
  fi
done

nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,memory.used,temperature.gpu,clocks.sm \
  --format=csv,nounits -lms 1000 >> "$O/logs/power.csv" &
SMI=$!
cleanup() {
  kill "${SRV:-}" 2>/dev/null || true
  wait "${SRV:-}" 2>/dev/null || true
  kill "${SMI:-}" 2>/dev/null || true
}
trap cleanup EXIT

log "serve start arm=$ARM engine=$ENGINE kv=$KV yarn=$YARN bench=$RUN_BENCH attn_cli=${VLLM_ATTN_CLI:-}"
T0=$(date +%s.%N)
if [ "$ENGINE" = "vllm" ]; then
  EXTRA=()
  if [ "$YARN" = "1" ]; then
    EXTRA+=(--hf-overrides '{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000},"max_position_embeddings":131072}')
  fi
  if [ -n "${VLLM_ATTN_CLI:-}" ]; then
    EXTRA+=(--attention-backend "$VLLM_ATTN_CLI")
  fi
  "$VENV_VLLM/bin/vllm" serve "$MODEL" \
    --served-model-name "$NAME" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --max-model-len 131072 \
    --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
    --seed 0 \
    --kv-cache-dtype "$KV" \
    --no-enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --trust-remote-code \
    "${EXTRA[@]}" \
    >> "$O/logs/server.log" 2>&1 &
  SRV=$!
else
  EXTRA=()
  if [ "$YARN" = "1" ]; then
    EXTRA+=(--json-model-override-args '{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000},"max_position_embeddings":131072}')
  fi
  "$VENV_SGLANG/bin/python" -m sglang.launch_server \
    --model-path "$MODEL" \
    --served-model-name "$NAME" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --context-length 131072 \
    --mem-fraction-static "${MEM_FRAC:-0.88}" \
    --random-seed 0 \
    --kv-cache-dtype "$KV" \
    --disable-radix-cache \
    --trust-remote-code \
    "${EXTRA[@]}" \
    >> "$O/logs/server.log" 2>&1 &
  SRV=$!
fi

# Wait up to 600s for server health; capture immediate failures cleanly per Method Rule 8
DEADLINE=$(( $(date +%s) + 600 ))
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
  if ! kill -0 "$SRV" 2>/dev/null; then
    log "SERVER DIED during load: recording startup failure (Method Rule 8)"
    echo "STATUS=FAILED_STARTUP" > "$O/status.txt"
    tail -n 100 "$O/logs/server.log" | tee -a "$O/logs/timeline.log"
    exit 2
  fi
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then
    log "SERVER TIMEOUT (>600s)"
    echo "STATUS=TIMEOUT_STARTUP" > "$O/status.txt"
    exit 3
  fi
  sleep 2
done
T1=$(date +%s.%N)
LOAD=$(echo "$T1 - $T0" | bc)
echo "STATUS=HEALTHY" > "$O/status.txt"
echo "$LOAD" > "$O/load_seconds.txt"
log "healthy load_s=$LOAD"

# Record KV cache size and attention backend from server log
grep -iE "kv cache|gpu_cache|max concurrency|attention|flashinfer|flash_attn|triton|page_size|block" "$O/logs/server.log" | head -n 60 > "$O/logs/kv_capacity.txt" || true

# Sanity check (thinking OFF)
curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Reply with just the number.\"}],\"max_tokens\":64,\"temperature\":0.0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
  > "$O/logs/sanity.json"
log "sanity: $(jq -c '{finish:.choices[0].finish_reason, content:(.choices[0].message.content // "" | .[0:80])}' "$O/logs/sanity.json")"

# Long-context retrieval evals
log "eval start dataset=$DATASET"
"$VENV_EVAL/bin/python" "$R/harness/eval_longctx.py" \
  --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" \
  --dataset "$DATASET" --out "$O/evals/results.jsonl" \
  --conc-32k "${CONC_32K:-8}" --conc-128k "${CONC_128K:-4}" \
  --max-per-task "${MAX_PER_TASK:-0}" \
  >> "$O/logs/eval.log" 2>&1
log "eval done $(tail -n 2 "$O/logs/eval.log" | tr '\n' ' ')"

if [ "$RUN_BENCH" = "1" ]; then
  # 32K input / 256 output sweep across C=1, 4, 8, 16 (2 repeats)
  for C in 1 4 8 16; do
    N=$(( C * 2 > 4 ? C * 2 : 4 ))
    for REP in 1 2; do
      OUTJSON="$O/bench/32k_c${C}_r${REP}.json"
      if [ -f "$OUTJSON" ]; then
        continue
      fi
      log "bench 32k c=$C rep=$REP start (N=$N)"
      echo "32k,$C,$REP,start,$(date +%s.%N)" >> "$O/bench/windows.csv"
      "$VENV_EVAL/bin/python" "$R/harness/bench_longctx.py" \
        --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" --tokenizer "$MODEL" \
        --input-len 32768 --output-len 256 --concurrency "$C" --num-prompts "$N" --seed "$REP" \
        --out "$OUTJSON" >> "$O/logs/bench.log" 2>&1 || log "bench 32k c=$C rep=$REP FAILED"
      echo "32k,$C,$REP,end,$(date +%s.%N)" >> "$O/bench/windows.csv"
    done
  done

  # 128K stress sweep (126,976 in / 128 out) across C=1, 2, 4
  for C in 1 2 4; do
    N=$(( C > 2 ? C : 2 ))
    OUTJSON="$O/bench/128k_c${C}_r1.json"
    if [ -f "$OUTJSON" ]; then
      continue
    fi
    log "bench 128k c=$C start (N=$N)"
    echo "128k,$C,1,start,$(date +%s.%N)" >> "$O/bench/windows.csv"
    "$VENV_EVAL/bin/python" "$R/harness/bench_longctx.py" \
      --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" --tokenizer "$MODEL" \
      --input-len 126976 --output-len 128 --concurrency "$C" --num-prompts "$N" --seed 1 \
      --out "$OUTJSON" >> "$O/logs/bench.log" 2>&1 || log "bench 128k c=$C FAILED"
    echo "128k,$C,1,end,$(date +%s.%N)" >> "$O/bench/windows.csv"
  done
fi

echo "STATUS=DONE" > "$O/status.txt"
log "ARM_DONE $ARM"
