#!/usr/bin/env bash
# Group B Full Sweep: thinkingmachines/Inkling-2-Mini (Looped MoE, BF16 KV, 131,072 ctx)
# Compares vLLM (no-spec vs DSpark k=7) vs SGLang (no-spec vs DSpark k=7)
# Across AgentPerf-Local (--power J/tok) and AgentX (C=4, 16, 32, 48) to nail exact DSpark crossover C*
set -uo pipefail
export PATH="${WORKDIR:-.}/.local/bin:$PATH"
export HF_HOME=${WORKDIR:-.}/hf
export HF_HUB_DISABLE_XET=1

MODEL="inkling-2-mini"
TOK="${WORKDIR:-.}/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
BASE_OUT="${WORKDIR:-.}/study6/raw/bench/groupB"
mkdir -p "$BASE_OUT"

flush_cache() {
  local arm="${1}"
  if [[ "$arm" == B1* || "$arm" == B2* ]]; then
    curl -s -o /dev/null -w "flush($arm)=%{http_code}\n" -X POST http://127.0.0.1:8000/reset_prefix_cache || true
  else
    curl -s -o /dev/null -w "flush($arm)=%{http_code}\n" -X POST http://127.0.0.1:8000/flush_cache || true
  fi
  sleep 2
}

run_agentx_cell() {
  local tag="${1}" arm="${2}" conc="${3}" rep="${4}" dur="${5:-120}"
  local dir="$BASE_OUT/${tag}/c${conc}_r${rep}"
  if [ -f "$dir/profile_export_aiperf.json" ]; then
    echo "SKIP_EXISTS $tag c=$conc r=$rep"
    return 0
  fi
  rm -rf "$dir" && mkdir -p "$dir"
  flush_cache "$arm"
  curl -sf http://127.0.0.1:8000/metrics > "$dir/metrics_before.txt" || true
  echo "[$(date -u +%H:%M:%S)] START agentx $tag c=$conc r=$rep dur=${dur}s"
  agentx profile \
    --url http://127.0.0.1:8000 \
    --model "$MODEL" --tokenizer "$TOK" \
    --endpoint-type chat --streaming --use-server-token-count \
    --public-dataset semianalysis_cc_traces_weka_062126_256k \
    --max-context-length 131072 \
    --concurrency "$conc" \
    --agentic-cache-warmup-duration 15 \
    --benchmark-duration "$dur" \
    --benchmark-grace-period 45 \
    --random-seed $((41 + rep)) \
    --cache-bust first-turn-prefix \
    --use-think-time-only \
    --extra-inputs ignore_eos:true temperature:0.0 \
    --goodput "time_to_first_token:2000 output_token_throughput_per_user:30" \
    --gpu-telemetry pynvml \
    --unsafe-override \
    --output-artifact-dir "$dir" \
    --export-level records \
    > "$dir/run.log" 2>&1
  local rc=$?
  curl -sf http://127.0.0.1:8000/metrics > "$dir/metrics_after.txt" || true
  echo "[$(date -u +%H:%M:%S)] END agentx $tag c=$conc r=$rep rc=$rc"
  grep -iE "Time to First Token|Output Token Throughput Per User|Output Token Throughput \(|Goodput \(|Theoretical Prefix" "$dir/profile_export_console.txt" 2>/dev/null | head -n 8 || tail -n 10 "$dir/run.log"
}

run_agentperf_pair() {
  local tag="${1}" arm="${2}"
  for rep in 1 2 3; do
    local dir="$BASE_OUT/${tag}_agentperf/r${rep}"
    if [ -f "$dir/summary.json" ]; then
      echo "SKIP_EXISTS agentperf $tag r=$rep"
      continue
    fi
    rm -rf "$dir" && mkdir -p "$dir"
    flush_cache "$arm"
    echo "[$(date -u +%H:%M:%S)] START agentperf $tag r=$rep"
    agentperf-local run \
      --base-url http://127.0.0.1:8000/v1 \
      --model "$MODEL" \
      --output-dir "$dir" \
      --tool-choice none --power \
      > "$dir/run.log" 2>&1 || true
    echo "[$(date -u +%H:%M:%S)] END agentperf $tag r=$rep"
  done
}

# B1: vLLM Inkling-2-Mini (no-spec)
echo "========== ARM B1: vLLM Inkling-2-Mini (no-spec) =========="
bash ${WORKDIR:-.}/study6/harness/serve.sh B1 0.88
run_agentperf_pair B1 B1
for c in 4 16 32 48; do
  run_agentx_cell B1 B1 "$c" 1 120
done
run_agentx_cell B1 B1 16 2 120
docker logs study6-srv > ${WORKDIR:-.}/study6/raw/logs/final_B1.log 2>&1

# B2: vLLM Inkling-2-Mini + DSpark k=7
echo "========== ARM B2: vLLM Inkling-2-Mini (+ DSpark k=7) =========="
bash ${WORKDIR:-.}/study6/harness/serve.sh B2 0.88
run_agentperf_pair B2 B2
for c in 4 16 32 48; do
  run_agentx_cell B2 B2 "$c" 1 120
done
run_agentx_cell B2 B2 16 2 120
docker logs study6-srv > ${WORKDIR:-.}/study6/raw/logs/final_B2.log 2>&1

# B3: SGLang Inkling-2-Mini (no-spec)
echo "========== ARM B3: SGLang Inkling-2-Mini (no-spec) =========="
bash ${WORKDIR:-.}/study6/harness/serve.sh B3 0.88
run_agentperf_pair B3 B3
for c in 4 16 32 48; do
  run_agentx_cell B3 B3 "$c" 1 120
done
run_agentx_cell B3 B3 16 2 120
docker logs study6-srv > ${WORKDIR:-.}/study6/raw/logs/final_B3.log 2>&1

# B4: SGLang Inkling-2-Mini + DSpark k=7
echo "========== ARM B4: SGLang Inkling-2-Mini (+ DSpark k=7) =========="
bash ${WORKDIR:-.}/study6/harness/serve.sh B4 0.88
run_agentperf_pair B4 B4
for c in 4 16 32 48; do
  run_agentx_cell B4 B4 "$c" 1 120
done
run_agentx_cell B4 B4 16 2 120
docker logs study6-srv > ${WORKDIR:-.}/study6/raw/logs/final_B4.log 2>&1

bash ${WORKDIR:-.}/study6/harness/serve.sh stop
echo "GROUP_B_ALL_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
