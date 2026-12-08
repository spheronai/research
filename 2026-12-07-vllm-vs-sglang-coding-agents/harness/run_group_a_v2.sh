#!/usr/bin/env bash
# Group A Optimized Sweep (v2): exact same science, 3x faster warmup (--agentic-cache-warmup-duration 15)
# Reuses already-completed A1 cells via SKIP_EXISTS.
set -uo pipefail
export PATH="${WORKDIR:-.}/.local/bin:$PATH"
export HF_HOME=${WORKDIR:-.}/hf
export HF_HUB_DISABLE_XET=1

MODEL="qwen3-coder-30b-fp8"
TOK="${WORKDIR:-.}/hf/hub/models--Qwen--Qwen3-Coder-30B-A3B-Instruct-FP8/snapshots/dcaee4d4dfc5ee71ad501f01f530e5652438fde0"
BASE_OUT="${WORKDIR:-.}/study6/raw/bench/groupA"
mkdir -p "$BASE_OUT"

flush_cache() {
  local arm="${1}"
  if [[ "$arm" == A1* || "$arm" == A2* || "$arm" == A3* ]]; then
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

run_synth_cell() {
  local tag="${1}" arm="${2}" conc="${3}" nreq="${4}"
  local dir="$BASE_OUT/${tag}_synth/c${conc}"
  if [ -f "$dir/profile_export_aiperf.json" ]; then
    echo "SKIP_EXISTS synth $tag c=$conc"
    return 0
  fi
  rm -rf "$dir" && mkdir -p "$dir"
  flush_cache "$arm"
  echo "[$(date -u +%H:%M:%S)] START synth $tag c=$conc nreq=$nreq"
  aiperf profile \
    --url http://127.0.0.1:8000 \
    --model "$MODEL" --tokenizer "$TOK" \
    --endpoint-type chat --streaming --use-server-token-count \
    --synthetic-input-tokens-mean 4096 --synthetic-input-tokens-stddev 0 \
    --output-tokens-mean 256 --output-tokens-stddev 0 \
    --concurrency "$conc" --warmup-request-count 4 --request-count "$nreq" \
    --random-seed 42 --extra-inputs ignore_eos:true temperature:0.0 \
    --gpu-telemetry pynvml \
    --output-artifact-dir "$dir" --export-level summary \
    > "$dir/run.log" 2>&1
  local rc=$?
  echo "[$(date -u +%H:%M:%S)] END synth $tag c=$conc rc=$rc"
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

# 1. A1: vLLM 0.34.0 default (bs=64, mem=0.90) — reuse running A1 container if alive
echo "========== ARM A1: vLLM 0.34.0 (bs=64, mem=0.90) =========="
if ! curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
  bash ${WORKDIR:-.}/study6/harness/serve.sh A1 0.90
fi
run_agentperf_pair A1 A1
for c in 1 16 32; do run_synth_cell A1 A1 "$c" $((c < 16 ? 16 : c * 2)); done
run_agentx_cell A1 A1 4 1 120
run_agentx_cell A1 A1 4 2 120
run_agentx_cell A1 A1 16 1 120
run_agentx_cell A1 A1 16 2 120
run_agentx_cell A1 A1 32 1 120
run_agentx_cell A1 A1 32 2 120
run_agentx_cell A1 A1 48 1 120
docker logs study6-srv > ${WORKDIR:-.}/study6/raw/logs/final_A1_mem0.90.log 2>&1

# 2. A2: vLLM 0.34.0 legacy block-size 16 (mem=0.90)
echo "========== ARM A2: vLLM 0.34.0 (bs=16, mem=0.90) =========="
bash ${WORKDIR:-.}/study6/harness/serve.sh A2 0.90
run_agentperf_pair A2 A2
run_agentx_cell A2 A2 4 1 120
run_agentx_cell A2 A2 16 1 120
run_agentx_cell A2 A2 16 2 120
run_agentx_cell A2 A2 32 1 120
run_agentx_cell A2 A2 32 2 120
run_agentx_cell A2 A2 48 1 120
docker logs study6-srv > ${WORKDIR:-.}/study6/raw/logs/final_A2_mem0.90.log 2>&1

# 3. A4: SGLang 1.0.0 RadixAttention default (mem=0.90)
echo "========== ARM A4: SGLang 1.0.0 (Radix, mem=0.90) =========="
bash ${WORKDIR:-.}/study6/harness/serve.sh A4 0.90
run_agentperf_pair A4 A4
for c in 1 16 32; do run_synth_cell A4 A4 "$c" $((c < 16 ? 16 : c * 2)); done
run_agentx_cell A4 A4 4 1 120
run_agentx_cell A4 A4 4 2 120
run_agentx_cell A4 A4 16 1 120
run_agentx_cell A4 A4 16 2 120
run_agentx_cell A4 A4 32 1 120
run_agentx_cell A4 A4 32 2 120
run_agentx_cell A4 A4 48 1 120
docker logs study6-srv > ${WORKDIR:-.}/study6/raw/logs/final_A4_mem0.90.log 2>&1

# 4. Constrained-HBM Eviction + 96 GiB CPU RAM Offload Sub-Suite (mem=0.45)
echo "========== ARM A1_45: vLLM 0.34.0 GPU-only (mem=0.45) =========="
bash ${WORKDIR:-.}/study6/harness/serve.sh A1 0.45
run_agentx_cell A1_45 A1 16 1 120
run_agentx_cell A1_45 A1 32 1 120
run_agentx_cell A1_45 A1 32 2 120
docker logs study6-srv > ${WORKDIR:-.}/study6/raw/logs/final_A1_mem0.45.log 2>&1

echo "========== ARM A3_45: vLLM 0.34.0 + OffloadingConnector 96 GiB (mem=0.45) =========="
bash ${WORKDIR:-.}/study6/harness/serve.sh A3 0.45
run_agentx_cell A3_45 A3 16 1 120
run_agentx_cell A3_45 A3 32 1 120
run_agentx_cell A3_45 A3 32 2 120
docker logs study6-srv > ${WORKDIR:-.}/study6/raw/logs/final_A3_mem0.45.log 2>&1

echo "========== ARM A4_45: SGLang 1.0.0 GPU-only (mem=0.45) =========="
bash ${WORKDIR:-.}/study6/harness/serve.sh A4 0.45
run_agentx_cell A4_45 A4 16 1 120
run_agentx_cell A4_45 A4 32 1 120
run_agentx_cell A4_45 A4 32 2 120
docker logs study6-srv > ${WORKDIR:-.}/study6/raw/logs/final_A4_mem0.45.log 2>&1

echo "========== ARM A5_45: SGLang 1.0.0 + HiCache 96 GiB (mem=0.45) =========="
bash ${WORKDIR:-.}/study6/harness/serve.sh A5 0.45
run_agentx_cell A5_45 A5 16 1 120
run_agentx_cell A5_45 A5 32 1 120
run_agentx_cell A5_45 A5 32 2 120
docker logs study6-srv > ${WORKDIR:-.}/study6/raw/logs/final_A5_mem0.45.log 2>&1

# 5. Viral Silent Cache-Killer Ablation (0% cross-turn prefix reuse)
echo "========== ARM A1_nocache: vLLM 0.34.0 Cache-Busted (mem=0.90) =========="
bash ${WORKDIR:-.}/study6/harness/serve.sh A1_nocache 0.90
run_agentx_cell A1_nocache A1_nocache 16 1 120
run_agentx_cell A1_nocache A1_nocache 32 1 120
docker logs study6-srv > ${WORKDIR:-.}/study6/raw/logs/final_A1_nocache.log 2>&1

echo "========== ARM A4_nocache: SGLang 1.0.0 Cache-Busted (mem=0.90) =========="
bash ${WORKDIR:-.}/study6/harness/serve.sh A4_nocache 0.90
run_agentx_cell A4_nocache A4_nocache 16 1 120
run_agentx_cell A4_nocache A4_nocache 32 1 120
docker logs study6-srv > ${WORKDIR:-.}/study6/raw/logs/final_A4_nocache.log 2>&1

bash ${WORKDIR:-.}/study6/harness/serve.sh stop
echo "GROUP_A_V2_ALL_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
