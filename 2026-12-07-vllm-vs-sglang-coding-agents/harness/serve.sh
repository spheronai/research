#!/usr/bin/env bash
# Unified server launcher for Study 6 (vLLM 0.34.0 vs SGLang 1.0.0 on 1x H200 SXM5)
# Usage: serve.sh <arm> [mem_frac]
set -euxo pipefail

ARM="${1}"
MEM="${2:-0.90}"
NAME="study6-srv"
LOG="${WORKDIR:-.}/study6/raw/logs/server_${ARM}_mem${MEM}.log"

# Clean teardown wait loop (handles large 96 GiB pinned CPU RAM containers cleanly)
docker rm -f "$NAME" >/dev/null 2>&1 || true
for _ in $(seq 1 20); do
  if ! docker ps -a -q -f "name=^${NAME}$" | grep -q .; then
    break
  fi
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  sleep 1
done
for _ in $(seq 1 15); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')
  if [ "${used:-0}" -lt 1000 ]; then break; fi
  sleep 1
done

if [ "$ARM" = "stop" ]; then
  echo "SERVER_STOPPED"
  exit 0
fi

VLLM_STABLE="vllm/vllm-openai:v0.34.0"
VLLM_INKLING="vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d"
SGLANG_V1="lmsysorg/sglang:v1.0.0-cu130"
SGLANG_INKLING="lmsysorg/sglang:inkling-2-mini"

QWEN_REPO="Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8"
QWEN_SHA="dcaee4d4dfc5ee71ad501f01f530e5652438fde0"
INK_REPO="thinkingmachines/Inkling-2-Mini"
INK_SHA="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"

mkdir -p ${WORKDIR:-.}/vllm_cache ${WORKDIR:-.}/vllm_ink_cache ${WORKDIR:-.}/flashinfer_cache ${WORKDIR:-.}/triton_cache ${WORKDIR:-.}/sglang_cache ${WORKDIR:-.}/sglang_ink_cache

BASE_COMMON=(--gpus all --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v ${WORKDIR:-.}/hf:${WORKDIR:-.}/.cache/huggingface \
  -e VLLM_SERVER_DEV_MODE=1 -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_XET=1)

VLLM_A_CACHE=(-v ${WORKDIR:-.}/vllm_cache:${WORKDIR:-.}/.cache/vllm -v ${WORKDIR:-.}/flashinfer_cache:${WORKDIR:-.}/.cache/flashinfer -v ${WORKDIR:-.}/triton_cache:${WORKDIR:-.}/.triton/cache)
VLLM_B_CACHE=(-v ${WORKDIR:-.}/vllm_ink_cache:${WORKDIR:-.}/.cache/vllm)
SGL_A_CACHE=(-v ${WORKDIR:-.}/sglang_cache:${WORKDIR:-.}/.cache/sglang -v ${WORKDIR:-.}/flashinfer_cache:${WORKDIR:-.}/.cache/flashinfer)
SGL_B_CACHE=(-v ${WORKDIR:-.}/sglang_ink_cache:${WORKDIR:-.}/.cache/sglang)

case "$ARM" in
  A1)
    docker run -d --name "$NAME" "${BASE_COMMON[@]}" "${VLLM_A_CACHE[@]}" "$VLLM_STABLE" \
      "$QWEN_REPO" --revision "$QWEN_SHA" \
      --served-model-name qwen3-coder-30b-fp8 --host 127.0.0.1 --port 8000 \
      --max-model-len 131072 --kv-cache-dtype bfloat16 \
      --gpu-memory-utilization "$MEM" --block-size 64 \
      --enable-prefix-caching --enable-prompt-tokens-details --seed 0
    ;;
  A2)
    docker run -d --name "$NAME" "${BASE_COMMON[@]}" "${VLLM_A_CACHE[@]}" "$VLLM_STABLE" \
      "$QWEN_REPO" --revision "$QWEN_SHA" \
      --served-model-name qwen3-coder-30b-fp8 --host 127.0.0.1 --port 8000 \
      --max-model-len 131072 --kv-cache-dtype bfloat16 \
      --gpu-memory-utilization "$MEM" --block-size 16 \
      --enable-prefix-caching --enable-prompt-tokens-details --seed 0
    ;;
  A3)
    docker run -d --name "$NAME" "${BASE_COMMON[@]}" "${VLLM_A_CACHE[@]}" "$VLLM_STABLE" \
      "$QWEN_REPO" --revision "$QWEN_SHA" \
      --served-model-name qwen3-coder-30b-fp8 --host 127.0.0.1 --port 8000 \
      --max-model-len 131072 --kv-cache-dtype bfloat16 \
      --gpu-memory-utilization "$MEM" --block-size 64 \
      --enable-prefix-caching --enable-prompt-tokens-details --seed 0 \
      --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":103079215104}}'
    ;;
  A1_nocache)
    docker run -d --name "$NAME" "${BASE_COMMON[@]}" "${VLLM_A_CACHE[@]}" "$VLLM_STABLE" \
      "$QWEN_REPO" --revision "$QWEN_SHA" \
      --served-model-name qwen3-coder-30b-fp8 --host 127.0.0.1 --port 8000 \
      --max-model-len 131072 --kv-cache-dtype bfloat16 \
      --gpu-memory-utilization "$MEM" --block-size 64 \
      --no-enable-prefix-caching --enable-prompt-tokens-details --seed 0
    ;;
  A4)
    docker run -d --name "$NAME" "${BASE_COMMON[@]}" "${SGL_A_CACHE[@]}" "$SGLANG_V1" \
      python3 -m sglang.launch_server \
      --model-path "$QWEN_REPO" --revision "$QWEN_SHA" \
      --served-model-name qwen3-coder-30b-fp8 --host 127.0.0.1 --port 8000 \
      --context-length 131072 --kv-cache-dtype bfloat16 \
      --mem-fraction-static "$MEM" --enable-metrics --enable-cache-report --random-seed 0
    ;;
  A5)
    docker run -d --name "$NAME" "${BASE_COMMON[@]}" "${SGL_A_CACHE[@]}" "$SGLANG_V1" \
      python3 -m sglang.launch_server \
      --model-path "$QWEN_REPO" --revision "$QWEN_SHA" \
      --served-model-name qwen3-coder-30b-fp8 --host 127.0.0.1 --port 8000 \
      --context-length 131072 --kv-cache-dtype bfloat16 \
      --mem-fraction-static "$MEM" --enable-metrics --enable-cache-report --random-seed 0 \
      --enable-hierarchical-cache --hicache-size 96
    ;;
  A4_nocache)
    docker run -d --name "$NAME" "${BASE_COMMON[@]}" "${SGL_A_CACHE[@]}" "$SGLANG_V1" \
      python3 -m sglang.launch_server \
      --model-path "$QWEN_REPO" --revision "$QWEN_SHA" \
      --served-model-name qwen3-coder-30b-fp8 --host 127.0.0.1 --port 8000 \
      --context-length 131072 --kv-cache-dtype bfloat16 \
      --mem-fraction-static "$MEM" --enable-metrics --enable-cache-report --random-seed 0 \
      --disable-radix-cache
    ;;
  B1)
    docker run -d --name "$NAME" "${BASE_COMMON[@]}" "${VLLM_B_CACHE[@]}" "$VLLM_INKLING" \
      "$INK_REPO" --revision "$INK_SHA" \
      --served-model-name inkling-2-mini --host 127.0.0.1 --port 8000 \
      --max-model-len 131072 --kv-cache-dtype bfloat16 \
      --gpu-memory-utilization "$MEM" \
      --enable-prefix-caching --enable-prompt-tokens-details --load-format safetensors --seed 0 \
      --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling
    ;;
  B2)
    docker run -d --name "$NAME" "${BASE_COMMON[@]}" "${VLLM_B_CACHE[@]}" "$VLLM_INKLING" \
      "$INK_REPO" --revision "$INK_SHA" \
      --served-model-name inkling-2-mini --host 127.0.0.1 --port 8000 \
      --max-model-len 131072 --kv-cache-dtype bfloat16 \
      --gpu-memory-utilization "$MEM" \
      --enable-prefix-caching --enable-prompt-tokens-details --load-format safetensors --seed 0 \
      --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
      --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling
    ;;
  B3)
    docker run -d --name "$NAME" "${BASE_COMMON[@]}" "${SGL_B_CACHE[@]}" "$SGLANG_INKLING" \
      python3 -m sglang.launch_server \
      --model-path "$INK_REPO" --revision "$INK_SHA" \
      --served-model-name inkling-2-mini --host 127.0.0.1 --port 8000 \
      --context-length 131072 --kv-cache-dtype bfloat16 \
      --mem-fraction-static "$MEM" --enable-metrics --enable-cache-report --random-seed 0
    ;;
  B4)
    docker run -d --name "$NAME" "${BASE_COMMON[@]}" "${SGL_B_CACHE[@]}" "$SGLANG_INKLING" \
      python3 -m sglang.launch_server \
      --model-path "$INK_REPO" --revision "$INK_SHA" \
      --served-model-name inkling-2-mini --host 127.0.0.1 --port 8000 \
      --context-length 131072 --kv-cache-dtype bfloat16 \
      --mem-fraction-static "$MEM" --enable-metrics --enable-cache-report --random-seed 0 \
      --speculative-algorithm DSPARK --speculative-dspark-block-size 7
    ;;
  *)
    echo "Unknown arm: $ARM" >&2
    exit 1
    ;;
esac

for i in $(seq 1 96); do
  if curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    echo "SERVER_READY arm=$ARM mem=$MEM after $((i*5))s"
    docker logs "$NAME" > "$LOG" 2>&1
    curl -s http://127.0.0.1:8000/v1/models
    echo ""
    exit 0
  fi
  if ! docker ps -q -f "name=^${NAME}$" | grep -q .; then
    echo "SERVER_DIED arm=$ARM mem=$MEM"
    docker logs "$NAME" > "$LOG" 2>&1
    grep -B 2 -A 10 -E "Error:|Exception:|ValueError|RuntimeError|AssertionError" "$LOG" | tail -n 35 || tail -n 40 "$LOG"
    exit 1
  fi
  sleep 5
done

echo "SERVER_TIMEOUT arm=$ARM mem=$MEM"
docker logs "$NAME" > "$LOG" 2>&1
tail -n 40 "$LOG"
exit 1
