# Study 7 plan: FP8 vs NVFP4 vs GGUF on Qwen4-35B-A3B: does 3-to-4-bit quantization hold reasoning, and where does MTP stop paying?

> **Public copy.** Lines about price, budget, region, provider, deployment and account were removed from this file before publication. Its SHA-256 therefore no longer matches the `PLAN.md` entry in `notes/plan.sha256`, which covers the unredacted plan.

Status: **frozen on 12 Dec 2026 before any GPU measurement** (SHA-256 hashes of the unredacted plan and the initial `harness/` directory are recorded in `notes/plan.sha256`).

## Question

On one NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM, 218 GB RAM), running Alibaba's newly released **Qwen4-35B-A3B** (35B total MoE / 3B active + 20B N-gram PLE table + Dec 7 updated 2B MTP layer) with thinking mode ON (`reasoning_effort="high"`), how do official **FP8**, Blackwell **NVFP4**, and the two viral GGUF ecosystems (**Unsloth `UD-Q4_K_XL`**, 26.3M downloads, and **ISTA-DASLab `GSQ-RCO IQ3_XXS`** 3.25 bpw, 3.6M downloads) compare against **BF16** on hard math, competitive coding, and consensus-hard reasoning, and at what concurrency does **MTP / DFlash2** speculative decoding stop paying across **SGLang**, **vLLM**, and **llama.cpp**?

### Why it is open

- `Qwen/Qwen4-35B-A3B` launched on 3 Dec 2026 and updated its Multi-Token Prediction (MTP) weights on 7 Dec 2026. Within nine days it accumulated over 30 million GGUF downloads across `unsloth/Qwen4-35B-A3B-GGUF` (26.3M) and `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (3.6M), compared with 186k for `Qwen/Qwen4-35B-A3B-FP8` and 40k for `RadixArk/Qwen4-35B-A3B-NVFP4`.
- **Claim 1 (Ultra-low-bit MoE quality):** ISTA-DASLab claims `GSQ-RCO IQ3_XXS` (3.25 bpw, 14.0 GB on GPU) retains **100.2%** of BF16's benchmark average (95.0% vs 95.3% on AIME25; 71.2% vs 70.9% on LiveCodeBench v6), while Unsloth and RadixArk publish separate single-engine numbers on different hardware (B200 vs GB300). No independent study evaluates BF16, FP8, NVFP4, `UD-Q4_K_XL`, and `GSQ-RCO IQ3_XXS` side by side on the **same GPU** with **paired bootstrap confidence intervals**, loop/truncation rates, and GPU time per solved problem.
- **Claim 2 (MTP & DFlash2 under concurrency):** Unsloth reports `llama.cpp` + Dec 7 MTP reaches **220.8 to 237.9 tok/s (1.51x to 1.63x)** at concurrency 1, and SGLang's cookbook reports NVFP4 + DFlash2 reaches **320.3 tok/s** at C=1 and **1,757.2 tok/s** at C=32 on ShareGPT. Neither compares `llama.cpp`, `SGLang`, and `vLLM` across a unified concurrency sweep (`C = 1..64`) on the same GPU to locate the exact crossover where speculative drafting loses to plain autoregressive batching.

### What would change a reader's decision

- If `GSQ-RCO IQ3_XXS` or `UD-Q4_K_XL` loses more than 3-5 points on paired AIME / LiveCodeBench / MMLU-Pro Hard-393 or bloats thinking tokens, teams should not trust 3-to-4-bit GGUF recovery claims on hard reasoning/coding.
- If `NVFP4` (`RadixArk/Qwen4-35B-A3B-NVFP4`) matches BF16/FP8 quality while beating both on GPU time per solved problem and SLA throughput, NVFP4 replaces FP8 on single-GPU Blackwell.
- Mapping the exact concurrency crossover for **MTP** and **DFlash2** tells operators when to disable speculative decoding under multi-tenant load, and shows the true throughput and GPU-time gap between `llama.cpp` GGUF and `SGLang` / `vLLM`.

## Pre-registered criteria (fixed before any measurement)

For each quantized arm vs BF16 (Arm A), compute the paired per-problem difference (quantized minus BF16, averaging runs per problem on AIME-60 first), with 95% paired bootstrap confidence intervals over problems (10,000 resamples, seed 0):

| Outcome | Rule |
|---|---|
| **No measurable loss** | Lower bound of the 95% paired CI is above `-5.0` percentage points on AIME-60, LiveCodeBench v6, and MMLU-Pro Hard-393 |
| **Measurable loss** | Upper bound of the 95% paired CI is below `0` |
| **Inconclusive** | Anything else (reported as such, never as a win or a loss) |

Pre-registered secondary outcomes (with 95% paired bootstrap CIs vs BF16):
1. **Loop / truncation rate:** fraction of rollouts ending with `finish_reason == "length"` or triggering the deterministic 60-char n-gram tail repetition detector from Study 4.
2. **Thinking-token ratio:** paired ratio and mean/median difference in completion tokens per rollout.
3. **Speculative decoding crossover:** per-arm ratio `tok/s(spec) / tok/s(none)` and median TPOT across `C = 1, 2, 4, 8, 16, 32, 64` (noting the last concurrency where `ratio > 1.05` and the first concurrency where speculative decoding drops below `1.00x`).
4. **Effective throughput at SLA and GPU time per solved problem:** derived from measured throughput at the Study 1/4 SLA target (`TPOT p50 <= 50 ms` and `TTFT p95 <= 2.0 s`) and peak throughput, plus active-window energy (`J / output token`).

## Arms

| Arm | Checkpoint | Commit SHA | Precision / Format | Engine | Scope |
|---|---|---|---|---|---|
| A | `Qwen/Qwen4-35B-A3B` | `c93e56b88723044caa5fb44d752795e41f7a0cc8` | BF16 (113.65 GB; PLE offloaded to host RAM) | `lmsysorg/sglang:qwen4` | Full evals + sweep (`None`, `MTP`) at `C=1,4,16,32` |
| B | `Qwen/Qwen4-35B-A3B-FP8` | `96ea0a8503cae69ab63ba4710bce595e50d2998e` | Official FP8 (60.17 GB; PLE unified/host) | `lmsysorg/sglang:qwen4` | Full evals + full sweep (`None`, `MTP`, `DFlash2`) at `C=1,2,4,8,16,32,64` |
| C | `RadixArk/Qwen4-35B-A3B-NVFP4` | `b5e5f103d0413640b83981af5b9cb932fd0e6d53` | NVFP4 routed experts + FP8 PLE + BF16 MTP (46.88 GB on GPU) | `lmsysorg/sglang:qwen4` | Full evals + full sweep (`None`, `MTP`, `DFlash2`) at `C=1,2,4,8,16,32,64` |
| D | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`) | `3260a77d6f04ad2a5b227b1915b6a1d148140fad` | Dynamic 4-bit GGUF (24.72 GB GPU + 11.52 GB engram) | `ggml-org/llama.cpp` (`e73bdeb3436c60a96ed02f8649078298ee5deea1`) | Full evals + sweep (`None`, `MTP`) at `C=1,2,4,8,16,32` |
| E | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS` + `ngram-BF16`) | `5ad37d0645bfce69cab202c1077fad1243e25bed` | Non-uniform 3.25 bpw GGUF (15.54 GB + 40.96 GB BF16 ngram) | `ggml-org/llama.cpp` (`e73bdeb3436c60a96ed02f8649078298ee5deea1`) | Full evals + sweep (`None`, `MTP`) at `C=1,4,16,32` |
| F | `Qwen/Qwen4-35B-A3B-FP8` | `96ea0a8503cae69ab63ba4710bce595e50d2998e` | Official FP8 (engine control) | `vllm/vllm-openai:qwen4` | Throughput control (`None`, `MTP`) at `C=1,4,16,32` |

Draft checkpoint for SGLang DFlash2: `RadixArk/Qwen4-35B-A3B-Dflash2` (`162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`).

## Fixed setup

- **GPU:** 1x NVIDIA RTX PRO 6000 Blackwell PCIe (96 GB VRAM, 24 vCPU, 218 GB host RAM, 512 GB disk).
- **Server binding:** All inference servers bind to `127.0.0.1:8000`.
- **Sampling (Qwen4 official thinking mode):** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`, `reasoning_effort="high"` (`preserve_thinking=True`), deterministic per-run `seed` (`0` for single-pass evals, per-pass index on AIME).

## Measurements

### 1. Quality, loops, and thinking tokens (`harness/eval_qwen4.py`)

| Benchmark | Source & Commit | Items | Max tokens | Grader |
|---|---|---|---|---|
| **AIME 2024 + 2025** | `HuggingFaceH4/aime_2024` (`2fe88a2f`) + `MathArena/aime_2025` (`c94da77e`) | 60 | 32,768 | Exact integer / `math_verify` |
| **LiveCodeBench v6** | `livecodebench/code_generation_lite` `test6.jsonl` (`0fe84c39`) | 175 | 24,576 | Isolated Python subprocess over all public + private test cases |
| **MMLU-Pro Hard-393** | `harness/mmlu_pro_hard393_ids.json` (from Study 4) | 393 | 16,384 | Exact option letter match |

### 2. Unified concurrency & speculative decoding sweep (`harness/bench_serve.py`)

- Unified async OpenAI-streaming client hitting `127.0.0.1:8000/v1/chat/completions` (so SGLang, vLLM, and llama.cpp are measured identically), fixed prompt seed, ~512 input tokens / 1,024 output tokens (`ignore_eos=True` where supported, `max_tokens=1024`), 2 repeats per concurrency level (`prompts = min(64, max(4, 2 * C))`).
- Power sampled every 1 s with `nvidia-smi` (append mode). Energy per output token computed over active GPU samples (`utilization.gpu > 5`) multiplied by benchmark wall duration.
- Speculative acceptance length scraped from engine `/metrics` / server logs where exposed.
