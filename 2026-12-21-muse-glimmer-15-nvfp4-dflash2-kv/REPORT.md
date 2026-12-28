# Does Meta's QAD NVFP4 and DFlash-2 hold coding and 128K retrieval on Muse Glimmer 1.5 30B?

**Study 10** · Spheron Research · December 23, 2026  
**Hardware:** 1x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM, 24 vCPU, 218 GB RAM, driver 580.196.07)  
**Engines:** SGLang (`lmsysorg/sglang:dev-cu13-muse-glimmer-15`, `sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587`) and `ggml-org/llama.cpp` (`1.2.0-dev` build 13562, commit `d0a75b311e636c2aee571ba7ef0b555a60370523`)

---

## Executive summary

We ran a pre-registered, paired evaluation of Meta's **Muse Glimmer 1.5 30B** across three working precision/engine stacks (`BF16` in SGLang, Meta's quantization-aware distilled `NVFP4` in SGLang, and `INT4-Q4_K` GGUF in `llama.cpp`) plus a fourth arm testing SGLang's hybrid `NVFP4` KV cache (`--kv-cache-dtype nvfp4`). All benchmarks ran on a single 96 GB Blackwell GPU across 2,064 thinking-mode rollouts, 240 frozen long-context retrieval items (32K, 128K, and OpenAI MRCR 8-needle), 9 long-context throughput stress points, and 68 steady-state serving sweeps with and without **DFlash-2** speculative drafting.

Four findings stand out:

1. **Meta's QAD NVFP4 matches BF16 across every hard reasoning and coding eval while cutting GPU-seconds per solved problem by 40% to 48%.** Paired bootstrap deltas (`B_nvfp4 - A_bf16`, 10,000 resamples): **0.00 pp** on AIME 2024+2025 (94.17% vs 94.17%, 95% CI [-3.33, +3.33]), **-0.57 pp** on LiveCodeBench v6 (81.14% vs 81.71%, 95% CI [-4.57, +3.43]), and **+2.04 pp** on MMLU-Pro Hard-393 (47.33% vs 45.29%, 95% CI [-1.27, +5.60]). All three pass the pre-registered `no_measurable_loss` criterion. At each arm's SLA knee (`TPOT p50 <= 50 ms`, `TTFT p95 <= 2.0 s`), NVFP4 drops GPU-seconds per solved problem from 12.490 to **7.437 s** (-40.5%) on AIME, 20.516 to **11.546 s** (-43.7%) on LiveCodeBench v6, and 23.223 to **12.067 s** (-48.0%) on MMLU-Pro Hard-393.
2. **DFlash-2 speculative drafting flips negative at very different concurrency thresholds depending on precision and engine.** On `BF16` (SGLang), DFlash-2 beats baseline through **C=16** (1.72x at C=1, 1.54x at C=4, 1.29x at C=16) and crosses below 1.00x between **C=16 and C=32** (0.89x at C=32). On `NVFP4` (SGLang), it lifts C=1 to **117.69 tok/s (1.66x)** and C=4 to **314.30 tok/s (1.15x)**, flips negative between **C=4 and C=8** (0.84x at C=8), and collapses to **0.30x at C=64** while baseline hits **2,085.72 tok/s**. On `INT4-Q4_K` (`llama.cpp`), baseline beats SGLang NVFP4 at C=1 (74.50 vs 71.06 tok/s) using only 19.2 GiB VRAM, but DFlash-2 helps **only at C=1 (1.36x)**, flips negative at **C=2 (0.97x)**, and flatlines near **208 tok/s** from C=16 to C=32 (**0.28x** at C=32).
3. **`INT4-Q4_K` GGUF stays competitive on math and knowledge in 19.2 GiB VRAM, with an inconclusive coding dip.** Paired vs BF16: **+1.67 pp** on AIME 24+25 (`no_measurable_loss`), **-0.25 pp** on MMLU-Pro Hard-393 (`no_measurable_loss`), and **-2.29 pp** on LiveCodeBench v6 (95% CI [-6.29, +1.71], `inconclusive`, truncation rising from 10.86% to 14.29%). At SLA knee (C=8, 423.25 tok/s), `llama.cpp` uses **2.08x to 2.28x more GPU-seconds** per solved problem than SGLang NVFP4 (C=16, 947.93 tok/s) on the same 96 GB GPU.
4. **SGLang's `--kv-cache-dtype nvfp4` doubles KV pool capacity on Muse Glimmer 1.5, then crashes on warmup.** With BF16 KV (`B_nvfp4`), SGLang allocates `1,551,928` full-layer tokens (`11x 128K` slots, 65.42 GB) and scores **94.0%** on RULER-32K, **93.0%** on RULER-128K, and **100.0%** (99.99% mean similarity) on OpenAI MRCR 8-needle (227/240 pass overall, 0 preemptions up to C=4 at 128K). With `--kv-cache-dtype nvfp4` (`C_nvfp4_kv4`), SGLang doubles capacity to `3,103,808` full-layer tokens (`23x 128K` slots, 39.46 GB, allocating both full and SWA pools as `torch.float4_e2m1fn_x2`), then raises `AttributeError: 'SWAKVPool' object has no attribute 'get_raw_kv_buffer'` at `trtllm_mha_backend.py:2021` during decode warmup.

---

## Headline results

### Thinking-mode quality (paired vs `A_bf16`)

| Arm | AIME 24+25 (k=2, n=60 / 120 rollouts) | LiveCodeBench v6 (n=175) | MMLU-Pro Hard-393 (n=393) |
|---|---:|---:|---:|
| **`A_bf16`** (SGLang BF16) | 94.17% (trunc 2.50%, 6,070.7 tok) | 81.71% (trunc 10.86%, 8,652.5 tok) | 45.29% (trunc 8.91%, 5,428.6 tok) |
| **`B_nvfp4`** (SGLang NVFP4) | 94.17% (trunc 3.33%, 6,638.7 tok) | 81.14% (trunc 13.14%, 8,880.4 tok) | 47.33% (trunc 7.89%, 5,413.8 tok) |
| **`D_gguf_q4k`** (`llama.cpp` Q4_K) | 95.83% (trunc 3.33%, 6,289.2 tok) | 79.43% (trunc 14.29%, 8,815.9 tok) | 45.04% (trunc 6.87%, 5,245.8 tok) |

| Comparison vs `A_bf16` | Benchmark | Delta Acc (pp) | 95% Paired Bootstrap CI | Pre-registered Verdict |
|---|---|---:|---:|---|
| `B_nvfp4 - A_bf16` | AIME 24+25 (k=2) | 0.00 | [-3.33, +3.33] | `no_measurable_loss` |
| `B_nvfp4 - A_bf16` | LiveCodeBench v6 | -0.57 | [-4.57, +3.43] | `no_measurable_loss` |
| `B_nvfp4 - A_bf16` | MMLU-Pro Hard-393 | +2.04 | [-1.27, +5.60] | `no_measurable_loss` |
| `D_gguf_q4k - A_bf16` | AIME 24+25 (k=2) | +1.67 | [-1.67, +5.00] | `no_measurable_loss` |
| `D_gguf_q4k - A_bf16` | LiveCodeBench v6 | -2.29 | [-6.29, +1.71] | `inconclusive` |
| `D_gguf_q4k - A_bf16` | MMLU-Pro Hard-393 | -0.25 | [-3.56, +3.05] | `no_measurable_loss` |

### Serving efficiency at SLA knee (`TPOT p50 <= 50 ms`, `TTFT p95 <= 2.0 s`)

| Arm | Solo tok/s (DFlash-2) | SLA Knee (Mode, C) | SLA Output tok/s | Peak Output tok/s | GPU-s / Solved AIME | GPU-s / Solved LCB v6 | GPU-s / Solved MMLU-Pro Hard |
|---|---:|---|---:|---:|---:|---:|---:|
| `A_bf16` | 45.93 | `dflash`, C=16 | 516.15 | 725.44 (none, C=32) | 12.490 | 20.516 | 23.223 |
| **`B_nvfp4`** | **117.69** | **`none`, C=16** | **947.93** | **2,085.72 (none, C=64)** | **7.437** | **11.546** | **12.067** |
| `D_gguf_q4k` | 101.09 | `none`, C=8 | 423.25 | 756.13 (none, C=32) | 15.506 | 26.223 | 27.518 |

![Accuracy against GPU-seconds per solved problem](charts/fig1_accuracy_vs_gpu_sec.png)

### DFlash-2 concurrency crossover (512 in / 1,024 out)

| Arm | C=1 | C=2 | C=4 | C=8 | C=16 | C=32 | C=64 | Crossover |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `A_bf16` (SGLang) | 1.7241x | - | 1.5424x | - | 1.2903x | 0.8850x | - | Between C=16 and C=32 |
| `B_nvfp4` (SGLang) | 1.6562x | 1.3269x | 1.1496x | 0.8364x | 0.6087x | 0.4556x | 0.2983x | Between C=4 and C=8 |
| `D_gguf_q4k` (`llama.cpp`) | 1.3569x | 0.9699x | 0.7204x | 0.4649x | 0.3304x | 0.2751x | - | Between C=1 and C=2 |

![DFlash-2 speedup ratio across concurrency](charts/fig2_dflash2_crossover.png)

### Long-context retrieval and stress (`B_nvfp4`, BF16 KV vs `C_nvfp4_kv4`)

| Suite / Task | Bucket | n | `B_nvfp4` Pass % | Mean Score % |
|---|---|---:|---:|---:|
| RULER-32K (`niah_multikey_3`, `multivalue`, `vt`, `qa_hotpot`) | 32K | 100 | 94.0% | 94.0% |
| RULER-128K (`niah_multikey_3` 96%, `multivalue` 100%, `vt` 100%, `qa_hotpot` 76%) | 128K | 100 | 93.0% | 93.0% |
| OpenAI MRCR 8-needle | 58K-124K | 40 | 100.0% | 99.99% |

| Input Len | C | Input tok/s | Output tok/s | Median TTFT (ms) | p95 TTFT (ms) | Median TPOT (ms) | Preemptions |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | 1 | 3,579.5-3,581.4 | 27.83-27.85 | 5,541-5,547 | 5,555-5,573 | 14.30-14.31 | 0 |
| 32,768 | 4 | 5,164.1-5,168.2 | 40.16-40.19 | 15,373-15,388 | 21,538-21,564 | 39.63-39.65 | 0 |
| 32,768 | 8 | 5,536.6-5,546.0 | 43.05-43.13 | 26,148-26,227 | 43,147-43,212 | 83.68 | 0 |
| 126,976 | 1 | 4,765.7 | 4.80 | 24,755 | 24,798 | 15.12 | 0 |
| 126,976 | 2 | 5,015.5 | 5.05 | 37,171 | 47,463 | 106.48 | 0 |
| 126,976 | 4 | 5,112.0 | 5.15 | 62,361 | 93,640 | 292.20 | 0 |

![Long-context retrieval and hybrid NVFP4 KV status](charts/fig3_hybrid_kv_retrieval.png)

---

## Method notes, caveats, and reproducibility

- **Pre-registration and smoke-test amendment:** `PLAN.md` and `harness/` were frozen and SHA-256 stamped in `notes/plan.sha256` before GPU runs. During the 2-item `B_nvfp4` smoke test, SGLang returned `skip_special_tokens=True` text (`" to=self...assistant to=user\\boxed{204}"`) with `<|start|>`/`<|message|>` stripped. We patched `split_glimmer_response()` in `eval_thinking.py` and `strip_thinking()` in `eval_longctx.py` to handle both raw and stripped channel tags without altering any model weights, prompts, seeds, or grading thresholds. Amended hashes are recorded in `notes/plan.amended.sha256`.
- **DFlash-2 acceptance rate caveat:** On standardized synthetic technical-essay prompts (`bench_serve.py`), SGLang's Prometheus gauges recorded mean acceptance lengths of **1.74 to 2.26 tokens/step** (`spec_accept_rate` 0.050 to 0.084 across 16 draft tokens). Workloads with higher predictability typically achieve higher acceptance lengths and may shift the crossover point slightly right.
- **No silent engine patching (`C_nvfp4_kv4`):** SGLang's `dev-cu13-muse-glimmer-15` container (`sha256:b3bf08e7...`) crashed inside `trtllm_mha_backend.py:2021` (`AttributeError: 'SWAKVPool' object has no attribute 'get_raw_kv_buffer'`). We recorded this exact upstream failure instead of patching engine internals.
- **`llama.cpp` memory caveat:** `D_gguf_q4k` ran with `-c 262144 -np 8` (32K/slot, default F16 KV) for evals and `-c 65536 -np 32` for sweeps, consuming 19.2 GiB VRAM (vs 91-95 GiB reserved by SGLang's `--mem-fraction-static 0.88`). Cold start was 3.0-6.0 s on `llama.cpp` vs 134-356 s on SGLang.
- **Evaluation-set limits:** `aime60` uses `k=2` (60 problems, 120 rollouts), giving wider CIs (+/-3.33 pp) than `mmlu_pro_hard` (n=393). Zero repetition loops were flagged by our n-gram detector; all incomplete outputs were `finish_reason="length"` truncations.

## Pinned artifacts

- `A_bf16`: `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`) + `Muse-Glimmer-1.5-30B-assistant` (`f8417c127ef82fd30337acd210ea2a89c9f9f65c`)
- `B_nvfp4` / `C_nvfp4_kv4`: `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`10be8b0abc62ea899ac715f7d9ad29517b203604`) + `Muse-Glimmer-1.5-30B-NVFP4-assistant` (`29586efd3008f8df8f0c6fd573ec283e3cd85e43`)
- `D_gguf_q4k`: `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`916bf4e6737f6e99751310a7d4c569f21da516aa`, `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`)
- Frozen long-context dataset (`glimmer15_longctx_eval.jsonl`, 240 items): SHA-256 `a60f92a74bb74f79c7a46be0c37288b8a40bdaceb8d5fdf4282946e53beff414`
- `mmlu_pro_hard393.jsonl` (393 items): SHA-256 `5f637f7784678e9e0e8c1e6c13a4e3edb04a58974e61d0fba8c39c7ee1cd56d1`

## How to cite

> Spheron Research (2026). *Study 10: Does Meta's QAD NVFP4 and DFlash-2 hold coding and 128K retrieval on Muse Glimmer 1.5 30B?* December 2026. https://github.com/spheronai/research/tree/main/2026-12-21-muse-glimmer-15-nvfp4-dflash2-kv
