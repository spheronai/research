# Does FP8 or NVFP4 KV cache break 128K retrieval? Gemma 4 vs Qwen3 on 1x RTX PRO 6000

Spheron Research, study 8. Measured 14 Dec 2026 on one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB) on Spheron. Version 1.

## Findings

- **FP8 KV cache holds retrieval accuracy across all three attention architectures while doubling 128K concurrency.** On 1x RTX PRO 6000 Blackwell (96 GB VRAM), `--kv-cache-dtype fp8` expanded single-GPU KV pool capacity by `1.97x` to `2.00x`: concurrent 128K user slots jumped from `3` to `6` on `Qwen3-14B-FP8`, `6` to `12` on `Qwen3.8-27B-FP8`, and `9` to `18` on `Gemma-4-26B-A4B-FP8`. Across 2,640 paired rollouts, FP8 KV showed **no measurable loss** on RULER-128K and OpenAI MRCR 8-needle (64K-124K) for both `Qwen3-14B` (`+3.0 pts`, 95% CI `-3.0` to `+9.0` on RULER-128K; `+6.66 pts` on MRCR in vLLM; `+3.0 pts`, CI `-1.0` to `+8.0` in SGLang 1.0.0) and `Qwen3.8-27B` (`-1.0 pt`, CI `-3.0` to `0.0` on RULER-128K; `+2.43 pts`, CI `-0.02` to `+7.21` on MRCR). On `Gemma-4-26B-A4B`, point estimates stayed within `0.0` pts on RULER-128K and `-3.44` pts on MRCR (`inconclusive` because wide 40-100 item CIs crossed the `-5.0` margin).
- **NVFP4 KV unlocks up to 32 concurrent 128K users on one 96 GB GPU (`3.38x` to `3.56x` BF16), but breaks 4-bit robustness asymmetrically by architecture.** On `Qwen3.8-27B-FP8` (3:1 hybrid GDN linear + full attention with KV in only 16 of 64 layers), `Q27-NVFP4` suffered pre-registered **measurable losses** on both **RULER-32K** (`92.0%` -> `88.0%`, `-4.0 pts`, 95% CI `-8.0` to `-1.0`) and **MRCR 8-needle** (`56.92%` -> `50.19%`, `-6.73 pts`, CI `-15.31` to `-0.01`, dropping 8-needle `>= 0.70` pass rate from `52.5%` to `45.0%`), even though `Q27-FP8` held cleanly. On dense `Qwen3-14B-FP8` under 4x static YaRN, `Q14-NVFP4` dropped `-8.0 pts` on RULER-128K (`60.0%` -> `52.0%`, CI `-16.0` to `0.0`, `inconclusive` at zero bound), concentrated in multi-needle stress (`niah_multikey_3` `96.0%` -> `80.0%`, `niah_multivalue` `80.0%` -> `56.0%`).
- **Contra community fears, Gemma 4 26B-A4B ran `--kv-cache-dtype nvfp4` cleanly on Blackwell `sm_120`, though vLLM fell back on global `head_dim=512` layers.** Because Gemma 4 mixes `head_dim=256` sliding layers with `head_dim=512` unified `K=V` global layers, `vLLM 0.35.0` routed `G26-BF16` and `G26-FP8` to `TRITON_ATTN`, while `G26-NVFP4` switched to `FLASHINFER` and triggered native FlashInfer decode fallback (`FlashInfer XQA decode does not support head_dim=512`). Capacity still scaled `3.46x` (`4,229,966` KV tokens, `32` concurrent 128K slots vs `9` in BF16), and retrieval stayed statistically indistinguishable at this sample size (`-4.0 pts`, CI `-12.0` to `+4.0` on RULER-128K; `+2.0 pts` on MRCR, `inconclusive`).
- **Two operational surprises hit on stock `vLLM 0.35.0` + CUDA 13.0 drivers (`580.196.07`) and under 32K high concurrency.** First, default `FLASH_ATTN` (`_vllm_fa2_C.varlen_fwd`) crashed at startup with `cudaErrorUnsupportedPtxVersion` on `Q14-BF16` and `Q27-BF16` until `--attention-backend FLASHINFER` was passed explicitly (quantized KV auto-routed away from FA2). Second, `Q14-BF16` (`3` slots at 128K, `428,544` KV tokens) hit `2` real KV cache preemptions at `32K C=16` (`8,017.1` prompt tok/s), whereas `Q14-FP8` and `Q14-NVFP4` eliminated preemptions (`0`) and boosted peak 32K prompt throughput by `+19.6%` (`9,589.1` tok/s) while cutting active energy from `67.01` to `59.59` to `60.34 J / 1k prompt tokens`.
- **On Gemma 4 26B-A4B, switching from BF16 KV to FP8 KV boosted 128K prefill throughput by `+71.1%` and cut GPU energy per token by `27.8%`.** At 128K `C=4`, `G26-FP8` delivered `12,005.9` prompt tok/s (`47.60 J / 1k prompt`) vs `7,017.9` tok/s for `G26-BF16` (`65.94 J / 1k prompt`), outperforming `G26-NVFP4` (`10,309.3` tok/s, `52.02 J / 1k prompt`) because FP8 stayed on `TRITON_ATTN` while NVFP4 incurred FlashInfer non-XQA decode fallback overhead.

## Main charts

![Paired retrieval accuracy and similarity change vs. matched BF16 KV baseline with 95% bootstrap confidence intervals (10,000 resamples) across RULER 128K and OpenAI MRCR 8-needle. FP8 KV stays near or above BF16 across Qwen3-14B and Qwen3.8-27B, while Q27-NVFP4 suffers a statistically significant -6.7 pt drop on MRCR 8-needle and Q14-NVFP4 drops -8.0 pts (CI -16.0 to 0.0) on RULER 128K.](charts/retrieval_vs_bf16.png)

![Single-GPU 128K concurrent request slots unlocked by FP8 and NVFP4 KV quantization on 1x RTX PRO 6000 Blackwell (96 GB VRAM). FP8 doubles concurrent 128K capacity across every architecture (3 to 6 on Qwen3-14B, 6 to 12 on Qwen3.8-27B, 9 to 18 on Gemma-4-26B-A4B); NVFP4 reaches 11, 20, and 32 concurrent 128K slots.](charts/kv_capacity_128k_slots.png)

![Long-context prompt throughput across 32K concurrency (C=1, 4, 8, 16) and 128K stress (C=1, 2, 4). Qwen3-14B-BF16 suffers KV cache preemptions at 32K C=16 (8,017 vs 9,485-9,589 tok/s for quantized KV), while Gemma-4-26B-A4B jumps from 7,018 tok/s (BF16) to 12,006 tok/s (FP8) and 10,309 tok/s (NVFP4) at 128K C=4.](charts/longctx_throughput_and_ttft.png)

![128K accuracy breakdown by retrieval task for BF16, FP8, and NVFP4 KV cache across Qwen3-14B, Gemma-4-26B-A4B, and Qwen3.8-27B. Multi-key UUID and Multi-value needle recall degrade sharply under NVFP4 KV on dense YaRN Qwen3-14B (-16 to -24 pts), while multi-hop MRCR similarity drops measurably on hybrid Qwen3.8-27B.](charts/accuracy_128k_by_task.png)

## Results

### Long-context retrieval accuracy and paired deltas vs. BF16 KV

All evaluations used byte-identical pre-tokenized prompts per model family (`temperature=0.0`, `seed=0`, thinking mode disabled). Paired deltas and 95% confidence intervals come from 10,000 paired bootstrap resamples over items (`seed=0`), evaluated against the pre-registered `-5.0` percentage point non-inferiority margin.

#### Summary by arm and benchmark (2,640 rollouts total)

| Arm | Model & Engine | KV Dtype | KV Pool (Tokens) | 128K Slots (Exact) | RULER-32K (n=100) | RULER-128K (n=100) | MRCR 8-Needle Sim (n=40) | MRCR Pass >=0.70 |
|---|---|---|---|---:|---:|---:|---:|---:|
| `Q14-BF16` | Qwen3-14B-FP8 (vLLM) | BF16 | 428,544 | 3 (3.27x) | 59.0% | 60.0% | 10.62% | 2.5% |
| `Q14-FP8` | Qwen3-14B-FP8 (vLLM) | FP8 | 857,088 | 6 (6.54x) | 58.0% | 63.0% | 17.29% | 10.0% |
| `Q14-NVFP4` | Qwen3-14B-FP8 (vLLM) | NVFP4 | 1,523,712 | 11 (11.62x) | 54.0% | 52.0% | 14.42% | 5.0% |
| `Q14-SG-BF16` | Qwen3-14B-FP8 (SGLang) | BF16 | 442,505 | 3 (3.38x) | 60.0% | 58.0% | 11.57% | 2.5% |
| `Q14-SG-FP8` | Qwen3-14B-FP8 (SGLang) | FP8 | 885,010 | 6 (6.75x) | 59.0% | 61.0% | 12.35% | 2.5% |
| `G26-BF16` | Gemma-4-26B-A4B (vLLM) | BF16 | 1,223,265 | 9 (9.33x) | 65.0% | 60.0% | 19.48% | 10.0% |
| `G26-FP8` | Gemma-4-26B-A4B (vLLM) | FP8 | 2,446,092 | 18 (18.66x) | 62.0% | 60.0% | 16.04% | 5.0% |
| `G26-NVFP4` | Gemma-4-26B-A4B (vLLM) | NVFP4 | 4,229,966 | 32 (32.27x) | 62.0% | 56.0% | 21.48% | 12.5% |
| `Q27-BF16` | Qwen3.8-27B-FP8 (vLLM) | BF16 | 810,041 | 6 (6.18x) | 92.0% | 84.0% | 56.92% | 52.5% |
| `Q27-FP8` | Qwen3.8-27B-FP8 (vLLM) | FP8 | 1,595,994 | 12 (12.18x) | 90.0% | 83.0% | 59.35% | 55.0% |
| `Q27-NVFP4` | Qwen3.8-27B-FP8 (vLLM) | NVFP4 | 2,739,404 | 20 (20.90x) | 88.0% | 82.0% | 50.19% | 45.0% |

#### Pre-registered paired bootstrap comparisons vs. matched BF16 KV

| Contrast | Benchmark | Baseline (%) | Quantized (%) | Paired Delta (pts) | 95% CI | Verdict |
|---|---|---:|---:|---:|---|---|
| `Q14-FP8` vs `Q14-BF16` | RULER-32K | 59.0 | 58.0 | -1.0 | -5.0 to +2.0 | Inconclusive |
| `Q14-FP8` vs `Q14-BF16` | RULER-128K | 60.0 | 63.0 | +3.0 | -3.0 to +9.0 | No measurable loss |
| `Q14-FP8` vs `Q14-BF16` | MRCR-8needle-sim | 10.62 | 17.29 | +6.66 | +0.90 to +14.20 | No measurable loss |
| `Q14-FP8` vs `Q14-BF16` | MRCR-8needle-pass70 | 2.5 | 10.0 | +7.5 | 0.0 to +17.5 | No measurable loss |
| `Q14-NVFP4` vs `Q14-BF16` | RULER-32K | 59.0 | 54.0 | -5.0 | -12.0 to +2.0 | Inconclusive |
| `Q14-NVFP4` vs `Q14-BF16` | RULER-128K | 60.0 | 52.0 | -8.0 | -16.0 to 0.0 | Inconclusive |
| `Q14-NVFP4` vs `Q14-BF16` | MRCR-8needle-sim | 10.62 | 14.42 | +3.80 | -1.46 to +10.52 | No measurable loss |
| `Q14-SG-FP8` vs `Q14-SG-BF16` | RULER-32K | 60.0 | 59.0 | -1.0 | -3.0 to 0.0 | No measurable loss |
| `Q14-SG-FP8` vs `Q14-SG-BF16` | RULER-128K | 58.0 | 61.0 | +3.0 | -1.0 to +8.0 | No measurable loss |
| `Q14-SG-FP8` vs `Q14-SG-BF16` | MRCR-8needle-sim | 11.57 | 12.35 | +0.78 | -4.78 to +6.25 | No measurable loss |
| `G26-FP8` vs `G26-BF16` | RULER-32K | 65.0 | 62.0 | -3.0 | -10.0 to +4.0 | Inconclusive |
| `G26-FP8` vs `G26-BF16` | RULER-128K | 60.0 | 60.0 | 0.0 | -8.0 to +8.0 | Inconclusive |
| `G26-FP8` vs `G26-BF16` | MRCR-8needle-sim | 19.48 | 16.04 | -3.44 | -11.97 to +4.68 | Inconclusive |
| `G26-NVFP4` vs `G26-BF16` | RULER-32K | 65.0 | 62.0 | -3.0 | -9.0 to +3.0 | Inconclusive |
| `G26-NVFP4` vs `G26-BF16` | RULER-128K | 60.0 | 56.0 | -4.0 | -12.0 to +4.0 | Inconclusive |
| `G26-NVFP4` vs `G26-BF16` | MRCR-8needle-sim | 19.48 | 21.48 | +2.00 | -9.02 to +13.14 | Inconclusive |
| `Q27-FP8` vs `Q27-BF16` | RULER-32K | 92.0 | 90.0 | -2.0 | -5.0 to 0.0 | Inconclusive |
| `Q27-FP8` vs `Q27-BF16` | RULER-128K | 84.0 | 83.0 | -1.0 | -3.0 to 0.0 | No measurable loss |
| `Q27-FP8` vs `Q27-BF16` | MRCR-8needle-sim | 56.92 | 59.35 | +2.43 | -0.02 to +7.21 | No measurable loss |
| `Q27-FP8` vs `Q27-BF16` | MRCR-8needle-pass70 | 52.5 | 55.0 | +2.5 | 0.0 to +7.5 | No measurable loss |
| `Q27-NVFP4` vs `Q27-BF16` | RULER-32K | 92.0 | 88.0 | -4.0 | -8.0 to -1.0 | **Measurable loss** |
| `Q27-NVFP4` vs `Q27-BF16` | RULER-128K | 84.0 | 82.0 | -2.0 | -5.0 to 0.0 | Inconclusive |
| `Q27-NVFP4` vs `Q27-BF16` | MRCR-8needle-sim | 56.92 | 50.19 | -6.73 | -15.31 to -0.01 | **Measurable loss** |
| `Q27-NVFP4` vs `Q27-BF16` | MRCR-8needle-pass70 | 52.5 | 45.0 | -7.5 | -17.5 to 0.0 | Inconclusive |

#### Per-task breakdown at 128K (`n=25` items per task)

On pure needle-in-a-haystack retrieval at 128K, NVFP4's sharpest degradation appeared on `Qwen3-14B` (`niah_multikey_3`: `96.0%` BF16 / `96.0%` FP8 -> `80.0%` NVFP4; `niah_multivalue`: `80.0%` BF16 / `84.0%` FP8 -> `56.0%` NVFP4), whereas on `Qwen3.8-27B` exact needle recall stayed high (`100.0%` on both `niah_multikey_3` and `niah_multivalue` across all KV dtypes) while multi-step variable tracking (`ruler_vt`: `52.0%` BF16 -> `48.0%` FP8 -> `44.0%` NVFP4) and dense MRCR 8-needle (`56.92%` -> `50.19%`) bore the 4-bit error. On `Gemma-4-26B-A4B`, `niah_multikey_3` stayed at `96.0%` (BF16 and FP8) before dipping to `88.0%` in NVFP4, and `ruler_vt` moved from `40.0%` (BF16) to `36.0%` (FP8) and `28.0%` (NVFP4).

### Long-context throughput, preemption, and active GPU energy

Workload: `bench_longctx.py` against `127.0.0.1:8000` with unique random non-overlapping prompts per request, prefix caching off, `--ignore-eos`, 32K sweep (`32,768` in / `256` out across `C=1, 4, 8, 16`, 2 repeats) and 128K stress (`126,976` in / `128` out across `C=1, 2, 4`, 1 repeat).

| Arm | Bucket & Concurrency | Input tok/s | Output tok/s | TTFT p50 (ms) | TTFT p95 (ms) | Preemptions | Active GPU Power (W) | Energy (J / 1k prompt) | Energy (J / out tok) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q14-BF16` | 32k C=1 | 4,857.0 | 37.9 | 2,872.6 | 2,904.2 | 0.0 | 435.5 | 89.66 | 11.481 |
| `Q14-FP8` | 32k C=1 | 5,169.8 | 40.4 | 2,924.2 | 2,930.7 | 0.0 | 453.8 | 87.77 | 11.239 |
| `Q14-NVFP4` | 32k C=1 | 5,164.2 | 40.3 | 3,057.1 | 3,073.8 | 0.0 | 450.5 | 87.25 | 11.171 |
| `Q14-BF16` | 32k C=16 | 8,017.1 | 62.6 | 16,092.7 | 56,521.2 | **2.0** | 537.2 | 67.01 | 8.581 |
| `Q14-FP8` | 32k C=16 | 9,485.1 | 74.1 | 7,345.8 | 42,324.1 | 0.0 | 565.2 | 59.59 | 7.630 |
| `Q14-NVFP4` | 32k C=16 | 9,589.1 | 74.9 | 8,343.6 | 43,254.2 | 0.0 | 578.5 | 60.34 | 7.725 |
| `Q14-BF16` | 128k C=4 | 4,686.6 | 4.7 | 62,589.8 | 100,406.3 | 0.0 | 576.3 | 122.97 | 121.995 |
| `Q14-FP8` | 128k C=4 | 4,759.2 | 4.8 | 64,335.0 | 98,580.9 | 0.0 | 585.4 | 123.00 | 122.026 |
| `Q14-NVFP4` | 128k C=4 | 4,604.4 | 4.6 | 67,196.4 | 103,045.7 | 0.0 | 591.9 | 128.55 | 127.532 |
| `G26-BF16` | 32k C=1 | 9,792.9 | 76.5 | 1,871.6 | 1,877.8 | 0.0 | 363.2 | 37.09 | 4.750 |
| `G26-FP8` | 32k C=1 | 12,111.6 | 94.6 | 1,302.4 | 1,308.9 | 0.0 | 377.8 | 31.20 | 3.995 |
| `G26-NVFP4` | 32k C=1 | 11,331.2 | 88.5 | 1,422.1 | 1,426.4 | 0.0 | 384.6 | 33.94 | 4.346 |
| `G26-BF16` | 32k C=16 | 16,416.8 | 128.2 | 5,451.1 | 25,156.3 | 0.0 | 469.4 | 28.59 | 3.661 |
| `G26-FP8` | 32k C=16 | 23,947.0 | 187.0 | 4,371.1 | 16,935.2 | 0.0 | 532.5 | 22.24 | 2.848 |
| `G26-NVFP4` | 32k C=16 | 22,494.8 | 175.7 | 5,026.9 | 18,454.6 | 0.0 | 517.8 | 23.02 | 2.947 |
| `G26-BF16` | 128k C=4 | 7,017.9 | 7.1 | 44,576.9 | 68,077.0 | 0.0 | 462.7 | 65.94 | 65.415 |
| `G26-FP8` | 128k C=4 | 12,005.9 | 12.1 | 25,957.4 | 39,501.2 | 0.0 | 571.5 | 47.60 | 47.228 |
| `G26-NVFP4` | 128k C=4 | 10,309.3 | 10.4 | 30,348.4 | 46,316.9 | 0.0 | 536.3 | 52.02 | 51.607 |

## What we did

- **GPU:** 1x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM, 600 W power limit, driver `580.196.07`, CUDA 13.0, Ubuntu 24.04.5 LTS, 24 vCPU Intel Xeon 6776P, 218 GB RAM).
- **Checkpoints (pinned HF revisions):**
  - `Qwen/Qwen3-14B-FP8` (`9a283b4a5efbc09ce247e0ae5b02b744739e525a`, native 32K extended to 131,072 with 4x static YaRN)
  - `Qwen/Qwen3.8-27B-FP8` (`c3a462cc3d38cf351f3b26cbd763469eeb74ef81`, native 262K 3:1 hybrid Gated DeltaNet + full attention)
  - `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`24225d6fc3613bb4367d1b48953d2c35722c9135`, native 262K 5:1 sliding/global unified-KV MoE, `global_head_dim=512`)
- **Engines & flags:** `vLLM 0.35.0` (`torch==2.14.0`, `flashinfer-python==0.7.6.post1`, `triton==3.8.0`), `--max-model-len 131072`, `--gpu-memory-utilization 0.90`, `--seed 0`, `--no-enable-prefix-caching`, `--limit-mm-per-prompt '{"image":0,"video":0}'`. Control arms `Q14-SG-BF16` and `Q14-SG-FP8` used `sglang==1.0.0` (`flashinfer-python==0.7.4`), `--context-length 131072`, `--mem-fraction-static 0.88`, `--random-seed 0`, `--disable-radix-cache`.
- **Pre-registration:** `PLAN.md` and the initial `harness/` scripts were SHA-256 stamped in `notes/plan.sha256` before any GPU measurement; the executed scripts are stamped in `notes/executed.sha256`.
- **Reproducibility:** `harness/analyze.py` rebuilds every price-free CSV in `results/` and every PNG/SVG chart in `charts/` directly from raw logs. Total billed runtime was `10.694` GPU hours.

## Caveats

- **Static 4x YaRN on Qwen3-14B sets a lower absolute baseline at 128K (`60.0%` RULER, `10.62%` MRCR).** `Qwen3-14B-FP8` has a native 32K context window and requires YaRN scaling to reach 128K; furthermore, `Qwen3-14B` achieved `0.0%` exact 5-variable match on `ruler_vt` (partial-match score `73.6%` to `84.0%`, consistently emitting distractor variable names alongside target variables across BF16, FP8, NVFP4, and SGLang). Its delta between KV precisions isolates KV quantization cleanly, but absolute capability lags native-long-context models like `Qwen3.8-27B`.
- **MRCR sample size (`n=40`) and `RULER-128K` (`n=100`) leave mid-single-digit deltas on Gemma 4 statically classified as `inconclusive`.** Gemma 4 26B-A4B showed higher item-to-item variance than `Qwen3.8-27B`, so larger `n` would be needed to confirm or rule out a 3 to 4 pt effect on `G26-NVFP4` (`-4.0`, CI `-12.0` to `+4.0`).
- **Throughput sweeps ran on `Q14-*` and `G26-*` only**, as pre-registered in `PLAN.md`, while all 11 arms received full 240-item accuracy and startup KV-capacity measurements.
- **No external KV calibration scales.** `vLLM 0.35.0` and `SGLang 1.0.0` ran with uncalibrated runtime quantization defaults (`fp8` and `nvfp4`), matching typical operator usage.

## Deviations from the plan

1. **`FLASH_ATTN` driver/PTX crash on `Q14-BF16` and `Q27-BF16`.** Initial startups with default `FLASH_ATTN` crashed inside `_vllm_fa2_C.varlen_fwd` with `cudaErrorUnsupportedPtxVersion` on driver `580.196.07`. Because `vLLM 0.35.0` ignored the `VLLM_ATTENTION_BACKEND` environment variable, we re-ran `Q14-BF16` and `Q27-BF16` using the CLI flag `--attention-backend FLASHINFER` (documented in `PLAN.md`'s FlashInfer fallback clause), matching the FlashInfer backend used by `Q14-FP8`, `Q14-NVFP4`, `Q27-FP8`, and `Q27-NVFP4`.
2. **Hugging Face `transformers` v5 `rope_parameters` override schema.** Instead of legacy `rope_scaling`, `transformers==5.25.1` and `5.19.0` required `--hf-overrides '{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000},"max_position_embeddings":131072}'` (and the equivalent `--json-model-override-args` on SGLang) to activate 131,072 YaRN context on `Qwen3-14B-FP8`.
3. **128K benchmark recovery and Prometheus preemption regex.** During the initial `Q14-FP8` and `Q14-NVFP4` runs, the 128K bench loop passed the model directory path instead of `--model study8-model`, and `bench_longctx.py`'s preemption scraper matched `num_preemptions` broadly. We fixed both bugs in `run_arm.sh` (`--model "$NAME"`) and `bench_longctx.py` (`"num_preemptions_total" in line`) and re-ran the 128K bench windows for `Q14-FP8` and `Q14-NVFP4` alongside `Q14-BF16`, leaving 11/11 eval arms and 66/66 throughput runs complete.
4. **Setup dependency.** Added `jinja2` to the evaluation environment for Hugging Face chat templates and verified all three family datasets froze cleanly at 240 items each.
