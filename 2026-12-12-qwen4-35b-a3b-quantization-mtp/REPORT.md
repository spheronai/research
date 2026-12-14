# FP8 vs NVFP4 vs GGUF on Qwen4-35B-A3B: does 3-to-4-bit quantization hold reasoning, and where does MTP stop paying?

Spheron Research, study 7. Measured 12 to 13 Dec 2026 on one NVIDIA RTX PRO 6000 Blackwell PCIe (96 GB) on Spheron. Version 1.

## Findings

- **On a single 96 GB Blackwell GPU, `RadixArk/Qwen4-35B-A3B-NVFP4` delivers the lowest GPU time per solved problem and highest throughput with no measurable accuracy loss against BF16 on AIME 24+25.** On AIME 2024+2025 (`k=2`, 120 rollouts/arm, 32,768 max tokens), BF16 scored 89.17%, FP8 scored 88.33% (-0.83 pts, 95% CI -5.83 to +4.17, inconclusive), NVFP4 scored **90.83%** (+1.67 pts, CI -2.50 to +6.67, **no measurable loss**), Unsloth `UD-Q4_K_XL` scored **93.33%** (+4.17 pts, CI 0.00 to +9.17, **no measurable loss**), and ISTA-DASLab `GSQ-RCO IQ3_XXS` scored 89.17% (0.00 pts, CI -5.00 to +4.17, inconclusive). Mean completion length stayed within +/-8% of BF16 across every quantized arm, with 0.0% repetition loops across all 3,440 rollouts.
- **Coding and multi-step MMLU-Pro Hard reasoning show sharper separation between SGLang formats and 3-to-4-bit GGUF.** On LiveCodeBench v6 (175 problems, 24,576 max tokens), BF16 scored 60.57%, NVFP4 scored 58.86% (-1.71 pts, CI -6.86 to +3.43, inconclusive), FP8 scored 57.71% (-2.86 pts, CI -8.57 to +2.86, inconclusive), `GSQ-RCO IQ3_XXS` dropped to 55.43% (-5.14 pts, CI -10.29 to 0.00), and `UD-Q4_K_XL` dropped to 54.86% (-5.71 pts, CI -12.00 to +0.57). On MMLU-Pro Hard-393 (the consensus-hard slice failed by all Study 1 non-thinking arms), FP8 (`43.26%`), `UD-Q4_K_XL` (`43.00%`), and `GSQ-RCO IQ3_XXS` (`42.24%`) all cleared the -5.0 pt non-inferiority gate with no measurable loss against BF16 (`41.73%`), while NVFP4 scored 40.46% (-1.27 pts, CI -5.09 to +2.54, marginal inconclusive).
- **Serving format and engine overwhelm weight bit-width by 7.5x to 8.9x in throughput and GPU-seconds per solved task.** Under the Study 1/4 interactive SLA (`TPOT p50 <= 50 ms`, `TTFT p95 <= 2,000 ms`), NVFP4 on SGLang reached **3,475.73 output tok/s** at concurrency `C=64` (**`0.0998 J/tok`**) and FP8 reached **2,816.79 tok/s** (`0.1237 J/tok`). On `llama.cpp`, despite faster 1-user speeds (`186.81` to `195.48 tok/s` with MTP), multi-user contention caused TTFT p95 to breach 2.0 s by `C=16`, capping SLA throughput at **412.01 tok/s** (`UD-Q4_K_XL`, `0.5732 J/tok`) and **434.87 tok/s** (`GSQ-RCO IQ3_XXS`, `0.5338 J/tok`). Effective GPU time per 1,000 solved LiveCodeBench v6 problems: **5,428.0 GPU-s for NVFP4** vs 6,641.4 GPU-s for FP8, 12,918.6 GPU-s for BF16, 45,546.5 GPU-s for `GSQ IQ3_XXS`, and **48,247.4 GPU-s for `UD-Q4_K_XL`** (8.9x slower than NVFP4). On AIME 24+25: **2,686.6 GPU-s for NVFP4** vs **20,066.7 GPU-s** for `UD-Q4_K_XL` (7.5x) and **22,621.2 GPU-s** for `GSQ IQ3_XXS` (8.4x).
- **Speculative decoding stops paying early under multi-tenant load on SGLang and `llama.cpp`, whereas vLLM scales FP8 + MTP past C=32.** At `C=1`, built-in Multi-Token Prediction (MTP) gives real latency wins everywhere: **1.330x** on FP8 SGLang (`204.69` vs `153.88 tok/s`), **1.281x** on NVFP4 SGLang (`212.10` vs `165.62 tok/s`), **1.226x** on FP8 vLLM (`193.82` vs `158.14 tok/s`), **1.209x** on `UD-Q4_K_XL` `llama.cpp` (`186.81` vs `154.54 tok/s`), and **1.200x** on `GSQ IQ3_XXS` `llama.cpp` (`195.48` vs `162.85 tok/s`). As batch size grows, SGLang's speculative branch tightens concurrency limits (`max_running_requests=48` for MTP, `42` for DFlash2): DFlash2 flips below `1.00x` at **C=4** (`0.892x` FP8, `0.887x` NVFP4), `llama.cpp` MTP flips below `1.00x` at **C=4** (`0.944x` UD-Q4, `0.728x` GSQ IQ3_XXS), and SGLang MTP crosses below `1.00x` at **C=16** on NVFP4 (`0.964x`) and **C=32** on FP8 (`0.985x`) and BF16 (`0.735x`). At `C=64`, enabling MTP/DFlash2 drops SGLang NVFP4 throughput from 3,475.73 tok/s down to 2,208.87 (`0.636x`) / 1,560.87 (`0.449x`) and pushes TTFT p95 past 19.0 s. By contrast, `vllm/vllm-openai:qwen4` on FP8 sustained monotonic MTP gains up through `C=32` (`1,932.58` vs `1,531.14 tok/s`, **1.262x**), outperforming SGLang FP8 + MTP at C=32 (`1,887.15 tok/s`), though plain SGLang `none` at C=64 (`2,816.79 tok/s`) still holds peak FP8 capacity.

## Main charts

![Paired accuracy deltas against BF16 with 95% paired bootstrap confidence intervals (10,000 resamples) across AIME 24+25, LiveCodeBench v6, and MMLU-Pro Hard-393, showing the pre-registered -5.0 percentage point non-inferiority margin.](charts/fig2_paired_deltas.png)

![Speculative decoding speedup multiplier relative to spec=none across concurrencies 1 to 64 on 1x RTX PRO 6000. DFlash2 and llama.cpp MTP cross below 1.00x by concurrency 4, while SGLang MTP crosses at concurrency 16 (NVFP4) and 32 (FP8).](charts/fig3_speculative_crossover.png)

![Single-user best throughput, maximum SLA-compliant throughput, and active-window GPU energy per output token across all six runtime arms. NVFP4 SGLang reaches 3,476 tok/s at 0.10 J/tok compared with 412-435 tok/s at 0.53-0.57 J/tok on llama.cpp GGUF.](charts/fig4_throughput_sla_energy.png)

## Results

### Quality, truncations, loops, and token budget

Sampling followed Qwen4's official thinking configuration (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`, `reasoning_effort="high"`, deterministic per-run seed). Paired deltas and 95% confidence intervals vs Arm A (`BF16`) come from 10,000 problem-level bootstrap resamples (seed 0).

#### AIME 2024 + 2025 (60 problems x 2 runs = 120 rollouts/arm, max 32,768 tokens)

| Arm | Accuracy (Pass@2) | Paired delta vs BF16 (95% CI) | Verdict | Truncations | Loops | Mean / median tokens | Token ratio vs BF16 (95% CI) |
|---|---:|---|---|---:|---:|---:|---|
| A, BF16 (SGLang) | 89.17% (91.67%) | ref | ref | 10.00% | 0.0% | 8,397.3 / 4,059.8 | 1.000 |
| B, FP8 (SGLang) | 88.33% (93.33%) | -0.83 (-5.83 to +4.17) | inconclusive | 8.33% | 0.0% | 8,263.7 / 3,274.8 | 0.9841 (0.8954 to 1.0814) |
| C, NVFP4 (SGLang) | 90.83% (93.33%) | +1.67 (-2.50 to +6.67) | no measurable loss | 6.67% | 0.0% | 8,481.6 / 4,059.2 | 1.0100 (0.8895 to 1.1512) |
| D, UD-Q4_K_XL (`llama.cpp`) | 93.33% (95.00%) | +4.17 (0.00 to +9.17) | no measurable loss | 5.83% | 0.0% | 7,716.2 / 4,188.8 | 0.9189 (0.8001 to 1.0406) |
| E, GSQ-RCO IQ3_XXS (`llama.cpp`) | 89.17% (93.33%) | 0.00 (-5.00 to +4.17) | inconclusive | 9.17% | 0.0% | 8,771.9 / 4,800.5 | 1.0446 (0.9133 to 1.2016) |

#### LiveCodeBench v6 (175 problems x 1 run, max 24,576 tokens)

| Arm | Accuracy | Paired delta vs BF16 (95% CI) | Verdict | Truncations | Loops | Mean / median tokens | Token ratio vs BF16 (95% CI) |
|---|---:|---|---|---:|---:|---:|---|
| A, BF16 (SGLang) | 60.57% | ref | ref | 30.29% | 0.0% | 11,073.2 / 7,260.0 | 1.000 |
| B, FP8 (SGLang) | 57.71% | -2.86 (-8.57 to +2.86) | inconclusive | 31.43% | 0.0% | 10,796.1 / 5,556.0 | 0.9750 (0.9062 to 1.0453) |
| C, NVFP4 (SGLang) | 58.86% | -1.71 (-6.86 to +3.43) | inconclusive | 32.57% | 0.0% | 11,104.7 / 7,645.0 | 1.0029 (0.9289 to 1.0827) |
| D, UD-Q4_K_XL (`llama.cpp`) | 54.86% | -5.71 (-12.00 to +0.57) | inconclusive | 33.14% | 0.0% | 10,905.3 / 6,872.0 | 0.9848 (0.9131 to 1.0585) |
| E, GSQ-RCO IQ3_XXS (`llama.cpp`) | 55.43% | -5.14 (-10.29 to 0.00) | inconclusive | 32.57% | 0.0% | 10,978.9 / 5,731.0 | 0.9915 (0.9179 to 1.0668) |

#### MMLU-Pro Hard-393 (393 consensus-hard Study 1 failures x 1 run, max 16,384 tokens)

| Arm | Accuracy | Paired delta vs BF16 (95% CI) | Verdict | Truncations | Loops | Mean / median tokens | Token ratio vs BF16 (95% CI) |
|---|---:|---|---|---:|---:|---:|---|
| A, BF16 (SGLang) | 41.73% | ref | ref | 10.43% | 0.0% | 3,924.9 / 1,387.0 | 1.000 |
| B, FP8 (SGLang) | 43.26% | +1.53 (-2.04 to +5.09) | no measurable loss | 9.67% | 0.0% | 3,889.5 / 1,426.0 | 0.9910 (0.9000 to 1.0925) |
| C, NVFP4 (SGLang) | 40.46% | -1.27 (-5.09 to +2.54) | inconclusive | 10.43% | 0.0% | 4,223.8 / 1,608.0 | 1.0762 (0.9796 to 1.1802) |
| D, UD-Q4_K_XL (`llama.cpp`) | 43.00% | +1.27 (-2.80 to +5.34) | no measurable loss | 9.41% | 0.0% | 3,844.1 / 1,407.0 | 0.9794 (0.8849 to 1.0815) |
| E, GSQ-RCO IQ3_XXS (`llama.cpp`) | 42.24% | +0.51 (-3.56 to +4.58) | no measurable loss | 10.18% | 0.0% | 3,995.7 / 1,417.0 | 1.0180 (0.9187 to 1.1290) |

### Speculative decoding crossover across concurrency (`spec / none`)

Unified async streaming sweep (`harness/bench_serve.py`, ~512 input tokens / 1,024 output tokens, `reasoning_effort="off"`, `ignore_eos=True`, 2 repeats per concurrency level).

| Arm & mode | C=1 (tok/s, ratio) | C=2 (ratio) | C=4 (ratio) | C=8 (ratio) | C=16 (ratio) | C=32 (ratio) | C=64 (tok/s, ratio) | Crossover (<1.00x) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| FP8 SGLang · MTP | 204.69 (**1.330x**) | 1.291x | 1.182x | 1.138x | 1.045x | 0.985x | 1,892.25 (0.672x) | C=32 |
| FP8 SGLang · DFlash2 | 160.72 (**1.044x**) | 1.017x | 0.892x | 0.829x | 0.790x | 0.601x | 1,152.90 (0.409x) | C=4 |
| NVFP4 SGLang · MTP | 212.10 (**1.281x**) | 1.312x | 1.134x | 1.055x | 0.964x | 0.893x | 2,208.87 (0.636x) | C=16 |
| NVFP4 SGLang · DFlash2 | 179.08 (**1.081x**) | 1.088x | 0.887x | 0.836x | 0.743x | 0.639x | 1,560.87 (0.449x) | C=4 |
| BF16 SGLang · MTP | 177.77 (**1.223x**) | - | 1.117x | - | 1.067x | 0.735x | - | C=32 |
| UD-Q4_K_XL `llama.cpp` · MTP | 186.81 (**1.209x**) | 1.070x | 0.944x | 1.027x | 1.032x | 0.709x | - | C=4 (rebounds C=8/16 under contention, <1x at C=32) |
| GSQ IQ3_XXS `llama.cpp` · MTP | 195.48 (**1.200x**) | - | 0.728x | - | 0.966x | 0.789x | - | C=4 |
| FP8 vLLM · MTP | 193.82 (**1.226x**) | - | 1.261x | - | 1.179x | 1.262x | - | Did not cross up to C=32 (1,932.58 vs 1,531.14 tok/s) |

**Mechanism observed in server logs:** SGLang initializes with `max_running_requests=48` under MTP (`available_gpu_mem=8.34 GB` on NVFP4) and `max_running_requests=42` under DFlash2 (`available_gpu_mem=3.19 GB`). Under speculative decoding, Qwen4's hybrid Gated DeltaNet layers allocate multiple recurrent state snapshots per verified draft window (`mamba num: 132` at 39 running requests on NVFP4 MTP vs `mamba num: 60` at 20 running requests without speculation). Once batch concurrency approaches 32 to 64, requests spill into `#queue-req` and draft verification competes for memory bandwidth, pushing `ttft_p95_ms` up from 999.1 ms (`NVFP4 none@C64`) to 19,030.6 ms (`NVFP4 mtp@C64`) and 25,546.6 ms (`NVFP4 dflash2@C64`).

### SLA throughput, active-window GPU energy, and GPU-seconds per solved problem

GPU-seconds per 1,000 solved problems equals `(mean_completion_tokens / accuracy) * 1,000 / sla_output_tok_s`. Energy per output token integrates `nvidia-smi` active samples (`utilization.gpu > 5%`) over `bench_serve.py`'s exact benchmark window (`utc` timestamps aligned to request windows).

| Arm | 1-user best tok/s (mode) | SLA knee (mode) | SLA throughput (tok/s) | Active W / J/tok at SLA | Peak tok/s (mode) | GPU-s / 1k solved AIME | GPU-s / 1k solved LCB v6 | GPU-s / 1k solved MMLU-Hard |
|---|---:|---|---:|---|---:|---:|---:|---:|
| C, NVFP4 (SGLang) | 212.10 (mtp) | `none@C64` | **3,475.73** | 346.9 W / **0.0998 J** | 3,475.73 (`none@C64`) | **2,686.6** | **5,428.0** | **3,003.5** |
| B, FP8 (SGLang) | 204.69 (mtp) | `none@C64` | 2,816.79 | 348.6 W / 0.1237 J | 2,816.79 (`none@C64`) | 3,321.3 | 6,641.4 | 3,191.9 |
| F, FP8 (vLLM) | 193.82 (mtp) | `mtp@C32` | 1,932.58 | 405.8 W / 0.2099 J | 1,932.58 (`mtp@C32`) | - | - | - |
| A, BF16 (SGLang) | 177.77 (mtp) | `none@C32` | 1,415.14 | 333.2 W / 0.2355 J | 1,415.14 (`none@C32`) | 6,654.6 | 12,918.6 | 6,646.3 |
| E, GSQ IQ3_XXS (`llama.cpp`) | 195.48 (mtp) | `none@C4` | 434.87 | 232.1 W / 0.5338 J | 628.01 (`none@C32`) | 22,621.2 | 45,546.5 | 21,752.5 |
| D, UD-Q4_K_XL (`llama.cpp`) | 186.81 (mtp) | `none@C4` | 412.01 | 236.2 W / 0.5732 J | 774.33 (`none@C32`) | 20,066.7 | 48,247.4 | 21,698.0 |

## What we did

- **GPU:** 1x NVIDIA RTX PRO 6000 Blackwell PCIe (96 GB VRAM, 24 vCPU, 218 GB RAM).
- **Checkpoints & pinned revisions:**
  - A (`A_bf16`): `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`) on `lmsysorg/sglang:qwen4`
  - B (`B_fp8`): `Qwen/Qwen4-35B-A3B-FP8` (`96ea0a8503cae69ab63ba4710bce595e50d2998e`) on `lmsysorg/sglang:qwen4`
  - C (`C_nvfp4`): `RadixArk/Qwen4-35B-A3B-NVFP4` (`b5e5f103d0413640b83981af5b9cb932fd0e6d53`) on `lmsysorg/sglang:qwen4`
  - D (`D_gguf_udq4`): `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` (`3260a77d6f04ad2a5b227b1915b6a1d148140fad`) on `ggml-org/llama.cpp` (`e73bdeb3436c60a96ed02f8649078298ee5deea1`)
  - E (`E_gguf_gsq_iq3xxs`): `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` `IQ3_XXS` + `ngram-BF16` (`5ad37d0645bfce69cab202c1077fad1243e25bed`) on `ggml-org/llama.cpp` (`e73bdeb3436c60a96ed02f8649078298ee5deea1`)
  - F (`F_fp8_vllm`): `Qwen/Qwen4-35B-A3B-FP8` (`96ea0a8503cae69ab63ba4710bce595e50d2998e`) on `vllm/vllm-openai:qwen4` (throughput control)
  - DFlash2 draft model: `RadixArk/Qwen4-35B-A3B-Dflash2` (`162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`)
- **Pre-registration:** `PLAN.md` and `harness/` were SHA-256 stamped into `notes/plan.sha256` before any GPU measurement.

## Caveats

- **SGLang's `lmsysorg/sglang:qwen4` image defaults to `kv_cache_dtype='fp4_e4m3_block16'` across BF16, FP8, and NVFP4.** Because that default was held uniform across Arms A, B, and C, quality comparisons remain internally valid on SGLang, though pure BF16 KV cache on H100/B200 could behave slightly differently.
- **`AIME 2024+2025` and `LiveCodeBench v6` predate or overlap Qwen4's training cutoff.** Absolute scores should not be treated as unseen-test generalization; only paired cross-format deltas on the shared base model are diagnostic.
- **vLLM (`F_fp8_vllm`) was scoped up to `C=32` (`mtp` and `none`), not `C=64`.** At `C=32`, vLLM + MTP reached 1,932.58 tok/s; higher-concurrency crossover on vLLM remains untested here.
- **One Blackwell architecture (`SM120`).** NVFP4 native tensor-core speedups require Blackwell or newer; on Hopper, FP8 remains the primary quantization format.

## Deviations from the plan

1. **AIME 24+25 run count (`k=2` instead of `k=4`).** `harness/run_arm.sh` executed 2 passes per AIME problem (120 rollouts/arm, 3,440 total rollouts across the 5 evaluated arms).
2. **`A_bf16` PLE offload backend (`--ple-offload-backend pinned`).** `file` offload failed to start without HMM support in the VM kernel; switching to `--ple-offload-backend pinned` booted cleanly on 218 GB host RAM.
3. **`DFlash2` draft KV cache dtype (`--speculative-draft-kv-cache-dtype bf16`).** Required by `lmsysorg/sglang:qwen4` for DFlash2 speculative decoding on `B_fp8` and `C_nvfp4` (`fp4_e4m3_block16` draft KV is unsupported).
4. **Throughput sweep thinking suppression (`reasoning_effort="off"` in `harness/bench_serve.py`).** `llama-server`'s Qwen4 Jinja chat template requires explicit `reasoning_effort="off"` alongside `--reasoning-format deepseek` so `bench_serve.py` puts all 1,024 generated tokens into `content` rather than `reasoning_content`; `D_gguf_udq4` was rerun cleanly after adding this field.
