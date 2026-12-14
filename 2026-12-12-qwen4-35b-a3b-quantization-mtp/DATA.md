# Data for study 7: Qwen4-35B-A3B quantization and speculative decoding crossover

Every CSV in `results/` and chart in `charts/` is built directly from `raw/` by `harness/analyze.py`. Rebuild locally from this study folder with:

```bash
uv run --with matplotlib python harness/analyze.py
```

## Arms

| Arm | Label | Checkpoint & commit | Engine & container/ref | Scope |
|---|---|---|---|---|
| `A_bf16` | BF16 (SGLang) | `Qwen/Qwen4-35B-A3B` (`c93e56b88723`) | `lmsysorg/sglang:qwen4` | 3 evals (688 rollouts) + bench (`none`, `mtp` at `C=1,4,16,32`) |
| `B_fp8` | FP8 (SGLang) | `Qwen/Qwen4-35B-A3B-FP8` (`96ea0a8503ca`) | `lmsysorg/sglang:qwen4` | 3 evals (688 rollouts) + full bench (`none`, `mtp`, `dflash2` at `C=1..64`) |
| `C_nvfp4` | NVFP4 (SGLang) | `RadixArk/Qwen4-35B-A3B-NVFP4` (`b5e5f103d041`) | `lmsysorg/sglang:qwen4` | 3 evals (688 rollouts) + full bench (`none`, `mtp`, `dflash2` at `C=1..64`) |
| `D_gguf_udq4` | UD-Q4_K_XL (`llama.cpp`) | `unsloth/Qwen4-35B-A3B-GGUF` (`3260a77d6f04`) | `ggml-org/llama.cpp` (`e73bdeb3436c`) | 3 evals (688 rollouts) + bench (`none`, `mtp` at `C=1,2,4,8,16,32`) |
| `E_gguf_gsq_iq3xxs` | GSQ-RCO IQ3_XXS (`llama.cpp`) | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`5ad37d0645bf`) | `ggml-org/llama.cpp` (`e73bdeb3436c`) | 3 evals (688 rollouts) + bench (`none`, `mtp` at `C=1,4,16,32`) |
| `F_fp8_vllm` | FP8 (vLLM) | `Qwen/Qwen4-35B-A3B-FP8` (`96ea0a8503ca`) | `vllm/vllm-openai:qwen4` | Throughput control (`none`, `mtp` at `C=1,4,16,32`) |

DFlash2 draft model used in Arms B and C: `RadixArk/Qwen4-35B-A3B-Dflash2` (`162f0a55c9d0`).

## results/rollouts.csv

One row per scored rollout (`3,440` rows across 5 evaluated arms x 688 rollouts each).

| Column | Meaning |
|---|---|
| `arm`, `label` | Arm identifier and display label |
| `benchmark` | `aime60` (60 problems, `k=2`, max 32,768 tokens), `lcb_v6` (175 problems, `k=1`, max 24,576 tokens), `mmlu_pro_hard` (393 consensus-hard Study 1 failures, `k=1`, max 16,384 tokens) |
| `sub`, `level` | Benchmark sub-split (`aime2024`, `aime2025`, platform, or category) and difficulty metadata |
| `problem_id`, `run_idx` | Problem identifier and rollout seed index |
| `correct` | `1` if graded answer passed all assertions / test cases, `0` otherwise |
| `finish_reason` | Server completion reason (`stop` or `length`) |
| `truncated`, `loop_detected`, `loop_or_trunc` | Binary flags for max-token truncation and 60-char n-gram tail repetition loops |
| `prompt_tokens`, `completion_tokens` | Exact token counts reported by the inference endpoint |
| `reasoning_chars`, `answer_chars`, `latency_s` | Parsed thinking/answer character counts and wall-clock request time (s) |

## results/quality.csv

One row per evaluated `(arm, benchmark)` pair (`15` rows): `problems`, `rollouts`, `accuracy_pct`, `pass_at_k_pct`, `loop_pct`, `truncation_pct`, `loop_or_trunc_pct`, `mean_completion_tokens`, and `median_completion_tokens`.

## results/paired_vs_bf16.csv

Pre-registered paired bootstrap comparisons (`12` rows, 10,000 resamples over shared problems, seed 0) of quantized arms `B_fp8`, `C_nvfp4`, `D_gguf_udq4`, and `E_gguf_gsq_iq3xxs` against `A_bf16`: `acc_delta_pts`, `acc_ci95_lo`, `acc_ci95_hi`, `verdict` (`no_measurable_loss`, `loss`, or `inconclusive` at the `-5.0` pt margin), `loop_or_trunc_delta_pts` with 95% CI, and `token_ratio` with 95% CI.

## results/throughput_runs.csv and results/throughput_summary.csv

`throughput_runs.csv` holds `156` individual streaming runs (2 repeats per concurrency level); `throughput_summary.csv` aggregates medians across repeats (`78` rows) with `output_tok_s`, min/max bounds, `ttft_p50_ms`, `ttft_p95_ms`, `tpot_p50_ms`, `itl_p50_ms`, `active_watts`, `joules_per_tok` (integrated strictly over UTC-aligned active GPU windows where `utilization.gpu > 5%`), and `meets_sla` (`tpot_p50_ms <= 50` and `ttft_p95_ms <= 2000`).

## results/speculative_crossover.csv

`46` paired concurrency comparisons (`spec_mode` in `mtp`, `dflash2` vs same-arm `none`) reporting `none_tok_s`, `spec_tok_s`, `speedup_ratio`, `none_tpot_ms`, `spec_tpot_ms`, `tpot_speedup_ratio`, and `net_positive`.
