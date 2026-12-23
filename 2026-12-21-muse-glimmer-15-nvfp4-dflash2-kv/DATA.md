# Study 10 Data Dictionary (Public Price-Free Copy)

All summary tables in `results/` are price-free and derived deterministically from the measurement logs.

## Files

| File | Rows | Description |
|---|---:|---|
| `results/quality.csv` | 9 | Per-arm accuracy, pass@2, finished-only accuracy, loop/truncation rates, and mean/median completion tokens across `aime60`, `lcb_v6`, and `mmlu_pro_hard`. |
| `results/paired_thinking.csv` | 6 | Paired bootstrap comparisons (10,000 resamples, seed 42) of `B_nvfp4` and `D_gguf_q4k` vs `A_bf16` for accuracy delta, loop+truncation delta, and completion token ratio. |
| `results/rollouts.csv` | 2,064 | Item-level grading table (no prompt/response text): `arm`, `benchmark`, `problem_id`, `run_idx`, `correct`, `truncated`, `loop_detected`, `completion_tokens`, `latency_s`. |
| `results/capacity.csv` | 2 | Full-layer KV token pool capacity and max concurrent 128K slots parsed from SGLang startup logs (`B_nvfp4` BF16 KV vs `C_nvfp4_kv4` NVFP4 KV). |
| `results/longctx_accuracy.csv` | 12 | Task- and bucket-level retrieval scores for `B_nvfp4` across RULER-32K (n=100), RULER-128K (n=100), and OpenAI MRCR 8-needle (n=40). |
| `results/longctx_bench.csv` | 9 | 32K (C=1, 4, 8; 2 repeats) and 128K (C=1, 2, 4; 1 repeat) streaming prefill/decode throughput, TTFT/TPOT, and preemption counts for `B_nvfp4`. |
| `results/throughput_runs.csv` | 68 | Per-repeat steady-state serving runs (512 in / 1,024 out) with active-window GPU power (`nvidia-smi` 1 s sampling) and joules per output token. |
| `results/throughput_summary.csv` | 34 | Price-free median across repeats per `(arm, spec_mode, concurrency)`, spread, per-user tok/s, active watts, joules per output token, and SLA flag (`TPOT p50 <= 50 ms` and `TTFT p95 <= 2.0 s`). |
| `results/dflash_crossover.csv` | 17 | Paired `dflash / none` output-throughput speedup ratios across concurrency for `A_bf16`, `B_nvfp4`, and `D_gguf_q4k`. |
| `results/gpu_time_per_solve.csv` | 9 | Per-arm SLA-knee GPU-seconds per solved problem (`tokens_per_solved / sla_tok_s`) across all three thinking benchmarks. |

## Charts

- `charts/fig1_accuracy_vs_gpu_sec.{png,svg}`: AIME 24+25 (k=2) and LiveCodeBench v6 accuracy vs GPU-seconds per solved problem at each arm's SLA knee.
- `charts/fig2_dflash2_crossover.{png,svg}`: DFlash-2 speedup ratio (`tok/s dflash / none`) across concurrency for `BF16` (SGLang), `NVFP4` (SGLang), and `INT4-Q4_K` (`llama.cpp`).
- `charts/fig3_hybrid_kv_retrieval.{png,svg}`: Long-context retrieval accuracy for `B_nvfp4` (`BF16 KV`, 1.55M pool / 11x 128K slots) alongside the documented `C_nvfp4_kv4` warmup failure (`3.10M pool / 23x 128K slots; SWAKVPool AttributeError`).

## Pre-registered decision rules

- `measurable_loss`: 95% paired bootstrap CI upper bound < 0.0 pp.
- `no_measurable_loss`: 95% paired bootstrap CI lower bound > -5.0 pp (and upper bound >= 0.0 pp).
- `inconclusive`: all remaining intervals (e.g., `D_gguf_q4k` LiveCodeBench v6 at -2.29 pp, 95% CI [-6.29, +1.71]).

## Provenance

- Original pre-registration hashes: `notes/plan.sha256`
- Post-smoke-test channel-parser amendment hashes: `notes/plan.amended.sha256`
