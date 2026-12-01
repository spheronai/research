# Data for study 4: Qwen3.8-27B quantization with thinking mode ON

Every CSV in `results/` and chart in `charts/` is produced by `harness/analyze.py` from the raw study outputs (full thinking traces are published in the [Hugging Face dataset](https://huggingface.co/datasets/spheron/qwen38-27b-thinking-quantization)).

## Arms

| Arm | Label | Checkpoint (commit) | KV cache | GPU mem util | Scope |
|---|---|---|---|---|---|
| A | BF16 | `Qwen/Qwen3.8-27B` (`37561816e66b`) | BF16 | 0.90 | Full (all 3 evals + 11-level dense bench) |
| B | FP8 | `Qwen/Qwen3.8-27B-FP8` (`c3a462cc3d38`) | BF16 | 0.90 | Full |
| C | NVFP4 | `unsloth/Qwen3.8-27B-NVFP4` (`f0b7c9e722f5`) | BF16 (forced) | 0.85 | Full |
| D | INT4-AWQ | `cyankiwi/Qwen3.8-27B-AWQ-INT4` (`e3a700906e6a`) | BF16 | 0.90 | Full |
| F | NVFP4 as shipped (FP8 KV) | same as C | `auto` (FP8 KV) | 0.85 | KV check (AIME-60 + MATH-500) |

## results/rollouts.csv

One row per scored rollout (4,672 rows across 5 arms and 3 benchmarks).

| Column | Meaning |
|---|---|
| `arm`, `format` | Arm identifier (`A`, `B`, `C`, `D`, `F`) and human label |
| `benchmark` | `aime60` (60 AIME 2024+2025 problems, `k=2`, max 32,768 tokens), `math500` (500 problems, `k=1`, max 16,384 tokens), `mmlu_pro_hard` (393 consensus-hard MMLU-Pro questions where all 4 Study 1 arms failed with thinking off, `k=1`, max 16,384 tokens) |
| `sub`, `level` | Subject / year subset (`aime2024`, `aime2025`, MATH subject, MMLU-Pro category) and MATH difficulty level |
| `problem_id`, `run_idx` | Problem identifier and run index (used as per-rollout sampling seed) |
| `correct` | `1` if final answer matched ground truth, `0` otherwise |
| `finish_reason` | vLLM finish reason (`stop` or `length`) |
| `truncated` | `1` when `finish_reason == "length"` |
| `loop_detected` | `1` when the deterministic tail n-gram / line repetition detector fired |
| `loop_or_trunc` | `1` when either `loop_detected` or `truncated` is `1` |
| `prompt_tokens`, `completion_tokens` | Exact token counts reported by vLLM |
| `reasoning_chars`, `answer_chars` | Character lengths of parsed reasoning (`--reasoning-parser qwen3`) and final answer text |
| `latency_s` | Wall-clock request duration in seconds |

## results/quality.csv

One row per arm and benchmark: `n_problems`, `n_rollouts`, `accuracy`, `pass_at_k`, `loop_rate`, `trunc_rate`, `loop_or_trunc_rate`, `mean_completion_tokens`, `median_completion_tokens`, `median_tokens_correct`, and `median_tokens_wrong`.

## results/paired_vs_bf16.csv

Pre-registered paired per-problem bootstrap comparisons (10,000 resamples over problems, seed 0) of each quantized arm vs BF16 (`vs_arm = A`), plus Arm F vs Arm C (`vs_arm = C`) to isolate the FP8 KV cache effect. Includes 95% confidence intervals for accuracy delta (`acc_delta_pts`), pre-registered verdict (`loss`, `no measurable loss`, `inconclusive`), loop-or-truncation delta (`loop_or_trunc_delta_pts`), mean token delta (`tokens_delta`), total token ratio (`tokens_ratio`), and token ratio conditioned on problems solved by both arms (`tokens_ratio_both_correct`).

## results/throughput_runs.csv and results/throughput_summary.csv

Dense 11-level concurrency sweep (`1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 128`), `vllm bench serve`, random prompts (`512` input / `2,048` output tokens, `--ignore-eos`, prefix caching off, 2 repeats per level; Arm A `c=128` has 1 repeat due to hardware ECC fault on repeat 2).

Energy (`active_gpu_power_w`, `active_joules_per_output_token`) is computed strictly over active GPU samples (`utilization.gpu > 5%`) multiplied by `vllm bench serve`'s measured `duration`, eliminating Python client startup overhead.

## results/regressions.csv

Every problem-arm pair where BF16 achieved higher accuracy or lower loop/truncation rate than a quantized arm (129 rows).

## harness/mmlu_pro_hard393_ids.json

The 393 integer `question_id` values from `TIGER-Lab/MMLU-Pro` (test split) where all four Study 1 arms (BF16, FP8, NVFP4, INT4-AWQ) failed with thinking off. `harness/setup.sh` rebuilds `mmlu_pro_hard393.jsonl` directly from `TIGER-Lab/MMLU-Pro`.
