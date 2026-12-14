# Data for study 8: FP8 and NVFP4 KV cache at 32K and 128K context

Every CSV in `results/` and chart in `charts/` is built reproducibly by `harness/analyze.py` from raw outputs. All data here is price-free.

## Arms

| Arm | Model & Commit | Engine | Attention Backend (Runtime) | KV Dtype | Scope |
|---|---|---|---|---|---|
| `Q14-BF16` | `Qwen/Qwen3-14B-FP8` (`9a283b4a5efb`) | vLLM 0.35.0 | FlashInfer (`--attention-backend FLASHINFER`) | `bfloat16` | Full evals (240) + 32K/128K bench |
| `Q14-FP8` | `Qwen/Qwen3-14B-FP8` (`9a283b4a5efb`) | vLLM 0.35.0 | FlashInfer | `fp8` | Full evals (240) + 32K/128K bench |
| `Q14-NVFP4` | `Qwen/Qwen3-14B-FP8` (`9a283b4a5efb`) | vLLM 0.35.0 | FlashInfer | `nvfp4` | Full evals (240) + 32K/128K bench |
| `Q14-SG-BF16` | `Qwen/Qwen3-14B-FP8` (`9a283b4a5efb`) | SGLang 1.0.0 | FlashInfer | `bfloat16` | Full evals (240) + KV capacity |
| `Q14-SG-FP8` | `Qwen/Qwen3-14B-FP8` (`9a283b4a5efb`) | SGLang 1.0.0 | FlashInfer | `fp8_e4m3` | Full evals (240) + KV capacity |
| `G26-BF16` | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`24225d6fc361`) | vLLM 0.35.0 | Triton (`TRITON_ATTN`) | `bfloat16` | Full evals (240) + 32K/128K bench |
| `G26-FP8` | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`24225d6fc361`) | vLLM 0.35.0 | Triton (`TRITON_ATTN`) | `fp8` | Full evals (240) + 32K/128K bench |
| `G26-NVFP4` | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`24225d6fc361`) | vLLM 0.35.0 | FlashInfer (native decode fallback on `head_dim=512`) | `nvfp4` | Full evals (240) + 32K/128K bench |
| `Q27-BF16` | `Qwen/Qwen3.8-27B-FP8` (`c3a462cc3d38`) | vLLM 0.35.0 | GDN + FlashInfer (`--attention-backend FLASHINFER`) | `bfloat16` | Full evals (240) + KV capacity |
| `Q27-FP8` | `Qwen/Qwen3.8-27B-FP8` (`c3a462cc3d38`) | vLLM 0.35.0 | GDN + FlashInfer | `fp8` | Full evals (240) + KV capacity |
| `Q27-NVFP4` | `Qwen/Qwen3.8-27B-FP8` (`c3a462cc3d38`) | vLLM 0.35.0 | GDN + FlashInfer | `nvfp4` | Full evals (240) + KV capacity |

## results/capacity.csv

Single-GPU KV pool metrics extracted from each arm's startup server logs (`11` rows). Columns: `arm`, `model`, `engine`, `kv_dtype`, `status`, `kv_tokens`, `kv_ratio_vs_bf16`, `max_128k_slots` (`floor(kv_tokens / 131072)`), `max_128k_exact` (`kv_tokens / 131072`), `attention_backend`, `load_seconds`.

## results/rollouts.csv

One row per evaluated item across all `11` arms (`2,640` rows total: `240` items per arm).

| Column | Meaning |
|---|---|
| `arm`, `model`, `engine`, `kv_dtype` | Arm identifier and serving configuration |
| `length_bucket` | `32k` (`31,744` target prompt tokens), `128k` (`126,976` target prompt tokens), or `64k_124k` (`openai/mrcr` 8-needle subset) |
| `task` | `niah_multikey_3`, `niah_multivalue`, `ruler_vt`, `ruler_qa_hotpot`, or `mrcr_8needle` |
| `item_id` | Frozen dataset identifier (`<task>_<length>_<idx>`) |
| `correct` | Binary pass (`1` = exact task match or `SequenceMatcher >= 0.70` on MRCR; `0` otherwise) |
| `score` | Continuous score (`0.0` to `1.0`; partial recall/exact match on RULER, `SequenceMatcher` similarity ratio on MRCR) |
| `finish_reason` | API finish reason (`stop` or `length`) |
| `prompt_tokens`, `completion_tokens` | Exact token counts reported by the serving engine |
| `latency_s` | Wall-clock request duration in seconds |

## results/accuracy.csv

Per-arm, per-length, per-task plus `RULER_POOLED` aggregates (`121` rows): `n_items`, `accuracy_pct` (`mean(correct) * 100`), `mean_score_pct` (`mean(score) * 100`), `mean_prompt_tokens`, `mean_latency_s`.

## results/paired_vs_bf16.csv

Pre-registered paired per-item bootstrap contrasts (`28` rows, `10,000` resamples, `seed=0`) comparing each quantized KV arm against its same-model, same-engine BF16 KV baseline across `RULER-32K`, `RULER-128K`, `MRCR-8needle-sim`, and `MRCR-8needle-pass70`, with `delta_pts`, `ci95_lo`, `ci95_hi`, and `verdict` (`No measurable loss`, `Measurable loss`, or `Inconclusive`).

## results/throughput_runs.csv and results/throughput_summary.csv

`throughput_runs.csv` contains all `66` completed long-context serving runs across `Q14-BF16/FP8/NVFP4` and `G26-BF16/FP8/NVFP4`, covering `32k` (`C=1, 4, 8, 16`, 2 repeats) and `128k` (`C=1, 2, 4`, 1 repeat). `throughput_summary.csv` (`42` rows) reports medians across repeats plus `preemptions` (`vllm:num_preemptions_total` delta), active-window GPU power (`utilization.gpu > 5`), `j_per_1k_prompt_tok`, and `j_per_out_tok`.
