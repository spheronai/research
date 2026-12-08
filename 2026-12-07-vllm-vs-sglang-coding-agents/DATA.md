# Data for study 6: vLLM 0.34.0 vs. SGLang 1.0.0 on real coding agents

Every CSV in `results/` and chart in `charts/` is produced by `harness/analyze.py` and `harness/make_charts.py` from the 83 completed benchmark runs (`56` AgentX runs, `6` synthetic random controls, `21` AgentPerf-Local single-user runs; `0` failed runs) collected on `1x NVIDIA H200 SXM5 (141 GB)` on December 7, 2026.

## Arms

| Arm | Model | Engine & key flags | KV tier / HBM cap | Scope |
|---|---|---|---|---|
| `A1` | `Qwen3-Coder-30B-A3B-Instruct-FP8` | `vLLM 0.34.0`, `--block-size 64`, `BF16` KV | GPU-only (`mem=0.90`) | AgentX `C=4,16,32,48`, Synthetic `C=1,16,32`, AgentPerf Solo (3 reps) |
| `A2` | `Qwen3-Coder-30B-A3B-Instruct-FP8` | `vLLM 0.34.0`, `--block-size 16`, `BF16` KV | GPU-only (`mem=0.90`) | AgentX `C=4,16,32,48`, AgentPerf Solo (3 reps) |
| `A4` | `Qwen3-Coder-30B-A3B-Instruct-FP8` | `SGLang 1.0.0`, RadixAttention, `BF16` KV | GPU-only (`mem=0.90`) | AgentX `C=4,16,32,48`, Synthetic `C=1,16,32`, AgentPerf Solo (3 reps) |
| `A1_45`, `A4_45` | `Qwen3-Coder-30B-A3B-Instruct-FP8` | `vLLM 0.34.0` (`bs=64`) / `SGLang 1.0.0` | GPU-only (`mem=0.45`, ~350k KV tok) | AgentX `C=16,32` eviction baseline |
| `A3_45`, `A5_45` | `Qwen3-Coder-30B-A3B-Instruct-FP8` | `vLLM OffloadingConnector` / `SGLang HiCache` | CPU RAM `96 GiB` (`mem=0.45`) | AgentX `C=16,32` host-RAM offload rescue |
| `A1_nocache`, `A4_nocache` | `Qwen3-Coder-30B-A3B-Instruct-FP8` | `vLLM 0.34.0` (`--no-enable-prefix-caching`) / `SGLang 1.0.0` (`--disable-radix-cache`) | No prefix cache (`mem=0.90`) | AgentX `C=16,32` silent cache-killer ablation |
| `B1`, `B2` | `thinkingmachines/Inkling-2-Mini` | `vLLM` (no-spec vs. `DSpark k=7`), `BF16` KV | GPU-only (`mem=0.88`) | AgentX `C=4,16,32,48`, AgentPerf Solo (3 reps) |
| `B3`, `B4` | `thinkingmachines/Inkling-2-Mini` | `SGLang` (`inkling-2-mini`, no-spec vs. `DSpark k=7`), `BF16` KV | GPU-only (`mem=0.88`) | AgentX `C=4,16,32,48`, AgentPerf Solo (3 reps) |

## results/agentx_all_runs.csv

One row per completed AgentX run across all groups (`56` rows). Subset views are also provided as `agentx_group_a.csv` (`19` rows), `agentx_cpu_offload.csv` (`12` rows), `agentx_cache_killer.csv` (`4` rows), and `agentx_group_b.csv` (`21` rows).

| Column | Meaning |
|---|---|
| `group`, `arm`, `label`, `model`, `engine` | Experiment group (`A`, `A_offload`, `A_nocache`, `B`), arm ID, human-readable label, model name, and engine (`vllm` or `sglang`) |
| `mem_frac`, `block_size`, `kv_tier`, `spec_decode` | HBM allocation fraction, KV block size (`1` for SGLang token-level radix), KV tier (`GPU-only`, `CPU-96GiB`, `No-Cache`), and speculative decoding mode (`none` or `dspark_k7`) |
| `concurrency`, `repeat` | Concurrent Claude Code session lanes (`4`, `16`, `32`, `48`) and repeat index (`1` or `2`; seed `42` or `43`) |
| `request_count`, `error_count` | Completed turns and failed requests during the 180-second profiling window |
| `ttft_avg_ms`, `ttft_p50_ms`, `ttft_p90_ms`, `ttft_p99_ms` | Time to first token statistics in milliseconds |
| `itl_p50_ms`, `itl_p90_ms` | Inter-token latency p50 and p90 in milliseconds |
| `user_tok_s_avg`, `user_tok_s_p50`, `user_tok_s_p10`, `e2e_user_tok_s_avg` | Per-user decode throughput (`output_token_throughput_per_user`) and end-to-end throughput per user |
| `gpu_out_tok_s` | Aggregate GPU output tokens per second across all concurrent lanes |
| `goodput_req_s`, `good_req_frac` | Requests per second and fraction meeting both interactive SLOs (`TTFT <= 2,000 ms` and `user decode >= 30 tok/s`) |
| `theo_prefix_hit_pct`, `steady_cache_hit_pct` | Theoretical dataset prefix overlap vs. realized steady-state KV cache hit rate (percent) |
| `eff_concurrency` | Effective mean active GPU concurrency accounting for real agent tool-execution think times |
| `avg_gpu_power_w`, `j_per_out_tok`, `mj_per_total_tok` | Mean GPU board power draw (W) from 1 Hz `nvidia-smi` telemetry, Joules per output token, and millijoules per total (input + output) token |
| `srv_prompt_tokens`, `srv_cached_tokens`, `srv_cache_hit_pct_incl_warmup` | Prometheus `/metrics` delta prompt tokens, cached prefix tokens, and raw hit percentage (includes warmup turns) |
| `dma_g2c_gb`, `dma_c2g_gb`, `dma_g2c_gbps`, `dma_c2g_gbps` | vLLM `OffloadingConnector` PCIe host-RAM DMA volume (GB) and realized transfer bandwidth (GB/s) |
| `hicache_backup_gb` | SGLang `HiCache` host-RAM KV backup volume (GB) |
| `spec_accept_len`, `spec_accept_rate` | Server-reported speculative decoding acceptance length and rate (engine-specific conventions; see `REPORT.md`) |

## results/synthetic_random_control.csv

Zero-overlap synthetic control runs (`4,096` random input tokens, `256` output tokens) for `Qwen3-Coder-30B-A3B-Instruct-FP8` on `vLLM 0.34.0` (`A1`) vs. `SGLang 1.0.0` (`A4`) at `C = 1, 16, 32` (`6` rows). Columns: `arm`, `label`, `engine`, `concurrency`, `request_count`, `ttft_p50_ms`, `ttft_p90_ms`, `user_tok_s_p50`, `user_tok_s_avg`, `gpu_out_tok_s`, `avg_gpu_power_w`.

## results/agentperf_single_user.csv

Single-user sequential coding-agent trajectory runs via `agentperf-local==0.4.0` (`168` turns, `30,883` exact output tokens per run, `3` repeats per arm = `21` rows across `A1`, `A2`, `A4`, `B1`, `B2`, `B3`, `B4`). Repeat `1` is tagged `cold_warmup`; repeats `2` and `3` are `warm`. Columns: `group`, `arm`, `label`, `model`, `engine`, `spec_decode`, `repeat`, `phase`, `turns_ok`, `failed_turns`, `output_tokens`, `prompt_tokens`, `cached_prompt_tokens`, `cache_hit_pct`, `wall_s`, `e2e_tok_s`, `decode_tok_s`, `ttft_p50_ms`, `ttft_p90_ms`.

## results/statistical_comparisons.csv

Fifteen pre-specified pairwise non-parametric bootstrap contrasts (`B = 4,000` resamples, `seed = 42`) computed strictly over post-warmup profiling turns (`output_token_throughput_per_user is not None`).

| Column | Meaning |
|---|---|
| `comparison`, `arm_a`, `arm_b`, `concurrency` | Contrast label, baseline arm `A`, candidate arm `B`, and concurrency level |
| `n_a`, `n_b` | Number of valid post-warmup profiling turns pooled across repeats for `A` and `B` |
| `ttft_p50_a_ms`, `ttft_p50_b_ms`, `ttft_delta_ms`, `ttft_ci_lo_ms`, `ttft_ci_hi_ms`, `ttft_p` | Pooled median TTFT (ms), difference (`B - A`), 95% bootstrap percentile CI, and two-sided bootstrap p-value |
| `user_p50_a_tps`, `user_p50_b_tps`, `user_delta_tps`, `user_ci_lo_tps`, `user_ci_hi_tps`, `user_p` | Pooled median per-user decode throughput (`tok/s/user`), difference (`B - A`), 95% bootstrap percentile CI, and two-sided bootstrap p-value |
