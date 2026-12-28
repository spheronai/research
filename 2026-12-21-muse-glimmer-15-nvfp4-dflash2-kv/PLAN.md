> **Public copy notice:** This pre-registered plan has been scrubbed of hourly pricing, budget caps, internal provider/region labels, team IDs, and local filesystem paths. Original pre-registration hashes are preserved in `notes/plan.sha256` and the smoke-test channel-parser amendment in `notes/plan.amended.sha256`.

# Study 10 plan: Does Meta's QAD NVFP4 and DFlash-2 hold coding and 128K retrieval on Muse Glimmer 1.5 30B? BF16 vs NVFP4 vs GGUF on one GPU

Status: **frozen on 21 Dec 2026 before any GPU measurement** (SHA-256 hashes of this plan and the entire `harness/` directory are recorded in `notes/plan.sha256`).

## Question

On one NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM, 218 GB host RAM) running Meta Superintelligence Labs' newly released **Muse-Glimmer-1.5-30B** (29.6B dense, 3:1 sliding-window-2048 / global attention, 1M+ context, Dec 2026 release) with thinking mode ON (`reasoning_effort="high"`):

1. Does Meta's Quantization-Aware Distilled (**QAD**) **NVFP4** checkpoint (`Muse-Glimmer-1.5-30B-NVFP4`) and **INT4-Q4_K GGUF** (`Muse-Glimmer-1.5-30B-GGUF`) match **BF16** (`Muse-Glimmer-1.5-30B`) on competitive math (`AIME 24+25`), competitive coding (`LiveCodeBench v6`), and consensus-hard reasoning (`MMLU-Pro Hard-393`), or trigger more repetition loops / token bloat?
2. Does Meta's **hybrid NVFP4 global / BF16 local SWA KV cache** (`--kv-cache-dtype nvfp4`, using block-16 NVFP4 without a global tensor scale on the 13 global layers while keeping 39 local SWA-2048 layers in BF16) hold 32K/128K retrieval accuracy (`RULER-32K`, `RULER-128K`, `OpenAI MRCR 8-needle`) and 32K reasoning accuracy against `BF16 KV`, and how many 128K concurrent slots does it buy?
3. At what concurrency (`C = 1..64`) does Meta's bundled 5-layer QAT **DFlash-2** drafter (`-assistant`, block size 16) stop paying across **SGLang** (`NVFP4`, `BF16`) and **llama.cpp** (`INT4-Q4_K`), and what is each arm's SLA throughput (`TPOT p50 <= 50 ms`, `TTFT p95 <= 2,000 ms`), active GPU energy (`J/tok`), `$/M` output tokens, and effective `$/1k solved problems`?

### Why it is open

- `meta-models/Muse-Glimmer-1.5-30B` shipped on 18 Dec 2026 (surpassing 950k+ GGUF downloads within days) with official SGLang (`PR #59492`, `lmsysorg/sglang:dev-cu13-muse-glimmer-15`) and `llama.cpp` (`PR #35153`) support merged within 48 hours, plus vLLM (`PR #75696`) merged 21 Dec 2026.
- **Claim 1 (QAD 4-bit quality & trace efficiency):** Meta's model card states that QAD `NVFP4` shows a `1.3%` average accuracy loss vs BF16 (`2.0%` for `INT4`) and produces shorter reasoning traces without increasing model size. No independent study has tested BF16, QAD NVFP4, and GGUF `Q4_K` paired on the **same GPU** with paired bootstrap confidence intervals, loop/truncation rates, and cost per solved problem.
- **Claim 2 (Hybrid NVFP4 global / BF16 SWA KV cache):** After Study 8 showed standard `nvfp4` KV cache caused `-6.7` pts loss on Qwen3.8-27B MRCR and `-8.0` pts on Qwen3-14B RULER-128K, Meta engineered a hybrid KV scheme keeping all 39 SWA-2048 layers in BF16 and quantizing only the 13 global layers with scale-free `1x16` NVFP4. Whether that hybrid design eliminates 128K retrieval collapse has not been independently measured.
- **Claim 3 (DFlash-2 concurrency crossover on a 30B dense model):** Study 7 showed DFlash-2 on sparse MoE `Qwen4-35B-A3B` flipped below `1.00x` by `C=4`. Whether Meta's co-trained 2.8B 5-layer QAT DFlash-2 drafter on a **29.6B dense** target scales further under concurrency or hits the same compute-bound crossover on SGLang and `llama.cpp` is unmeasured.

### What would change a reader's decision

- If QAD `NVFP4` holds within `-5.0` pts of `BF16` across AIME, LiveCodeBench, and MMLU-Pro Hard-393 while cutting cost per solved problem `2x+`, NVFP4 becomes the unambiguous single-GPU production default over both BF16 and GGUF `Q4_K`.
- If Meta's hybrid `NVFP4` global KV cache holds 32K/128K retrieval and reasoning within `-5.0` pts of `BF16 KV` while expanding 128K slot capacity, hybrid SWA-BF16 / global-NVFP4 solves Study 8's NVFP4-KV degradation trap.
- Measuring the exact DFlash-2 crossover across `C = 1..64` gives operators the precise concurrency threshold where `-assistant` drafting helps vs hurts.

## Pre-registered criteria (fixed before any measurement)

For each quantized or quantized-KV arm minus its paired reference arm (`B_nvfp4` vs `A_bf16`, `D_gguf_q4k` vs `A_bf16`, and `C_nvfp4_kv4` vs `B_nvfp4`), compute the paired per-problem difference (averaging `k=2` runs per problem on AIME-60 first), with 95% paired bootstrap confidence intervals over problems (`10,000` resamples, seed `0`):

| Outcome | Rule |
|---|---|
| **No measurable loss** | Lower bound of the 95% paired CI is above `-5.0` percentage points on AIME-60, LiveCodeBench v6, MMLU-Pro Hard-393, RULER-32K, RULER-128K, and MRCR 8-needle |
| **Measurable loss** | Upper bound of the 95% paired CI is below `0.0` percentage points |
| **Inconclusive** | Anything else (reported plainly as inconclusive, never as a win or a loss) |

Pre-registered secondary outcomes (with 95% paired bootstrap CIs vs reference):
1. **Loop / truncation rate:** fraction of rollouts ending with `finish_reason == "length"` or triggering the deterministic 60-char n-gram / 25-char line tail repetition detector from Studies 4 & 7.
2. **Thinking-token ratio:** paired ratio and mean/median difference in completion tokens per rollout.
3. **DFlash-2 concurrency crossover:** per-arm ratio `tok/s(dflash) / tok/s(none)` and median TPOT across `C = 1, 2, 4, 8, 16, 32, 64` (recording the last concurrency where `ratio > 1.05` and the first concurrency where DFlash drops below `1.00x`).
4. **Effective cost at SLA and per solved problem:** derived from hourly GPU rate (`[redacted]`) and measured throughput at the Study 1/4/7/8 SLA target (`TPOT p50 <= 50 ms` and `TTFT p95 <= 2,000 ms`) and unconstrained peak throughput, plus active-window NVML energy (`J / output token` and `J / 1k prompt tokens`).

## Arms

| Arm | Checkpoint & Revision | Format / KV Cache | Engine | Scope |
|---|---|---|---|---|
| `A_bf16` | `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`) | BF16 weights (59.6 GB), BF16 KV | `lmsysorg/sglang:dev-cu13-muse-glimmer-15` (`sha256:b3bf08e7...`) | Full thinking evals (`AIME-60 k=2`, `LCB v6`, `MMLU-Pro Hard-393`) + serving sweep (`none`, plus `DFlash-2` with `Muse-Glimmer-1.5-30B-assistant` `f8417c127ef82fd30337acd210ea2a89c9f9f65c` at `C=1,4,16,32`) |
| `B_nvfp4` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`10be8b0abc62ea899ac715f7d9ad29517b203604`) | QAD ModelOpt NVFP4 (17.4 GB), BF16 KV | `lmsysorg/sglang:dev-cu13-muse-glimmer-15` | Full thinking evals + frozen 240-item long-context evals (`RULER-32K`, `RULER-128K`, `MRCR`) + full sweep (`none` & `DFlash-2` with `Muse-Glimmer-1.5-30B-NVFP4-assistant` `29586efd3008f8df8f0c6fd573ec283e3cd85e43` at `C=1,2,4,8,16,32,64`) + 32K/128K bench |
| `C_nvfp4_kv4` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`10be8b0abc62ea899ac715f7d9ad29517b203604`) | QAD NVFP4, hybrid NVFP4 global / BF16 SWA KV (`--kv-cache-dtype nvfp4`) | `lmsysorg/sglang:dev-cu13-muse-glimmer-15` | `AIME-60 k=2` + `LCB v6` + frozen 240-item long-context evals + 32K/128K bench + 128K capacity log |
| `D_gguf_q4k` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`916bf4e6737f6e99751310a7d4c569f21da516aa`, `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) | QAD INT4-Q4_K GGUF (15.69 GB + 1.88 GB), F16 KV | `ggml-org/llama.cpp` (`d0a75b311e636c2aee571ba7ef0b555a60370523`) | Full thinking evals (`AIME-60 k=2`, `LCB v6`, `MMLU-Pro Hard-393`) + sweep (`none` & `DFlash-2` at `C=1,2,4,8,16,32`) |

## Fixed setup

- **GPU:** 1x NVIDIA RTX PRO 6000 Blackwell PCIe (96 GB VRAM, 24 vCPU, 218 GB host RAM, 512 GB disk), provider `[redacted]`, region `[redacted]` (offer `[redacted]::gpu-rtx6000-a::1gpu-24vcpu-218gb`, 23 units available) or `[redacted]` (`[redacted]::gpu-rtx6000-a::1gpu-24vcpu-218gb`, 11 units available), `DEDICATED`, **[redacted]**, OS `Ubuntu 24.04 (CUDA 13)` (verified via Spheron MCP `find_gpu_offers` on 21 Dec 2026).
- **Deployment mode:** Spheron MCP `deploy_gpu` with `sandbox: true` (Agent GPU Sandbox), SSH-only restricted inbound firewall (`TCP 22`), auto-terminate timer set to **14.0 hours (`[redacted]` max)** at deploy time (below the `[redacted]` hard cap).
- **Server binding:** All inference servers bind strictly to `127.0.0.1:8000` with prefix caching disabled (`--disable-radix-cache` on SGLang, `--no-cache-prompt` on `llama-server`) so every benchmark and paired eval measures true compute/KV behavior.
- **Sampling (Muse Glimmer 1.5 official recommendation):**
  - Thinking evals (`AIME-60`, `LCB v6`, `MMLU-Pro Hard-393`): `temperature=1.0`, `top_p=0.95`, `top_k=64`, `presence_penalty=0.0`, `reasoning_effort="high"`, deterministic per-run `seed` (`0` for single-pass evals, `0..1` for AIME `k=2`).
  - Long-context retrieval evals (`RULER-32K`, `RULER-128K`, `MRCR 8-needle`): `temperature=0.0`, `seed=0`, `reasoning_effort="low"` (consistent with Study 8 deterministic retrieval).
  - Serving sweeps (`bench_serve.py` and `bench_longctx.py`): `temperature=0.0`, `ignore_eos=True`, `reasoning_effort="low"`.

## Measurements

### 1. Thinking-mode reasoning & coding (`harness/eval_thinking.py`)

| Benchmark | Source & Commit | Items | Passes | Rollouts/arm | Max tokens | Grader |
|---|---|---|---|---|---|---|
| **AIME 2024 + 2025** | `HuggingFaceH4/aime_2024` (`2fe88a2f`) + `MathArena/aime_2025` (`c94da77e`) | 60 | 2 (seeds 0..1) | 120 | 32,768 | Exact integer / `math_verify` |
| **LiveCodeBench v6** | `livecodebench/code_generation_lite` `test6.jsonl` (`0fe84c39`) | 175 | 1 (seed 0) | 175 | 24,576 | Isolated Python subprocess over all public + private test cases |
| **MMLU-Pro Hard-393** | `harness/mmlu_pro_hard393.jsonl` (from Studies 4 & 7) | 393 | 1 (seed 0) | 393 | 16,384 | Exact option letter match |

### 2. Frozen long-context retrieval suite (`harness/build_datasets.py` + `harness/eval_longctx.py`)

Pre-tokenized with `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`10be8b0a`) to `31,744` (32K) and `126,976` (128K) prompt tokens (`max_model_len=131072`):
- **RULER-32K** (100 items: `niah_multikey_3`, `niah_multivalue`, `ruler_vt`, `ruler_qa_hotpot`, 25 each)
- **RULER-128K** (100 items: same 4 tasks, 25 each)
- **OpenAI MRCR 8-needle 64K-124K** (40 items from `openai/mrcr` `f4c69fae`)

### 3. Concurrency, DFlash-2 crossover, long-context throughput & active energy (`harness/bench_serve.py` + `harness/bench_longctx.py`)

- **Dense/DFlash-2 sweep (`bench_serve.py`):** `512` input / `1,024` output tokens (`ignore_eos=True`), `C = 1, 2, 4, 8, 16, 32, 64` (2 repeats, `prompts = min(64, max(4, 2 * C))`) on `B_nvfp4` (`none` & `dflash`), `C = 1, 4, 16, 32` on `A_bf16` (`none` & `dflash` if VRAM allows), `C = 1, 2, 4, 8, 16, 32` on `D_gguf_q4k` (`none` & `dflash`). Prometheus `/metrics` scraped before/after every run for speculative acceptance length (`accept_length` / draft tokens).
- **Long-context sweep (`bench_longctx.py`):** `32,768` in / `256` out at `C = 1, 4, 8` and `126,976` in / `128` out at `C = 1, 2, 4` on `B_nvfp4` and `C_nvfp4_kv4` (2 repeats at 32K, 1 at 128K).
- **Power:** 1 s `nvidia-smi` logging (`append` mode), active GPU energy computed over `utilization.gpu > 5` samples multiplied by exact benchmark duration.

## Time, cost, and stop rules

- **Estimated time:** ~7.5 to 9.5 GPU hours (~0.8 h setup/pull/build + ~1.8 h `A_bf16` + ~2.2 h `B_nvfp4` + ~1.3 h `C_nvfp4_kv4` + ~2.0 h `D_gguf_q4k` + ~0.4 h copy-off/slack).
- **Estimated cost:** **~[redacted] to [redacted]** at `[redacted]` (inside the `[redacted]-[redacted]` target and well below the `[redacted]` hard cap).
- **Hard stop:** **[redacted]** (16.6 h). Auto-terminate timer set to **14.0 hours (`[redacted]`)** at deploy time.
- **Pilot & overrun stop rule:** Validate 10-minute smoke test first (verify SGLang + `llama-server` chat format, `reasoning_effort`, DFlash acceptance metrics). Check elapsed spend after `B_nvfp4` + `A_bf16`. If projected total exceeds `[redacted]`, trim in order: (1) cut `MMLU-Pro Hard-393` on `D_gguf_q4k` to first 200 items, (2) drop `A_bf16` `DFlash` sweep at `C=16, 32`. Any server start failure stops the arm, captures full server logs as a result per Method Rule 8, and logs cleanly.
- **Disk hygiene:** 512 GB NVMe; delete each arm's downloaded model weights after its `raw/` outputs are saved and checksum-verified, keeping disk usage under 250 GB.
- **Billing hygiene:** Spheron Testing team (`[redacted]`), zero other running deployments, `terminate_deployment` immediately after `raw/` copy-off, and confirm `list_deployments(status="running") == []`.
