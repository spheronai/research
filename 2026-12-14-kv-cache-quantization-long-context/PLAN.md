# Study 8 plan: Does FP8 or NVFP4 KV cache break 128K retrieval? Gemma 4 vs Qwen3 on 1x RTX PRO 6000

> **Public copy.** Lines about price, budget, region, provider, deployment and account were removed from this file before publication. Its SHA-256 therefore no longer matches the `PLAN.md` entry in `notes/plan.sha256`, which covers the unredacted plan.

Status: **frozen on 14 Dec 2026 before any GPU measurement** (SHA-256 hashes of the unredacted plan and the initial `harness/` directory are recorded in `notes/plan.sha256`).

## Question

On one NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM, 218 GB RAM), with model weights held fixed (official/popular FP8 checkpoints) and thinking mode off (`temperature=0`), how much 32K and 128K retrieval accuracy, multi-hop reasoning accuracy, KV token capacity, and long-context serving throughput do **FP8 KV cache** (`fp8`) and **NVFP4 KV cache** (`nvfp4`) gain or lose compared to **BF16 KV cache** (`bfloat16`) across three distinct attention architectures (**Qwen3-14B** dense full attention, **Qwen3.8-27B** hybrid linear+full attention, and **Gemma 4 26B-A4B** 5:1 sliding/global unified-KV MoE)?

### Why it is open

- Production serving guides claim `--kv-cache-dtype fp8` doubles KV cache capacity (~1.9x to 2x) with virtually zero accuracy loss, and 2026 Blackwell announcements claim `--kv-cache-dtype nvfp4` expands KV cache capacity ~3.3x to 3.4x with under 1 point loss on RULER and MRCR.
- Meanwhile, contrarian December 2026 community reports and architecture analyses warn of three unmeasured traps:
  1. **Architecture sensitivity:** Gemma 4 interleaves 5:1 sliding-window and global attention with unified `K=V` global layers (`global_head_dim=512`) and MoE routing, where community KL-divergence tests report degradation under low-bit KV caches even when Qwen models hold up.
  2. **Hybrid linear vs full attention:** Qwen3.8-27B stores KV cache in only 16 of 64 layers (`head_dim=256`, 4 KV heads), whereas Qwen3-14B stores KV in all 40 layers (`head_dim=128`, 8 KV heads) and relies on static YaRN (4x) to reach 128K.
  3. **Blackwell `sm_120` NVFP4 KV kernel reality:** Stock vLLM releases historically hit kernel or backend constraints (`trtllm-gen` vs FlashInfer) for `--kv-cache-dtype nvfp4` on `sm_120` and heterogeneous `global_head_dim=512` layouts. Whether `vLLM 0.35.0` runs `nvfp4` KV cleanly across all three architectures on RTX PRO 6000 Blackwell, and at what prefill/decode speed, has not been measured side by side.
- Connects directly to Study 1 (whose 8k/32k needle test hit a 100% ceiling) and Study 4 (which tested weight quantization on Qwen3.8-27B at 16K/32K and left long-context 128K KV cache precision open).

### What would change a reader's decision

- If `FP8` or `NVFP4` KV cache drops >= 5 points on 128K RULER or 8-needle MRCR on any architecture (for example Gemma 4's `global_head_dim=512` or dense `Qwen3-14B` under YaRN), operators should keep `BF16` KV for long-context retrieval on that architecture rather than blindly enabling `fp8`/`nvfp4` KV.
- If `FP8` or `NVFP4` KV holds within the pre-registered `-5.0` pt margin across 128K retrieval while delivering 1.9x to 3.4x concurrent 128K capacity, quantized KV becomes the default for single-GPU long-context serving, and the capacity/throughput curves show the exact concurrency gain and energy per 1k prompt tokens.
- If `vLLM 0.35.0` on `sm_120` rejects `--kv-cache-dtype nvfp4` on specific `head_dim` or hybrid-attention layouts, those exact kernel errors tell operators what works today vs what fails at startup.

## Pre-registered criteria (fixed before any measurement)

For each quantized KV arm (`FP8 KV` or `NVFP4 KV`) minus its matched `BF16 KV` baseline on the **same model and engine**, compute the paired per-item difference over byte-identical prompts with 95% bootstrap confidence intervals (10,000 resamples, seed `0`) on three primary endpoints: **RULER-32K** (100 paired items), **RULER-128K** (100 paired items), and **OpenAI MRCR 8-needle 64K-124K** (40 paired items, both mean `SequenceMatcher` similarity delta in points and pass >= 0.70 rate):

| Outcome | Rule |
|---|---|
| **No measurable loss** | Lower bound of the 95% paired bootstrap CI is above `-5.0` percentage points |
| **Measurable loss** | Upper bound of the 95% paired bootstrap CI is below `0.0` percentage points |
| **Inconclusive** | Anything else (reported plainly as inconclusive, never as a win or loss) |

Pre-registered secondary outcomes:
1. **KV cache token capacity & 128K user slots:** exact KV token pool reported by the engine at startup, ratio vs `BF16 KV`, and `floor(kv_tokens / 131072)` concurrent 128K requests.
2. **Long-context throughput, TTFT, and preemption:** 32K-input / 256-output concurrency sweep (`C = 1, 4, 8, 16`, 2 repeats) and 128K-input (`126,976` in / `128` out) capacity stress (`C = 1, 2, 4`) measuring prompt tok/s, output tok/s, TTFT p50/p95, and preemptions.
3. **Active-window energy:** 1 s `nvidia-smi` power logging (append mode) during benchmark windows -> `J / 1k prompt tokens` and `J / output token`.

## Arms

### Primary matrix (`vLLM 0.35.0`, `--max-model-len 131072`, `--no-enable-prefix-caching`, `--seed 0`)

| Arm | Model & Revision | Architecture | KV Cache Dtype | Scope |
|---|---|---|---|---|
| `Q14-BF16` | `Qwen/Qwen3-14B-FP8` (`9a283b4a5efbc09ce247e0ae5b02b744739e525a`) | Dense full attn (40L, 8 KVh, hd=128, YaRN 4x) | `bfloat16` | Full evals (240) + 32K/128K bench |
| `Q14-FP8` | `Qwen/Qwen3-14B-FP8` (`9a283b4a5efbc09ce247e0ae5b02b744739e525a`) | Dense full attn | `fp8` | Full evals (240) + 32K/128K bench |
| `Q14-NVFP4` | `Qwen/Qwen3-14B-FP8` (`9a283b4a5efbc09ce247e0ae5b02b744739e525a`) | Dense full attn | `nvfp4` | Full evals (240) + 32K/128K bench (or exact failure log) |
| `Q27-BF16` | `Qwen/Qwen3.8-27B-FP8` (`c3a462cc3d38cf351f3b26cbd763469eeb74ef81`) | Hybrid 3:1 DeltaNet+Full (16 KV L, 4 KVh, hd=256) | `bfloat16` | Full evals (240) + capacity log |
| `Q27-FP8` | `Qwen/Qwen3.8-27B-FP8` (`c3a462cc3d38cf351f3b26cbd763469eeb74ef81`) | Hybrid 3:1 DeltaNet+Full | `fp8` | Full evals (240) + capacity log |
| `Q27-NVFP4` | `Qwen/Qwen3.8-27B-FP8` (`c3a462cc3d38cf351f3b26cbd763469eeb74ef81`) | Hybrid 3:1 DeltaNet+Full | `nvfp4` | Full evals (240) + capacity log (or exact failure log) |
| `G26-BF16` | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`24225d6fc3613bb4367d1b48953d2c35722c9135`) | Hybrid 5:1 Sliding/Global MoE (30L, 8 KVh, hd=256, global_hd=512, k=v) | `bfloat16` | Full evals (240) + 32K/128K bench |
| `G26-FP8` | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`24225d6fc3613bb4367d1b48953d2c35722c9135`) | Hybrid 5:1 Sliding/Global MoE | `fp8` | Full evals (240) + 32K/128K bench |
| `G26-NVFP4` | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`24225d6fc3613bb4367d1b48953d2c35722c9135`) | Hybrid 5:1 Sliding/Global MoE | `nvfp4` | Full evals (240) + 32K/128K bench (or exact failure log) |

### Engine control (`SGLang 1.0.0`, `--context-length 131072`, `--disable-radix-cache`)

| Arm | Model & Revision | Engine | KV Cache Dtype | Scope |
|---|---|---|---|---|
| `Q14-SG-BF16` | `Qwen/Qwen3-14B-FP8` (`9a283b4a`) | `sglang==1.0.0` | `bfloat16` | Full evals (240) + capacity log |
| `Q14-SG-FP8` | `Qwen/Qwen3-14B-FP8` (`9a283b4a`) | `sglang==1.0.0` | `fp8_e4m3` | Full evals (240) + capacity log |

If `vLLM 0.35.0` does not support `--kv-cache-dtype nvfp4` natively on `sm_120` for any arm, we log the exact error cleanly and test `FlashInfer` backend flags (`FLASHINFER`) if supported without modifying pinned vLLM code.

## Fixed setup

- **GPU:** 1x NVIDIA RTX PRO 6000 Blackwell PCIe (96 GB VRAM, 24 vCPU, 218 GB RAM, 512 GB disk), OS `Ubuntu 24.04 (CUDA 13)`.
- **Server binding:** All inference servers bind to `127.0.0.1:8000`.
- **Sampling & thinking control:** `temperature=0.0`, `seed=0`, thinking OFF (`chat_template_kwargs: {"enable_thinking": false}` verified in sanity check).

## Measurements

### 1. Frozen Long-Context Eval Suite (`harness/build_datasets.py` + `harness/eval_longctx.py`)

Prompts are pre-tokenized per model family to hit exact token budgets (**31,744** for 32K bucket, **126,976** for 128K bucket), then frozen to disk so `BF16`, `FP8`, `NVFP4`, and `SGLang` receive **byte-identical** prompts:

| Benchmark | Source & Pin | Lengths | Items / length | Total items / arm | Grader |
|---|---|---|---|---|---|
| `niah_multikey_3` | Deterministic UUID generator (seed 0) | 32K, 128K | 25 | 50 | Exact UUID value match |
| `niah_multivalue` | Deterministic multi-value key generator (seed 0) | 32K, 128K | 25 | 50 | Exact all-values match |
| `ruler_vt` | Deterministic 5-hop variable tracking chain (seed 0) | 32K, 128K | 25 | 50 | Exact final-chain variable set match |
| `ruler_qa_hotpot` | `hotpotqa/hotpot_qa` (`1908d6af`, `distractor`, `validation`) | 32K, 128K | 25 | 50 | Normalized answer substring / exact match |
| `mrcr_8needle` | `openai/mrcr` (`f4c69fae`, `8needle/8needle_*.parquet`, 64K-124K tokens) | 64K-124K | 40 | 40 | OpenAI official `SequenceMatcher` ratio (mean % and >= 0.70 pass rate) |

### 2. Long-Context Speed, Capacity, and Energy Sweep (`harness/bench_longctx.py`)

- **32K sweep (`32,768` input / `256` output, `--ignore-eos`, prefix caching off):** Concurrencies `C = 1, 4, 8, 16`, `N = max(4, 2 * C)` prompts, 2 repeats (`seed=1, 2`) on `Q14-*` and `G26-*`.
- **128K stress sweep (`126,976` input / `128` output):** Concurrencies `C = 1, 2, 4`, `N = max(2, C)` prompts, 1 repeat on `Q14-*` and `G26-*`, capturing exact TTFT, throughput, and KV cache preemption behavior.
- Power sampled every 1 s with `nvidia-smi` (append mode). Active-window energy computed over `utilization.gpu > 5` samples during benchmark wall time.
