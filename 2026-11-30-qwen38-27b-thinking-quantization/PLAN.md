# Study 4 plan: Does 4-bit quantization break thinking mode? Qwen3.8-27B BF16 vs FP8 vs NVFP4 vs INT4-AWQ on long reasoning

> **Public copy.** Lines about price, budget, region, provider, deployment and account were removed from this file before publication. Its SHA-256 therefore no longer matches the `PLAN.md` entry in `notes/plan.sha256`, which covers the unredacted plan.

Status: **frozen on 30 Nov 2026 before any GPU measurement** (SHA-256 hashes of the unredacted plan and the initial `harness/` directory are recorded in `notes/plan.sha256`).

## Question

On one NVIDIA RTX PRO 6000 Blackwell (96 GB), with thinking mode **enabled** (`enable_thinking: true`), the same engine (`vLLM 0.34.0`), the same BF16 KV cache, and Qwen's official thinking-mode sampling parameters, do FP8, NVFP4, or INT4-AWQ lose accuracy, enter more repetition loops, burn more thinking tokens, or flip the effective GPU time per solved problem compared to BF16?

### Why it is open

- Our Study 1 (`2026-11-23-qwen38-27b-quantization`) found that FP8, NVFP4, and INT4-AWQ lost no statistically significant accuracy on Qwen3.8-27B with **thinking off**, and made NVFP4 the fastest checkpoint to serve at our latency target.
- Study 1 explicitly warned in its caveats: *"These numbers say nothing about Qwen3.8-27B with thinking on. Long reasoning chains may expose 4-bit error that short answers hide."*
- Across r/LocalLLaMA and AI Twitter, the primary objection to 4-bit quantization of reasoning models is that low-bit weights cause **long chain-of-thought (CoT) repetition loops**, **token-budget inflation** (spending 20-40% more thinking tokens to reach an answer), and **late-sequence accuracy collapse** on hard multi-step reasoning.
- Few published evaluations run a paired, controlled BF16 vs FP8 vs NVFP4 vs INT4-AWQ test on the same GPU with thinking ON that reports accuracy, loop rate, thinking-token delta, and effective GPU time per *solved* problem side by side.

### What would change a reader's decision

- If NVFP4 or INT4-AWQ loses more than 3-5 points on hard reasoning OR triggers substantially more repetition loops / thinking-token bloat with thinking ON, teams serving reasoning workloads should move to FP8 (or BF16).
- If NVFP4 holds accuracy, loop rate, and thinking-token length within bounds, NVFP4 remains the default even for long-CoT reasoning, and the dense-grid SLA throughput numbers show the real efficiency advantage without Study 1's 4x concurrency-grid distortion.

## Pre-registered criteria (fixed before any measurement)

For each quantized arm vs BF16 (Arm A), compute the paired per-problem difference (quantized minus BF16, averaging runs per problem on AIME-60 first), with 95% bootstrap confidence intervals over problems (10,000 resamples, seed 0):

| Outcome | Rule |
|---|---|
| **No measurable loss** | Lower bound of the 95% paired CI is above `-3.0` points on MATH-500, and above `-5.0` points on AIME-60 and MMLU-Pro Hard-393 |
| **Measurable loss** | Upper bound of the 95% paired CI is below `0` |
| **Inconclusive** | Anything else (reported as such, never as a win or a loss) |

Pre-registered secondary outcomes (each reported with 95% paired bootstrap CI vs BF16):
1. **Loop / truncation rate:** fraction of rollouts ending in `finish_reason == "length"` (hitting max tokens without finishing) OR triggering a deterministic n-gram repetition loop detector (any 60-character substring appearing at least 6 times in the final 3,000 characters of the rollout).
2. **Thinking-token inflation:** paired ratio and paired mean/median difference in completion tokens per rollout, overall and conditioned on problems both arms solved correctly.
3. **Effective GPU time per solved problem:** derived from measured completion tokens per problem and measured output throughput at the SLA latency target (TPOT p50 <= 50 ms and TTFT p95 <= 2.0 s) on a dense concurrency grid (`1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 128`).

## Arms

Exact same pinned checkpoints and commits as Study 1 so thinking-on results connect directly to Study 1's thinking-off baseline:

| Arm | Checkpoint | Commit SHA | Weights | KV cache | GPU mem util | Scope |
|---|---|---|---|---|---|---|
| A | `Qwen/Qwen3.8-27B` | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | BF16, 55.6 GB | BF16 | 0.90 | Full (all 3 evals + dense bench) |
| B | `Qwen/Qwen3.8-27B-FP8` | `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` | FP8 e4m3 dynamic, 30.9 GB | BF16 | 0.90 | Full |
| C | `unsloth/Qwen3.8-27B-NVFP4` | `f0b7c9e722f5565102fff8481c99e4d86ae099c7` | NVFP4 (compressed-tensors), 23.4 GB | BF16 (forced) | 0.85 | Full |
| D | `cyankiwi/Qwen3.8-27B-AWQ-INT4` | `e3a700906e6a73ba4290b1873dc2ba8198527ab5` | INT4-AWQ group 32, 21.0 GB | BF16 | 0.90 | Full |
| F | `unsloth/Qwen3.8-27B-NVFP4` | `f0b7c9e722f5565102fff8481c99e4d86ae099c7` | NVFP4 as shipped | `auto` (FP8 KV) | 0.85 | KV check (AIME-60 + MATH-500) |

## Fixed setup

- **GPU:** 1x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB).
- **Engine:** `vLLM 0.34.0` (exact same pinned version as Study 1), `--host 127.0.0.1`, `--max-model-len 40960`, `--max-num-seqs 256`, `--seed 0`, `--disable-prefix-caching`, `--limit-mm-per-prompt '{"image":0,"video":0}'`, `--reasoning-parser qwen3`, `--default-chat-template-kwargs '{"enable_thinking": true}'`.
- **Sampling (Qwen official thinking-mode recommendation):** `temperature=0.6`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0` (kept at 0.0 intentionally so repetition loops are measured rather than masked), per-run deterministic `seed` (`0` for single-pass evals, `0..3` planned for AIME; adjusted to `0..1` across all 5 arms as documented in `REPORT.md`).

## Measurements

### 1. Reasoning quality, loops, and thinking tokens (`harness/eval_thinking.py`)

| Benchmark | Source | Items | Passes | Max tokens | Grader |
|---|---|---|---|---|---|
| **AIME 2024 + 2025** | `HuggingFaceH4/aime_2024` (30) + `MathArena/aime_2025` (30) | 60 | 4 planned (2 executed) | 32,768 | Exact integer / `math_verify` |
| **MATH-500** | `HuggingFaceH4/MATH-500` | 500 | 1 (seed 0) | 16,384 | `math_verify` (matches Study 1) |
| **MMLU-Pro Hard-393** | All 393 questions from Study 1's 1,960 MMLU-Pro pool where all 4 arms (A-D) failed with thinking OFF (`harness/mmlu_pro_hard393_ids.json`) | 393 | 1 (seed 0) | 16,384 | Exact option letter match |

### 2. Dense SLA throughput and active-window energy sweep (Arms A-D)

- `vllm bench serve`, random prompts, **512 input / 2,048 output tokens** (thinking-mode decode-heavy shape), `--ignore-eos`, prefix caching off.
- Dense concurrency grid: `1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 128`, prompts per level = `max(8, 2 * concurrency)`, 2 repeats per level (seeds 1 and 2).
- Power sampled every 1 s with `nvidia-smi` (appended, never overwritten). Energy per output token computed over **active GPU samples** (`utilization.gpu > 5`) multiplied by `vllm bench serve`'s exact `duration`.
