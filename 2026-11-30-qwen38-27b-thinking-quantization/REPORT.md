# Does 4-bit quantization break thinking mode? Qwen3.8-27B BF16 vs FP8 vs NVFP4 vs INT4-AWQ on long reasoning

Spheron Research, study 4. Measured 30 Nov to 1 Dec 2026 on one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB) on Spheron. Version 1.

## Findings

- **Yes, quantization costs 5.8 to 7.5 points on ultra-long 32K competition math, but official FP8 drops just as much as 4-bit.** On AIME 2024+2025 (60 problems x 2 runs, 32,768 max tokens), BF16 scored 90.8%. Every quantized checkpoint suffered a statistically significant paired loss: INT4-AWQ 85.0% (-5.8 pts, 95% CI -10.8 to -1.7), NVFP4 84.2% (-6.7 pts, CI -11.7 to -2.5), official FP8 83.3% (-7.5 pts, CI -15.0 to -0.8), and NVFP4 as shipped with FP8 KV 83.3% (-7.5 pts, CI -12.5 to -2.5).
- **The failure mode is NOT 4-bit arithmetic collapse or widespread repetition loops: it is 32K length truncation.** When an arm finished thinking inside 32,768 tokens on AIME-60, accuracy was 100.0% for BF16 (109/109), 100.0% for NVFP4 (101/101), 100.0% for INT4-AWQ (102/102), and 98.0% for FP8 (100/102). Quantized checkpoints hit the 32K cap 64% to 73% more often (18 to 19 truncations vs 11 for BF16), and NVFP4 spent +8.6% more completion tokens overall (CI +1.8% to +15.9%). Only 4 degenerate repetition loops occurred across 600 AIME rollouts: 3 in official FP8, 1 in INT4-AWQ, and 0 in BF16 or NVFP4.
- **On short and medium thinking chains (up to 16K), none of the quantized checkpoints lost measurable accuracy.** On MATH-500 (500 problems, 16K cap), BF16 scored 96.6% (up +18.2 points from 78.4% with thinking off in Study 1), FP8 96.6% (0.0, CI -1.4 to +1.4), INT4-AWQ 96.6% (0.0, CI -1.4 to +1.4), NVFP4 96.2% (-0.4, CI -2.0 to +1.2), and NVFP4+FP8 KV 96.6%. On MMLU-Pro Hard-393 (all 393 consensus-hard questions that all four Study 1 arms failed with thinking off), thinking rescued 33.1% for BF16, 34.1% for FP8 (+1.0), 35.9% for NVFP4 (+2.8, with 6.1% fewer tokens), and 33.3% for INT4-AWQ (+0.3).
- **NVFP4's shipped FP8 KV cache added no measurable extra loss over NVFP4 with BF16 KV.** Comparing Arm F (FP8 KV) directly against Arm C (BF16 KV): AIME-60 -0.8 pts (CI -5.0 to +4.2), MATH-500 +0.4 pts (CI -0.8 to +1.8), with 0 loops in both arms.
- **On a dense 11-level SLA sweep (512 in / 2,048 out), NVFP4 delivers 3.02x BF16's throughput at the latency target and uses 2.6x to 3.5x less GPU time per solved problem, even after accounting for longer AIME chains.** At our latency target (TPOT p50 <= 50 ms, TTFT p95 <= 2.0 s), NVFP4 reaches 48 concurrent users at 1,559 tok/s, vs 24 users / 1,081 tok/s for INT4-AWQ, 32 users / 1,024 tok/s for FP8, and 24 users / 517 tok/s for BF16. Active GPU energy at peak load (c=128) falls from 0.361 J/tok (BF16) to 0.179 J/tok (NVFP4).

## Main charts

![Thinking-mode accuracy change vs BF16 with 95% paired bootstrap intervals across AIME 24+25 (60x2), MATH-500 (500), and MMLU-Pro Hard (393). All three quantized arms show a statistically significant drop on AIME 24+25 (-5.8 to -7.5 points) and no measurable loss on MATH-500 or MMLU-Pro Hard.](charts/thinking-accuracy-delta.png)

![Left: loop or max-token truncation rate by benchmark and arm. Right: paired completion-token ratio vs BF16 with 95% CI. On AIME 24+25, truncations rise from 9.2% (BF16) to 15.0% to 15.8% across all quantized checkpoints, and NVFP4 uses +8.6% more tokens.](charts/loops-and-tokens.png)

![Dense 11-level output throughput sweep (512 in / 2,048 out) from 1 to 128 concurrent users, with each arm's highest SLA-meeting concurrency circled: NVFP4 1,559 tok/s at 48 users, INT4-AWQ 1,081 at 24, FP8 1,024 at 32, BF16 517 at 24. Peak at 128 users: NVFP4 2,307, FP8 2,020, INT4-AWQ 1,966, BF16 1,196.](charts/throughput-dense.png)

## Results

### Thinking-mode accuracy, truncations, loops, and token length

Sampling: `enable_thinking: true`, `temperature=0.6`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`, per-run deterministic seed. Paired differences and 95% confidence intervals vs BF16 come from 10,000 bootstrap resamples over problems (seed 0).

#### AIME 2024 + 2025 (60 problems x 2 runs = 120 rollouts/arm, max 32,768 tokens)

| Arm | Accuracy | Paired delta vs BF16 (95% CI) | Verdict | Acc when finished (<32K) | Truncations | Loops | Mean / median tokens | Token ratio vs BF16 (95% CI) |
|---|---:|---|---|---:|---:|---:|---:|---|
| A, BF16 | 90.8% | ref | ref | 109/109 (100.0%) | 11 (9.2%) | 0 | 13,063 / 10,916 | 1.000 |
| B, FP8 | 83.3% | -7.5 (-15.0 to -0.8) | **loss** | 100/102 (98.0%) | 18 (15.0%) | 3 | 14,000 / 10,670 | 1.072 (0.998 to 1.153) |
| C, NVFP4 | 84.2% | -6.7 (-11.7 to -2.5) | **loss** | 101/101 (100.0%) | 19 (15.8%) | 0 | 14,179 / 11,158 | 1.086 (1.018 to 1.159) |
| D, INT4-AWQ | 85.0% | -5.8 (-10.8 to -1.7) | **loss** | 102/102 (100.0%) | 18 (15.0%) | 1 | 13,067 / 8,390 | 1.000 (0.927 to 1.073) |
| F, NVFP4 + FP8 KV | 83.3% | -7.5 (-12.5 to -2.5) | **loss** | 100/102 (98.0%) | 18 (15.0%) | 0 | 13,801 / 11,368 | 1.057 (0.987 to 1.132) |

Isolating FP8 KV (Arm F minus Arm C): accuracy `-0.8 pts` (CI `-5.0` to `+4.2`, inconclusive), loop/truncation `-0.8 pts` (CI `-5.8` to `+3.3`), token ratio `0.973` (CI `0.914` to `1.040`).

#### MATH-500 (500 problems, max 16,384 tokens; direct bridge to Study 1)

| Arm | Study 1 (thinking off) | Study 4 (thinking on) | Paired delta vs BF16 (95% CI) | Verdict | Truncations | Loops | Mean / median tokens |
|---|---:|---:|---|---|---:|---:|---:|
| A, BF16 | 78.4% | 96.6% | ref | ref | 10 (2.0%) | 0 | 2,161 / 660 |
| B, FP8 | 76.2% | 96.6% | 0.0 (-1.4 to +1.4) | no measurable loss | 11 (2.2%) | 0 | 2,165 / 658 |
| C, NVFP4 | 76.4% | 96.2% | -0.4 (-2.0 to +1.2) | no measurable loss | 12 (2.4%) | 0 | 2,139 / 660 |
| D, INT4-AWQ | 77.0% | 96.6% | 0.0 (-1.4 to +1.4) | no measurable loss | 9 (1.8%) | 1 | 2,102 / 690 |
| F, NVFP4 + FP8 KV | n/a | 96.6% | 0.0 (-1.4 to +1.4) | no measurable loss | 11 (2.2%) | 0 | 2,220 / 662 |

#### MMLU-Pro Hard-393 (393 consensus-hard Study 1 failures, max 16,384 tokens)

All four arms scored 0.0% on these 393 questions with thinking off in Study 1.

| Arm | Rescued accuracy | Paired delta vs BF16 (95% CI) | Verdict | Truncations | Loops | Mean / median tokens | Token ratio vs BF16 (95% CI) |
|---|---:|---|---|---:|---:|---:|---|
| A, BF16 | 33.1% | ref | ref | 98 (24.9%) | 0 | 8,172 / 6,772 | 1.000 |
| B, FP8 | 34.1% | +1.0 (-2.5 to +4.6) | no measurable loss | 97 (24.7%) | 0 | 8,113 / 7,019 | 0.993 (0.940 to 1.048) |
| C, NVFP4 | 35.9% | +2.8 (-1.0 to +6.6) | no measurable loss | 87 (22.1%) | 0 | 7,677 / 6,052 | 0.940 (0.887 to 0.996) |
| D, INT4-AWQ | 33.3% | +0.3 (-3.1 to +3.8) | no measurable loss | 104 (26.5%) | 1 | 7,911 / 6,185 | 0.968 (0.915 to 1.023) |

### Dense SLA throughput, active-window energy, and GPU-seconds per solved problem

Workload: `vllm bench serve`, random prompts, 512 input / 2,048 output tokens, `--ignore-eos`, 11 concurrency levels (`1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 128`), 2 repeats per level (within 0.05%). GPU-seconds per 1,000 solved problems equals `(mean_completion_tokens / accuracy) * 1,000 / target_output_tok_s` at each checkpoint's SLA knee.

| Checkpoint | 1-user tok/s | Dense SLA knee (TPOT <= 50ms, TTFT p95 <= 2s) | Output tok/s at knee | Peak tok/s (c=128) | Active J/tok (c=128) | GPU-s / 1k solved MATH-500 | GPU-s / 1k solved AIME-60 | GPU-s / 1k solved MMLU-Pro Hard |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| BF16 | 26.7 | 24 users | 516.7 | 1,195.8 | 0.361 | 4,330 | 27,833 | 47,812 |
| FP8 | 46.5 | 32 users | 1,023.5 | 2,020.1 | 0.209 | 2,190 | 16,414 | 23,247 |
| NVFP4 | 60.7 | 48 users | 1,559.3 | 2,306.9 | 0.179 | 1,426 | 10,804 | 13,723 |
| INT4-AWQ | 70.6 | 24 users | 1,080.8 | 1,966.3 | 0.233 | 2,013 | 14,223 | 21,959 |

Unlike Study 1's coarse power-of-4 grid (where BF16 and INT4-AWQ fell from 16 back to 4 users), this dense 11-level sweep isolates each checkpoint's real SLA knee: NVFP4 reaches 48 users (3.02x BF16), FP8 reaches 32 users (1.98x BF16), and INT4-AWQ reaches 24 users (2.09x BF16, edging out FP8 at the SLA knee despite slower prefill at high batch).

## What we did

- **GPU:** 1x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, 600 W limit), driver 595.91.07, CUDA 13.2, Ubuntu 24.04 LTS.
- **Engine:** `vLLM 0.34.0` (exact same version as Study 1), `--host 127.0.0.1`, `--max-model-len 40960`, `--max-num-seqs 256`, `--seed 0`, `--disable-prefix-caching`, `--limit-mm-per-prompt '{"image":0,"video":0}'`, `--reasoning-parser qwen3`, `--default-chat-template-kwargs '{"enable_thinking": true}'`. KV cache forced to `bfloat16` for arms A to D; `auto` (FP8 KV) for arm F. `--gpu-memory-utilization 0.85` for NVFP4 arms C and F, `0.90` for A, B, and D.
- **Checkpoints (exact same commits as Study 1):**
  - A: `Qwen/Qwen3.8-27B` (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`)
  - B: `Qwen/Qwen3.8-27B-FP8` (`c3a462cc3d38cf351f3b26cbd763469eeb74ef81`)
  - C: `unsloth/Qwen3.8-27B-NVFP4` (`f0b7c9e722f5565102fff8481c99e4d86ae099c7`)
  - D: `cyankiwi/Qwen3.8-27B-AWQ-INT4` (`e3a700906e6a73ba4290b1873dc2ba8198527ab5`)
  - F: same weights as C, shipped FP8 KV cache (`auto`).
- **Pre-registration:** `PLAN.md` (public copy in this folder) and the initial harness were SHA-256 stamped in `notes/plan.sha256` before any GPU measurement.
- **Scripts:** `harness/eval_thinking.py`, `harness/run_arm.sh`, and `harness/analyze.py` rebuild every CSV and chart from the raw files.

## Caveats

- **AIME 2024+2025 predates Qwen3.8-27B's release**, so absolute AIME accuracy (90.8% BF16) may reflect training exposure. Because all five arms share the identical base model, the paired precision differences and truncation mechanism remain clean.
- **Presence penalty was held at 0.0.** Qwen's model card notes `presence_penalty=1.5` can suppress repetition loops. We kept it at 0.0 intentionally so quantization-induced loops would not be masked. Even at 0.0, only 4 loops occurred across 600 AIME rollouts (3 in FP8, 1 in INT4-AWQ, 0 in NVFP4 and BF16), and 3 of the 4 involved a degenerate `\x7f?` token sequence (`"Let's use \x7f? I'll use \x7f?"`).
- **Higher token caps (e.g., 64K) might recover the AIME truncation drop.** Because NVFP4 and INT4-AWQ were 100.0% accurate whenever they finished inside 32,768 tokens, giving quantized checkpoints a larger thinking budget could close the accuracy gap at the cost of extra tokens and latency.
- **One `math_verify` formatting edge case on MATH-500.** On `test/precalculus/1300.json`, all five arms produced equivalent vectors using LaTeX row-spacing macros (`\\[2mm]` or `\\[2pt]`) that `math_verify` did not parse; because it affected all five arms identically, paired deltas are unaffected.
- **One GPU architecture (Blackwell SM120).** NVFP4 runs natively on Blackwell; on Hopper (H100/H200), NVFP4 speed rankings would differ.

## Deviations from the plan

1. **Client timeout bug caught and fixed mid-Arm A.** The initial `AsyncOpenAI(timeout=1800.0)` with default retries timed out on 32K AIME rollouts at concurrency 32 (~35 min per 32K chain). Fixed to `timeout=3600.0`, `max_retries=0`, no retry on timeout, and concurrency 20 on BF16 AIME.
2. **AIME-60 passes adjusted from `k=4` to `k=2` across all arms.** Mid-run pacing showed BF16 AIME chains averaged >10K tokens. Adjusted cleanly to `k=2` (120 rollouts = 60 problems x 2 seeds) across all 5 arms; the 58 extra BF16 run 2 to 3 rows generated prior to the switch are excluded from scoring.
3. **Hardware ECC fault at the end of Arm A.** After Arm A completed all 3 thinking evals and 21 of 22 dense bench runs (`c=1..64` x 2 plus `c=128` repeat 1), the physical GPU threw `CUDA_ERROR_ECC_UNCORRECTABLE` on `c=128` repeat 2, halting Arm B startup. All Arm A data was backed up (SHA-256 verified), and Arms B, C, D, and F ran cleanly on an identical replacement 1x RTX PRO 6000 (0 ECC errors). Arm A `c=128` therefore uses 1 repeat instead of 2 (all other levels have 2 repeats agreeing within 0.05%).
4. **Quantized eval concurrency raised from 20/48 to 48/64.** Because FP8, NVFP4, and INT4-AWQ have roughly double BF16's KV-cache capacity, raising client concurrency sped up Arms B, C, D, and F with zero change to prompts, model outputs, or sampling.

## Raw data

- Hugging Face dataset (all 4,672 full thinking traces, loop flags, token counts, and failure-case subset): https://huggingface.co/datasets/spheron/qwen38-27b-thinking-quantization
- Column definitions: `DATA.md`.

Data under CC BY 4.0, scripts under MIT.

## How to cite

```
Spheron Research (2026). Does 4-bit quantization break thinking mode? Qwen3.8-27B BF16 vs FP8 vs NVFP4 vs INT4-AWQ on long reasoning. Measured 30 Nov - 1 Dec 2026, published 1 Dec 2026, version 1.
https://www.spheron.network/research/qwen38-27b-thinking-quantization/
Raw data: https://github.com/spheronai/research/tree/main/2026-11-30-qwen38-27b-thinking-quantization
```

```bibtex
@misc{spheron2026qwen38thinkingquant,
  author       = {{Spheron Research}},
  title        = {Does 4-bit quantization break thinking mode? Qwen3.8-27B BF16 vs FP8 vs NVFP4 vs INT4-AWQ on long reasoning},
  year         = {2026},
  note         = {Measured 30 Nov - 1 Dec 2026, published 1 Dec 2026, version 1},
  howpublished = {\url{https://www.spheron.network/research/qwen38-27b-thinking-quantization/}}
}
```

## Changes

- 1 Dec 2026: version 1.
