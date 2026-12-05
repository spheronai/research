# Can a 53 MB LoRA adapter match high-reasoning coding accuracy inside OpenCode with reasoning off? Inkling-2-Mini harness adaptation

Spheron Research, study 5. Measured 3 to 5 Dec 2026 on 8x NVIDIA H200 SXM5 (141 GB) for RL training and evaluation and 1x H200 SXM5 for speculative decoding throughput on Spheron. Version 1.

## Findings

- **Online multi-turn RL inside OpenCode matches high-reasoning Terminal-Bench accuracy at `reasoning_effort="none"` while cutting median tokens 4.4x.** On the full 89-task Terminal-Bench 2.1 benchmark inside OpenCode `2.2.7`, the base `thinkingmachines/Inkling-2-Mini` model scored `34/89` (`38.2%`) at `effort=none` and `38/89` (`42.7%`) at `effort=high`. Our 53.5 MB LoRA adapter (`spheron/Inkling-2-Mini-opencode-adapted`, step 70) scored `39/89` (`43.8%`) at `effort=none`: `+5.6` points vs `Base (effort=none)` (`+11 / -6`, 95% paired CI `+/-9.0` pts, McNemar `p=0.332`) and `+1.1` points vs `Base (effort=high)` (`+8 / -7`, CI `+/-8.5` pts, `p=1.000`). On the 49 held-out tasks (`indices 40..88`) never touched during checkpoint selection, pass rate rose from `19/49` (`38.8%`) to `21/49` (`42.9%`, `+4.1` pts, `+6 / -4`, `p=0.754`).
- **On the exact same 31 tasks solved by both `Adapter (effort=none)` and `Base (effort=high)`, the adapter cuts reasoning tokens 5.7x and wall-clock time 32.5%.** Across all 89 tasks, median generated tokens drop from `23,483` to `5,294` (`4.4x` fewer, mean `-37.3%`), median reasoning tokens drop from `17,582` to `2,656` (`6.6x` fewer), median tool calls drop from `20` to `12` (`-40%`), and median wall time drops from `536.9 s` to `362.9 s` (`-32.4%`). Conditioned strictly on the 31 shared solves, median reasoning tokens fall `13,615 -> 2,378` (`5.7x` fewer), median total tokens fall `17,990 -> 4,808` (`3.7x` fewer), mean total tokens fall `20,784 -> 10,913` (`-47.5%`), mean tool calls fall `24.4 -> 16.8` (`-31.3%`), and mean wall time falls `400.2 s -> 270.3 s` (`-32.5%`).
- **Timeouts drop 38.1% at `effort=none`, and both training and held-out validation peak together at step 70.** Compared to `Base (effort=none)`, full-89 timeouts fell from `21` to `13` (`-38.1%`). During online RL (`1,050` unique container tasks), 10-step rolling rollout correctness climbed from `53.0%` (steps 1 to 10) to a peak of `66.0%` (`0.667` reward) in steps 61 to 70, then dipped to `48.0%` in steps 71 to 76. A paired 40-task Gate B checkpoint sweep on Terminal-Bench 2.1 (`indices 0..39`) mirrored that curve: Base `15/40` (`37.5%`, 8 timeouts), step 60 `15/40` (`37.5%`, 7 timeouts), **step 70 `18/40` (`45.0%`, 4 timeouts)**, step 76 `15/40` (`37.5%`, 7 timeouts).
- **Out-of-distribution generalization on held-out `SWE-rebench-V2.1` is a statistical tie with faster median completion.** On 50 held-out SWE-rebench tasks (`45` valid container environments after excluding 5 tasks whose images failed container init on both arms), `Base (effort=none)` solved `35/45` (`77.8%` valid, `70.0%` all 50) vs `33/45` (`73.3%` valid, `66.0%` all 50) for the adapter (`-4.4` pts, `+2 / -4`, CI `+/-10.6` pts, McNemar `p=0.688`). On the 31 shared SWE solves, median generated tokens fell `21.2%` (`5,371 -> 4,234`).
- **Zero-retrain compatibility with Intuit's DSpark speculative drafter delivers 2.12x single-user speedup on 1x H200.** Serving the LoRA adapter alongside `intuit/Inkling-2-Mini-dspark` (`k=7`) on `1x H200` (`TP=1`) raised single-user decode speed from `101.1` tok/s (`Base`) to `214.3` tok/s (`Adapter + DSpark`, `2.12x` vs Base, `1.88x` vs Adapter without spec), reaching `602.9` tok/s at 4 concurrent users and `1,498.7` tok/s at 16 users while retaining `93.7%` to `96.5%` of the base drafter's mean accepted tokens per step (`2.36` to `2.45` vs `2.48` to `2.54`).
- **Statistical honesty: single-seed 89-task Terminal-Bench comparisons remain noisy.** While the paired efficiency gains vs `Base (effort=high)` are large and consistent across every metric, the `+5.6` point accuracy gain over `Base (effort=none)` (`+11 / -6`, `p=0.332`) and `-4.4` point delta on `SWE-rebench` (`+2 / -4`, `p=0.688`) both cross zero at 95% confidence under a single seed.

## Main charts

![Full 89-task Terminal-Bench 2.1 three-arm comparison inside OpenCode 2.2.7. Left: pass rate rises from 38.2% (Base none) and 42.7% (Base high) to 43.8% (Adapter none). Right: median generated tokens drop 4.4x from 23.5k (Base high) to 5.3k (Adapter none).](charts/tb21-3arm-accuracy-tokens.png)

![Work reduction on the 31 Terminal-Bench 2.1 tasks solved by both Base (effort=high) and Adapter (effort=none), normalized to Base high = 100%. Median reasoning tokens drop 5.7x, median total tokens drop 3.7x, mean total tokens drop 47.5%, mean wall time drops 32.5%, and mean tool calls drop 31.3%.](charts/efficiency-shared-solves.png)

![Left: 10-step rolling RL rollout correctness across 1,050 tasks peaking at 66.0% in steps 61 to 70 before dipping to 48.0% in steps 71 to 76. Right: Gate B paired 40-task Terminal-Bench 2.1 sweep confirming step 70 at 45.0% with 4 timeouts vs 37.5% for Base, step 60, and step 76.](charts/training-curve-and-gateb.png)

![DSpark speculative decoding throughput on 1x H200 (TP=1, effort=none). Left: single-user speed jumps from 101 tok/s (Base) to 214 tok/s (Adapter + DSpark, 2.12x) with 93.7% accept-length retention. Right: aggregate throughput scales to 603 tok/s at 4 users and 1,499 tok/s at 16 users.](charts/dspark-throughput.png)

## Results

### Full 89-task Terminal-Bench 2.1 (OpenCode 2.2.7)

All three arms ran on the identical 89-task Terminal-Bench 2.1 suite inside OpenCode `2.2.7`, with `131,072` context length, `8,192 MB` container RAM, and a `1,800 s` per-task wall-clock cap. `Base (effort=high)` used `temperature=1.0`; `Base (effort=none)` and `Adapter step 70 (effort=none)` used `temperature=0.8`.

| Arm | Effort | Temp | Pass rate | Timeouts | Mean / med tools | Mean / med total tokens | Mean / med reasoning tokens | Mean / med wall time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base (`effort=none`) | `none` | 0.8 | 34/89 (38.2%) | 21 | 17.5 / 10 | 19,611 / 4,486 | 15,586 / 2,079 | 773.1 s / 572.9 s |
| Base (`effort=high`) | `high` | 1.0 | 38/89 (42.7%) | 7 | 29.1 / 20 | 31,738 / 23,483 | 25,224 / 17,582 | 654.3 s / 536.9 s |
| **Adapter step 70 (`effort=none`)** | **`none`** | **0.8** | **39/89 (43.8%)** | **13** | **19.2 / 12** | **19,912 / 5,294** | **15,422 / 2,656** | **666.8 s / 362.9 s** |

### Paired comparisons and held-out split

Paired exact McNemar two-sided p-values and paired 95% confidence intervals (Wald normal half-width on paired +/-1/0 task differences) across every evaluation split:

| Comparison | Split (`N`) | Baseline | Candidate | Paired delta (95% CI) | Gained / lost | McNemar `p` | Shared solves | Shared med tokens (base -> cand) |
|---|---|---:|---:|---|---:|---:|---:|---|
| Adapter vs Base (`none`) | TB 2.1 full (89) | 34 (38.2%) | 39 (43.8%) | +5.6 (+/-9.0) pts | +11 / -6 | 0.332 | 28 | 4,654 -> 5,089 |
| Adapter vs Base (`none`) | TB 2.1 held-out `[40..88]` (49) | 19 (38.8%) | 21 (42.9%) | +4.1 (+/-12.6) pts | +6 / -4 | 0.754 | 15 | 4,486 -> 5,370 |
| Adapter (`none`) vs Base (`high`) | TB 2.1 full (89) | 38 (42.7%) | 39 (43.8%) | +1.1 (+/-8.5) pts | +8 / -7 | 1.000 | 31 | 17,990 -> 4,808 (3.7x fewer) |
| Adapter vs Base (`none`) | SWE-rebench valid (45) | 35 (77.8%) | 33 (73.3%) | -4.4 (+/-10.6) pts | +2 / -4 | 0.688 | 31 | 5,371 -> 4,234 (-21.2%) |
| Adapter vs Base (`none`) | SWE-rebench all (50) | 35 (70.0%) | 33 (66.0%) | -4.0 (+/-9.5) pts | +2 / -4 | 0.688 | 31 | 5,371 -> 4,234 (-21.2%) |

The 49 held-out Terminal-Bench tasks (`indices 40..88`) were never inspected during Gate B checkpoint selection (`indices 0..39`). On that untouched half, the adapter still moved pass rate up `+4.1` points (`38.8% -> 42.9%`), cut timeouts from `13` to `9`, and dropped median wall time from `777.1 s` to `480.8 s`.

### Training progression and Gate B checkpoint sweep

Online Async GRPO trained on `1,050` unique container tasks (`750` from `harness-hub/scale800-harbor` plus `300` from `harness-hub/termgrade-train-harbor`). Up to step 70, the policy processed `311` completed task groups (`1,902` container rollouts).

| Step window | Rollouts | Groups | Mean reward | Rollout correctness | Mean tools | Tool failure freq | Mean completion tok | Mean staleness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 to 10 | 293 | 41 | 0.573 | 53.0% | 12.08 | 32.7% | 6,824 | 2.06 |
| 11 to 20 | 268 | 42 | 0.542 | 51.2% | 12.33 | 33.5% | 6,248 | 3.72 |
| 21 to 30 | 261 | 42 | 0.590 | 60.9% | 12.04 | 33.9% | 6,043 | 5.34 |
| 31 to 40 | 247 | 43 | 0.569 | 53.3% | 10.53 | 30.4% | 7,978 | 5.40 |
| 41 to 50 | 272 | 47 | 0.628 | 62.1% | 9.22 | 28.2% | 7,178 | 5.17 |
| 51 to 60 | 281 | 47 | 0.652 | 58.1% | 9.45 | 29.4% | 8,146 | 5.54 |
| **61 to 70** | **280** | **49** | **0.667** | **66.0%** | **10.33** | **31.0%** | **6,064** | **5.30** |
| 71 to 76 | 186 | 30 | 0.539 | 48.0% | 8.89 | 32.9% | 5,830 | 7.23 |

Paired Gate B checkpoint selection on Terminal-Bench 2.1 `0..39` (`effort=none`, `T=0.8`):

| Checkpoint | Pass rate (40 tasks) | Timeouts | Mean / med tools | Mean / med total tokens | Mean / med wall time |
|---|---:|---:|---:|---:|---:|
| Base (`effort=none`) | 15/40 (37.5%) | 8 | 17.1 / 11.5 | 15,458 / 3,665 | 640.7 s / 324.2 s |
| Step 60 | 15/40 (37.5%) | 7 | 24.1 / 14.0 | 19,887 / 7,654 | 724.9 s / 474.4 s |
| **Step 70 (selected)** | **18/40 (45.0%)** | **4** | **18.6 / 14.5** | **17,226 / 4,806** | **561.2 s / 325.5 s** |
| Step 76 | 15/40 (37.5%) | 7 | 17.2 / 10.0 | 18,340 / 5,954 | 648.3 s / 368.1 s |

After step 70, sample staleness rose from `5.30` to `7.23`, rollout correctness fell from `66.0%` to `48.0%`, and Gate B reverted to `15/40`. Step 70 was selected strictly from the Gate B sweep before running the full 89-task evaluation.

### DSpark speculative decoding compatibility (`1x H200`, `TP=1`)

Measured live on `1x NVIDIA H200 SXM5` (`TP=1`, `effort=none`, `max_tokens=512`, 8 real coding and debugging prompts) serving `thinkingmachines/Inkling-2-Mini` and `spheron/Inkling-2-Mini-opencode-adapted` with and without `intuit/Inkling-2-Mini-dspark` (`num_speculative_tokens=7`, zero drafter retraining):

| Concurrency | Base (no-spec) | Adapter (no-spec) | Base + DSpark | Adapter + DSpark | Speedup vs Base | Speedup vs Adapter | Accept len (Base -> Adapter) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 user | 101.1 tok/s | 113.7 tok/s | 261.2 tok/s | **214.3 tok/s** | **2.12x** | **1.88x** | 2.52 -> 2.36 (93.7% ret.) |
| 4 users | 459.0 tok/s | 389.2 tok/s | 457.3 tok/s | **602.9 tok/s** | **1.31x** | **1.55x** | 2.54 -> 2.45 (96.5% ret.) |
| 16 users | 883.2 tok/s | 1,157.9 tok/s | 1,774.8 tok/s | **1,498.7 tok/s** | **1.70x** | **1.29x** | 2.48 -> 2.39 (96.4% ret.) |

Because the LoRA adapter modifies only attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `r=32`, `alpha=64`) and keeps the token distribution close to the base model, the off-the-shelf DSpark drafter retains `93.7%` to `96.5%` of its acceptance length with zero retraining.

## What we did

- **Base model:** `thinkingmachines/Inkling-2-Mini` (30B total / 3B active MoE).
- **Adapter architecture:** Attention-only LoRA (`r=32`, `alpha=64`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `192` tensors, `53.5 MB` PEFT / vLLM adapter, `26.8 MB` FP16 GGUF LoRA for `llama.cpp`).
- **RL trainer and environment:** TRL `AsyncGRPO` + OpenEnv + Harbor + `safeagents` running live OpenCode `2.2.7` agents inside isolated Docker containers on `8x NVIDIA H200 SXM5` (2 GPUs running vLLM `TP=2` for rollouts, 6 GPUs running DDP LoRA updates).
- **Hyperparameters:** `reasoning_effort="none"`, `temperature=0.8`, `lr=2e-5`, `num_generations=6` per task group, `max_model_len=131072`.
- **Training mix:** `1,050` unique container tasks (`750` `harness-hub/scale800-harbor` + `300` `harness-hub/termgrade-train-harbor`).
- **Evaluation harness:** Paired single-seed evaluation on full 89-task `Terminal-Bench 2.1` (`8,192 MB` RAM, `1,800 s` cap, `131,072` context) and 50-task `SWE-rebench-V2.1` (`effort=none`, zero-artifact container-init tasks retried once and 5 permanently unbootable container images separated cleanly into `valid45` vs `all50`).
- **Open-weights release:** Published publicly under Apache-2.0 at [spheron/Inkling-2-Mini-opencode-adapted](https://huggingface.co/spheron/Inkling-2-Mini-opencode-adapted) (root PEFT, `vllm/` LoRA, `gguf/` LoRA, and sanitized per-task eval JSONs).
- **Reproducibility:** `harness/analyze.py` rebuilds every CSV in `results/` and every PNG/SVG pair in `charts/` directly from the raw evaluation JSONs.

## Caveats

- **Single-seed accuracy variance on 89 tasks.** Terminal-Bench 2.1 has 89 tasks; at `N=89`, a single run has a paired 95% CI half-width of roughly `+/-8.5` to `+/-9.0` percentage points. The `+5.6` point accuracy gain over `Base (effort=none)` (`p=0.332`) and `+1.1` point delta over `Base (effort=high)` (`p=1.000`) are consistent across both halves (`0..39` and `40..88`) and reinforced by the 38% drop in timeouts and 3.7x to 6.6x reduction in token work, but multi-seed evaluation would be required to claim statistical significance on accuracy alone.
- **No gain on out-of-distribution `SWE-rebench-V2.1`.** Training focused on terminal/CLI container environments (`scale800` and `TermGrade`), not multi-file Python repository issue fixing. On `SWE-rebench-V2.1`, the adapter tied the base model (`-4.4` pts, `p=0.688`) while trimming median tokens by `21.2%` on shared solves.
- **Five `SWE-rebench-V2.1` containers failed initialization on both arms.** Five tasks exited with zero tool calls and zero generated tokens before the model received a turn on both `Base` and `Adapter`. We report both `valid45` (`35/45` vs `33/45`) and `all50` (`35/50` vs `33/50`) in `results/summary.csv` and `results/paired_comparisons.csv`.
- **Single-harness scope.** This adapter was trained and evaluated strictly inside OpenCode `2.2.7`. Behavior inside other harnesses (such as Pi, Claude Code, or Codex CLI) was not measured in this study.
- **Over-training risk past step 70.** Running Async GRPO past step 70 increased off-policy staleness (`5.30 -> 7.23`) and degraded both training correctness (`66.0% -> 48.0%`) and Gate B pass rate (`45.0% -> 37.5%`). Checkpoint selection against a held-out gate was essential.

## Raw data and weights

- Open-weights adapter (PEFT, vLLM LoRA, `llama.cpp` GGUF LoRA) and per-task evaluation JSONs: https://huggingface.co/spheron/Inkling-2-Mini-opencode-adapted
- Column definitions: `DATA.md`.

Data under CC BY 4.0, scripts under MIT, adapter weights under Apache-2.0.

## How to cite

```
Spheron Research (2026). Can a 53 MB LoRA adapter match high-reasoning coding accuracy inside OpenCode with reasoning off? Inkling-2-Mini harness adaptation. Measured 3 - 5 Dec 2026, published 5 Dec 2026, version 1.
https://www.spheron.network/research/inkling-2-mini-opencode-adapter/
Raw data and weights: https://huggingface.co/spheron/Inkling-2-Mini-opencode-adapted
```

```bibtex
@misc{spheron2026inklingopencodeadapter,
  author       = {{Spheron Research}},
  title        = {Can a 53 MB LoRA adapter match high-reasoning coding accuracy inside OpenCode with reasoning off? Inkling-2-Mini harness adaptation},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://www.spheron.network/research/inkling-2-mini-opencode-adapter/}},
  note         = {Spheron Research, study 5, version 1. Weights and raw evals at https://huggingface.co/spheron/Inkling-2-Mini-opencode-adapted}
}
```
