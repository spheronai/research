# vLLM 0.34.0 vs. SGLang 1.0.0 on real multi-turn coding agents

Spheron Research, December 7, 2026.

Synthetic random-prompt benchmarks put **vLLM 0.34.0** and **SGLang 1.0.0** within 1% to 2% of each other on raw decode throughput (`1,869` vs. `1,888 tok/s` at `C=32`). Real multi-turn coding agents behave nothing like synthetic benchmarks: prompts share 89% to 97% of their prefix across turns, agents pause between turns to execute bash commands and tests, and long trajectories overflow GPU HBM. Across **83 controlled runs** (`0` failed runs) on a single `NVIDIA H200 SXM5 (141 GB)` running real Claude Code traces ([SemiAnalysis AgentX](https://github.com/SemiAnalysisAI/AgentX), 131k context) and single-user coding trajectories ([Artificial Analysis AgentPerf-Local](https://github.com/ArtificialAnalysis/agentperf-local), 168 turns), we find that **prefix-cache stability, host-RAM KV offloading, and engine-model kernel maturity outweigh synthetic throughput by 2.4x to 19x**.

> **TL;DR**
> - **Synthetic random prompts tie; real Claude Code traces split by concurrency regime.** On `Qwen3-Coder-30B-A3B-Instruct-FP8`, SGLang 1.0.0 (RadixAttention) cuts median TTFT by **1.78x** at `C=16` (`241` vs. `428 ms`, `p < 0.001`), wins solo `AgentPerf-Local` by **+9.5%** (`213.2` vs. `194.7 e2e tok/s`, `37` vs. `61 ms` TTFT), and holds **+46.5%** higher output at extreme saturation `C=48` (`130.7` vs. `89.2 tok/s`, `1.30 s` vs. `3.19 s` TTFT). vLLM 0.34.0 (`--block-size 64`) peaks higher at `C=16` to `C=32` (`208.0` vs. `190.3 tok/s` at `C=16`; `181.4` vs. `152.3 tok/s` and `0.18` vs. `0.12 req/s` SLO Goodput at `C=32`). Changing vLLM from `--block-size 64` to `--block-size 16` is a statistical tie (`p = 0.831` TTFT, `p = 0.283` decode speed at `C=32`).
> - **96 GiB of idle host CPU RAM rescues coding agents 2.4x under KV eviction.** When HBM is constrained (`mem=0.45`, ~`350k` KV tokens) at `C=32`, one flag of host-RAM KV offloading lifts vLLM 0.34.0 (`OffloadingConnector`) from `79.9` to `190.2 tok/s` (**2.38x**, `21.0% -> 82.2%` steady cache hit, `4.2x` Goodput, `7.12 -> 3.10 J/output tok`) and SGLang 1.0.0 (`HiCache`) from `64.9` to `161.2 tok/s` (**2.48x**, `17.4% -> 73.8%` hit, `3.5x` Goodput, `8.81 -> 4.44 J/output tok`). vLLM `OffloadingConnector` slightly exceeds full-HBM `0.90` GPU-only throughput (`190.2` vs. `181.4 tok/s`) by streaming `358 GB` across PCIe Gen5 at ~`50 GB/s`.
> - **The silent cache-killer wipes out 71% to 77% of GPU output.** Breaking cross-turn prefix reuse (as happens when an agent harness injects a volatile timestamp, UUID, or reordered tool schema at the top of the system prompt) collapses vLLM from `208.0` to `48.2 tok/s` (**-76.8%**, `10.1x` worse TTFT, **19x** Goodput drop, `4.0x` more GPU energy per output token) and SGLang from `190.3` to `55.1 tok/s` (**-71.0%**, `17.4x` worse TTFT, **13.3x** Goodput drop, `3.6x` energy). Both differences are `p < 0.001`.
> - **DSpark speculative decoding never crosses over on real coding agents up to `C=48`.** On `thinkingmachines/Inkling-2-Mini` (`DSpark k=7`), agent tool-execution pauses keep effective active decode concurrency low (`~7` to `11` active sequences at `C=32..48`), keeping speculative verification inside its sweet spot. Solo `AgentPerf-Local` jumps **3.08x** on vLLM (`135.3 -> 416.1 e2e tok/s`) and **2.44x** on SGLang (`153.1 -> 373.1 e2e tok/s`). At `C=32`, `vLLM + DSpark` hits **427.0 tok/s**, **0.75 req/s** Goodput, and **1.23 J/output tok** (the most energy-efficient configuration in the entire study), staying **+10%** ahead of no-spec at `C=48` (`+40%` on SGLang).
> - **Engine rankings flip across model architectures.** While SGLang 1.0.0 leads latency and saturation throughput on `Qwen3-Coder-30B-A3B-FP8`, vLLM beats SGLang by **1.84x** at `C=32` (`427.0` vs. `232.2 tok/s`) and **4.1x** Goodput at `C=48` (`0.41` vs. `0.10 req/s`) on `Inkling-2-Mini`, consistent with SGLang's own startup warning that `inkling2` quantization kernels are not yet fully optimized.

---

## 1. Synthetic random prompts tie; real Claude Code traces split by regime

Most public inference comparisons evaluate fixed random prompts with 0% prefix overlap. As a control on the same `1x NVIDIA H200 SXM5` (`Qwen3-Coder-30B-A3B-Instruct-FP8`, `BF16` KV cache, `4,096` random input tokens, `256` output tokens), vLLM 0.34.0 and SGLang 1.0.0 finish in a near-tie on output throughput: `1,419.8` vs. `1,449.7 tok/s` (`+2.1%`) at `C=16`, and `1,869.1` vs. `1,887.6 tok/s` (`+1.0%`) at `C=32`.

Switching to real multi-turn Claude Code agent traces (`AgentX` `semianalysis_cc_traces_weka_062126_256k`, `131,072` context, `0.90` HBM = `1.01M` vLLM / `1.05M` SGLang KV tokens) exposes three distinct operating regimes across concurrency `C = 4, 16, 32, 48`.

![Pareto frontier and median TTFT for vLLM 0.34.0 vs SGLang 1.0.0 on Qwen3-Coder-30B-A3B-FP8](charts/pareto-qwen3-coder.png)

### Group A: Qwen3-Coder-30B-A3B-FP8 across concurrency (`mem=0.90`, median of repeats)

| Arm | Concurrency | Output (tok/s) | p50 TTFT (ms) | p90 TTFT (ms) | p50 User Decode (tok/s) | Goodput (req/s) | Steady Hit (%) | Energy (J/out tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vLLM 0.34.0 (`bs=64`) | 4 | 90.9* | 382.4 | 1,479.7 | 166.0 | 0.114* | 93.8 | 3.63 |
| vLLM 0.34.0 (`bs=16`) | 4 | 148.7 | 391.3 | 930.0 | 99.8 | 0.394 | 95.1 | 2.84 |
| SGLang 1.0.0 (`Radix`) | 4 | **150.6** | **241.1** | **785.6** | 95.9 | **0.400** | **95.2** | 2.95 |
| vLLM 0.34.0 (`bs=64`) | 16 | **208.0** | 428.2 | 4,175.1 | 66.9 | 0.379 | 88.2 | **2.74** |
| vLLM 0.34.0 (`bs=16`) | 16 | 172.6 | 385.9 | **984.5** | **91.7** | 0.394 | 93.3 | 2.87 |
| SGLang 1.0.0 (`Radix`) | 16 | 190.3 | **240.9** | 2,132.6 | 81.3 | **0.403** | **92.5** | 2.90 |
| vLLM 0.34.0 (`bs=64`) | 32 | **181.4** | 545.1 | **5,808.6** | 26.6 | 0.185 | **78.6** | **3.35** |
| vLLM 0.34.0 (`bs=16`) | 32 | 178.1 | 517.1 | 7,682.5 | **28.9** | **0.191** | 78.9 | 3.38 |
| SGLang 1.0.0 (`Radix`) | 32 | 152.3 | **418.4** | 6,949.3 | 23.8 | 0.119 | 73.7 | 4.06 |
| vLLM 0.34.0 (`bs=64`) | 48 | 89.2 | 3,191.5 | 22,348.4 | 9.1 | 0.011 | 43.3 | 7.28 |
| vLLM 0.34.0 (`bs=16`) | 48 | 83.1 | 2,363.2 | **15,384.5** | 9.6 | **0.017** | 48.0 | 7.85 |
| SGLang 1.0.0 (`Radix`) | 48 | **130.7** | **1,297.4** | 18,859.8 | **11.5** | 0.006 | **53.0** | **4.97** |

*\*Note: `A1` at `C=4` and `C=16` executed with `--warmup-requests-per-lane 3` before warmup was standardized to `--agentic-cache-warmup-duration 15` (see Caveats). Goodput SLO = `TTFT <= 2,000 ms` and `user decode >= 30 tok/s`.*

**Key takeaways on full-HBM `Qwen3-Coder`:**
1. **Interactive latency (`C=1..16`):** SGLang 1.0.0 wins decisively. On single-user `AgentPerf-Local` (168 turns, 30,883 exact output tokens, warm median of repeats 2 and 3), SGLang finishes in **145.3 s** (`213.2 e2e tok/s`, `37.2 ms` p50 TTFT) vs. vLLM `bs=64` at **159.1 s** (`194.7 e2e tok/s`, `61.2 ms` p50 TTFT, **+9.5% faster** and **1.65x lower TTFT**). On pooled AgentX `C=16` turns (`n = 149` vs. `148`), SGLang cuts median TTFT by `-192.9 ms` (95% CI `[-250.7, -118.1] ms`, `p < 0.001`) and lifts per-user decode by `+15.4 tok/s` (95% CI `[+7.5, +24.7]`, `p < 0.001`).
2. **Peak GPU output (`C=16..32`):** vLLM 0.34.0 schedules denser decode batches once queues form, hitting `208.0` vs. `190.3 tok/s` at `C=16` and `181.4` vs. `152.3 tok/s` (`0.185` vs. `0.119 req/s` Goodput, `3.35` vs. `4.06 J/tok`) at `C=32`.
3. **Extreme saturation (`C=48`):** When 48 concurrent Claude Code sessions thrash the `~1M`-token HBM pool, SGLang's RadixAttention preserves `53.0%` steady cache hit vs. vLLM's `43.3%`, sustaining **+46.5%** more output (`130.7` vs. `89.2 tok/s`), **2.46x** lower median TTFT (`1.30 s` vs. `3.19 s`, `p = 0.064`), and **32% lower energy** (`4.97` vs. `7.28 J/tok`).
4. **vLLM `--block-size 64` vs. `--block-size 16` is a statistical tie:** Under identical warmup (`C=32` and `C=48`), fine-grained 16-token blocks yield no significant gain over vLLM's default 64-token blocks (`C=32`: `178.1` vs. `181.4 tok/s`, median TTFT delta `+15.1 ms`, `p = 0.831`; user decode delta `+1.5 tok/s`, `p = 0.283`; `C=48`: TTFT `p = 0.781`, decode `p = 0.936`). Operators do not need to override vLLM's default block size for Claude Code traces.

---

## 2. 96 GiB of idle host CPU RAM rescues coding agents 2.4x under KV eviction

Single-GPU nodes hosting an H200 (141 GB HBM) typically ship with 240+ GB of host DDR5 RAM sitting mostly idle. When larger models or multi-tenant workloads leave a smaller HBM KV pool (`mem=0.45`, ~`350k` KV tokens on `Qwen3-Coder-30B-A3B-FP8`), `C=32` concurrent coding agents trigger continuous KV eviction: GPU-only steady-state cache hits collapse to `21.0%` on vLLM and `17.4%` on SGLang, and median TTFT spikes to `10.9` to `14.8 seconds`.

Enabling a single **96 GiB** host-RAM KV tier (`--kv-transfer-config OffloadingConnector` in vLLM 0.34.0; `--enable-hierarchical-cache --hicache-size 96` in SGLang 1.0.0) rescues both engines by **2.38x to 2.48x**.

![96 GiB host CPU RAM KV offload rescue under constrained HBM eviction](charts/cpu-offload-rescue.png)

### Constrained-HBM (`mem=0.45`, `C=32`, median of 2 repeats)

| Arm | Output (tok/s) | Speedup | Steady Hit (%) | p50 TTFT (ms) | p50 User Decode (tok/s) | Goodput (req/s) | Energy (J/out tok) | Host KV Traffic (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vLLM 0.34.0 GPU-only (`A1_45`) | 79.9 | 1.00x | 17.3 (r1: 21.0) | 14,747.9 | 24.1 | 0.026 | 8.35 (r1: 7.12) | 0 |
| vLLM 0.34.0 + Offload 96G (`A3_45`) | **190.2** | **2.38x** | **83.1** (r1: 82.2) | **6,908.8** | **65.1** | **0.105** | **3.06** | 595 G2C / 358 C2G |
| SGLang 1.0.0 GPU-only (`A4_45`) | 64.9 | 1.00x | 17.2 (r1: 17.4) | 10,906.0 | 19.1 | 0.020 | 10.54 (r1: 8.81) | 0 |
| SGLang 1.0.0 + HiCache 96G (`A5_45`) | 161.2 | **2.48x** | 76.7 (r1: 73.8) | 7,257.3 | 59.2 | 0.066 | 3.93 | 573 backup |

*Note: Chart 2 labels show exact repeat-1 telemetry (`21.0% -> 82.2%`, `7.12 -> 3.10 J/tok` for vLLM; `17.4% -> 73.8%`, `8.81 -> 4.44 J/tok` for SGLang) alongside 2-repeat medians (`79.9 -> 190.2` and `64.9 -> 161.2 tok/s`). All individual repeat rows are in [agentx_cpu_offload.csv](results/agentx_cpu_offload.csv).*

**Why this matters in production:**
- **vLLM `OffloadingConnector` slightly outperforms full-HBM `0.90` GPU-only vLLM at `C=32`** (`190.2` vs. `181.4 tok/s`, and `65.1` vs. `26.6 tok/s/user` median decode) because `96 GiB` of host RAM holds far more warm session KV (~`1.5M+` tokens) than even the `0.90` HBM pool (`1.01M` tokens), while asynchronous PCIe Gen5 x16 DMA streams KV back at `55.1 GB/s` (`C2G`) and `49.2 GB/s` (`G2C`).
- **Bootstrap verification:** On pooled `C=32` turns, vLLM Offload cuts median TTFT by `-7,096 ms` (95% CI `[-12,940, -2,705] ms`, `p = 0.004`) and boosts per-user decode by `+38.7 tok/s` (`p < 0.001`). SGLang HiCache boosts per-user decode by `+41.7 tok/s` (`p < 0.001`) and cuts median TTFT by `-3,670 ms` (`p = 0.072`). Between the two 96 GiB offloaders at `C=32`, per-turn TTFT (`p = 0.712`) and decode (`p = 0.582`) are statistically close, while vLLM OffloadingConnector delivers `+18%` higher aggregate GPU output (`190.2` vs. `161.2 tok/s`) and `+60%` higher SLO Goodput (`0.105` vs. `0.066 req/s`).
- **No overhead when HBM is unpressured:** At `C=16` (`mem=0.45`), enabling 96 GiB CPU offload already lifts vLLM from `126.0` to `190.8 tok/s` (`+51%`, `0.285 -> 0.436 req/s` Goodput) and SGLang from `168.9` to `182.7 tok/s` (`+8%`).

---

## 3. The silent cache-killer: breaking prefix reuse wipes out 71% to 77% of GPU output

Real agent harnesses frequently invalidate their own KV prefix cache without raising an error: inserting a live UTC timestamp into the system prompt, changing tool-list ordering across turns, or injecting dynamic RAG context ahead of static instructions. We isolate this failure mode on full `0.90` HBM by disabling cross-turn prefix reuse (`0%` steady cache hit) while running the exact same Claude Code traces at `C=16` and `C=32`.

![Silent cache-killer ablation showing throughput, Goodput, TTFT, and GPU energy collapse](charts/silent-cache-killer.png)

### Prefix invalidation impact (`Qwen3-Coder-30B-A3B-FP8`, `mem=0.90`, `C=16`)

| Engine | Condition | Output (tok/s) | p50 TTFT (ms) | p50 User Decode (tok/s) | Goodput (req/s) | Energy (J/out tok) | Bootstrap `p` (TTFT / Decode) |
|---|---|---:|---:|---:|---:|---:|---|
| vLLM 0.34.0 | Cached (`88.2%` hit) | **208.0** | **428.2** | **66.9** | **0.379** | **2.74** | baseline |
| vLLM 0.34.0 | Busted (`0.0%` hit) | 48.2 (**-76.8%**) | 4,343.4 (**10.1x**) | 22.3 (-66.7%) | 0.018 (**-95.2% / 19x**) | 11.00 (**4.0x**) | `p < 0.001` / `p < 0.001` |
| SGLang 1.0.0 | Cached (`92.5%` hit) | **190.3** | **240.9** | **81.3** | **0.403** | **2.90** | baseline |
| SGLang 1.0.0 | Busted (`0.0%` hit) | 55.1 (**-71.0%**) | 4,187.8 (**17.4x**) | 19.2 (-76.4%) | 0.030 (**-92.5% / 13.3x**) | 10.04 (**3.5x**) | `p < 0.001` / `p < 0.001` |

At `C=32` (`agentx_cache_killer.csv`), cache invalidation similarly drops vLLM from `181.4` to `84.3 tok/s` (`-53.6%`, TTFT `545 -> 5,126 ms`, Goodput `0.185 -> 0.018 req/s`) and SGLang from `152.3` to `105.1 tok/s` (`-31.0%`, TTFT `418 -> 4,393 ms`, Goodput `0.119 -> 0.018 req/s`). **Audit your prompt-prefix hit rate before tuning any serving engine flag**: a single volatile system-prompt token destroys more capacity than switching engines, block sizes, or quantization schemes combined.

---

## 4. DSpark speculative decoding never crosses over on real coding agents up to `C=48`

Conventional wisdom holds that speculative decoding helps at `C=1..8` and hurts throughput at `C=16..32` because verification saturates GPU compute. That rule assumes continuous synthetic load with zero pauses. Real coding agents spend substantial wall time outside the GPU executing shell commands, running tests, and reading files: at `C=32` concurrent sessions, effective active GPU concurrency on `Inkling-2-Mini` is only **7.3 to 8.5** sequences, and even at `C=48` it is only **10.5 to 11.4** sequences.

As a result, `DSpark k=7` (`thinkingmachines/Inkling-2-Mini`, `BF16` KV cache, `mem=0.88`) **never crosses over on output throughput or per-user decode speed all the way to `C=48`** on either vLLM or SGLang.

![Inkling-2-Mini + DSpark k=7 concurrency sweep and solo AgentPerf-Local comparison](charts/inkling-dspark-crossover.png)

### Group B: Inkling-2-Mini with and without DSpark `k=7` (`BF16` KV, `mem=0.88`)

| Regime | Arm | Output (tok/s) | p50 TTFT (ms) | p50 User Decode (tok/s) | Goodput (req/s) | Energy (J/out tok) | Mean Accept Len |
|---|---|---:|---:|---:|---:|---:|---:|
| AgentPerf Solo (168 turns, warm) | vLLM (no-spec) | 135.3 (e2e) | 80.2 | 145.8 (dec) | n/a | n/a | n/a |
| AgentPerf Solo (168 turns, warm) | vLLM + DSpark `k=7` | **416.1** (**3.08x**) | 84.1 | **543.2** (dec) | n/a | n/a | n/a |
| AgentPerf Solo (168 turns, warm) | SGLang (no-spec) | 153.1 (e2e) | 101.0 | 174.0 (dec) | n/a | n/a | n/a |
| AgentPerf Solo (168 turns, warm) | SGLang + DSpark `k=7` | 373.1 (**2.44x**) | 99.4 | 533.7 (dec) | n/a | n/a | n/a |
| AgentX `C=4` | vLLM (no-spec) | 125.1 | 337.4 | 102.2 | 0.309 | 2.49 | n/a |
| AgentX `C=4` | vLLM + DSpark `k=7` | **184.1** (+47%) | 298.4 | **206.4** | 0.521 | **1.79** | 3.15 |
| AgentX `C=4` | SGLang (no-spec) | 119.1 | **158.8** | 102.3 | 0.527 | 2.64 | n/a |
| AgentX `C=4` | SGLang + DSpark `k=7` | 131.6 (+10%) | 171.0 | 172.4 | **0.576** | 2.22 | 6.68* |
| AgentX `C=16` (2-rep median) | vLLM (no-spec) | 199.4 | 292.4 | 104.6 | 0.470 | 1.85 | n/a |
| AgentX `C=16` (2-rep median) | vLLM + DSpark `k=7` | **241.1** (+21%) | 295.5 | **259.0** (**2.48x**) | **0.585** | **1.43** | 3.58 |
| AgentX `C=16` (2-rep median) | SGLang (no-spec) | 213.3 | **172.5** | 98.2 | 0.485 | 1.92 | n/a |
| AgentX `C=16` (2-rep median) | SGLang + DSpark `k=7` | 224.0 (+5%) | 177.7 | 167.0 (+70%) | 0.509 | 1.68 | 6.55* |
| AgentX `C=32` | vLLM (no-spec) | 321.0 | **405.2** | 48.8 | 0.646 | 1.57 | n/a |
| AgentX `C=32` | vLLM + DSpark `k=7` | **427.0** (+33%) | 563.3 | **81.7** (+67%) | **0.752** | **1.23** | 3.40 |
| AgentX `C=32` | SGLang (no-spec) | 164.3 | 522.9 | 29.1 | 0.170 | 2.95 | n/a |
| AgentX `C=32` | SGLang + DSpark `k=7` | 232.2 (+41%) | 456.3 | 35.1 (+21%) | 0.291 | 2.19 | 6.05* |
| AgentX `C=48` | vLLM (no-spec) | 313.4 | **518.3** | 37.5 | 0.377 | 1.69 | n/a |
| AgentX `C=48` | vLLM + DSpark `k=7` | **345.5** (+10%) | 806.9 | **46.7** (+25%) | **0.412** | **1.48** | 3.15 |
| AgentX `C=48` | SGLang (no-spec) | 158.2 | 1,098.8 | 12.2 | 0.023 | 3.48 | n/a |
| AgentX `C=48` | SGLang + DSpark `k=7` | 221.2 (+40%) | 1,195.5 | 23.5 (+93%) | 0.097 | 2.34 | 7.23* |

*\*Note: vLLM and SGLang log speculative acceptance length with different Prometheus conventions (vLLM reports accepted draft tokens + 1 per step; SGLang's `spec_accept_length` gauge reports running block/token window averages and should not be compared directly against vLLM's acceptance metric).*

**Two operational findings from Group B:**
1. **The only trade-off above `C=32` is TTFT queuing, not throughput:** On vLLM, DSpark keeps per-user decode significantly faster at `C=16` (`+141.5 tok/s`, `p < 0.001`), `C=32` (`+32.9 tok/s`, `p < 0.001`), and `C=48` (`+9.2 tok/s`, `p = 0.031`), while lowering GPU energy per token at every concurrency (`1.23 J/tok` at `C=32`). However, verification overhead begins widening median TTFT at `C=32` (`405 -> 563 ms`, `p = 0.047`) and `C=48` (`518 -> 807 ms`, `p = 0.174`).
2. **Engine choice depends on model kernel maturity:** On `Inkling-2-Mini`, SGLang still wins low-concurrency TTFT (`159` to `178 ms` vs. `292` to `337 ms` at `C=4..16`), but at `C=32` and `C=48`, vLLM delivers **1.84x** higher output (`427.0` vs. `232.2 tok/s`) and **4.1x** higher Goodput (`0.412` vs. `0.097 req/s`, per-user decode `p < 0.001`). SGLang's own server startup log explicitly notes `inkling2 quantization is not fully optimized yet`; re-evaluating after SGLang merges optimized `inkling2` kernels is warranted.

---

## 5. Practical deployment playbook

| Deployment scenario | Recommended stack | Observed result on 1x H200 |
|---|---|---|
| Interactive solo or low-concurrency `Qwen3-Coder` (`C <= 16`) | **SGLang 1.0.0** (`RadixAttention`) | `37 ms` solo TTFT (`213 e2e tok/s`), `241 ms` p50 TTFT at `C=16` (`1.78x` lower than vLLM) |
| High-throughput `Qwen3-Coder` (`C = 16..32`, full HBM) | **vLLM 0.34.0** (default `--block-size 64`) | `208 tok/s` at `C=16`, `181 tok/s` and `0.185` Goodput at `C=32` |
| Oversubscribed HBM / multi-session KV eviction | **Enable 96 GiB CPU KV Offload** (`vLLM OffloadingConnector` or `SGLang HiCache`) | **2.38x to 2.48x** output rescue, **3.5x to 4.2x** Goodput, **2x** lower J/tok |
| `Inkling-2-Mini` coding agents (`C = 1..48`) | **vLLM + DSpark `k=7`** | **3.08x** solo (`416 e2e tok/s`), **427 tok/s** & **1.23 J/tok** at `C=32`, still ahead at `C=48` |
| Any multi-turn agent harness (universal rule) | **Freeze static system prompt & tool schema prefix** | Avoids **-71% to -77%** throughput collapse and **13x to 19x** Goodput loss |

---

## 6. Method, pinned artifacts, and hardware

All 83 benchmark runs executed on a single dedicated bare-metal virtual machine with identical driver, kernel, and host memory bandwidth (`env/`):

- **Hardware:** `1x NVIDIA H200 SXM5 (143,771 MiB HBM3e)`, PCIe Gen5 x16 (`580.196.11` driver, CUDA `13.0`), `24 vCPU`, `240 GB` host DDR5 RAM, `Linux 6.8.0-149-generic` (Ubuntu 24.04).
- **Models (pinned Hugging Face commits):**
  - `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8` (`dcaee4d4dfc5ee71ad501f01f530e5652438fde0`)
  - `thinkingmachines/Inkling-2-Mini` (`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`)
- **Container images (pinned SHA-256 digests):**
  - `vllm/vllm-openai:v0.34.0` (`sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`)
  - `vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d` (`Inkling-2-Mini + DSpark`)
  - `lmsysorg/sglang:v1.0.0-cu130` (`sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97`)
  - `lmsysorg/sglang:inkling-2-mini` (`sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de`)
- **Harnesses & telemetry:** `agentx-harness==1.0.7` (`semianalysis_cc_traces_weka_062126_256k`, `--benchmark-duration 180`, `--random-seed 42` / `43`, Goodput SLO `TTFT <= 2000 ms`, `user decode >= 30 tok/s`), `agentperf-local==0.4.0` (`168` turns, `30,883` exact output tokens, 1 cold warmup + 2 warm measured repeats), `nvidia-smi` 1 Hz power logging (integrated against exact profiling window for `J/output tok`), and `/metrics` Prometheus delta scraping before and after every run. Prefix cache was flushed (`/reset_prefix_cache` or `/flush_cache` verified HTTP `200`) between every run.
- **Statistics:** Non-parametric paired/pooled bootstrap (`B = 4,000` resamples, `seed = 42`) over strictly post-warmup profiling turns (`output_token_throughput_per_user is not None`) for median TTFT and median per-user decode speed (`results/statistical_comparisons.csv`).

---

## 7. Caveats and deviations from pre-registered plan

1. **Warmup flag adjustment (`A1 C=4, 16`):** The initial `A1` (`vLLM bs=64`) runs at `C=4` and `C=16` used `--warmup-requests-per-lane 3`. Because lane-count warmup took ~7 minutes at `C=32`, all subsequent arms (`A1 C=32, 48`, all `A2`, `A3_45`, `A4`, `A4_45`, `A5_45`, and all `B1..B4`) were standardized to `--agentic-cache-warmup-duration 15`. At `C=4`, this explains why `A1` had fewer profiling turns (`19` and `14` vs. `65` to `67` for `A2`/`A4`) and higher per-user decode (`166` vs. `96..100 tok/s`). All `C=32`, `C=48`, CPU-offload, and Group B comparisons use identical 15-second warmup.
2. **Host-RAM tier capped at `96 GiB` instead of `128 GiB`:** Linux defaults `/dev/shm` to 50% of host RAM (`118 GiB` on a `240 GB` VM), causing `128 GiB` pinned-memory allocation to fail. Both `vLLM OffloadingConnector` (`103,079,215,104` bytes) and `SGLang HiCache` (`--hicache-size 96`) were matched at exactly `96 GiB`.
3. **Constrained-HBM eviction proxy (`mem=0.45`):** Because `Qwen3-Coder-30B-A3B-FP8` leaves `~1.0M` KV tokens at `mem=0.90` on a 141 GB H200, we ran the CPU-offload comparison at `mem=0.45` (`~350k` KV tokens) to induce realistic KV eviction pressure equivalent to serving a 70B-120B model or multi-tenant deployment on an H100/H200.
4. **`BF16` KV cache on `Inkling-2-Mini`:** Both vLLM (`Inkling2 KV cache dtype must be one of ('auto', 'bfloat16')`) and SGLang (`FA4 on SM90 reads fp8_e4m3 only at head_dim 256/512`) disallow `fp8_e4m3` KV cache on Hopper SM90 for `Inkling-2-Mini`. All four Group B arms (`B1..B4`) ran matched `bfloat16` KV cache at `mem=0.88`.
5. **Short 180-second profiling windows (`--unsafe-override`):** AgentX recommends `>= 900 s` for multi-hour steady-state drift analysis. Our 180-second profiling windows (plus warmup and 2 repeats on primary points) capture 54 to 196 turns per cell (`0` errors across all 83 runs) and are appropriate for comparative engine contrasts, though longer multi-hour runs could reveal slower fragmentation drift.
6. **SGLang `Inkling-2-Mini` preview container:** `lmsysorg/sglang:v1.0.0-cu130` did not yet include the `inkling2_loop` architecture; Group B SGLang arms used the official `lmsysorg/sglang:inkling-2-mini` image, which logs `inkling2 quantization is not fully optimized yet` at startup.

---

## 8. Raw data and reproducibility

Every CSV in `results/`, vector SVG and PNG in `charts/`, sanitized launch script in `harness/`, and environment snapshot in `env/` is published alongside this report. See [DATA.md](DATA.md) for exact column schemas across all 8 CSV tables.

---

## Citation

```bibtex
@misc{spheron2026vllmsglangagents,
  title        = {vLLM 0.34.0 vs. SGLang 1.0.0 on Real Multi-Turn Coding Agents},
  author       = {Spheron Research},
  year         = {2026},
  month        = {December},
  url          = {https://github.com/spheronai/research/tree/main/2026-12-07-vllm-vs-sglang-coding-agents}
}
```
