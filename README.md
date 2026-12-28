# Spheron Research

Studies run by Spheron Research on cloud GPUs. Each one asks a single question, freezes its plan before any measurement, and publishes the answer even when it is negative.

Each study is one folder with:

- `REPORT.md`: the question, the answer, how it was measured, the limits and how to cite it
- `DATA.md`: what every column in `results/` means
- `PLAN.md` and `notes/plan.sha256` (where the study was pre-registered): the frozen plan and its hashes
- `harness/`: the scripts that ran it
- `results/` and `charts/`: derived results, rebuilt from the raw data by `harness/analyze.py`

Raw data is too large for git. It is attached to the [releases](https://github.com/spheronai/research/releases) and linked from each report.

## Studies

| Study | Measured | Question | Data |
|---|---|---|---|
| [Study 1: FP8 vs NVFP4 vs AWQ](2026-11-23-qwen38-27b-quantization/REPORT.md) | 2026-11-23, 1x RTX PRO 6000, vLLM 0.34.0 | Which Qwen3.8-27B checkpoint should you serve? Accuracy on GSM8K, MMLU-Pro (subset), MATH-500, IFEval and needle retrieval, plus throughput, latency and energy, against BF16. | [raw data](https://github.com/spheronai/research/releases/download/2026.11.25/study1-qwen38-27b-quantization-raw.tar.gz); throughput runs are rows 491 to 550 of the [GPU Benchmarks catalog](https://github.com/spheronai/gpu-benchmarks) |
| [Study 2, run one: camera move reader](2026-11-24-camera-move-reader/REPORT.md) | 2026-11-24, 1x H100 PCIe | Can a small model on top of Depth Anything 3 read a camera move well enough to re-shoot it? | [Hugging Face](https://huggingface.co/datasets/spheron/camera-move-cards) (`run1` config) |
| [Study 2, run two: camera move reader](2026-11-25-camera-move-reader-2/REPORT.md) | 2026-11-24 to 25, 1x H100 PCIe | Does training on more kinds of motion make it beat Depth Anything 3 plus naming rules? | [Hugging Face](https://huggingface.co/datasets/spheron/camera-move-cards), or [one archive](https://github.com/spheronai/research/releases/download/2026.11.25/study2-camera-move-reader-dataset.tar.gz) |
| [Study 3: GLM-5.3-Flash BF16 vs FP8 vs NVFP4](2026-11-26-swe-rebench-glm-quantization/REPORT.md) | 2026-11-26 to 27, 8x B200, vLLM 0.28.1rc1 | Does FP8 or NVFP4 cost a coding agent accuracy on fresh tasks? 111 SWE-rebench tasks, 5 runs each, paired against BF16. | per-trial results in the study folder (`results/trials_classified.csv`) |
| [Study 4: Qwen3.8-27B thinking-mode quantization](2026-11-30-qwen38-27b-thinking-quantization/REPORT.md) | 2026-11-30 to 12-01, 1x RTX PRO 6000, vLLM 0.34.0 | Does 4-bit quantization break thinking mode? Paired BF16 vs FP8 vs NVFP4 vs INT4-AWQ (+ FP8 KV check) on AIME 24+25 (32K), MATH-500 (16K), and MMLU-Pro Hard-393, plus dense 11-level SLA sweep and active energy. | [Hugging Face](https://huggingface.co/datasets/spheron/qwen38-27b-thinking-quantization) (all 4,672 full thinking traces); derived CSVs in `results/` |
| [Study 5: Inkling-2-Mini OpenCode adapter](2026-12-05-inkling-2-mini-opencode-adapter/REPORT.md) | 2026-12-03 to 12-05, 8x H200 SXM5, OpenCode 2.2.7 | Can a 53 MB LoRA adapter trained with online multi-turn RL inside OpenCode match high-reasoning Terminal-Bench accuracy with reasoning off? Paired 89-task Terminal-Bench 2.1, 50-task SWE-rebench-V2.1, and 1x H200 speculative decoding throughput. | [Hugging Face](https://huggingface.co/spheron/Inkling-2-Mini-opencode-adapted) (open-weights PEFT, vLLM, GGUF LoRA + sanitized eval JSONs); derived CSVs in `results/` |
| [Study 6: vLLM 0.34.0 vs. SGLang 1.0.0 on real coding agents](2026-12-07-vllm-vs-sglang-coding-agents/REPORT.md) | 2026-12-07, 1x H200 SXM5, vLLM 0.34.0 & SGLang 1.0.0 | How do vLLM 0.34.0 and SGLang 1.0.0 perform on real multi-turn Claude Code agent traces (`AgentX` + `AgentPerf-Local`), 96 GiB CPU RAM KV offloading, silent prefix invalidation, and `Inkling-2-Mini` speculative decoding up to `C=48`? | 83 completed runs (`0` errors); derived CSVs in `results/` and sanitized harness in `harness/` |
| [Study 7: Qwen4-35B-A3B quantization & MTP crossover](2026-12-12-qwen4-35b-a3b-quantization-mtp/REPORT.md) | 2026-12-12 to 12-13, 1x RTX PRO 6000, SGLang & vLLM & llama.cpp | Do FP8, NVFP4, Unsloth `UD-Q4_K_XL`, and ISTA-DASLab `GSQ-RCO IQ3_XXS` hold reasoning on `Qwen4-35B-A3B`, and at what concurrency do MTP and DFlash2 stop paying? | [Hugging Face](https://huggingface.co/datasets/spheron/qwen4-35b-a3b-quantization-mtp) (all 3,440 rollouts); price-free CSVs in `results/` |
| [Study 8: FP8 vs NVFP4 KV cache at 128K context](2026-12-14-kv-cache-quantization-long-context/REPORT.md) | 2026-12-14, 1x RTX PRO 6000, vLLM 0.35.0 & SGLang 1.0.0 | Does FP8 or NVFP4 KV cache break 128K retrieval across `Qwen3-14B-FP8` (dense + YaRN), `Qwen3.8-27B-FP8` (3:1 hybrid GDN), and `Gemma-4-26B-A4B-FP8` (5:1 sliding/global unified-KV MoE)? | [Hugging Face](https://huggingface.co/datasets/spheron/kv-cache-quantization-long-context) (all 2,640 rollouts); price-free CSVs in `results/` |
| [Study 10: Muse Glimmer 1.5 30B NVFP4, DFlash-2 & 128K retrieval](2026-12-21-muse-glimmer-15-nvfp4-dflash2-kv/REPORT.md) | 2026-12-23, 1x RTX PRO 6000, SGLang & llama.cpp | Does Meta's QAD NVFP4 and DFlash-2 hold coding and 128K retrieval on Muse Glimmer 1.5 30B? BF16 vs NVFP4 vs GGUF Q4_K on one GPU. | [Hugging Face](https://huggingface.co/datasets/spheron/muse-glimmer-15-nvfp4-dflash2-kv) (2,064 rollouts, 240 long-context items, 68 sweeps); price-free CSVs in `results/` |

Study 1 in one line: at a latency target of 20 tok/s per user and first token p95 under 2 s, the NVFP4 checkpoint served 700 output tok/s at 16 concurrent users against 101 tok/s at 4 users for BF16, and none of the three quantized checkpoints lost a statistically significant amount of accuracy.

Study 2 in one line, a negative result across both runs: no trained head beat Depth Anything 3 plus a simple naming rule on held-out move pairs or on human camera paths, so Depth Anything 3 plus rules is the tool to use and the head's weights are not released.

Study 3 in one line: neither FP8 nor NVFP4 lost measurable accuracy against BF16 for GLM-5.3-Flash as a coding agent (FP8 +0.4 points, NVFP4 +2.7, both 95% intervals above the -5 point margin and crossing zero), and NVFP4 used the least node time per resolved trial.

Study 4 in one line: on ultra-long 32K AIME thinking chains, every quantized checkpoint lost 5.8 to 7.5 points against BF16 (even official FP8 dropped 7.5 points) due to 32K length truncation rather than lower accuracy when finished (100% finished accuracy for BF16, NVFP4, and INT4-AWQ), while none lost measurable accuracy on 16K MATH-500 or MMLU-Pro Hard-393 and NVFP4 served 3.02x BF16's throughput at the dense SLA knee (1,559 vs 517 tok/s).

Study 5 in one line: a 53.5 MB attention-only LoRA adapter trained with online multi-turn RL inside OpenCode 2.2.7 matched Base high-reasoning accuracy on full 89-task Terminal-Bench 2.1 with reasoning off (43.8% vs 42.7%, and +5.6 pts over Base none at 38.2%) while cutting median tokens 4.4x (5.7x fewer reasoning tokens and 32.5% faster wall time on shared solves), tied on held-out SWE-rebench-V2.1 (73.3% vs 77.8% valid, p=0.688), and kept 94% to 97% speculative-decoding acceptance length for 2.12x single-user speedup (214 tok/s solo, 1,499 at 16 users on 1x H200).

Study 6 in one line: synthetic random prompts put vLLM 0.34.0 and SGLang 1.0.0 within 1% on 1x H200, while 83 real Claude Code agent runs split by concurrency regime (SGLang 1.0.0 cuts median TTFT 1.78x at C=16 and holds +46.5% higher output at C=48; vLLM 0.34.0 peaks higher at C=16-32), 96 GiB of idle host CPU RAM rescues KV eviction 2.38x to 2.48x and halves GPU energy per token, breaking prefix reuse wipes out 71% to 77% of GPU output (13x to 19x Goodput loss), and speculative decoding on Inkling-2-Mini stays ahead all the way to C=48 (3.08x solo, 427 tok/s and 1.23 J/tok on vLLM at C=32).

Study 7 in one line: on `Qwen4-35B-A3B` on 1x RTX PRO 6000, Blackwell `NVFP4` holds AIME 24+25 at 90.83% (+1.67 pts vs BF16, no measurable loss) and reaches 3,475.73 tok/s under SLA (0.0998 J/tok) compared with 412-435 tok/s on `llama.cpp` GGUF (`UD-Q4_K_XL` and `GSQ-RCO IQ3_XXS`, 7.5x-8.9x more GPU time per solved problem), while MTP boosts 1-user latency by 1.20x-1.33x before flipping to net slowdowns by C=4 (DFlash2 and `llama.cpp` MTP) and C=16-32 (SGLang MTP), whereas vLLM FP8+MTP scales monotonically through C=32 (1.262x).

Study 8 in one line: across 2,640 paired 32K/128K rollouts and 66 serving runs on 1x RTX PRO 6000 Blackwell, FP8 KV doubles 128K concurrent slots (`3 -> 6`, `6 -> 12`, `9 -> 18`) with no measurable accuracy loss on Qwen3-14B or Qwen3.8-27B and boosts Gemma 4 26B-A4B 128K prefill throughput `+71.1%` (`12,005.9` vs `7,017.9` tok/s), whereas NVFP4 KV scales capacity `3.38x` to `3.56x` (up to `32` concurrent 128K slots) at the cost of measurable retrieval losses on hybrid `Qwen3.8-27B` (`-4.0` pts RULER-32K, `-6.73` pts MRCR 8-needle) and `-8.0` pts on `Qwen3-14B` RULER-128K multi-needle recall, while Gemma 4 ran `nvfp4` cleanly via FlashInfer native decode fallback.

Study 10 in one line: on `Muse-Glimmer-1.5-30B` on 1x RTX PRO 6000 Blackwell, Meta's QAD `NVFP4` matches `BF16` across AIME 24+25 (`94.17%`, 0.00 pp), LiveCodeBench v6 (`81.14%`, -0.57 pp), and MMLU-Pro Hard-393 (`47.33%`, +2.04 pp) while cutting GPU-seconds per solved problem 40% to 48% (`947.93` vs `516.15` tok/s at SLA knee), DFlash-2 flips negative at `C=2` (`llama.cpp` GGUF Q4_K), `C=8` (SGLang NVFP4), and `C=32` (SGLang BF16), and `B_nvfp4` holds `94.0%` RULER-32K / `93.0%` RULER-128K / `100.0%` MRCR 8-needle while SGLang's `--kv-cache-dtype nvfp4` doubles the pool (`1.55M -> 3.10M` tokens) before crashing on `SWAKVPool.get_raw_kv_buffer`.

Study pages: [study 1](https://www.spheron.network/research/qwen38-27b-fp8-vs-nvfp4-vs-awq/), [study 2](https://www.spheron.network/research/camera-move-reader-vs-depth-anything-3/), [study 3](https://www.spheron.network/research/glm53-flash-bf16-vs-fp8-vs-nvfp4-swe-rebench/), [study 4](https://www.spheron.network/research/qwen38-27b-thinking-quantization/), [study 5](https://www.spheron.network/research/inkling-2-mini-opencode-adapter/), [study 6](https://www.spheron.network/research/vllm-vs-sglang-coding-agents/), [study 7](https://www.spheron.network/research/qwen4-35b-a3b-quantization-mtp/), [study 8](https://www.spheron.network/research/kv-cache-quantization-long-context/), [study 10](https://www.spheron.network/research/muse-glimmer-15-nvfp4-dflash2-kv/).

## Related

- [Spheron GPU Benchmarks](https://github.com/spheronai/gpu-benchmarks): dated LLM inference throughput and latency measurements on cloud GPUs. Studies that measure inference throughput add their runs there with area `research`.

## History

These studies were first published in the GPU Benchmarks repository (releases 2026.11.24 and 2026.11.25) and moved here on 2026-11-25 with their git history.

## License

Data, charts and documentation are licensed under [Creative Commons Attribution 4.0 International](LICENSE-DATA): reuse them freely with credit to Spheron Research and a link to this repository. Code (each study's `harness/`) is licensed under the [MIT License](LICENSE). Model, GPU and software names are trademarks of their owners. This repository does not include or redistribute any model weights.
