# Study 11 plan: Open TTS quality, throughput, and energy across A6000, L40S, and H100

> **Public copy:** Hourly GPU prices, deployment IDs, provider names, and region names have been redacted from this public copy. The unredacted original matches the SHA-256 hash recorded in `notes/plan.sha256`.

Status: **frozen on 28 Dec 2026 before any GPU measurement** (SHA-256 hashes of the original plan and `harness/` are recorded in `notes/plan.sha256`).

## Question

Across six open-weight Text-to-Speech checkpoints (`Kokoro-82M`, `Chatterbox-Turbo`, `Qwen3-TTS-0.6B`, `Qwen3-TTS-1.7B`, `F5-TTS-v1`, and `Orpheus-3B`), evaluated on the exact same 180-sentence English corpus (120 clean narration sentences + 60 hard normalization/prosody sentences) across three GPU classes (entry 24 GB/48 GB class, mid-tier `1x L40S 48 GB`, and flagship `1x H100 80 GB`), how do **Whisper-large-v3 WER**, **UTMOSv2 naturalness**, **latency/RTF**, **throughput (`xRT`)**, **failure rate**, and **active GPU energy (`J/audio-min`)** compare?

## Pre-registered criteria

1. **Primary paired quality comparisons (on 1x L40S, 180 paired utterances per arm):**
   - Paired per-sentence difference (arm minus `Kokoro-82M`, plus `Qwen3-TTS-1.7B` vs `0.6B`) for **WER (percentage points)** and **UTMOSv2 MOS**, using **10,000-resample paired bootstrap** over utterances (seed `0`).
   - **No measurable difference:** 95% paired bootstrap CI crosses `0` and stays within `+-1.5` percentage points WER / `+-0.10` MOS.
   - **Measurable gain / loss:** entire 95% paired bootstrap CI lies strictly above or below `0`.
   - **Audio failure rate:** fraction of utterances with empty/truncated audio (`<0.3 s`), near-silence (`RMS < 1e-4`), hard clipping (`>=1%` samples at `|x| >= 0.999`), runaway duration (`>2.5x` expected word-rate duration or `>35 s`), or catastrophic ASR failure (`WER > 50%`).
2. **Throughput, concurrency, and active energy:**
   - Single-stream (`C=1`) and concurrent/batched (`C=4`, `C=8`) synthesis across all three GPUs, 3 repeats per cell (`max(8, 2*C)` utterances per repeat after 3 warmup utterances).
   - `RTF = wall_seconds / generated_audio_seconds` (`< 1.0` faster than real time). `xRT = generated_audio_seconds / wall_seconds`.
   - Active GPU energy (`J/audio-min`): mean GPU power (`nvidia-smi` sampled every `0.5 s` during active synthesis) multiplied by `wall_seconds`, divided by `(generated_audio_seconds / 60)`.

## Arms

All 6 arms are public, ungated Hugging Face repositories with pinned commit SHAs:

| Arm | Model | HF Repo | Pinned Commit SHA | Params / Type | Reference / Voice |
|---|---|---|---|---|---|
| A | `Kokoro-82M` | `hexgrad/Kokoro-82M` | `f3ff3571791e39611d31c381e3a41a3af07b4987` | 82M StyleTTS2-based NAR | Preset `af_heart` |
| B | `Chatterbox-Turbo` | `ResembleAI/chatterbox-turbo` | `749d1c1a46eb10492095d68fbcf55691ccf137cd` | 350M 1-step turbo AR+flow | Fixed 8 s clean EN ref clip |
| C | `Qwen3-TTS-0.6B` | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `85e237c12c027371202489a0ec509ded67b5e4b5` | 0.6B 12Hz multi-codebook LM | Preset `Ryan`, EN |
| D | `Qwen3-TTS-1.7B` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | `0c0e3051f131929182e2c023b9537f8b1c68adfe` | 1.7B 12Hz multi-codebook LM | Preset `Ryan`, EN |
| E | `F5-TTS-v1` | `SWivid/F5-TTS` | `84e5a410d9cead4de2f847e7c9369a6440bdfaca` | ~336M flow-matching DiT | Fixed 8 s clean EN ref clip |
| F | `Orpheus-3B` | `unsloth/orpheus-3b-0.1-ft` | `eae2b6e5e429c81b95ac42a883ac4f126583d43` | 3B Llama + SNAC-24kHz (vLLM) | Preset `tara` |

## GPU tiers executed (after offer substitutions)

- `1x L40S 48GB`: primary quality run (180 prompts x 6 arms = 1,080 WAVs + Whisper `large-v3` + UTMOSv2) and full `C=1, 4, 8` throughput sweep.
- `1x RTX A6000 48GB` (substituted for originally planned `L4` after capacity exhaustion): full `C=1, 4, 8` throughput sweep + 30-prompt sanity check.
- `1x H100 SXM5 80GB` (substituted for originally planned `H100 PCIe` after provisioning error): full `C=1, 4, 8` throughput sweep + 30-prompt sanity check.

Hourly billing rates, deployment identifiers, providers, and regions are omitted from this public copy.
