# Study 11: Open TTS quality, throughput, and energy: Kokoro vs Chatterbox vs Qwen3-TTS vs F5-TTS vs Orpheus-3B on A6000, L40S, and H100

> **Note:** This public repository copy is strictly price-free. Hourly pricing and cost-per-hour-of-audio charts are omitted; throughput (`xRT`), latency, active GPU energy (`J/audio-min`), Whisper-large-v3 WER, UTMOSv2 naturalness, and paired bootstrap intervals are reported in full.

## Short answer

- **Kokoro-82M dominates both quality and speed on English text.** On `1x L40S 48GB`, `Kokoro-82M` achieved the lowest Whisper-large-v3 WER (`6.755%` overall, `1.071%` clean, `18.122%` hard normalization), the highest UTMOSv2 naturalness (`3.9585`), the lowest failure rate (`0.56%`, 1/180 utterances), and the highest throughput (`109.262x` real-time at `C=1`, `60.5 ms` median latency). Every one of the five larger competitors suffered a statistically significant paired `Measurable loss` vs `Kokoro-82M` across all three splits (`all`, `clean`, and `hard_norm`) for both WER and UTMOSv2 (10,000-resample paired bootstrap, 95% CI).
- **Concurrency scaling splits sharply by serving engine.** Only `Orpheus-3B` (served with `vLLM 0.36.0` continuous batching: `1.104x -> 7.378x` on A6000, `1.382x -> 8.774x` on L40S, `3.596x -> 24.650x` on H100 from `C=1` to `C=8`) and batched `Qwen3-TTS` (`5.23x` to `6.33x` gain from `C=1` to `C=8`) scale positively with concurrency. Multi-worker eager PyTorch arms (`Kokoro-82M`, `Chatterbox-Turbo`, `F5-TTS-v1`) peaked at `C=1` on both `L40S` and `H100`.
- **Qwen3-TTS cannot hit real-time single-stream synthesis on any of the three GPUs.** At `C=1`, `Qwen3-TTS-0.6B` ran at `0.288x` (A6000), `0.707x` (L40S), and `0.919x` (H100); `Qwen3-TTS-1.7B` ran at `0.286x`, `0.696x`, and `0.891x`. Scaling from `0.6B` to `1.7B` yielded no statistically significant WER improvement (`-1.215 pp`, 95% CI `[-5.433, +3.321]`, `Inconclusive`) and a significant UTMOSv2 regression (`-0.1760`, 95% CI `[-0.2427, -0.1079]`, `Measurable loss`).
- **Hard text normalization remains the main failure mode across all open TTS families.** On the 60 `hard_norm` prompts (prices, versions, CLI paths, URLs, acronyms, dates), WER jumped to `18.122%` for `Kokoro-82M`, `23.780%` for `Chatterbox-Turbo`, `28.383%` for `Orpheus-3B`, `33.892%` for `F5-TTS-v1`, `40.870%` for `Qwen3-TTS-1.7B`, and `45.845%` for `Qwen3-TTS-0.6B`. Failure rates (`WER > 50%` or runaway duration) hit `33.33%` (20/60) for `Qwen3-TTS-0.6B` and `20.00%` (12/60) for `Qwen3-TTS-1.7B` on `hard_norm`.
- **H100 throughput gains rarely match hardware class separation.** Going from `1x L40S 48GB` to `1x H100 SXM5 80GB` raised best-concurrency throughput by only `1.20x` (`Kokoro-82M`), `1.27x` (`Qwen3-TTS-1.7B`), `1.32x` (`F5-TTS-v1`), `1.36x` (`Qwen3-TTS-0.6B`), and `1.43x` (`Chatterbox-Turbo`); only `vLLM`-batched `Orpheus-3B` achieved a large speedup (`2.81x` vs L40S, `3.34x` vs A6000 at `C=8`).

## Experimental setup

### Models (pinned Hugging Face commits)

| Arm | Model | Repo | Commit SHA | Architecture | Voice / Ref |
|---|---|---|---|---|---|
| A | `Kokoro-82M` | `hexgrad/Kokoro-82M` | `f3ff3571791e39611d31c381e3a41a3af07b4987` | 82M StyleTTS2-based NAR | Preset `af_heart` |
| B | `Chatterbox-Turbo` | `ResembleAI/chatterbox-turbo` | `749d1c1a46eb10492095d68fbcf55691ccf137cd` | 350M 1-step turbo AR+flow | Fixed 8 s clean EN ref clip |
| C | `Qwen3-TTS-0.6B` | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `85e237c12c027371202489a0ec509ded67b5e4b5` | 0.6B 12Hz multi-codebook LM | Preset `Ryan`, EN |
| D | `Qwen3-TTS-1.7B` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | `0c0e3051f131929182e2c023b9537f8b1c68adfe` | 1.7B 12Hz multi-codebook LM | Preset `Ryan`, EN |
| E | `F5-TTS-v1` | `SWivid/F5-TTS` | `84e5a410d9cead4de2f847e7c9369a6440bdfaca` | ~336M flow-matching DiT (`F5TTS_v1_Base`) | Fixed 8 s clean EN ref clip |
| F | `Orpheus-3B` | `unsloth/orpheus-3b-0.1-ft` | `eae2b6e5e429c81b95ac42a883ac4f126583d43` | 3B Llama + SNAC-24kHz (`vLLM 0.36.0`) | Preset `tara` |

### Evaluation corpus & metrics

- **180 paired English prompts:** `120` clean narration prompts (`clean`) and `60` hard normalization/prosody prompts (`hard_norm`: currencies, versions, file paths, HTTP codes, CLI flags, scientific notation, acronyms, dates).
- **Primary quality scoring on `1x L40S 48GB`:** `openai-whisper` `large-v3` (`fp16=True` on CUDA) with standardized English text normalization (`jiwer` + whisper normalizer) for WER % and CER %, plus **UTMOSv2** predicted MOS (`1` to `5`, higher is better).
- **Paired inference:** 10,000-resample paired bootstrap over utterances (seed `0`).
- **Throughput & active energy:** `C=1, 4, 8` sweep across `1x RTX A6000 48GB`, `1x L40S 48GB`, and `1x H100 SXM5 80GB`, 3 repeats per cell (`max(8, 2*C)` utterances per repeat after 3 warmup calls). Active GPU power sampled every `0.5 s` via `nvidia-smi`.

## Results

### 1. Quality on 1x L40S 48GB (180 paired prompts)

Source: `results/quality_summary.csv`.

| Model | All WER (%) | Clean WER (%) | Hard-norm WER (%) | All UTMOSv2 | Clean UTMOSv2 | Hard-norm UTMOSv2 | Fail rate (all / hard) | Median RTF | Median latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Kokoro-82M` | `6.755` | `1.071` | `18.122` | `3.9585` | `3.9977` | `3.8800` | `0.56%` / `1.67%` | `0.0105` | `0.0887 s` |
| `Chatterbox-Turbo` | `9.545` | `2.428` | `23.780` | `3.7631` | `3.7779` | `3.7335` | `1.11%` / `3.33%` | `0.3026` | `2.0061 s` |
| `Orpheus-3B` | `11.247` | `2.679` | `28.383` | `3.1436` | `3.1406` | `3.1496` | `2.22%` / `6.67%` | `0.7236` | `4.8126 s` |
| `F5-TTS-v1` | `12.599` | `1.953` | `33.892` | `3.5263` | `3.5665` | `3.4458` | `5.56%` / `16.67%` | `0.0863` | `0.7341 s` |
| `Qwen3-TTS-1.7B` | `16.571` | `4.422` | `40.870` | `3.2389` | `3.1942` | `3.3283` | `7.22%` / `20.00%` | `1.4501` | `10.2539 s` |
| `Qwen3-TTS-0.6B` | `17.786` | `3.757` | `45.845` | `3.4149` | `3.4443` | `3.3561` | `11.67%` / `33.33%` | `1.4099` | `11.4733 s` |

### 2. Paired bootstrap vs. Kokoro-82M (10,000 resamples, L40S)

Source: `results/paired_vs_kokoro.csv`. Positive WER delta means worse (higher error); negative UTMOSv2 delta means worse (lower naturalness).

| Comparison | Split | WER delta (pp) [95% CI] | WER verdict | UTMOSv2 delta [95% CI] | UTMOSv2 verdict |
|---|---|---:|---|---:|---|
| `Chatterbox-Turbo` vs `Kokoro-82M` | `all` | `+2.791 [+1.104, +4.545]` | Measurable loss | `-0.1954 [-0.2366, -0.1526]` | Measurable loss |
| `Orpheus-3B` vs `Kokoro-82M` | `all` | `+4.492 [+2.069, +7.337]` | Measurable loss | `-0.8149 [-0.8691, -0.7612]` | Measurable loss |
| `F5-TTS-v1` vs `Kokoro-82M` | `all` | `+5.845 [+3.953, +7.963]` | Measurable loss | `-0.4322 [-0.4971, -0.3717]` | Measurable loss |
| `Qwen3-TTS-1.7B` vs `Kokoro-82M` | `all` | `+9.816 [+5.999, +14.510]` | Measurable loss | `-0.7196 [-0.7800, -0.6609]` | Measurable loss |
| `Qwen3-TTS-0.6B` vs `Kokoro-82M` | `all` | `+11.031 [+7.454, +15.227]` | Measurable loss | `-0.5436 [-0.6044, -0.4845]` | Measurable loss |
| `Qwen3-TTS-1.7B` vs `Qwen3-TTS-0.6B` | `all` | `-1.215 [-5.433, +3.321]` | Inconclusive | `-0.1760 [-0.2427, -0.1079]` | Measurable loss |

![Paired WER and UTMOSv2 change vs. Kokoro-82M](charts/paired-quality-deltas.png)

### 3. Throughput vs. quality & concurrency scaling

Sources: `results/throughput_summary.csv`, `results/quality_summary.csv`.

| Model | A6000 best `C` (`xRT`, `p50`, `J/min`) | L40S best `C` (`xRT`, `p50`, `J/min`) | H100 SXM5 best `C` (`xRT`, `p50`, `J/min`) |
|---|---:|---:|---:|
| `Kokoro-82M` | `C=4`, `49.202x`, `0.476 s`, `166.72` | `C=1`, `109.262x`, `0.061 s`, `75.55` | `C=1`, `131.115x`, `0.050 s`, `79.57` |
| `F5-TTS-v1` | `C=1`, `5.347x`, `1.814 s`, `3,030.05` | `C=1`, `13.657x`, `0.717 s`, `1,218.93` | `C=1`, `18.020x`, `0.542 s`, `1,115.29` |
| `Orpheus-3B` | `C=8`, `7.378x`, `7.203 s`, `2,417.79` | `C=8`, `8.774x`, `5.907 s`, `1,847.77` | `C=8`, `24.650x`, `2.078 s`, `980.27` |
| `Qwen3-TTS-0.6B` | `C=8`, `1.505x`, `44.240 s`, `3,120.23` | `C=8`, `4.282x`, `14.658 s`, `1,446.20` | `C=8`, `5.816x`, `11.131 s`, `1,373.11` |
| `Qwen3-TTS-1.7B` | `C=8`, `1.769x`, `31.299 s`, `2,697.02` | `C=8`, `3.957x`, `14.155 s`, `1,596.54` | `C=8`, `5.043x`, `11.085 s`, `1,612.18` |
| `Chatterbox-Turbo` | `C=1`, `1.292x`, `4.817 s`, `3,937.47` | `C=1`, `3.330x`, `1.937 s`, `2,175.15` | `C=1`, `4.761x`, `1.285 s`, `1,981.39` |

![Throughput vs quality on L40S](charts/throughput-vs-quality.png)

![Concurrency scaling across A6000, L40S, and H100](charts/concurrency-scaling.png)

## Deviations & limitations

1. **GPU substitutions:** Originally planned `L4` and `H100 PCIe` were substituted with `1x RTX A6000 48GB` (capacity unavailable) and `1x H100 SXM5 80GB` (provisioning error).
2. **Environment & dependency fixes (post-freeze):** `utmosv2` installed from GitHub source; `kokoro` pinned `torch<2.11` for `torch.jit.script`; `chatterbox` pinned `setuptools<81` for `pkg_resources`; `score_audio.py` switched from `faster-whisper` (cu12 missing on CUDA 13) to `openai-whisper` `large-v3` on PyTorch CUDA `fp16`.
3. **Cold lazy worker init on `rep=1` at `C=4` and `C=8`:** Multi-worker eager arms (`Kokoro-82M`, `Chatterbox-Turbo`, `F5-TTS-v1`) initialized replicas `1..C-1` inside `rep=1`, depressing `xrt_min`. Median `xRT` uses warm repeats. Short H100 `Kokoro-82M` `C=4` `rep=3` finished in `0.418 s` (below the `0.5 s` `nvidia-smi` sampling interval, recording `0 W`), leaving `C=4` energy skewed by cold `rep=1`.
4. **Scope limits:** English-only prompts, single voice/reference clip per model, and automated scorers (`Whisper-large-v3` + `UTMOSv2`) rather than human listening tests.

## Data & citation

Per-utterance scores (`1,080` rows), transcripts, and full price-free tables are packaged as Parquet under CC BY 4.0 (target dataset: `spheron/open-tts-cost-per-hour-audio`).

```bibtex
@misc{spheron2026opentts,
  title  = {Open TTS cost per hour of audio: Kokoro vs Chatterbox vs Qwen3-TTS vs F5-TTS vs Orpheus-3B on A6000, L40S, and H100},
  author = {Spheron Research},
  year   = {2026},
  month  = {dec},
  url    = {https://www.spheron.network/research/open-tts-cost-per-hour-audio/}
}
```
