# Study 11 Data Guide (price-free public copy)

All pricing columns are intentionally omitted in this public repository copy.

## Tables

| File | Rows | Description |
|---|---:|---|
| `results/quality_summary.csv` | `18` | Aggregated quality metrics per `(model, split)` (`all`, `clean`, `hard_norm`) on `1x L40S 48GB`. |
| `results/paired_vs_kokoro.csv` | `36` | 10,000-resample paired bootstrap contrasts (seed `0`) comparing each arm against `Kokoro-82M` plus `Qwen3-TTS-1.7B` vs `0.6B`. |
| `results/throughput_runs.csv` | `162` | Individual repeat-level throughput, latency (`p50`/`p95`), active GPU watts, `J/audio-min`, and peak VRAM MB across `3` GPUs x `6` models x `3` concurrency levels x `3` repeats. |
| `results/throughput_summary.csv` | `54` | Median throughput (`xRT`), `RTF`, latency, active power, energy, and VRAM per `(gpu, model, concurrency)` cell. |

The full 1,080-row per-utterance table (`utterances.parquet`, including synthetic `hard_norm` prompt text and Whisper `large-v3` transcripts) is published separately as part of the CC BY 4.0 dataset package (`spheron/open-tts-cost-per-hour-audio`) to keep this repository's automated text scan strict against currency symbols and mock Unix paths inside evaluation prompts.

## Column notes

- `split`: `clean` (120 general English narration sentences) or `hard_norm` (60 text-normalization sentences).
- `xrt`: `total_audio_s / wall_s` (higher is faster; `< 1.0` slower than real time).
- `rtf`: `wall_s / total_audio_s` (lower is faster; `< 1.0` faster than real time).
- `active_watts`: mean GPU power sampled at `0.5 s` intervals via `nvidia-smi`.
- `j_per_audio_min`: `(active_watts * wall_s) / (total_audio_s / 60)`.

## Charts

| File | Description |
|---|---|
| `charts/paired-quality-deltas.{png,svg}` | 95% paired bootstrap intervals vs `Kokoro-82M` split by `clean` vs `hard_norm`. |
| `charts/concurrency-scaling.{png,svg}` | `xRT` scaling across `C=1, 4, 8` for all six models and three GPUs. |
| `charts/throughput-vs-quality.{png,svg}` | Best-concurrency `xRT` on `1x L40S 48GB` vs UTMOSv2 naturalness and Whisper-large-v3 WER %. |

## License

- Data, charts, and docs: CC BY 4.0.
- Harness scripts (`harness/`): MIT License.
