#!/usr/bin/env python3
"""Score all generated WAV files with Whisper-large-v3 WER/CER, UTMOSv2 MOS, and audio health checks."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import utmosv2
import whisper
from jiwer import cer, wer
from whisper.normalizers import EnglishTextNormalizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-gpu-dir", type=Path, required=True)
    args = ap.parse_args()

    normalizer = EnglishTextNormalizer()
    asr_model = whisper.load_model("large-v3", device="cuda")
    mos_model = utmosv2.create_model(pretrained=True)

    for arm_dir in sorted(args.raw_gpu_dir.iterdir()):
        q_file = arm_dir / "quality_gen.jsonl"
        if not arm_dir.is_dir() or not q_file.exists():
            continue
        rows = [json.loads(line) for line in q_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        scored = []
        for idx, r in enumerate(rows):
            wav_path = arm_dir / "wavs" / f"{r['id']}.wav"
            row = dict(r)
            if not r["ok"] or not wav_path.exists():
                row.update({
                    "transcript": "",
                    "wer": 1.0,
                    "cer": 1.0,
                    "utmos": None,
                    "rms": 0.0,
                    "peak": 0.0,
                    "clip_frac": 0.0,
                    "fail_flag": "gen_error",
                })
                scored.append(row)
                continue

            audio, sr = sf.read(str(wav_path), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            dur = len(audio) / float(sr) if sr > 0 else 0.0
            rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) > 0 else 0.0
            peak = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
            clip_frac = float(np.mean(np.abs(audio) >= 0.999)) if len(audio) > 0 else 0.0

            if dur < 0.3:
                fail_flag = "empty_or_short"
                transcript = ""
                w_val, c_val, u_val = 1.0, 1.0, None
            elif rms < 1e-4:
                fail_flag = "silence"
                transcript = ""
                w_val, c_val, u_val = 1.0, 1.0, None
            else:
                res = asr_model.transcribe(str(wav_path), language="en", beam_size=5, temperature=0.0, fp16=True)
                transcript = res.get("text", "").strip()
                ref_norm = normalizer(r["text"])
                hyp_norm = normalizer(transcript)
                w_val = float(wer(ref_norm, hyp_norm)) if ref_norm else 0.0
                c_val = float(cer(ref_norm, hyp_norm)) if ref_norm else 0.0
                try:
                    mos_out = mos_model.predict(input_path=str(wav_path))
                    if isinstance(mos_out, list):
                        u_val = float(mos_out[0]["predicted_mos"])
                    elif isinstance(mos_out, dict):
                        u_val = float(mos_out["predicted_mos"])
                    else:
                        u_val = float(mos_out)
                except Exception:
                    u_val = None

                expected_dur = max(2.5, r["words"] / 2.2)
                if clip_frac >= 0.01:
                    fail_flag = "clipping"
                elif dur > max(35.0, 2.5 * expected_dur):
                    fail_flag = "runaway_duration"
                elif w_val > 0.50:
                    fail_flag = "high_wer"
                else:
                    fail_flag = "ok"

            row.update({
                "transcript": transcript,
                "wer": round(w_val, 6),
                "cer": round(c_val, 6),
                "utmos": round(u_val, 4) if u_val is not None else None,
                "rms": round(rms, 6),
                "peak": round(peak, 6),
                "clip_frac": round(clip_frac, 6),
                "fail_flag": fail_flag,
            })
            scored.append(row)
            if (idx + 1) % 30 == 0 or idx + 1 == len(rows):
                print(f"[score/{arm_dir.name}] {idx+1}/{len(rows)} wer={w_val:.3f} mos={u_val}", flush=True)

        out_file = arm_dir / "quality_scored.jsonl"
        with out_file.open("w", encoding="utf-8") as f:
            for s in scored:
                f.write(json.dumps(s) + "\n")
        print(f"Wrote {out_file} ({len(scored)} rows)", flush=True)


if __name__ == "__main__":
    main()
