#!/usr/bin/env python3
"""Arms C & D: Qwen3-TTS-12Hz (0.6B and 1.7B CustomVoice) benchmark runner."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from qwen_tts import Qwen3TTSModel

from bench_common import run_benchmark

MODELS = {
    "C_qwen3_tts_0_6b": ("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "85e237c12c027371202489a0ec509ded67b5e4b5"),
    "D_qwen3_tts_1_7b": ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "0c0e3051f131929182e2c023b9537f8b1c68adfe"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(MODELS.keys()), required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quality-limit", type=int, default=180)
    args = ap.parse_args()

    repo, sha = MODELS[args.arm]
    harness_dir = Path(__file__).resolve().parent

    try:
        model = Qwen3TTSModel.from_pretrained(
            repo,
            revision=sha,
            device_map="cuda:0",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
    except Exception:
        model = Qwen3TTSModel.from_pretrained(
            repo,
            revision=sha,
            device_map="cuda:0",
            dtype=torch.bfloat16,
        )

    def synth_one(text: str):
        with torch.inference_mode():
            wavs, sr = model.generate_custom_voice(text=text, language="English", speaker="Ryan")
        arr = wavs[0].detach().cpu().numpy() if torch.is_tensor(wavs[0]) else np.asarray(wavs[0], dtype=np.float32)
        return arr, int(sr)

    def synth_batch(texts, concurrency: int):
        if concurrency == 1:
            out = []
            for t in texts:
                t0 = time.perf_counter()
                w, sr = synth_one(t)
                out.append((w, sr, time.perf_counter() - t0))
            return out

        out = []
        for i in range(0, len(texts), concurrency):
            chunk = texts[i : i + concurrency]
            t0 = time.perf_counter()
            with torch.inference_mode():
                wavs, sr = model.generate_custom_voice(
                    text=chunk,
                    language=["English"] * len(chunk),
                    speaker=["Ryan"] * len(chunk),
                )
            torch.cuda.synchronize()
            lat = time.perf_counter() - t0
            for w in wavs:
                arr = w.detach().cpu().numpy() if torch.is_tensor(w) else np.asarray(w, dtype=np.float32)
                out.append((arr, int(sr), lat))
        return out

    run_benchmark(
        arm_id=args.arm,
        model_repo=repo,
        model_sha=sha,
        gpu_tag=args.gpu,
        out_root=args.out,
        harness_dir=harness_dir,
        synth_one=synth_one,
        synth_batch=synth_batch,
        quality_limit=args.quality_limit,
        extra_env={"speaker": "Ryan", "language": "English", "dtype": "bfloat16"},
    )


if __name__ == "__main__":
    main()
