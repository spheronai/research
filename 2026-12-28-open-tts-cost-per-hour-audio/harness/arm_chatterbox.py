#!/usr/bin/env python3
"""Arm B: ResembleAI/chatterbox-turbo benchmark runner."""
import argparse
import concurrent.futures
import threading
import time
from pathlib import Path
import numpy as np
import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS

from bench_common import run_benchmark

MODEL_REPO = "ResembleAI/chatterbox-turbo"
MODEL_SHA = "749d1c1a46eb10492095d68fbcf55691ccf137cd"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quality-limit", type=int, default=180)
    args = ap.parse_args()

    harness_dir = Path(__file__).resolve().parent
    ref_wav = str(harness_dir / "ref_voice.wav")

    models = {}
    lock = threading.Lock()

    def get_model(idx: int) -> ChatterboxTurboTTS:
        with lock:
            if idx not in models:
                models[idx] = ChatterboxTurboTTS.from_pretrained(device="cuda")
            return models[idx]

    m0 = get_model(0)
    sr_val = int(getattr(m0, "sr", 24000))

    def synth_one(text: str):
        with torch.inference_mode():
            wav = m0.generate(text, audio_prompt_path=ref_wav)
        arr = wav.detach().cpu().numpy() if torch.is_tensor(wav) else np.asarray(wav, dtype=np.float32)
        return arr, sr_val

    def synth_batch(texts, concurrency: int):
        if concurrency == 1:
            out = []
            for t in texts:
                t0 = time.perf_counter()
                w, sr = synth_one(t)
                out.append((w, sr, time.perf_counter() - t0))
            return out

        for i in range(concurrency):
            get_model(i)

        def worker(item):
            idx, txt = item
            m = get_model(idx % concurrency)
            t0 = time.perf_counter()
            with torch.inference_mode():
                wav = m.generate(txt, audio_prompt_path=ref_wav)
            arr = wav.detach().cpu().numpy() if torch.is_tensor(wav) else np.asarray(wav, dtype=np.float32)
            return arr, sr_val, time.perf_counter() - t0

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            return list(ex.map(worker, enumerate(texts)))

    run_benchmark(
        arm_id="B_chatterbox_turbo",
        model_repo=MODEL_REPO,
        model_sha=MODEL_SHA,
        gpu_tag=args.gpu,
        out_root=args.out,
        harness_dir=harness_dir,
        synth_one=synth_one,
        synth_batch=synth_batch,
        quality_limit=args.quality_limit,
        extra_env={"ref_wav": "ref_voice.wav", "sr": sr_val},
    )


if __name__ == "__main__":
    main()
