#!/usr/bin/env python3
"""Arm E: SWivid/F5-TTS (F5TTS_v1_Base) benchmark runner."""
import argparse
import concurrent.futures
import threading
import time
from pathlib import Path
import numpy as np
import torch
from f5_tts.api import F5TTS

from bench_common import run_benchmark

MODEL_REPO = "SWivid/F5-TTS"
MODEL_SHA = "84e5a410d9cead4de2f847e7c9369a6440bdfaca"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quality-limit", type=int, default=180)
    args = ap.parse_args()

    harness_dir = Path(__file__).resolve().parent
    ref_wav = str(harness_dir / "ref_voice.wav")
    ref_text = (harness_dir / "ref_voice.txt").read_text(encoding="utf-8").strip()

    models = {}
    lock = threading.Lock()

    def get_model(idx: int) -> F5TTS:
        with lock:
            if idx not in models:
                models[idx] = F5TTS(model="F5TTS_v1_Base", device="cuda")
            return models[idx]

    m0 = get_model(0)

    def synth_one(text: str):
        with torch.inference_mode():
            wav, sr, _ = m0.infer(ref_file=ref_wav, ref_text=ref_text, gen_text=text, seed=0)
        return np.asarray(wav, dtype=np.float32), int(sr)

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
                wav, sr, _ = m.infer(ref_file=ref_wav, ref_text=ref_text, gen_text=txt, seed=0)
            return np.asarray(wav, dtype=np.float32), int(sr), time.perf_counter() - t0

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            return list(ex.map(worker, enumerate(texts)))

    run_benchmark(
        arm_id="E_f5_tts_v1",
        model_repo=MODEL_REPO,
        model_sha=MODEL_SHA,
        gpu_tag=args.gpu,
        out_root=args.out,
        harness_dir=harness_dir,
        synth_one=synth_one,
        synth_batch=synth_batch,
        quality_limit=args.quality_limit,
        extra_env={"model_variant": "F5TTS_v1_Base", "ref_wav": "ref_voice.wav"},
    )


if __name__ == "__main__":
    main()
