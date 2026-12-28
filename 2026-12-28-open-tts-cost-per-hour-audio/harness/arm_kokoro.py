#!/usr/bin/env python3
"""Arm A: hexgrad/Kokoro-82M benchmark runner."""
import argparse
import concurrent.futures
import threading
import time
from pathlib import Path
import numpy as np
import torch
from kokoro import KPipeline

from bench_common import run_benchmark

MODEL_REPO = "hexgrad/Kokoro-82M"
MODEL_SHA = "f3ff3571791e39611d31c381e3a41a3af07b4987"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quality-limit", type=int, default=180)
    args = ap.parse_args()

    harness_dir = Path(__file__).resolve().parent
    # Pre-warm a pool of pipelines up to 8 workers (Kokoro is ~350MB VRAM per instance)
    pipes = {}
    lock = threading.Lock()

    def get_pipe(idx: int) -> KPipeline:
        with lock:
            if idx not in pipes:
                pipes[idx] = KPipeline(lang_code="a", repo_id=MODEL_REPO, device="cuda")
            return pipes[idx]

    get_pipe(0)

    def synth_one(text: str):
        p = get_pipe(0)
        chunks = []
        for _, _, audio in p(text, voice="af_heart", speed=1.0):
            chunks.append(audio.detach().cpu().numpy() if torch.is_tensor(audio) else np.asarray(audio, dtype=np.float32))
        wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return wav, 24000

    def synth_batch(texts, concurrency: int):
        if concurrency == 1:
            out = []
            for t in texts:
                t0 = time.perf_counter()
                w, sr = synth_one(t)
                out.append((w, sr, time.perf_counter() - t0))
            return out

        for i in range(concurrency):
            get_pipe(i)

        def worker(item):
            idx, txt = item
            p = get_pipe(idx % concurrency)
            t0 = time.perf_counter()
            chunks = []
            for _, _, audio in p(txt, voice="af_heart", speed=1.0):
                chunks.append(audio.detach().cpu().numpy() if torch.is_tensor(audio) else np.asarray(audio, dtype=np.float32))
            wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            return wav, 24000, time.perf_counter() - t0

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            return list(ex.map(worker, enumerate(texts)))

    run_benchmark(
        arm_id="A_kokoro_82m",
        model_repo=MODEL_REPO,
        model_sha=MODEL_SHA,
        gpu_tag=args.gpu,
        out_root=args.out,
        harness_dir=harness_dir,
        synth_one=synth_one,
        synth_batch=synth_batch,
        quality_limit=args.quality_limit,
        extra_env={"voice": "af_heart", "dtype": "fp32"},
    )


if __name__ == "__main__":
    main()
