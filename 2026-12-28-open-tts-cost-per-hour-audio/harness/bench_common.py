"""Shared benchmark, power-logging, and metadata harness for Study 11."""
import concurrent.futures
import csv
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
import soundfile as sf
import torch


class PowerSampler:
    """Append-only nvidia-smi power sampler at 0.5s intervals."""

    def __init__(self, csv_path: Path):
        self.csv_path = csv_path
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._stop = threading.Event()
        self._thread = None
        self.samples: List[Tuple[float, float, float]] = []  # (ts, util_gpu, power_w)

    def _loop(self):
        write_header = not self.csv_path.exists()
        with self.csv_path.open("a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["unix_ts", "util_gpu_pct", "util_mem_pct", "power_w", "mem_used_mb", "temp_c"])
            while not self._stop.is_set():
                ts = time.time()
                try:
                    out = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=utilization.gpu,utilization.memory,power.draw,memory.used,temperature.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=3,
                    ).strip().splitlines()[0]
                    parts = [p.strip() for p in out.split(",")]
                    util_g = float(parts[0])
                    util_m = float(parts[1])
                    pwr = float(parts[2])
                    mem_mb = float(parts[3])
                    temp = float(parts[4])
                    w.writerow([f"{ts:.3f}", util_g, util_m, pwr, mem_mb, temp])
                    f.flush()
                    self.samples.append((ts, util_g, pwr))
                except Exception:
                    pass
                self._stop.wait(0.5)

    def __enter__(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def active_power(self, t0: float, t1: float) -> Tuple[float, int]:
        win = [(u, p) for (ts, u, p) in self.samples if t0 - 0.1 <= ts <= t1 + 0.1]
        if not win:
            return 0.0, 0
        active = [p for (u, p) in win if u > 5.0]
        if active:
            return sum(active) / len(active), len(active)
        return sum(p for _, p in win) / len(win), len(win)


def load_prompts(harness_dir: Path) -> List[dict]:
    prompts_file = harness_dir / "eval_prompts.jsonl"
    with prompts_file.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def capture_env(raw_gpu_dir: Path, arm_id: str, model_repo: str, model_sha: str, extra: dict = None):
    env_dir = raw_gpu_dir / "env"
    env_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1) if torch.cuda.is_available() else 0
    try:
        nvidia_q = subprocess.check_output(["nvidia-smi", "-q"], text=True, timeout=5)
        (env_dir / "nvidia_smi_q.txt").write_text(nvidia_q, encoding="utf-8")
    except Exception:
        pass
    try:
        pip_freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True, timeout=15)
        (env_dir / f"pip_freeze_{arm_id}.txt").write_text(pip_freeze, encoding="utf-8")
    except Exception:
        pass
    try:
        drv = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        drv = "unknown"
    info = {
        "arm": arm_id,
        "model_repo": model_repo,
        "model_sha": model_sha,
        "gpu_name": gpu_name,
        "vram_total_mb": vram_total_mb,
        "nvidia_smi": drv,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "extra": extra or {},
    }
    (env_dir / f"env_{arm_id}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def save_wav(path: Path, audio: np.ndarray, sr: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        arr = arr.mean(axis=0)
    sf.write(str(path), arr, sr, subtype="PCM_16")
    return len(arr) / float(sr)


def percentile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def run_benchmark(
    arm_id: str,
    model_repo: str,
    model_sha: str,
    gpu_tag: str,
    out_root: Path,
    harness_dir: Path,
    synth_one: Callable[[str], Tuple[np.ndarray, int]],
    synth_batch: Callable[[List[str], int], List[Tuple[np.ndarray, int, float]]],
    quality_limit: int = 180,
    concurrencies: Tuple[int, ...] = (1, 4, 8),
    repeats: int = 3,
    extra_env: dict = None,
):
    raw_gpu_dir = out_root / gpu_tag
    arm_dir = raw_gpu_dir / arm_id
    wav_dir = arm_dir / "wavs"
    arm_dir.mkdir(parents=True, exist_ok=True)
    capture_env(raw_gpu_dir, arm_id, model_repo, model_sha, extra=extra_env)

    prompts = load_prompts(harness_dir)
    power_log = raw_gpu_dir / "logs" / f"power_{arm_id}.csv"

    with PowerSampler(power_log) as ps:
        # 1. Warmup (3 prompts)
        for p in prompts[:3]:
            try:
                synth_one(p["text"])
            except Exception as e:
                print(f"[{arm_id}] warmup error on {p['id']}: {e}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        # 2. Quality generation pass (sequential 1-stream)
        q_slice = prompts[:quality_limit]
        q_path = arm_dir / "quality_gen.jsonl"
        q_records = []
        for idx, p in enumerate(q_slice):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            ok = True
            err = ""
            audio_s = 0.0
            sr = 24000
            try:
                wav, sr = synth_one(p["text"])
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                wall_s = time.perf_counter() - t0
                audio_s = save_wav(wav_dir / f"{p['id']}.wav", wav, sr)
            except Exception as e:
                wall_s = time.perf_counter() - t0
                ok = False
                err = repr(e)
            peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
            rtf = (wall_s / audio_s) if audio_s > 0 else None
            rec = {
                "arm": arm_id,
                "gpu": gpu_tag,
                "id": p["id"],
                "split": p["split"],
                "words": p["words"],
                "text": p["text"],
                "wall_s": round(wall_s, 4),
                "audio_s": round(audio_s, 4),
                "rtf": round(rtf, 4) if rtf is not None else None,
                "sample_rate": sr,
                "peak_vram_mb": peak_mb,
                "ok": ok,
                "error": err,
            }
            q_records.append(rec)
            if (idx + 1) % 30 == 0 or idx + 1 == len(q_slice):
                print(f"[{gpu_tag}/{arm_id}] quality {idx+1}/{len(q_slice)} ok={ok}", flush=True)
        with q_path.open("w", encoding="utf-8") as f:
            for r in q_records:
                f.write(json.dumps(r) + "\n")

        # 3. Throughput & concurrency sweep (prompts p000..p015)
        tp_pool = [p["text"] for p in prompts[:16]]
        tp_path = arm_dir / "throughput_runs.jsonl"
        tp_records = []
        for c in concurrencies:
            n_req = max(8, 2 * c)
            batch_texts = [tp_pool[i % len(tp_pool)] for i in range(n_req)]
            for rep in range(1, repeats + 1):
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                unix_t0 = time.time()
                t0 = time.perf_counter()
                ok = True
                err = ""
                total_audio_s = 0.0
                req_lats: List[float] = []
                try:
                    outputs = synth_batch(batch_texts, c)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    for wav, sr, lat in outputs:
                        arr = np.asarray(wav, dtype=np.float32).squeeze()
                        if arr.ndim > 1:
                            arr = arr.mean(axis=0)
                        total_audio_s += len(arr) / float(sr)
                        req_lats.append(lat)
                except Exception as e:
                    ok = False
                    err = repr(e)
                wall_s = time.perf_counter() - t0
                unix_t1 = time.time()
                watts, n_pwr = ps.active_power(unix_t0, unix_t1)
                peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
                xrt = (total_audio_s / wall_s) if (ok and wall_s > 0) else 0.0
                rtf = (wall_s / total_audio_s) if (ok and total_audio_s > 0) else None
                j_per_min = (watts * wall_s / (total_audio_s / 60.0)) if (ok and total_audio_s > 0 and watts > 0) else None
                rec = {
                    "arm": arm_id,
                    "gpu": gpu_tag,
                    "concurrency": c,
                    "repeat": rep,
                    "n_requests": n_req,
                    "wall_s": round(wall_s, 4),
                    "total_audio_s": round(total_audio_s, 4),
                    "xrt": round(xrt, 4),
                    "rtf": round(rtf, 4) if rtf is not None else None,
                    "lat_p50_s": round(percentile(req_lats, 0.50), 4),
                    "lat_p95_s": round(percentile(req_lats, 0.95), 4),
                    "active_watts": round(watts, 2),
                    "power_samples": n_pwr,
                    "j_per_audio_min": round(j_per_min, 2) if j_per_min is not None else None,
                    "peak_vram_mb": peak_mb,
                    "ok": ok,
                    "error": err,
                }
                tp_records.append(rec)
                print(
                    f"[{gpu_tag}/{arm_id}] C={c} rep={rep} ok={ok} xRT={rec['xrt']} W={rec['active_watts']} err={err[:80]}",
                    flush=True,
                )
        with tp_path.open("w", encoding="utf-8") as f:
            for r in tp_records:
                f.write(json.dumps(r) + "\n")
