#!/usr/bin/env python3
"""Analyze Study 11 (Open TTS cost per hour of audio) from raw/ into results/*.csv and charts/*.

Run from the study folder:
    uv run --with matplotlib python harness/analyze.py
"""
import csv
import json
import math
import os
import random
import re
import statistics as st
import struct
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import spheron_chart_style as scs  # noqa: E402

GPU_PRICES = {
    "a6000": float(os.environ.get("PRICE_A6000", "0")),
    "l40s": float(os.environ.get("PRICE_L40S", "0")),
    "h100": float(os.environ.get("PRICE_H100", "0")),
}
GPU_LABELS = {
    "a6000": "1x RTX A6000 48GB",
    "l40s": "1x L40S 48GB",
    "h100": "1x H100 SXM5 80GB",
}
ARMS = [
    ("A_kokoro_82m", "Kokoro-82M"),
    ("B_chatterbox_turbo", "Chatterbox-Turbo"),
    ("C_qwen3_tts_0_6b", "Qwen3-TTS-0.6B"),
    ("D_qwen3_tts_1_7b", "Qwen3-TTS-1.7B"),
    ("E_f5_tts_v1", "F5-TTS-v1"),
    ("F_orpheus_3b", "Orpheus-3B"),
]
ARM_LABELS = dict(ARMS)
BOOT_N = 10000

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"
RESULTS.mkdir(parents=True, exist_ok=True)
CHARTS.mkdir(parents=True, exist_ok=True)


def strip_png_metadata(path: Path):
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return
    out = bytearray(data[:8])
    pos = 8
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos : pos + 12 + length]
        pos += 12 + length
        if ctype not in (b"tEXt", b"iTXt", b"zTXt", b"eXIf"):
            out.extend(chunk)
    path.write_bytes(bytes(out))


def strip_svg_metadata(path: Path):
    txt = path.read_text(encoding="utf-8")
    txt = re.sub(r"<metadata>.*?</metadata>", "", txt, flags=re.S)
    path.write_text(txt, encoding="utf-8")


def save_clean(fig, stem: Path):
    scs.save(fig, str(stem))
    strip_png_metadata(stem.with_suffix(".png"))
    strip_svg_metadata(stem.with_suffix(".svg"))


def write_csv(path: Path, rows: list):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def paired_bootstrap_ci(xs, ys, n_boot=BOOT_N, seed=0):
    diffs = [x - y for x, y in zip(xs, ys)]
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    return obs, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def verdict_wer(lo, hi):
    if hi < 0:
        return "Measurable gain"  # lower WER is better
    if lo > 0:
        return "Measurable loss"
    if lo >= -1.5 and hi <= 1.5:
        return "No measurable difference"
    return "Inconclusive"


def verdict_mos(lo, hi):
    if lo > 0:
        return "Measurable gain"  # higher UTMOS is better
    if hi < 0:
        return "Measurable loss"
    if lo >= -0.10 and hi <= 0.10:
        return "No measurable difference"
    return "Inconclusive"


def load_quality():
    rows = []
    for gpu_dir in sorted(RAW.iterdir()):
        if not gpu_dir.is_dir():
            continue
        for arm_id, _ in ARMS:
            p = gpu_dir / arm_id / "quality_scored.jsonl"
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def load_throughput():
    rows = []
    for gpu_dir in sorted(RAW.iterdir()):
        if not gpu_dir.is_dir():
            continue
        for arm_id, _ in ARMS:
            p = gpu_dir / arm_id / "throughput_runs.jsonl"
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def main():
    scs.setup()
    q_rows = load_quality()
    tp_rows = load_throughput()

    if not q_rows and not tp_rows:
        print("No raw rows found yet under raw/. Exiting cleanly.")
        return

    # 1. Utterances CSV
    utt_csv = []
    for r in q_rows:
        utt_csv.append({
            "gpu": r["gpu"],
            "arm": r["arm"],
            "model": ARM_LABELS.get(r["arm"], r["arm"]),
            "id": r["id"],
            "split": r["split"],
            "words": r["words"],
            "wall_s": r["wall_s"],
            "audio_s": r["audio_s"],
            "rtf": r["rtf"] if r["rtf"] is not None else "",
            "wer_pct": round(r["wer"] * 100.0, 3) if r.get("wer") is not None else "",
            "cer_pct": round(r["cer"] * 100.0, 3) if r.get("cer") is not None else "",
            "utmos": r["utmos"] if r.get("utmos") is not None else "",
            "rms": r.get("rms", ""),
            "peak": r.get("peak", ""),
            "fail_flag": r.get("fail_flag", ""),
            "text": r["text"],
            "transcript": r.get("transcript", ""),
        })
    write_csv(RESULTS / "utterances.csv", utt_csv)

    # 2. Quality summary (primary quality GPU: l40s if present, else first available)
    q_gpus = sorted({r["gpu"] for r in q_rows})
    primary_gpu = "l40s" if "l40s" in q_gpus else (q_gpus[0] if q_gpus else None)
    q_summary = []
    if primary_gpu:
        for arm_id, label in ARMS:
            for split in ("all", "clean", "hard_norm"):
                sub = [
                    r for r in q_rows
                    if r["gpu"] == primary_gpu and r["arm"] == arm_id and (split == "all" or r["split"] == split)
                ]
                if not sub:
                    continue
                ok_sub = [r for r in sub if r.get("fail_flag") == "ok"]
                mos_vals = [r["utmos"] for r in sub if r.get("utmos") is not None]
                wer_vals = [r["wer"] * 100.0 for r in sub if r.get("wer") is not None]
                cer_vals = [r["cer"] * 100.0 for r in sub if r.get("cer") is not None]
                rtfs = [r["rtf"] for r in sub if r.get("rtf") is not None and r["rtf"] > 0]
                walls = [r["wall_s"] for r in sub if r.get("wall_s") is not None]
                total_words = sum(r["words"] for r in sub)
                weighted_wer = (sum(r["wer"] * r["words"] for r in sub if r.get("wer") is not None) / total_words * 100.0) if total_words else 0.0
                q_summary.append({
                    "gpu": primary_gpu,
                    "arm": arm_id,
                    "model": label,
                    "split": split,
                    "n": len(sub),
                    "ok_count": len(ok_sub),
                    "fail_count": len(sub) - len(ok_sub),
                    "fail_rate_pct": round((len(sub) - len(ok_sub)) / len(sub) * 100.0, 2),
                    "mean_wer_pct": round(st.mean(wer_vals), 3) if wer_vals else "",
                    "word_weighted_wer_pct": round(weighted_wer, 3),
                    "mean_cer_pct": round(st.mean(cer_vals), 3) if cer_vals else "",
                    "utmos_mean": round(st.mean(mos_vals), 4) if mos_vals else "",
                    "utmos_median": round(st.median(mos_vals), 4) if mos_vals else "",
                    "rtf_median": round(st.median(rtfs), 4) if rtfs else "",
                    "wall_s_median": round(st.median(walls), 4) if walls else "",
                    "audio_s_total": round(sum(r["audio_s"] for r in sub), 2),
                })
    write_csv(RESULTS / "quality_summary.csv", q_summary)

    # 3. Paired bootstrap vs Kokoro-82M (and Qwen3-TTS 1.7B vs 0.6B)
    paired_rows = []
    if primary_gpu:
        by_arm_id = {
            arm_id: {r["id"]: r for r in q_rows if r["gpu"] == primary_gpu and r["arm"] == arm_id}
            for arm_id, _ in ARMS
        }
        contrasts = [(a, "A_kokoro_82m") for a, _ in ARMS[1:]] + [("D_qwen3_tts_1_7b", "C_qwen3_tts_0_6b")]
        for arm_x, arm_y in contrasts:
            mx, my = by_arm_id.get(arm_x, {}), by_arm_id.get(arm_y, {})
            if not mx or not my:
                continue
            for split in ("all", "clean", "hard_norm"):
                ids = sorted(
                    k for k in mx.keys() & my.keys()
                    if (split == "all" or mx[k]["split"] == split)
                    and mx[k].get("wer") is not None and my[k].get("wer") is not None
                )
                if not ids:
                    continue
                wx = [mx[k]["wer"] * 100.0 for k in ids]
                wy = [my[k]["wer"] * 100.0 for k in ids]
                w_diff, w_lo, w_hi = paired_bootstrap_ci(wx, wy)
                paired_rows.append({
                    "gpu": primary_gpu,
                    "arm": arm_x,
                    "model": ARM_LABELS[arm_x],
                    "baseline": arm_y,
                    "baseline_model": ARM_LABELS[arm_y],
                    "split": split,
                    "metric": "wer_pp",
                    "n_paired": len(ids),
                    "arm_mean": round(st.mean(wx), 3),
                    "baseline_mean": round(st.mean(wy), 3),
                    "delta": round(w_diff, 3),
                    "ci95_lo": round(w_lo, 3),
                    "ci95_hi": round(w_hi, 3),
                    "verdict": verdict_wer(w_lo, w_hi),
                })

                m_ids = [k for k in ids if mx[k].get("utmos") is not None and my[k].get("utmos") is not None]
                if m_ids:
                    ux = [mx[k]["utmos"] for k in m_ids]
                    uy = [my[k]["utmos"] for k in m_ids]
                    u_diff, u_lo, u_hi = paired_bootstrap_ci(ux, uy)
                    paired_rows.append({
                        "gpu": primary_gpu,
                        "arm": arm_x,
                        "model": ARM_LABELS[arm_x],
                        "baseline": arm_y,
                        "baseline_model": ARM_LABELS[arm_y],
                        "split": split,
                        "metric": "utmos",
                        "n_paired": len(m_ids),
                        "arm_mean": round(st.mean(ux), 4),
                        "baseline_mean": round(st.mean(uy), 4),
                        "delta": round(u_diff, 4),
                        "ci95_lo": round(u_lo, 4),
                        "ci95_hi": round(u_hi, 4),
                        "verdict": verdict_mos(u_lo, u_hi),
                    })
    write_csv(RESULTS / "paired_vs_kokoro.csv", paired_rows)

    # 4. Throughput runs & summary
    tp_clean = []
    grouped_tp = defaultdict(list)
    for r in tp_rows:
        price = GPU_PRICES.get(r["gpu"], 0.0)
        usd_hr = (price / r["xrt"]) if (r["ok"] and r["xrt"] > 0 and price > 0) else ""
        row_out = {
            "gpu": r["gpu"],
            "gpu_label": GPU_LABELS.get(r["gpu"], r["gpu"]),
            "arm": r["arm"],
            "model": ARM_LABELS.get(r["arm"], r["arm"]),
            "concurrency": r["concurrency"],
            "repeat": r["repeat"],
            "n_requests": r["n_requests"],
            "wall_s": r["wall_s"],
            "total_audio_s": r["total_audio_s"],
            "xrt": r["xrt"],
            "rtf": r["rtf"] if r["rtf"] is not None else "",
            "lat_p50_s": r["lat_p50_s"],
            "lat_p95_s": r["lat_p95_s"],
            "active_watts": r["active_watts"],
            "j_per_audio_min": r["j_per_audio_min"] if r["j_per_audio_min"] is not None else "",
            "peak_vram_mb": r["peak_vram_mb"],
            "usd_per_audio_hr": round(usd_hr, 4) if usd_hr != "" else "",
            "ok": r["ok"],
            "error": r.get("error", ""),
        }
        tp_clean.append(row_out)
        grouped_tp[(r["gpu"], r["arm"], r["concurrency"])].append(r)
    write_csv(RESULTS / "throughput_runs.csv", tp_clean)

    tp_sum = []
    for (gpu, arm_id, c), grp in sorted(grouped_tp.items()):
        ok_grp = [r for r in grp if r["ok"] and r["xrt"] > 0]
        price = GPU_PRICES.get(gpu, 0.0)
        if not ok_grp:
            tp_sum.append({
                "gpu": gpu,
                "gpu_label": GPU_LABELS.get(gpu, gpu),
                "arm": arm_id,
                "model": ARM_LABELS.get(arm_id, arm_id),
                "concurrency": c,
                "ok_repeats": 0,
                "xrt_median": 0.0,
                "xrt_min": 0.0,
                "xrt_max": 0.0,
                "rtf_median": "",
                "lat_p50_s": "",
                "lat_p95_s": "",
                "active_watts": "",
                "j_per_audio_min": "",
                "peak_vram_mb": max((r["peak_vram_mb"] for r in grp), default=0.0),
                "hourly_usd": price,
                "usd_per_audio_hr": "",
                "status": grp[0].get("error", "failed")[:120],
            })
            continue
        xrts = [r["xrt"] for r in ok_grp]
        xrt_med = st.median(xrts)
        rtfs = [r["rtf"] for r in ok_grp if r["rtf"] is not None]
        watts = [r["active_watts"] for r in ok_grp if r["active_watts"] > 0]
        jmins = [r["j_per_audio_min"] for r in ok_grp if r["j_per_audio_min"] is not None]
        tp_sum.append({
            "gpu": gpu,
            "gpu_label": GPU_LABELS.get(gpu, gpu),
            "arm": arm_id,
            "model": ARM_LABELS.get(arm_id, arm_id),
            "concurrency": c,
            "ok_repeats": len(ok_grp),
            "xrt_median": round(xrt_med, 3),
            "xrt_min": round(min(xrts), 3),
            "xrt_max": round(max(xrts), 3),
            "rtf_median": round(st.median(rtfs), 4) if rtfs else "",
            "lat_p50_s": round(st.median([r["lat_p50_s"] for r in ok_grp]), 4),
            "lat_p95_s": round(st.median([r["lat_p95_s"] for r in ok_grp]), 4),
            "active_watts": round(st.median(watts), 2) if watts else "",
            "j_per_audio_min": round(st.median(jmins), 2) if jmins else "",
            "peak_vram_mb": round(max(r["peak_vram_mb"] for r in ok_grp), 1),
            "hourly_usd": price,
            "usd_per_audio_hr": round(price / xrt_med, 4) if xrt_med > 0 else "",
            "status": "ok",
        })
    write_csv(RESULTS / "throughput_summary.csv", tp_sum)

    # 5. Cost summary per (gpu, arm): C=1 vs peak concurrency
    q_lookup = {(r["arm"], r["split"]): r for r in q_summary}
    cost_rows = []
    for gpu in sorted({r["gpu"] for r in tp_sum}):
        for arm_id, label in ARMS:
            cells = [r for r in tp_sum if r["gpu"] == gpu and r["arm"] == arm_id and r["status"] == "ok"]
            if not cells:
                continue
            c1 = next((r for r in cells if r["concurrency"] == 1), cells[0])
            best = max(cells, key=lambda r: r["xrt_median"])
            q_all = q_lookup.get((arm_id, "all"), {})
            cost_rows.append({
                "gpu": gpu,
                "gpu_label": GPU_LABELS.get(gpu, gpu),
                "arm": arm_id,
                "model": label,
                "hourly_usd": GPU_PRICES.get(gpu, 0.0),
                "c1_xrt": c1["xrt_median"],
                "c1_lat_p50_s": c1["lat_p50_s"],
                "c1_usd_per_audio_hr": c1["usd_per_audio_hr"],
                "best_concurrency": best["concurrency"],
                "best_xrt": best["xrt_median"],
                "best_usd_per_audio_hr": best["usd_per_audio_hr"],
                "best_j_per_audio_min": best["j_per_audio_min"],
                "wer_pct": q_all.get("mean_wer_pct", ""),
                "utmos_mean": q_all.get("utmos_mean", ""),
                "fail_rate_pct": q_all.get("fail_rate_pct", ""),
            })
    write_csv(RESULTS / "cost_summary.csv", cost_rows)

    # 6. Charts (only when data exists)
    if q_summary and cost_rows:
        make_charts(q_summary, paired_rows, tp_sum, cost_rows, primary_gpu)


def make_charts(q_summary, paired_rows, tp_sum, cost_rows, primary_gpu):
    # Chart 1: Cost vs Quality (best $/audio-hr on primary_gpu vs UTMOS and WER)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.4))
    fig.subplots_adjust(left=0.075, right=0.965, top=0.77, bottom=0.14, wspace=0.25)
    scs.frame(
        fig,
        tag=f"SPHERON RESEARCH // STUDY 11 // {GPU_LABELS.get(primary_gpu, primary_gpu).upper()}",
        title="Open TTS cost per hour of audio vs. intelligibility and naturalness",
        subtitle="180 paired English prompts per model; best-concurrency cost at configured GPU hourly rate",
    )
    gpu_costs = {r["arm"]: r for r in cost_rows if r["gpu"] == primary_gpu}
    # Custom per-label offsets to guarantee zero clipping or overlap
    offsets_mos = {
        "A_kokoro_82m": (8, -2, "left"),
        "B_chatterbox_turbo": (-8, -12, "right"),
        "C_qwen3_tts_0_6b": (-8, 6, "right"),
        "D_qwen3_tts_1_7b": (-8, -10, "right"),
        "E_f5_tts_v1": (8, 5, "left"),
        "F_orpheus_3b": (8, -2, "left"),
    }
    offsets_wer = {
        "A_kokoro_82m": (8, 5, "left"),
        "B_chatterbox_turbo": (-8, -13, "right"),
        "C_qwen3_tts_0_6b": (-8, 2, "right"),
        "D_qwen3_tts_1_7b": (-8, -10, "right"),
        "E_f5_tts_v1": (8, 6, "left"),
        "F_orpheus_3b": (8, 4, "left"),
    }
    for idx, (arm_id, label) in enumerate(ARMS):
        c = gpu_costs.get(arm_id)
        if not c or c["best_usd_per_audio_hr"] == "" or c["utmos_mean"] == "":
            continue
        x = float(c["best_usd_per_audio_hr"])
        y1 = float(c["utmos_mean"])
        y2 = float(c["wer_pct"])
        role = "finding" if idx == 0 else ("second" if idx in (2, 3) else ("reference" if idx == 1 else "other"))
        scs.point(ax1, x, y1, role=role, size=8.5)
        scs.point(ax2, x, y2, role=role, size=8.5)
        dx1, dy1, ha1 = offsets_mos.get(arm_id, (6, 4, "left"))
        dx2, dy2, ha2 = offsets_wer.get(arm_id, (6, 4, "left"))
        ax1.annotate(label, (x, y1), xytext=(dx1, dy1), textcoords="offset points", ha=ha1, fontsize=8.2, color=scs.INK)
        ax2.annotate(label, (x, y2), xytext=(dx2, dy2), textcoords="offset points", ha=ha2, fontsize=8.2, color=scs.INK)
    ax1.set_xscale("log")
    ax2.set_xscale("log")
    ax1.set_xlim(0.0065, 0.48)
    ax2.set_xlim(0.0065, 0.48)
    ax1.set_ylim(3.05, 4.08)
    ax2.set_ylim(5.0, 19.8)
    ax1.set_xlabel("USD per hour of audio (log scale, lower is cheaper)")
    ax1.set_ylabel("UTMOSv2 naturalness MOS (higher is better)")
    ax2.set_xlabel("USD per hour of audio (log scale, lower is cheaper)")
    ax2.set_ylabel("Whisper-large-v3 WER % (lower is better)")
    scs.style_ax(ax1)
    scs.style_ax(ax2)
    save_clean(fig, CHARTS / "cost-vs-quality")

    # Chart 2: GPU tier comparison (A6000 vs L40S vs H100 $/audio-hr)
    gpus_present = [g for g in ("a6000", "l40s", "h100") if any(r["gpu"] == g for r in cost_rows)]
    if len(gpus_present) >= 2:
        fig, ax = plt.subplots(figsize=(11.0, 5.4))
        fig.subplots_adjust(left=0.075, right=0.965, top=0.73, bottom=0.16)
        scs.frame(
            fig,
            tag="SPHERON RESEARCH // STUDY 11 // A6000 VS L40S VS H100",
            title="Does an H100 make open TTS cheaper per hour of audio?",
            subtitle="Best-concurrency USD per hour of generated audio (H100 is 2.1x-3.2x costlier than each model's cheapest GPU)",
        )
        xs = np.arange(len(ARMS))
        width = 0.26
        roles = {"a6000": "second", "l40s": "finding", "h100": "reference"}
        handles = []
        for gi, g in enumerate(gpus_present):
            vals = []
            for arm_id, _ in ARMS:
                match = next((r for r in cost_rows if r["gpu"] == g and r["arm"] == arm_id), None)
                vals.append(float(match["best_usd_per_audio_hr"]) if match and match["best_usd_per_audio_hr"] != "" else 0.0)
            offset = (gi - (len(gpus_present) - 1) / 2.0) * width
            col, _ = scs.ROLE[roles[g]]
            lbl = f"{GPU_LABELS[g]}"
            bars = ax.bar(xs + offset, vals, width=width * 0.9, color=col, label=lbl, zorder=2)
            handles.append(plt.Rectangle((0, 0), 1, 1, color=col, label=lbl))
            for b, v in zip(bars, vals):
                if v > 0:
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, color=scs.INK_MUTED)
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in ARMS], rotation=8)
        ax.set_ylim(0, 0.98)
        ax.set_ylabel("USD per hour of generated audio")
        scs.style_ax(ax, zero=0)
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.068, 0.805), ncol=3, fontsize=8.5, frameon=False, labelcolor=scs.INK_MUTED)
        save_clean(fig, CHARTS / "gpu-tier-cost")

    # Chart 3: Paired bootstrap deltas vs Kokoro-82M (clean vs hard_norm)
    if paired_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.2))
        fig.subplots_adjust(left=0.16, right=0.965, top=0.75, bottom=0.14, wspace=0.26)
        scs.frame(
            fig,
            tag="SPHERON RESEARCH // STUDY 11 // PAIRED BOOTSTRAP (10,000 RESAMPLES)",
            title="Paired WER & UTMOSv2 change vs. Kokoro-82M on clean vs. hard text",
            subtitle="95% paired bootstrap intervals over 120 clean and 60 hard normalization prompts",
        )
        comp_arms = [a for a in ARMS[1:] if any(r["arm"] == a[0] and r["baseline"] == "A_kokoro_82m" for r in paired_rows)]
        for idx, (arm_id, label) in enumerate(comp_arms):
            for split, dy, role in (("clean", -0.14, "second"), ("hard_norm", 0.14, "finding")):
                rw = next((r for r in paired_rows if r["arm"] == arm_id and r["baseline"] == "A_kokoro_82m" and r["split"] == split and r["metric"] == "wer_pp"), None)
                rm = next((r for r in paired_rows if r["arm"] == arm_id and r["baseline"] == "A_kokoro_82m" and r["split"] == split and r["metric"] == "utmos"), None)
                y = idx + dy
                if rw:
                    c, m = scs.ROLE[role]
                    ax1.plot([rw["ci95_lo"], rw["ci95_hi"]], [y, y], color=c, lw=1.6)
                    ax1.plot([rw["delta"]], [y], marker=m, color=c, markersize=7, markeredgecolor=scs.SURFACE, markeredgewidth=1.4)
                if rm:
                    c, m = scs.ROLE[role]
                    ax2.plot([rm["ci95_lo"], rm["ci95_hi"]], [y, y], color=c, lw=1.6)
                    ax2.plot([rm["delta"]], [y], marker=m, color=c, markersize=7, markeredgecolor=scs.SURFACE, markeredgewidth=1.4)
        ax1.axvline(0, color=scs.AXIS, lw=1)
        ax2.axvline(0, color=scs.AXIS, lw=1)
        ax1.set_yticks(range(len(comp_arms)))
        ax1.set_yticklabels([lbl for _, lbl in comp_arms])
        ax2.set_yticks(range(len(comp_arms)))
        ax2.set_yticklabels([])
        ax1.set_xlabel("WER delta vs Kokoro-82M (pp, < 0 is better)")
        ax2.set_xlabel("UTMOSv2 delta vs Kokoro-82M (> 0 is better)")
        scs.style_ax(ax1)
        scs.style_ax(ax2)
        fig.legend(
            handles=scs.legend_handles([("Clean (120 prompts)", "second", None), ("Hard norm (60 prompts)", "finding", None)]),
            loc="upper right", bbox_to_anchor=(0.965, 0.875), ncol=2, fontsize=8.5,
        )
        save_clean(fig, CHARTS / "paired-quality-deltas")

    # Chart 4: Price-free concurrency scaling (xRT at C=1, 4, 8 across models on L40S vs H100 vs A6000)
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.4), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.965, top=0.73, bottom=0.105, wspace=0.24, hspace=0.35)
    scs.frame(
        fig,
        tag="SPHERON RESEARCH // STUDY 11 // A6000 VS L40S VS H100",
        title="Throughput (x real-time) across concurrency C=1, 4, and 8",
        subtitle="Only vLLM (Orpheus-3B) and batched Qwen3-TTS gain from concurrency; others contend or regress",
    )
    gpu_roles = [("a6000", "A6000", "second"), ("l40s", "L40S", "finding"), ("h100", "H100 SXM5", "reference")]
    for ax, (arm_id, label) in zip(axes.flat, ARMS):
        for g_key, g_lbl, role in gpu_roles:
            pts = [(r["concurrency"], float(r["xrt_median"])) for r in tp_sum if r["gpu"] == g_key and r["arm"] == arm_id and r["status"] == "ok"]
            if not pts:
                continue
            pts.sort()
            c, m = scs.ROLE[role]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=m, color=c, lw=1.6, markersize=6, markeredgecolor=scs.SURFACE, markeredgewidth=1.2, label=g_lbl)
        ax.set_title(label, fontsize=9.8, color=scs.INK, pad=6, loc="left")
        ax.set_xticks([1, 4, 8])
        ax.set_ylim(bottom=0)
        scs.style_ax(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Audio hours / GPU hour (xRT)")
    for ax in axes[1, :]:
        ax.set_xlabel("Concurrency (C)")
    fig.legend(
        handles=scs.legend_handles([("RTX A6000 48GB", "second", None), ("L40S 48GB", "finding", None), ("H100 SXM5 80GB", "reference", None)]),
        loc="upper left", bbox_to_anchor=(0.064, 0.815), ncol=3, fontsize=8.5,
    )
    save_clean(fig, CHARTS / "concurrency-scaling")

    # Chart 5: Price-free throughput vs quality (for public price-free research repo)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.4))
    fig.subplots_adjust(left=0.075, right=0.965, top=0.77, bottom=0.14, wspace=0.25)
    scs.frame(
        fig,
        tag=f"SPHERON RESEARCH // STUDY 11 // {GPU_LABELS.get(primary_gpu, primary_gpu).upper()}",
        title="Open TTS throughput (x real-time) vs. naturalness and intelligibility",
        subtitle="180 paired English prompts per model; best-concurrency throughput on 1x L40S 48GB",
    )
    for idx, (arm_id, label) in enumerate(ARMS):
        c = gpu_costs.get(arm_id)
        if not c or c["best_xrt"] == "" or c["utmos_mean"] == "":
            continue
        x = float(c["best_xrt"])
        y1 = float(c["utmos_mean"])
        y2 = float(c["wer_pct"])
        role = "finding" if idx == 0 else ("second" if idx in (2, 3) else ("reference" if idx == 1 else "other"))
        scs.point(ax1, x, y1, role=role, size=8.5)
        scs.point(ax2, x, y2, role=role, size=8.5)
        # Flip horizontal alignment since x is inverted compared to $/hr
        if arm_id == "A_kokoro_82m":
            ax1.annotate(label, (x, y1), xytext=(-8, -2), textcoords="offset points", ha="right", fontsize=8.2, color=scs.INK)
            ax2.annotate(label, (x, y2), xytext=(-8, 5), textcoords="offset points", ha="right", fontsize=8.2, color=scs.INK)
        elif arm_id == "B_chatterbox_turbo":
            ax1.annotate(label, (x, y1), xytext=(8, -10), textcoords="offset points", ha="left", fontsize=8.2, color=scs.INK)
            ax2.annotate(label, (x, y2), xytext=(8, 4), textcoords="offset points", ha="left", fontsize=8.2, color=scs.INK)
        elif arm_id == "C_qwen3_tts_0_6b":
            ax1.annotate(label, (x, y1), xytext=(8, 4), textcoords="offset points", ha="left", fontsize=8.2, color=scs.INK)
            ax2.annotate(label, (x, y2), xytext=(8, 2), textcoords="offset points", ha="left", fontsize=8.2, color=scs.INK)
        elif arm_id == "D_qwen3_tts_1_7b":
            ax1.annotate(label, (x, y1), xytext=(8, -10), textcoords="offset points", ha="left", fontsize=8.2, color=scs.INK)
            ax2.annotate(label, (x, y2), xytext=(8, -10), textcoords="offset points", ha="left", fontsize=8.2, color=scs.INK)
        else:
            ax1.annotate(label, (x, y1), xytext=(8, 4), textcoords="offset points", ha="left", fontsize=8.2, color=scs.INK)
            ax2.annotate(label, (x, y2), xytext=(8, -8), textcoords="offset points", ha="left", fontsize=8.2, color=scs.INK)
    ax1.set_xscale("log")
    ax2.set_xscale("log")
    ax1.set_xlim(2.2, 180)
    ax2.set_xlim(2.2, 180)
    ax1.set_ylim(3.05, 4.08)
    ax2.set_ylim(5.0, 19.8)
    ax1.set_xlabel("Throughput (x real-time, log scale, higher is faster)")
    ax1.set_ylabel("UTMOSv2 naturalness MOS (higher is better)")
    ax2.set_xlabel("Throughput (x real-time, log scale, higher is faster)")
    ax2.set_ylabel("Whisper-large-v3 WER % (lower is better)")
    scs.style_ax(ax1)
    scs.style_ax(ax2)
    save_clean(fig, CHARTS / "throughput-vs-quality")


if __name__ == "__main__":
    main()
