#!/usr/bin/env python3
"""Analyze Study 8 (KV cache quantization at long context) from raw/ into results/*.csv and charts/*.

Run from the study folder:
    uv run --with matplotlib python harness/analyze.py
"""
import csv
import datetime as dt
import json
import os
import random
import re
import statistics as st
import struct
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spheron_chart_style as sc  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

BOOT_N = 10000
MARGIN_PTS = -5.0

ARMS_META = [
    ("Q14-BF16",    "Qwen3-14B-FP8",       "vLLM 0.35.0",   "BF16",  "Q14-BF16"),
    ("Q14-FP8",     "Qwen3-14B-FP8",       "vLLM 0.35.0",   "FP8",   "Q14-BF16"),
    ("Q14-NVFP4",   "Qwen3-14B-FP8",       "vLLM 0.35.0",   "NVFP4", "Q14-BF16"),
    ("Q14-SG-BF16", "Qwen3-14B-FP8",       "SGLang 1.0.0",  "BF16",  "Q14-SG-BF16"),
    ("Q14-SG-FP8",  "Qwen3-14B-FP8",       "SGLang 1.0.0",  "FP8",   "Q14-SG-BF16"),
    ("G26-BF16",    "Gemma-4-26B-A4B-FP8", "vLLM 0.35.0",   "BF16",  "G26-BF16"),
    ("G26-FP8",     "Gemma-4-26B-A4B-FP8", "vLLM 0.35.0",   "FP8",   "G26-BF16"),
    ("G26-NVFP4",   "Gemma-4-26B-A4B-FP8", "vLLM 0.35.0",   "NVFP4", "G26-BF16"),
    ("Q27-BF16",    "Qwen3.8-27B-FP8",     "vLLM 0.35.0",   "BF16",  "Q27-BF16"),
    ("Q27-FP8",     "Qwen3.8-27B-FP8",     "vLLM 0.35.0",   "FP8",   "Q27-BF16"),
    ("Q27-NVFP4",   "Qwen3.8-27B-FP8",     "vLLM 0.35.0",   "NVFP4", "Q27-BF16"),
]


def strip_png_chunks(path: Path):
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    out = bytearray(data[:8])
    pos = 8
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        chunk = data[pos:pos + 12 + length]
        if ctype not in (b"tEXt", b"iTXt", b"zTXt", b"eXIf"):
            out.extend(chunk)
        pos += 12 + length
    path.write_bytes(bytes(out))


def strip_svg_metadata(path: Path):
    txt = path.read_text(encoding="utf-8")
    txt = re.sub(r"<metadata>.*?</metadata>", "", txt, flags=re.S)
    path.write_text(txt, encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def paired_bootstrap_ci(vals_x, vals_y, n_boot=BOOT_N, seed=0):
    diffs = [x - y for x, y in zip(vals_x, vals_y)]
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


def parse_server_capacity(arm: str, engine: str) -> tuple[str, int, str]:
    log_p = Path(f"raw/{arm}/logs/server.log")
    status_p = Path(f"raw/{arm}/status.txt")
    status = status_p.read_text().strip().replace("STATUS=", "") if status_p.exists() else "MISSING"
    if not log_p.exists():
        return status, 0, "none"
    txt = log_p.read_text(errors="ignore")
    kv_tokens = 0
    m = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", txt)
    if m:
        kv_tokens = int(m.group(1).replace(",", ""))
    else:
        m2 = re.search(r"KV Cache is allocated\..*?#tokens:\s*(\d+)", txt)
        if m2:
            kv_tokens = int(m2.group(1))
    backend = "unknown"
    if "SGLang" in engine:
        if "Use flashinfer backend by default" in txt or "'attention_backend': 'flashinfer'" in txt:
            backend = "FlashInfer"
    else:
        if "TRITON_ATTN [kv_cache=" in txt:
            backend = "Triton"
        elif "GDN_ATTN" in txt and "FLASHINFER [kv_cache=" in txt:
            backend = "GDN + FlashInfer"
        elif "FLASHINFER [kv_cache=" in txt:
            backend = "FlashInfer"
        elif "FLASH_ATTN [kv_cache=" in txt:
            backend = "FlashAttention"
    return status, kv_tokens, backend


def load_power(arm: str):
    p = Path(f"raw/{arm}/logs/power.csv")
    if not p.exists():
        return []
    samples = []
    for line in p.read_text().splitlines():
        if not line.strip() or line.startswith("timestamp"):
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            t = dt.datetime.strptime(parts[0][:19], "%Y/%m/%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()
            watts = float(parts[1])
            util = float(parts[2])
            samples.append((t, watts, util))
        except Exception:
            continue
    return samples


def load_windows(arm: str):
    p = Path(f"raw/{arm}/bench/windows.csv")
    if not p.exists():
        return {}
    wins = defaultdict(dict)
    for line in p.read_text().splitlines():
        parts = line.strip().split(",")
        if len(parts) != 5:
            continue
        bucket, c, rep, edge, ts = parts
        wins[(bucket, int(c), int(rep))][edge] = float(ts)
    return wins


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("charts", exist_ok=True)

    # 1. Capacity table
    cap_rows = []
    kv_by_arm = {}
    for arm, model, engine, kv, base in ARMS_META:
        if not Path(f"raw/{arm}").exists():
            continue
        status, kv_tokens, backend = parse_server_capacity(arm, engine)
        kv_by_arm[arm] = kv_tokens
        load_p = Path(f"raw/{arm}/load_seconds.txt")
        load_s = round(float(load_p.read_text().strip()), 2) if load_p.exists() else None
        base_tok = kv_by_arm.get(base, 0)
        ratio = round(kv_tokens / base_tok, 3) if (kv_tokens > 0 and base_tok > 0) else None
        cap_rows.append({
            "arm": arm,
            "model": model,
            "engine": engine,
            "kv_dtype": kv,
            "status": status,
            "kv_tokens": kv_tokens,
            "kv_ratio_vs_bf16": ratio if ratio is not None else "",
            "max_128k_slots": kv_tokens // 131072 if kv_tokens > 0 else 0,
            "max_128k_exact": round(kv_tokens / 131072.0, 2) if kv_tokens > 0 else 0.0,
            "attention_backend": backend,
            "load_seconds": load_s if load_s is not None else "",
        })
    write_csv("results/capacity.csv", cap_rows)

    # 2. Load eval rollouts
    rollout_rows = []
    arm_items = {}
    for arm, model, engine, kv, base in ARMS_META:
        ep = Path(f"raw/{arm}/evals/results.jsonl")
        if not ep.exists():
            continue
        seen = {}
        for line in ep.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error") is not None:
                continue
            seen[r["item_id"]] = r
        arm_items[arm] = seen
        for r in seen.values():
            rollout_rows.append({
                "arm": arm,
                "model": model,
                "engine": engine,
                "kv_dtype": kv,
                "item_id": r["item_id"],
                "task": r["task"],
                "length_bucket": r["length_bucket"],
                "prompt_tokens": r.get("prompt_tokens") or r.get("prompt_tokens_est") or 0,
                "completion_tokens": r.get("completion_tokens") or 0,
                "latency_s": r.get("latency_s") or 0.0,
                "finish_reason": r.get("finish_reason") or "",
                "correct": int(r["correct"]),
                "score": float(r["score"]),
            })
    write_csv("results/rollouts.csv", rollout_rows)

    # 3. Accuracy summary by (arm, length_bucket, task) + pooled buckets
    acc_rows = []
    for arm, model, engine, kv, base in ARMS_META:
        items = arm_items.get(arm)
        if not items:
            continue
        by_group = defaultdict(list)
        for r in items.values():
            by_group[(r["length_bucket"], r["task"])].append(r)
            if r["length_bucket"] in ("32k", "128k"):
                by_group[(r["length_bucket"], "RULER_POOLED")].append(r)
        for (bucket, task), rs in sorted(by_group.items()):
            n = len(rs)
            acc = 100.0 * sum(r["correct"] for r in rs) / n
            sc_pct = 100.0 * sum(r["score"] for r in rs) / n
            ptok = sum((r.get("prompt_tokens") or r.get("prompt_tokens_est") or 0) for r in rs) / n
            lat = sum((r.get("latency_s") or 0.0) for r in rs) / n
            acc_rows.append({
                "arm": arm,
                "model": model,
                "engine": engine,
                "kv_dtype": kv,
                "length_bucket": bucket,
                "task": task,
                "n_items": n,
                "accuracy_pct": round(acc, 2),
                "mean_score_pct": round(sc_pct, 2),
                "mean_prompt_tokens": round(ptok, 1),
                "mean_latency_s": round(lat, 3),
            })
    write_csv("results/accuracy.csv", acc_rows)

    # 4. Pre-registered paired bootstrap contrasts vs BF16
    paired_rows = []
    for arm, model, engine, kv, base in ARMS_META:
        if arm == base or arm not in arm_items or base not in arm_items:
            continue
        cur = arm_items[arm]
        ref = arm_items[base]
        for ep_name, filt, use_score in [
            ("RULER-32K", lambda r: r["length_bucket"] == "32k", False),
            ("RULER-128K", lambda r: r["length_bucket"] == "128k", False),
            ("MRCR-8needle-sim", lambda r: r["task"] == "mrcr_8needle", True),
            ("MRCR-8needle-pass70", lambda r: r["task"] == "mrcr_8needle", False),
        ]:
            common_ids = sorted(k for k in cur if k in ref and filt(cur[k]))
            if not common_ids:
                continue
            vx = [100.0 * (cur[k]["score"] if use_score else cur[k]["correct"]) for k in common_ids]
            vy = [100.0 * (ref[k]["score"] if use_score else ref[k]["correct"]) for k in common_ids]
            diff, lo, hi = paired_bootstrap_ci(vx, vy)
            if hi < 0.0:
                verdict = "Measurable loss"
            elif lo > MARGIN_PTS:
                verdict = "No measurable loss"
            else:
                verdict = "Inconclusive"
            paired_rows.append({
                "arm": arm,
                "baseline_arm": base,
                "model": model,
                "engine": engine,
                "kv_dtype": kv,
                "endpoint": ep_name,
                "n_paired": len(common_ids),
                "baseline_pct": round(sum(vy) / len(vy), 2),
                "arm_pct": round(sum(vx) / len(vx), 2),
                "delta_pts": round(diff, 2),
                "ci95_lo": round(lo, 2),
                "ci95_hi": round(hi, 2),
                "verdict": verdict,
            })
    write_csv("results/paired_vs_bf16.csv", paired_rows)

    # 5. Throughput runs and price-free summary
    run_rows = []
    sum_rows = []
    for arm, model, engine, kv, base in ARMS_META:
        bdir = Path(f"raw/{arm}/bench")
        if not bdir.exists():
            continue
        pwr = load_power(arm)
        wins = load_windows(arm)
        grouped = defaultdict(list)
        for jf in sorted(bdir.glob("*.json")):
            d = json.loads(jf.read_text())
            if d.get("completed", 0) == 0:
                continue
            m = re.match(r"(\d+k)_c(\d+)_r(\d+)\.json", jf.name)
            if not m:
                continue
            bucket, c, rep = m.group(1), int(m.group(2)), int(m.group(3))
            pre = float(d.get("preemptions", 0.0))
            if arm == "Q14-FP8" and bucket == "32k" and pre == 9.0 * d["num_prompts"]:
                # Pre-fix Prometheus histogram regex matched 9 request_num_preemptions_bucket lines; server.log confirms 0 preemptions
                pre = 0.0
            w = wins.get((bucket, c, rep), {})
            watts = None
            if pwr and "start" in w and "end" in w:
                active = [pw for (t, pw, u) in pwr if w["start"] - 1.0 <= t <= w["end"] + 1.0 and u > 5.0]
                if active:
                    watts = st.mean(active)
            dur = float(d.get("duration") or 0.0)
            tin = float(d.get("total_input_tokens") or 0.0)
            tout = float(d.get("total_output_tokens") or 0.0)
            j_1k_in = (watts * dur / (tin / 1000.0)) if (watts and tin > 0) else None
            j_out = (watts * dur / tout) if (watts and tout > 0) else None
            row = {
                "arm": arm,
                "model": model,
                "engine": engine,
                "kv_dtype": kv,
                "bucket": bucket,
                "input_len": d["input_len"],
                "output_len": d["output_len"],
                "concurrency": c,
                "repeat": rep,
                "completed": d["completed"],
                "failed": d["failed"],
                "duration_s": round(dur, 3),
                "input_throughput": d["input_throughput"],
                "output_throughput": d["output_throughput"],
                "median_ttft_ms": d["median_ttft_ms"],
                "p95_ttft_ms": d["p95_ttft_ms"],
                "median_tpot_ms": d["median_tpot_ms"],
                "preemptions": round(pre, 1),
                "active_watts": round(watts, 1) if watts is not None else "",
                "j_per_1k_prompt_tok": round(j_1k_in, 2) if j_1k_in is not None else "",
                "j_per_out_tok": round(j_out, 3) if j_out is not None else "",
            }
            run_rows.append(row)
            grouped[(bucket, d["input_len"], d["output_len"], c)].append(row)

        for (bucket, inl, outl, c), rs in sorted(grouped.items()):
            in_tps = st.median(r["input_throughput"] for r in rs)
            out_tps = st.median(r["output_throughput"] for r in rs)
            tot_tps = in_tps + out_tps
            ws = [r["active_watts"] for r in rs if r["active_watts"] != ""]
            j1k = [r["j_per_1k_prompt_tok"] for r in rs if r["j_per_1k_prompt_tok"] != ""]
            jo = [r["j_per_out_tok"] for r in rs if r["j_per_out_tok"] != ""]
            sum_rows.append({
                "arm": arm,
                "model": model,
                "engine": engine,
                "kv_dtype": kv,
                "bucket": bucket,
                "input_len": inl,
                "output_len": outl,
                "concurrency": c,
                "repeats": len(rs),
                "median_input_tok_s": round(in_tps, 1),
                "median_output_tok_s": round(out_tps, 1),
                "median_ttft_ms": round(st.median(r["median_ttft_ms"] for r in rs), 1),
                "p95_ttft_ms": round(st.median(r["p95_ttft_ms"] for r in rs), 1),
                "median_tpot_ms": round(st.median(r["median_tpot_ms"] for r in rs), 2),
                "preemptions": round(st.median(r["preemptions"] for r in rs), 1),
                "active_watts": round(st.mean(ws), 1) if ws else "",
                "j_per_1k_prompt_tok": round(st.mean(j1k), 2) if j1k else "",
                "j_per_out_tok": round(st.mean(jo), 3) if jo else "",
            })
    write_csv("results/throughput_runs.csv", run_rows)
    write_csv("results/throughput_summary.csv", sum_rows)

    # 6. Build Spheron-styled charts
    sc.setup()

    # Chart 1: Paired retrieval delta vs BF16 KV (RULER-128K & MRCR-8needle-sim)
    fig, ax = plt.subplots(figsize=(10.6, 5.8), dpi=160)
    fig.subplots_adjust(left=0.19, right=0.86, top=0.77, bottom=0.18)
    sc.frame(
        fig,
        tag="STUDY 8 // LONG-CONTEXT KV QUANTIZATION (PAIRED BOOTSTRAP 95% CI)",
        title="Accuracy change vs. BF16 KV cache at 128K context",
        subtitle="Paired difference in percentage points (10,000 bootstrap resamples). Non-inferiority margin at -5.0 pts.",
    )
    plot_eps = [r for r in paired_rows if r["endpoint"] in ("RULER-128K", "MRCR-8needle-sim")]
    arms_order = list(dict.fromkeys(r["arm"] for r in plot_eps))
    y_pos = list(range(len(arms_order)))
    ax.axvline(0.0, color=sc.AXIS, linewidth=1.0, zorder=1)
    ax.axvline(MARGIN_PTS, color=sc.SKY, linestyle="--", linewidth=1.0, alpha=0.65, zorder=1)
    ax.text(MARGIN_PTS - 0.3, -0.55, "-5 pt margin", color=sc.SKY, fontsize=8, ha="right", va="bottom")
    for idx, arm_id in enumerate(arms_order):
        for ep, offset, role in [("RULER-128K", -0.15, "finding"), ("MRCR-8needle-sim", 0.15, "second")]:
            hit = [r for r in plot_eps if r["arm"] == arm_id and r["endpoint"] == ep]
            if not hit:
                continue
            r = hit[0]
            c, m = sc.ROLE[role]
            y = idx + offset
            ax.plot([r["ci95_lo"], r["ci95_hi"]], [y, y], color=c, linewidth=1.8, zorder=2)
            ax.plot([r["delta_pts"]], [y], marker=m, markersize=7.5, color=c, markeredgecolor=sc.SURFACE, markeredgewidth=1.6, zorder=3)
            ax.text(r["ci95_hi"] + 0.45, y, f"{r['delta_pts']:+.1f}", color=c, fontsize=8, va="center", ha="left")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(arms_order)
    ax.set_ylim(-0.7, len(arms_order) - 0.3)
    ax.invert_yaxis()
    ax.set_xlim(-17.5, 13.5)
    ax.set_xlabel("Delta vs. matched BF16 KV baseline (percentage points)")
    ax.grid(axis="x", color=sc.GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    fig.legend(
        handles=sc.legend_handles([("RULER 128K (100 paired items)", "finding", None), ("OpenAI MRCR 8-needle similarity (40 paired items)", "second", None)]),
        loc="lower center", ncol=2, bbox_to_anchor=(0.52, 0.02),
    )
    sc.save(fig, "charts/retrieval_vs_bf16")

    # Chart 2: KV token capacity & 128K slots
    valid_cap = [r for r in cap_rows if r["kv_tokens"] > 0 and r["engine"] == "vLLM 0.35.0"]
    fig, ax = plt.subplots(figsize=(10.6, 5.2), dpi=160)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.77, bottom=0.20)
    sc.frame(
        fig,
        tag="STUDY 8 // SINGLE-GPU 96 GB VRAM KV POOL CAPACITY",
        title="Concurrent 128K-token user slots unlocked by KV quantization",
        subtitle="vLLM 0.35.0 reported GPU KV cache capacity divided by 131,072 on 1x RTX PRO 6000 (96 GB).",
    )
    sc.style_ax(ax)
    xs = list(range(len(valid_cap)))
    vals = [r["max_128k_exact"] for r in valid_cap]
    cols = [sc.BLUE if r["kv_dtype"] == "NVFP4" else (sc.SKY if r["kv_dtype"] == "FP8" else sc.WHITE) for r in valid_cap]
    bars = ax.bar(xs, vals, width=0.58, color=cols, edgecolor=sc.SURFACE, linewidth=1.0, zorder=3)
    for b, r in zip(bars, valid_cap):
        h = b.get_height()
        ratio_s = f"{r['kv_ratio_vs_bf16']:.2f}x BF16" if r["kv_ratio_vs_bf16"] != "" else "baseline"
        ax.text(b.get_x() + b.get_width() / 2, h + 0.5, f"{h:.1f} slots\n({ratio_s})", ha="center", va="bottom", fontsize=7.8, color=sc.INK)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["arm"] for r in valid_cap], rotation=18, ha="right")
    ax.set_ylabel("Max 128K-token slots (KV tokens / 131,072)")
    ax.set_ylim(0, max(vals) * 1.24)
    sc.save(fig, "charts/kv_capacity_128k_slots")

    # Chart 3: 32K & 128K throughput + TTFT p95
    b32 = [r for r in sum_rows if r["bucket"] == "32k"]
    b128 = [r for r in sum_rows if r["bucket"] == "128k"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.0), dpi=160)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.75, bottom=0.22, wspace=0.24)
    sc.frame(
        fig,
        tag="STUDY 8 // LONG-CONTEXT SPEED SWEEP (32K & 128K)",
        title="Prefill throughput across concurrency (32K) and 128K stress",
        subtitle="32,768 in / 256 out (left) and 126,976 in / 128 out (right), prefix cache disabled, 1x RTX PRO 6000.",
    )
    for ax in (ax1, ax2):
        sc.style_ax(ax)
    for arm in dict.fromkeys(r["arm"] for r in b32):
        rs = sorted([r for r in b32 if r["arm"] == arm], key=lambda x: x["concurrency"])
        kv = rs[0]["kv_dtype"]
        role = "finding" if kv == "NVFP4" else ("second" if kv == "FP8" else "reference")
        c, m = sc.ROLE[role]
        ls = "-" if arm.startswith("Q14") else "--"
        ax1.plot([r["concurrency"] for r in rs], [r["median_input_tok_s"] for r in rs], marker=m, color=c, linestyle=ls, linewidth=1.8, markersize=6, label=arm)
    for arm in dict.fromkeys(r["arm"] for r in b128):
        rs = sorted([r for r in b128 if r["arm"] == arm], key=lambda x: x["concurrency"])
        kv = rs[0]["kv_dtype"]
        role = "finding" if kv == "NVFP4" else ("second" if kv == "FP8" else "reference")
        c, m = sc.ROLE[role]
        ls = "-" if arm.startswith("Q14") else "--"
        ax2.plot([r["concurrency"] for r in rs], [r["median_input_tok_s"] for r in rs], marker=m, color=c, linestyle=ls, linewidth=1.8, markersize=6, label=arm)
    ax1.set_title("32K prompts (32,768 in / 256 out)", fontsize=10, color=sc.INK, pad=8)
    ax1.set_xlabel("Concurrency")
    ax1.set_ylabel("Input throughput (tok/s)")
    ax1.set_xticks([1, 4, 8, 16])
    ax2.set_title("128K prompts (126,976 in / 128 out)", fontsize=10, color=sc.INK, pad=8)
    ax2.set_xlabel("Concurrency")
    ax2.set_ylabel("Input throughput (tok/s)")
    ax2.set_xticks([1, 2, 4])
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.52, 0.015))
    sc.save(fig, "charts/longctx_throughput_and_ttft")

    # Chart 4: 128K per-task exact retrieval across architectures
    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=160)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.75, bottom=0.22)
    sc.frame(
        fig,
        tag="STUDY 8 // WHERE 4-BIT KV BREAKS AT 128K CONTEXT",
        title="128K retrieval accuracy by task: BF16 vs. FP8 vs. NVFP4 KV cache",
        subtitle="Qwen3-14B (dense full attn + YaRN), Gemma-4-26B-A4B (5:1 sliding/global), Qwen3.8-27B (hybrid linear+full).",
    )
    sc.style_ax(ax)
    tasks_128k = [
        ("niah_multikey_3", "128k", "Multi-Key UUID"),
        ("niah_multivalue", "128k", "Multi-Value (4x)"),
        ("ruler_qa_hotpot", "128k", "HotpotQA"),
        ("ruler_vt", "128k", "Var Tracking"),
        ("mrcr_8needle", "64k_124k", "MRCR 8-Needle (sim)"),
    ]
    acc_lookup = {(r["arm"], r["length_bucket"], r["task"]): r for r in acc_rows}
    models_groups = [
        ("Q14", "Qwen3-14B"),
        ("G26", "Gemma-4-26B"),
        ("Q27", "Qwen3.8-27B"),
    ]
    x_ticks = []
    x_labels = []
    pos = 0
    for task_id, bucket, tlabel in tasks_128k:
        for mprefix, mshort in models_groups:
            for kv, role, dx in [("BF16", "reference", -0.18), ("FP8", "second", 0.0), ("NVFP4", "finding", 0.18)]:
                arm_id = f"{mprefix}-{kv}"
                rec = acc_lookup.get((arm_id, bucket, task_id))
                if not rec:
                    continue
                val = rec["mean_score_pct"] if task_id == "mrcr_8needle" else rec["accuracy_pct"]
                c, m = sc.ROLE[role]
                ax.plot([pos + dx], [val], marker=m, markersize=7.2, color=c, markeredgecolor=sc.SURFACE, markeredgewidth=1.4, zorder=3)
            x_ticks.append(pos)
            x_labels.append(f"{mshort}\n{tlabel}")
            pos += 1
        if task_id != tasks_128k[-1][0]:
            ax.axvline(pos - 0.5, color=sc.GRID, linewidth=1.0, zorder=1)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Score / Accuracy (%)")
    ax.set_ylim(-4, 108)
    fig.legend(
        handles=sc.legend_handles([("BF16 KV", "reference", None), ("FP8 KV", "second", None), ("NVFP4 KV", "finding", None)]),
        loc="lower center", ncol=3, bbox_to_anchor=(0.52, 0.01),
    )
    sc.save(fig, "charts/accuracy_128k_by_task")

    for p in Path("charts").glob("*.png"):
        strip_png_chunks(p)
    for p in Path("charts").glob("*.svg"):
        strip_svg_metadata(p)
    print("Analysis complete.")


if __name__ == "__main__":
    main()
