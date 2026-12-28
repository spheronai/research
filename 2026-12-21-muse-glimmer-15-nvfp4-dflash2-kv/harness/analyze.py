#!/usr/bin/env python3
"""Analyze Study 10 (Muse-Glimmer-1.5-30B BF16 vs QAD NVFP4 vs GGUF Q4_K, Hybrid KV, and DFlash-2).

Reads raw/ into tidy CSVs in results/ and Spheron-styled SVG+PNG charts in charts/,
stripping all PNG metadata chunks and SVG metadata blocks.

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
import matplotlib.pyplot as plt  # noqa: E402
import spheron_chart_style as S  # noqa: E402

PRICE = 0.0  # scrubbed for public price-free copy  # USD/h, 1x RTX PRO 6000 Blackwell Dedicated, 21 Dec 2026
ARMS = {
    "A_bf16": "BF16 (SGLang)",
    "B_nvfp4": "NVFP4 (SGLang)",
    "C_nvfp4_kv4": "NVFP4 + Hybrid NVFP4 KV (SGLang)",
    "D_gguf_q4k": "INT4-Q4_K (llama.cpp)",
}
THINKING_ARMS = ["A_bf16", "B_nvfp4", "C_nvfp4_kv4", "D_gguf_q4k"]
LONGCTX_ARMS = ["B_nvfp4", "C_nvfp4_kv4"]
BENCHMARKS = ["aime60", "lcb_v6", "mmlu_pro_hard"]
BENCH_LABELS = {
    "aime60": "AIME 24+25 (k=2)",
    "lcb_v6": "LiveCodeBench v6",
    "mmlu_pro_hard": "MMLU-Pro Hard-393",
}
MARGIN_PTS = -5.0
TPOT_MAX_MS, TTFT_P95_MAX_MS = 50.0, 2000.0
BOOT_N = 10000

os.makedirs("results", exist_ok=True)
os.makedirs("charts", exist_ok=True)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def strip_png_metadata(path: str):
    raw = Path(path).read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        return
    out = bytearray(raw[:8])
    pos = 8
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        if ctype not in (b"tEXt", b"iTXt", b"zTXt", b"eXIf"):
            out.extend(raw[pos:chunk_end])
        pos = chunk_end
    Path(path).write_bytes(bytes(out))


def strip_svg_metadata(path: str):
    txt = Path(path).read_text(encoding="utf-8")
    txt = re.sub(r"<metadata>.*?</metadata>", "", txt, flags=re.S)
    Path(path).write_text(txt, encoding="utf-8")


def save_clean(fig, stem):
    S.save(fig, stem)
    strip_png_metadata(f"{stem}.png")
    strip_svg_metadata(f"{stem}.svg")


def load_eval(arm, bench):
    p = Path(f"raw/{arm}/evals/{bench}.jsonl")
    if not p.exists():
        return []
    rows, seen = [], set()
    with open(p, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("finish_reason") == "api_error" or r.get("error"):
                continue
            k = (r.get("problem_id") or r.get("item_id"), int(r.get("run_idx", 0)))
            if k not in seen:
                seen.add(k)
                rows.append(r)
    return rows


def paired_bootstrap_ci(vals_x, vals_y, n_boot=BOOT_N, seed=0):
    diffs = [x - y for x, y in zip(vals_x, vals_y)]
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    boots.sort()
    return obs, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def paired_ratio_bootstrap_ci(vals_x, vals_y, n_boot=BOOT_N, seed=0):
    n = len(vals_x)
    if n == 0 or sum(vals_y) == 0:
        return 1.0, 1.0, 1.0
    obs = sum(vals_x) / sum(vals_y)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sx = sy = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            sx += vals_x[idx]
            sy += vals_y[idx]
        boots.append(sx / sy if sy > 0 else 1.0)
    boots.sort()
    return obs, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def verdict_from_ci(lo_pts, hi_pts):
    if hi_pts < 0.0:
        return "measurable_loss"
    if lo_pts > MARGIN_PTS:
        return "no_measurable_loss"
    return "inconclusive"


def parse_power_log(arm):
    p = Path(f"raw/{arm}/logs/power.csv")
    if not p.exists():
        return []
    samples = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("timestamp"):
                continue
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                ts = (
                    dt.datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f")
                    .replace(tzinfo=dt.timezone.utc)
                    .timestamp()
                )
                watts = float(parts[1])
                util = float(parts[2])
                samples.append((ts, watts, util))
            except Exception:
                continue
    return samples


def parse_bench_windows(arm):
    p = Path(f"raw/{arm}/logs/bench_windows.txt")
    windows = {}
    if not p.exists():
        return windows
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        kv = dict(tok.split("=", 1) for tok in line.split() if "=" in tok)
        kind = line.split()[0]
        if kind == "serve":
            windows[("serve", kv["sub"], int(kv["c"]), int(kv["r"]))] = (float(kv["t0"]), float(kv["t1"]))
        elif kind in ("lctx_32k", "lctx_128k"):
            windows[(kind, int(kv["c"]), int(kv["r"]))] = (float(kv["t0"]), float(kv["t1"]))
    return windows


def active_power_in_window(samples, t0, t1):
    win = [w for ts, w, u in samples if t0 <= ts <= t1 and u > 5.0]
    if not win:
        win = [w for ts, w, _ in samples if t0 <= ts <= t1]
    return st.mean(win) if win else 0.0


def parse_kv_capacity(arm):
    for cand in sorted(Path(f"raw/{arm}/logs").glob("server_none_*.log")):
        txt = cand.read_text(errors="ignore")
        m = re.search(r"#tokens:\s*(\d+)", txt)
        if m:
            return int(m.group(1))
        m2 = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", txt)
        if m2:
            return int(m2.group(1).replace(",", ""))
    return 0


def analyze_quality():
    rollouts_rows = []
    quality_rows = []
    paired_rows = []
    arm_bench_data = {}

    for arm in THINKING_ARMS:
        for bench in BENCHMARKS:
            rows = load_eval(arm, bench)
            if not rows:
                continue
            arm_bench_data[(arm, bench)] = rows
            n_tot = len(rows)
            n_ok = sum(1 for r in rows if r["correct"])
            n_loop = sum(1 for r in rows if r.get("loop_detected"))
            n_trunc = sum(1 for r in rows if r.get("truncated"))
            n_lt = sum(1 for r in rows if r.get("loop_detected") or r.get("truncated"))
            toks = [r["completion_tokens"] for r in rows]
            by_prob = defaultdict(list)
            for r in rows:
                by_prob[r["problem_id"]].append(r)
            pass2 = (
                sum(1 for ps in by_prob.values() if any(x["correct"] for x in ps)) / len(by_prob)
                if bench == "aime60"
                else n_ok / n_tot
            )
            fin = [r for r in rows if not r.get("truncated") and not r.get("loop_detected")]
            fin_acc = sum(1 for r in fin if r["correct"]) / len(fin) * 100 if fin else 0.0
            quality_rows.append({
                "arm": arm,
                "label": ARMS[arm],
                "benchmark": bench,
                "benchmark_label": BENCH_LABELS[bench],
                "n_problems": len(by_prob),
                "n_rollouts": n_tot,
                "accuracy_pct": round(n_ok / n_tot * 100, 2),
                "pass2_pct": round(pass2 * 100, 2),
                "finished_accuracy_pct": round(fin_acc, 2),
                "loop_pct": round(n_loop / n_tot * 100, 2),
                "truncation_pct": round(n_trunc / n_tot * 100, 2),
                "loop_or_trunc_pct": round(n_lt / n_tot * 100, 2),
                "mean_completion_tokens": round(st.mean(toks), 1),
                "median_completion_tokens": round(st.median(toks), 1),
            })
            for r in rows:
                rollouts_rows.append({
                    "arm": arm,
                    "benchmark": bench,
                    "problem_id": r["problem_id"],
                    "run_idx": r["run_idx"],
                    "correct": int(bool(r["correct"])),
                    "finish_reason": r.get("finish_reason", ""),
                    "truncated": int(bool(r.get("truncated"))),
                    "loop_detected": int(bool(r.get("loop_detected"))),
                    "prompt_tokens": r.get("prompt_tokens", 0),
                    "completion_tokens": r.get("completion_tokens", 0),
                    "reasoning_chars": r.get("reasoning_chars", 0),
                    "answer_chars": r.get("answer_chars", 0),
                    "latency_s": r.get("latency_s", 0.0),
                })

    # Pre-registered paired contrasts
    contrasts = [
        ("B_nvfp4", "A_bf16"),
        ("D_gguf_q4k", "A_bf16"),
        ("C_nvfp4_kv4", "B_nvfp4"),
    ]
    for arm, ref in contrasts:
        for bench in BENCHMARKS:
            if (arm, bench) not in arm_bench_data or (ref, bench) not in arm_bench_data:
                continue
            ref_by_p = defaultdict(list)
            arm_by_p = defaultdict(list)
            for r in arm_bench_data[(ref, bench)]:
                ref_by_p[r["problem_id"]].append(r)
            for r in arm_bench_data[(arm, bench)]:
                arm_by_p[r["problem_id"]].append(r)
            common = sorted(set(ref_by_p) & set(arm_by_p))
            ax = [st.mean(float(x["correct"]) for x in arm_by_p[p]) * 100 for p in common]
            rx = [st.mean(float(x["correct"]) for x in ref_by_p[p]) * 100 for p in common]
            d_acc, lo_acc, hi_acc = paired_bootstrap_ci(ax, rx)

            alt = [st.mean(float(x.get("loop_detected") or x.get("truncated")) for x in arm_by_p[p]) * 100 for p in common]
            rlt = [st.mean(float(x.get("loop_detected") or x.get("truncated")) for x in ref_by_p[p]) * 100 for p in common]
            d_lt, lo_lt, hi_lt = paired_bootstrap_ci(alt, rlt)

            atok = [st.mean(float(x["completion_tokens"]) for x in arm_by_p[p]) for p in common]
            rtok = [st.mean(float(x["completion_tokens"]) for x in ref_by_p[p]) for p in common]
            rat, lo_rat, hi_rat = paired_ratio_bootstrap_ci(atok, rtok)

            paired_rows.append({
                "arm": arm,
                "reference": ref,
                "benchmark": bench,
                "n_problems": len(common),
                "arm_acc_pct": round(st.mean(ax), 2),
                "ref_acc_pct": round(st.mean(rx), 2),
                "delta_acc_pts": round(d_acc, 2),
                "ci95_lo_pts": round(lo_acc, 2),
                "ci95_hi_pts": round(hi_acc, 2),
                "verdict": verdict_from_ci(lo_acc, hi_acc),
                "delta_loop_trunc_pts": round(d_lt, 2),
                "lt_ci95_lo": round(lo_lt, 2),
                "lt_ci95_hi": round(hi_lt, 2),
                "token_ratio_vs_ref": round(rat, 4),
                "tok_ratio_ci95_lo": round(lo_rat, 4),
                "tok_ratio_ci95_hi": round(hi_rat, 4),
            })

    write_csv("results/quality.csv", quality_rows)
    write_csv("results/paired_thinking.csv", paired_rows)
    write_csv("results/rollouts.csv", rollouts_rows)
    return quality_rows, paired_rows


def analyze_longctx():
    rows_out = []
    paired_out = []
    cap_out = []
    by_arm_items = {}
    for arm in LONGCTX_ARMS:
        kv_tokens = parse_kv_capacity(arm)
        cap_out.append({
            "arm": arm,
            "label": ARMS[arm],
            "kv_tokens_pool": kv_tokens,
            "max_128k_slots": kv_tokens // 131072 if kv_tokens else 0,
        })
        items = load_eval(arm, "longctx")
        if not items:
            continue
        by_arm_items[arm] = {r["item_id"]: r for r in items}
        groups = defaultdict(list)
        for r in items:
            groups[(r["length_bucket"], r["task"])].append(r)
            groups[(r["length_bucket"], "ALL")].append(r)
        for (bucket, task), grp in sorted(groups.items()):
            rows_out.append({
                "arm": arm,
                "length_bucket": bucket,
                "task": task,
                "n_items": len(grp),
                "pass_pct": round(st.mean(r["correct"] for r in grp) * 100, 2),
                "mean_score_pct": round(st.mean(r["score"] for r in grp) * 100, 2),
            })

    if "B_nvfp4" in by_arm_items and "C_nvfp4_kv4" in by_arm_items:
        b_map, c_map = by_arm_items["B_nvfp4"], by_arm_items["C_nvfp4_kv4"]
        common = sorted(set(b_map) & set(c_map))
        buckets = sorted(set(b_map[k]["length_bucket"] for k in common))
        for bkt in buckets + ["ALL"]:
            ids = [k for k in common if bkt == "ALL" or b_map[k]["length_bucket"] == bkt]
            cx = [float(c_map[k]["score"]) * 100 for k in ids]
            bx = [float(b_map[k]["score"]) * 100 for k in ids]
            d, lo, hi = paired_bootstrap_ci(cx, bx)
            paired_out.append({
                "arm": "C_nvfp4_kv4",
                "reference": "B_nvfp4",
                "length_bucket": bkt,
                "n_items": len(ids),
                "arm_score_pct": round(st.mean(cx), 2),
                "ref_score_pct": round(st.mean(bx), 2),
                "delta_pts": round(d, 2),
                "ci95_lo_pts": round(lo, 2),
                "ci95_hi_pts": round(hi, 2),
                "verdict": verdict_from_ci(lo, hi),
            })
    write_csv("results/capacity.csv", cap_out)
    write_csv("results/longctx_accuracy.csv", rows_out)
    write_csv("results/longctx_paired.csv", paired_out)
    return rows_out, paired_out


def analyze_serving():
    runs_rows = []
    summary_rows = []
    crossover_rows = []

    for arm in ["A_bf16", "B_nvfp4", "D_gguf_q4k"]:
        samples = parse_power_log(arm)
        windows = parse_bench_windows(arm)
        grouped = defaultdict(list)
        for p in sorted(Path(f"raw/{arm}/bench").glob("serve_*.json")):
            m = re.match(r"serve_([a-z0-9]+)_c(\d+)_r(\d+)\.json", p.name)
            if not m:
                continue
            sub, c, r = m.group(1), int(m.group(2)), int(m.group(3))
            d = json.loads(p.read_text())
            t0, t1 = windows.get(("serve", sub, c, r), (0.0, 0.0))
            watts = active_power_in_window(samples, t0, t1) if t1 > t0 else 0.0
            out_toks = d.get("total_output_tokens", 0)
            dur = d.get("duration", 0.0)
            j_per_tok = (watts * dur / out_toks) if (watts > 0 and out_toks > 0) else 0.0
            md = d.get("metric_deltas", {})
            accept_len = 0.0
            # Extract SGLang or llama.cpp acceptance length if present
            for k, v in md.items():
                if "spec_accept" in k or "accept_length" in k:
                    accept_len = v
            row = {
                "arm": arm,
                "spec_mode": sub,
                "concurrency": c,
                "repeat": r,
                "completed": d.get("completed", 0),
                "failed": d.get("failed", 0),
                "duration_s": round(dur, 3),
                "output_tok_s": round(d.get("output_throughput", 0.0), 2),
                "median_ttft_ms": round(d.get("median_ttft_ms", 0.0), 2),
                "p95_ttft_ms": round(d.get("p95_ttft_ms", 0.0), 2),
                "median_tpot_ms": round(d.get("median_tpot_ms", 0.0), 2),
                "p95_tpot_ms": round(d.get("p95_tpot_ms", 0.0), 2),
                "active_watts": round(watts, 1),
                "j_per_out_tok": round(j_per_tok, 4),
                "accept_metric": round(accept_len, 4),
            }
            runs_rows.append(row)
            grouped[(arm, sub, c)].append(row)

        for (a, sub, c), grp in sorted(grouped.items()):
            tok_s = st.median(x["output_tok_s"] for x in grp)
            tpot = st.median(x["median_tpot_ms"] for x in grp)
            ttft95 = st.median(x["p95_ttft_ms"] for x in grp)
            sla_ok = int(tpot <= TPOT_MAX_MS and ttft95 <= TTFT_P95_MAX_MS and tok_s > 0)
            usd_m = (PRICE / (tok_s * 3600.0) * 1e6) if tok_s > 0 else 0.0
            summary_rows.append({
                "arm": a,
                "label": ARMS[a],
                "spec_mode": sub,
                "concurrency": c,
                "output_tok_s": round(tok_s, 2),
                "output_tok_s_spread": round(max(x["output_tok_s"] for x in grp) - min(x["output_tok_s"] for x in grp), 2),
                "median_ttft_ms": round(st.median(x["median_ttft_ms"] for x in grp), 2),
                "p95_ttft_ms": round(ttft95, 2),
                "median_tpot_ms": round(tpot, 2),
                "per_user_tok_s": round(1000.0 / tpot, 2) if tpot > 0 else 0.0,
                "active_watts": round(st.median(x["active_watts"] for x in grp), 1),
                "j_per_out_tok": round(st.median(x["j_per_out_tok"] for x in grp), 4),
                "sla_ok": sla_ok,
                "usd_per_m_out": round(usd_m, 4),
            })

    by_key = {(r["arm"], r["spec_mode"], r["concurrency"]): r for r in summary_rows}
    for arm in ["A_bf16", "B_nvfp4", "D_gguf_q4k"]:
        concs = sorted(set(c for (a, s, c) in by_key if a == arm))
        for c in concs:
            if (arm, "none", c) in by_key and (arm, "dflash", c) in by_key:
                rn = by_key[(arm, "none", c)]
                rd = by_key[(arm, "dflash", c)]
                crossover_rows.append({
                    "arm": arm,
                    "concurrency": c,
                    "none_tok_s": rn["output_tok_s"],
                    "dflash_tok_s": rd["output_tok_s"],
                    "speedup_ratio": round(rd["output_tok_s"] / rn["output_tok_s"], 4) if rn["output_tok_s"] > 0 else 0.0,
                    "none_tpot_ms": rn["median_tpot_ms"],
                    "dflash_tpot_ms": rd["median_tpot_ms"],
                })

    write_csv("results/throughput_runs.csv", runs_rows)
    write_csv("results/throughput_summary.csv", summary_rows)
    write_csv("results/dflash_crossover.csv", crossover_rows)
    return summary_rows, crossover_rows


def analyze_cost(quality_rows, summary_rows):
    q_map = {(r["arm"], r["benchmark"]): r for r in quality_rows}
    s_by_arm = defaultdict(list)
    for r in summary_rows:
        s_by_arm[r["arm"]].append(r)

    cost_rows = []
    for arm in ["A_bf16", "B_nvfp4", "D_gguf_q4k"]:
        pts = s_by_arm.get(arm, [])
        if not pts:
            continue
        sla_pts = [p for p in pts if p["sla_ok"] == 1]
        best_sla = max(sla_pts, key=lambda x: x["output_tok_s"]) if sla_pts else pts[0]
        peak = max(pts, key=lambda x: x["output_tok_s"])
        solo = min(pts, key=lambda x: x["concurrency"])
        for bench in BENCHMARKS:
            qr = q_map.get((arm, bench))
            if not qr or qr["accuracy_pct"] <= 0:
                continue
            acc = qr["accuracy_pct"] / 100.0
            toks_per_prob = qr["mean_completion_tokens"]
            toks_per_solved = toks_per_prob / acc
            usd_1k_solved = toks_per_solved * 1000.0 / 1e6 * best_sla["usd_per_m_out"]
            cost_rows.append({
                "arm": arm,
                "label": ARMS[arm],
                "benchmark": bench,
                "accuracy_pct": qr["accuracy_pct"],
                "mean_tokens_per_prob": toks_per_prob,
                "tokens_per_solved": round(toks_per_solved, 1),
                "solo_tok_s": solo["output_tok_s"],
                "sla_spec_mode": best_sla["spec_mode"],
                "sla_concurrency": best_sla["concurrency"],
                "sla_tok_s": best_sla["output_tok_s"],
                "sla_usd_per_m": best_sla["usd_per_m_out"],
                "peak_tok_s": peak["output_tok_s"],
                "usd_per_1k_solved": round(usd_1k_solved, 2),
            })
    write_csv("results/cost.csv", cost_rows)
    return cost_rows


def make_charts(quality_rows, paired_rows, summary_rows, crossover_rows, longctx_rows, cost_rows):
    S.setup()
    # Fig 1: Accuracy vs Cost per 1k solved (AIME + LCB)
    if cost_rows:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=False)
        for ax, bench in zip(axes, ["aime60", "lcb_v6"]):
            sub = [r for r in cost_rows if r["benchmark"] == bench]
            xs = [r["usd_per_1k_solved"] for r in sub]
            ys = [r["accuracy_pct"] for r in sub]
            x_span = max(1.0, max(xs) - min(xs))
            y_span = max(0.8, max(ys) - min(ys))
            ax.set_xlim(min(xs) - x_span * 0.14, max(xs) + x_span * 0.22)
            ax.set_ylim(min(ys) - y_span * 0.22, max(ys) + y_span * 0.24)
            max_x = max(xs)
            for r in sub:
                role = "finding" if r["arm"] == "B_nvfp4" else ("reference" if r["arm"] == "A_bf16" else "second")
                S.point(ax, r["usd_per_1k_solved"], r["accuracy_pct"], role=role, size=9)
                lbl = r["label"].split(" (")[0]
                if r["usd_per_1k_solved"] >= max_x - 1e-6:
                    ax.annotate(lbl, (r["usd_per_1k_solved"], r["accuracy_pct"]),
                                xytext=(-8, 8), textcoords="offset points", ha="right",
                                fontsize=8.5, color=S.INK)
                else:
                    ax.annotate(lbl, (r["usd_per_1k_solved"], r["accuracy_pct"]),
                                xytext=(8, 6), textcoords="offset points", ha="left",
                                fontsize=8.5, color=S.INK)
            S.style_ax(ax)
            ax.set_title(BENCH_LABELS[bench], fontsize=10.5, color=S.INK, loc="left", pad=10)
            ax.set_xlabel("USD per 1,000 solved problems (at SLA knee)", fontsize=9)
            ax.set_ylabel("Accuracy (%)", fontsize=9)
        S.frame(fig, tag="STUDY 10 · MUSE GLIMMER 1.5 30B",
                title="QAD NVFP4 vs BF16 vs GGUF Q4_K: accuracy against cost per solved problem",
                subtitle="1x RTX PRO 6000 Blackwell, SLA target TPOT p50 <= 50 ms & TTFT p95 <= 2.0 s")
        fig.subplots_adjust(left=0.08, right=0.96, top=0.73, bottom=0.16, wspace=0.25)
        save_clean(fig, "charts/fig1_accuracy_vs_cost")

    # Fig 2: DFlash-2 concurrency crossover
    if crossover_rows:
        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        for arm, role in [("B_nvfp4", "finding"), ("D_gguf_q4k", "second"), ("A_bf16", "reference")]:
            pts = sorted([r for r in crossover_rows if r["arm"] == arm], key=lambda x: x["concurrency"])
            if not pts:
                continue
            xs = [str(p["concurrency"]) for p in pts]
            ys = [p["speedup_ratio"] for p in pts]
            c, m = S.ROLE[role]
            ax.plot(xs, ys, color=c, marker=m, linewidth=2.0, markersize=7,
                    markeredgecolor=S.SURFACE, markeredgewidth=1.5, label=ARMS[arm], clip_on=False)
        ax.set_ylim(0.15, 1.92)
        ax.text(6.0, 1.03, "1.00x break-even", ha="right", va="bottom", fontsize=7.8, color=S.INK_MUTED)
        S.style_ax(ax, zero=1.0)
        ax.set_xlabel("Concurrent users (512 in / 1,024 out)", fontsize=9)
        ax.set_ylabel("DFlash-2 speedup ratio (tok/s DFlash / None)", fontsize=9)
        ax.legend(loc="upper right", fontsize=8.5, frameon=False)
        S.frame(fig, tag="STUDY 10 · DFLASH-2 CROSSOVER",
                title="Where does DFlash-2 stop paying under concurrency on a 30B dense model?",
                subtitle="Values above 1.00x indicate speculative drafting beats plain autoregressive batching")
        fig.subplots_adjust(left=0.10, right=0.96, top=0.77, bottom=0.15)
        save_clean(fig, "charts/fig2_dflash2_crossover")

    # Fig 3: Hybrid NVFP4 KV vs BF16 KV long-context retrieval
    if longctx_rows:
        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        buckets = ["32k", "128k", "64k_124k"]
        blabels = ["RULER-32K\n(n=100)", "RULER-128K\n(n=100)", "MRCR 8-needle\n(n=40)"]
        x = list(range(len(buckets)))
        has_c = any(r["arm"] == "C_nvfp4_kv4" for r in longctx_rows)
        if has_c:
            for offset, (arm, role) in zip([-0.15, 0.15], [("B_nvfp4", "reference"), ("C_nvfp4_kv4", "finding")]):
                ys = []
                for b in buckets:
                    m = [r for r in longctx_rows if r["arm"] == arm and r["length_bucket"] == b and r["task"] == "ALL"]
                    ys.append(m[0]["mean_score_pct"] if m else 0.0)
                c, _ = S.ROLE[role]
                ax.bar([xi + offset for xi in x], ys, width=0.28, color=c, label=ARMS[arm])
        else:
            ys = []
            for b in buckets:
                m = [r for r in longctx_rows if r["arm"] == "B_nvfp4" and r["length_bucket"] == b and r["task"] == "ALL"]
                ys.append(m[0]["mean_score_pct"] if m else 0.0)
            c_ref, _ = S.ROLE["reference"]
            bars = ax.bar([xi - 0.16 for xi in x], ys, width=0.30, color=c_ref,
                          label="NVFP4 + BF16 KV (1.55M pool, 11x 128K slots)")
            for b_rect, yv in zip(bars, ys):
                ax.text(b_rect.get_x() + b_rect.get_width() / 2, yv + 1.8, f"{yv:.1f}%",
                        ha="center", va="bottom", fontsize=8.5, color=S.INK)
            c_fail, _ = S.ROLE["finding"]
            # Draw outlined placeholder bars explaining upstream SGLang SWAKVPool crash
            for i_idx, xi in enumerate(x):
                lbl = "NVFP4 + NVFP4 KV (3.10M pool, 23x 128K; crashed on warmup)" if i_idx == 0 else None
                ax.bar([xi + 0.16], [100.0], width=0.30, facecolor="none", edgecolor=c_fail,
                       linestyle="--", linewidth=1.2, alpha=0.85, label=lbl)
                ax.text(xi + 0.16, 50.0, "N/A\nSWAKVPool\nAttributeError",
                        ha="center", va="center", fontsize=7.2, color=c_fail)
        ax.set_xticks(x)
        ax.set_xticklabels(blabels)
        ax.set_ylim(0, 114)
        S.style_ax(ax)
        ax.set_ylabel("Mean score (%)", fontsize=9)
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=1, fontsize=8.0, frameon=False)
        S.frame(fig, tag="STUDY 10 · HYBRID KV CACHE",
                title="Long-context retrieval: BF16 KV holds 93-100%; NVFP4 KV fails on warmup",
                subtitle="Paired 240-item frozen RULER-32K, RULER-128K, and OpenAI MRCR 8-needle suite")
        fig.subplots_adjust(left=0.10, right=0.96, top=0.71, bottom=0.16)
        save_clean(fig, "charts/fig3_hybrid_kv_retrieval")


def main():
    q, p = analyze_quality()
    lctx, lctx_p = analyze_longctx()
    s, cross = analyze_serving()
    c = analyze_cost(q, s)
    make_charts(q, p, s, cross, lctx, c)
    print("ANALYSIS_COMPLETE")


if __name__ == "__main__":
    main()
