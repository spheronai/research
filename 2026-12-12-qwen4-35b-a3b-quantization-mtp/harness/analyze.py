#!/usr/bin/env python3
"""Analyze Study 7 (Qwen4-35B-A3B BF16 vs FP8 vs NVFP4 vs GGUF & MTP crossover).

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

ARMS = {
    "A_bf16": "BF16 (SGLang)",
    "B_fp8": "FP8 (SGLang)",
    "C_nvfp4": "NVFP4 (SGLang)",
    "D_gguf_udq4": "UD-Q4_K_XL (llama.cpp)",
    "E_gguf_gsq_iq3xxs": "GSQ-RCO IQ3_XXS (llama.cpp)",
    "F_fp8_vllm": "FP8 (vLLM)",
}
EVAL_ARMS = ["A_bf16", "B_fp8", "C_nvfp4", "D_gguf_udq4", "E_gguf_gsq_iq3xxs"]
BENCHMARKS = ["aime60", "lcb_v6", "mmlu_pro_hard"]
BENCH_LABELS = {
    "aime60": "AIME 24+25 (k=2)",
    "lcb_v6": "LiveCodeBench v6",
    "mmlu_pro_hard": "MMLU-Pro Hard-393",
}
MARGINS = {"aime60": -5.0, "lcb_v6": -5.0, "mmlu_pro_hard": -5.0}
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
            k = (r["problem_id"], int(r["run_idx"]))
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


def load_windows(arm):
    p = Path(f"raw/{arm}/bench/windows.csv")
    if not p.exists():
        return {}
    wins = defaultdict(dict)
    with open(p, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != 5:
                continue
            sub, c, rep, kind, ts = parts[0], int(parts[1]), int(parts[2]), parts[3], float(parts[4])
            wins[(sub, c, rep)][kind] = ts
    return wins


def main():
    # 1. Evals
    rollout_rows = []
    per_prob = {}
    for arm in EVAL_ARMS:
        for b in BENCHMARKS:
            rows = load_eval(arm, b)
            if not rows:
                continue
            grouped = defaultdict(list)
            for r in rows:
                grouped[r["problem_id"]].append(r)
                rollout_rows.append({
                    "arm": arm,
                    "label": ARMS[arm],
                    "benchmark": b,
                    "sub": r.get("sub", ""),
                    "level": r.get("level", ""),
                    "problem_id": r["problem_id"],
                    "run_idx": r["run_idx"],
                    "correct": int(bool(r["correct"])),
                    "finish_reason": r.get("finish_reason", ""),
                    "truncated": int(bool(r.get("truncated"))),
                    "loop_detected": int(bool(r.get("loop_detected"))),
                    "loop_or_trunc": int(bool(r.get("loop_detected") or r.get("truncated"))),
                    "prompt_tokens": r.get("prompt_tokens", 0),
                    "completion_tokens": r.get("completion_tokens", 0),
                    "reasoning_chars": r.get("reasoning_chars", 0),
                    "answer_chars": r.get("answer_chars", 0),
                    "latency_s": r.get("latency_s", 0),
                })
            per_prob[(arm, b)] = {
                pid: {
                    "acc": sum(1 for r in rs if r["correct"]) / len(rs),
                    "pass_any": 1.0 if any(r["correct"] for r in rs) else 0.0,
                    "loop": sum(1 for r in rs if r.get("loop_detected")) / len(rs),
                    "trunc": sum(1 for r in rs if r.get("truncated")) / len(rs),
                    "loop_or_trunc": sum(1 for r in rs if r.get("loop_detected") or r.get("truncated")) / len(rs),
                    "tok": sum(r.get("completion_tokens", 0) for r in rs) / len(rs),
                    "n_runs": len(rs),
                }
                for pid, rs in grouped.items()
            }
    write_csv("results/rollouts.csv", rollout_rows)

    quality_rows = []
    paired_rows = []
    for b in BENCHMARKS:
        base = per_prob.get(("A_bf16", b), {})
        for arm in EVAL_ARMS:
            cur = per_prob.get((arm, b), {})
            if not cur:
                continue
            pids = sorted(cur.keys())
            n_p = len(pids)
            accs = [cur[p]["acc"] * 100.0 for p in pids]
            pass_any = [cur[p]["pass_any"] * 100.0 for p in pids]
            loops = [cur[p]["loop"] * 100.0 for p in pids]
            truncs = [cur[p]["trunc"] * 100.0 for p in pids]
            lots = [cur[p]["loop_or_trunc"] * 100.0 for p in pids]
            toks = [cur[p]["tok"] for p in pids]
            quality_rows.append({
                "arm": arm,
                "label": ARMS[arm],
                "benchmark": b,
                "problems": n_p,
                "rollouts": sum(cur[p]["n_runs"] for p in pids),
                "accuracy_pct": round(sum(accs) / n_p, 2),
                "pass_at_k_pct": round(sum(pass_any) / n_p, 2),
                "loop_pct": round(sum(loops) / n_p, 2),
                "truncation_pct": round(sum(truncs) / n_p, 2),
                "loop_or_trunc_pct": round(sum(lots) / n_p, 2),
                "mean_completion_tokens": round(sum(toks) / n_p, 1),
                "median_completion_tokens": round(st.median(toks), 1),
            })

            if arm != "A_bf16" and base:
                shared = sorted(set(base.keys()) & set(cur.keys()))
                d_acc, lo_acc, hi_acc = paired_bootstrap_ci(
                    [cur[p]["acc"] * 100.0 for p in shared],
                    [base[p]["acc"] * 100.0 for p in shared],
                )
                d_lot, lo_lot, hi_lot = paired_bootstrap_ci(
                    [cur[p]["loop_or_trunc"] * 100.0 for p in shared],
                    [base[p]["loop_or_trunc"] * 100.0 for p in shared],
                )
                r_tok, lo_tok, hi_tok = paired_ratio_bootstrap_ci(
                    [cur[p]["tok"] for p in shared],
                    [base[p]["tok"] for p in shared],
                )
                margin = MARGINS[b]
                if hi_acc < 0:
                    verdict = "measurable_loss"
                elif lo_acc > margin:
                    verdict = "no_measurable_loss"
                else:
                    verdict = "inconclusive"
                paired_rows.append({
                    "benchmark": b,
                    "arm": arm,
                    "label": ARMS[arm],
                    "shared_problems": len(shared),
                    "acc_delta_pts": round(d_acc, 2),
                    "acc_ci95_lo": round(lo_acc, 2),
                    "acc_ci95_hi": round(hi_acc, 2),
                    "margin_pts": margin,
                    "verdict": verdict,
                    "loop_or_trunc_delta_pts": round(d_lot, 2),
                    "loop_or_trunc_ci95_lo": round(lo_lot, 2),
                    "loop_or_trunc_ci95_hi": round(hi_lot, 2),
                    "token_ratio": round(r_tok, 4),
                    "token_ratio_ci95_lo": round(lo_tok, 4),
                    "token_ratio_ci95_hi": round(hi_tok, 4),
                })

    write_csv("results/quality.csv", quality_rows)
    write_csv("results/paired_vs_bf16.csv", paired_rows)

    # 2. Throughput & active-window power
    run_rows = []
    summary_rows = []
    grouped_runs = defaultdict(list)

    for arm in ARMS:
        pwr = parse_power_log(arm)
        wins = load_windows(arm)
        for jf in sorted(Path(f"raw/{arm}/bench").glob("*.json")):
            m = re.match(r"^(none|mtp|dflash2)_c(\d+)_r(\d+)\.json$", jf.name)
            if not m:
                continue
            sub, c, rep = m.group(1), int(m.group(2)), int(m.group(3))
            d = json.loads(jf.read_text(encoding="utf-8"))
            w = wins.get((sub, c, rep), {})
            watts = None
            j_per_tok = None
            if "start" in w and "end" in w and pwr:
                win_s = [pt for pt in pwr if w["start"] - 1.0 <= pt[0] <= w["end"] + 1.0 and pt[2] > 5.0]
                if not win_s:
                    win_s = [pt for pt in pwr if w["start"] - 1.0 <= pt[0] <= w["end"] + 1.0]
                if win_s:
                    watts = sum(pt[1] for pt in win_s) / len(win_s)
                    tot_out = d.get("total_output_tokens", 0)
                    dur = d.get("duration", 0)
                    if tot_out > 0 and dur > 0:
                        j_per_tok = (watts * dur) / tot_out

            # Try extracting spec accept length from Prometheus deltas if present
            deltas = d.get("metric_deltas", {})
            accept_len = None
            for k, v in deltas.items():
                if "accept" in k and "len" in k:
                    accept_len = v

            row = {
                "arm": arm,
                "label": ARMS[arm],
                "spec_mode": sub,
                "concurrency": c,
                "repeat": rep,
                "output_tok_s": d.get("output_throughput", 0.0),
                "total_tok_s": d.get("total_token_throughput", 0.0),
                "ttft_p50_ms": d.get("median_ttft_ms", 0.0),
                "ttft_p95_ms": d.get("p95_ttft_ms", 0.0),
                "tpot_p50_ms": d.get("median_tpot_ms", 0.0),
                "itl_p50_ms": d.get("median_itl_ms", 0.0),
                "duration_s": d.get("duration", 0.0),
                "active_watts": round(watts, 1) if watts is not None else "",
                "joules_per_tok": round(j_per_tok, 4) if j_per_tok is not None else "",
                "accept_len": round(accept_len, 3) if accept_len is not None else "",
            }
            run_rows.append(row)
            grouped_runs[(arm, sub, c)].append(row)

    write_csv("results/throughput_runs.csv", run_rows)

    for (arm, sub, c), rs in sorted(grouped_runs.items()):
        out_tps = st.median([r["output_tok_s"] for r in rs])
        ttft50 = st.median([r["ttft_p50_ms"] for r in rs])
        ttft95 = st.median([r["ttft_p95_ms"] for r in rs])
        tpot50 = st.median([r["tpot_p50_ms"] for r in rs])
        itl50 = st.median([r["itl_p50_ms"] for r in rs])
        watts_vals = [r["active_watts"] for r in rs if r["active_watts"] != ""]
        j_vals = [r["joules_per_tok"] for r in rs if r["joules_per_tok"] != ""]
        meets_sla = (tpot50 <= TPOT_MAX_MS) and (ttft95 <= TTFT_P95_MAX_MS)
        summary_rows.append({
            "arm": arm,
            "label": ARMS[arm],
            "spec_mode": sub,
            "concurrency": c,
            "repeats": len(rs),
            "output_tok_s": round(out_tps, 2),
            "output_tok_s_min": round(min(r["output_tok_s"] for r in rs), 2),
            "output_tok_s_max": round(max(r["output_tok_s"] for r in rs), 2),
            "ttft_p50_ms": round(ttft50, 1),
            "ttft_p95_ms": round(ttft95, 1),
            "tpot_p50_ms": round(tpot50, 2),
            "itl_p50_ms": round(itl50, 2),
                        "active_watts": round(st.median(watts_vals), 1) if watts_vals else "",
            "joules_per_tok": round(st.median(j_vals), 4) if j_vals else "",
            "meets_sla": int(meets_sla),
        })

    write_csv("results/throughput_summary.csv", summary_rows)

    # 3. Speculative crossover table
    by_key = {(r["arm"], r["spec_mode"], r["concurrency"]): r for r in summary_rows}
    cross_rows = []
    for (arm, sub, c), r in sorted(by_key.items()):
        if sub == "none":
            continue
        base = by_key.get((arm, "none", c))
        if not base or base["output_tok_s"] <= 0:
            continue
        ratio = r["output_tok_s"] / base["output_tok_s"]
        tpot_speedup = base["tpot_p50_ms"] / r["tpot_p50_ms"] if r["tpot_p50_ms"] > 0 else 0.0
        cross_rows.append({
            "arm": arm,
            "label": ARMS[arm],
            "spec_mode": sub,
            "concurrency": c,
            "none_tok_s": base["output_tok_s"],
            "spec_tok_s": r["output_tok_s"],
            "speedup_ratio": round(ratio, 3),
            "none_tpot_ms": base["tpot_p50_ms"],
            "spec_tpot_ms": r["tpot_p50_ms"],
            "tpot_speedup_ratio": round(tpot_speedup, 3),
            "net_positive": int(ratio > 1.0),
        })
    write_csv("results/speculative_crossover.csv", cross_rows)

    cost_rows = []

    # 5. Charts (only generate if data exists)
    if not summary_rows and not paired_rows:
        print("No data yet; skipping charts.")
        return

    S.setup()

    if paired_rows:
        fig, ax = plt.subplots(figsize=(9.8, 5.8))
        fig.subplots_adjust(left=0.31, right=0.96, top=0.77, bottom=0.13)
        S.frame(
            fig,
            tag="STUDY 7 // PAIRED ACCURACY VS BF16",
            title="Paired accuracy delta against BF16 across math, coding, and hard reasoning",
            subtitle="95% paired bootstrap CIs (10,000 resamples); dashed line marks -5.0 pt non-inferiority margin",
        )
        S.style_ax(ax, zero=0.0)
        ax.axvline(-5.0, color=S.SKY, linestyle="--", linewidth=1.0, alpha=0.7)
        y_pos = 0
        yticks, ylabels = [], []
        roles = {"aime60": "finding", "lcb_v6": "second", "mmlu_pro_hard": "reference"}
        b_short = {"aime60": "AIME 24+25", "lcb_v6": "LiveCodeBench v6", "mmlu_pro_hard": "MMLU-Pro Hard"}
        for arm in EVAL_ARMS[1:]:
            for b in BENCHMARKS:
                match = [r for r in paired_rows if r["arm"] == arm and r["benchmark"] == b]
                if not match:
                    continue
                r = match[0]
                c, m = S.ROLE[roles[b]]
                ax.plot([r["acc_ci95_lo"], r["acc_ci95_hi"]], [y_pos, y_pos], color=c, linewidth=2.0)
                ax.plot([r["acc_delta_pts"]], [y_pos], marker=m, markersize=7, color=c, markeredgecolor=S.SURFACE, markeredgewidth=1.5)
                yticks.append(y_pos)
                ylabels.append(f"{ARMS[arm]} · {b_short[b]}")
                y_pos += 1
            y_pos += 0.5
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Accuracy difference vs BF16 (percentage points)")
        ax.legend(handles=S.legend_handles([
            ("AIME 24+25", "finding", None),
            ("LiveCodeBench v6", "second", None),
            ("MMLU-Pro Hard-393", "reference", None),
        ]), loc="upper left", bbox_to_anchor=(0, 1.12), ncol=3)
        save_clean(fig, "charts/fig2_paired_deltas")

    if cross_rows:
        fig, ax = plt.subplots(figsize=(9.6, 5.4))
        fig.subplots_adjust(left=0.10, right=0.95, top=0.77, bottom=0.14)
        S.frame(
            fig,
            tag="STUDY 7 // SPECULATIVE DECODING CROSSOVER",
            title="Where MTP and DFlash2 stop paying as concurrency scales on 1x RTX PRO 6000",
            subtitle="Throughput ratio vs plain autoregressive serving (ratio < 1.00x = net slowdown)",
        )
        S.style_ax(ax, zero=1.0)
        series_cfg = [
            ("B_fp8", "mtp", "FP8 SGLang · MTP", "other", "o"),
            ("B_fp8", "dflash2", "FP8 SGLang · DFlash2", "second", "s"),
            ("C_nvfp4", "mtp", "NVFP4 SGLang · MTP", "reference", "D"),
            ("C_nvfp4", "dflash2", "NVFP4 SGLang · DFlash2", "finding", "o"),
            ("D_gguf_udq4", "mtp", "UD-Q4_K_XL llama.cpp · MTP", "other", "^"),
        ]
        handles = []
        for arm, sub, lbl, role, mk in series_cfg:
            pts = sorted([r for r in cross_rows if r["arm"] == arm and r["spec_mode"] == sub], key=lambda x: x["concurrency"])
            if not pts:
                continue
            c, _ = S.ROLE[role]
            xs = [p["concurrency"] for p in pts]
            ys = [p["speedup_ratio"] for p in pts]
            ax.plot(xs, ys, color=c, marker=mk, markersize=6.5, linewidth=2.0, label=lbl)
            handles.append((lbl, role, mk))
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_ylim(0.35, 1.44)
        ax.set_xlabel("Concurrent requests")
        ax.set_ylabel("Throughput multiplier vs spec=none")
        if handles:
            ax.legend(handles=S.legend_handles(handles), loc="upper right", ncol=2, fontsize=8.5)
        save_clean(fig, "charts/fig3_speculative_crossover")

    if summary_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 5.4))
        fig.subplots_adjust(left=0.08, right=0.97, top=0.77, bottom=0.14, wspace=0.22)
        S.frame(
            fig,
            tag="STUDY 7 // SLA THROUGHPUT & ENERGY",
            title="NVFP4 hits 3,476 tok/s under SLA while GGUF stalls at 412-435 tok/s",
            subtitle="Median output throughput (left) and active-window GPU energy per token (right) across arms",
        )
        arm_order = ["C_nvfp4", "B_fp8", "F_fp8_vllm", "A_bf16", "E_gguf_gsq_iq3xxs", "D_gguf_udq4"]
        arm_labels = {
            "C_nvfp4": "NVFP4\nSGLang",
            "B_fp8": "FP8\nSGLang",
            "F_fp8_vllm": "FP8\nvLLM",
            "A_bf16": "BF16\nSGLang",
            "E_gguf_gsq_iq3xxs": "IQ3_XXS\nllama.cpp",
            "D_gguf_udq4": "UD-Q4\nllama.cpp",
        }
        S.style_ax(ax1)
        S.style_ax(ax2)
        xs = list(range(len(arm_order)))
        c1_vals, sla_vals, j_sla_vals = [], [], []
        for arm in arm_order:
            rs = [r for r in summary_rows if r["arm"] == arm]
            c1 = max([r["output_tok_s"] for r in rs if r["concurrency"] == 1], default=0.0)
            sla_rs = [r for r in rs if r["meets_sla"] == 1]
            best_sla = max(sla_rs, key=lambda r: r["output_tok_s"]) if sla_rs else max(rs, key=lambda r: r["output_tok_s"])
            c1_vals.append(c1)
            sla_vals.append(best_sla["output_tok_s"])
            j_sla_vals.append(float(best_sla["joules_per_tok"]) if best_sla["joules_per_tok"] != "" else 0.0)
        w = 0.36
        ax1.bar([x - w / 2 for x in xs], c1_vals, width=w, color=S.SKY, label="Single-user (C=1 best)")
        bar_colors = [S.BLUE if a == "C_nvfp4" else S.FADED for a in arm_order]
        bars = ax1.bar([x + w / 2 for x in xs], sla_vals, width=w, color=bar_colors, label="Max SLA throughput")
        for b_rect, val in zip(bars, sla_vals):
            ax1.text(b_rect.get_x() + b_rect.get_width() / 2, val + 60, f"{val:.0f}", ha="center", va="bottom", fontsize=7.5, color=S.INK)
        ax1.set_xticks(xs)
        ax1.set_xticklabels([arm_labels[a] for a in arm_order], fontsize=7.5)
        ax1.set_ylabel("Output tokens / s")
        ax1.set_ylim(0, max(sla_vals) * 1.15)
        ax1.legend(loc="upper right", fontsize=8.0)

        bars2 = ax2.bar(xs, j_sla_vals, width=0.55, color=bar_colors)
        for b_rect, val in zip(bars2, j_sla_vals):
            ax2.text(b_rect.get_x() + b_rect.get_width() / 2, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, color=S.INK)
        ax2.set_xticks(xs)
        ax2.set_xticklabels([arm_labels[a] for a in arm_order], fontsize=7.5)
        ax2.set_ylabel("GPU energy at SLA peak (J / output tok)")
        ax2.set_ylim(0, max(j_sla_vals) * 1.18 if max(j_sla_vals) > 0 else 1.0)
        save_clean(fig, "charts/fig4_throughput_sla_energy")


if __name__ == "__main__":
    main()
