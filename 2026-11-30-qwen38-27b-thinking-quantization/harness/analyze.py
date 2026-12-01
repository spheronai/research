#!/usr/bin/env python3
"""Analyze Study 4 (Thinking-mode quantization on Qwen3.8-27B) from raw/ into results/*.csv and charts/*.

Rebuilds every table, paired bootstrap CI (10,000 resamples, seed 0), loop/truncation stats,
thinking-token inflation stats, dense SLA throughput curve, active-window energy (using
vllm bench serve's exact duration + active GPU samples),
and Spheron-styled charts.

Run from the study folder:
    uv run --with matplotlib python harness/analyze.py
"""
import csv
import datetime as dt
import glob
import json
import math
import os
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ARMS = {
    "A": "BF16",
    "B": "FP8",
    "C": "NVFP4",
    "D": "INT4-AWQ",
    "F": "NVFP4 as shipped (FP8 KV)",
}
MAIN = ["A", "B", "C", "D"]
BENCHMARKS = ["aime60", "math500", "mmlu_pro_hard"]
MARGINS = {"aime60": -5.0, "math500": -3.0, "mmlu_pro_hard": -5.0}  # pre-registered percentage-point margins
TPOT_MAX_MS, TTFT_P95_MAX_MS = 50.0, 2000.0
BOOT_N = 10000

os.makedirs("results", exist_ok=True)
os.makedirs("charts", exist_ok=True)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def load_eval(arm, bench):
    p = Path(f"raw/{arm}/evals/{bench}.jsonl")
    if not p.exists():
        return []
    rows = []
    seen = set()
    with open(p) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["problem_id"], int(r["run_idx"]))
            if k in seen:
                continue
            seen.add(k)
            rows.append(r)
    return rows


def paired_bootstrap_ci(vals_x, vals_y, n_boot=BOOT_N, seed=0):
    """Paired bootstrap over problems for mean(x - y). Returns (mean_diff, lo95, hi95)."""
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


def paired_ratio_bootstrap_ci(vals_x, vals_y, n_boot=BOOT_N, seed=0):
    """Paired bootstrap for ratio sum(x)/sum(y). Returns (ratio, lo95, hi95)."""
    n = len(vals_x)
    if n == 0 or sum(vals_y) == 0:
        return 1.0, 1.0, 1.0
    obs = sum(vals_x) / sum(vals_y)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sx = 0.0
        sy = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            sx += vals_x[idx]
            sy += vals_y[idx]
        boots.append(sx / sy if sy > 0 else 1.0)
    boots.sort()
    return obs, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


# 1. Load all eval rollouts & build per-problem aggregates
raw_evals = {(arm, b): load_eval(arm, b) for arm in ARMS for b in BENCHMARKS}

rollout_csv_rows = []
per_prob = {}  # (arm, bench) -> {problem_id: {acc, loop, trunc, loop_or_trunc, tok, ...}}

for (arm, b), rows in raw_evals.items():
    if not rows:
        continue
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["problem_id"]].append(r)
        rollout_csv_rows.append({
            "arm": arm,
            "format": ARMS[arm],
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
    per_prob[(arm, b)] = {}
    for pid, rs in grouped.items():
        per_prob[(arm, b)][pid] = {
            "acc": sum(1 for r in rs if r["correct"]) / len(rs),
            "pass_any": 1.0 if any(r["correct"] for r in rs) else 0.0,
            "loop": sum(1 for r in rs if r.get("loop_detected")) / len(rs),
            "trunc": sum(1 for r in rs if r.get("truncated")) / len(rs),
            "loop_or_trunc": sum(1 for r in rs if r.get("loop_detected") or r.get("truncated")) / len(rs),
            "tok": sum(r.get("completion_tokens", 0) for r in rs) / len(rs),
            "tok_correct": [r.get("completion_tokens", 0) for r in rs if r["correct"]],
            "n_runs": len(rs),
        }

write_csv("results/rollouts.csv", rollout_csv_rows)

# 2. Quality, loop rate, and thinking-token inflation summary + paired bootstrap vs BF16 (and F vs C)
quality_rows = []
paired_rows = []

for b in BENCHMARKS:
    base_map = per_prob.get(("A", b), {})
    for arm in ARMS:
        cur_map = per_prob.get((arm, b), {})
        if not cur_map:
            continue
        rows = raw_evals[(arm, b)]
        pids = sorted(cur_map)
        n_prob = len(pids)
        n_roll = len(rows)
        acc = sum(cur_map[p]["acc"] for p in pids) / n_prob
        pass_k = sum(cur_map[p]["pass_any"] for p in pids) / n_prob
        loop_rate = sum(cur_map[p]["loop"] for p in pids) / n_prob
        trunc_rate = sum(cur_map[p]["trunc"] for p in pids) / n_prob
        lt_rate = sum(cur_map[p]["loop_or_trunc"] for p in pids) / n_prob
        mean_tok = sum(r["completion_tokens"] for r in rows) / n_roll
        med_tok = st.median(r["completion_tokens"] for r in rows)
        corr_toks = [r["completion_tokens"] for r in rows if r["correct"]]
        wrong_toks = [r["completion_tokens"] for r in rows if not r["correct"]]
        med_tok_corr = st.median(corr_toks) if corr_toks else 0.0
        med_tok_wrong = st.median(wrong_toks) if wrong_toks else 0.0

        quality_rows.append({
            "arm": arm,
            "format": ARMS[arm],
            "benchmark": b,
            "n_problems": n_prob,
            "n_rollouts": n_roll,
            "accuracy": round(acc, 6),
            "pass_at_k": round(pass_k, 6),
            "loop_rate": round(loop_rate, 6),
            "trunc_rate": round(trunc_rate, 6),
            "loop_or_trunc_rate": round(lt_rate, 6),
            "mean_completion_tokens": round(mean_tok, 1),
            "median_completion_tokens": round(med_tok, 1),
            "median_tokens_correct": round(med_tok_corr, 1),
            "median_tokens_wrong": round(med_tok_wrong, 1),
        })

        # Paired comparison vs baseline (A for B/C/D/F, plus C for F to isolate FP8 KV!)
        refs = [("A", base_map)]
        if arm == "F" and ("C", b) in per_prob:
            refs.append(("C", per_prob[("C", b)]))
        if arm == "A":
            refs = []

        for ref_arm, ref_map in refs:
            common = sorted(set(cur_map) & set(ref_map))
            if not common:
                continue
            d_acc, lo_acc, hi_acc = paired_bootstrap_ci(
                [cur_map[p]["acc"] * 100 for p in common],
                [ref_map[p]["acc"] * 100 for p in common],
            )
            d_lt, lo_lt, hi_lt = paired_bootstrap_ci(
                [cur_map[p]["loop_or_trunc"] * 100 for p in common],
                [ref_map[p]["loop_or_trunc"] * 100 for p in common],
            )
            d_tok, lo_tok, hi_tok = paired_bootstrap_ci(
                [cur_map[p]["tok"] for p in common],
                [ref_map[p]["tok"] for p in common],
            )
            r_tok, lo_rtok, hi_rtok = paired_ratio_bootstrap_ci(
                [cur_map[p]["tok"] for p in common],
                [ref_map[p]["tok"] for p in common],
            )
            # Token ratio conditioned on problems BOTH solved at least once
            both_corr = [p for p in common if cur_map[p]["tok_correct"] and ref_map[p]["tok_correct"]]
            if both_corr:
                rc_tok, lo_rctok, hi_rctok = paired_ratio_bootstrap_ci(
                    [st.mean(cur_map[p]["tok_correct"]) for p in both_corr],
                    [st.mean(ref_map[p]["tok_correct"]) for p in both_corr],
                )
            else:
                rc_tok, lo_rctok, hi_rctok = 1.0, 1.0, 1.0

            margin = MARGINS[b]
            if hi_acc < 0:
                verdict = "loss"
            elif lo_acc > margin:
                verdict = "no measurable loss"
            else:
                verdict = "inconclusive"

            paired_rows.append({
                "arm": arm,
                "format": ARMS[arm],
                "vs_arm": ref_arm,
                "benchmark": b,
                "paired_n": len(common),
                "acc_delta_pts": round(d_acc, 3),
                "acc_ci_lo": round(lo_acc, 3),
                "acc_ci_hi": round(hi_acc, 3),
                "verdict": verdict,
                "loop_or_trunc_delta_pts": round(d_lt, 3),
                "loop_or_trunc_ci_lo": round(lo_lt, 3),
                "loop_or_trunc_ci_hi": round(hi_lt, 3),
                "tokens_delta": round(d_tok, 1),
                "tokens_ci_lo": round(lo_tok, 1),
                "tokens_ci_hi": round(hi_tok, 1),
                "tokens_ratio": round(r_tok, 4),
                "tokens_ratio_lo": round(lo_rtok, 4),
                "tokens_ratio_hi": round(hi_rtok, 4),
                "tokens_ratio_both_correct": round(rc_tok, 4),
                "both_correct_n": len(both_corr),
            })

write_csv("results/quality.csv", quality_rows)
write_csv("results/paired_vs_bf16.csv", paired_rows)

# 3. Dense throughput sweep + ACTIVE-WINDOW energy calculation (fixing Study 1's startup bias!)
def load_power(arm):
    p = Path(f"raw/{arm}/logs/power.csv")
    if not p.exists():
        return []
    out = []
    for r in csv.reader(open(p)):
        if not r or r[0].startswith("timestamp"):
            continue
        try:
            t = dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp()
            out.append((t, float(r[1]), float(r[2])))  # time, watts, gpu_util
        except (ValueError, IndexError):
            pass
    return out


tp_runs = []
for arm in MAIN:
    windows = {}
    wp = Path(f"raw/{arm}/bench/windows.csv")
    if wp.exists():
        for row in csv.reader(open(wp)):
            if len(row) >= 4:
                windows[(int(row[0]), int(row[1]), row[2])] = float(row[3])
    pw = load_power(arm)
    for path in sorted(glob.glob(f"raw/{arm}/bench/c*_r*.json")):
        name = Path(path).stem
        c, rep = int(name.split("_")[0][1:]), int(name.split("_")[1][1:])
        b = json.load(open(path))
        t0, t1 = windows.get((c, rep, "start")), windows.get((c, rep, "end"))
        act_watts, act_j = None, None
        if pw and t0 and t1:
            inside = [(t, w, u) for t, w, u in pw if t0 <= t <= t1]
            active = [(t, w, u) for t, w, u in inside if u > 5.0]
            if active:
                act_watts = sum(w for _, w, _ in active) / len(active)
                act_j = act_watts * b["duration"] / b["total_output_tokens"]
        tp_runs.append({
            "arm": arm,
            "format": ARMS[arm],
            "concurrency": c,
            "repeat": rep,
            "prompts": b.get("num_prompts") or b.get("completed"),
            "completed": b.get("completed"),
            "duration_s": round(b["duration"], 2),
            "output_tok_s": round(b["output_throughput"], 1),
            "ttft_p50_ms": round(b["median_ttft_ms"], 1),
            "ttft_p95_ms": round(b["p95_ttft_ms"], 1),
            "tpot_p50_ms": round(b["median_tpot_ms"], 2),
            "itl_p50_ms": round(b["median_itl_ms"], 2),
            "active_gpu_power_w": round(act_watts, 1) if act_watts is not None else "",
            "active_joules_per_output_token": round(act_j, 4) if act_j is not None else "",
        })

write_csv("results/throughput_runs.csv", tp_runs)

tp_summary = []
by_ac = defaultdict(list)
for r in tp_runs:
    by_ac[(r["arm"], r["concurrency"])].append(r)

for (arm, c), rs in sorted(by_ac.items()):
    med = lambda k: st.median(float(r[k]) for r in rs if r[k] != "")
    o = med("output_tok_s")
    jpts = [float(r["active_joules_per_output_token"]) for r in rs if r["active_joules_per_output_token"] != ""]
    tp_summary.append({
        "arm": arm,
        "format": ARMS[arm],
        "concurrency": c,
        "repeats": len(rs),
        "output_tok_s_median": round(o, 1),
        "output_tok_s_min": min(r["output_tok_s"] for r in rs),
        "output_tok_s_max": max(r["output_tok_s"] for r in rs),
        "per_user_tok_s": round(1000.0 / med("tpot_p50_ms"), 1),
        "ttft_p50_ms": round(med("ttft_p50_ms"), 1),
        "ttft_p95_ms": round(med("ttft_p95_ms"), 1),
        "tpot_p50_ms": round(med("tpot_p50_ms"), 2),
        "active_joules_per_output_token": round(st.median(jpts), 4) if jpts else "",
        "meets_target": "yes" if med("tpot_p50_ms") <= TPOT_MAX_MS and med("ttft_p95_ms") <= TTFT_P95_MAX_MS else "no",
    })

write_csv("results/throughput_summary.csv", tp_summary)

# 5. Failure-case taxonomy: problems where BF16 solved > quantized failed or looped
failure_rows = []
for b in BENCHMARKS:
    base_map = per_prob.get(("A", b), {})
    for pid in sorted(base_map):
        if base_map[pid]["acc"] <= 0:
            continue
        for arm in ["B", "C", "D", "F"]:
            cur_map = per_prob.get((arm, b), {})
            if pid not in cur_map:
                continue
            if cur_map[pid]["acc"] < base_map[pid]["acc"] or cur_map[pid]["loop_or_trunc"] > base_map[pid]["loop_or_trunc"]:
                failure_rows.append({
                    "benchmark": b,
                    "problem_id": pid,
                    "arm": arm,
                    "format": ARMS[arm],
                    "bf16_acc": round(base_map[pid]["acc"], 3),
                    "arm_acc": round(cur_map[pid]["acc"], 3),
                    "bf16_tok": round(base_map[pid]["tok"], 1),
                    "arm_tok": round(cur_map[pid]["tok"], 1),
                    "bf16_loop_or_trunc": round(base_map[pid]["loop_or_trunc"], 3),
                    "arm_loop_or_trunc": round(cur_map[pid]["loop_or_trunc"], 3),
                })
write_csv("results/regressions.csv", failure_rows)

json.dump({
    "quality": quality_rows,
    "paired": paired_rows,
    "throughput": tp_summary,
}, open("results/all.json", "w"), indent=1)

# 6. Spheron-styled charts
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import spheron_chart_style as sty
except ImportError:
    raise SystemExit("charts skipped: run with uv run --with matplotlib")

sty.setup()
plt = sty.plt
TAG = "Spheron Research // Study 4"
SETUP = "Qwen3.8-27B (thinking ON) on 1x RTX PRO 6000. "
SER = {
    "C": (sty.BLUE, "o", "-"),
    "B": (sty.SKY, "s", "-"),
    "D": (sty.WHITE, "D", "-"),
    "A": (sty.FADED, "^", (0, (5, 4))),
}
ORDER = ["C", "B", "D", "A"]


def handles(arms):
    from matplotlib.lines import Line2D
    return [
        Line2D([], [], color=SER[a][0], marker=SER[a][1], linestyle=SER[a][2],
               linewidth=1.5, markersize=6.5, markeredgecolor=sty.SURFACE,
               markeredgewidth=1.5, label=ARMS[a])
        for a in arms
    ]


# Chart 1: Accuracy change vs BF16 (paired 95% bootstrap CI)
LABEL = {"aime60": "AIME 24+25\n(60 x 2)", "math500": "MATH-500\n(500)", "mmlu_pro_hard": "MMLU-Pro Hard\n(393)"}
evs = [b for b in BENCHMARKS if any(p["benchmark"] == b for p in paired_rows)]
if evs:
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.70, bottom=0.14)
    sty.style_ax(ax, zero=0)
    for j, arm in enumerate(["C", "B", "D"]):
        c, m, _ = SER[arm]
        for i, b in enumerate(evs):
            pr = next((p for p in paired_rows if p["arm"] == arm and p["vs_arm"] == "A" and p["benchmark"] == b), None)
            if pr:
                x = i + (j - 1) * 0.22
                d, lo, hi = pr["acc_delta_pts"], pr["acc_ci_lo"], pr["acc_ci_hi"]
                ax.plot([x, x], [lo, hi], color=c, linewidth=1.6, zorder=2)
                for yy in (lo, hi):
                    ax.plot([x - 0.05, x + 0.05], [yy, yy], color=c, linewidth=1.6, zorder=2)
                ax.plot([x], [d], marker=m, markersize=7.5, color=c, markeredgecolor=sty.SURFACE, markeredgewidth=1.8, zorder=3)
    ax.set_xticks(range(len(evs)))
    ax.set_xticklabels([LABEL[e] for e in evs])
    ax.set_xlim(-0.6, len(evs) - 0.4)
    ax.set_ylabel("Accuracy change vs BF16 (points)")
    sty.frame(fig, tag=TAG, title="Thinking-mode accuracy change vs BF16",
              subtitle=SETUP + "Paired per-problem difference with 95% bootstrap CI (10,000 resamples).")
    fig.legend(handles=handles(["C", "B", "D"]), loc="upper right", bbox_to_anchor=(0.975, 0.955), ncol=3, fontsize=9)
    sty.save(fig, "charts/thinking-accuracy-delta")

# Chart 2: Loop/truncation rate & thinking-token ratio vs BF16
if evs:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.68, bottom=0.15, wspace=0.28)
    sty.style_ax(ax1)
    sty.style_ax(ax2, zero=1.0)
    for j, arm in enumerate(ORDER):
        c, m, _ = SER[arm]
        xs = [i + (j - 1.5) * 0.18 for i in range(len(evs))]
        ys = []
        for b in evs:
            q = next((q for q in quality_rows if q["arm"] == arm and q["benchmark"] == b), None)
            ys.append(q["loop_or_trunc_rate"] * 100 if q else 0)
        ax1.bar(xs, ys, width=0.16, color=c, alpha=0.88, edgecolor=sty.SURFACE, linewidth=0.8, label=ARMS[arm])
    ax1.set_xticks(range(len(evs)))
    ax1.set_xticklabels([LABEL[e] for e in evs], fontsize=8.5)
    ax1.set_ylabel("Loop or max-token truncation (%)")
    ax1.set_title("Truncations & repetition loops", color=sty.INK, fontsize=10, pad=8)

    for j, arm in enumerate(["C", "B", "D"]):
        c, m, _ = SER[arm]
        for i, b in enumerate(evs):
            pr = next((p for p in paired_rows if p["arm"] == arm and p["vs_arm"] == "A" and p["benchmark"] == b), None)
            if pr:
                x = i + (j - 1) * 0.22
                ax2.plot([x, x], [pr["tokens_ratio_lo"], pr["tokens_ratio_hi"]], color=c, linewidth=1.6, zorder=2)
                ax2.plot([x], [pr["tokens_ratio"]], marker=m, markersize=7, color=c, markeredgecolor=sty.SURFACE, markeredgewidth=1.6, zorder=3)
    ax2.set_xticks(range(len(evs)))
    ax2.set_xticklabels([LABEL[e] for e in evs], fontsize=8.5)
    ax2.set_xlim(-0.6, len(evs) - 0.4)
    ax2.set_ylabel("Completion tokens ratio vs BF16 (1.0 = equal)")
    ax2.set_title("Thinking-token ratio vs BF16", color=sty.INK, fontsize=10, pad=8)

    sty.frame(fig, tag=TAG, title="Do 4-bit checkpoints loop more or think longer?",
              subtitle=SETUP + "Left: rollouts hitting max tokens or loop. Right: paired token ratio vs BF16 (95% CI).")
    fig.legend(handles=handles(ORDER), loc="upper right", bbox_to_anchor=(0.975, 0.955), ncol=4, fontsize=8.5)
    sty.save(fig, "charts/loops-and-tokens")

# Chart 3: Dense SLA throughput curve (512 in / 2048 out)
if tp_summary:
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    fig.subplots_adjust(left=0.1, right=0.84, top=0.70, bottom=0.14)
    sty.style_ax(ax)
    y_offsets = {"C": 0, "B": 6, "D": -7, "A": 0}
    for arm in ORDER:
        rs = sorted([r for r in tp_summary if r["arm"] == arm], key=lambda r: r["concurrency"])
        if rs:
            c, m, ls = SER[arm]
            ax.plot([r["concurrency"] for r in rs], [r["output_tok_s_median"] for r in rs],
                    color=c, linewidth=2, linestyle=ls, marker=m, markersize=6,
                    markeredgecolor=sty.SURFACE, markeredgewidth=1.4, zorder=3)
            ok = [r for r in rs if r["meets_target"] == "yes"]
            if ok:
                knee = max(ok, key=lambda r: r["output_tok_s_median"])
                ax.plot([knee["concurrency"]], [knee["output_tok_s_median"]], marker="o", markersize=11.5,
                        fillstyle="none", color=c, markeredgewidth=2.0, zorder=4)
            ax.annotate(ARMS[arm], (rs[-1]["concurrency"], rs[-1]["output_tok_s_median"]),
                        xytext=(8, y_offsets[arm]), textcoords="offset points", va="center", color=sty.INK, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128"])
    ax.minorticks_off()
    ax.set_xlabel("Concurrent requests (512 in / 2,048 out; circled = highest SLA-meeting load)")
    ax.set_ylabel("Output tokens per second")
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    sty.frame(fig, tag=TAG, title="Dense throughput sweep on thinking-mode shape",
              subtitle="1x RTX PRO 6000, vLLM 0.34.0, 11-level grid. SLA: TPOT p50 <= 50 ms, TTFT p95 <= 2 s.")
    fig.legend(handles=handles(ORDER), loc="upper right", bbox_to_anchor=(0.975, 0.955), ncol=4, fontsize=9)
    sty.save(fig, "charts/throughput-dense")

print("analyze.py complete")
