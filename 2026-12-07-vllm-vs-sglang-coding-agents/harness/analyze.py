#!/usr/bin/env python3
"""Aggregate all 83 raw Study 6 runs into tidy CSVs + exact statistical tests."""
from __future__ import annotations
import csv
import glob
import json
import math
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


def parse_prom(path: Path) -> dict[str, float]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        try:
            out[parts[0]] = float(parts[1])
        except ValueError:
            pass
    return out


def pdelta(b: dict[str, float], a: dict[str, float], metric: str, label_sub: str | None = None) -> float:
    tot = 0.0
    for k, va in a.items():
        name = k.split("{", 1)[0]
        if name == metric and (label_sub is None or label_sub in k):
            tot += va - b.get(k, 0.0)
    return tot


def pval(a: dict[str, float], metric: str, label_sub: str | None = None) -> float | None:
    vals = []
    for k, va in a.items():
        name = k.split("{", 1)[0]
        if name == metric and (label_sub is None or label_sub in k):
            vals.append(va)
    return vals[-1] if vals else None


def gm(d: dict, key: str, stat: str = "avg"):
    v = d.get(key)
    if isinstance(v, dict):
        return v.get(stat)
    return v


def extract_prom_stats(cell_dir: Path, engine: str) -> dict:
    b = parse_prom(cell_dir / "metrics_before.txt")
    a = parse_prom(cell_dir / "metrics_after.txt")
    out = {
        "srv_prompt_tokens": None,
        "srv_cached_tokens": None,
        "srv_cache_hit_pct_incl_warmup": None,
        "dma_g2c_gb": None,
        "dma_c2g_gb": None,
        "dma_g2c_gbps": None,
        "dma_c2g_gbps": None,
        "hicache_backup_gb": None,
        "spec_accept_len": None,
        "spec_accept_rate": None,
    }
    if not a:
        return out
    if engine == "vllm":
        q = pdelta(b, a, "vllm:prefix_cache_queries_total")
        h = pdelta(b, a, "vllm:prefix_cache_hits_total")
        eh = pdelta(b, a, "vllm:external_prefix_cache_hits_total")
        if q > 0:
            out["srv_prompt_tokens"] = round(q, 1)
            out["srv_cached_tokens"] = round(h + eh, 1)
            out["srv_cache_hit_pct_incl_warmup"] = round(100.0 * (h + eh) / q, 2)
        g2c_b = pdelta(b, a, "vllm:kv_offload_total_bytes_total", 'transfer_type="GPU_to_CPU"')
        c2g_b = pdelta(b, a, "vllm:kv_offload_total_bytes_total", 'transfer_type="CPU_to_GPU"')
        g2c_t = pdelta(b, a, "vllm:kv_offload_total_time_total", 'transfer_type="GPU_to_CPU"')
        c2g_t = pdelta(b, a, "vllm:kv_offload_total_time_total", 'transfer_type="CPU_to_GPU"')
        if g2c_b > 0 or c2g_b > 0:
            out["dma_g2c_gb"] = round(g2c_b / 1e9, 2)
            out["dma_c2g_gb"] = round(c2g_b / 1e9, 2)
            out["dma_g2c_gbps"] = round((g2c_b / 1e9) / g2c_t, 2) if g2c_t > 0 else None
            out["dma_c2g_gbps"] = round((c2g_b / 1e9) / c2g_t, 2) if c2g_t > 0 else None
        drafts = pdelta(b, a, "vllm:spec_decode_num_drafts_total")
        acc = pdelta(b, a, "vllm:spec_decode_num_accepted_tokens_total")
        dtok = pdelta(b, a, "vllm:spec_decode_num_draft_tokens_total")
        if drafts > 0:
            out["spec_accept_len"] = round(1.0 + acc / drafts, 3)
            out["spec_accept_rate"] = round(acc / dtok, 4) if dtok > 0 else None
    else:
        pt = pdelta(b, a, "sglang:prompt_tokens_total", 'is_streaming="true"')
        if pt <= 0:
            pt = pdelta(b, a, "sglang:prompt_tokens_total")
        ct = pdelta(b, a, "sglang:cached_tokens_total")
        if pt > 0:
            out["srv_prompt_tokens"] = round(pt, 1)
            out["srv_cached_tokens"] = round(ct, 1)
            out["srv_cache_hit_pct_incl_warmup"] = round(100.0 * ct / pt, 2)
        hb = pdelta(b, a, "sglang:hicache_backup_bytes_total")
        if hb > 0:
            out["hicache_backup_gb"] = round(hb / 1e9, 2)
        al = pval(a, "sglang:spec_accept_length")
        ar = pval(a, "sglang:spec_accept_rate")
        if al is not None and al > 0:
            out["spec_accept_len"] = round(al, 3)
        if ar is not None and ar > 0:
            out["spec_accept_rate"] = round(ar, 4)
    return out


ARM_META = {
    "A1": ("A", "Qwen3-Coder-30B-A3B-Instruct-FP8", "vllm", "vLLM 0.34.0 (bs=64)", 0.90, 64, "GPU-only", "none"),
    "A2": ("A", "Qwen3-Coder-30B-A3B-Instruct-FP8", "vllm", "vLLM 0.34.0 (bs=16)", 0.90, 16, "GPU-only", "none"),
    "A4": ("A", "Qwen3-Coder-30B-A3B-Instruct-FP8", "sglang", "SGLang 1.0.0 (Radix)", 0.90, 1, "GPU-only", "none"),
    "A1_45": ("A_offload", "Qwen3-Coder-30B-A3B-Instruct-FP8", "vllm", "vLLM 0.34.0 GPU-only (0.45)", 0.45, 64, "GPU-only", "none"),
    "A3_45": ("A_offload", "Qwen3-Coder-30B-A3B-Instruct-FP8", "vllm", "vLLM 0.34.0 + Offload 96G (0.45)", 0.45, 64, "CPU-96GiB", "none"),
    "A4_45": ("A_offload", "Qwen3-Coder-30B-A3B-Instruct-FP8", "sglang", "SGLang 1.0.0 GPU-only (0.45)", 0.45, 1, "GPU-only", "none"),
    "A5_45": ("A_offload", "Qwen3-Coder-30B-A3B-Instruct-FP8", "sglang", "SGLang 1.0.0 + HiCache 96G (0.45)", 0.45, 1, "CPU-96GiB", "none"),
    "A1_nocache": ("A_nocache", "Qwen3-Coder-30B-A3B-Instruct-FP8", "vllm", "vLLM 0.34.0 Cache-Busted", 0.90, 64, "No-Cache", "none"),
    "A4_nocache": ("A_nocache", "Qwen3-Coder-30B-A3B-Instruct-FP8", "sglang", "SGLang 1.0.0 Cache-Busted", 0.90, 1, "No-Cache", "none"),
    "B1": ("B", "Inkling-2-Mini", "vllm", "vLLM (no-spec)", 0.88, 64, "GPU-only", "none"),
    "B2": ("B", "Inkling-2-Mini", "vllm", "vLLM + DSpark k=7", 0.88, 64, "GPU-only", "dspark_k7"),
    "B3": ("B", "Inkling-2-Mini", "sglang", "SGLang (no-spec)", 0.88, 1, "GPU-only", "none"),
    "B4": ("B", "Inkling-2-Mini", "sglang", "SGLang + DSpark k=7", 0.88, 1, "GPU-only", "dspark_k7"),
}


def r2(v):
    return round(v, 2) if v is not None else None


def parse_agentx_run(cell_dir: Path, arm: str, conc: int, rep: int) -> dict:
    grp, model, engine, label, mem, bs, tier, spec = ARM_META[arm]
    d = json.loads((cell_dir / "profile_export_aiperf.json").read_text())
    prom = extract_prom_stats(cell_dir, engine)

    avg_pwr = gm(d, "nvidia_average_gpu_power", "avg")
    mj_out = gm(d, "nvidia_energy_per_output_token", "avg")
    mj_tot = gm(d, "nvidia_energy_per_total_token", "avg")
    j_out = (mj_out / 1000.0) if mj_out is not None else None

    return {
        "group": grp,
        "arm": arm,
        "label": label,
        "model": model,
        "engine": engine,
        "mem_frac": mem,
        "block_size": bs,
        "kv_tier": tier,
        "spec_decode": spec,
        "concurrency": conc,
        "repeat": rep,
        "request_count": int(gm(d, "request_count", "avg") or 0),
        "error_count": int(gm(d, "error_request_count", "avg") or 0),
        "ttft_avg_ms": r2(gm(d, "time_to_first_token", "avg")),
        "ttft_p50_ms": r2(gm(d, "time_to_first_token", "p50")),
        "ttft_p90_ms": r2(gm(d, "time_to_first_token", "p90")),
        "ttft_p99_ms": r2(gm(d, "time_to_first_token", "p99")),
        "itl_p50_ms": r2(gm(d, "inter_token_latency", "p50")),
        "itl_p90_ms": r2(gm(d, "inter_token_latency", "p90")),
        "user_tok_s_avg": r2(gm(d, "output_token_throughput_per_user", "avg")),
        "user_tok_s_p50": r2(gm(d, "output_token_throughput_per_user", "p50")),
        "user_tok_s_p10": r2(gm(d, "output_token_throughput_per_user", "p10")),
        "e2e_user_tok_s_avg": r2(gm(d, "e2e_output_token_throughput", "avg")),
        "gpu_out_tok_s": r2(gm(d, "output_token_throughput", "avg")),
        "goodput_req_s": round(gm(d, "goodput", "avg") or 0, 4),
        "good_req_frac": round(gm(d, "good_request_fraction", "avg") or 0, 4),
        "theo_prefix_hit_pct": r2(gm(d, "theoretical_prefix_cache_hit", "avg")),
        "steady_cache_hit_pct": r2(gm(d, "overall_usage_prompt_cache_read_pct", "avg")),
        "eff_concurrency": r2(gm(d, "effective_concurrency", "avg")),
        "avg_gpu_power_w": r2(avg_pwr),
        "j_per_out_tok": round(j_out, 3) if j_out is not None else None,
        "mj_per_total_tok": r2(mj_tot),
        **prom,
    }


agentx_rows = []
for grp_dir in ("groupA", "groupB"):
    for jp in sorted(glob.glob(str(ROOT / "raw/bench" / grp_dir / "*/c*_r*/profile_export_aiperf.json"))):
        p = Path(jp).parent
        arm = p.parent.name
        if arm not in ARM_META:
            continue
        c_str, r_str = p.name.split("_r")
        agentx_rows.append(parse_agentx_run(p, arm, int(c_str[1:]), int(r_str)))

synth_rows = []
for jp in sorted(glob.glob(str(ROOT / "raw/bench/groupA/*_synth/c*/profile_export_aiperf.json"))):
    p = Path(jp).parent
    arm = p.parent.name.replace("_synth", "")
    conc = int(p.name[1:])
    d = json.loads(Path(jp).read_text())
    grp, model, engine, label, mem, bs, tier, spec = ARM_META[arm]
    synth_rows.append({
        "arm": arm,
        "label": label,
        "engine": engine,
        "concurrency": conc,
        "request_count": int(gm(d, "request_count", "avg") or 0),
        "ttft_p50_ms": r2(gm(d, "time_to_first_token", "p50")),
        "ttft_p90_ms": r2(gm(d, "time_to_first_token", "p90")),
        "user_tok_s_p50": r2(gm(d, "output_token_throughput_per_user", "p50")),
        "user_tok_s_avg": r2(gm(d, "output_token_throughput_per_user", "avg")),
        "gpu_out_tok_s": r2(gm(d, "output_token_throughput", "avg")),
        "avg_gpu_power_w": r2(gm(d, "nvidia_average_gpu_power", "avg")),
    })

agentperf_rows = []
for grp_dir in ("groupA", "groupB"):
    for jp in sorted(glob.glob(str(ROOT / "raw/bench" / grp_dir / "*_agentperf/r*/summary.json"))):
        p = Path(jp).parent
        arm = p.parent.name.replace("_agentperf", "")
        rep = int(p.name[1:])
        d = json.loads(Path(jp).read_text())
        grp, model, engine, label, mem, bs, tier, spec = ARM_META[arm]
        lat = d.get("latency_distributions_ms", {})
        tot = d.get("totals", {})
        pt = tot.get("total_server_prompt_tokens") or 0
        ct = tot.get("total_server_cached_prompt_tokens") or 0
        agentperf_rows.append({
            "group": grp,
            "arm": arm,
            "label": label,
            "model": model,
            "engine": engine,
            "spec_decode": spec,
            "repeat": rep,
            "phase": "cold_warmup" if rep == 1 else "warm",
            "turns_ok": tot.get("successful_turns"),
            "failed_turns": tot.get("failed_turns"),
            "output_tokens": tot.get("total_server_output_tokens"),
            "prompt_tokens": pt,
            "cached_prompt_tokens": ct,
            "cache_hit_pct": round(100.0 * ct / pt, 2) if pt > 0 else None,
            "wall_s": round((d.get("wall_duration_ms") or 0) / 1000.0, 2),
            "e2e_tok_s": round(d.get("end_to_end_output_tokens_per_second") or 0, 2),
            "decode_tok_s": round(d.get("output_tokens_per_second") or 0, 2),
            "ttft_p50_ms": round((lat.get("ttft") or lat.get("time_to_first_token") or {}).get("p50") or 0, 2),
            "ttft_p90_ms": round((lat.get("ttft") or lat.get("time_to_first_token") or {}).get("p90") or 0, 2),
        })


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


write_csv(RES / "agentx_all_runs.csv", agentx_rows)
write_csv(RES / "agentx_group_a.csv", [r for r in agentx_rows if r["group"] == "A"])
write_csv(RES / "agentx_cpu_offload.csv", [r for r in agentx_rows if r["group"] == "A_offload"])
write_csv(RES / "agentx_cache_killer.csv", [r for r in agentx_rows if r["group"] == "A_nocache"])
write_csv(RES / "agentx_group_b.csv", [r for r in agentx_rows if r["group"] == "B"])
write_csv(RES / "synthetic_random_control.csv", synth_rows)
write_csv(RES / "agentperf_single_user.csv", agentperf_rows)

# Compute bootstrap 95% CIs on per-request TTFT and per-user decode speed from records_compact.json
def load_records(grp_dir, arm, conc, reps=(1, 2)):
    ttfts, usrs = [], []
    for rep in reps:
        fp = ROOT / "raw/bench" / grp_dir / arm / f"c{conc}_r{rep}" / "records_compact.json"
        if not fp.exists():
            continue
        for r in json.loads(fp.read_text()):
            # Filter strictly to profiling turns (warmup primers use max_tokens=1 and have no user throughput)
            if r.get("output_token_throughput_per_user") is None:
                continue
            if r.get("time_to_first_token") is not None:
                ttfts.append(float(r["time_to_first_token"]))
            usrs.append(float(r["output_token_throughput_per_user"]))
    return ttfts, usrs


def boot_diff_median(a, b, n_boot=2000, seed=42):
    rng = random.Random(seed)
    na, nb = len(a), len(b)
    if na < 5 or nb < 5:
        return None
    obs = statistics.median(b) - statistics.median(a)
    diffs = []
    for _ in range(n_boot):
        sa = [a[rng.randrange(na)] for _ in range(na)]
        sb = [b[rng.randrange(nb)] for _ in range(nb)]
        diffs.append(statistics.median(sb) - statistics.median(sa))
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot)]
    # Two-sided bootstrap p-value
    p_pos = sum(1 for x in diffs if x >= 0) / n_boot
    p_neg = sum(1 for x in diffs if x <= 0) / n_boot
    pval = min(1.0, 2.0 * min(p_pos, p_neg))
    return (round(statistics.median(a), 1), round(statistics.median(b), 1), round(obs, 1), round(lo, 1), round(hi, 1), round(pval, 4))


print("=== STEADY-STATE CACHE HIT % & GPU ENERGY (J/OUT TOK) ===")
for r in agentx_rows:
    if r["repeat"] == 1:
        print(f"  {r['arm']:10s} C={r['concurrency']:2d} | reqs={r['request_count']:3d} | out={r['gpu_out_tok_s']:6.1f} | usr50={r['user_tok_s_p50']:5.1f} | ttft50={r['ttft_p50_ms']:7.1f} | steady_hit={str(r['steady_cache_hit_pct']):>6s}% | pwr={str(r['avg_gpu_power_w']):>6s}W | J/out={str(r['j_per_out_tok']):>6s}")

print("\n=== AGENTPERF CACHE HIT % (WARM MEDIAN) ===")
for arm in ["A1", "A2", "A4", "B1", "B2", "B3", "B4"]:
    rs = [x for x in agentperf_rows if x["arm"] == arm and x["phase"] == "warm"]
    if not rs: continue
    print(f"  {arm:4s} {ARM_META[arm][3]:28s} | wall={statistics.median(x['wall_s'] for x in rs):5.1f}s | e2e={statistics.median(x['e2e_tok_s'] for x in rs):5.1f} | dec={statistics.median(x['decode_tok_s'] for x in rs):5.1f} | ttft50={statistics.median(x['ttft_p50_ms'] for x in rs):5.1f}ms | hit={statistics.median(x['cache_hit_pct'] for x in rs):5.1f}% | out_tok={rs[0]['output_tokens']}")

print("\n=== BOOTSTRAP 95% CIs ON PER-REQUEST MEDIAN TTFT (ms) & PER-USER DECODE (tok/s) ===")
stat_rows = []
pairs = [
    ("groupA", "A1", "A4", 16, "SGLang 1.0 vs vLLM 0.34 (C=16)"),
    ("groupA", "A1", "A4", 48, "SGLang 1.0 vs vLLM 0.34 (C=48)"),
    ("groupA", "A1", "A2", 32, "vLLM bs=16 vs bs=64 (C=32)"),
    ("groupA", "A1", "A2", 48, "vLLM bs=16 vs bs=64 (C=48)"),
    ("groupA", "A1_45", "A3_45", 32, "vLLM Offload 96G vs GPU-only (mem=0.45 C=32)"),
    ("groupA", "A4_45", "A5_45", 32, "SGLang HiCache 96G vs GPU-only (mem=0.45 C=32)"),
    ("groupA", "A5_45", "A3_45", 32, "vLLM Offload 96G vs SGLang HiCache 96G (C=32)"),
    ("groupA", "A1", "A1_nocache", 16, "vLLM Cache-Busted vs Cached (C=16)"),
    ("groupA", "A4", "A4_nocache", 16, "SGLang Cache-Busted vs Cached (C=16)"),
    ("groupB", "B1", "B2", 16, "vLLM Inkling DSpark vs no-spec (C=16)"),
    ("groupB", "B1", "B2", 32, "vLLM Inkling DSpark vs no-spec (C=32)"),
    ("groupB", "B1", "B2", 48, "vLLM Inkling DSpark vs no-spec (C=48)"),
    ("groupB", "B3", "B4", 32, "SGLang Inkling DSpark vs no-spec (C=32)"),
    ("groupB", "B4", "B2", 32, "vLLM+DSpark vs SGLang+DSpark (C=32)"),
    ("groupB", "B4", "B2", 48, "vLLM+DSpark vs SGLang+DSpark (C=48)"),
]
for gd, a_arm, b_arm, c, desc in pairs:
    ta, ua = load_records(gd, a_arm, c)
    tb, ub = load_records(gd, b_arm, c)
    bt = boot_diff_median(ta, tb)
    bu = boot_diff_median(ua, ub)
    print(f"  {desc:48s} (n={len(ta)} vs {len(tb)})")
    if bt:
        print(f"    TTFT p50 (ms): {bt[0]} -> {bt[1]} | delta={bt[2]:+.1f} [{bt[3]:+.1f}, {bt[4]:+.1f}] p={bt[5]}")
    if bu:
        print(f"    User tok/s p50: {bu[0]} -> {bu[1]} | delta={bu[2]:+.1f} [{bu[3]:+.1f}, {bu[4]:+.1f}] p={bu[5]}")
    stat_rows.append({
        "comparison": desc, "arm_a": a_arm, "arm_b": b_arm, "concurrency": c,
        "n_a": len(ta), "n_b": len(tb),
        "ttft_p50_a_ms": bt[0] if bt else None, "ttft_p50_b_ms": bt[1] if bt else None,
        "ttft_delta_ms": bt[2] if bt else None, "ttft_ci_lo_ms": bt[3] if bt else None, "ttft_ci_hi_ms": bt[4] if bt else None, "ttft_p": bt[5] if bt else None,
        "user_p50_a_tps": bu[0] if bu else None, "user_p50_b_tps": bu[1] if bu else None,
        "user_delta_tps": bu[2] if bu else None, "user_ci_lo_tps": bu[3] if bu else None, "user_ci_hi_tps": bu[4] if bu else None, "user_p": bu[5] if bu else None,
    })
write_csv(RES / "statistical_comparisons.csv", stat_rows)
