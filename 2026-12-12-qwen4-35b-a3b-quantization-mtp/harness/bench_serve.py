#!/usr/bin/env python3
"""Unified async streaming throughput & speculative-crossover benchmark for Study 7.

Runs identical OpenAI-compatible streaming requests against SGLang, vLLM, or llama-server
on 127.0.0.1:8000, records TTFT, TPOT, ITL, E2EL, exact throughput, and scrapes Prometheus
/metrics deltas for speculative acceptance length where exposed.
"""
import argparse
import asyncio
import json
import random
import re
import time
import urllib.request
from pathlib import Path

from openai import AsyncOpenAI

# Deterministic vocabulary of unambiguous English words (~1.3 tokens/word on Qwen4 BPE)
WORDS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
    "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu "
    "matrix tensor kernel vector graph cache router expert layer token block stream socket "
    "memory bandwidth latency throughput compute schedule verify draft accept reject sample "
    "packet frame buffer queue batch thread worker node cluster server client endpoint "
    "signal pulse drift scale precision exponent mantissa gradient norm residual state "
).split()


def make_prompt(rng: random.Random, n_words: int = 390) -> str:
    body = " ".join(rng.choice(WORDS) for _ in range(n_words))
    return (
        "Repeat nothing from the prompt and write a long continuous technical essay about "
        "distributed GPU inference scheduling without stopping early.\n\nReference sequence:\n"
        + body
    )


def scrape_metrics(base_url: str) -> dict:
    root = base_url.replace("/v1", "")
    out = {}
    try:
        with urllib.request.urlopen(f"{root}/metrics", timeout=3.0) as r:
            txt = r.read().decode("utf-8", errors="replace")
        for line in txt.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 2:
                k = parts[0]
                try:
                    v = float(parts[1])
                except ValueError:
                    continue
                if any(t in k for t in ("spec", "draft", "accept", "num_generation", "prompt_tokens", "generation_tokens", "cache")):
                    out[k] = v
    except Exception:
        pass
    return out


def pct(vals: list, q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (q / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


async def run_sweep(args):
    rng = random.Random(args.seed)
    prompts = [make_prompt(rng, args.prompt_words) for _ in range(args.num_prompts)]
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=1800.0, max_retries=0)

    # Warmup 2 short requests
    for _ in range(2):
        try:
            await client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": "Count from 1 to 10."}],
                max_tokens=32,
                temperature=0.0,
                extra_body={"chat_template_kwargs": {"reasoning_effort": "none", "enable_thinking": False}},
            )
        except Exception:
            pass

    m_before = scrape_metrics(args.base_url)
    sem = asyncio.Semaphore(args.max_concurrency)

    async def one_req(prompt_text: str):
        async with sem:
            t_start = time.perf_counter()
            t_first = None
            prev_t = None
            itls = []
            chunks_tokens = 0
            usage_out = 0
            usage_in = 0
            extra = {
                "ignore_eos": True,
                "chat_template_kwargs": {"reasoning_effort": "none", "enable_thinking": False},
            }
            try:
                stream = await client.chat.completions.create(
                    model=args.model,
                    messages=[{"role": "user", "content": prompt_text}],
                    max_tokens=args.output_len,
                    temperature=0.0,
                    stream=True,
                    stream_options={"include_usage": True},
                    extra_body=extra,
                )
                async for ev in stream:
                    now = time.perf_counter()
                    if ev.usage is not None:
                        usage_in = int(ev.usage.prompt_tokens or 0)
                        usage_out = int(ev.usage.completion_tokens or 0)
                    if ev.choices:
                        delta = ev.choices[0].delta
                        txt = (getattr(delta, "content", None) or "") + (getattr(delta, "reasoning_content", None) or "") + (getattr(delta, "reasoning", None) or "")
                        if txt:
                            if t_first is None:
                                t_first = now
                            elif prev_t is not None:
                                itls.append((now - prev_t) * 1000.0)
                            prev_t = now
                            chunks_tokens += 1
                t_end = time.perf_counter()
                out_toks = usage_out if usage_out > 0 else chunks_tokens
                ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else ((t_end - t_start) * 1000.0)
                e2e_ms = (t_end - t_start) * 1000.0
                decode_ms = max(0.0, e2e_ms - ttft_ms)
                tpot_ms = decode_ms / max(1, out_toks - 1) if out_toks > 1 else decode_ms
                return {
                    "ok": True,
                    "in_tokens": usage_in,
                    "out_tokens": out_toks,
                    "ttft_ms": ttft_ms,
                    "tpot_ms": tpot_ms,
                    "e2el_ms": e2e_ms,
                    "itls_ms": itls,
                }
            except Exception as e:
                return {"ok": False, "error": str(e), "in_tokens": 0, "out_tokens": 0, "itls_ms": []}

    t0 = time.perf_counter()
    results = await asyncio.gather(*(one_req(p) for p in prompts))
    duration_s = time.perf_counter() - t0
    m_after = scrape_metrics(args.base_url)

    ok_rows = [r for r in results if r["ok"]]
    ttfts = [r["ttft_ms"] for r in ok_rows]
    tpots = [r["tpot_ms"] for r in ok_rows]
    e2els = [r["e2el_ms"] for r in ok_rows]
    all_itls = [x for r in ok_rows for x in r["itls_ms"]]
    total_in = sum(r["in_tokens"] for r in ok_rows)
    total_out = sum(r["out_tokens"] for r in ok_rows)

    metric_deltas = {}
    for k, v2 in m_after.items():
        v1 = m_before.get(k, 0.0)
        if v2 != v1:
            metric_deltas[k] = v2 - v1

    summary = {
        "completed": len(ok_rows),
        "failed": len(results) - len(ok_rows),
        "max_concurrency": args.max_concurrency,
        "num_prompts": args.num_prompts,
        "seed": args.seed,
        "duration": round(duration_s, 4),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "request_throughput": round(len(ok_rows) / duration_s, 4) if duration_s > 0 else 0.0,
        "output_throughput": round(total_out / duration_s, 4) if duration_s > 0 else 0.0,
        "total_token_throughput": round((total_in + total_out) / duration_s, 4) if duration_s > 0 else 0.0,
        "median_ttft_ms": round(pct(ttfts, 50), 3),
        "p95_ttft_ms": round(pct(ttfts, 95), 3),
        "p99_ttft_ms": round(pct(ttfts, 99), 3),
        "median_tpot_ms": round(pct(tpots, 50), 3),
        "p95_tpot_ms": round(pct(tpots, 95), 3),
        "median_itl_ms": round(pct(all_itls, 50), 3),
        "p95_itl_ms": round(pct(all_itls, 95), 3),
        "median_e2el_ms": round(pct(e2els, 50), 3),
        "p95_e2el_ms": round(pct(e2els, 95), 3),
        "metric_deltas": metric_deltas,
        "metrics_after": m_after,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("completed", "failed", "max_concurrency", "duration", "output_throughput", "median_tpot_ms", "p95_ttft_ms")}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--num-prompts", type=int, default=16)
    ap.add_argument("--max-concurrency", type=int, default=8)
    ap.add_argument("--prompt-words", type=int, default=390)
    ap.add_argument("--output-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    asyncio.run(run_sweep(ap.parse_args()))
