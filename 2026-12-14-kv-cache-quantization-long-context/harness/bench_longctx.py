#!/usr/bin/env python3
"""Unified async OpenAI streaming long-context throughput & preemption benchmark."""
import argparse
import asyncio
import json
import random
import re
import statistics as st
import time
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer


def scrape_preemptions(metrics_text: str) -> float:
    total = 0.0
    for line in metrics_text.splitlines():
        if line.startswith("#"):
            continue
        if "num_preemptions_total" in line:
            try:
                total += float(line.split()[-1])
            except ValueError:
                pass
    return total


async def get_metrics(session: aiohttp.ClientSession, base_url: str) -> float:
    root = base_url.rstrip("/").removesuffix("/v1")
    try:
        async with session.get(f"{root}/metrics", timeout=aiohttp.ClientTimeout(total=10)) as r:
            if r.status == 200:
                return scrape_preemptions(await r.text())
    except Exception:
        pass
    return 0.0


def build_prompt(tok, target_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    words = [
        "river", "bridge", "kernel", "memory", "signal", "harbor", "tensor", "meadow",
        "timber", "window", "clock", "stream", "block", "matrix", "cache", "packet",
        "horizon", "station", "vessel", "beacon", "copper", "granite", "lantern", "circuit",
    ]
    # Generate unique non-overlapping random word sequence so prefix caching cannot help
    est_words = int(target_tokens * 0.95)
    body = " ".join(words[rng.randrange(len(words))] for _ in range(est_words))
    ids = tok.encode(body, add_special_tokens=False)
    if len(ids) > target_tokens:
        ids = ids[:target_tokens]
    elif len(ids) < target_tokens:
        extra = [ids[i % len(ids)] for i in range(target_tokens - len(ids))]
        ids = ids + extra
    return tok.decode(ids, skip_special_tokens=True)


async def one_request(session: aiohttp.ClientSession, sem: asyncio.Semaphore, url: str, model: str, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    async with sem:
        t0 = time.perf_counter()
        t_first = None
        ptok = None
        ctok = 0
        chunks = 0
        err = None
        try:
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=1800)) as resp:
                if resp.status != 200:
                    err = f"HTTP {resp.status}: {(await resp.text())[:200]}"
                else:
                    async for raw_line in resp.content:
                        line = raw_line.decode("utf-8", errors="ignore").strip()
                        if not line.startswith("data:"):
                            continue
                        data_s = line[5:].strip()
                        if data_s == "[DONE]":
                            break
                        obj = json.loads(data_s)
                        if obj.get("usage"):
                            ptok = obj["usage"].get("prompt_tokens", ptok)
                            ctok = obj["usage"].get("completion_tokens", ctok)
                        choices = obj.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            if delta.get("content") is not None or delta.get("reasoning_content") is not None:
                                if t_first is None:
                                    t_first = time.perf_counter()
                                chunks += 1
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        t1 = time.perf_counter()
        ttft = (t_first - t0) if t_first else (t1 - t0)
        e2e = t1 - t0
        gen_tok = ctok if ctok else chunks
        dec_t = max(1e-6, t1 - (t_first or t0))
        tpot_ms = (dec_t * 1000.0 / max(1, gen_tok - 1)) if gen_tok > 1 else 0.0
        return {
            "prompt_tokens": ptok,
            "output_tokens": gen_tok,
            "ttft_ms": ttft * 1000.0,
            "tpot_ms": tpot_ms,
            "e2el_ms": e2e * 1000.0,
            "error": err,
        }


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p / 100.0
    lo, hi = int(idx), min(len(s) - 1, int(idx) + 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


async def run_once(args, tok):
    prompts = [build_prompt(tok, args.input_len, args.seed * 1000 + i) for i in range(args.num_prompts)]
    url = f"{args.base_url.rstrip('/')}/chat/completions"
    sem = asyncio.Semaphore(args.concurrency)
    async with aiohttp.ClientSession() as session:
        pre0 = await get_metrics(session, args.base_url)
        t_start = time.perf_counter()
        tasks = [asyncio.create_task(one_request(session, sem, url, args.model, p, args.output_len)) for p in prompts]
        results = await asyncio.gather(*tasks)
        dur = time.perf_counter() - t_start
        pre1 = await get_metrics(session, args.base_url)

    ok = [r for r in results if not r["error"]]
    errs = [r["error"] for r in results if r["error"]]
    total_in = sum((r["prompt_tokens"] or args.input_len) for r in ok)
    total_out = sum(r["output_tokens"] for r in ok)
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok if r["tpot_ms"] > 0]
    e2els = [r["e2el_ms"] for r in ok]
    summary = {
        "input_len": args.input_len,
        "output_len": args.output_len,
        "concurrency": args.concurrency,
        "num_prompts": args.num_prompts,
        "completed": len(ok),
        "failed": len(errs),
        "duration": round(dur, 4),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "input_throughput": round(total_in / max(1e-6, dur), 3),
        "output_throughput": round(total_out / max(1e-6, dur), 3),
        "total_token_throughput": round((total_in + total_out) / max(1e-6, dur), 3),
        "median_ttft_ms": round(pct(ttfts, 50), 2),
        "p95_ttft_ms": round(pct(ttfts, 95), 2),
        "median_tpot_ms": round(pct(tpots, 50), 2),
        "p95_tpot_ms": round(pct(tpots, 95), 2),
        "median_e2el_ms": round(pct(e2els, 50), 2),
        "preemptions": round(max(0.0, pre1 - pre0), 1),
        "errors": errs[:5],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--input-len", type=int, required=True)
    ap.add_argument("--output-len", type=int, required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--num-prompts", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    asyncio.run(run_once(args, tok))


if __name__ == "__main__":
    main()
