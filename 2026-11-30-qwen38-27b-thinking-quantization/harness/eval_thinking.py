#!/usr/bin/env python3
"""Async thinking-mode evaluator for Study 4 (Qwen3.8-27B quantization).

Queries a local vLLM OpenAI-compatible server (--reasoning-parser qwen3) on:
  - aime60: HuggingFaceH4/aime_2024 (30) + MathArena/aime_2025 (30), k=4, max_tokens=32768
  - math500: HuggingFaceH4/MATH-500 (500), k=1, max_tokens=16384
  - mmlu_pro_hard: 393 consensus-hard MMLU-Pro questions from Study 1, k=1, max_tokens=16384

Records per rollout: answer correctness, extracted answer, finish_reason, token counts,
reasoning/answer lengths, deterministic repetition-loop flag, latency, and raw traces.
Resumes cleanly if interrupted by skipping already-logged (dataset, problem_id, run_idx).
"""
import argparse
import asyncio
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from openai import AsyncOpenAI

try:
    from math_verify import parse as mv_parse, verify as mv_verify
except Exception:
    mv_parse = mv_verify = None


def detect_repetition_loop(text: str, window: int = 3000, gram: int = 60, min_repeats: int = 6) -> bool:
    """Deterministic n-gram loop detector on the tail of a generation."""
    if not text or len(text) < gram * min_repeats:
        return False
    tail = text[-window:]
    step = 15
    counts = Counter(tail[i : i + gram] for i in range(0, len(tail) - gram + 1, step))
    if not counts:
        return False
    top_sub, top_cnt = counts.most_common(1)[0]
    if top_cnt >= min_repeats and len(set(top_sub.strip())) >= 6:
        return True
    # Also check line-level repetition in tail (e.g. "Wait, let me recheck...\n" repeated)
    lines = [ln.strip() for ln in tail.splitlines() if len(ln.strip()) >= 25]
    if lines:
        _, lcnt = Counter(lines).most_common(1)[0]
        if lcnt >= min_repeats:
            return True
    return False


def extract_last_boxed(text: str) -> str:
    if not text:
        return ""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def grade_math(pred_text: str, gold: str, is_aime: bool = False):
    boxed = extract_last_boxed(pred_text)
    cand = boxed if boxed else (pred_text.strip().splitlines()[-1].strip() if pred_text.strip() else "")
    gold_s = str(gold).strip()
    if is_aime:
        # AIME answers are integers 0..999
        m_gold = re.search(r"\d+", gold_s)
        g_int = int(m_gold.group(0)) if m_gold else None
        # Prefer boxed integer, fallback to last standalone integer in final content
        for src in (boxed, pred_text[-300:] if pred_text else ""):
            if not src:
                continue
            nums = re.findall(r"(?<![A-Za-z0-9.])\d{1,3}(?![A-Za-z0-9.])", src)
            if nums:
                p_int = int(nums[-1])
                return (p_int == g_int), str(p_int)
        return False, cand
    # MATH-500: math_verify (same verifier family as Study 1)
    if mv_parse is not None and mv_verify is not None and pred_text:
        try:
            g_parsed = mv_parse(f"\\boxed{{{gold_s}}}")
            p_src = f"\\boxed{{{boxed}}}" if boxed else pred_text
            p_parsed = mv_parse(p_src)
            ok = bool(mv_verify(g_parsed, p_parsed))
            return ok, (boxed or cand[:80])
        except Exception:
            pass
    norm = lambda s: re.sub(r"\s+", "", s).strip("$")
    return (norm(boxed) == norm(gold_s) and bool(boxed)), (boxed or cand[:80])


def grade_mcq(pred_text: str, gold_letter: str):
    gold = gold_letter.strip().upper()
    if not pred_text:
        return False, ""
    patterns = [
        r"(?i)final\s+answer\s*(?:is)?\s*[:\s]*\*?\*?\(?([A-J])\)?\*?\*?",
        r"(?i)the\s+(?:correct\s+)?answer\s+is\s*[:\s]*\*?\*?\(?([A-J])\)?\*?\*?",
        r"\\boxed\{\s*(?:\\text\{)?\(?([A-J])\)?\}?\s*\}",
        r"(?i)answer\s*[:\-]\s*\*?\*?\(?([A-J])\)?\*?\*?",
    ]
    for pat in patterns:
        matches = re.findall(pat, pred_text)
        if matches:
            pick = matches[-1].upper()
            return (pick == gold), pick
    # Fallback: last standalone capital letter A-J in last 120 chars
    tail = pred_text[-120:]
    m = re.findall(r"\b([A-J])\b", tail)
    if m:
        pick = m[-1].upper()
        return (pick == gold), pick
    return False, ""


def load_tasks(benchmark: str, mmlu_path: str):
    items = []
    if benchmark == "aime60":
        ds24 = load_dataset("HuggingFaceH4/aime_2024", split="train")
        for idx, row in enumerate(ds24):
            items.append({
                "dataset": "aime60",
                "sub": "aime2024",
                "problem_id": f"aime2024_{row.get('id', idx)}",
                "prompt": (
                    f"{row['problem'].strip()}\n\n"
                    "Solve this problem carefully. Give your final integer answer (between 0 and 999) "
                    "inside \\boxed{}."
                ),
                "gold": str(row["answer"]).strip(),
            })
        ds25 = load_dataset("MathArena/aime_2025", split="train")
        for idx, row in enumerate(ds25):
            pid = row.get("problem_idx", row.get("id", idx))
            items.append({
                "dataset": "aime60",
                "sub": "aime2025",
                "problem_id": f"aime2025_{pid}",
                "prompt": (
                    f"{row['problem'].strip()}\n\n"
                    "Solve this problem carefully. Give your final integer answer (between 0 and 999) "
                    "inside \\boxed{}."
                ),
                "gold": str(row["answer"]).strip(),
            })
    elif benchmark == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        for idx, row in enumerate(ds):
            items.append({
                "dataset": "math500",
                "sub": row.get("subject", ""),
                "level": row.get("level", ""),
                "problem_id": str(row.get("unique_id", idx)),
                "prompt": (
                    f"{row['problem'].strip()}\n\n"
                    "Solve this problem step by step and put your final answer inside \\boxed{}."
                ),
                "gold": str(row["answer"]).strip(),
            })
    elif benchmark == "mmlu_pro_hard":
        with open(mmlu_path) as f:
            for line in f:
                row = json.loads(line)
                letters = "ABCDEFGHIJ"
                opts = "\n".join(f"({letters[i]}) {opt}" for i, opt in enumerate(row["options"]))
                items.append({
                    "dataset": "mmlu_pro_hard",
                    "sub": row["category"],
                    "problem_id": str(row["question_id"]),
                    "prompt": (
                        f"Question:\n{row['question'].strip()}\n\nOptions:\n{opts}\n\n"
                        "Think through the problem carefully, then conclude with "
                        "\"The answer is (X)\" where X is the single letter of the correct option."
                    ),
                    "gold": str(row["answer"]).strip().upper(),
                })
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    return items


async def run_benchmark(args):
    items = load_tasks(args.benchmark, args.mmlu_path)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["problem_id"], r["run_idx"]))

    jobs = []
    for run_idx in range(args.k):
        for it in items:
            if (it["problem_id"], run_idx) not in done:
                jobs.append((it, run_idx))

    print(
        f"[{args.benchmark}] total={len(items)*args.k}, already_done={len(done)}, remaining={len(jobs)}, "
        f"max_tokens={args.max_tokens}, conc={args.concurrency}",
        flush=True,
    )
    if not jobs:
        return

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=3600.0, max_retries=0)
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    completed = 0
    correct_cnt = 0
    loop_cnt = 0
    t_start = time.time()

    async def worker(it, run_idx):
        nonlocal completed, correct_cnt, loop_cnt
        async with sem:
            t0 = time.time()
            last_err = None
            resp = None
            for attempt in range(3):
                try:
                    resp = await client.chat.completions.create(
                        model=args.model,
                        messages=[{"role": "user", "content": it["prompt"]}],
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        seed=run_idx,
                        extra_body={
                            "top_k": args.top_k,
                            "presence_penalty": args.presence_penalty,
                            "chat_template_kwargs": {"enable_thinking": True},
                        },
                    )
                    break
                except Exception as e:
                    last_err = str(e)
                    if "timed out" in last_err.lower() or "timeout" in last_err.lower():
                        break
                    await asyncio.sleep(2 * (attempt + 1))

            dt = time.time() - t0
            if resp is None:
                rec = {
                    "dataset": it["dataset"],
                    "sub": it.get("sub", ""),
                    "level": it.get("level", ""),
                    "problem_id": it["problem_id"],
                    "run_idx": run_idx,
                    "seed": run_idx,
                    "gold": it["gold"],
                    "correct": False,
                    "extracted": "",
                    "finish_reason": "api_error",
                    "error": last_err,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_chars": 0,
                    "answer_chars": 0,
                    "has_answer_text": False,
                    "loop_detected": False,
                    "truncated": False,
                    "latency_s": round(dt, 2),
                    "reasoning": "",
                    "content": "",
                }
            else:
                ch = resp.choices[0]
                msg = ch.message
                content = msg.content or ""
                # vLLM --reasoning-parser qwen3 puts reasoning in reasoning_content or reasoning
                reasoning = (
                    getattr(msg, "reasoning_content", None)
                    or getattr(msg, "reasoning", None)
                    or ""
                )
                # Fallback if server returned raw <think>...</think> in content
                if not reasoning and "<think>" in content:
                    m = re.search(r"<think>(.*?)</think>(.*)", content, flags=re.S)
                    if m:
                        reasoning = m.group(1)
                        content = m.group(2).strip()
                    else:
                        reasoning = content.split("<think>", 1)[1]
                        content = ""

                fr = ch.finish_reason or ""
                truncated = fr == "length"
                combined = (reasoning + "\n" + content).strip()
                loop_flag = detect_repetition_loop(reasoning) or detect_repetition_loop(content)

                if it["dataset"] == "aime60":
                    ok, ext = grade_math(content, it["gold"], is_aime=True)
                elif it["dataset"] == "math500":
                    ok, ext = grade_math(content, it["gold"], is_aime=False)
                else:
                    ok, ext = grade_mcq(content, it["gold"])

                usage = resp.usage
                rec = {
                    "dataset": it["dataset"],
                    "sub": it.get("sub", ""),
                    "level": it.get("level", ""),
                    "problem_id": it["problem_id"],
                    "run_idx": run_idx,
                    "seed": run_idx,
                    "gold": it["gold"],
                    "correct": bool(ok),
                    "extracted": str(ext),
                    "finish_reason": fr,
                    "prompt_tokens": int(usage.prompt_tokens) if usage else 0,
                    "completion_tokens": int(usage.completion_tokens) if usage else 0,
                    "reasoning_chars": len(reasoning),
                    "answer_chars": len(content),
                    "has_answer_text": bool(content.strip()),
                    "loop_detected": bool(loop_flag),
                    "truncated": bool(truncated),
                    "latency_s": round(dt, 2),
                    "reasoning": reasoning,
                    "content": content,
                }

            async with lock:
                with open(out_path, "a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                completed += 1
                if rec["correct"]:
                    correct_cnt += 1
                if rec["loop_detected"] or rec["truncated"]:
                    loop_cnt += 1
                if completed % 25 == 0 or completed == len(jobs):
                    el = time.time() - t_start
                    print(
                        f"[{args.benchmark}] {completed}/{len(jobs)} ({el:.0f}s) "
                        f"acc={correct_cnt/completed*100:.1f}% loop_or_trunc={loop_cnt/completed*100:.1f}%",
                        flush=True,
                    )

    await asyncio.gather(*(worker(it, r) for it, r in jobs))
    print(f"[{args.benchmark}] FINISHED in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen38-27b")
    ap.add_argument("--benchmark", required=True, choices=["aime60", "math500", "mmlu_pro_hard"])
    ap.add_argument("--mmlu-path", default="harness/mmlu_pro_hard393.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    asyncio.run(run_benchmark(ap.parse_args()))
