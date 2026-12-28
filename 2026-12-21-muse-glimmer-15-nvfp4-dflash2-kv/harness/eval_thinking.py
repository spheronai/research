#!/usr/bin/env python3
"""Async thinking-mode evaluator for Study 10 (Muse-Glimmer-1.5-30B BF16 vs NVFP4 vs GGUF).

Queries an OpenAI-compatible server on 127.0.0.1:8000 across:
  - aime60: HuggingFaceH4/aime_2024 (30) + MathArena/aime_2025 (30), k=2, max_tokens=32768
  - lcb_v6: livecodebench/code_generation_lite test6.jsonl (175), k=1, max_tokens=24576
  - mmlu_pro_hard: 393 consensus-hard MMLU-Pro questions, k=1, max_tokens=16384

Handles both OpenAI reasoning_content and raw Muse Glimmer 1.5 control channels
(<|start|>assistant to=self<|message|>...<|start|>assistant to=user<|message|>...).
"""
import argparse
import asyncio
import base64
import json
import pickle
import re
import subprocess
import sys
import tempfile
import time
import zlib
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from openai import AsyncOpenAI

AIME24_REV = "2fe88a2f1091d5048c0f36abc874fb997b3dd99a"
AIME25_REV = "c94da77eb22bbd6439e62a323bec18493a421302"
LCB_REV = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"


def split_glimmer_response(content: str, reasoning_field: str) -> tuple[str, str]:
    """Separate Muse Glimmer 1.5 private reasoning from user-facing content."""
    reasoning = reasoning_field or ""
    body = content or ""
    if not reasoning and "<think>" in body:
        m = re.search(r"<think>(.*?)</think>(.*)", body, flags=re.S)
        if m:
            reasoning = m.group(1)
            body = m.group(2).strip()
        else:
            reasoning = body.split("<think>", 1)[1]
            body = ""
    if "to=user" in body or "to=self" in body or "<|message|>" in body or "<|start|>" in body:
        # Handle both raw special tokens (<|start|>assistant to=user<|message|>)
        # and skip_special_tokens=True output (" to=self...assistant to=user...")
        user_pat = re.compile(
            r"(?:<\|start\|>\s*)?assistant\s+to=user(?:<\|message\|>)?|to=user<\|message\|>|^\s*to=user"
        )
        m_list = list(user_pat.finditer(body))
        if m_list:
            m = m_list[-1]
            pre = body[: m.start()]
            post = body[m.end() :]
            post = re.split(r"<\|(?:eom|eot|start)\|>|(?:<\|start\|>\s*)?assistant\s+to=self", post, maxsplit=1)[0]
            if not reasoning:
                pre_clean = re.sub(r"^\s*(?:<\|start\|>\s*)?(?:assistant\s+)?to=self(?:<\|message\|>)?", "", pre)
                pre_clean = re.sub(r"<\|(?:start|end_of_text|begin_of_text|eot|eom|message)\|>", "", pre_clean)
                reasoning = pre_clean.strip()
            body = post
        elif re.match(r"^\s*(?:<\|start\|>\s*)?(?:assistant\s+)?to=self(?:<\|message\|>)?", body):
            if not reasoning:
                pre_clean = re.sub(r"^\s*(?:<\|start\|>\s*)?(?:assistant\s+)?to=self(?:<\|message\|>)?", "", body)
                pre_clean = re.sub(r"<\|(?:start|end_of_text|begin_of_text|eot|eom|message)\|>", "", pre_clean)
                reasoning = pre_clean.strip()
            body = ""
        body = re.sub(r"<\|(?:start|end_of_text|begin_of_text|eot|eom|message)\|>", "", body).strip()
    return reasoning, body


def detect_repetition_loop(text: str, window: int = 3000, gram: int = 60, min_repeats: int = 6) -> bool:
    if not text or len(text) < gram * min_repeats:
        return False
    tail = text[-window:]
    step = 15
    counts = Counter(tail[i : i + gram] for i in range(0, len(tail) - gram + 1, step))
    if counts:
        top_sub, top_cnt = counts.most_common(1)[0]
        if top_cnt >= min_repeats and len(set(top_sub.strip())) >= 6:
            return True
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


def grade_aime(pred_text: str, gold: str):
    boxed = extract_last_boxed(pred_text)
    m_gold = re.search(r"\d+", str(gold).strip())
    g_int = int(m_gold.group(0)) if m_gold else None
    for src in (boxed, pred_text[-400:] if pred_text else ""):
        if not src:
            continue
        nums = re.findall(r"(?<![A-Za-z0-9.])\d{1,3}(?![A-Za-z0-9.])", src)
        if nums:
            p_int = int(nums[-1])
            return (p_int == g_int), str(p_int)
    return False, (boxed[:40] if boxed else "")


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
    tail = pred_text[-120:]
    m = re.findall(r"\b([A-J])\b", tail)
    if m:
        pick = m[-1].upper()
        return (pick == gold), pick
    return False, ""


def extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python3?|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def _normalize_lines(s: str) -> list:
    return [ln.rstrip() for ln in s.strip().splitlines() if ln.strip() != ""]


def grade_lcb(pred_text: str, tests: list, metadata: dict) -> tuple:
    code = extract_python_code(pred_text)
    if not code or not tests:
        return False, "no_code"
    func_name = (metadata or {}).get("func_name")
    with tempfile.TemporaryDirectory(prefix="lcb_") as td:
        sol_path = Path(td) / "sol.py"
        prelude = (
            "import sys, math, collections, itertools, functools, heapq, bisect, re, json\n"
            "from typing import List, Dict, Tuple, Set, Optional, Any\n"
            "from collections import defaultdict, Counter, deque\n"
            "sys.setrecursionlimit(100000)\n\n"
        )
        sol_path.write_text(prelude + code, encoding="utf-8")
        for idx, tc in enumerate(tests):
            ttype = tc.get("testtype", "stdin")
            inp = tc.get("input", "")
            exp = tc.get("output", "")
            if ttype == "stdin":
                try:
                    proc = subprocess.run(
                        [sys.executable, str(sol_path)],
                        input=inp,
                        text=True,
                        capture_output=True,
                        timeout=6.0,
                        cwd=td,
                    )
                except subprocess.TimeoutExpired:
                    return False, f"timeout_tc_{idx}"
                if proc.returncode != 0:
                    return False, f"runtime_err_tc_{idx}"
                if _normalize_lines(proc.stdout) != _normalize_lines(exp):
                    return False, f"wrong_ans_tc_{idx}"
            else:
                runner = Path(td) / "run_tc.py"
                runner_src = (
                    "import json\nimport sol\n"
                    f"args = [json.loads(line) for line in {inp!r}.splitlines() if line.strip()]\n"
                    f"expected = json.loads({exp!r})\n"
                    f"fname = {func_name!r}\n"
                    "fn = getattr(sol, fname, None)\n"
                    "if fn is None and hasattr(sol, 'Solution'):\n"
                    "    fn = getattr(sol.Solution(), fname, None)\n"
                    "if fn is None:\n"
                    "    raise RuntimeError(f'Missing {fname}')\n"
                    "res = fn(*args)\n"
                    "if isinstance(res, tuple): res = list(res)\n"
                    "if isinstance(expected, tuple): expected = list(expected)\n"
                    "assert res == expected, f'{res!r} != {expected!r}'\n"
                )
                runner.write_text(runner_src, encoding="utf-8")
                try:
                    proc = subprocess.run(
                        [sys.executable, str(runner)],
                        text=True,
                        capture_output=True,
                        timeout=6.0,
                        cwd=td,
                    )
                except subprocess.TimeoutExpired:
                    return False, f"timeout_tc_{idx}"
                if proc.returncode != 0:
                    return False, f"fail_tc_{idx}"
    return True, f"passed_{len(tests)}"


def _decode_lcb_tests(raw_val) -> list:
    if isinstance(raw_val, list):
        return raw_val
    try:
        return json.loads(raw_val)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw_val.encode()))))


def load_tasks(benchmark: str, mmlu_path: str, limit: int = 0):
    items = []
    if benchmark == "aime60":
        ds24 = load_dataset("HuggingFaceH4/aime_2024", split="train", revision=AIME24_REV)
        for idx, row in enumerate(ds24):
            items.append({
                "dataset": "aime60",
                "sub": "aime2024",
                "level": "",
                "problem_id": f"aime2024_{row.get('id', idx)}",
                "prompt": (
                    f"{row['problem'].strip()}\n\n"
                    "Solve this problem carefully. Give your final integer answer (between 0 and 999) "
                    "inside \\boxed{}."
                ),
                "gold": str(row["answer"]).strip(),
            })
        ds25 = load_dataset("MathArena/aime_2025", split="train", revision=AIME25_REV)
        for idx, row in enumerate(ds25):
            pid = row.get("problem_idx", row.get("id", idx))
            items.append({
                "dataset": "aime60",
                "sub": "aime2025",
                "level": "",
                "problem_id": f"aime2025_{pid}",
                "prompt": (
                    f"{row['problem'].strip()}\n\n"
                    "Solve this problem carefully. Give your final integer answer (between 0 and 999) "
                    "inside \\boxed{}."
                ),
                "gold": str(row["answer"]).strip(),
            })
    elif benchmark == "lcb_v6":
        local_jsonl = hf_hub_download(
            repo_id="livecodebench/code_generation_lite",
            filename="test6.jsonl",
            repo_type="dataset",
            revision=LCB_REV,
        )
        with open(local_jsonl, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                pub = _decode_lcb_tests(row["public_test_cases"])
                priv = _decode_lcb_tests(row["private_test_cases"])
                meta = row.get("metadata") or {}
                if isinstance(meta, str):
                    try:
                        meta = json.loads(meta)
                    except Exception:
                        meta = {}
                starter = (row.get("starter_code") or "").strip()
                if starter:
                    instr = (
                        "You will be given a competitive programming problem. "
                        "Complete the starter Python code below inside a single ```python code block.\n\n"
                        f"Starter code:\n```python\n{starter}\n```"
                    )
                else:
                    instr = (
                        "You will be given a competitive programming problem. "
                        "Write a complete Python 3 program that reads from standard input and writes to standard output "
                        "inside a single ```python code block."
                    )
                items.append({
                    "dataset": "lcb_v6",
                    "sub": row.get("platform", ""),
                    "level": row.get("difficulty", ""),
                    "problem_id": str(row["question_id"]),
                    "prompt": f"{row['question_content'].strip()}\n\n{instr}",
                    "gold": "",
                    "tests": pub + priv,
                    "metadata": meta,
                })
    elif benchmark == "mmlu_pro_hard":
        with open(mmlu_path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                letters = "ABCDEFGHIJ"
                opts = "\n".join(f"({letters[i]}) {opt}" for i, opt in enumerate(row["options"]))
                items.append({
                    "dataset": "mmlu_pro_hard",
                    "sub": row["category"],
                    "level": "",
                    "problem_id": str(row["question_id"]),
                    "prompt": (
                        f"Question:\n{row['question'].strip()}\n\nOptions:\n{opts}\n\n"
                        "Think through the problem carefully, then conclude with "
                        "\"The answer is (X)\" where X is the single letter of the correct option."
                    ),
                    "gold": str(row["answer"]).strip().upper(),
                })
    if limit and limit > 0:
        items = items[:limit]
    return items


async def run_benchmark(args):
    items = load_tasks(args.benchmark, args.mmlu_path, args.limit)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("finish_reason") != "api_error":
                        done.add((r["problem_id"], int(r["run_idx"])))
    jobs = [(it, r) for r in range(args.k) for it in items if (it["problem_id"], r) not in done]
    print(f"[{args.benchmark}] total={len(items)*args.k}, done={len(done)}, todo={len(jobs)}, conc={args.concurrency}", flush=True)
    if not jobs:
        return

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=3600.0, max_retries=0)
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    completed = correct_cnt = loop_cnt = 0
    t_start = time.time()

    async def worker(it, run_idx):
        nonlocal completed, correct_cnt, loop_cnt
        async with sem:
            t0 = time.time()
            last_err = None
            resp = None
            extra = {
                "top_k": args.top_k,
                "presence_penalty": args.presence_penalty,
                "chat_template_kwargs": {"reasoning_effort": args.reasoning_effort},
            }
            for attempt in range(3):
                try:
                    resp = await client.chat.completions.create(
                        model=args.model,
                        messages=[{"role": "user", "content": it["prompt"]}],
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        seed=run_idx,
                        extra_body=extra,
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
                    "dataset": it["dataset"], "sub": it.get("sub", ""), "level": it.get("level", ""),
                    "problem_id": it["problem_id"], "run_idx": run_idx, "seed": run_idx, "gold": it["gold"],
                    "correct": False, "extracted": "", "finish_reason": "api_error", "error": last_err,
                    "prompt_tokens": 0, "completion_tokens": 0, "reasoning_chars": 0, "answer_chars": 0,
                    "has_answer_text": False, "loop_detected": False, "truncated": False, "latency_s": round(dt, 2),
                    "reasoning": "", "content": "",
                }
            else:
                ch = resp.choices[0]
                msg = ch.message
                raw_content = msg.content or ""
                raw_reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
                reasoning, content = split_glimmer_response(raw_content, raw_reasoning)
                fr = ch.finish_reason or ""
                truncated = fr == "length"
                loop_flag = detect_repetition_loop(reasoning) or detect_repetition_loop(content)
                if it["dataset"] == "aime60":
                    ok, ext = grade_aime(content, it["gold"])
                elif it["dataset"] == "lcb_v6":
                    ok, ext = grade_lcb(content, it["tests"], it["metadata"])
                else:
                    ok, ext = grade_mcq(content, it["gold"])
                usage = resp.usage
                rec = {
                    "dataset": it["dataset"], "sub": it.get("sub", ""), "level": it.get("level", ""),
                    "problem_id": it["problem_id"], "run_idx": run_idx, "seed": run_idx, "gold": it["gold"],
                    "correct": bool(ok), "extracted": str(ext), "finish_reason": fr,
                    "prompt_tokens": int(usage.prompt_tokens) if usage else 0,
                    "completion_tokens": int(usage.completion_tokens) if usage else 0,
                    "reasoning_chars": len(reasoning), "answer_chars": len(content),
                    "has_answer_text": bool(content.strip()), "loop_detected": bool(loop_flag),
                    "truncated": bool(truncated), "latency_s": round(dt, 2),
                    "reasoning": reasoning, "content": content,
                }
            async with lock:
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                completed += 1
                correct_cnt += int(rec["correct"])
                loop_cnt += int(rec["loop_detected"] or rec["truncated"])
                if completed % 20 == 0 or completed == len(jobs):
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
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    ap.add_argument("--engine", default="sglang", choices=["sglang", "vllm", "llamacpp"])
    ap.add_argument("--benchmark", required=True, choices=["aime60", "lcb_v6", "mmlu_pro_hard"])
    ap.add_argument("--mmlu-path", default="harness/mmlu_pro_hard393.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default="high")
    asyncio.run(run_benchmark(ap.parse_args()))
