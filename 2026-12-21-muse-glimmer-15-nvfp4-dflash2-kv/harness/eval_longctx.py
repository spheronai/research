#!/usr/bin/env python3
"""Run frozen long-context eval suite against an OpenAI-compatible server for Muse-Glimmer-1.5-30B."""
import argparse
import asyncio
import json
import re
import string
import time
from difflib import SequenceMatcher
from pathlib import Path

from openai import AsyncOpenAI


def strip_thinking(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<\|thought\|>.*?<\|end_thought\|>", "", text, flags=re.S)
    user_pat = re.compile(
        r"(?:<\|start\|>\s*)?assistant\s+to=user(?:<\|message\|>)?|to=user<\|message\|>|^\s*to=user"
    )
    m_list = list(user_pat.finditer(text))
    if m_list:
        text = text[m_list[-1].end():]
        text = re.split(r"<\|(?:eom|eot|start)\|>|(?:<\|start\|>\s*)?assistant\s+to=self", text, maxsplit=1)[0]
    elif re.match(r"^\s*(?:<\|start\|>\s*)?(?:assistant\s+)?to=self(?:<\|message\|>)?", text):
        text = ""
    text = re.sub(r"<\|(?:start|end_of_text|begin_of_text|eot|eom|message)\|>", "", text)
    return text.strip()


def norm_qa(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def grade_item(item: dict, raw_resp: str) -> tuple[int, float]:
    resp = strip_thinking(raw_resp)
    task = item["task"]
    exp = item["expected"]
    if task == "niah_multikey_3":
        ok = int(exp.lower() in resp.lower())
        return ok, float(ok)
    if task == "niah_multivalue":
        hits = sum(1 for v in exp if v in resp)
        ok = int(hits == len(exp))
        return ok, hits / len(exp)
    if task == "ruler_vt":
        found = set(re.findall(r"VAR_[A-Z]\d+", resp.upper()))
        exp_set = set(exp)
        ok = int(found == exp_set)
        return ok, (1.0 if ok else len(found & exp_set) / max(1, len(exp_set)))
    if task == "ruler_qa_hotpot":
        nr = norm_qa(resp)
        ne = norm_qa(str(exp))
        ok = int(bool(ne) and (ne == nr or ne in nr))
        return ok, float(ok)
    if task == "mrcr_8needle":
        prefix = item["meta"]["random_string_to_prepend"]
        if not resp.startswith(prefix):
            return 0, 0.0
        r_clean = resp.removeprefix(prefix)
        e_clean = exp.removeprefix(prefix)
        ratio = SequenceMatcher(None, r_clean, e_clean).ratio()
        return int(ratio >= 0.70), float(ratio)
    raise ValueError(f"Unknown task {task}")


async def eval_one(client: AsyncOpenAI, sem: asyncio.Semaphore, model: str, item: dict) -> dict:
    max_tok = 1536 if item["task"] == "mrcr_8needle" else 512
    async with sem:
        t0 = time.perf_counter()
        err = None
        text = ""
        finish = None
        ptok = None
        ctok = None
        try:
            r = await client.chat.completions.create(
                model=model,
                messages=item["messages"],
                temperature=0.0,
                seed=0,
                max_tokens=max_tok,
                extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
            )
            ch = r.choices[0]
            text = ch.message.content or ""
            finish = ch.finish_reason
            if r.usage:
                ptok = r.usage.prompt_tokens
                ctok = r.usage.completion_tokens
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            finish = "error"
        dt_s = time.perf_counter() - t0
        correct, score = (0, 0.0) if err else grade_item(item, text)
        return {
            "item_id": item["item_id"],
            "task": item["task"],
            "length_bucket": item["length_bucket"],
            "prompt_tokens_est": item["prompt_tokens_est"],
            "prompt_tokens": ptok,
            "completion_tokens": ctok,
            "latency_s": round(dt_s, 4),
            "finish_reason": finish,
            "correct": correct,
            "score": round(score, 6),
            "response": text[:4000],
            "error": err,
        }


async def main_async(args):
    items = [json.loads(line) for line in open(args.dataset, encoding="utf-8") if line.strip()]
    if args.max_per_task > 0:
        counts = {}
        filtered = []
        for it in items:
            k = (it["task"], it["length_bucket"])
            counts[k] = counts.get(k, 0) + 1
            if counts[k] <= args.max_per_task:
                filtered.append(it)
        items = filtered

    done = {}
    if args.out.exists():
        for line in open(args.out, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("error") is None:
                    done[r["item_id"]] = r

    todo = [it for it in items if it["item_id"] not in done]
    print(f"Total items={len(items)}, already_done={len(done)}, todo={len(todo)}", flush=True)
    if not todo:
        return

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=1800.0, max_retries=0)
    short_todo = [it for it in todo if it["length_bucket"] == "32k"]
    long_todo = [it for it in todo if it["length_bucket"] != "32k"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    f = open(args.out, "a", encoding="utf-8")
    try:
        for label, batch, conc in [("32k", short_todo, args.conc_32k), ("long", long_todo, args.conc_128k)]:
            if not batch:
                continue
            sem = asyncio.Semaphore(conc)
            tasks = [asyncio.create_task(eval_one(client, sem, args.model, it)) for it in batch]
            n_ok = 0
            for fut in asyncio.as_completed(tasks):
                res = await fut
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                n_ok += res["correct"]
            print(f"[{label}] finished {len(batch)} items, correct={n_ok}/{len(batch)}", flush=True)
    finally:
        f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conc-32k", type=int, default=8)
    ap.add_argument("--conc-128k", type=int, default=4)
    ap.add_argument("--max-per-task", type=int, default=0)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
