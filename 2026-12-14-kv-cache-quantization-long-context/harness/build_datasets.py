#!/usr/bin/env python3
"""Build frozen, byte-identical long-context datasets per model family.

Tasks per model family (240 items total):
  - RULER 32K (target prompt ~31,744 tokens): 25 x 4 tasks = 100 items
  - RULER 128K (target prompt ~126,976 tokens): 25 x 4 tasks = 100 items
    Tasks: niah_multikey_3, niah_multivalue, ruler_vt, ruler_qa_hotpot
  - OpenAI MRCR 8-needle (60K-124K prompt tokens): 40 items
"""
import argparse
import hashlib
import json
import random
import uuid
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

FAMILIES = {
    "q14": ("Qwen/Qwen3-14B-FP8", "9a283b4a5efbc09ce247e0ae5b02b744739e525a"),
    "q27": ("Qwen/Qwen3.8-27B-FP8", "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"),
    "g26": ("RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic", "24225d6fc3613bb4367d1b48953d2c35722c9135"),
}

HOTPOT_REV = "1908d6afbbead072334abe2965f91bd2709910ab"
MRCR_REV = "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"

FILLER_SENTENCES = [
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.",
    "Across the valley, an old stone bridge spans a slow river where barges carry timber toward the harbor.",
    "In coastal observatories, barometers are logged every hour alongside wind direction and tide tables.",
    "Modern compiler pipelines lower high-level loops into static single assignment form before register allocation.",
    "Librarians catalog archival manuscripts by shelf mark, binding condition, watermark, and date of acquisition.",
    "Botanists measuring alpine meadows record soil moisture, snowmelt timing, and pollinator visits each summer.",
    "Railway dispatchers coordinate freight sidings using block signals, timetable offsets, and axle counters.",
    "Ceramics conservators document glaze crazing under raking light prior to consolidating fragile earthenware.",
]


def det_uuid(rng: random.Random) -> str:
    b = bytes(rng.getrandbits(8) for _ in range(16))
    return str(uuid.UUID(bytes=b, version=4))


def count_chat_tokens(tok, messages) -> int:
    try:
        s = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        s = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return len(tok.encode(s, add_special_tokens=False))


def build_haystack_pool(tok, chunk_sentences=64):
    """Pre-tokenize a large haystack block so padding to exact length is O(log N)."""
    rng = random.Random(12345)
    lines = []
    for i in range(4000):
        lines.append(f"[{i:04d}] " + FILLER_SENTENCES[rng.randrange(len(FILLER_SENTENCES))])
    return lines


def insert_and_pad_to_tokens(tok, prefix: str, needles: list[str], suffix: str, target_tokens: int, rng: random.Random) -> tuple[str, int]:
    """Assemble haystack with needles placed at distinct depths to hit ~target_tokens."""
    base_len = count_chat_tokens(tok, [{"role": "user", "content": prefix + "\n\n" + "\n".join(needles) + "\n\n" + suffix}])
    need_tokens = max(256, target_tokens - base_len)

    # Estimate tokens per filler sentence once per tokenizer
    sample_block = "\n".join(FILLER_SENTENCES)
    toks_per_sent = max(8, len(tok.encode(sample_block, add_special_tokens=False)) / len(FILLER_SENTENCES))
    est_sents = int(need_tokens / toks_per_sent)

    # Build sentences with deterministic variation
    sents = [f"[{i:05d}] {FILLER_SENTENCES[rng.randrange(len(FILLER_SENTENCES))]}" for i in range(max(16, est_sents + 40))]
    # Fine-tune count via binary search
    lo, hi = 4, len(sents)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = _interleave(prefix, sents[:mid], needles, suffix, rng)
        n = count_chat_tokens(tok, [{"role": "user", "content": candidate}])
        if n <= target_tokens:
            lo = mid
        else:
            hi = mid - 1
    text = _interleave(prefix, sents[:lo], needles, suffix, rng)
    final_len = count_chat_tokens(tok, [{"role": "user", "content": text}])
    return text, final_len


def _interleave(prefix: str, sents: list[str], needles: list[str], suffix: str, rng: random.Random) -> str:
    n = len(sents)
    # Place needles across evenly spaced buckets with jitter
    k = len(needles)
    positions = sorted(
        min(n, max(0, int((i + 0.2 + 0.6 * rng.random()) * n / max(1, k))))
        for i in range(k)
    )
    out = []
    idx = 0
    for pos, needle in zip(positions, needles):
        out.extend(sents[idx:pos])
        out.append(needle)
        idx = pos
    out.extend(sents[idx:])
    return f"{prefix}\n\n" + "\n".join(out) + f"\n\n{suffix}"


def gen_ruler_items(tok, hotpot_rows, target_tokens: int, bucket_label: str, n_per_task: int = 25):
    items = []
    # 1. niah_multikey_3: 8 distinct UUID keys, ask for 1 target key
    for i in range(n_per_task):
        rng = random.Random(100000 + target_tokens + i)
        pairs = [(det_uuid(rng), det_uuid(rng)) for _ in range(8)]
        target_idx = rng.randrange(len(pairs))
        target_k, target_v = pairs[target_idx]
        needles = [f"One of the special magic numbers for {k} is: {v}." for k, v in pairs]
        prefix = "A special magic number is hidden within the following text. Make sure to memorize it. I will quiz you about the number afterwards."
        suffix = f"What is the special magic number for {target_k} mentioned in the provided text? Reply with ONLY the exact UUID string and nothing else."
        prompt, ntok = insert_and_pad_to_tokens(tok, prefix, needles, suffix, target_tokens, rng)
        items.append({
            "item_id": f"niah_multikey_3_{bucket_label}_{i:02d}",
            "task": "niah_multikey_3",
            "length_bucket": bucket_label,
            "prompt_tokens_est": ntok,
            "messages": [{"role": "user", "content": prompt}],
            "expected": target_v,
            "meta": {"target_key": target_k, "n_distractors": 7},
        })

    # 2. niah_multivalue: 4 values for 1 target key + 4 distractor values for another key
    for i in range(n_per_task):
        rng = random.Random(200000 + target_tokens + i)
        target_key = f"project-{rng.randint(1000, 9999)}"
        other_key = f"project-{rng.randint(1000, 9999)}"
        while other_key == target_key:
            other_key = f"project-{rng.randint(1000, 9999)}"
        vals = [str(rng.randint(100000, 999999)) for _ in range(4)]
        dvals = [str(rng.randint(100000, 999999)) for _ in range(4)]
        needles = [f"The special magic number for {target_key} is: {v}." for v in vals] + [
            f"The special magic number for {other_key} is: {v}." for v in dvals
        ]
        rng.shuffle(needles)
        prefix = "Some special magic numbers are hidden within the following text. Memorize all numbers associated with each key."
        suffix = f"What are ALL the special magic numbers for {target_key} mentioned in the provided text? List all 4 numbers separated by commas, with no extra text."
        prompt, ntok = insert_and_pad_to_tokens(tok, prefix, needles, suffix, target_tokens, rng)
        items.append({
            "item_id": f"niah_multivalue_{bucket_label}_{i:02d}",
            "task": "niah_multivalue",
            "length_bucket": bucket_label,
            "prompt_tokens_est": ntok,
            "messages": [{"role": "user", "content": prompt}],
            "expected": vals,
            "meta": {"target_key": target_key},
        })

    # 3. ruler_vt: 5-hop variable tracking chain + distractor chains
    for i in range(n_per_task):
        rng = random.Random(300000 + target_tokens + i)
        letters = [f"VAR_{c}{j}" for c in "ABCDEFGH" for j in range(1, 5)]
        rng.shuffle(letters)
        chain_vars = letters[:5]
        dist_vars = letters[5:13]
        target_val = str(rng.randint(10000, 99999))
        dist_val = str(rng.randint(10000, 99999))
        while dist_val == target_val:
            dist_val = str(rng.randint(10000, 99999))
        needles = [f"ASSIGN: {chain_vars[0]} = {target_val}."]
        for a, b in zip(chain_vars[:-1], chain_vars[1:]):
            needles.append(f"ASSIGN: {b} = {a}.")
        needles.append(f"ASSIGN: {dist_vars[0]} = {dist_val}.")
        for a, b in zip(dist_vars[:-1], dist_vars[1:]):
            needles.append(f"ASSIGN: {b} = {a}.")
        prefix = "Memorize and track all variable assignments in the text below. Assignments are given in chronological order from top to bottom."
        suffix = f"Find all variables that are assigned the value {target_val} (directly or transitively). Reply with ONLY the comma-separated variable names."
        prompt, ntok = insert_and_pad_to_tokens(tok, prefix, needles, suffix, target_tokens, rng)
        items.append({
            "item_id": f"ruler_vt_{bucket_label}_{i:02d}",
            "task": "ruler_vt",
            "length_bucket": bucket_label,
            "prompt_tokens_est": ntok,
            "messages": [{"role": "user", "content": prompt}],
            "expected": chain_vars,
            "meta": {"target_val": target_val},
        })

    # 4. ruler_qa_hotpot: HotpotQA distractor docs + haystack padding
    for i in range(n_per_task):
        rng = random.Random(400000 + target_tokens + i)
        row = hotpot_rows[i]
        docs = []
        for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            docs.append(f"Document ({title}): " + " ".join(sents))
        prefix = "Answer the question based on the documents embedded in the following text. Only give me the exact short answer and do not output any other words."
        suffix = f"Question: {row['question']}\nAnswer:"
        prompt, ntok = insert_and_pad_to_tokens(tok, prefix, docs, suffix, target_tokens, rng)
        items.append({
            "item_id": f"ruler_qa_hotpot_{bucket_label}_{i:02d}",
            "task": "ruler_qa_hotpot",
            "length_bucket": bucket_label,
            "prompt_tokens_est": ntok,
            "messages": [{"role": "user", "content": prompt}],
            "expected": row["answer"],
            "meta": {"hotpot_id": row["id"], "type": row["type"]},
        })
    return items


def gen_mrcr_items(tok, mrcr_df, n_items: int = 40):
    """Select 40 8-needle MRCR rows fitting 60K..125K tokens in this tokenizer."""
    rng = random.Random(42)
    candidates = mrcr_df[mrcr_df["n_chars"].between(200000, 520000)].copy()
    candidates = candidates.sample(frac=1.0, random_state=42).reset_index(drop=True)
    selected = []
    for idx, row in candidates.iterrows():
        msgs = json.loads(row["prompt"])
        ntok = count_chat_tokens(tok, msgs)
        if 58000 <= ntok <= 125000:
            selected.append({
                "item_id": f"mrcr_8needle_{len(selected):02d}",
                "task": "mrcr_8needle",
                "length_bucket": "64k_124k",
                "prompt_tokens_est": ntok,
                "messages": msgs,
                "expected": row["answer"],
                "meta": {
                    "random_string_to_prepend": row["random_string_to_prepend"],
                    "n_needles": int(row["n_needles"]),
                    "desired_msg_index": int(row["desired_msg_index"]),
                },
            })
            if len(selected) >= n_items:
                break
    assert len(selected) == n_items, f"Only found {len(selected)} MRCR items in 58k..125k"
    return selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading HotpotQA validation...")
    hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation", revision=HOTPOT_REV)
    hotpot_rows = [hotpot[i] for i in range(60)]

    print("Loading OpenAI MRCR 8-needle parquets...")
    p0 = hf_hub_download(repo_id="openai/mrcr", filename="8needle/8needle_0.parquet", repo_type="dataset", revision=MRCR_REV)
    p1 = hf_hub_download(repo_id="openai/mrcr", filename="8needle/8needle_1.parquet", repo_type="dataset", revision=MRCR_REV)
    mrcr_df = pd.concat([pd.read_parquet(p0), pd.read_parquet(p1)], ignore_index=True)

    manifest = {}
    for fam, (repo, rev) in FAMILIES.items():
        out_path = args.out_dir / f"{fam}_eval.jsonl"
        if out_path.exists() and sum(1 for _ in open(out_path)) == 240:
            print(f"{out_path} already exists with 240 items, skipping")
            manifest[fam] = hashlib.sha256(out_path.read_bytes()).hexdigest()
            continue
        print(f"Building dataset for {fam} ({repo} @ {rev})...")
        tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)
        items = []
        items.extend(gen_ruler_items(tok, hotpot_rows[:25], 31744, "32k", n_per_task=25))
        items.extend(gen_ruler_items(tok, hotpot_rows[25:50], 126976, "128k", n_per_task=25))
        items.extend(gen_mrcr_items(tok, mrcr_df, n_items=40))
        with open(out_path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        manifest[fam] = hashlib.sha256(out_path.read_bytes()).hexdigest()
        print(f"Wrote {out_path} ({len(items)} items), sha256={manifest[fam][:12]}")

    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
