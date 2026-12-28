#!/usr/bin/env python3
"""Arm F: unsloth/orpheus-3b-0.1-ft (vLLM + SNAC 24kHz) benchmark runner."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from snac import SNAC
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams, TokensPrompt

from bench_common import run_benchmark

MODEL_REPO = "unsloth/orpheus-3b-0.1-ft"
MODEL_SHA = "eae2b6e5e429c81b95ac42a883ac64f126583d43"
STOP_TOKEN_ID = 128258
AUDIO_TOKEN_OFFSET = 128266


def decode_snac(token_ids, snac_model):
    # Filter to valid audio code tokens (>= 128266) up to first stop token
    codes = []
    for tid in token_ids:
        if tid == STOP_TOKEN_ID:
            break
        if tid >= AUDIO_TOKEN_OFFSET:
            idx = len(codes)
            code = tid - AUDIO_TOKEN_OFFSET - ((idx % 7) * 4096)
            if 0 <= code < 4096:
                codes.append(code)
    n_frames = len(codes) // 7
    if n_frames == 0:
        return np.zeros(0, dtype=np.float32)
    codes = codes[: n_frames * 7]
    c0, c1, c2 = [], [], []
    for j in range(n_frames):
        i = 7 * j
        c0.append(codes[i])
        c1.extend([codes[i + 1], codes[i + 4]])
        c2.extend([codes[i + 2], codes[i + 3], codes[i + 5], codes[i + 6]])
    t0 = torch.tensor([c0], device="cuda", dtype=torch.int32)
    t1 = torch.tensor([c1], device="cuda", dtype=torch.int32)
    t2 = torch.tensor([c2], device="cuda", dtype=torch.int32)
    with torch.inference_mode():
        audio_hat = snac_model.decode([t0, t1, t2])
    return audio_hat.squeeze().detach().cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quality-limit", type=int, default=180)
    args = ap.parse_args()

    harness_dir = Path(__file__).resolve().parent
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_SHA)
    llm = LLM(
        model=MODEL_REPO,
        revision=MODEL_SHA,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.75,
        seed=0,
    )
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().cuda()
    sampling = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        repetition_penalty=1.1,
        max_tokens=2000,
        stop_token_ids=[STOP_TOKEN_ID],
        seed=0,
    )

    def make_prompt(text: str) -> TokensPrompt:
        ids = tokenizer(f"tara: {text}", return_tensors=None).input_ids
        return TokensPrompt(prompt_token_ids=[128259] + ids + [128009, 128260, 128261, 128257])

    def synth_one(text: str):
        outs = llm.generate([make_prompt(text)], sampling, use_tqdm=False)
        wav = decode_snac(outs[0].outputs[0].token_ids, snac_model)
        return wav, 24000

    def synth_batch(texts, concurrency: int):
        if concurrency == 1:
            out = []
            for t in texts:
                t0 = time.perf_counter()
                w, sr = synth_one(t)
                out.append((w, sr, time.perf_counter() - t0))
            return out

        out = []
        for i in range(0, len(texts), concurrency):
            chunk = texts[i : i + concurrency]
            prompts = [make_prompt(t) for t in chunk]
            t0 = time.perf_counter()
            res = llm.generate(prompts, sampling, use_tqdm=False)
            wavs = [decode_snac(r.outputs[0].token_ids, snac_model) for r in res]
            torch.cuda.synchronize()
            lat = time.perf_counter() - t0
            for w in wavs:
                out.append((w, 24000, lat))
        return out

    run_benchmark(
        arm_id="F_orpheus_3b",
        model_repo=MODEL_REPO,
        model_sha=MODEL_SHA,
        gpu_tag=args.gpu,
        out_root=args.out,
        harness_dir=harness_dir,
        synth_one=synth_one,
        synth_batch=synth_batch,
        quality_limit=args.quality_limit,
        extra_env={"voice": "tara", "snac": "hubertsiuzdak/snac_24khz", "dtype": "bfloat16"},
    )


if __name__ == "__main__":
    main()
