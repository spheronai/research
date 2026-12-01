#!/usr/bin/env bash
# Node setup for Study 4 (Thinking-mode quantization on Qwen3.8-27B).
set -euo pipefail
R=${STUDY_ROOT:-$HOME/study4}
MODELS_DIR=${MODELS_DIR:-$HOME/models}
mkdir -p "$R/raw/env" "$R/raw/logs" "$MODELS_DIR"
exec > >(tee -a "$R/raw/logs/setup.log") 2>&1

echo "[$(date -u +%FT%TZ)] setup start"
sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv python3-dev build-essential jq curl bc ninja-build >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

VENV_VLLM="$R/venv-vllm"
VENV_EVAL="$R/venv-eval"
if [ ! -x "$VENV_VLLM/bin/vllm" ]; then
  uv venv -q --python 3.12 "$VENV_VLLM"
  VIRTUAL_ENV="$VENV_VLLM" uv pip install -q "vllm==0.34.0" "huggingface_hub[hf_xet]" hf_transfer ninja
fi
if [ ! -x "$VENV_EVAL/bin/python" ]; then
  uv venv -q --python 3.12 "$VENV_EVAL"
  VIRTUAL_ENV="$VENV_EVAL" uv pip install -q openai aiohttp datasets math-verify tqdm numpy
fi

# Pre-fetch & verify all 3 eval datasets + build mmlu_pro_hard393.jsonl from frozen IDs
"$VENV_EVAL/bin/python" - <<'PY'
import json
import os
from datasets import load_dataset
from pathlib import Path

ds24 = load_dataset("HuggingFaceH4/aime_2024", split="train")
ds25 = load_dataset("MathArena/aime_2025", split="train")
dsm  = load_dataset("HuggingFaceH4/MATH-500", split="test")
dsmm = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
print(f"Datasets OK: aime24={len(ds24)}, aime25={len(ds25)}, math500={len(dsm)}, mmlu_pro={len(dsmm)}")

study_root = Path(os.environ.get("STUDY_ROOT", str(Path.home() / "study4")))
ids = set(json.loads((study_root / "harness/mmlu_pro_hard393_ids.json").read_text()))
out_p = study_root / "harness/mmlu_pro_hard393.jsonl"
matched = [row for row in dsmm if row["question_id"] in ids]
matched.sort(key=lambda r: r["question_id"])
with open(out_p, "w") as f:
    for r in matched:
        f.write(json.dumps({
            "question_id": r["question_id"],
            "category": r["category"],
            "question": r["question"],
            "options": r["options"],
            "answer": r["answer"],
            "answer_index": r["answer_index"],
        }, ensure_ascii=False) + "\n")
print(f"Built {out_p} with {len(matched)}/{len(ids)} exact items")
assert len(matched) == len(ids), f"Mismatch: {len(matched)} != {len(ids)}"
PY

# Environment record
nvidia-smi -q > "$R/raw/env/nvidia-smi-q.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv > "$R/raw/env/gpu.csv"
VIRTUAL_ENV="$VENV_VLLM" uv pip freeze > "$R/raw/env/pip-freeze-vllm.txt"
VIRTUAL_ENV="$VENV_EVAL" uv pip freeze > "$R/raw/env/pip-freeze-eval.txt"
{ uname -a; lsb_release -a 2>/dev/null || true; nvcc --version 2>/dev/null || true; lscpu | head -20; free -g; df -h "$MODELS_DIR"; } > "$R/raw/env/system.txt"

cat > "$R/models.tsv" <<'EOF'
A	Qwen/Qwen3.8-27B	37561816e66b5b9153b1b64c10968c18c1e6f4a0
B	Qwen/Qwen3.8-27B-FP8	c3a462cc3d38cf351f3b26cbd763469eeb74ef81
C	unsloth/Qwen3.8-27B-NVFP4	f0b7c9e722f5565102fff8481c99e4d86ae099c7
D	cyankiwi/Qwen3.8-27B-AWQ-INT4	e3a700906e6a73ba4290b1873dc2ba8198527ab5
EOF
cp "$R/models.tsv" "$R/raw/env/models.tsv"

if [ ! -f "$R/raw/env/downloads.csv" ]; then
  echo "arm,repo,commit,seconds,gb" > "$R/raw/env/downloads.csv"
fi
while IFS=$'\t' read -r arm repo sha; do
  if [ -f "$MODELS_DIR/$arm/.download_done" ]; then
    echo "skip already downloaded $arm"
    continue
  fi
  echo "[$(date -u +%FT%TZ)] downloading $arm ($repo @ $sha)"
  t0=$(date +%s.%N)
  HF_HUB_ENABLE_HF_TRANSFER=1 "$VENV_VLLM/bin/hf" download "$repo" --revision "$sha" --local-dir "$MODELS_DIR/$arm" --quiet >/dev/null
  t1=$(date +%s.%N)
  gb=$(du -sb "$MODELS_DIR/$arm" | awk '{printf "%.1f", $1/1e9}')
  echo "$arm,$repo,$sha,$(echo "$t1 - $t0" | bc),$gb" >> "$R/raw/env/downloads.csv"
  touch "$MODELS_DIR/$arm/.download_done"
done < "$R/models.tsv"

"$VENV_VLLM/bin/vllm" download-kernels && echo KERNELS_OK
cat "$R/raw/env/downloads.csv"
echo "[$(date -u +%FT%TZ)] SETUP_DONE"
