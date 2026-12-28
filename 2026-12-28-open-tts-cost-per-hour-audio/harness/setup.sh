#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
export HF_HUB_DISABLE_XET=1
export PATH="$HOME/.local/bin:$PATH"

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HARNESS_DIR="$STUDY_DIR/harness"
VENV_ROOT="${VENV_ROOT:-$STUDY_DIR/.venvs}"
mkdir -p "$VENV_ROOT"

sudo apt-get update -y
sudo apt-get install -y espeak-ng ffmpeg libsndfile1 git curl wget jq

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# Download deterministic 8s public-domain English reference audio (F5-TTS official example)
if [ ! -f "$HARNESS_DIR/ref_voice.wav" ]; then
  curl -fsSL -o "$HARNESS_DIR/ref_voice.wav" \
    "https://raw.githubusercontent.com/SWivid/F5-TTS/main/src/f5_tts/infer/examples/basic/basic_ref_en.wav"
fi
printf "Some call me nature, others call me mother nature.\n" > "$HARNESS_DIR/ref_voice.txt"

make_venv() {
  local name="$1"
  shift
  local vdir="$VENV_ROOT/$name"
  if [ ! -f "$vdir/.ready" ]; then
    uv venv --python 3.11 "$vdir"
    uv pip install --python "$vdir/bin/python" --upgrade pip "$@"
    touch "$vdir/.ready"
  fi
}

make_venv kokoro "kokoro>=0.9.4" "soundfile" "numpy" "torch<2.11" "huggingface_hub" "pip"
make_venv chatterbox "chatterbox-tts" "setuptools<81" "torch" "torchaudio" "soundfile" "numpy" "huggingface_hub"
make_venv qwen_tts "qwen-tts" "torch" "soundfile" "numpy" "huggingface_hub"
make_venv f5 "f5-tts" "torch" "torchaudio" "soundfile" "numpy" "huggingface_hub"
make_venv orpheus "vllm>=0.8.0" "snac" "torch" "soundfile" "numpy" "transformers" "huggingface_hub"
make_venv eval "openai-whisper" "git+https://github.com/sarulab-speech/UTMOSv2.git" "jiwer" "soundfile" "torch" "torchaudio" "numpy" "librosa"

echo "Setup complete in $VENV_ROOT"
