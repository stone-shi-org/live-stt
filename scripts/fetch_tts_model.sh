#!/usr/bin/env bash
# Pre-fetch Hugging Face weights for any LS-21 GPU TTS model into ./models/tts/<model_key>/
# (Docker volume ai_live-stt-models -> /models/tts/<model_key>/), so runtime sidecars can
# load offline with zero outbound HF traffic and survive container recreates.
#
# Usage:
#   ./scripts/fetch_tts_model.sh qwen3-tts-1.7b
#   ./scripts/fetch_tts_model.sh orpheus-3b dia-1.6b
#   MODELS_DIR=/models ./scripts/fetch_tts_model.sh all
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."

MODELS_DIR="${MODELS_DIR:-models}"
TTS_MODELS_DIR="${MODELS_DIR}/tts"
mkdir -p "$TTS_MODELS_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

declare -A REPOS=(
    ["orpheus-3b"]="canopylabs/orpheus-3b-0.1-ft hubertsiuzdak/snac_24khz"
    ["qwen3-tts-1.7b"]="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    ["chatterbox"]="ResembleAI/chatterbox"
    ["dia-1.6b"]="nari-labs/Dia-1.6B-0626"
    ["moss-ttsd-8b"]="OpenMOSS-Team/MOSS-TTSD-v1.0 OpenMOSS-Team/MOSS-Audio-Tokenizer"
    ["vibevoice-7b"]="vibevoice/VibeVoice-7B-hf"
)

fetch_one() {
    local key="$1"
    local repo_list="${REPOS[$key]:-}"
    if [ -z "$repo_list" ]; then
        echo "ERROR: unknown GPU TTS model '$key'. Known: ${!REPOS[*]}" >&2
        return 1
    fi
    local idx=0
    for repo in $repo_list; do
        local target_dir
        if [ "$idx" -eq 0 ]; then
            target_dir="${TTS_MODELS_DIR}/${key}"
        else
            target_dir="${TTS_MODELS_DIR}/${key}-secondary"
        fi
        echo "==> Downloading ${repo} -> ${target_dir}"
        "$PYTHON_BIN" - "$repo" "$target_dir" <<'PY'
import os, sys
from huggingface_hub import snapshot_download

repo_id, local_dir = sys.argv[1], sys.argv[2]
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("LSTT_DIARIZATION_HF_TOKEN") or None
snapshot_download(repo_id=repo_id, local_dir=local_dir, token=token)
print(f"Downloaded {repo_id} to {local_dir}")
PY
        idx=$((idx + 1))
    done
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    echo "Usage: MODELS_DIR=models $0 [--list | all | <model_key>...]"
    echo "Models: orpheus-3b qwen3-tts-1.7b chatterbox dia-1.6b moss-ttsd-8b vibevoice-7b"
    exit 0
fi

if [ "${1:-}" = "--list" ]; then
    printf "%s\n" orpheus-3b qwen3-tts-1.7b chatterbox dia-1.6b moss-ttsd-8b vibevoice-7b
    exit 0
fi

if [ $# -eq 0 ] || [ "$1" = "all" ]; then
    for key in orpheus-3b qwen3-tts-1.7b chatterbox dia-1.6b moss-ttsd-8b vibevoice-7b; do
        fetch_one "$key"
    done
else
    for key in "$@"; do
        fetch_one "$key"
    done
fi
