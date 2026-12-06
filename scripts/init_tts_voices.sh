#!/usr/bin/env bash
# Seed curated default host reference voice clips (host_a, host_b) into
# <MODELS_DIR>/tts-voices/ via a running live-stt server's Kokoro endpoint
# (or upload custom WAV clips via POST /api/tts-voices).
#
# Usage:
#   BASE_URL=http://127.0.0.1:4031 ./scripts/init_tts_voices.sh
set -euo pipefail

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    echo "Usage: BASE_URL=http://127.0.0.1:8000 $0"
    echo "Seeds host_a and host_b reference WAV clips via POST /v1/audio/speech + POST /api/tts-voices."
    exit 0
fi

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"

seed_voice() {
    local voice_id="$1"
    local kokoro_voice="$2"
    local transcript="$3"
    local tmp_wav
    tmp_wav="$(mktemp /tmp/lstt-voice-XXXXXX.wav)"
    trap 'rm -f "$tmp_wav"' RETURN

    echo "==> Generating reference clip for '${voice_id}' from kokoro-82m-v1 (${kokoro_voice})"
    curl -fsS -X POST "${BASE_URL}/v1/audio/speech" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"kokoro-82m-v1\",\"voice\":\"${kokoro_voice}\",\"input\":\"${transcript}\",\"response_format\":\"wav\"}" \
        -o "$tmp_wav"

    echo "==> Uploading '${voice_id}' to ${BASE_URL}/api/tts-voices"
    curl -fsS -X POST "${BASE_URL}/api/tts-voices" \
        -F "voice_id=${voice_id}" \
        -F "transcript=${transcript}" \
        -F "language=en" \
        -F "file=@${tmp_wav};type=audio/wav"
    echo ""
}

seed_voice "host_a" "af_heart" "Welcome back everyone! Today we are exploring how open weights speech synthesis works in real time on local hardware."
seed_voice "host_b" "am_adam" "Thanks for having me! It is genuinely exciting to see conversational pacing and warmth running completely offline."
