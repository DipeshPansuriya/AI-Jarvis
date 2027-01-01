#!/usr/bin/env bash
# Regenerate the fixed test utterance: 16 kHz mono 16-bit PCM wav.
# Uses macOS `say` + ffmpeg (both already on this machine).
set -euo pipefail
cd "$(dirname "$0")/.."
say -o /tmp/jarvis_hello.aiff "Jarvis, what time is it?"
ffmpeg -y -loglevel error -i /tmp/jarvis_hello.aiff -ar 16000 -ac 1 -c:a pcm_s16le tests/fixtures/hello.wav
echo "wrote tests/fixtures/hello.wav"