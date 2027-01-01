#!/bin/bash
# Run AI-OS.command
# Double-click in Finder (macOS) to start the native app from THIS checkout,
# without installing anything into /Applications.
# Terminal: ./"Run AI-OS.command"
#
# It runs `jarvis desktop` (native Qt window - no browser, no port) with this
# checkout's runtime if one exists, else the installed runtime at
# ~/AI-OS/app. The installed app is the normal way to launch AI-OS; this
# script is for development and for a quick start before installing.

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

say() { printf '%s\n' "$*"; }
fail() {
  printf '\nERROR: %s\n' "$*" >&2
  exit 1
}

RUNTIME="${AIOS_RUNTIME:-$HOME/AI-OS/app}"
PY=""
if [ -x "$RUNTIME/.venv/bin/python" ]; then
  PY="$RUNTIME/.venv/bin/python"
  cd "$RUNTIME"
elif [ -x "$HERE/.venv/bin/python" ]; then
  PY="$HERE/.venv/bin/python"
else
  fail "AI-OS is not installed yet. Run \"Install AI-OS.command\" first (it creates the runtime venv)."
fi

OUT_DIR="$(pwd)/out"
mkdir -p "$OUT_DIR" "$HOME/.jarvis/voice"

say "AI-OS desktop"
say "python:  $PY"
say "runtime: $(pwd)"
say "logs:    $OUT_DIR/app.log, $OUT_DIR/voice.log"

exec "$PY" -m jarvis.cli desktop \
  --config "$(pwd)/config/jarvis.yaml" \
  --voice-log "$OUT_DIR/voice.log" \
  --app-log "$OUT_DIR/app.log"
