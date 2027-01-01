#!/usr/bin/env bash
# Haru-4B 8-bit pilot - manual runbook helper.
#
#   scripts/haru-pilot.sh doctor
#   scripts/haru-pilot.sh fetch            # one-time 6.6 GB 8-bit download
#   scripts/haru-pilot.sh preflight        # load the model, print RSS/peak
#   scripts/haru-pilot.sh serve            # start harud on $HARU_PORT (real model)
#   scripts/haru-pilot.sh serve --fake     # fake engine, no model (wiring test)
#   scripts/haru-pilot.sh trial [--fake] [user.wav]
#   scripts/haru-pilot.sh measure [user.wav]   # offline, 60 s tail, pass/fail
#   scripts/haru-pilot.sh stop             # stop helper, restore Splash
#   scripts/haru-pilot.sh config           # print the app.haru block to paste
#
# The Qt app is enabled separately by setting app.haru.enabled: true (and the
# paths below) in config/jarvis.yaml; see docs/research/haru-pilot-plan.md.
# This script never starts a paid service and never runs a model in tests.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${HARU_CONFIG:-$ROOT/config/jarvis.yaml}"
LOGDIR="${HARU_LOGDIR:-$ROOT/.haru}"
HELPER_LOG="$LOGDIR/harud.log"
PIDFILE="$LOGDIR/harud.pid"
HOST="${HARU_HOST:-127.0.0.1}"
PORT="${HARU_PORT:-47721}"
SPLASH="${HARU_SPLASH:-quit}"          # quit | none: stop restores Splash
LOADER="${HARU_LOADER:-eightbit}"
QUANTIZE="${HARU_QUANTIZE:-8}"
MAX_RSS="${HARU_MAX_RSS_MB:-9000}"
TAIL_S="${HARU_TAIL_S:-15}"
MAX_FIRST="${HARU_MAX_FIRST_AUDIO_S:-3}"
MAX_STEP="${HARU_MAX_STEP_P95_MS:-133}"

mkdir -p "$LOGDIR"

pick_python() {
  if [ -n "${HARU_PYTHON:-}" ]; then echo "$HARU_PYTHON"; return; fi
  local candidate
  for candidate in "$ROOT/.haru-venv/bin/python" "$ROOT/.venv/bin/python" "$HOME/.haru-venv/bin/python" /opt/haru/.venv/bin/python; do
    if [ -x "$candidate" ]; then echo "$candidate"; return; fi
  done
  echo "python3"
}
PY="$(pick_python)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

repo_python() {
  if [ -x "$ROOT/.venv/bin/python" ]; then echo "$ROOT/.venv/bin/python"; else echo "$PY"; fi
}

config_value() {
  # config_value <yaml-key-under-app.haru>
  repo_python - "$CONFIG" "$1" <<'PY'
import sys
import yaml
path, key = sys.argv[1], sys.argv[2]
try:
    cfg = yaml.safe_load(open(path)) or {}
except Exception:
    print("")
    raise SystemExit(0)
block = (cfg.get("app") or {}).get("haru") or {}
value = block.get(key, "")
if isinstance(value, (dict, list)):
    value = yaml.safe_dump(value).strip()
print("" if value is None else value)
PY
}

need_paths() {
  if [ -z "${MODEL:-}" ]; then MODEL="$(config_value model_dir)"; fi
  if [ -z "${REFERENCE:-}" ]; then REFERENCE="$(config_value reference)"; fi
  if [ -z "${CARD:-}" ]; then CARD="$(config_value card)"; fi
  local missing=0
  [ -n "$MODEL" ] && [ -d "$MODEL" ] || { echo "missing model_dir (set HARU_MODEL or app.haru.model_dir): ${MODEL:-<empty>}" >&2; missing=1; }
  [ -n "$REFERENCE" ] && [ -f "$REFERENCE" ] || { echo "missing reference (set HARU_REFERENCE or app.haru.reference): ${REFERENCE:-<empty>}" >&2; missing=1; }
  [ -n "$CARD" ] && [ -f "$CARD" ] || { echo "missing card (set HARU_CARD or app.haru.card): ${CARD:-<empty>}" >&2; missing=1; }
  return "$missing"
}

port_open() {
  if command -v nc >/dev/null 2>&1; then
    nc -z "$HOST" "$PORT" >/dev/null 2>&1
  else
    (exec 3<>"/dev/tcp/$HOST/$PORT") >/dev/null 2>&1
  fi
}

wait_port() {
  local deadline=$((SECONDS + ${1:-30}))
  until port_open; do
    if [ -f "$PIDFILE" ] && ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "harud exited during startup; see $HELPER_LOG" >&2
      return 1
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      echo "harud did not open $HOST:$PORT within ${1:-30}s; see $HELPER_LOG" >&2
      return 1
    fi
    sleep 0.2
  done
}

cmd_preflight() {
  need_paths
  echo "== helper environment =="
  "$PY" - <<'PY' || true
try:
    import mlx.core as mx
    print("mlx", mx.__version__ if hasattr(mx, "__version__") else "ok")
except Exception as exc:
    print("mlx: NOT AVAILABLE:", exc)
try:
    import haru_mlx
    print("haru_mlx ok")
except Exception as exc:
    print("haru_mlx: NOT AVAILABLE:", exc)
PY
  echo "== model/deps =="
  "$PY" -m jarvis.haru doctor --model "$MODEL" --port "$PORT" || true
  echo "== load (no audio) =="
  "$PY" -m jarvis.haru preflight \
    --model "$MODEL" --reference "$REFERENCE" --card "$CARD" \
    --loader "$LOADER" --quantize "$QUANTIZE" --max-rss-mb "$MAX_RSS"
}

cmd_serve() {
  local fake=0
  if [ "${1:-}" = "--fake" ]; then fake=1; shift; fi
  if [ "$fake" -eq 0 ]; then need_paths; fi
  if port_open; then
    echo "harud already listening on $HOST:$PORT (pid $(cat "$PIDFILE" 2>/dev/null || echo ?))"
    return 0
  fi
  local args=(--host "$HOST" --port "$PORT")
  if [ "$fake" -eq 1 ]; then
    args=(--fake "${args[@]}")
  else
    args=(--model "$MODEL" --reference "$REFERENCE" --card "$CARD"
          --loader "$LOADER" --quantize "$QUANTIZE" --max-rss-mb "$MAX_RSS" "${args[@]}")
  fi
  echo "starting harud on $HOST:$PORT (log $HELPER_LOG) ..."
  # shellcheck disable=SC2086
  nohup "$PY" -m jarvis.haru serve "${args[@]}" >>"$HELPER_LOG" 2>&1 &
  echo $! >"$PIDFILE"
  if wait_port 30; then
    echo "harud listening on $HOST:$PORT (pid $(cat "$PIDFILE"))"
    [ "$fake" -eq 1 ] || echo "NOTE: the app must unload Splash for the voice session (splash.action: quit)."
  else
    echo "see $HELPER_LOG" >&2
    return 1
  fi
}

cmd_stop() {
  local restored=0
  if [ -f "$PIDFILE" ]; then
    local pid
    pid="$(cat "$PIDFILE" 2>/dev/null || true)"
    if [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      sleep 0.5
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$PIDFILE"
  fi
  pkill -f "jarvis.haru serve.*--port $PORT" 2>/dev/null || true
  if [ "$SPLASH" = "quit" ]; then
    if pgrep -f "/Applications/Splash.app/Contents/MacOS/Splash" >/dev/null 2>&1; then
      osascript -e 'tell application "Splash" to quit' 2>/dev/null || true
      restored=1
    fi
  fi
  echo "harud stopped; splash restored: $([ "$restored" -eq 1 ] && echo yes || echo 'no/nothing to do')"
}

cmd_trial() {
  local fake=0
  if [ "${1:-}" = "--fake" ]; then fake=1; shift; fi
  local user="${1:-${HARU_USER_WAV:-$ROOT/tests/fixtures/hello.wav}}"
  if [ "$fake" -eq 0 ]; then need_paths; fi
  [ -f "$user" ] || { echo "user wav not found: $user" >&2; exit 2; }
  local args=(--user "$user" --out "${HARU_OUT:-$LOGDIR/reply.wav}" --tail-s "$TAIL_S")
  if [ "$fake" -eq 1 ]; then
    args=(--fake "${args[@]}")
  else
    args=(--model "$MODEL" --reference "$REFERENCE" --card "$CARD"
          --loader "$LOADER" --quantize "$QUANTIZE" --max-rss-mb "$MAX_RSS" "${args[@]}")
  fi
  if [ -n "$MAX_FIRST" ]; then args+=(--max-first-audio-s "$MAX_FIRST"); fi
  if [ -n "$MAX_STEP" ]; then args+=(--max-step-p95-ms "$MAX_STEP"); fi
  echo "== trial (offline: wire/compute only, not device latency) =="
  "$PY" -m jarvis.haru trial "${args[@]}"
}

cmd_measure() {
  local user="${1:-${HARU_USER_WAV:-}}"
  if [ -z "$user" ]; then echo "usage: haru-pilot.sh measure /path/to/24k+-mono.wav" >&2; exit 2; fi
  TAIL_S="${HARU_MEASURE_TAIL_S:-60}" HARU_MAX_FIRST_AUDIO_S="$MAX_FIRST" HARU_MAX_STEP_P95_MS="$MAX_STEP" \
    cmd_trial "$user"
}

cmd_config() {
  cat <<YAML
  # Paste under app: in config/jarvis.yaml (pilot, off by default).
  haru:
    enabled: true
    model_dir: "$MODEL"
    reference: "$REFERENCE"
    card: "$CARD"
    host: $HOST
    port: $PORT
    auto_start: true
    trigger: ptt
    loader: $LOADER
    quantize: $QUANTIZE
    max_process_rss_mb: $MAX_RSS
    splash:
      action: quit
      relaunch: true
YAML
  echo
  echo "Then: scripts/haru-pilot.sh serve   (or set auto_start and let the app spawn it)"
  echo "and enable the mic toggle in the app. The pilot is OFF unless enabled: true."
}

cmd_doctor() {
  echo "== python =="
  echo "helper: $PY"
  "$PY" -c "import sys; print(sys.version)" || true
  echo "== model files =="
  if [ -n "${MODEL:-}" ]; then
    [ -d "$MODEL" ] && echo "model_dir: OK ($MODEL)" || echo "model_dir: MISSING ($MODEL)"
    [ -f "$MODEL/config.json" ] && echo "config.json: OK" || echo "config.json: missing (official loader needs it)"
    ls "$MODEL"/*.safetensors >/dev/null 2>&1 && echo "safetensors: OK" || echo "safetensors: missing"
    [ -f "$MODEL/load_haru_8bit.py" ] && echo "8-bit loader: OK" || echo "8-bit loader: missing (needed by loader: eightbit)"
  else
    echo "model_dir: not set (use HARU_MODEL or app.haru.model_dir)"
  fi
  echo "== deps =="
  "$PY" - <<'PY' || true
for mod in ("mlx.core", "haru_mlx", "numpy", "soundfile"):
    try:
        __import__(mod)
        print(f"{mod}: ok")
    except Exception as exc:
        print(f"{mod}: MISSING ({exc})")
PY
  echo "== helper port =="
  if port_open; then echo "$HOST:$PORT: open"; else echo "$HOST:$PORT: closed"; fi
  echo "== splash =="
  if pgrep -f "/Applications/Splash.app/Contents/MacOS/Splash" >/dev/null 2>&1; then
    echo "Splash: running (unload it for the voice session; app splash.action: quit)"
  else
    echo "Splash: not running"
  fi
  echo "== swap =="
  sysctl -n vm.swapusage 2>/dev/null || true
}

case "${1:-help}" in
  doctor) cmd_doctor ;;
  fetch)
    dest="${HARU_MODEL_DEST:-$HOME/.cache/haru/Haru-4B-mlx-8bit}"
    echo "downloading the 8-bit MLX conversion (6.6 GB, Apache-2.0) to $dest ..."
    "$PY" -m jarvis.haru fetch --repo "${HARU_REPO:-nano16/Haru-4B-mlx-8bit}" --dest "$dest"
    ;;
  preflight) cmd_preflight ;;
  serve) shift; cmd_serve "$@" ;;
  stop) cmd_stop ;;
  trial) shift; cmd_trial "$@" ;;
  measure) shift; cmd_measure "${1:-}" ;;
  config) MODEL="${MODEL:-$(config_value model_dir)}"; REFERENCE="${REFERENCE:-$(config_value reference)}"; CARD="${CARD:-$(config_value card)}"; cmd_config ;;
  help|-h|--help) sed -n '2,20p' "${BASH_SOURCE[0]}" ;;
  *) echo "unknown command: $1 (try --help)" >&2; exit 2 ;;
esac