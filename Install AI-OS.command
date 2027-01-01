#!/bin/bash
# Install AI-OS.command
# Double-click in Finder (macOS) to install the native app.
#
# Terminal:
#   ./"Install AI-OS.command"            install or update (runtime + /Applications app)
#   ./"Install AI-OS.command" --refresh  re-copy THIS repo into the runtime and relaunch
#   ./"Install AI-OS.command" --check    verify an existing install, change nothing
#
# Why a runtime copy: the checkout usually lives under ~/Desktop, which macOS
# treats as a protected folder and gates behind a "would like to access files
# in your Desktop folder" prompt on every launch. The app therefore runs a copy
# at ~/AI-OS/app (override with AIOS_RUNTIME), so it needs no Desktop access at
# all. --refresh pushes later code changes into that copy.
#
# Builds ~/AI-OS/app/.venv with Python 3.12 (uv), installs exactly the versions in
# uv.lock there (scripts/runtime_deps.sh), verifies every runtime import, then
# replaces /Applications/AI-OS.app (or ~/Applications) and points it at the
# runtime. No sudo, no secrets, no network services started.

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

MODE="install"
for arg in "$@"; do
  case "$arg" in
    --check) MODE="check" ;;
    --refresh) MODE="refresh" ;;
    -h|--help)
      sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      printf 'Unknown option: %s\n' "$arg" >&2
      exit 2
      ;;
  esac
done

say() { printf '%s\n' "$*"; }
fail() {
  printf '\nERROR: %s\n' "$*" >&2
  exit 1
}

# Keep a double-clicked Terminal window readable on failure (interactive only).
on_exit() {
  rc=$?
  trap - EXIT
  if [ "$rc" -ne 0 ] && [ -t 0 ]; then
    printf '\nPress Return to close this window.\n'
    read -r _ || true
  fi
  exit "$rc"
}
trap on_exit EXIT

RUNTIME="${AIOS_RUNTIME:-$HOME/AI-OS/app}"
RT_PY="$RUNTIME/.venv/bin/python"

say "AI-OS installer"
say "repo:    $HERE"
say "runtime: $RUNTIME"
say "mode:    $MODE"

[ -f "$HERE/pyproject.toml" ] || fail "pyproject.toml is missing in $HERE - is this the AI-Jarvis repo?"
[ -f "$HERE/AI-OS.app/Contents/Info.plist" ] || fail "AI-OS.app/Contents/Info.plist is missing from $HERE"
[ -x "$HERE/AI-OS.app/Contents/MacOS/AI-OS" ] || fail "AI-OS.app/Contents/MacOS/AI-OS is missing or not executable in $HERE"

[ -f "$HERE/scripts/english_helper.sh" ] || fail "scripts/english_helper.sh is missing from $HERE"
source "$HERE/scripts/english_helper.sh"
[ -f "$HERE/scripts/runtime_deps.sh" ] || fail "scripts/runtime_deps.sh is missing from $HERE"
source "$HERE/scripts/runtime_deps.sh"

# --- 1/5: uv ---------------------------------------------------------------
if [ "$MODE" = "check" ]; then
  say "uv:      skipped (--check)"
else
  if ! command -v uv >/dev/null 2>&1; then
    fail "uv is not installed. Install it once with: brew install uv   (or: curl -LsSf https://astral.sh/uv/install.sh | sh)   then run this again."
  fi
  UV="$(command -v uv)"
  say "uv:      $UV ($("$UV" --version 2>/dev/null || echo 'version unknown'))"
fi

# --- 2/5: runtime copy (outside ~/Desktop, so no folder-permission prompt) --
if [ "$MODE" = "check" ]; then
  if [ -x "$RT_PY" ]; then
    say "runtime: present ($("$RT_PY" -c 'import sys; print("Python %d.%d.%d" % sys.version_info[:3])'))"
  else
    say "runtime: MISSING - run ./\"Install AI-OS.command\" (or --refresh) first"
  fi
else
  [ "$RUNTIME" != "$HERE" ] || fail "the runtime must differ from the checkout (refusing to copy the repo onto itself)"
  case "$RUNTIME" in
    *Desktop*) say "warning: the runtime path is inside ~/Desktop; macOS may still ask for Desktop access" ;;
  esac
  mkdir -p "$RUNTIME" || fail "cannot create $RUNTIME"
  say "runtime: copying sources to $RUNTIME (code only: no .git, no out/, no .venv)"
  /usr/bin/rsync -a --delete \
    --exclude '.git' \
    --exclude '.venv' \
    --exclude 'out' \
    --exclude '__pycache__' \
    --exclude '.pytest_cache' \
    --exclude '.ruff_cache' \
    --exclude '*.pyc' \
    "$HERE"/ "$RUNTIME"/ || fail "could not copy the repo into $RUNTIME"
  chmod +x "$RUNTIME/Install AI-OS.command" "$RUNTIME/Run AI-OS.command" \
    "$RUNTIME/AI-OS.app/Contents/MacOS/AI-OS" 2>/dev/null || true

  if [ ! -x "$RT_PY" ]; then
    say "venv:    creating $RUNTIME/.venv with Python 3.12"
    "$UV" venv --python 3.12 "$RUNTIME/.venv" \
      || fail "could not create the runtime venv with Python 3.12 (install it with: uv python install 3.12)"
  else
    say "venv:    reusing $RUNTIME/.venv ($("$RT_PY" -c 'import sys; print("Python %d.%d" % sys.version_info[:2])'))"
  fi

  PY_VERSION="$("$RT_PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
  [ "$PY_VERSION" = "3.12" ] || fail "the runtime venv runs Python $PY_VERSION, but Jarvis needs 3.12"

  # Tell the runtime copy (it has no .git) which commit it is and where its source lives (row 2405):
  # writes $RUNTIME/.build-info.json and sets update.repo in the runtime config. Never blocks the install.
  "$RT_PY" "$HERE/scripts/write_build_info.py" "$HERE" "$RUNTIME" || say "build:   warning: could not record the build info (updates may not find this source)"

  say "deps:    installing the exact versions in uv.lock into the runtime"
  install_runtime_deps "$RT_PY" "$UV" "$RUNTIME" \
    || fail "dependency install failed. Re-run this installer; check the messages above (network, Xcode CLT, uv version)."
fi

# --- 3/5: verify the runtime ----------------------------------------------
if [ "$MODE" = "check" ]; then
  say "verify:  skipped (--check)"
elif [ -x "$RT_PY" ]; then
  say "verify:  checking runtime imports"
  VERIFY_LOG="$RUNTIME/out/install-check.log"
  mkdir -p "$RUNTIME/out"
  if ! "$RT_PY" - >"$VERIFY_LOG" 2>&1 <<'PY'
import importlib
import sys

required = {
    "jarvis": "the project itself",
    "jarvis.desktop_qt": "the native desktop app (PySide6 / Qt 6)",
    "jarvis.desktop": "the Tk fallback UI",
    "PySide6.QtWidgets": "PySide6-Essentials ([desktop] extra)",
    "yaml": "pyyaml",
    "numpy": "numpy",
    "faster_whisper": "STT (faster-whisper)",
    "kokoro": "TTS (kokoro)",
    "silero_vad": "VAD (silero-vad)",
    "sounddevice": "mic capture ([mic] extra)",
    "openwakeword": "wake word ([wakeword] extra)",
    "browser_use": "browser backend ([browser] extra)",
}
missing = []
for name, label in required.items():
    try:
        importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - report every missing import
        missing.append(f"{name} ({label}): {exc}")
if missing:
    print("missing imports:")
    for line in missing:
        print("  - " + line)
    sys.exit(1)
import tkinter  # noqa: F401 - the Tk fallback must exist, not just import
print("imports ok:", ", ".join(sorted(required)))
PY
  then
    say "verify:  FAILED - details:"
    sed -n '1,40p' "$VERIFY_LOG" >&2 || true
    fail "runtime imports are incomplete; the install did not finish cleanly."
  fi
  say "verify:  imports ok"
  if ! ( cd "$RUNTIME" && "$RT_PY" -m jarvis.cli stages >/dev/null 2>&1 ); then
    fail "the 'jarvis' entry point does not run (see: $RT_PY -m jarvis.cli stages)."
  fi
  say "verify:  jarvis CLI ok"
fi

# Optional but needed for the web dashboard's Mic button; the desktop app does
# not use it (it records with sounddevice directly).
if command -v ffmpeg >/dev/null 2>&1; then
  say "ffmpeg:  $(command -v ffmpeg)"
else
  say "ffmpeg:  NOT FOUND (only the optional web dashboard needs it): brew install ffmpeg"
fi

# --- 4/5: the app bundle ---------------------------------------------------
FOUND_APP=""
for candidate in "/Applications/AI-OS.app" "$HOME/Applications/AI-OS.app"; do
  if [ -d "$candidate" ]; then
    FOUND_APP="$candidate"
    break
  fi
done

if [ "$MODE" = "check" ]; then
  if [ -n "$FOUND_APP" ] && [ -x "$FOUND_APP/Contents/MacOS/AI-OS" ]; then
    REPO_PTR="$(head -n 1 "$FOUND_APP/Contents/Resources/repo.txt" 2>/dev/null || true)"
    say "app:     $FOUND_APP"
    say "app:     runtime pointer: ${REPO_PTR:-MISSING (re-run without --check)}"
    if [ "$REPO_PTR" != "$RUNTIME" ]; then
      say "app:     WARNING: the app points somewhere else; re-run without --check"
    fi
  else
    say "app:     not installed yet in /Applications or ~/Applications"
  fi
  if [ -z "$FOUND_APP" ]; then
    say "CHECK FAILED: AI-OS is not installed; run ./\"Install AI-OS.command\"."
    exit 1
  fi

  # The icon is part of the install contract: the bundle must carry the .icns
  # and the plist must point LaunchServices at it, or the grid shows a blank icon.
  ICON_DST="$FOUND_APP/Contents/Resources/AppIcon.icns"
  ICON_KEY="$(/usr/bin/plutil -extract CFBundleIconFile raw "$FOUND_APP/Contents/Info.plist" 2>/dev/null || true)"
  if [ -f "$ICON_DST" ] && [ "$ICON_KEY" = "AppIcon" ]; then
    say "icon:    AppIcon.icns present, CFBundleIconFile=AppIcon"
  else
    say "CHECK FAILED: app icon is missing or CFBundleIconFile is '${ICON_KEY:-MISSING}' (re-run install)"
    exit 1
  fi
  if [ -x "$RT_PY" ] && ! check_english_helper "$RT_PY"; then
    say "CHECK FAILED: English speech helper is missing or does not load."
    exit 1
  fi
  if [ -x "$RT_PY" ] && ! check_runtime_deps "$RT_PY" "" "$RUNTIME"; then
    say "CHECK FAILED: the installed versions are not the tested ones."
    exit 1
  fi
  say ""
  if [ -x "$RT_PY" ] && [ -n "$FOUND_APP" ]; then
    say "CHECK OK: AI-OS is installed (runtime $RUNTIME, app $FOUND_APP)."
  else
    say "CHECK FAILED: install is incomplete; run ./\"Install AI-OS.command\"."
    exit 1
  fi
  say "Launch: Spotlight (Cmd-Space) or Launchpad -> \"AI-OS\"."
  exit 0
fi

if [ -w /Applications ]; then
  APP_DEST="/Applications/AI-OS.app"
else
  APP_DEST="$HOME/Applications/AI-OS.app"
  mkdir -p "$HOME/Applications" || fail "cannot create $HOME/Applications"
  say "app:     /Applications is not writable; installing to ~/Applications"
fi
case "$APP_DEST" in
  */AI-OS.app) : ;;
  *) fail "refusing to write the app bundle to an unexpected path: $APP_DEST" ;;
esac

# Stop the previous instance so the refreshed bundle is what launches next.
LOCK_PID_FILE="$RUNTIME/out/.aios-app.lock/pid"
if [ -f "$LOCK_PID_FILE" ]; then
  OLD_PID="$(cat "$LOCK_PID_FILE" 2>/dev/null || true)"
  if [ -n "${OLD_PID:-}" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    say "app:     stopping the running AI-OS instance (pid $OLD_PID)"
    kill -TERM "$OLD_PID" 2>/dev/null || true
    for _ in $(seq 1 25); do
      kill -0 "$OLD_PID" 2>/dev/null || break
      sleep 0.2
    done
  fi
  rm -rf "$RUNTIME/out/.aios-app.lock" 2>/dev/null || true
fi

say "app:     installing $APP_DEST"
rm -rf "$APP_DEST" 2>/dev/null || true
if ! /usr/bin/ditto "$HERE/AI-OS.app" "$APP_DEST" 2>/dev/null; then
  say "app:     copy to /Applications failed; trying ~/Applications"
  APP_DEST="$HOME/Applications/AI-OS.app"
  mkdir -p "$HOME/Applications" || fail "cannot create $HOME/Applications"
  rm -rf "$APP_DEST" 2>/dev/null || true
  /usr/bin/ditto "$HERE/AI-OS.app" "$APP_DEST" \
    || fail "could not copy AI-OS.app to /Applications or ~/Applications (no sudo is used)."
fi
printf '%s\n' "$RUNTIME" >"$APP_DEST/Contents/Resources/repo.txt" \
  || fail "could not write the runtime pointer into $APP_DEST"
chmod +x "$APP_DEST/Contents/MacOS/AI-OS" || fail "could not make the app launcher executable"

# The icon ships as a build artifact in resources/ (scripts/make_icon.py), not
# as a checked-in .icns inside the template bundle: one source of truth, and a
# fresh install always refreshes the bundle instead of inheriting a stale one.
ICON_SRC="$HERE/resources/AppIcon.icns"
if [ ! -f "$ICON_SRC" ]; then
  fail "resources/AppIcon.icns is missing from $HERE (run: .venv/bin/python scripts/make_icon.py)"
fi
/usr/bin/ditto "$ICON_SRC" "$APP_DEST/Contents/Resources/AppIcon.icns" \
  || fail "could not copy AppIcon.icns into $APP_DEST/Contents/Resources"
/usr/bin/plutil -replace CFBundleIconFile -string "AppIcon" \
  "$APP_DEST/Contents/Info.plist" >/dev/null \
  || fail "could not set CFBundleIconFile in $APP_DEST/Contents/Info.plist"
/usr/bin/plutil -replace CFBundleDisplayName -string "AI-OS" \
  "$APP_DEST/Contents/Info.plist" >/dev/null \
  || fail "could not set CFBundleDisplayName in $APP_DEST/Contents/Info.plist"
/usr/bin/plutil -lint "$APP_DEST/Contents/Info.plist" >/dev/null \
  || fail "the installed Info.plist does not lint: $APP_DEST/Contents/Info.plist"
/usr/bin/touch "$APP_DEST" 2>/dev/null || true
say "app:     installed $APP_DEST (runtime $RUNTIME)"

# --- 5/5: launch -----------------------------------------------------------
if [ "${AIOS_NO_OPEN:-0}" = "1" ]; then
  say "app:     not launched (AIOS_NO_OPEN=1)"
elif /usr/bin/open "$APP_DEST" 2>/dev/null; then
  say "app:     launched AI-OS"
else
  say "app:     could not launch automatically; open $APP_DEST from Finder"
fi

say ""
if [ "$MODE" = "refresh" ]; then
  say "DONE: AI-OS runtime refreshed from $HERE."
else
  say "DONE: AI-OS is installed."
fi
say "Launch: Spotlight (Cmd-Space) or Launchpad -> \"AI-OS\" (a native window; no browser, no port)."
say "Logs:   $RUNTIME/out/app.log, $RUNTIME/out/voice.log"
say "macOS may ask for the Microphone once - click Allow. Nothing else should be asked."
say "If the app is not listed in Microphone settings, see INSTALL.md (add the python3.12 path)."
if ! check_english_helper "$RT_PY" >/dev/null; then
  say ""
  say "WARNING: the install is NOT complete."
  check_english_helper "$RT_PY" || true
fi
exit 0
