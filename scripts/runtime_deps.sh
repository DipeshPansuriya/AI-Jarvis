#!/bin/bash
# The app runs exactly the versions in uv.lock, i.e. the ones the tests ran on.
# Sourced by "Install AI-OS.command" (needs its say()); run by the in-app update as
# `bash scripts/runtime_deps.sh PYTHON`. It never resolves "newest" and never removes a package.

RUNTIME_EXTRAS="mic wakeword browser desktop pdf phone mcp macos"

find_uv() {  # [UV]
  local c
  for c in "${1:-}" "$(command -v uv || true)" /opt/homebrew/bin/uv /usr/local/bin/uv "$HOME/.local/bin/uv"; do
    [ -n "$c" ] && [ -x "$c" ] && { printf '%s\n' "$c"; return 0; }
  done
  say "deps:    uv is not installed (brew install uv)."
  return 1
}

export_pins() {  # UV PROJECT FILE ; the locked versions, as a requirements file with hashes
  local args="" e
  for e in $RUNTIME_EXTRAS; do args="$args --extra $e"; done
  # shellcheck disable=SC2086
  (cd "$2" && "$1" export --frozen --offline --no-dev --no-emit-project $args) >"$3"
}

uv_install() {  # UV PYTHON ARGS... ; from the uv cache first, then the network with the same pins
  local uv="$1" py="$2"
  shift 2
  "$uv" pip install --python "$py" --offline "$@" && return 0
  say "deps:    not everything is in the uv cache; retrying with the network"
  "$uv" pip install --python "$py" "$@"
}

install_runtime_deps() {  # PYTHON UV PROJECT ; repairs a drifted venv in place
  local py="$1" project="$3" uv req rc=0
  uv="$(find_uv "$2")" || return 1
  req="$(mktemp "${TMPDIR:-/tmp}/aios-req.XXXXXX")" || return 1
  export_pins "$uv" "$project" "$req" && uv_install "$uv" "$py" -r "$req" || rc=1
  rm -f "$req"
  [ "$rc" -eq 0 ] || return 1
  # The project itself only into its own venv: an update run from the checkout must not point the
  # runtime venv back at the checkout (under ~/Desktop); --refresh copies the code there.
  case "$py" in
    "$project"/.venv/*) uv_install "$uv" "$py" --no-deps -e "$project" || return 1 ;;
  esac
  ensure_english_helper "$py" "$uv" "$project"
}

check_runtime_deps() {  # PYTHON UV PROJECT ; prints what differs from uv.lock and returns 1
  local uv req rc=0
  uv="$(find_uv "$2")" || return 1
  req="$(mktemp "${TMPDIR:-/tmp}/aios-req.XXXXXX")" || return 1
  if export_pins "$uv" "$3" "$req"; then
    "$1" - "$req" <<'PY' || rc=1
import sys
from importlib import metadata

from packaging.requirements import Requirement

bad, total = [], 0
for line in open(sys.argv[1], encoding="utf-8"):
    if not line[:1].isalnum():
        continue  # comments and --hash lines
    req = Requirement(line.rstrip().rstrip("\\"))
    if req.marker and not req.marker.evaluate():
        continue
    total += 1
    try:
        have = metadata.version(req.name)
    except metadata.PackageNotFoundError:
        have = "missing"
    if not req.specifier.contains(have if have != "missing" else "0", prereleases=True):
        bad.append(f"{req.name} {have} (tested: {str(req.specifier).lstrip('=')})")
if bad:
    noun = "package differs" if len(bad) == 1 else "packages differ"
    print(f"{len(bad)} {noun} from the tested versions, for example: {', '.join(bad[:3])}.")
    print('Fix: run the installer again ("Install AI-OS.command").')
    sys.exit(1)
print(f"deps:    {total} packages match uv.lock")
PY
  else
    say "Could not read uv.lock, so the versions could not be compared; run the installer again."
    rc=1
  fi
  rm -f "$req"
  return "$rc"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  set -euo pipefail
  say() { printf '%s\n' "$*"; }
  here="$(cd "$(dirname "$0")/.." && pwd)"
  source "$here/scripts/english_helper.sh"
  install_runtime_deps "${1:?usage: runtime_deps.sh PYTHON}" "" "$here"
fi
