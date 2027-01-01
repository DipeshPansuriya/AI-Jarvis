#!/usr/bin/env bash
# Local test + lint gate (J-25). There is no CI on purpose (row 2403), so this
# is the one command that proves the tree is healthy before a commit.
#
#   bash scripts/check.sh            # full suite, then ruff when on PATH
#   CHECK_STRICT=1 bash scripts/check.sh
#
# Rules baked in here:
#   * runs from anywhere inside the repo (cd to the repo root itself);
#   * the suite isolates itself (pytest tmp_path, monkeypatch HOME /
#     JARVIS_USER_CONFIG in the tests that need it, and the autouse
#     _isolated_secrets fixture), so HOME is left alone: overriding it broke
#     test_reply_path_defaults_to_the_home_directory, which rejects /var/folders.
#     This script runs exactly the G1 command, no extra environment;
#   * ruff is never installed - it runs only when it is already on PATH;
#   * no workflow files, no network, no real Keychain/launchd/osascript.
# The repo has no ruff config yet (J-25, ask D-07), so ruff findings are
# reported but only fail the gate when CHECK_STRICT=1.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin=".venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
  echo "check.sh: $python_bin not found; run this from the repo root (no install is attempted)" >&2
  exit 1
fi

export QT_QPA_PLATFORM=offscreen
echo "check.sh: .venv/bin/python -m pytest tests -q"
pytest_status=0
"$python_bin" -m pytest tests -q || pytest_status=$?

if command -v ruff >/dev/null 2>&1; then
  echo "check.sh: ruff check src tests"
  if ! ruff check src tests; then
    echo "check.sh: ruff reported findings (pre-existing: no ruff config yet, J-25/D-07)." >&2
    if [[ "${CHECK_STRICT:-0}" == "1" ]]; then
      echo "check.sh: CHECK_STRICT=1, so the lint findings fail the gate." >&2
      exit 1
    fi
  fi
else
  echo "check.sh: ruff is not on PATH - lint skipped (this script never installs it; see D-07)"
fi

if [[ "$pytest_status" -ne 0 ]]; then
  echo "check.sh: FAILED (pytest exit $pytest_status)" >&2
  exit "$pytest_status"
fi
echo "check.sh: OK"
