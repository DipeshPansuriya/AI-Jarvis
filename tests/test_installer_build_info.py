"""Row 2405 (lane Z1): the installer helper writes .build-info.json + update.repo into a runtime copy.

Temp dirs only. The real `Install AI-OS.command` is NOT run.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from jarvis import update, version

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "write_build_info.py"
INSTALLER = ROOT / "Install AI-OS.command"


def _load():
    spec = importlib.util.spec_from_file_location("write_build_info", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git(path, *args):
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t", "HOME": str(path), "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}
    subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True, env=env)


def _checkout(tmp_path) -> Path:
    repo = tmp_path / "checkout"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "pyproject.toml").write_text('[project]\nname = "jarvis"\nversion = "9.9.9"\n', encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-q", "-m", "first")
    return repo


def _runtime(tmp_path) -> Path:
    rt = tmp_path / "runtime"
    (rt / "config").mkdir(parents=True)
    (rt / "pyproject.toml").write_text('[project]\nname = "jarvis"\nversion = "9.9.9"\n', encoding="utf-8")
    (rt / "config" / "jarvis.yaml").write_text(
        "memory:\n  auto_facts: false\n\nupdate:\n  repo: \"\"                     # the git checkout\n"
        "  remote: origin\n  check_on_launch: false\n\nfreshness:\n  max_age_minutes: 30\n", encoding="utf-8")
    return rt


def test_build_info_matches_the_version_contract(tmp_path):
    mod = _load()
    repo, rt = _checkout(tmp_path), _runtime(tmp_path)
    info = mod.write_build_info(repo, rt)
    on_disk = json.loads((rt / ".build-info.json").read_text(encoding="utf-8"))
    assert on_disk == info
    assert set(on_disk) >= {"commit", "describe", "branch", "built"} and on_disk["branch"] == "main"
    assert len(on_disk["commit"]) >= 7
    got = version.get_version(rt)  # the runtime has no .git: version.py reads the file
    assert got["source"] == "build-info" and got["commit"] == on_disk["commit"] and got["version"] == "9.9.9"


def test_update_repo_is_set_in_the_runtime_config_and_nothing_else_changes(tmp_path):
    import yaml

    mod = _load()
    repo, rt = _checkout(tmp_path), _runtime(tmp_path)
    before = (rt / "config" / "jarvis.yaml").read_text(encoding="utf-8")
    assert mod.set_update_repo(rt / "config" / "jarvis.yaml", repo) is True
    after = (rt / "config" / "jarvis.yaml").read_text(encoding="utf-8")
    raw = yaml.safe_load(after)
    assert raw["update"]["repo"] == str(repo) and raw["update"]["remote"] == "origin"
    assert raw["freshness"]["max_age_minutes"] == 30 and raw["memory"]["auto_facts"] is False
    assert update.resolve_repo(update.settings(raw)) == repo
    assert len(after.splitlines()) == len(before.splitlines())
    # idempotent
    assert mod.set_update_repo(rt / "config" / "jarvis.yaml", repo) is True
    assert (rt / "config" / "jarvis.yaml").read_text(encoding="utf-8") == after


def test_config_without_an_update_block_gets_one(tmp_path):
    import yaml

    mod = _load()
    cfg = tmp_path / "jarvis.yaml"
    cfg.write_text("memory:\n  enabled: true\n", encoding="utf-8")
    assert mod.set_update_repo(cfg, tmp_path) is True
    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert raw["update"]["repo"] == str(tmp_path) and raw["memory"]["enabled"] is True


def test_a_path_with_quotes_or_a_non_checkout_is_never_written(tmp_path):
    import yaml

    mod = _load()
    cfg = tmp_path / "jarvis.yaml"
    cfg.write_text("update:\n  repo: \"\"\n", encoding="utf-8")
    nasty = tmp_path / 'a "b"\nrepo: evil'
    nasty.mkdir()
    mod.set_update_repo(cfg, nasty)
    assert yaml.safe_load(cfg.read_text(encoding="utf-8"))["update"]["repo"] == str(nasty)  # escaped, still one value
    plain = tmp_path / "not-git"
    plain.mkdir()
    rt = _runtime(tmp_path)
    info = mod.write_build_info(plain, rt)  # no .git: still writes a file, with empty commit
    assert info["commit"] == "" and (rt / ".build-info.json").exists()
    assert mod.main([str(plain), str(rt)]) == 0
    assert yaml.safe_load((rt / "config" / "jarvis.yaml").read_text(encoding="utf-8"))["update"]["repo"] == ""


def test_main_cli_form_and_the_installer_calls_it(tmp_path):
    repo, rt = _checkout(tmp_path), _runtime(tmp_path)
    out = subprocess.run([sys.executable, str(SCRIPT), str(repo), str(rt)], capture_output=True, text=True)
    assert out.returncode == 0 and "build-info" in out.stdout
    assert (rt / ".build-info.json").exists()
    text = INSTALLER.read_text(encoding="utf-8")
    assert "write_build_info.py" in text
    # runs after the rsync (which would delete the file) and never aborts the install
    assert text.index("write_build_info.py") > text.index("/usr/bin/rsync")
    line = next(ln for ln in text.splitlines() if "write_build_info.py" in ln and not ln.lstrip().startswith("#"))
    assert "||" in line


# --- English speech helper (en_core_web_sm): fakes only, no network, no real installer ----------

HELPER = ROOT / "scripts" / "english_helper.sh"
WHEEL_URL = ("https://github.com/explosion/spacy-models/releases/download/"
             "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl")


def _helper(tmp_path, func, *, cached=False, online=True, installed=False):
    """Source the helper with fake python/uv/curl in a fresh runtime that has no .cache folder."""
    bin_dir, rt, log, marker = tmp_path / "bin", tmp_path / "runtime", tmp_path / "calls.log", tmp_path / "installed"
    bin_dir.mkdir()
    rt.mkdir()
    log.touch()
    if installed:
        marker.touch()
    fakes = {
        "python": f'[ -f "{marker}" ]',
        "uv": (f'echo "uv $*" >> "{log}"\n'
               f'case " $* " in *" --offline "*) [ {int(cached)} = 1 ] || exit 1 ;; '
               '*) for last; do :; done; [ -f "$last" ] || exit 2 ;; esac\n'
               f'touch "{marker}"'),
        # like real curl: it cannot write into a missing folder (56), and -f fails on an HTTP error (22)
        "curl": (f'echo "curl $*" >> "{log}"\n'
                 'while [ $# -gt 0 ]; do [ "$1" = "-o" ] && { out="$2"; shift; }; shift; done\n'
                 '[ -d "$(dirname "$out")" ] || exit 56\n'
                 f'[ {int(online)} = 1 ] || exit 22\n'
                 'echo wheel > "$out"'),
    }
    for name, body in fakes.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    script = ('set -euo pipefail\nsay() { printf "%s\\n" "$*"; }\n'
              f'source "{HELPER}"\n{func} "{bin_dir}/python" "{bin_dir}/uv" "{rt}"\n')
    out = subprocess.run(["/bin/bash", "-c", script], capture_output=True, text=True,
                         env={"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path)})
    return out, log.read_text(encoding="utf-8").splitlines()


def test_helper_downloads_into_a_fresh_runtime_without_a_cache_folder(tmp_path):
    out, calls = _helper(tmp_path, "ensure_english_helper")
    assert out.returncode == 0 and "en_core_web_sm ok" in out.stdout, out.stdout + out.stderr
    assert "--offline" in calls[0] and WHEEL_URL in calls[0]
    assert calls[1].startswith("curl -fsSL ") and calls[1].endswith(WHEEL_URL)


def test_helper_uses_the_uv_cache_without_the_network(tmp_path):
    out, calls = _helper(tmp_path, "ensure_english_helper", cached=True, online=False)
    assert out.returncode == 0 and "en_core_web_sm ok" in out.stdout
    assert len(calls) == 1 and calls[0].startswith("uv ")


def test_helper_offline_and_uncached_warns_and_does_not_abort_the_install(tmp_path):
    out, _ = _helper(tmp_path, "ensure_english_helper", online=False)
    assert out.returncode == 0 and "could not install en_core_web_sm" in out.stdout
    assert not list((tmp_path / "runtime" / ".cache").glob("*.whl"))


def test_helper_already_present_does_nothing(tmp_path):
    out, calls = _helper(tmp_path, "ensure_english_helper", installed=True)
    assert out.returncode == 0 and calls == []


def test_missing_helper_is_a_failed_check_and_an_installed_one_passes(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    missing, _ = _helper(tmp_path / "a", "check_english_helper")
    present, _ = _helper(tmp_path / "b", "check_english_helper", installed=True)
    assert missing.returncode == 1 and "English speech will not work" in missing.stdout
    assert present.returncode == 0


def test_installer_wires_the_helper_into_install_check_and_the_final_summary():
    text = INSTALLER.read_text(encoding="utf-8")
    assert 'source "$HERE/scripts/english_helper.sh"' in text
    assert 'source "$HERE/scripts/runtime_deps.sh"' in text
    assert 'install_runtime_deps "$RT_PY" "$UV" "$RUNTIME"' in text  # it installs the helper too
    assert "uv pip install" not in text and '"$UV" pip install' not in text  # nothing resolves "newest"
    check = text[text.index("# The icon is part of"):text.index('say "CHECK OK')]
    assert 'check_english_helper "$RT_PY"' in check and "CHECK FAILED: English" in check
    assert 'check_runtime_deps "$RT_PY"' in check
    end = text[text.index("# --- 5/5: launch"):]
    assert end.index('check_english_helper "$RT_PY"') > end.index('say "DONE')


# --- locked runtime dependencies (runtime_deps.sh): fake uv, this interpreter, no network --------

DEPS = ROOT / "scripts" / "runtime_deps.sh"


def _deps(tmp_path, func, python, *, pins=""):
    """Source the script with a fake uv: ``export`` prints ``pins``, everything else is only logged."""
    bin_dir, project, log = tmp_path / "bin", tmp_path / "project", tmp_path / "calls.log"
    bin_dir.mkdir(exist_ok=True)
    project.mkdir(exist_ok=True)
    (tmp_path / "pins.txt").write_text(pins, encoding="utf-8")
    uv = bin_dir / "uv"
    uv.write_text(f'#!/bin/bash\necho "$*" >> "{log}"\n[ "$1" = export ] && cat "{tmp_path}/pins.txt"\nexit 0\n')
    uv.chmod(0o755)
    script = ('set -euo pipefail\nsay() { printf "%s\\n" "$*"; }\n'
              f'source "{HELPER}"\nsource "{DEPS}"\n{func} "{python}" "{uv}" "{project}"\n')
    out = subprocess.run(["/bin/bash", "-c", script], capture_output=True, text=True,
                         env={"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path)})
    return out, log.read_text(encoding="utf-8").splitlines()


def _pins(version):
    return f"pytest=={version} ; sys_platform == '{sys.platform}' \\\n    --hash=sha256:00\n    # via jarvis\n"


def test_versions_equal_to_the_lock_pass(tmp_path):
    out, calls = _deps(tmp_path, "check_runtime_deps", sys.executable, pins=_pins(pytest.__version__))
    assert out.returncode == 0, out.stdout + out.stderr
    assert calls[0].startswith("export --frozen")


def test_a_different_or_missing_version_fails_in_plain_words(tmp_path):
    pins = _pins("0.0.1") + "no-such-package==1.0\n"
    out, _ = _deps(tmp_path, "check_runtime_deps", sys.executable, pins=pins)
    assert out.returncode == 1
    assert "2 packages" in out.stdout and "pytest" in out.stdout and "no-such-package" in out.stdout
    assert "run the installer again" in out.stdout


def test_install_uses_the_locked_pins_and_adds_the_project_without_dependencies(tmp_path):
    python = tmp_path / "project" / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/bash\nexit 0\n")  # the helper loads
    python.chmod(0o755)
    out, calls = _deps(tmp_path, "install_runtime_deps", python)
    assert out.returncode == 0, out.stdout + out.stderr
    assert calls[0].startswith("export --frozen") and "--extra dev" not in calls[0] and "--extra macos" in calls[0]
    assert "--offline" in calls[1] and " -r " in calls[1]
    assert "--no-deps" in calls[2] and calls[2].endswith(f"-e {tmp_path}/project")
    assert not any(c.startswith("sync") or "uninstall" in c for c in calls)  # the helper is never removed


def test_install_into_another_venv_does_not_repoint_the_project(tmp_path):
    out, calls = _deps(tmp_path, "install_runtime_deps", "/usr/bin/true")  # the runtime venv, during an update
    assert out.returncode == 0 and len(calls) == 2 and "--no-deps" not in " ".join(calls)


def test_a_helper_that_is_present_but_cannot_load_fails_the_check(tmp_path):
    python = tmp_path / "python"  # the package is found, loading it raises
    python.write_text('#!/bin/bash\ncase "$*" in *spacy.load*) exit 1 ;; esac\nexit 0\n')
    python.chmod(0o755)
    script = ('say() { printf "%s\\n" "$*"; }\n' f'source "{HELPER}"\ncheck_english_helper "{python}"\n')
    out = subprocess.run(["/bin/bash", "-c", script], capture_output=True, text=True)
    assert out.returncode == 1 and "English speech will not work" in out.stdout
