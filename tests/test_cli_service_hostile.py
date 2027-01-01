"""Hostile input for ``jarvis service`` (cli_service + the service plan it builds).

``--interval`` is the one number a person can type that lands verbatim in a launchd plist that starts at
login and keeps itself alive, so it must be a finite, sane number of seconds. Every test here works in
temp dirs with a fake launchctl; the real one, the real ``~/Library/LaunchAgents`` and the real
``~/.jarvis`` are never touched.
"""

import argparse
import plistlib
import subprocess

import pytest

from jarvis import cli_service, service


@pytest.fixture(autouse=True)
def no_real_launchctl(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the real launchctl/subprocess must not be reached in tests")

    monkeypatch.setattr(service, "default_runner", boom)
    monkeypatch.setattr(subprocess, "run", boom)


class FakeLaunchctl:
    def __init__(self, loaded=False):
        self.calls: list[list[str]] = []
        self.loaded = loaded

    def __call__(self, args):
        self.calls.append(list(args))
        if args[0] == "print":
            return (0, "com.jarvis.scheduler = {\n state = running\n}") if self.loaded else (113, "Could not find service")
        return 0, ""


@pytest.fixture()
def env(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / ".venv" / "bin").mkdir(parents=True)
    (root / ".venv" / "bin" / "python").write_text("")
    (root / "config").mkdir()
    (root / "config" / "jarvis.yaml").write_text("llm: {}\n")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    return home, root


def args(cmd, **kw):
    base = dict(service_cmd=cmd, config="config/jarvis.yaml", interval=30.0, approve=False, json=False)
    base.update(kw)
    return argparse.Namespace(cmd="service", **base)


def interval_arg(plan) -> str:
    data = plistlib.loads(plan.plist_text.encode())
    parts = data["ProgramArguments"]
    return parts[parts.index("--interval") + 1]


# ---------------------------------------------------------------- the interval


@pytest.mark.parametrize(
    "given, expected",
    [
        (float("inf"), "30"),
        (float("-inf"), "30"),
        (float("nan"), "30"),
        (1e12, "3600"),
        (31 * 86400, "3600"),
        (0.0, "1"),
        (-5.0, "1"),
        ("not a number", "30"),
        (None, "30"),
        (30.0, "30"),
    ],
)
def test_interval_lands_in_the_plist_as_a_sane_number_of_seconds(env, given, expected):
    home, root = env
    plan = service.build_plan(home=home, root=root, interval=given)
    assert interval_arg(plan) == expected
    assert "inf" not in interval_arg(plan).lower() and "nan" not in interval_arg(plan).lower()


def test_a_hostile_interval_cannot_leak_into_the_printed_preview(env, capsys):
    home, root = env
    assert cli_service.run(args("preview", interval=float("inf")), home=home, root=root) == 0
    out = capsys.readouterr().out
    assert "--interval" in out and "inf" not in out.lower()


# ---------------------------------------------------------------- hostile config paths


def test_a_config_that_is_a_directory_still_previews(env, capsys):
    home, root = env
    (root / "config" / "evil.yaml").mkdir()
    code = cli_service.run(args("preview", config="config/evil.yaml"), home=home, root=root)
    captured = capsys.readouterr()
    assert code == 0 and "com.jarvis.scheduler" in captured.out and "changed nothing" in captured.out
    assert not (home / "Library").exists() and not (home / ".jarvis").exists()


def test_a_config_with_a_hostile_root_still_previews(env, capsys):
    home, root = env
    (root / "config" / "list.yaml").write_text("- llm\n- secrets\n")
    (root / "config" / "junk.yaml").write_bytes(b"\x00\xff" * 10_000)
    for name in ("list.yaml", "junk.yaml"):
        assert cli_service.run(args("preview", config=f"config/{name}"), home=home, root=root) == 0
    assert "com.jarvis.scheduler" in capsys.readouterr().out


def test_a_config_path_cannot_escape_the_plist(env):
    home, root = env
    weird = 'config/a"\n<key>RunAtLoad</key><false/>.yaml'
    plan = service.build_plan(home=home, root=root, config=weird)
    data = plistlib.loads(plan.plist_text.encode())
    assert data["RunAtLoad"] is True
    assert data["ProgramArguments"][data["ProgramArguments"].index("--config") + 1] == str(root / weird)


def test_an_unknown_service_command_is_refused_not_guessed(env, capsys):
    home, root = env
    code = cli_service.run(args("format-disk"), home=home, root=root)
    captured = capsys.readouterr()
    assert code == 2 and "unknown service command" in captured.err
    assert not (home / "Library").exists()


def test_status_json_is_plain_data_even_when_launchd_says_nothing(env, capsys):
    home, root = env
    fake = FakeLaunchctl(loaded=False)
    assert cli_service.run(args("status", json=True), runner=fake, home=home, root=root) == 0
    out = capsys.readouterr().out
    assert '"loaded": false' in out and '"installed": false' in out
