"""Row 2399 (lane K3) item 6: the login service. Temp dirs and a fake launchctl only; the real one is never reached."""

import argparse
import plistlib
import subprocess

import pytest

from jarvis import cli, cli_service, service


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
        if args[0] == "bootstrap":
            self.loaded = True
        if args[0] == "bootout":
            was, self.loaded = self.loaded, False
            return (0 if was else 113), ""
        return 0, ""


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "project"
    (root / ".venv" / "bin").mkdir(parents=True)
    (root / ".venv" / "bin" / "python").write_text("")
    (root / "config").mkdir()
    (root / "config" / "jarvis.yaml").write_text("llm: {}\n")
    home = tmp_path / "home"
    home.mkdir()
    return home, root


def args(cmd, **kw):
    base = dict(service_cmd=cmd, config="config/jarvis.yaml", interval=30.0, approve=False, json=False)
    base.update(kw)
    return argparse.Namespace(cmd="service", **base)


def test_plan_is_the_exact_launchd_plist(env):
    home, root = env
    plan = service.build_plan(home=home, root=root, config="config/jarvis.yaml", uid=501)
    data = plistlib.loads(plan.plist_text.encode())
    assert data["Label"] == "com.jarvis.scheduler"
    assert data["ProgramArguments"] == [
        str(root / ".venv" / "bin" / "python"), "-m", "jarvis", "schedule", "daemon",
        "--config", str(root / "config" / "jarvis.yaml"), "--interval", "30",
    ]
    assert data["RunAtLoad"] is True and data["KeepAlive"] is True
    assert data["StandardOutPath"] == str(home / ".jarvis" / "logs" / "scheduler.out.log")
    assert data["StandardErrorPath"] == str(home / ".jarvis" / "logs" / "scheduler.err.log")
    assert plan.plist_path == home / "Library" / "LaunchAgents" / "com.jarvis.scheduler.plist"
    assert plan.target == "gui/501/com.jarvis.scheduler"
    assert set(data["EnvironmentVariables"]) == {"PATH", "HOME", "PYTHONUNBUFFERED"}


def test_plist_has_no_secret_and_preview_lists_names_only(env, monkeypatch):
    home, root = env
    monkeypatch.setenv("JARVIS_FAKE_SECRET", "supersecretvalue123")
    raw = {"email": {"password_env": "JARVIS_FAKE_SECRET"}, "llm": {"api_key_env": "OPENAI_KEY"}}
    plan = service.build_plan(home=home, root=root, raw=raw, uid=501)
    assert plan.secret_names == ("JARVIS_FAKE_SECRET", "OPENAI_KEY")
    text = service.preview_text(plan)
    assert "supersecretvalue123" not in text and "supersecretvalue123" not in plan.plist_text
    assert "JARVIS_FAKE_SECRET" in text and "OPENAI_KEY" in text
    assert "changed nothing" in text and "launchctl bootstrap gui/501" in text and "launchctl bootout" in text


def test_preview_changes_nothing(env, capsys):
    home, root = env
    fake = FakeLaunchctl()
    assert cli_service.run(args("preview"), runner=fake, home=home, root=root) == 0
    assert "com.jarvis.scheduler" in capsys.readouterr().out
    assert fake.calls == [] and not (home / "Library").exists() and not (home / ".jarvis").exists()


def test_install_refuses_without_the_approve_flag(env, capsys):
    home, root = env
    fake = FakeLaunchctl()
    code = cli_service.run(args("install"), runner=fake, home=home, root=root)
    captured = capsys.readouterr()
    assert code == 2 and "--yes-i-approve" in captured.err
    assert str(home / "Library" / "LaunchAgents" / "com.jarvis.scheduler.plist") in captured.out  # path shown first
    assert "start the scheduler at every login" in captured.out  # change shown first
    assert fake.calls == [] and not (home / "Library").exists()


def test_install_with_approval_writes_only_the_plist_and_calls_launchctl(env, capsys):
    home, root = env
    fake = FakeLaunchctl()
    code = cli_service.run(args("install", approve=True), runner=fake, home=home, root=root)
    out = capsys.readouterr().out
    assert code == 0 and "loaded into launchd" in out
    plist = home / "Library" / "LaunchAgents" / "com.jarvis.scheduler.plist"
    assert plistlib.loads(plist.read_bytes())["Label"] == "com.jarvis.scheduler"
    assert oct(plist.stat().st_mode & 0o777) == "0o644"
    assert (home / ".jarvis" / "logs").is_dir()
    assert [c[0] for c in fake.calls] == ["bootstrap", "kickstart"]
    assert fake.calls[0][1].startswith("gui/") and fake.calls[0][2] == str(plist)
    # nothing outside the temp home was written
    assert sorted(p.name for p in home.iterdir()) == [".jarvis", "Library"]


def test_reinstall_unloads_the_old_copy_first(env):
    home, root = env
    fake = FakeLaunchctl()
    cli_service.run(args("install", approve=True), runner=fake, home=home, root=root)
    fake.calls.clear()
    cli_service.run(args("install", approve=True), runner=fake, home=home, root=root)
    assert [c[0] for c in fake.calls] == ["bootout", "bootstrap", "kickstart"]


def test_install_refuses_when_python_or_config_is_missing(env, capsys):
    home, root = env
    (root / "config" / "jarvis.yaml").unlink()
    fake = FakeLaunchctl()
    assert cli_service.run(args("install", approve=True), runner=fake, home=home, root=root) == 1
    assert "config not found" in capsys.readouterr().err
    assert fake.calls == [] and not (home / "Library").exists()


def test_failed_bootstrap_is_reported_with_the_way_out(env, capsys):
    home, root = env

    def failing(a):
        return (5, "Bootstrap failed: 5: Input/output error") if a[0] == "bootstrap" else (0, "")

    assert cli_service.run(args("install", approve=True), runner=failing, home=home, root=root) == 1
    assert "uninstall" in capsys.readouterr().err


def test_uninstall_needs_approval_then_stops_and_deletes(env, capsys):
    home, root = env
    fake = FakeLaunchctl()
    cli_service.run(args("install", approve=True), runner=fake, home=home, root=root)
    capsys.readouterr()
    fake.calls.clear()
    assert cli_service.run(args("uninstall"), runner=fake, home=home, root=root) == 2
    assert fake.calls == [] and (home / "Library" / "LaunchAgents" / "com.jarvis.scheduler.plist").exists()
    assert cli_service.run(args("uninstall", approve=True), runner=fake, home=home, root=root) == 0
    assert [c[0] for c in fake.calls] == ["bootout"]
    assert not (home / "Library" / "LaunchAgents" / "com.jarvis.scheduler.plist").exists()


def test_status_reports_installed_and_running(env, capsys):
    home, root = env
    fake = FakeLaunchctl()
    cli_service.run(args("status"), runner=fake, home=home, root=root)
    assert "not installed" in capsys.readouterr().out
    cli_service.run(args("install", approve=True), runner=fake, home=home, root=root)
    capsys.readouterr()
    cli_service.run(args("status"), runner=fake, home=home, root=root)
    assert "running" in capsys.readouterr().out
    info = service.status(service.build_plan(home=home, root=root), fake)
    assert info["installed"] and info["loaded"]


def test_wired_into_the_main_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert cli.main(["service", "preview"]) == 0
    out = capsys.readouterr().out
    assert "launchctl bootstrap" in out and str(tmp_path) in out
    assert not (tmp_path / "Library").exists()
    assert cli.main(["service", "install"]) == 2  # no approval flag: refused, nothing written
    assert not (tmp_path / "Library").exists()


def test_python_dash_m_entry_exists():
    import importlib.util

    assert importlib.util.find_spec("jarvis.__main__") is not None
