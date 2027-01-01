"""Row 2400 lane K4: `jarvis --version` and `jarvis update ...` through the real cli.main."""

import json
import os
import subprocess

import pytest
import yaml

from jarvis import cli, cli_update

ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
       "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=ENV).stdout.strip()


@pytest.fixture()
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "none.yaml"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True, env=ENV)
    dev = tmp_path / "dev"
    subprocess.run(["git", "clone", "-q", str(origin), str(dev)], check=True, env=ENV, capture_output=True)
    git(dev, "checkout", "-q", "-b", "main")
    (dev / "pyproject.toml").write_text('[project]\nname="x"\nversion="3.4.5"\n')
    git(dev, "add", "."); git(dev, "commit", "-q", "-m", "start"); git(dev, "push", "-q", "-u", "origin", "main")
    user = tmp_path / "user"
    subprocess.run(["git", "clone", "-q", str(origin), str(user)], check=True, env=ENV, capture_output=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"update": {"repo": str(user), "deps_command": ["true"]}}))
    state = tmp_path / "state.json"
    return dev, user, str(cfg), str(state)


def test_version_flag(capsys):
    assert cli.main(["--version"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("jarvis ") and "0.1.0" in out


def test_check_up_to_date_and_json(world, capsys):
    dev, user, cfg, state = world
    assert cli.main(["update", "check", "--config", cfg, "--state", state]) == 0
    assert "up to date" in capsys.readouterr().out.lower()
    assert cli.main(["update", "check", "--config", cfg, "--state", state, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["behind"] == 0


def test_check_lists_changelog(world, capsys):
    dev, user, cfg, state = world
    (dev / "a.txt").write_text("1"); git(dev, "add", "."); git(dev, "commit", "-q", "-m", "Add the weather card")
    git(dev, "push", "-q", "origin", "main")
    assert cli.main(["update", "check", "--config", cfg, "--state", state]) == 0
    out = capsys.readouterr().out
    assert "1 new change" in out and "Add the weather card" in out
    assert not (user / "a.txt").exists()


def test_apply_without_yes_shows_the_plan_and_does_nothing(world, capsys):
    dev, user, cfg, state = world
    (dev / "a.txt").write_text("1"); git(dev, "add", "."); git(dev, "commit", "-q", "-m", "Feature")
    git(dev, "push", "-q", "origin", "main")
    code = cli.main(["update", "apply", "--config", cfg, "--state", state])
    out = capsys.readouterr().out
    assert code == 2 and "fast-forward" in out.lower() and "--yes" in out
    assert not (user / "a.txt").exists()


def test_apply_yes_updates_then_rollback_undoes(world, capsys, monkeypatch):
    dev, user, cfg, state = world
    monkeypatch.setattr("jarvis.update.default_self_test", lambda repo: (True, "ok"))
    (dev / "a.txt").write_text("1"); git(dev, "add", "."); git(dev, "commit", "-q", "-m", "Feature")
    git(dev, "push", "-q", "origin", "main")
    assert cli.main(["update", "apply", "--yes", "--config", cfg, "--state", state]) == 0
    assert (user / "a.txt").exists() and "Updated" in capsys.readouterr().out
    assert cli.main(["update", "rollback", "--yes", "--config", cfg, "--state", state]) == 0
    assert not (user / "a.txt").exists()


def test_apply_refusal_exits_one(world, capsys):
    dev, user, cfg, state = world
    (user / "pyproject.toml").write_text("dirty")
    (dev / "a.txt").write_text("1"); git(dev, "add", "."); git(dev, "commit", "-q", "-m", "Feature")
    git(dev, "push", "-q", "origin", "main")
    assert cli.main(["update", "apply", "--yes", "--config", cfg, "--state", state]) == 1
    assert "local changes" in capsys.readouterr().out


def test_no_checkout_says_how_to_fix(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "none.yaml"))
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"update": {"repo": str(tmp_path / "nope")}}))
    assert cli.main(["update", "check", "--config", str(cfg), "--state", str(tmp_path / "s.json")]) == 1
    assert "update.repo" in capsys.readouterr().out


def test_status_shows_version_and_last_check(world, capsys):
    dev, user, cfg, state = world
    cli.main(["update", "check", "--config", cfg, "--state", state])
    capsys.readouterr()
    assert cli.main(["update", "status", "--config", cfg, "--state", state]) == 0
    out = capsys.readouterr().out
    assert "Version: " in out and "Last checked: 20" in out


def test_other_commands_still_reach_the_normal_parser(capsys):
    assert cli.main(["stages"]) == 0
