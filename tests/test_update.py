"""Row 2400 lane K4: update check / apply / rollback against a LOCAL temp git pair (no network)."""

import json
import os
import subprocess
import sys

import pytest

from jarvis import update

ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
       "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}


def git(repo, *args):
    out = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=ENV)
    return out.stdout.strip()


def commit(repo, name, text, msg):
    (repo / name).write_text(text)
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", msg)


@pytest.fixture()
def pair(tmp_path):
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True, env=ENV)
    dev = tmp_path / "dev"
    subprocess.run(["git", "clone", "-q", str(origin), str(dev)], check=True, env=ENV, capture_output=True)
    git(dev, "checkout", "-q", "-b", "main")
    commit(dev, "pyproject.toml", '[project]\nname="x"\nversion="1.0.0"\n', "start")
    git(dev, "push", "-q", "-u", "origin", "main")
    user = tmp_path / "user"
    subprocess.run(["git", "clone", "-q", str(origin), str(user)], check=True, env=ENV, capture_output=True)
    return dev, user, origin, tmp_path / "state.json"


def ok_test(repo):
    return True, "ok"


def test_up_to_date(pair):
    dev, user, origin, state = pair
    res = update.check(user, state_path=state)
    assert res.ok and res.behind == 0 and res.commits == [] and not res.offline


def test_check_lists_new_commits_as_changelog(pair):
    dev, user, origin, state = pair
    commit(dev, "a.txt", "1", "Add the weather card")
    commit(dev, "b.txt", "2", "Fix the mic prompt")
    git(dev, "push", "-q", "origin", "main")
    res = update.check(user, state_path=state)
    assert res.behind == 2
    assert [c["subject"] for c in res.commits] == ["Fix the mic prompt", "Add the weather card"]
    saved = json.loads(state.read_text())
    assert saved["behind"] == 2 and saved["last_checked"]
    assert oct(state.stat().st_mode & 0o777) == "0o600"
    # check is read-only: working tree and HEAD did not move
    assert not (user / "a.txt").exists()


def test_check_offline_says_so_and_keeps_last_known(pair, tmp_path):
    dev, user, origin, state = pair
    commit(dev, "a.txt", "1", "News")
    git(dev, "push", "-q", "origin", "main")
    update.check(user, state_path=state)
    git(user, "remote", "set-url", "origin", str(tmp_path / "missing.git"))
    res = update.check(user, state_path=state)
    assert res.offline and not res.ok and "offline" in res.message.lower()
    assert res.behind == 1  # last known from the earlier check, flagged as old
    assert res.from_cache


def test_not_a_checkout(tmp_path):
    res = update.check(tmp_path, state_path=tmp_path / "s.json")
    assert not res.ok and "git" in res.message.lower()


def test_apply_fast_forwards_and_records_previous(pair):
    dev, user, origin, state = pair
    before = git(user, "rev-parse", "HEAD")
    commit(dev, "a.txt", "1", "Feature")
    git(dev, "push", "-q", "origin", "main")
    res = update.apply(user, state_path=state, self_test=ok_test)
    assert res.status == "updated" and (user / "a.txt").exists()
    saved = json.loads(state.read_text())
    assert saved["previous"] == before and saved["applied"] == git(user, "rev-parse", "HEAD")
    assert res.deps_synced is False


def test_apply_up_to_date_does_nothing(pair):
    dev, user, origin, state = pair
    assert update.apply(user, state_path=state, self_test=ok_test).status == "up_to_date"


def test_apply_refuses_with_local_changes(pair):
    dev, user, origin, state = pair
    commit(dev, "a.txt", "1", "Feature")
    git(dev, "push", "-q", "origin", "main")
    (user / "pyproject.toml").write_text("changed")
    res = update.apply(user, state_path=state, self_test=ok_test)
    assert res.status == "refused" and "local changes" in res.message
    assert not (user / "a.txt").exists()


def test_apply_refuses_off_main(pair):
    dev, user, origin, state = pair
    git(user, "checkout", "-q", "-b", "work")
    res = update.apply(user, state_path=state, self_test=ok_test)
    assert res.status == "refused" and "main" in res.message


def test_apply_refuses_with_local_commits(pair):
    dev, user, origin, state = pair
    commit(user, "mine.txt", "1", "my own work")
    commit(dev, "a.txt", "1", "Feature")
    git(dev, "push", "-q", "origin", "main")
    res = update.apply(user, state_path=state, self_test=ok_test)
    assert res.status == "refused" and "not on" in res.message.lower()


def test_plan_says_exactly_what_will_happen(pair):
    dev, user, origin, state = pair
    commit(dev, "a.txt", "1", "Feature")
    commit(dev, "pyproject.toml", '[project]\nname="x"\nversion="1.1.0"\n', "Bump deps")
    git(dev, "push", "-q", "origin", "main")
    plan = update.plan_apply(user, state_path=state)
    text = "\n".join(plan.steps)
    assert plan.ok and "fast-forward" in text.lower() and "2 " in text
    assert "dependencies" in text.lower() and "self-test" in text.lower() and "go back" in text.lower()
    assert plan.deps_change is True


def test_deps_sync_runs_only_when_pyproject_or_lock_changed(pair):
    dev, user, origin, state = pair
    calls = []

    def deps(command, cwd):
        calls.append((list(command), str(cwd)))
        return True, "synced"

    commit(dev, "a.txt", "1", "Feature")
    git(dev, "push", "-q", "origin", "main")
    res = update.apply(user, state_path=state, self_test=ok_test, deps_runner=deps, deps_command=["sync-it"])
    assert res.status == "updated" and calls == [] and res.deps_synced is False

    commit(dev, "uv.lock", "lock", "Update lock")
    git(dev, "push", "-q", "origin", "main")
    res = update.apply(user, state_path=state, self_test=ok_test, deps_runner=deps, deps_command=["sync-it"])
    assert res.deps_synced is True and calls == [(["sync-it"], str(user))]
    assert "dependencies" in res.message.lower()


def test_failed_self_test_rolls_back(pair):
    dev, user, origin, state = pair
    before = git(user, "rev-parse", "HEAD")
    commit(dev, "a.txt", "1", "Broken release")
    git(dev, "push", "-q", "origin", "main")
    res = update.apply(user, state_path=state, self_test=lambda repo: (False, "doctor crashed"))
    assert res.status == "rolled_back" and "doctor crashed" in res.message
    assert git(user, "rev-parse", "HEAD") == before and not (user / "a.txt").exists()


def test_failed_deps_sync_rolls_back(pair):
    dev, user, origin, state = pair
    before = git(user, "rev-parse", "HEAD")
    commit(dev, "uv.lock", "lock", "lock")
    git(dev, "push", "-q", "origin", "main")
    res = update.apply(user, state_path=state, self_test=ok_test, deps_command=["x"],
                       deps_runner=lambda c, d: (False, "no network"))
    assert res.status == "rolled_back" and git(user, "rev-parse", "HEAD") == before


def test_manual_rollback(pair):
    dev, user, origin, state = pair
    before = git(user, "rev-parse", "HEAD")
    commit(dev, "a.txt", "1", "Feature")
    git(dev, "push", "-q", "origin", "main")
    update.apply(user, state_path=state, self_test=ok_test)
    res = update.rollback(user, state_path=state)
    assert res.status == "rolled_back" and git(user, "rev-parse", "HEAD") == before


def test_rollback_without_a_recorded_update_refuses(pair):
    dev, user, origin, state = pair
    assert update.rollback(user, state_path=state).status == "refused"


def test_rollback_refuses_when_repo_moved_since(pair):
    dev, user, origin, state = pair
    commit(dev, "a.txt", "1", "Feature")
    git(dev, "push", "-q", "origin", "main")
    update.apply(user, state_path=state, self_test=ok_test)
    commit(user, "mine.txt", "1", "later work")
    res = update.rollback(user, state_path=state)
    assert res.status == "refused"


def test_corrupt_state_file_is_ignored(pair):
    dev, user, origin, state = pair
    state.write_text("{nope")
    assert update.check(user, state_path=state).ok


def test_settings_defaults_and_overrides():
    s = update.settings({})
    assert (s.remote, s.branch, s.check_on_launch) == ("origin", "main", False)
    s = update.settings({"update": {"remote": "up", "branch": "stable", "check_on_launch": "true", "repo": "/x"}})
    assert (s.remote, s.branch, s.check_on_launch, s.repo) == ("up", "stable", True, "/x")
    assert update.settings({"update": {"check_on_launch": "maybe"}}).check_on_launch is False


def test_remote_and_branch_names_cannot_inject_options(pair):
    dev, user, origin, state = pair
    res = update.check(user, remote="--upload-pack=evil", state_path=state)
    assert not res.ok
    res = update.check(user, branch="-x", state_path=state)
    assert not res.ok


def test_default_dependency_step_is_the_installer_one_for_this_interpreter():
    assert update.DEFAULT_DEPS_COMMAND == ["bash", "scripts/runtime_deps.sh", sys.executable]
    assert "sync" not in update.DEFAULT_DEPS_COMMAND  # a plain sync would remove the English speech helper
