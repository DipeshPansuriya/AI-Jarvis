"""Row 2417 (lane S2): update apply merges exactly the commit it showed, self-test gets a minimal env, rollback re-syncs
deps and never trusts the state file. Local temp git pair, no network."""

import json
import os
import subprocess

import pytest

from jarvis import update

from test_update import ENV, commit, git, pair, ok_test  # noqa: F401 - the shared temp git pair fixture


def push_feature(dev, name="a.txt", msg="Feature"):
    commit(dev, name, "1", msg)
    git(dev, "push", "-q", "origin", "main")
    return git(dev, "rev-parse", "HEAD")


def test_plan_carries_the_exact_full_sha_and_apply_merges_it_without_a_second_fetch(pair):
    dev, user, origin, state = pair
    shown = push_feature(dev, "a.txt", "first")
    plan = update.plan_apply(user, state_path=state)
    assert plan.ok and plan.target == shown and plan.base == git(user, "rev-parse", "HEAD")
    assert [c["subject"] for c in plan.commits] == ["first"]
    # the server moves on AFTER the plan was shown
    later = push_feature(dev, "b.txt", "sneaky later commit")
    calls = []
    real = update._git

    def spy(repo, *args, **kw):
        calls.append(args[0])
        return real(repo, *args, **kw)

    update._git = spy
    try:
        res = update.apply(user, state_path=state, self_test=ok_test, plan=plan)
    finally:
        update._git = real
    assert res.status == "updated"
    assert git(user, "rev-parse", "HEAD") == shown != later  # exactly what was shown
    assert (user / "a.txt").exists() and not (user / "b.txt").exists()
    assert "fetch" not in calls and "pull" not in calls


def test_apply_uses_merge_ff_only_not_pull(pair):
    dev, user, origin, state = pair
    push_feature(dev)
    seen = []
    real = update._git

    def spy(repo, *args, **kw):
        seen.append(args)
        return real(repo, *args, **kw)

    update._git = spy
    try:
        assert update.apply(user, state_path=state, self_test=ok_test).status == "updated"
    finally:
        update._git = real
    merges = [a for a in seen if a[0] == "merge"]
    assert len(merges) == 1 and merges[0][1] == "--ff-only" and len(merges[0][-1]) == 40
    assert sum(1 for a in seen if a[0] == "fetch") == 1  # one fetch only
    assert not any(a[0] == "pull" for a in seen)


def test_apply_refuses_when_head_moved_after_the_plan(pair):
    dev, user, origin, state = pair
    push_feature(dev)
    plan = update.plan_apply(user, state_path=state)
    commit(user, "mine.txt", "x", "my own work after the plan")
    res = update.apply(user, state_path=state, self_test=ok_test, plan=plan)
    assert res.status == "refused" and "changed after" in res.message
    assert not (user / "a.txt").exists()


def test_apply_refuses_a_target_that_is_not_a_descendant(pair):
    dev, user, origin, state = pair
    push_feature(dev)
    plan = update.plan_apply(user, state_path=state)
    # a rewritten server history: the target is a root commit unrelated to our HEAD
    git(dev, "checkout", "-q", "--orphan", "other")
    commit(dev, "z.txt", "z", "unrelated root")
    plan.target = git(dev, "rev-parse", "HEAD")
    git(user, "fetch", "-q", str(dev), "other")  # make the object available locally
    res = update.apply(user, state_path=state, self_test=ok_test, plan=plan)
    assert res.status == "refused" and "straight continuation" in res.message
    assert not (user / "z.txt").exists()


@pytest.mark.parametrize("bad", ["", "HEAD", "main", "--hard", "zzzzzzzzz", "abc", "a" * 41])
def test_apply_refuses_a_plan_target_that_is_not_a_sha(pair, bad):
    dev, user, origin, state = pair
    push_feature(dev)
    plan = update.plan_apply(user, state_path=state)
    plan.target = bad
    assert update.apply(user, state_path=state, self_test=ok_test, plan=plan).status == "refused"


def test_self_test_runs_with_a_minimal_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "super-secret-value")
    monkeypatch.setenv("FAL_KEY", "another-secret")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LANG", "en_US.UTF-8")
    monkeypatch.setenv("PYTHONPATH", "/evil")
    captured = {}

    def fake_run(cmd, **kw):
        captured.update(kw)
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"checks": []}), "")

    monkeypatch.setattr(update.subprocess, "run", fake_run)
    ok, _ = update.default_self_test(tmp_path)
    assert ok
    env = captured["env"]
    assert set(env) == {"PATH", "HOME", "LANG", "PYTHONPATH"}
    assert env["PYTHONPATH"] == str(tmp_path / "src") and "evil" not in env["PYTHONPATH"]
    assert "super-secret-value" not in json.dumps(env) and "another-secret" not in json.dumps(env)


def test_rollback_resyncs_deps_when_the_deps_files_differ(pair):
    dev, user, origin, state = pair
    calls = []

    def deps(command, cwd):
        calls.append(list(command))
        return True, "ok"

    push_feature(dev, "uv.lock", "lock changes")
    update.apply(user, state_path=state, self_test=ok_test, deps_runner=deps, deps_command=["sync-it"])
    assert calls == [["sync-it"]]
    res = update.rollback(user, state_path=state, deps_runner=deps, deps_command=["sync-it"])
    assert res.status == "rolled_back" and calls == [["sync-it"], ["sync-it"]]  # synced forward, then back
    assert "dependencies were set back" in res.message.lower()


def test_rollback_without_deps_change_does_not_resync(pair):
    dev, user, origin, state = pair
    calls = []
    push_feature(dev)
    update.apply(user, state_path=state, self_test=ok_test)
    res = update.rollback(user, state_path=state, deps_runner=lambda c, d: calls.append(c) or (True, ""))
    assert res.status == "rolled_back" and calls == []


def test_failed_self_test_after_a_deps_sync_puts_the_old_deps_back(pair):
    dev, user, origin, state = pair
    calls = []
    push_feature(dev, "pyproject.toml", "bump deps")
    res = update.apply(user, state_path=state, deps_command=["sync-it"],
                       deps_runner=lambda c, d: calls.append(list(c)) or (True, ""),
                       self_test=lambda repo: (False, "boom"))
    assert res.status == "rolled_back" and calls == [["sync-it"], ["sync-it"]]


def test_failed_resync_is_reported_not_hidden(pair):
    dev, user, origin, state = pair
    push_feature(dev, "uv.lock", "lock")
    res = update.apply(user, state_path=state, deps_command=["sync-it"], self_test=ok_test,
                       deps_runner=lambda c, d: (False, "no network"))
    assert res.status == "rolled_back" and "could not set the dependencies back" in res.message and "sync-it" in res.message


@pytest.mark.parametrize("bad", ["--hard", "HEAD~3", "abc; rm -rf /", "../../x", "abcdef\n", "ABCDEF1", "abc", "-1234567"])
def test_rollback_refuses_a_previous_that_is_not_a_commit_id(pair, bad):
    dev, user, origin, state = pair
    head = git(user, "rev-parse", "HEAD")
    state.write_text(json.dumps({"previous": bad, "applied": head}))
    seen = []
    real = update._git

    def spy(repo, *args, **kw):
        seen.append(args)
        return real(repo, *args, **kw)

    update._git = spy
    try:
        res = update.rollback(user, state_path=state)
    finally:
        update._git = real
    assert res.status == "refused"
    assert not any(a[0] == "reset" for a in seen)  # git reset --hard is never reached
    assert git(user, "rev-parse", "HEAD") == head


def test_go_back_itself_validates_previous(pair):
    dev, user, origin, state = pair
    res = update._go_back(user, "--hard", "why", state)
    assert res.status == "failed" and "not a commit id" in res.message
