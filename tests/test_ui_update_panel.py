"""Row 2400 lane K4: Settings > Updates (offscreen Qt, a temp git pair, no network)."""

import time
import os
import subprocess

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from jarvis import i18n  # noqa: E402
from jarvis import update as upd  # noqa: E402
from jarvis.ui.update_panel import UpdateController, UpdatePanel  # noqa: E402
from test_desktop_qt import qapp  # noqa: E402,F401

ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
       "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=ENV).stdout.strip()


@pytest.fixture()
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(upd, "default_self_test", lambda repo: (True, "ok"))
    origin = tmp_path / "o.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True, env=ENV)
    dev = tmp_path / "dev"
    subprocess.run(["git", "clone", "-q", str(origin), str(dev)], check=True, env=ENV, capture_output=True)
    git(dev, "checkout", "-q", "-b", "main")
    (dev / "pyproject.toml").write_text('[project]\nname="x"\nversion="1.0.0"\n')
    git(dev, "add", "."); git(dev, "commit", "-q", "-m", "start"); git(dev, "push", "-q", "-u", "origin", "main")
    user = tmp_path / "user"
    subprocess.run(["git", "clone", "-q", str(origin), str(user)], check=True, env=ENV, capture_output=True)
    return dev, user, tmp_path / "state.json"


def push(dev, name, msg):
    (dev / name).write_text("x"); git(dev, "add", "."); git(dev, "commit", "-q", "-m", msg); git(dev, "push", "-q", "origin", "main")


def make(pair, lang="en", confirm=lambda *a: True, check_on_launch=False):
    dev, user, state = pair
    raw = {"update": {"repo": str(user), "deps_command": ["true"], "check_on_launch": check_on_launch}}
    return UpdatePanel(UpdateController(lambda: raw, state_path=state), language=lang, confirm=confirm, sync=True)


def test_shows_version_and_never_checked_nothing_automatic(qapp, pair):
    p = make(pair)
    assert p.version_label.text().startswith("Version: ")
    assert p.last_label.text() == "Last checked: never"
    assert "never updates by itself" in p.note.text()
    assert not p.apply_button.isEnabled() and p.changes.isHidden()
    assert p.status.text() == ""  # nothing was checked on its own


def test_check_now_lists_changes_and_enables_update(qapp, pair):
    dev, user, state = pair
    push(dev, "a.txt", "Add the weather card")
    p = make(pair)
    p.check_button.click()
    assert p.status.text() == "1 new change is available."
    assert "Add the weather card" in p.changes.text() and not p.changes.isHidden()
    assert p.apply_button.isEnabled() and p.last_label.text() != "Last checked: never"
    assert not (user / "a.txt").exists()


def test_apply_asks_first_and_declining_changes_nothing(qapp, pair):
    dev, user, state = pair
    push(dev, "a.txt", "Feature")
    asked = []
    p = make(pair, confirm=lambda parent, title, body: asked.append(body) or False)
    p.check_button.click()
    p.apply_button.click()
    assert asked and "fast-forward" in asked[0].lower() and "go back" in asked[0].lower()
    assert not (user / "a.txt").exists()


def test_apply_updates_and_asks_for_restart(qapp, pair):
    dev, user, state = pair
    push(dev, "a.txt", "Feature")
    p = make(pair)
    p.check_button.click()
    p.apply_button.click()
    assert (user / "a.txt").exists()
    assert p.status.text() == "Restart Jarvis to use the new version."
    assert not p.apply_button.isEnabled()


def test_offline_is_said_plainly(qapp, pair, tmp_path):
    dev, user, state = pair
    git(user, "remote", "set-url", "origin", str(tmp_path / "gone.git"))
    p = make(pair)
    p.check_button.click()
    assert "offline" in p.status.text().lower()


def test_no_source_folder_says_what_to_set(qapp, tmp_path):
    raw = {"update": {"repo": str(tmp_path / "nope")}}
    p = UpdatePanel(UpdateController(lambda: raw, state_path=tmp_path / "s.json"), sync=True)
    assert "update.repo" in p.status.text() and not p.check_button.isEnabled()


def test_hindi_keeps_english_in_brackets_and_switches_live(qapp, pair):
    p = make(pair, lang="hi_en")
    assert p.check_button.text() == "Check now" and p.title.text() == "Updates"  # UX 14
    p.set_language("en")
    assert p.check_button.text() == "Check now"


def test_names_are_set_for_screen_readers(qapp, pair):
    p = make(pair)
    assert p.accessibleName() == "Updates"
    assert p.check_button.accessibleName() == "Check now" and p.apply_button.accessibleName() == "Update now"
    assert p.version_label.accessibleName()


def test_check_on_launch_only_when_configured(qapp, pair):
    from PySide6.QtTest import QTest

    p = make(pair, check_on_launch=True)
    QTest.qWait(50)
    assert p.status.text() != "" and "launch" not in p.status.text()
    dev, user, state = pair
    raw = {"update": {"repo": str(user), "check_on_launch": False}}
    q = UpdatePanel(UpdateController(lambda: raw, state_path=state.parent / "other.json"), sync=True)
    QTest.qWait(50)
    assert q.status.text() == "" and q.last_label.text() == "Last checked: never"
    assert "looks for updates when it starts" in p.note.text()


def test_both_languages_have_every_key():
    from jarvis.i18n_learning import K4_EN, K4_HI

    assert set(K4_EN) == set(K4_HI)


def test_background_thread_result_reaches_the_ui(qapp, pair):
    from PySide6.QtTest import QTest

    dev, user, state = pair
    push(dev, "a.txt", "Feature")
    raw = {"update": {"repo": str(user)}}
    p = UpdatePanel(UpdateController(lambda: raw, state_path=state), sync=False)
    p.check_button.click()
    assert p.check_button.text() == "Checking..." and not p.check_button.isEnabled()
    # poll with a deadline (a loaded machine can take far longer than a fixed number of 50 ms waits)
    deadline = time.monotonic() + 30
    while not p.check_button.isEnabled() and time.monotonic() < deadline:
        QTest.qWait(20)
    assert p.check_button.isEnabled(), "the background check never reached the UI"
    assert p.status.text() == "1 new change is available." and p.apply_button.isEnabled()


def test_lazy_panel_runs_no_git_until_shown(qapp, pair, monkeypatch):
    calls = []
    real = UpdateController.snapshot

    def spy(self):
        calls.append(1)
        return real(self)

    monkeypatch.setattr(UpdateController, "snapshot", spy)
    dev, user, state = pair
    raw = {"update": {"repo": str(user)}}
    p = UpdatePanel(UpdateController(lambda: raw, state_path=state), lazy=True)
    p.set_language("hi_en")
    assert calls == []
    p.show()
    qapp.processEvents()
    assert calls
    p.hide()


def test_panel_applies_the_plan_the_person_confirmed_not_a_newer_fetch(qapp, pair):
    """Row 2417 (R10): the server moves after the confirm dialog opened; only the shown commit is merged."""
    dev, user, state = pair
    push(dev, "a.txt", "Shown")
    shown = git(dev, "rev-parse", "HEAD")

    def confirm_then_server_moves(*args):
        push(dev, "b.txt", "Pushed while the dialog was open")
        return True

    p = make(pair, confirm=confirm_then_server_moves)
    p.apply_button.setEnabled(True)
    p.apply()
    assert git(user, "rev-parse", "HEAD") == shown
    assert (user / "a.txt").exists() and not (user / "b.txt").exists()
