"""AI Agent page: honest launch outcomes, up-front undo notes, Undo button (row 2365, H3 item 1-2)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session, _FakeMessageBox  # noqa: E402,F401
from test_desktop_control_undo import RichRunner  # noqa: E402

from jarvis import agent  # noqa: E402
from jarvis.desktop_control import DesktopController  # noqa: E402
from jarvis.i18n import t as translate  # noqa: E402


@pytest.fixture()
def ctl_win(win, monkeypatch):
    import jarvis.desktop_qt as dq

    runner = RichRunner(running=("Finder",), front="Finder")
    win._controller = DesktopController(runner, sleep=lambda s: None)
    win._runner = runner
    monkeypatch.setattr(dq, "QMessageBox", _FakeMessageBox)
    _FakeMessageBox.choice = "run"
    return win


def _stub_launch(win, monkeypatch, *, appears=True):
    import jarvis.desktop_qt as dq

    def fake(action_id, params, **kw):
        if appears:
            win._runner.running.append(params["app"])
            win._runner.front = params["app"]
        return agent.Result(True, action_id, (f"Launched {params['app']}.",))

    monkeypatch.setattr(dq.agent, "execute_logged", fake)


def test_launch_is_checked_and_reported_in_plain_words(qapp, ctl_win, monkeypatch):
    win = ctl_win
    _stub_launch(win, monkeypatch)
    win.show_panel("agent")
    pump(qapp)
    win.agent_input.setText("open Notes")
    win.agent_submit()
    pump(qapp)
    log = win.agent_log.toPlainText()
    assert "Verified" in log and "Notes" in log
    assert win.agent_undo.isEnabled()


def test_launch_that_cannot_be_seen_is_not_called_done(qapp, ctl_win, monkeypatch):
    win = ctl_win
    _stub_launch(win, monkeypatch, appears=False)
    win.show_panel("agent")
    win.agent_input.setText("open Ghost")
    win.agent_submit()
    pump(qapp)
    log = win.agent_log.toPlainText()
    assert "Not verified" in log
    assert "Done" not in log
    assert not win.agent_undo.isEnabled()  # nothing we can safely undo


def test_undo_button_quits_only_what_we_launched(qapp, ctl_win, monkeypatch):
    win = ctl_win
    _stub_launch(win, monkeypatch)
    win.show_panel("agent")
    win.agent_input.setText("open Notes")
    win.agent_submit()
    pump(qapp)
    assert "Notes" in win._runner.running
    win.agent_undo.click()
    pump(qapp, lambda: "Notes" not in win._runner.running)
    pump(qapp, lambda: "quit" in win.agent_log.toPlainText().lower())
    assert "Notes" not in win._runner.running
    assert "Finder" in win._runner.running
    assert not win.agent_undo.isEnabled()


def test_confirm_dialog_says_up_front_whether_undo_works(qapp, ctl_win, monkeypatch):
    import jarvis.desktop_qt as dq

    seen = []

    class Box(_FakeMessageBox):
        def exec(self):
            seen.append(self.informative)
            return 0

    monkeypatch.setattr(dq, "QMessageBox", Box)
    monkeypatch.setattr(dq.agent, "execute_logged",
                        lambda a, p, **k: agent.Result(True, a, ("ok",)))
    win = ctl_win
    win.agent_handle("open https://example.com")
    win.agent_handle("open Notes")
    assert "cannot be undone" in seen[0].lower()
    assert "undo" in seen[1].lower() and "launch" in seen[1].lower()


def test_new_strings_exist_in_both_languages():
    for key in ("button.undo_last", "agent.undo.launch_app", "agent.undo.open_url",
                "agent.undo.open_file", "agent.undo.nothing", "outcome.verified",
                "outcome.unverified", "outcome.failed", "outcome.cancelled"):
        for lang in ("en", "hi_en"):
            assert translate(key, lang) != key, (key, lang)


def test_undo_with_no_controller_or_nothing_to_undo_is_a_clean_message(qapp, ctl_win):
    win = ctl_win
    win.show_panel("agent")
    assert not win.agent_undo.isEnabled()
    win.agent_undo_last()
    pump(qapp)
    assert "nothing to undo" in win.agent_log.toPlainText().lower()


def test_edit_menu_has_undo_that_follows_the_stack(qapp, ctl_win, monkeypatch):
    win = ctl_win
    assert win.undo_action.text() == "Undo last action" and not win.undo_action.isEnabled()
    _stub_launch(win, monkeypatch)
    win.agent_input.setText("open Notes")
    win.agent_submit()
    pump(qapp)
    assert win.undo_action.isEnabled()
    win.undo_action.trigger()
    pump(qapp, lambda: "Notes" not in win._runner.running)
    pump(qapp, lambda: not win.undo_action.isEnabled())
    assert "Notes" not in win._runner.running and not win.undo_action.isEnabled()
