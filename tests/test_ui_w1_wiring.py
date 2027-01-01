"""Window side of Lane W1's voice hooks (row 2387, W4): stop hook, quiet stop/cancel, cancel_turn, confirm.

Fakes only: no audio, no model, no real pipeline.
"""

import os
import threading
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from jarvis import pipeline as pipeline_mod  # noqa: E402
from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401


class FakePipe:
    def __init__(self, with_fast_path=True):
        self.stop_hook = None
        self.fast_path = SimpleNamespace(confirm=None) if with_fast_path else None
        self.tool_registry = None
        self.cancelled = 0

    def cancel_turn(self):
        self.cancelled += 1


@pytest.fixture
def piped(win, monkeypatch):
    """The window with a fake pipeline built through the real `_get_pipeline`."""
    monkeypatch.setenv("JARVIS_ALLOW_REAL_PIPELINE", "1")
    pipe = FakePipe()
    monkeypatch.setattr(pipeline_mod.VoicePipeline, "from_config", classmethod(lambda cls, *a, **k: pipe))
    win._get_pipeline()
    return win, pipe


def test_pipeline_gets_the_stop_hook_and_the_confirm_callback(piped, monkeypatch):
    win, pipe = piped
    assert callable(pipe.stop_hook) and callable(pipe.fast_path.confirm)
    calls = []
    monkeypatch.setattr(win, "_stop_playback", lambda: calls.append("stopped"))
    pipe.stop_hook()
    assert calls == ["stopped"]


def test_stop_hook_from_a_worker_thread_runs_on_the_ui_thread(piped, qapp, monkeypatch):
    win, pipe = piped
    where = []
    monkeypatch.setattr(win, "_stop_playback", lambda: where.append(threading.current_thread()))
    t = threading.Thread(target=pipe.stop_hook)
    t.start()
    t.join(5)
    pump(qapp)
    assert where == [threading.main_thread()]


def test_a_pipeline_without_a_fast_path_is_fine(win, monkeypatch):
    monkeypatch.setenv("JARVIS_ALLOW_REAL_PIPELINE", "1")
    pipe = FakePipe(with_fast_path=False)
    monkeypatch.setattr(pipeline_mod.VoicePipeline, "from_config", classmethod(lambda cls, *a, **k: pipe))
    win._get_pipeline()
    assert callable(pipe.stop_hook)


def test_stop_button_cancels_the_running_turn(piped):
    win, pipe = piped
    win._set_voice_state("thinking")  # the Stop button is only live while something is going on
    win.stop_button.click()
    assert pipe.cancelled == 1


def test_stop_without_a_pipeline_does_not_fail(win):
    win._pipeline = None
    win._stop_voice()


def test_volume_confirmation_uses_the_existing_dialog(piped, monkeypatch):
    win, pipe = piped
    asked = []

    def dialog(title, text):
        asked.append((title, text, threading.current_thread()))
        return True

    monkeypatch.setattr(win, "_confirm", dialog)
    assert pipe.fast_path.confirm("volume_step", "volume up 10 points") is True
    title, text, thread = asked[0]
    assert "volume up 10 points" in text and title
    assert thread is threading.main_thread()


def test_volume_confirmation_from_the_voice_thread_waits_for_the_answer(piped, qapp, monkeypatch):
    win, pipe = piped
    monkeypatch.setattr(win, "_confirm", lambda title, text: threading.current_thread() is threading.main_thread())
    result = []
    t = threading.Thread(target=lambda: result.append(pipe.fast_path.confirm("mute_set", "mute the sound")))
    t.start()
    for _ in range(200):
        pump(qapp)
        if not t.is_alive():
            break
    t.join(5)
    assert result == [True]


def test_declined_or_broken_dialog_never_confirms(piped, monkeypatch):
    win, pipe = piped
    monkeypatch.setattr(win, "_confirm", lambda title, text: False)
    assert pipe.fast_path.confirm("volume_step", "x") is False

    def boom(title, text):
        raise RuntimeError("dialog failed")

    monkeypatch.setattr(win, "_confirm", boom)
    assert pipe.fast_path.confirm("volume_step", "x") is False


def test_confirm_gives_up_and_says_no_when_nobody_answers(piped, monkeypatch):
    win, pipe = piped
    from jarvis import desktop_qt

    monkeypatch.setattr(desktop_qt, "CONFIRM_TIMEOUT_S", 0.2)
    monkeypatch.setattr(win, "_confirm", lambda title, text: threading.Event().wait(5) or True)
    result = []
    t = threading.Thread(target=lambda: result.append(pipe.fast_path.confirm("volume_step", "x")))
    t.start()
    t.join(3)
    assert result == [False]


@pytest.mark.parametrize("message", [
    "StopRequested: stop word heard ('stop'); nothing to say",
    "TurnCancelled: turn cancelled in stage llm",
    "EchoDetected: heard itself",
])
def test_stop_and_cancel_are_quiet_not_errors(win, message):
    win._on_task_error("voice", message)
    assert win._last_turn_failed is False


def test_a_real_error_is_still_an_error(win):
    win._on_task_error("voice", "LlmError: model unreachable")
    assert win._last_turn_failed is True


def test_quiet_error_helper_recognises_the_exception_classes():
    from jarvis import desktop_qt

    quiet = desktop_qt._is_quiet_turn_error
    assert quiet(pipeline_mod.StopRequested("x")) and quiet(pipeline_mod.TurnCancelled("x"))
    assert quiet(pipeline_mod.EchoDetected("x")) and not quiet(RuntimeError("x"))


def test_the_player_is_bound_to_the_pipeline_once_it_exists(piped):
    from test_ui_stream import NullBackend

    win, pipe = piped
    bound = []
    pipe.bind_player = bound.append
    win._player_backend = NullBackend()
    player = win._get_player(pipe)
    assert bound == [player]
    assert win._get_player(pipe) is player and bound == [player]  # built, and bound, once
