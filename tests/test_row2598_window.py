"""Row 2598 (window side): barge-in goes through the window and a quiet turn
adds no bubble. These use a duck-typed window (no QApplication, no audio)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from jarvis import desktop_qt
from jarvis.io import read_wav
from jarvis.pipeline import VoicePipeline
from jarvis.stages.base import AudioClip, LlmReply, SpeechSegment, Transcript
from jarvis.stages.wake import PushToTalkWake

HELLO = "tests/fixtures/hello.wav"


class _Log:
    def __init__(self):
        self.lines: list[str] = []

    def write(self, message: str) -> None:
        self.lines.append(str(message))


def _bare_window(**overrides):
    """A DesktopWindow-like object with only the attributes the tested methods touch."""
    window = SimpleNamespace(
        log=_Log(),
        interrupted=[],
        states=[],
        bubbles=[],
        notices=[],
        finished=0,
        pipeline=None,
        ran=[],
        results=[],
        bridge=SimpleNamespace(voice=SimpleNamespace(emit=lambda text: None)),
    )
    window._ks_call = SimpleNamespace(call=SimpleNamespace(emit=lambda fn: fn()))  # "on the UI thread"
    window._dock_hook = lambda name: {
        "set_voice_notice": lambda text: window.notices.append(text),
        "mark_interrupted": lambda: window.interrupted.append(True),
    }.get(name)
    window._set_voice_state = lambda state: window.states.append(state)
    window._notify_voice_notice = lambda text: window.notices.append(text)
    window._mark_interrupted_bubble = lambda: window._dock_hook("mark_interrupted") and window.interrupted.append(True)
    window._get_pipeline = lambda: window.pipeline
    window._turn_sink = lambda pipe: (None, None)
    window._run_bg = lambda work, callback, label=None: (
        window.ran.append(label),
        setattr(window, "result", work()),
    )[1]
    window._voice_done = lambda result: window.results.append(result)
    window._voice_turn_finished = lambda: setattr(window, "finished", window.finished + 1)
    window._append_chat = lambda *args, **kwargs: window.bubbles.append(args)
    for key, value in overrides.items():
        setattr(window, key, value)
    return window


class _StubLlm:
    name = "stub"
    timeout_s = 30.0

    def complete(self, messages):
        return LlmReply(text="Hello there", model="stub")


class _StubTts:
    def synthesize(self, text):
        return AudioClip(samples=np.zeros(2400, dtype=np.float32), sample_rate=24000)


def _pipeline(reply: str = "Hello there"):
    class StubVad:
        def detect(self, clip):
            return [SpeechSegment(clip.samples, clip.sample_rate, 0.0, clip.duration_s)]

    class StubStt:
        def transcribe(self, clip):
            return Transcript(text="hello jarvis", language="en", duration_s=clip.duration_s)

    class Llm(_StubLlm):
        def complete(self, messages):
            return LlmReply(text=reply, model="stub")

    wake = PushToTalkWake(
        {"capture": "file", "sample_rate": 16000, "duration_s": 2},
        capture_fn=lambda sample_rate, window_s: read_wav(HELLO, target_rate=sample_rate),
    )
    return VoicePipeline(
        wake=wake, vad=StubVad(), stt=StubStt(), llm=Llm(), tts=_StubTts(),
        system_prompt="be brief", llm_profile_name="stub",
    )


def test_barge_in_wiring_marks_the_bubble_and_shows_listening():
    window = _bare_window(pipeline=_pipeline())
    clip = read_wav(HELLO, target_rate=16000)

    desktop_qt.DesktopWindow._on_barge_in_turn(window, clip)

    # The dock was told listening and the interrupted bubble was marked.
    assert window.states == ["listening"]
    assert window.interrupted == [True]
    # The turn ran in a worker (not the barge thread) with the barge clip.
    assert window.ran == ["barge-in"]
    result = window.result
    assert result.quiet is False
    assert result.transcript_text == "hello jarvis"
    assert result.reply_text == "Hello there"


def test_quiet_turn_adds_no_bubble_and_rearms():
    window = _bare_window()

    class Quiet:
        quiet = True
        reason = "no_speech"
        transcript_text = ""

    desktop_qt.DesktopWindow._note_quiet_result(window, Quiet())

    assert len(window.log.lines) == 1
    assert "quiet turn" in window.log.lines[0]
    assert "no bubble" in window.log.lines[0]
    assert window.bubbles == []          # nothing appended to the chat
    assert window.finished == 1          # the turn re-armed


def test_quiet_result_with_no_reason_is_reported_as_no_speech():
    window = _bare_window()

    class Quiet:
        quiet = True
        reason = ""

    desktop_qt.DesktopWindow._note_quiet_result(window, Quiet())

    assert "no_speech" in window.log.lines[0]


def test_mic_failure_shows_one_plain_notice_and_logs_the_reason():
    window = _bare_window()
    window._mic_recovery = SimpleNamespace(
        failed=lambda reason: 5.0,
        notice=lambda: "mic unavailable; retrying in 5s",
    )

    problems = []
    window._show_problem = lambda raw, where="", **kw: problems.append(kw.get("kind"))
    delay = desktop_qt.DesktopWindow._mic_failed(window, RuntimeError("device stalled"))

    assert delay == 5.0
    assert window.states == ["idle"]
    assert problems == ["mic"]
    assert "mic unavailable; retrying in 5s" in window.log.lines


def test_notice_is_skipped_when_the_dock_has_no_hook():
    window = _bare_window()
    window._dock_hook = lambda name: None  # no dock API: skip silently

    desktop_qt.DesktopWindow._notify_voice_notice(window, "Local model offline")

    assert window.log.lines == []  # no crash, no traceback, no notice
    assert window.notices == []