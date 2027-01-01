"""Row 2426 in the window: mic warnings, mic choice, "What I heard". Offscreen; no device is opened."""

import copy
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

import yaml  # noqa: E402

from test_desktop_qt import BASE, pump, qapp, win  # noqa: E402,F401

from jarvis import heard, mic  # noqa: E402
from jarvis.config import JarvisConfig  # noqa: E402
from jarvis.pipeline import PipelineError, VoicePipeline  # noqa: E402
from jarvis.stages.base import AudioClip, SpeechSegment, Transcript  # noqa: E402

DEVICES = [{"index": 0, "name": "MacBook Pro Microphone"}]


class DeadRecorder:
    sample_rate = 16000
    peak = max_peak = 0.0
    running = True
    device = None

    def __init__(self, elapsed):
        self.elapsed, self.stopped = elapsed, False

    def elapsed_s(self):
        return self.elapsed

    def stop(self):
        self.stopped = True
        return AudioClip(np.zeros(16000, np.float32), 16000, "mic")

    def unfed_blocks(self):
        return []


def _listening(win, recorder):
    win.recorder = recorder
    win._mic_recording = True
    win._turn_user_initiated = True
    win._set_voice_state("listening")
    win._last_voice_ts = 0.0  # long "silent": only the dead-mic rule may hold the turn open


def test_a_dead_mic_waits_two_seconds_then_names_the_device(qapp, win, monkeypatch):
    monkeypatch.setattr(mic, "default_input_name", lambda: "Wireless Microphone")
    recorder = DeadRecorder(1.0)
    _listening(win, recorder)
    win._poll_listening()
    assert win._voice_state == "listening" and not recorder.stopped
    recorder.elapsed = 2.1
    win._poll_listening()
    assert recorder.stopped and win._voice_state == "idle"
    assert "Wireless Microphone" in win.chat_status.text() and "silent" in win.chat_status.text()


def test_a_quiet_room_ends_on_silence_without_a_warning(qapp, win, monkeypatch):
    recorder = DeadRecorder(5.0)
    recorder.peak = 0.0008
    _listening(win, recorder)
    finished = []
    monkeypatch.setattr(win, "_finish_listening", lambda: finished.append(True))
    win._poll_listening()
    assert finished == [True] and "silent" not in win.chat_status.text()


def test_missing_named_mic_uses_the_default_and_says_so(qapp, win, monkeypatch):
    monkeypatch.setattr(mic, "list_input_devices", lambda: DEVICES)
    monkeypatch.setattr(mic, "default_input_name", lambda: "MacBook Pro Microphone")
    win._input_device = "USB Mic"
    assert win._choose_mic() is None
    assert "USB Mic" in win.chat_status.text() and "MacBook Pro Microphone" in win.chat_status.text()


def test_saving_a_mic_choice_applies_it_now_to_talk_key_and_wake_word(qapp, win):
    win._save_privacy_switch("wake.push_to_talk.device", "USB Mic")
    win._apply_mic_settings()
    assert win._input_device == win.recorder.device == win.meter.device == "USB Mic"


def test_wake_window_silence_is_warned_once(qapp, win):
    class Alive:
        def is_alive(self):
            return True

    win._wake_thread = Alive()
    mic.note_signal("Wireless Microphone", 0.0, 5.0)
    try:
        win._update_meter()
        assert "Wireless Microphone" in win.chat_status.text()
        win.chat_status.setText("")
        win._update_meter()
        assert win.chat_status.text() == ""
    finally:
        win._wake_thread = None
        mic.reset_session()


def test_heard_panel_sits_in_privacy_and_both_switches_save(qapp, win, tmp_path):
    panel = win.heard_panel
    assert panel.parent() is win.privacy_panel
    assert not panel.keep_box.isChecked()  # the correction log is off by default
    heard.HeardStore().record("recall the weather", language="en", engine="faster_whisper")
    panel.refresh()
    assert "faster_whisper" in panel.list.item(0).text() and "lang en" in panel.list.item(0).text()

    panel.keep_box.click()
    panel.list.setCurrentRow(0)
    panel.fix_edit.setText("tell me the weather")
    panel.fix_button.click()
    assert heard.MisheardLog(enabled=True).list()[0]["correction"] == "tell me the weather"

    panel.facts_combo.setCurrentIndex(0)
    panel.facts_combo.activated.emit(0)
    saved = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert saved["heard"]["misheard_log"] is True and saved["memory"]["auto_facts"] == "off"


def test_facts_switch_applies_to_the_running_extractor(qapp, win):
    class Extractor:
        llm = memory = object()
        mode, enabled = "auto", True

    win._pipeline = type("P", (), {"fact_extractor": Extractor(), "close": lambda self: None})()
    ex = win._pipeline.fact_extractor
    win._save_privacy_switch("memory.auto_facts", "off")
    assert (ex.enabled, ex.mode) == (False, "off")
    win._save_privacy_switch("memory.auto_facts", "review")
    assert (ex.enabled, ex.mode) == (True, "review")
    win._pipeline = None


def test_panel_strings_exist_in_both_languages(qapp, win):
    win.heard_panel.set_language("hi_en")
    assert win.heard_panel.title.text() == "What I heard"  # UX 14
    assert not any(text.startswith("heard.") for text in (win.heard_panel.title.text(), win.heard_panel.keep_box.text()))


# -- the pipeline records what STT said --------------------------------------


class _Stt:
    name = "faster_whisper"

    def transcribe(self, clip):
        return Transcript(text="kal ka mausam", language="hi", duration_s=1.0)


class _Vad:
    def __init__(self, speech=True):
        self.speech = speech

    def detect(self, clip):
        return [SpeechSegment(clip.samples, clip.sample_rate, 0.0, 1.0)] if self.speech else []


class _NameGate:
    name = "name"

    def check_transcript(self, text):
        raise PipelineError("say my name first")


def _pipe(tmp_path, wake=None, speech=True):
    pipe = VoicePipeline(wake=wake, vad=_Vad(speech), stt=_Stt(), llm=None, tts=None,
                         system_prompt="", llm_profile_name="x")
    pipe.heard = heard.HeardStore(tmp_path / "h")
    return pipe


CLIP = AudioClip(np.zeros(16000, np.float32), 16000, "t")


def test_a_missed_name_is_still_listed_with_its_language(tmp_path):
    pipe = _pipe(tmp_path, wake=_NameGate())
    with pytest.raises(PipelineError, match="name"):
        pipe.run_clip(CLIP, tmp_path / "r.wav", require_wake=True)
    [entry] = pipe.heard.last()
    assert (entry.text, entry.language, entry.engine) == ("kal ka mausam", "hi", "faster_whisper")


@pytest.mark.parametrize("require_wake", [True, False])
def test_quiet_turn_with_no_speech_does_not_raise(tmp_path, require_wake):
    pipe = _pipe(tmp_path, wake=_NameGate(), speech=False)
    result = pipe.run_clip(CLIP, tmp_path / "r.wav", require_wake=require_wake, quiet=True)
    assert result.quiet and result.reason == "no_speech"
    assert pipe.heard.last() == []


def test_from_config_gives_typed_turns_the_extractor_and_a_history(tmp_path, make_cfg):
    cfg = make_cfg()
    pipe = VoicePipeline.from_config(cfg)
    assert pipe.memory.fact_extractor is pipe.fact_extractor is not None  # M4
    assert pipe.heard.enabled and pipe.heard.max_entries == 200
    pipe.close()


def test_launch_probe_keeps_a_named_mic_that_is_unplugged(qapp, win, monkeypatch):
    monkeypatch.setattr(mic, "list_input_devices", lambda: DEVICES)
    monkeypatch.setattr(mic, "default_input_name", lambda: "MacBook Pro Microphone")
    monkeypatch.setattr(mic, "autodetect_input",
                        lambda **kw: {"device": "MacBook Pro Microphone", "label": "x", "peak": 0.3})
    persisted = []
    monkeypatch.setattr(win.store, "save", lambda changes: persisted.append(changes) or {"ok": True})
    win._input_device = "USB Mic"
    win._start_device_autodetect()
    assert pump(qapp, lambda: "USB Mic" in win.chat_status.text(), timeout_s=5.0)
    assert win._input_device == "USB Mic" and persisted == [] and win.meter.device is None


def test_talk_key_recorder_applies_the_gain(monkeypatch):
    import sys
    import types

    from jarvis.desktop_qt import MicRecorder

    class Stream:
        def __init__(self, callback, **kw):
            self.callback = callback

        def start(self):
            self.callback(np.full((4, 1), 0.1, np.float32), 4, None, None)

        stop = close = lambda self: None

    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(InputStream=Stream))
    mic.set_gain(3)
    try:
        recorder = MicRecorder()
        recorder.start()
        assert recorder.max_peak == pytest.approx(0.3)
        assert float(recorder.stop().samples[0]) == pytest.approx(0.3)
    finally:
        mic.set_gain(1.0)
