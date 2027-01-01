"""Lane V: STT language handling for Hindi + English (fake model, no download)."""

from types import SimpleNamespace

import numpy as np
import pytest

from jarvis.stages.base import AudioClip
from jarvis.stages.stt import FasterWhisperStt, SttError


class _FakeModel:
    def __init__(self, probs):
        self.probs = probs
        self.calls = []
        self.detect_calls = 0

    def detect_language(self, audio=None, **kw):
        self.detect_calls += 1
        best = max(self.probs, key=lambda p: p[1])
        return best[0], best[1], self.probs

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        seg = SimpleNamespace(text=" ok ")
        return [seg], SimpleNamespace(language=kw.get("language") or "xx")


def make(cfg_extra=None, probs=(("ur", 0.5), ("hi", 0.3), ("en", 0.2))):
    cfg = {"model": "small", "language": None, "beam_size": 5}
    cfg.update(cfg_extra or {})
    stt = FasterWhisperStt(cfg)
    stt._model = _FakeModel(list(probs))
    return stt


def clip(seconds=1.0):
    return AudioClip(samples=np.zeros(int(16000 * seconds), dtype=np.float32), sample_rate=16000, source="t")


def test_default_behaviour_unchanged_auto_detect():
    stt = make()
    stt.transcribe(clip())
    kw = stt._model.calls[0]
    assert kw["language"] is None and kw["vad_filter"] is False
    assert stt._model.detect_calls == 0


def test_candidates_restrict_detection_to_hindi_or_english():
    # Whisper alone would pick Urdu here; with candidates [hi, en] it must pick Hindi.
    stt = make({"language_candidates": ["hi", "en"]})
    tr = stt.transcribe(clip())
    assert stt._model.calls[0]["language"] == "hi"
    assert tr.language == "hi"


def test_candidates_win_over_language_which_apply_language_rewrites_on_load():
    stt = make({"language": "en", "language_candidates": ["hi", "en"]})
    stt.transcribe(clip())
    assert stt._model.calls[0]["language"] == "hi"


def test_single_candidate_pins_the_language_without_detection():
    stt = make({"language": None, "language_candidates": ["en"]})
    stt.transcribe(clip())
    assert stt._model.calls[0]["language"] == "en"
    assert stt._model.detect_calls == 0


def test_apply_language_cannot_cancel_candidates():
    from jarvis.i18n import apply_language

    raw = {"app": {"language": "en"},
           "stt": {"faster_whisper": {"model": "small", "language_candidates": ["hi", "en"]}},
           "tts": {"kokoro": {"voice": "af_heart"}}, "llm": {"system_prompt": ""}}
    apply_language(raw)
    stt = FasterWhisperStt(raw["stt"]["faster_whisper"])
    stt._model = _FakeModel([("ur", 0.5), ("hi", 0.3), ("en", 0.2)])
    stt.transcribe(clip())
    assert stt._model.calls[0]["language"] == "hi"


def test_candidates_below_min_prob_fall_back_to_auto():
    stt = make({"language_candidates": ["hi", "en"], "candidate_min_prob": 0.4})
    stt.transcribe(clip())
    assert stt._model.calls[0]["language"] is None


def test_prompt_per_detected_language():
    stt = make({
        "language_candidates": ["hi", "en"],
        "initial_prompt": "default",
        "initial_prompt_by_language": {"hi": "आज की meeting", "en": "plain"},
    })
    stt.transcribe(clip())
    assert stt._model.calls[0]["initial_prompt"] == "आज की meeting"


def test_vad_and_decoder_options_are_config():
    stt = make({"vad_filter": True, "condition_on_previous_text": False,
                "no_speech_threshold": 0.5, "beam_size": 8})
    stt.transcribe(clip())
    kw = stt._model.calls[0]
    assert kw["vad_filter"] is True
    assert kw["condition_on_previous_text"] is False
    assert kw["no_speech_threshold"] == 0.5 and kw["beam_size"] == 8


def test_bad_candidates_are_rejected():
    with pytest.raises(SttError, match="language_candidates"):
        FasterWhisperStt({"model": "small", "language_candidates": "hi"})
