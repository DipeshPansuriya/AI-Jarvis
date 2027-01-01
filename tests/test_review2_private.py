"""Review 2 (2026-12-24): M2 clear/log, M4 stalled stream, M8 spoken secrets. Invented values only."""

from __future__ import annotations

import sys
import types

import pytest

from jarvis import heard, mic
from jarvis.text_redact import scrub


def test_m2_clear_takes_the_corrections_and_their_audio(tmp_path):
    store = heard.HeardStore(tmp_path)
    store.record("alpha words")
    log = heard.MisheardLog(tmp_path, enabled=True, save_audio=True)
    log.add(store.last(1)[0], "beta words", audio_wav=b"RIFF")
    store.clear()
    assert store.last(5) == [] and log.list() == []
    assert not list(tmp_path.rglob("*.wav"))


class _Stalled:
    opened = 0
    closed = 0

    def __init__(self, **_kw):
        type(self).opened += 1

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        type(self).closed += 1


def test_m4_a_read_timeout_closes_the_stream_so_the_next_read_reopens(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(InputStream=_Stalled))
    hub = mic.PersistentInput(16000, None, keepalive_s=60)
    try:
        for _ in range(2):
            with pytest.raises(Exception, match="timed out"):
                hub.read(160, timeout=0.02)
    finally:
        hub.close()
    assert (_Stalled.opened, _Stalled.closed) == (2, 2)


@pytest.mark.parametrize("said, secret", [
    ("mera password hunter2 hai", "hunter2"),
    ("password hai hunter2", "hunter2"),
    ("mera password tiger hai", "tiger"),
    ("wifi ka password Blue@Sky hai", "Blue@Sky"),
    ("my password hunter2", "hunter2"),
    ("OTP 482913 hai", "482913"),
    ("otp hai 4 8 2 9 1 3", "4 8 2 9 1 3"),
    ("482913 mera OTP hai", "482913"),
    ("mera ATM pin 4321 hai", "4321"),
    ("api key abc123XYZ789 hai", "abc123XYZ789"),
    ("मेरा पासवर्ड hunter2 है", "hunter2"),
    ("मेरा पासवर्ड शेरखान है", "शेरखान"),
    ("ओटीपी ४८२९१३ है", "४८२९१३"),
    ("मेरा पिन 4321 है", "4321"),
])
def test_m8_spoken_secrets_are_masked(said, secret):
    out = scrub(said)
    assert secret not in out and "[redacted]" in out, out


@pytest.mark.parametrize("said", [
    "password change karna hai",
    "mera password galat hai",
    "password bhool gaya hai",
    "password reset kaise karte hai",
    "OTP nahi aaya hai",
    "OTP abhi tak nahi mila",
    "pin code 411045 hai",
    "secret baat hai",
    "token number kya hai",
    "api key kahan milega",
    "पासवर्ड बदलना है",
    "मेरा पासवर्ड गलत है",
    "ओटीपी नहीं आया है",
    "the token limit is 4096",
])
def test_m8_ordinary_sentences_are_left_alone(said):
    assert scrub(said) == said


def test_m2_pipeline_and_tk_window_do_not_log_what_was_said():
    """The voice.log writers outside desktop_qt: no line is built from the words themselves."""
    import inspect
    import re

    from jarvis import desktop, pipeline

    for module in (pipeline, desktop):
        source = inspect.getsource(module)
        assert not re.search(r"\{(?:result\.)?(?:transcript\.text|transcript_text|reply_text)[^{}:]*\}", source)
        assert "{shown!r}" not in source
