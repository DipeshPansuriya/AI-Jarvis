"""STT stage smoke: fixed audio file in, transcript object out.
Model name comes from the caller (config), never hardcoded."""

from jarvis.io import read_wav
from jarvis.stages.stt import FasterWhisperStt


def test_faster_whisper_transcribes_hello(hello_wav):
    stt = FasterWhisperStt({"model": "base", "compute_type": "int8", "language": "en", "beam_size": 1})
    clip = read_wav(hello_wav)
    tr = stt.transcribe(clip)
    assert isinstance(tr.text, str)
    assert tr.text.strip(), "expected a non-empty transcript"
    assert "time" in tr.text.lower()
    assert tr.duration_s > 0.5