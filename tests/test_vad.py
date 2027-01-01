"""VAD stage smoke: fixed audio in, speech segments out (typed, bounded)."""

import numpy as np

from jarvis.io import read_wav
from jarvis.stages.base import AudioClip
from jarvis.stages.vad import PassthroughVad, SileroVad

VAD_CFG = {"threshold": 0.5, "min_speech_ms": 100, "min_silence_ms": 300, "sample_rate": 16000}


def test_passthrough_vad_returns_whole_clip(hello_wav):
    clip = read_wav(hello_wav)
    segs = PassthroughVad({}).detect(clip)
    assert len(segs) == 1
    assert segs[0].start_s == 0.0
    assert abs(segs[0].end_s - clip.duration_s) < 0.01


def test_silero_finds_speech_in_hello(hello_wav):
    clip = read_wav(hello_wav)
    # Pad with 1 s of trailing silence so trimming is observable.
    import numpy as np

    padded = np.concatenate([clip.samples, np.zeros(16000, dtype=np.float32)])
    pad_clip = AudioClip(samples=padded, sample_rate=16000, source="hello+padded")
    segs = SileroVad(VAD_CFG).detect(pad_clip)
    speech_s = sum(s.end_s - s.start_s for s in segs)
    assert len(segs) >= 1
    # Speech found, trailing silence trimmed.
    assert 0.2 < speech_s < pad_clip.duration_s - 0.5


def test_silero_finds_nothing_in_pure_silence():
    clip = AudioClip(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000, source="silence")
    segs = SileroVad(VAD_CFG).detect(clip)
    speech_s = sum(s.end_s - s.start_s for s in segs)
    assert speech_s < 0.1