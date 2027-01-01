"""Streaming endpointing (Silero-style per-frame probability) + R32 mic fixes.

The VAD probability is injected (``prob_fn``), so no model and no device.
"""

import queue
import sys
import threading
import types

import numpy as np
import pytest

from jarvis import mic
from jarvis.mic import Endpointer, EnergyFrameVad, capture_until_endpoint

RATE = 16000
FRAME = 512


def _prob(frame):
    return 1.0 if float(np.max(np.abs(frame))) > 0.1 else 0.0


def _speech(seconds):
    return np.full(int(RATE * seconds), 0.5, dtype=np.float32)


def _quiet(seconds, level=0.001):
    return np.full(int(RATE * seconds), level, dtype=np.float32)


def _run(ep, parts, step=FRAME):
    audio = np.concatenate(parts)
    for i in range(0, len(audio), step):
        if ep.feed(audio[i:i + step]):
            break
    return ep


def test_ends_after_trailing_silence_not_before():
    ep = Endpointer(RATE, silence_s=0.6, prob_fn=_prob)
    _run(ep, [_quiet(0.3), _speech(1.0), _quiet(0.5)])
    assert not ep.done  # 0.5 s of quiet is shorter than 0.6
    _run(ep, [_quiet(0.2)])
    assert ep.done and ep.reason == "silence"
    assert 0.6 <= ep.quiet_for_s < 0.7


def test_mid_sentence_pause_does_not_cut_off():
    ep = Endpointer(RATE, silence_s=0.6, prob_fn=_prob)
    _run(ep, [_speech(0.8), _quiet(0.5), _speech(0.8), _quiet(0.5)])
    assert not ep.done
    _run(ep, [_quiet(0.3)])
    assert ep.done and ep.reason == "silence"


def test_hysteresis_keeps_a_wobbling_probability_in_speech():
    probs = iter([0.9] * 10 + [0.4, 0.45, 0.4, 0.45] * 12 + [0.1] * 40)
    ep = Endpointer(RATE, silence_s=0.6, threshold=0.5, neg_threshold=0.35,
                    prob_fn=lambda _f: next(probs))
    n = 0
    while not ep.done and n < 200:
        ep.feed(np.zeros(FRAME, dtype=np.float32))
        n += 1
    assert ep.reason == "silence"
    assert n > 10 + 48  # the 0.4-0.45 stretch counted as still speaking


def test_short_click_is_not_speech():
    ep = Endpointer(RATE, silence_s=0.6, min_speech_s=0.15, no_speech_s=3.0, prob_fn=_prob)
    _run(ep, [_quiet(0.2), _speech(0.05), _quiet(4.0)])
    assert ep.done and ep.reason == "no_speech"
    assert not ep.speech_started


def test_no_speech_timeout_prevents_a_long_hang_on_noise():
    ep = Endpointer(RATE, no_speech_s=2.0, max_s=30.0, prob_fn=lambda _f: 0.0)
    _run(ep, [_quiet(5.0, level=0.05)])  # fan-like noise, VAD says no speech
    assert ep.done and ep.reason == "no_speech"
    assert ep.elapsed_s < 2.2


def test_max_seconds_is_a_hard_cap():
    ep = Endpointer(RATE, max_s=2.0, prob_fn=lambda _f: 1.0)
    _run(ep, [_speech(5.0)])
    assert ep.done and ep.reason == "max"


def test_clip_has_pre_roll_and_trimmed_tail():
    ep = Endpointer(RATE, silence_s=0.6, pre_roll_s=0.3, tail_keep_s=0.2, prob_fn=_prob)
    _run(ep, [_quiet(1.0), _speech(1.0), _quiet(1.0)])
    clip = ep.clip()
    assert clip.sample_rate == RATE
    # 0.3 pre-roll + 0.15 start lag + 1.0 speech + 0.2 kept tail (+/- a frame or two)
    assert 1.4 <= clip.duration_s <= 1.8
    assert float(np.max(np.abs(clip.samples[: int(0.2 * RATE)]))) < 0.1  # starts in the quiet
    assert float(np.max(np.abs(clip.samples))) == pytest.approx(0.5)


def test_clip_is_none_without_speech():
    ep = Endpointer(RATE, no_speech_s=1.0, prob_fn=lambda _f: 0.0)
    _run(ep, [_quiet(2.0)])
    assert ep.clip() is None


def test_odd_block_sizes_are_buffered_into_frames():
    ep = Endpointer(RATE, silence_s=0.6, prob_fn=_prob)
    _run(ep, [_speech(0.6), _quiet(1.0)], step=333)
    assert ep.done and ep.reason == "silence"


def test_energy_fallback_adapts_to_a_noisy_room():
    vad = EnergyFrameVad()
    noise = (np.random.default_rng(0).standard_normal(FRAME) * 0.02).astype(np.float32)
    for _ in range(60):
        assert vad(noise) < 0.5  # steady noise floor is not speech
    loud = (np.random.default_rng(1).standard_normal(FRAME) * 0.2).astype(np.float32)
    assert vad(loud) >= 0.5


def test_capture_until_endpoint_with_injected_blocks():
    audio = np.concatenate([_quiet(0.3), _speech(0.8), _quiet(1.5)])
    blocks = [audio[i:i + FRAME] for i in range(0, len(audio), FRAME)]
    ep = Endpointer(RATE, silence_s=0.6, prob_fn=_prob)
    clip, info = capture_until_endpoint(RATE, endpointer=ep, block_source=iter(blocks))
    assert info["reason"] == "silence" and info["speech"] is True
    assert clip is not None and clip.duration_s < 2.0


def test_capture_until_endpoint_no_speech_returns_none_clip():
    blocks = [_quiet(0.032) for _ in range(200)]
    ep = Endpointer(RATE, no_speech_s=1.0, prob_fn=lambda _f: 0.0)
    clip, info = capture_until_endpoint(RATE, endpointer=ep, block_source=iter(blocks))
    assert clip is None and info["reason"] == "no_speech" and info["speech"] is False


def test_capture_until_endpoint_source_ending_early_still_returns_speech():
    blocks = [_speech(0.032) for _ in range(30)]
    ep = Endpointer(RATE, prob_fn=_prob)
    clip, info = capture_until_endpoint(RATE, endpointer=ep, block_source=iter(blocks))
    assert info["reason"] == "source_ended"
    assert clip is not None


# ---------------- R32: no hard-coded device, locked session, read timeout ----------------


def test_no_hard_coded_fallback_device():
    assert mic.DEFAULT_FALLBACK_DEVICES == ()


def test_session_device_is_thread_safe():
    mic.reset_session()

    def worker(n):
        for i in range(200):
            mic.remember_device(f"dev{n}")
            mic.session_device()

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert str(mic.session_device()).startswith("dev")
    mic.reset_session()


class _FakeStream:
    def __init__(self, feed, **kw):
        self.kw = kw
        self.callback = kw.get("callback")
        self.feed = feed

    def __enter__(self):
        if self.feed:
            self.feed(self.callback)
        return self

    def __exit__(self, *a):
        return False

    def start(self):
        if self.feed:
            self.feed(self.callback)

    def stop(self):
        pass

    def close(self):
        pass


def _fake_sd(monkeypatch, feed):
    mod = types.SimpleNamespace(InputStream=lambda **kw: _FakeStream(feed, **kw))
    monkeypatch.setitem(sys.modules, "sounddevice", mod)


def test_default_read_times_out_instead_of_blocking(monkeypatch):
    _fake_sd(monkeypatch, feed=None)  # a stream that never delivers audio
    monkeypatch.setattr(mic, "READ_SLACK_S", 0.05)
    with pytest.raises(Exception) as exc:
        mic._read_default(None, 160, 16000)
    assert "timed out" in str(exc.value)


def test_default_read_collects_callback_blocks(monkeypatch):
    def feed(cb):
        for _ in range(4):
            cb(np.full((80, 1), 0.25, dtype=np.float32), 80, None, None)

    _fake_sd(monkeypatch, feed)
    out = mic._read_default(None, 160, 16000)
    assert out.shape == (160,) and np.allclose(out, 0.25)


def test_persistent_stream_keeps_audio_contiguous_between_reads(monkeypatch):
    holder = {}

    def feed(cb):
        holder["cb"] = cb

    _fake_sd(monkeypatch, feed)
    hub = mic.PersistentInput(16000, None, keepalive_s=60)
    hub.start()
    try:
        for value in (0.1, 0.2):
            holder["cb"](np.full((160, 1), value, dtype=np.float32), 160, None, None)
        first = hub.read(160, timeout=1.0)
        second = hub.read(160, timeout=1.0)
        assert np.allclose(first, 0.1) and np.allclose(second, 0.2)
    finally:
        hub.close()


# ---- Lane E hardening (row 2357): N8, N14 ----

def test_n8_each_silero_vad_owns_its_model_state(monkeypatch):
    class Model:
        def __init__(self):
            self.resets = 0

        def reset_states(self):
            self.resets += 1

    made = []

    def load():
        made.append(Model())
        return made[-1]

    monkeypatch.setitem(sys.modules, "silero_vad", types.SimpleNamespace(load_silero_vad=load))
    a, b = mic.SileroFrameVad(), mic.SileroFrameVad()
    assert len(made) == 2 and a._model is not b._model
    a.reset()
    assert made[0].resets == 1 and made[1].resets == 0


def test_n14_concurrent_start_opens_one_stream(monkeypatch):
    import threading
    import time

    opened = []

    class Slow(_FakeStream):
        def __init__(self, **kw):
            time.sleep(0.05)
            opened.append(self)
            super().__init__(None, **kw)

    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(InputStream=lambda **kw: Slow(**kw)))
    hub = mic.PersistentInput(16000, None, keepalive_s=60)
    threads = [threading.Thread(target=hub.start) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    try:
        assert len(opened) == 1
    finally:
        hub.close()


def test_n14_close_during_read_reports_closed_not_stalled(monkeypatch):
    import threading
    import time

    _fake_sd(monkeypatch, feed=None)
    hub = mic.PersistentInput(16000, None, keepalive_s=60)
    errors = []

    def reader():
        try:
            hub.read(160, timeout=2.0)
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))

    t = threading.Thread(target=reader)
    t.start()
    time.sleep(0.2)
    hub.close()
    t.join(3)
    assert errors and "closed" in errors[0] and "stalled" not in errors[0]
