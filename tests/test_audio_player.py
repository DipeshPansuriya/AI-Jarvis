"""AudioPlayer: sentence queue, gapless fill, instant stop, resample, stats.

No device: tests drive ``fill()`` (the audio callback) directly.
"""

import numpy as np

from jarvis.audio_player import AudioPlayer, NullBackend
from jarvis.stages.base import AudioClip

RATE = 24000
BLOCK = 480  # 20 ms


def _clip(value=0.5, n=2400, rate=RATE):
    return AudioClip(samples=np.full(n, value, dtype=np.float32), sample_rate=rate)


def _player(**kw):
    clock = kw.pop("clock", None)
    p = AudioPlayer(sample_rate=RATE, backend=NullBackend(), block_frames=BLOCK,
                    **({"clock": clock} if clock else {}), **kw)
    return p


def _drain(p, blocks):
    return np.concatenate([p.fill(BLOCK) for _ in range(blocks)])


def test_starts_idle_and_plays_queued_audio_in_order():
    p = _player()
    assert p.state == "idle" and not p.is_playing
    p.enqueue(_clip(0.25, 480))
    p.enqueue(_clip(0.75, 480))
    assert p.state == "playing"
    out = _drain(p, 2)
    assert np.allclose(out[:480], 0.25) and np.allclose(out[480:], 0.75)


def test_gapless_between_chunks_inside_one_block():
    p = _player()
    p.enqueue(_clip(0.5, 300))
    p.enqueue(_clip(0.5, 300))
    block = p.fill(BLOCK)
    assert np.allclose(block[:480], 0.5)  # 300 + 180 from the next chunk, no zeros


def test_end_turn_returns_to_idle_after_drain():
    states = []
    p = _player(on_state=states.append)
    p.enqueue(_clip(0.5, 480))
    p.end_turn()
    assert p.is_playing
    p.fill(BLOCK)
    p.fill(BLOCK)  # callback sees the queue empty and the turn closed
    assert p.state == "idle"
    assert states == ["playing", "idle"]
    assert p.wait(timeout=0.1) is True


def test_open_turn_with_empty_queue_is_an_underrun_not_idle():
    t = [0.0]
    p = _player(clock=lambda: t[0])
    p.enqueue(_clip(0.5, 480))
    p.fill(BLOCK)
    t[0] = 0.05
    p.fill(BLOCK)  # nothing queued, turn still open: silence + gap starts
    assert p.state == "playing"
    t[0] = 0.20
    p.enqueue(_clip(0.5, 480))  # TTS caught up
    p.fill(BLOCK)
    s = p.stats()
    assert s["underruns"] == 1
    assert 0.1 < s["max_gap_s"] < 0.2


def test_stop_is_instant_and_silences_the_next_block():
    ended = []

    class Guard:
        def begin_speaking(self):
            ended.append("begin")

        def end_speaking(self):
            ended.append("end")

    p = _player(echo_guard=Guard())
    for _ in range(10):
        p.enqueue(_clip(0.5, 4800))
    p.fill(BLOCK)
    p.stop()
    assert p.state == "idle"
    assert np.all(p.fill(BLOCK) == 0.0)
    assert ended == ["begin", "end"]
    # later enqueues in the same dead turn still play (a new turn)
    p.enqueue(_clip(0.5, 480))
    assert p.state == "playing"


def test_stop_drops_chunks_enqueued_by_a_late_synthesis_thread():
    p = _player()
    p.enqueue(_clip(0.5, 4800))
    gen = p.generation
    p.stop()
    assert p.enqueue(_clip(0.9, 4800), generation=gen) is False  # stale turn ignored
    assert np.all(p.fill(BLOCK) == 0.0)


def test_resamples_other_rates_to_the_stream_rate():
    p = _player()
    p.enqueue(AudioClip(samples=np.full(2205, 0.5, dtype=np.float32), sample_rate=22050))
    out = _drain(p, 5)  # 2205 @22050 = 0.1 s = 2400 frames @24000
    assert np.count_nonzero(out) in range(2390, 2410)


def test_play_is_one_shot_enqueue_plus_end_turn():
    p = _player()
    p.play(_clip(0.5, 480))
    p.fill(BLOCK)
    p.fill(BLOCK)
    assert p.state == "idle"


def test_first_sound_stat_and_stop_latency():
    t = [10.0]
    p = _player(clock=lambda: t[0])
    p.enqueue(_clip(0.5, 4800))
    t[0] = 10.04
    p.fill(BLOCK)
    assert abs(p.stats()["first_sound_s"] - 0.04) < 1e-6
    t[0] = 10.10
    p.stop()
    t[0] = 10.12
    p.fill(BLOCK)
    assert abs(p.stats()["stop_to_silence_s"] - 0.02) < 1e-6


def test_close_stops_backend():
    be = NullBackend()
    p = AudioPlayer(sample_rate=RATE, backend=be, block_frames=BLOCK)
    p.start()
    assert be.running
    p.close()
    assert not be.running


def test_nan_and_clipping_are_sanitised():
    p = _player()
    p.enqueue(AudioClip(samples=np.array([np.nan, 5.0, -5.0] + [0.0] * 477, dtype=np.float32),
                        sample_rate=RATE))
    out = p.fill(BLOCK)
    assert out[0] == 0.0 and out[1] == 1.0 and out[2] == -1.0


def test_n9_concurrent_start_starts_the_backend_once():
    import threading
    import time

    class SlowBackend(NullBackend):
        starts = 0

        def start(self, *a, **k):
            time.sleep(0.05)
            SlowBackend.starts += 1

    p = AudioPlayer(sample_rate=RATE, backend=SlowBackend(), block_frames=BLOCK)
    threads = [threading.Thread(target=p.start) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert SlowBackend.starts == 1


# -- C1-06 / C1-05: a stale or late sink call must never start (or restart) the backend

def test_a_stale_generation_never_starts_the_backend():
    p = _player()
    gen = p.generation
    p.stop()  # Stop pressed: generation bumped
    assert p.enqueue(_clip(), generation=gen) is False
    assert p._backend.running is False  # no stream opened for a dropped chunk


def test_enqueue_after_close_is_refused_and_does_not_restart_the_backend():
    p = _player()
    p.enqueue(_clip())
    p.close()
    assert p._backend.running is False
    assert p.enqueue(_clip()) is False
    assert p._backend.running is False  # no PortAudio stream leaked at quit
    assert not p.is_playing


def test_begin_close_rejects_late_chunks_before_the_final_close():
    p = _player()
    gen = p.generation
    p.begin_close()
    assert p.generation != gen
    assert p.enqueue(_clip(), generation=gen) is False
    assert p.enqueue(_clip()) is False
    p.close()
    assert p._backend.running is False
