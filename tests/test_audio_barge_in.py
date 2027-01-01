"""Row 2510: AudioPlayer support for barge-in — output level, instant stop, guard handoff.

The audio callback is driven by hand (NullBackend), so no device ever opens.
"""

import numpy as np

from jarvis.audio_player import AudioPlayer, NullBackend
from jarvis.echo_guard import BargeInMonitor, EchoGuard
from jarvis.stages.base import AudioClip

RATE = 24000
BLOCK = 480  # 20 ms
FRAME = 512
STEP = FRAME / 16000


class FakeClock:
    def __init__(self, start: float = 10.0):
        self.t = start

    def __call__(self) -> float:
        return self.t


def _clip(value=0.5, n=2400, rate=RATE):
    return AudioClip(samples=np.full(n, value, dtype=np.float32), sample_rate=rate)


def _player(**kw):
    return AudioPlayer(sample_rate=RATE, backend=NullBackend(), block_frames=BLOCK, **kw)


def test_output_level_tracks_the_block_and_drops_on_stop():
    clock = FakeClock()
    p = _player(clock=clock)
    assert p.output_level == 0.0
    p.enqueue(_clip(0.4))
    assert p.state == "playing" and p.output_level == 0.0  # nothing left the speaker yet
    p.fill(BLOCK)
    assert p.output_level == np.float32(0.4)
    p.stop()
    assert p.output_level == 0.0


def test_stop_during_playback_silences_the_next_block_immediately():
    clock = FakeClock()
    guard = EchoGuard(clock=clock)
    p = _player(echo_guard=guard, clock=clock)
    p.enqueue(_clip(0.8, n=24000))  # one second
    p.fill(BLOCK)
    assert guard.speaking and p.is_playing
    generation = p.generation
    p.stop()
    assert p.generation == generation + 1
    assert not p.is_playing and p.output_level == 0.0
    assert np.all(p.fill(BLOCK) == 0.0)
    assert guard.active  # the old tail still protects the hands-free re-arm


def test_monitor_trigger_stops_the_real_player_once():
    clock = FakeClock()
    guard = EchoGuard(clock=clock)
    p = _player(echo_guard=guard, clock=clock)
    monitor = BargeInMonitor(guard=guard, clock=clock, sample_rate=16000,
                             playing=lambda: p.is_playing)
    p.enqueue(_clip(0.8, n=24000))
    p.fill(BLOCK)  # playback is running; output_level is what the mic could echo

    def feed(n, peak):
        for _ in range(n):
            monitor.feed(np.full(FRAME, peak, dtype=np.float32), now=clock.t)
            clock.t += STEP

    feed(5, 0.05)  # arm window: our own output at the mic is quiet
    feed(7, 0.7)   # the user talks over it
    assert monitor.triggers == 1 and monitor.capturing
    p.stop()  # what the pipeline does on the trigger
    assert np.all(p.fill(BLOCK) == 0.0)
    assert p.output_level == 0.0
    # The captured utterance is still available for the next turn.
    feed(25, 0.02)
    clip = monitor.take()
    assert clip is not None and clip.sample_rate == 16000 and clip.duration_s > 0.2
