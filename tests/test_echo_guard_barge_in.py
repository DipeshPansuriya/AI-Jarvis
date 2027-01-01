"""Row 2510: the barge-in state machine, frame by frame, with a fake clock.

No device, no sleeps, no model: 16 kHz frames of a chosen peak stand in for the
VAD-only capture. Every timing (arm window, minimum speech, debounce, silence)
is exercised exactly.
"""

import numpy as np
import pytest

from jarvis.echo_guard import BargeInMonitor, EchoGuard

FRAME = 512
RATE = 16000
STEP = FRAME / RATE  # 32 ms


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.t = start

    def __call__(self) -> float:
        return self.t


def rig(**kw):
    clock = FakeClock()
    guard = EchoGuard(clock=clock)
    monitor = BargeInMonitor(guard=guard, clock=clock, sample_rate=RATE, **kw)
    return monitor, guard, clock


def feed(monitor, clock, n, peak=0.0, prob=None):
    events = []
    for _ in range(n):
        events.append(monitor.feed(np.full(FRAME, peak, dtype=np.float32), now=clock.t))
        clock.t += STEP
    return events


def arm(monitor, guard, clock, peak=0.1, n=5):
    """Start playback and fill the 150 ms arm window with our own echo level."""
    guard.begin_speaking()
    return feed(monitor, clock, n, peak=peak)


# -- the trigger -------------------------------------------------------------


def test_sustained_speech_over_playback_triggers_once_after_200ms():
    monitor, guard, clock = rig()
    arm(monitor, guard, clock, peak=0.1)
    events = feed(monitor, clock, 7, peak=0.6)  # 7 x 32 ms = 224 ms
    assert events.count("trigger") == 1
    assert events.index("trigger") >= 6  # never before 200 ms of speech
    assert monitor.triggers == 1 and monitor.capturing


def test_200ms_blip_is_ignored():
    monitor, guard, clock = rig()
    arm(monitor, guard, clock, peak=0.1)
    loud = feed(monitor, clock, 5, peak=0.6)  # 160 ms: a cough, not a barge-in
    quiet = feed(monitor, clock, 3, peak=0.02)
    loud_again = feed(monitor, clock, 5, peak=0.6)  # another 160 ms blip
    assert "trigger" not in loud + quiet + loud_again
    assert monitor.triggers == 0


def test_no_interrupt_in_the_first_150ms_of_playback():
    monitor, guard, clock = rig()
    guard.begin_speaking()  # t = 100.0
    quiet = feed(monitor, clock, 3, peak=0.05)   # 0-96 ms: our echo
    loud = feed(monitor, clock, 2, peak=0.9)     # 96-128 ms: the user starts, still the arm window
    assert "trigger" not in quiet + loud
    more = feed(monitor, clock, 7, peak=0.9)     # 200 ms of speech counted after the arm
    assert "trigger" in more
    # The trigger happened at >= arm_after_s + min_speech_s from playback start.
    assert clock.t - 100.0 >= 0.15 + 0.2


# -- the echo gate -----------------------------------------------------------


def test_our_own_playback_is_never_the_trigger():
    monitor, guard, clock = rig()
    arm(monitor, guard, clock, peak=0.45)  # the mic hears our reply at 0.45
    assert abs(monitor.echo_ref - 0.45) < 1e-6
    events = feed(monitor, clock, 30, peak=0.45)  # the same level keeps coming back
    assert "trigger" not in events
    assert monitor.triggers == 0
    # Only clearly louder audio (the user) gets through the gate.
    speech = feed(monitor, clock, 7, peak=0.95)
    assert "trigger" in speech


def test_echo_gate_is_off_when_the_guard_is_disabled():
    clock = FakeClock()
    guard = EchoGuard(enabled=False, clock=clock)
    monitor = BargeInMonitor(guard=guard, clock=clock, sample_rate=RATE,
                             playing=lambda: True)
    feed(monitor, clock, 5, peak=0.02)  # arm window, measured but not gated
    events = feed(monitor, clock, 7, peak=0.6)
    assert "trigger" in events  # no echo protection, but the peak floor still applies


def test_a_frame_that_is_not_loud_enough_never_counts():
    monitor, guard, clock = rig()
    arm(monitor, guard, clock, peak=0.05)
    assert monitor.threshold == 0.3  # the guard's barge_in_peak floor
    events = feed(monitor, clock, 30, peak=0.29)
    assert "trigger" not in events


def test_vad_probability_gates_a_loud_frame():
    calls = {"n": 0}

    def prob_fn(_frame):
        calls["n"] += 1
        return 0.1  # loud, but the VAD says it is not speech

    monitor, guard, clock = rig(prob_fn=prob_fn)
    arm(monitor, guard, clock, peak=0.05)
    assert "trigger" not in feed(monitor, clock, 20, peak=0.9)
    monitor.set_prob_fn(lambda _frame: 0.9)
    assert "trigger" in feed(monitor, clock, 7, peak=0.9)
    assert calls["n"] > 0


# -- bounds ------------------------------------------------------------------


def test_one_interrupt_per_turn():
    monitor, guard, clock = rig(max_per_turn=1, arm_after_s=0.0)
    guard.begin_speaking()
    assert "trigger" in feed(monitor, clock, 7, peak=0.6)
    assert "utterance_ready" in feed(monitor, clock, 25, peak=0.02)
    assert "trigger" not in feed(monitor, clock, 20, peak=0.6)
    assert monitor.triggers == 1


def test_debounce_suppresses_a_second_trigger_within_300ms():
    monitor, guard, clock = rig(debounce_s=0.3, max_per_turn=2, arm_after_s=0.0,
                                silence_s=STEP)  # one quiet frame closes the utterance
    guard.begin_speaking()
    assert "trigger" in feed(monitor, clock, 7, peak=0.6)
    assert "utterance_ready" in feed(monitor, clock, 1, peak=0.02)
    # A new utterance reaches 200 ms inside the debounce window: suppressed.
    assert "trigger" not in feed(monitor, clock, 7, peak=0.6)
    clock.t += 0.1  # now the debounce has expired
    assert "trigger" in feed(monitor, clock, 7, peak=0.6)


# -- the fresh utterance -----------------------------------------------------


def test_the_utterance_is_captured_after_the_trigger():
    monitor, guard, clock = rig()
    arm(monitor, guard, clock, peak=0.1)
    assert "trigger" in feed(monitor, clock, 7, peak=0.6)
    assert monitor.capturing
    assert "utterance_ready" in feed(monitor, clock, 25, peak=0.02)
    clip = monitor.take()
    assert clip is not None and clip.sample_rate == RATE
    # 200 ms of onset + enough of the silence to close it, minus the kept tail.
    assert 0.35 <= clip.duration_s <= 0.75
    assert float(np.max(np.abs(clip.samples))) == pytest.approx(0.6, abs=1e-6)
    assert monitor.take() is None  # taken once


def test_a_new_turn_re_arms_the_one_interrupt_allowance():
    monitor, guard, clock = rig(max_per_turn=1, arm_after_s=0.0)
    guard.begin_speaking()
    assert "trigger" in feed(monitor, clock, 7, peak=0.6)
    monitor.begin_turn()
    clock.t += 0.5  # past the debounce
    assert "trigger" in feed(monitor, clock, 7, peak=0.6)
    assert monitor.triggers == 1


def test_ending_playback_resets_the_run_without_a_trigger():
    monitor, guard, clock = rig()
    arm(monitor, guard, clock, peak=0.1)
    feed(monitor, clock, 4, peak=0.6)  # 128 ms, not enough
    guard.end_speaking()
    feed(monitor, clock, 3, peak=0.6)
    assert monitor.triggers == 0


def test_echo_guard_exposes_when_playback_started():
    clock = FakeClock()
    guard = EchoGuard(clock=clock)
    assert guard.speaking_since is None
    guard.begin_speaking()
    assert guard.speaking_since == 100.0
    guard.end_speaking()
    assert guard.speaking_since is None
