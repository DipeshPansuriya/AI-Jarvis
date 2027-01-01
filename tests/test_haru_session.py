"""Session state machine with a scripted client: no model, no socket, no Qt."""

import numpy as np
import pytest

from jarvis.haru.errors import HaruResourceGuard
from jarvis.haru.session import HaruSession, HaruState

FRAME = np.zeros(3200, dtype=np.float32)
TONE = (0.2 * np.sin(2 * np.pi * 220 * np.arange(3200) / 24000)).astype(np.float32)


class ScriptedClient:
    def __init__(self, messages):
        self.messages = list(messages)
        self.audio = []
        self.barge_ins = []
        self.stopped = False
        self.started = None

    def send_start(self, card, reference, **kwargs):
        self.started = (card, reference)

    def send_audio(self, samples, *, seq=None):
        self.audio.append(np.array(samples, dtype=np.float32))
        return seq or 1

    def barge_in(self, reason="user"):
        self.barge_ins.append(reason)

    def stop(self, timeout_s=3.0):
        self.stopped = True
        self.messages.append({"type": "stopped"})
        return {"type": "stopped"}

    def next_event(self, timeout_s=None):
        return self.messages.pop(0) if self.messages else None

    def close(self):
        self.closed = True


def frame(text="", audio=None, *, seq=1, step_ms=40.0, rss_mb=500.0, peak_mb=600.0, done=False):
    import base64

    audio = TONE if audio is None else audio
    return {
        "type": "frame",
        "protocol": 1,
        "seq": seq,
        "index": seq,
        "text": text,
        "audio_b64": base64.b64encode(np.asarray(audio, dtype=np.float32).tobytes()).decode(),
        "rms": 0.2,
        "peak": 0.2,
        "step_ms": step_ms,
        "done": done,
        "rss_mb": rss_mb,
        "peak_mb": peak_mb,
    }


def test_ready_then_audio_transitions_to_speaking_and_reports_first_audio():
    client = ScriptedClient([
        {"type": "ready", "rss_mb": 7000, "peak_mb": 7300},
        frame("hello there", TONE, seq=1),
        frame("", np.zeros(3200, dtype=np.float32), seq=2),
    ])
    texts, audios, states = [], [], []
    session = HaruSession(
        client,
        on_text=texts.append,
        on_audio=audios.append,
        on_state=states.append,
        max_process_rss_mb=9000,
    )
    session.begin("card", "reference.wav")
    assert session.state is HaruState.STARTING
    assert client.started == ("card", "reference.wav")
    session.pump(timeout_s=0.05)
    assert session.state is HaruState.SPEAKING
    assert texts == ["hello there"]
    assert len(audios) == 1
    assert session.metrics.first_audio_s is not None
    assert session.metrics.first_text_s is not None
    assert session.metrics.received_frames == 2
    assert HaruState.LISTENING in states or HaruState.SPEAKING in states


def test_audio_is_chunked_to_3200_samples_and_sent_under_cap():
    client = ScriptedClient([
        {"type": "ready", "rss_mb": 100, "peak_mb": 200},
        frame("", TONE, seq=1),
    ])
    session = HaruSession(client, max_outstanding_frames=4, max_process_rss_mb=9000)
    session.begin("c", "r")
    session.pump(timeout_s=0.05)  # ready -> listening
    block = np.arange(10000, dtype=np.float32)
    assert session.push_audio(block) is True
    session.pump(timeout_s=0.05)
    sent = b"".join(a.tobytes() for a in client.audio)
    assert len(sent) == 3 * 3200 * 4  # three whole frames, 400 samples stay buffered
    assert len(client.audio[0]) == 3200
    assert len(client.audio[-1]) == 3200
    session.stop()


def test_barge_in_keeps_session_alive_and_notifies_helper():
    client = ScriptedClient([
        {"type": "ready", "rss_mb": 100, "peak_mb": 200},
        frame("still talking", TONE, seq=1),
    ])
    session = HaruSession(client, max_process_rss_mb=9000)
    session.begin("c", "r")
    session.pump(timeout_s=0.05)
    assert session.state is HaruState.SPEAKING
    session.barge_in("user tap")
    assert session.state is HaruState.LISTENING
    assert client.barge_ins == ["user tap"]
    assert session.metrics.barge_ins == 1
    # The session is still usable after barge-in.
    session.pump(timeout_s=0.05)
    assert session.state is HaruState.LISTENING
    session.stop()


def test_resource_guard_stops_session_with_clear_error():
    client = ScriptedClient([
        {"type": "ready", "rss_mb": 100, "peak_mb": 200},
        frame("", TONE, seq=1, rss_mb=9500, peak_mb=9800),
    ])
    session = HaruSession(client, max_process_rss_mb=9000)
    session.begin("c", "r")
    session.pump(timeout_s=0.05)
    assert session.state is HaruState.ERROR
    assert "memory" in session.metrics.last_error
    assert "9000" in session.metrics.last_error


def test_input_buffer_drops_oldest_samples_when_helper_stalls():
    client = ScriptedClient([
        {"type": "ready", "rss_mb": 100, "peak_mb": 200},
        frame("", TONE, seq=1),
    ])
    session = HaruSession(
        client,
        max_outstanding_frames=1000,
        max_input_seconds=0.2,  # 4800 samples
        max_process_rss_mb=9000,
    )
    session.begin("c", "r")
    session.pump(timeout_s=0.05)
    session.push_audio(np.ones(24000, dtype=np.float32))
    assert session.metrics.dropped_frames >= 5  # ~1.6 s of a 2 s input
    assert session._input.size <= 4800
    session.stop()


def test_stop_closes_client_and_reports_idle():
    client = ScriptedClient([
        {"type": "ready", "rss_mb": 100, "peak_mb": 200},
        frame("", TONE, seq=1),
    ])
    states = []
    session = HaruSession(client, on_state=states.append, max_process_rss_mb=9000)
    session.begin("c", "r")
    session.pump(timeout_s=0.05)
    assert session.stop() is True
    assert session.state is HaruState.IDLE
    assert client.stopped is True
    assert HaruState.IDLE in states