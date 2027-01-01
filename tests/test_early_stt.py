"""Lane W1 (row 2384): early STT inside the end-of-speech pause. Fake VAD probability and fake STT; no model, no device."""

import threading
import time

import numpy as np

from jarvis.mic import EarlyStt, Endpointer

RATE = 16000
FRAME = 512


def prob(frame):
    return 1.0 if float(np.max(np.abs(frame))) > 0.1 else 0.0


def speech(s):
    return np.full(int(RATE * s), 0.5, dtype=np.float32)


def quiet(s):
    return np.full(int(RATE * s), 0.001, dtype=np.float32)


class Stt:
    def __init__(self, delay=0.0, fail=False):
        self.calls, self.delay, self.fail = [], delay, fail

    def __call__(self, clip):
        self.calls.append(len(clip.samples))
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("stt down")
        return f"heard {len(clip.samples)}"


def drive(early, parts, step=FRAME):
    audio = np.concatenate(parts)
    for i in range(0, len(audio), step):
        if early.feed(audio[i:i + step]):
            return True
    return False


def make(stt, trigger_s=0.3, silence_s=0.6, **kw):
    ep = Endpointer(RATE, silence_s=silence_s, prob_fn=prob)
    return ep, EarlyStt(ep, stt, trigger_s=trigger_s, **kw)


def test_transcription_starts_in_the_pause_and_the_result_is_reused():
    stt = Stt(delay=0.1)
    ep, early = make(stt)
    assert drive(early, [quiet(0.2), speech(1.0), quiet(2.0)])
    clip = ep.clip()
    assert early.take(clip) == f"heard {len(clip.samples)}"
    assert stt.calls == [len(clip.samples)]  # started once, on exactly the audio that became final
    assert early.stats == {"started": 1, "used": 1, "discarded": 0}


def test_it_starts_before_the_turn_ends():
    started_at = []
    ep, early = make(lambda clip: started_at.append(ep.quiet_for_s) or "x", trigger_s=0.3, silence_s=0.6)
    drive(early, [speech(0.8), quiet(2.0)])
    early.take(ep.clip())
    assert started_at and 0.3 <= started_at[0] < 0.6  # in the pause, ahead of the endpoint


def test_speech_that_resumes_discards_the_snapshot_and_a_new_one_is_taken():
    stt = Stt()
    ep, early = make(stt, max_runs=3)
    drive(early, [speech(0.8), quiet(0.4), speech(0.6), quiet(2.0)])
    clip = ep.clip()
    text = early.take(clip)
    assert text == f"heard {len(clip.samples)}"  # only the snapshot of the FINAL audio is accepted
    assert len(stt.calls) == 2 and early.stats["discarded"] == 1 and early.stats["used"] == 1


def test_run_cap_bounds_wasted_work():
    stt = Stt()
    ep, early = make(stt, max_runs=1)
    drive(early, [speech(0.8), quiet(0.4), speech(0.6), quiet(2.0)])
    assert len(stt.calls) == 1  # the second pause is not transcribed early
    assert early.take(ep.clip()) is None  # the only snapshot is stale: the caller runs normal STT


def test_failed_transcription_gives_none_not_an_error():
    ep, early = make(Stt(fail=True))
    drive(early, [speech(0.8), quiet(2.0)])
    assert early.take(ep.clip()) is None


def test_take_waits_for_a_run_that_is_still_going():
    stt = Stt(delay=0.3)
    ep, early = make(stt)
    drive(early, [speech(0.8), quiet(2.0)])
    t0 = time.perf_counter()
    assert early.take(ep.clip()).startswith("heard")
    assert time.perf_counter() - t0 < 2.0


def test_take_with_a_different_clip_or_none():
    ep, early = make(Stt())
    drive(early, [speech(0.8), quiet(2.0)])
    other = ep.clip()
    other.samples = other.samples[:-100]
    assert early.take(other) is None
    assert early.take(None) is None


def test_no_speech_never_transcribes():
    stt = Stt()
    ep, early = make(stt)
    drive(early, [quiet(9.0)])
    assert stt.calls == [] and early.take(ep.clip()) is None


def test_feed_returns_the_endpointers_answer_and_reset_clears_state():
    stt = Stt()
    ep, early = make(stt)
    assert drive(early, [speech(0.5), quiet(2.0)]) is True
    early.reset()
    assert not ep.done and early.stats == {"started": 0, "used": 0, "discarded": 0}
    assert drive(early, [speech(0.5), quiet(2.0)]) is True


def test_from_config_flag_and_values():
    ep = Endpointer(RATE, prob_fn=prob)
    assert EarlyStt.from_config({}, ep, Stt()) is None
    assert EarlyStt.from_config({"voice": {"early_stt": {"enabled": False}}}, ep, Stt()) is None
    e = EarlyStt.from_config({"voice": {"early_stt": {"enabled": True, "trigger_s": 0.25, "max_runs": 3}}}, ep, Stt())
    assert e.trigger_s == 0.25 and e.max_runs == 3
    # a trigger that is not before the endpoint would never help: clamp under silence_s
    e = EarlyStt.from_config({"voice": {"early_stt": {"enabled": True, "trigger_s": 5}}}, ep, Stt())
    assert e.trigger_s < ep.silence_s


def test_runs_off_the_feeding_thread():
    gate = threading.Event()
    ep, early = make(lambda clip: gate.wait(2) and "late")
    t0 = time.perf_counter()
    drive(early, [speech(0.8), quiet(2.0)])
    assert time.perf_counter() - t0 < 1.0  # feeding never blocks on the model
    gate.set()
    assert early.take(ep.clip()) == "late"


# ---- wave-1 review fixes (row 2395, row 9) ----

import inspect  # noqa: E402


def test_a_discarded_snapshot_that_has_not_started_never_runs_stt():
    lock = threading.RLock()
    stt = Stt()
    ep, early = make(stt, max_runs=3, stt_lock=lock)
    lock.acquire()  # the normal STT (or another snapshot) holds the model
    drive(early, [speech(0.8), quiet(0.4)])  # snapshot 1 is started and waits for the model
    drive(early, [speech(0.6)])  # speech resumed: snapshot 1 is discarded
    lock.release()
    time.sleep(0.3)
    assert stt.calls == []  # the stale snapshot never ran on the shared model
    drive(early, [quiet(2.0)])
    clip = ep.clip()
    assert early.take(clip) == f"heard {len(clip.samples)}"
    assert len(stt.calls) == 1


def test_early_and_normal_stt_never_run_at_the_same_time():
    lock = threading.RLock()
    running, peak = [0], [0]
    guard = threading.Lock()

    def stt(clip):
        with guard:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.15)
        with guard:
            running[0] -= 1
        return "x"

    ep, early = make(stt, stt_lock=lock)
    drive(early, [speech(0.8), quiet(0.4)])  # a snapshot is running now

    def normal():
        with lock:  # what the pipeline does around the normal STT call
            stt(None)

    t = threading.Thread(target=normal)
    t.start()
    time.sleep(0.02)
    t.join(5)
    early.take(None)
    time.sleep(0.2)
    assert peak[0] == 1


def test_the_lock_is_taken_from_the_pipeline_that_owns_transcribe_clip():
    class Pipe:
        def __init__(self):
            self.stt_lock = threading.RLock()

        def transcribe_clip(self, clip):
            return "x"

    pipe = Pipe()
    ep = Endpointer(RATE, prob_fn=prob)
    early = EarlyStt.from_config({"voice": {"early_stt": {"enabled": True}}}, ep, pipe.transcribe_clip)
    assert early.stt_lock is pipe.stt_lock


def test_take_is_capped_near_the_stt_p95_not_30_seconds():
    assert inspect.signature(EarlyStt.take).parameters["timeout_s"].default == 3.0
    stt = Stt(delay=1.5)
    ep, early = make(stt)
    drive(early, [speech(0.8), quiet(2.0)])
    t0 = time.perf_counter()
    assert early.take(ep.clip(), timeout_s=0.2) is None  # normal STT takes over
    assert time.perf_counter() - t0 < 1.0
    assert early.timed_out == 1


def test_a_snapshot_given_up_on_is_never_used_later():
    stt = Stt(delay=0.5)
    ep, early = make(stt)
    drive(early, [speech(0.8), quiet(2.0)])
    clip = ep.clip()
    assert early.take(clip, timeout_s=0.05) is None
    time.sleep(0.7)  # the slow snapshot finishes after we stopped waiting ...
    assert early.take(clip, timeout_s=0.05) is None  # ... and its text is not served


def test_reset_cancels_a_waiting_snapshot():
    lock = threading.RLock()
    stt = Stt()
    ep, early = make(stt, stt_lock=lock)
    lock.acquire()
    drive(early, [speech(0.8), quiet(0.4)])
    early.reset()
    lock.release()
    time.sleep(0.3)
    assert stt.calls == []


def test_take_timeout_comes_from_config():
    ep = Endpointer(RATE, prob_fn=prob)
    e = EarlyStt.from_config({"voice": {"early_stt": {"enabled": True, "take_timeout_s": 1.5}}}, ep, Stt())
    assert e.take_timeout_s == 1.5
    assert EarlyStt.from_config({"voice": {"early_stt": {"enabled": True}}}, ep, Stt()).take_timeout_s == 3.0
