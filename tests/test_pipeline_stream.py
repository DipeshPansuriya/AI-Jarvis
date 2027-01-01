"""Lane B pipeline behaviour: sentence chunk sink on both paths, pronunciation,
echo refusal, deadline pass-through, poller close (R14), warmup backoff (R33).
All stubs; no models, no devices.
"""

import threading
import time

import numpy as np
import pytest

from jarvis import tools as tools_mod
from jarvis.echo_guard import EchoGuard
from jarvis.pipeline import EchoDetected, PipelineError, VoicePipeline
from jarvis.pronunciation import PronunciationTable
from jarvis.stages.base import AudioClip, LlmReply, SpeechSegment, Transcript


class _Vad:
    def detect(self, clip):
        return [SpeechSegment(clip.samples, clip.sample_rate, 0.0, clip.duration_s)]


class _Stt:
    def __init__(self, text="jarvis, what is up?"):
        self.text = text

    def transcribe(self, clip):
        return Transcript(text=self.text, language="en", duration_s=clip.duration_s)


class _Tts:
    name = "stub-tts"

    def __init__(self, per_call_s=0.0):
        self.calls = []
        self.per_call_s = per_call_s

    def synthesize(self, text):
        self.calls.append(text)
        time.sleep(self.per_call_s)
        return AudioClip(samples=np.full(2400, 0.5, dtype=np.float32), sample_rate=24000)


class _BufferedLlm:
    def __init__(self, text):
        self.text = text

    def complete(self, messages, tools=None):
        return LlmReply(text=self.text, model="stub")


class _StreamLlm:
    def __init__(self, deltas):
        self.deltas = deltas

    def stream(self, messages):
        yield from self.deltas


class _Registry:
    def schemas(self):
        return []

    def execute(self, name, args):
        return "ok"


def _clip():
    return AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)


def _pipe(llm, tts=None, stt=None, registry=None, **kw):
    return VoicePipeline(
        wake=None, vad=_Vad(), stt=stt or _Stt(), llm=llm, tts=tts or _Tts(),
        system_prompt="", llm_profile_name="stub", turn_deadline_s=30.0,
        tool_registry=registry, **kw,
    )


REPLY = "First sentence is here. Second one follows now. Third and last one."


def test_tool_path_streams_per_sentence_to_the_sink(tmp_path):
    tts = _Tts()
    got = []
    pipe = _pipe(_BufferedLlm(REPLY), tts=tts, registry=_Registry(),
                 chunk_sink=lambda clip: got.append(len(tts.calls)) or True)
    result = pipe._run(_clip(), tmp_path / "o.wav")
    assert tts.calls == ["First sentence is here.", "Second one follows now.", "Third and last one."]
    # the sink saw chunk 1 after only 1 synth call: playback starts before the rest is made
    assert got == [1, 2, 3]
    assert result.reply_text == REPLY
    assert result.output_path.exists()


def test_tool_path_without_sink_keeps_one_shot_synthesis(tmp_path):
    tts = _Tts()
    pipe = _pipe(_BufferedLlm(REPLY), tts=tts, registry=_Registry())
    pipe._run(_clip(), tmp_path / "o.wav")
    assert tts.calls == [REPLY]


def test_flag_off_keeps_one_shot_even_with_a_sink(tmp_path):
    tts = _Tts()
    pipe = _pipe(_BufferedLlm(REPLY), tts=tts, registry=_Registry(),
                 chunk_sink=lambda c: True, stream_playback=False)
    pipe._run(_clip(), tmp_path / "o.wav")
    assert tts.calls == [REPLY]


def test_stream_path_speaks_a_tail_without_final_punctuation(tmp_path):
    tts = _Tts()
    pipe = _pipe(_StreamLlm(["Hello there. ", "And a tail", " with no stop"]), tts=tts,
                 chunk_sink=lambda c: True)
    result = pipe._run(_clip(), tmp_path / "o.wav")
    assert tts.calls[-1] == "And a tail with no stop"
    assert result.reply_text == "Hello there. And a tail with no stop"


def test_stream_path_does_not_split_on_abbreviations(tmp_path):
    tts = _Tts()
    pipe = _pipe(_StreamLlm(["Dr. Rao will see you at 3.30 today. ", "Bring your report."]),
                 tts=tts)
    pipe._run(_clip(), tmp_path / "o.wav")
    assert tts.calls[0] == "Dr. Rao will see you at 3.30 today."


def test_sink_returning_false_stops_synthesis(tmp_path):
    tts = _Tts()
    seen = []

    def sink(clip):
        seen.append(1)
        return False  # the user pressed Stop

    pipe = _pipe(_BufferedLlm(REPLY), tts=tts, registry=_Registry(), chunk_sink=sink)
    result = pipe._run(_clip(), tmp_path / "o.wav")
    assert len(tts.calls) == 1 and len(seen) == 1
    assert result.reply_text == REPLY  # text still reported


def test_text_sink_gets_each_sentence(tmp_path):
    texts = []
    pipe = _pipe(_BufferedLlm(REPLY), registry=_Registry(), chunk_sink=lambda c: True,
                 text_sink=texts.append)
    pipe._run(_clip(), tmp_path / "o.wav")
    assert texts[0] == "First sentence is here." and len(texts) == 3


def test_pronunciation_applies_to_tts_text_not_to_the_reply(tmp_path):
    tts = _Tts()
    table = PronunciationTable({"SQL": "sequel"})
    pipe = _pipe(_BufferedLlm("Run the SQL now."), tts=tts, pronunciation=table)
    result = pipe._run(_clip(), tmp_path / "o.wav")
    assert tts.calls == ["Run the sequel now."]
    assert result.reply_text == "Run the SQL now."


def test_echo_of_own_reply_is_refused_in_hands_free(tmp_path):
    guard = EchoGuard()
    pipe = _pipe(_BufferedLlm("The weather in Pune is thirty degrees and sunny."),
                 echo_guard=guard)
    pipe._run(_clip(), tmp_path / "a.wav")  # normal turn; reply noted
    pipe.stt = _Stt("the weather in Pune is thirty degrees and sunny")
    with pytest.raises(EchoDetected):
        pipe._run(_clip(), tmp_path / "b.wav")
    assert issubclass(EchoDetected, PipelineError)
    pipe.stt = _Stt("what about tomorrow in Mumbai please")
    pipe._run(_clip(), tmp_path / "c.wav")  # a real follow-up still goes through


def test_deadline_is_passed_to_the_tool_loop_when_supported(tmp_path, monkeypatch):
    seen = {}

    def loop(llm, registry, messages, max_iterations=5, deadline=None):
        seen["deadline"] = deadline
        return LlmReply(text="Done now.", model="s"), 0

    monkeypatch.setattr(tools_mod, "run_tool_loop", loop)
    pipe = _pipe(_BufferedLlm("x"), registry=_Registry())
    t0 = time.monotonic()  # run_tool_loop deadline is an absolute monotonic instant
    pipe._run(_clip(), tmp_path / "o.wav")
    assert seen["deadline"] is not None
    assert t0 + 25 < seen["deadline"] < t0 + 35  # turn_deadline_s=30 from turn start


def test_old_tool_loop_signature_still_works(tmp_path, monkeypatch):
    def loop(llm, registry, messages, max_iterations=5):
        return LlmReply(text="Done now.", model="s"), 0

    monkeypatch.setattr(tools_mod, "run_tool_loop", loop)
    pipe = _pipe(_BufferedLlm("x"), registry=_Registry())
    assert pipe._run(_clip(), tmp_path / "o.wav").reply_text == "Done now."


def test_close_stops_the_reminder_poller(tmp_path):
    class Poller:
        stopped = 0

        def stop(self, timeout_s=5.0):
            self.stopped += 1

    poller = Poller()
    pipe = _pipe(_BufferedLlm("hi there."), reminder_poller=poller)
    assert pipe.reminder_poller is poller
    pipe.close()
    pipe.close()  # idempotent
    assert poller.stopped == 1 and pipe.reminder_poller is None


def test_from_config_keeps_the_poller_reference(tmp_path, monkeypatch):
    from jarvis import pipeline as pl

    created = []

    class FakePoller:
        def __init__(self, store, poll_interval_s=1.0, on_fire=None):
            created.append(self)
            self.started = False

        def start(self):
            self.started = True

        def stop(self, timeout_s=5.0):
            self.started = False

    import jarvis.reminders as rem

    monkeypatch.setattr(rem, "ReminderPoller", FakePoller)
    from jarvis.config import JarvisConfig

    raw = JarvisConfig.load("config/jarvis.yaml").raw
    import copy

    raw = copy.deepcopy(raw)
    raw["tools"]["enabled"] = True
    raw["tools"]["reminders_db"] = str(tmp_path / "r.db")
    raw["tools"]["reminder_poll_interval_s"] = 5
    for k in ("calendar", "media", "email", "browser", "images"):
        sect = raw.get(k)
        if isinstance(sect, dict):
            sect["enabled"] = False
    raw["memory"]["enabled"] = False
    for k, mod in (("build_wake", None), ("build_vad", None), ("build_stt", None),
                   ("build_llm", None), ("build_tts", None)):
        monkeypatch.setattr(pl, k, lambda *a, **kw: object())
    pipe = VoicePipeline.from_config(JarvisConfig.from_dict(raw))
    assert pipe.reminder_poller is created[0] and created[0].started
    pipe.close()
    assert created[0].started is False


def test_failed_warmup_backs_off_instead_of_a_thread_every_turn(tmp_path):
    calls = []

    class FlakyTts(_Tts):
        is_loaded = False

        def warmup(self):
            calls.append(1)
            raise RuntimeError("load failed")

    now = [0.0]
    pipe = _pipe(_BufferedLlm("ok fine."), tts=FlakyTts(), warmup_clock=lambda: now[0])
    for _ in range(4):
        pipe._run(_clip(), tmp_path / "o.wav")
        for t in threading.enumerate():
            if t.name == "tts-warmup":
                t.join(1)
    assert len(calls) == 1  # still inside the backoff window
    now[0] += 31
    pipe._run(_clip(), tmp_path / "o.wav")
    for t in threading.enumerate():
        if t.name == "tts-warmup":
            t.join(1)
    assert len(calls) == 2
    now[0] += 10_000
    for _ in range(5):
        pipe._run(_clip(), tmp_path / "o.wav")
        for t in threading.enumerate():
            if t.name == "tts-warmup":
                t.join(1)
        now[0] += 10_000
    assert len(calls) == 3  # gives up after 3 failed attempts


# ---------- Lane C2 hook: fact extraction after each turn ----------


def test_fact_extractor_is_called_after_the_turn(tmp_path):
    calls = []

    class Extractor:
        def extract_async(self, user_text, reply_text=""):
            calls.append((user_text, reply_text))

    pipe = _pipe(_BufferedLlm("Nice to meet you."))
    pipe.fact_extractor = Extractor()
    pipe._run(_clip(), tmp_path / "o.wav")
    assert calls == [("jarvis, what is up?", "Nice to meet you.")]


def test_fact_extractor_failure_never_fails_the_turn(tmp_path):
    class Boom:
        def extract_async(self, *a, **k):
            raise RuntimeError("model down")

    pipe = _pipe(_BufferedLlm("All good here."))
    pipe.fact_extractor = Boom()
    assert pipe._run(_clip(), tmp_path / "o.wav").reply_text == "All good here."


def test_from_config_builds_a_disabled_extractor_by_default(tmp_path, monkeypatch):
    """Row 2599 flips the shipped contract: ``memory.auto_facts`` ships
    ``auto``, so ``from_config`` on the shipped file builds an ENABLED
    extractor. An explicit ``auto_facts: false`` still wins and yields a
    disabled extractor (the old default this test used to pin)."""
    import copy

    from jarvis.config import JarvisConfig
    from jarvis import pipeline as pl

    cfg = JarvisConfig.load("config/jarvis.yaml", user_config=False)
    # the configured default is auto, and memory_cfg keeps it (not a bool fallback)
    assert cfg.raw["memory"]["auto_facts"] == "auto"
    assert cfg.memory_cfg()["auto_facts"] == "auto"
    assert cfg.raw["schedules"]["triggers"]["enabled"] is False
    for k in ("build_wake", "build_vad", "build_stt", "build_tts"):
        monkeypatch.setattr(pl, k, lambda *a, **kw: object())
    monkeypatch.setattr(pl, "build_llm", lambda profile: _BufferedLlm("x"))

    raw = copy.deepcopy(cfg.raw)
    raw["tools"]["enabled"] = False
    raw["memory"]["facts_db"] = str(tmp_path / "facts.db")
    pipe = VoicePipeline.from_config(JarvisConfig.from_dict(raw))
    assert pipe.fact_extractor is not None
    assert pipe.fact_extractor.enabled is True
    assert pipe.fact_extractor.mode == "auto"

    # an explicit configuration still wins over the shipped default
    raw["memory"]["auto_facts"] = False
    pipe_off = VoicePipeline.from_config(JarvisConfig.from_dict(raw))
    assert pipe_off.fact_extractor is not None
    assert pipe_off.fact_extractor.enabled is False
    assert pipe_off.fact_extractor.mode == "off"
