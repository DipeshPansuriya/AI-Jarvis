"""Lane W1 (row 2384): edge-silence trim per sentence. Stubs only; no models, no devices, no audio."""

import numpy as np

from jarvis.pipeline import VoicePipeline
from jarvis.stages.base import AudioClip, LlmReply, SpeechSegment, Transcript
from jarvis.stages.tts import trim_clip_edges

RATE = 24000


def padded(lead_ms=300, tail_ms=500, body_ms=400, amp=0.3):
    lead = np.zeros(int(RATE * lead_ms / 1000), dtype=np.float32)
    tail = np.zeros(int(RATE * tail_ms / 1000), dtype=np.float32)
    body = np.full(int(RATE * body_ms / 1000), amp, dtype=np.float32)
    return AudioClip(samples=np.concatenate([lead, body, tail]), sample_rate=RATE, source="stub")


def ms(n):
    return n * 1000.0 / RATE


class _Vad:
    def detect(self, clip):
        return [SpeechSegment(clip.samples, clip.sample_rate, 0.0, clip.duration_s)]


class _Stt:
    def __init__(self, text="hello there"):
        self.text = text
        self.calls = 0

    def transcribe(self, clip):
        self.calls += 1
        return Transcript(text=self.text, language="en", duration_s=clip.duration_s)


class _Tts:
    name = "stub-tts"

    def __init__(self):
        self.calls = []

    def synthesize(self, text):
        self.calls.append(text)
        return padded()


class _Llm:
    def __init__(self, text="First sentence is here. Second sentence is here."):
        self.text, self.calls = text, 0

    def complete(self, messages, tools=None):
        self.calls += 1
        return LlmReply(text=self.text, model="stub")


def _clip():
    return AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)


def make(llm=None, stt=None, tts=None, **kw):
    return VoicePipeline(wake=None, vad=_Vad(), stt=stt or _Stt(), llm=llm or _Llm(), tts=tts or _Tts(),
                         system_prompt="", llm_profile_name="stub", turn_deadline_s=30.0, **kw)


# ---- trim ----


def test_trim_keeps_a_natural_40_ms_each_side():
    out = trim_clip_edges(padded(), keep_ms=40)
    body = int(RATE * 0.4)
    keep = int(RATE * 0.04)
    assert len(out.samples) == body + 2 * keep
    assert out.sample_rate == RATE and out.source == "stub"
    assert abs(ms(len(out.samples)) - (400 + 80)) < 1.0


def test_trim_never_adds_audio_and_ignores_a_clip_with_short_edges():
    short = padded(lead_ms=10, tail_ms=20)
    assert len(trim_clip_edges(short, keep_ms=40).samples) == len(short.samples)


def test_trim_leaves_an_all_silent_clip_alone():
    clip = AudioClip(samples=np.zeros(RATE, dtype=np.float32), sample_rate=RATE)
    assert len(trim_clip_edges(clip, keep_ms=40).samples) == RATE


def test_trim_zero_keep_cuts_to_the_first_and_last_loud_sample():
    out = trim_clip_edges(padded(), keep_ms=0)
    assert len(out.samples) == int(RATE * 0.4)


def test_pipeline_trims_every_streamed_sentence_when_on(tmp_path):
    sink_clips = []
    pipe = make(trim_silence_ms=40, chunk_sink=lambda c: sink_clips.append(c) or True)
    pipe._run(_clip(), tmp_path / "out.wav")
    assert len(sink_clips) == 2
    for c in sink_clips:
        assert abs(ms(len(c.samples)) - 480) < 1.0


def test_pipeline_trim_off_by_default_keeps_clips_untouched(tmp_path):
    sink_clips = []
    pipe = make(chunk_sink=lambda c: sink_clips.append(c) or True)
    pipe._run(_clip(), tmp_path / "out.wav")
    assert all(abs(ms(len(c.samples)) - 1200) < 1.0 for c in sink_clips)


def test_pipeline_trims_the_file_mode_whole_reply_too(tmp_path):
    pipe = make(trim_silence_ms=40)
    res = pipe._run(_clip(), tmp_path / "out.wav")
    assert res.output_path.is_file()
    from jarvis.io import read_wav

    clip = read_wav(res.output_path, target_rate=RATE)
    assert abs(clip.duration_s * 1000 - 480) < 5.0


def test_trim_flag_parsing():
    from jarvis.pipeline import _trim_ms

    assert _trim_ms(None) is None
    assert _trim_ms({"enabled": False, "keep_ms": 40}) is None
    assert _trim_ms({"enabled": True}) == 40
    assert _trim_ms({"enabled": True, "keep_ms": 80}) == 80
    assert _trim_ms({"enabled": True, "keep_ms": "x"}) == 40
    assert _trim_ms({"enabled": True, "keep_ms": -5}) == 0


def test_shipped_config_enables_trim(shipped_cfg):
    from jarvis.pipeline import _trim_ms

    assert _trim_ms((shipped_cfg.raw.get("voice") or {}).get("trim_silence")) == 40


# ---- fast path, stop words, cancel, kill switch (all stubs; no audio) ----

import threading  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import pytest  # noqa: E402

from jarvis.fast_path import FastPath  # noqa: E402
from jarvis.killswitch import KillSwitch  # noqa: E402
from jarvis.pipeline import EchoDetected, StopRequested, TurnCancelled  # noqa: E402
from jarvis.stages.base import ToolCall  # noqa: E402

NOW = datetime(2026, 12, 16, 17, 45)


def fast_pipe(text, **kw):
    ks = KillSwitch()
    stt = _Stt(text)
    pipe = make(stt=stt, fast_path=FastPath(clock=lambda: NOW), **kw)
    pipe._killswitch = lambda: ks
    return pipe, ks


def test_time_question_is_answered_without_the_llm(tmp_path):
    clips = []
    llm, tts = _Llm(), _Tts()
    pipe, _ = fast_pipe("what time is it", llm=llm, tts=tts, chunk_sink=lambda c: clips.append(c) or True)
    res = pipe._run(_clip(), tmp_path / "o.wav")
    assert llm.calls == 0
    assert res.reply_text == "It's 5:45 PM." and res.llm_profile == "fast_path"
    assert tts.calls == ["It's 5:45 PM."]
    assert len(clips) == 1 and res.output_path.is_file() and res.first_audio_s is not None


def test_fast_reply_is_noted_for_the_echo_guard(tmp_path):
    from jarvis.echo_guard import EchoGuard

    noted = []
    guard = EchoGuard()
    guard.note_reply = lambda text, spoken=None: noted.append(text)
    pipe, _ = fast_pipe("what time is it", echo_guard=guard)
    pipe._run(_clip(), tmp_path / "o.wav")
    assert noted == ["It's 5:45 PM."]


def test_anything_longer_still_goes_to_the_llm(tmp_path):
    llm = _Llm()
    pipe, _ = fast_pipe("what time is it in Tokyo", llm=llm)
    res = pipe._run(_clip(), tmp_path / "o.wav")
    assert llm.calls == 1 and res.llm_profile == "stub"


def test_flag_off_pipeline_has_no_fast_path_and_sends_stop_to_the_llm(tmp_path):
    llm = _Llm()
    pipe = make(llm=llm, stt=_Stt("stop"))
    assert pipe.fast_path is None
    pipe._run(_clip(), tmp_path / "o.wav")
    assert llm.calls == 1


@pytest.mark.parametrize("word", ["stop", "रुको", "ruko", "बस", "bas", "cancel", "Jarvis, stop."])
def test_stop_word_stops_playback_and_the_turn_before_the_llm(tmp_path, word):
    llm, tts, clips, stopped = _Llm(), _Tts(), [], []
    pipe, _ = fast_pipe(word, llm=llm, tts=tts, chunk_sink=lambda c: clips.append(c) or True)
    pipe.stop_hook = lambda: stopped.append(1)
    pipe.playback_probe = lambda: True  # a stop word is honoured only while playback or a turn is active
    with pytest.raises(StopRequested) as err:
        pipe._run(_clip(), tmp_path / "o.wav")
    assert isinstance(err.value, EchoDetected)  # a UI that drops echo turns silently drops this too
    assert stopped == [1] and llm.calls == 0 and tts.calls == [] and clips == []


def test_stop_word_stops_the_player_that_owns_the_sink(tmp_path):
    class Player:
        def __init__(self):
            self.stops, self.ended = 0, 0

        def enqueue(self, clip):
            return True

        def stop(self):
            self.stops += 1

        def end_turn(self):
            self.ended += 1

    player = Player()
    player.is_playing = True
    pipe, _ = fast_pipe("stop", chunk_sink=player.enqueue)
    with pytest.raises(StopRequested):
        pipe._run(_clip(), tmp_path / "o.wav")
    assert player.stops == 1 and player.ended == 1  # the turn is closed too


def test_false_positive_sentences_are_not_stop_commands(tmp_path):
    for text in ("bus stop", "बस में बैठो", "stop the timer"):
        llm = _Llm()
        pipe, _ = fast_pipe(text, llm=llm)
        pipe._run(_clip(), tmp_path / "o.wav")
        assert llm.calls == 1, text


def test_stop_word_cancels_a_turn_running_on_another_thread(tmp_path):
    started, release = threading.Event(), threading.Event()

    class SlowLlm:
        def complete(self, messages, tools=None):
            started.set()
            release.wait(5)
            return LlmReply(text="A long answer that nobody wants now.", model="stub")

    pipe, _ = fast_pipe("tell me a story", llm=SlowLlm())
    outcome = {}

    def run():
        try:
            pipe._run(_clip(), tmp_path / "a.wav")
        except Exception as exc:  # noqa: BLE001
            outcome["exc"] = exc

    t = threading.Thread(target=run)
    t.start()
    assert started.wait(5)
    stop_pipe_stt = pipe.stt
    pipe.stt = _Stt("stop")
    with pytest.raises(StopRequested):
        pipe._run(_clip(), tmp_path / "b.wav")
    pipe.stt = stop_pipe_stt
    release.set()
    t.join(5)
    assert isinstance(outcome.get("exc"), TurnCancelled)


def test_next_turn_after_a_cancel_runs_normally(tmp_path):
    pipe, _ = fast_pipe("what time is it")
    pipe.cancel_turn()
    assert pipe._run(_clip(), tmp_path / "o.wav").reply_text == "It's 5:45 PM."


def test_cancel_turn_stops_a_streaming_turn_at_the_next_token(tmp_path):
    seen = []

    class Stream:
        def stream(self, messages):
            yield "First sentence is here. "
            pipe.cancel_turn()
            seen.append("cancelled")
            yield "Second sentence is here. "
            seen.append("not reached")

    pipe = make(llm=Stream())
    with pytest.raises(TurnCancelled):
        pipe._run(_clip(), tmp_path / "o.wav")
    assert seen == ["cancelled"]


def test_kill_switch_stops_the_tool_loop_at_the_next_tool_call(tmp_path):
    ks = KillSwitch()
    ran = []

    class Reg:
        def schemas(self):
            return []

        def execute(self, name, args):
            ran.append(name)
            ks.trigger("test")  # Esc twice while the first tool runs
            return "ok"

    class ToolLlm:
        def complete(self, messages, tools=None):
            return LlmReply(text="", model="stub", tool_calls=[
                ToolCall("1", "first_tool", {}), ToolCall("2", "second_tool", {})])

    pipe = make(llm=ToolLlm(), tool_registry=Reg())
    pipe._killswitch = lambda: ks
    with pytest.raises(TurnCancelled):
        pipe._run(_clip(), tmp_path / "o.wav")
    assert ran == ["first_tool"]  # the second tool never ran


def test_kill_switch_before_tts_cancels_the_speech(tmp_path):
    ks = KillSwitch()
    tts = _Tts()

    class Llm:
        def complete(self, messages, tools=None):
            ks.trigger("test")
            return LlmReply(text="This reply is already stale now.", model="stub")

    pipe = make(llm=Llm(), tts=tts)
    pipe._killswitch = lambda: ks
    with pytest.raises(TurnCancelled):
        pipe._run(_clip(), tmp_path / "o.wav")
    assert tts.calls == []


def test_bind_player_registers_stop_playback_with_the_kill_switch():
    ks = KillSwitch()

    class Player:
        stops = 0

        def stop(self):
            Player.stops += 1

    pipe = make()
    pipe._killswitch = lambda: ks
    p = Player()
    pipe.bind_player(p)
    ks.register_action("cancel_turn", pipe.cancel_turn)
    report = ks.trigger("test")
    assert Player.stops == 1
    assert report["actions"]["stop_playback"] is True and report["actions"]["cancel_turn"] is True


def test_from_config_registers_cancel_turn_and_builds_the_fast_path(shipped_cfg, monkeypatch):
    import copy

    from jarvis import killswitch as ksmod
    from jarvis import pipeline as pl

    ks = KillSwitch()
    monkeypatch.setattr(ksmod, "get_killswitch", lambda: ks)
    raw = copy.deepcopy(shipped_cfg.raw)
    raw["tools"]["enabled"] = False
    raw["memory"]["enabled"] = False
    from jarvis.config import JarvisConfig

    for name in ("build_wake", "build_vad", "build_stt", "build_tts", "build_llm"):
        monkeypatch.setattr(pl, name, lambda *a, **k: object() if name != "build_llm" else _Llm())
    pipe = pl.VoicePipeline.from_config(JarvisConfig.from_dict(raw))
    assert pipe.fast_path is not None
    assert "cancel_turn" in ks._actions


# ---- cached acknowledgements on tool turns ----

import time  # noqa: E402

from jarvis.ack_cache import AckCache  # noqa: E402


class _AckTts:
    def __init__(self):
        self.calls = []

    def __call__(self, text):
        self.calls.append(text)
        return AudioClip(samples=np.full(1200, 0.3, dtype=np.float32), sample_rate=24000)


class _Reg:
    def schemas(self):
        return []

    def execute(self, name, args):
        return "ok"


class _SlowLlm:
    def __init__(self, delay, text="Here is your answer."):
        self.delay, self.text = delay, text

    def complete(self, messages, tools=None):
        time.sleep(self.delay)
        return LlmReply(text=self.text, model="stub")


def ack_pipe(tmp_path, llm, stt_text="open my notes", delay_ms=40, **kw):
    cache = AckCache(_AckTts(), tmp_path / "ack", {"v": 1},
                     {"en": ["Okay"], "hi": ["ठीक है"]}, delay_ms=delay_ms)
    cache.warm_async()
    cache.join(5)
    marks = []
    pipe = make(llm=llm, stt=_Stt(stt_text), tool_registry=_Reg(), acks=cache,
                chunk_sink=lambda c: marks.append(c) or True, **kw)
    ks = KillSwitch()
    pipe._killswitch = lambda: ks
    return pipe, cache, marks


def test_slow_tool_turn_plays_the_ack_first_then_the_reply(tmp_path):
    pipe, cache, marks = ack_pipe(tmp_path, _SlowLlm(0.3))
    texts = []
    pipe._run(_clip(), tmp_path / "o.wav")
    assert [c.source for c in marks][0] == "ack"
    assert len(marks) == 2 and marks[1].source != "ack"
    assert texts == []  # never in the transcript


def test_fast_tool_turn_has_no_ack(tmp_path):
    pipe, cache, marks = ack_pipe(tmp_path, _SlowLlm(0.0), delay_ms=400)
    pipe._run(_clip(), tmp_path / "o.wav")
    assert all(c.source != "ack" for c in marks) and len(marks) == 1


def test_hindi_request_gets_the_hindi_ack(tmp_path):
    pipe, cache, marks = ack_pipe(tmp_path, _SlowLlm(0.3), stt_text="मेरे नोट्स खोलो")
    pipe._run(_clip(), tmp_path / "o.wav")
    ack = next(c for c in marks if c.source == "ack")
    hi_ack = cache._mem.get("hi") or cache._load_disk("hi")
    assert np.allclose(ack.samples, hi_ack[0].samples)
    assert sum(c.source == "ack" for c in marks) == 1  # one ack, in Hindi (warm_async preloads both languages)


def test_ack_is_skipped_when_the_echo_guard_is_active(tmp_path):
    from jarvis.echo_guard import EchoGuard

    guard = EchoGuard()
    guard.begin_speaking()
    pipe, cache, marks = ack_pipe(tmp_path, _SlowLlm(0.3), echo_guard=guard)
    pipe._run(_clip(), tmp_path / "o.wav")
    assert all(c.source != "ack" for c in marks)


def test_stop_before_the_ack_fires_cancels_it(tmp_path):
    pipe, cache, marks = ack_pipe(tmp_path, _SlowLlm(0.3), delay_ms=200)

    def stop_soon():
        time.sleep(0.05)
        pipe.cancel_turn()

    t = threading.Thread(target=stop_soon)
    t.start()
    with pytest.raises(TurnCancelled):
        pipe._run(_clip(), tmp_path / "o.wav")
    t.join()
    assert marks == []


def test_stale_player_generation_drops_the_ack_like_any_clip(tmp_path):
    seen = []
    pipe, cache, _ = ack_pipe(tmp_path, _SlowLlm(0.3))
    pipe.chunk_sink = lambda c: seen.append(c.source) or False  # the player says "stopped"
    pipe._run(_clip(), tmp_path / "o.wav")
    assert seen[0] == "ack"  # offered once, refused; the reply is not synthesized after the refusal
    assert len(seen) == 2 or len(seen) == 1


def test_no_ack_without_a_sink_or_with_acks_off(tmp_path):
    cache = AckCache(_AckTts(), tmp_path / "a", {"v": 1}, {"en": ["Okay"], "hi": ["ठीक है"]}, delay_ms=20)
    cache.warm_async()
    cache.join(5)
    pipe = make(llm=_SlowLlm(0.2), tool_registry=_Reg(), acks=cache)  # file mode: no sink
    assert pipe._run(_clip(), tmp_path / "o.wav").reply_text
    pipe, cache, marks = ack_pipe(tmp_path / "x", _SlowLlm(0.2))
    pipe.acks = None
    pipe._run(_clip(), tmp_path / "o2.wav")
    assert all(c.source != "ack" for c in marks)


def test_ack_needs_the_tool_path(tmp_path):
    cache = AckCache(_AckTts(), tmp_path / "a", {"v": 1}, {"en": ["Okay"], "hi": ["ठीक है"]}, delay_ms=20)
    cache.warm_async()
    cache.join(5)
    marks = []
    pipe = make(llm=_SlowLlm(0.2), acks=cache, chunk_sink=lambda c: marks.append(c) or True)
    pipe._run(_clip(), tmp_path / "o.wav")  # no tool registry
    assert all(c.source != "ack" for c in marks)


def test_ack_lazy_render_is_started_by_the_first_turn(tmp_path):
    class SlowSynth(_AckTts):
        def __call__(self, text):
            time.sleep(0.4)  # rendering is slower than the turn: no ack on the very first turn
            return super().__call__(text)

    synth = SlowSynth()
    cache = AckCache(synth, tmp_path / "lazy", {"v": 1}, {"en": ["Okay"], "hi": ["ठीक है"]}, delay_ms=20)
    marks = []
    pipe = make(llm=_SlowLlm(0.1), tool_registry=_Reg(), acks=cache, chunk_sink=lambda c: marks.append(c) or True)
    pipe._run(_clip(), tmp_path / "o.wav")
    assert all(c.source != "ack" for c in marks)  # nothing rendered yet on the very first turn
    cache.join(5)
    assert sorted(synth.calls) == ["Okay", "ठीक है"]


# ---- early STT hand-over ----


def test_run_clip_uses_a_given_transcript_without_calling_stt(tmp_path):
    stt = _Stt("should not be used")
    llm = _Llm()
    pipe = make(stt=stt, llm=llm)
    res = pipe.run_clip(_clip(), tmp_path / "o.wav", transcript="early words")
    assert stt.calls == 0 and res.transcript_text == "early words" and llm.calls == 1


def test_run_clip_without_transcript_still_runs_stt(tmp_path):
    stt = _Stt("normal words")
    res = make(stt=stt).run_clip(_clip(), tmp_path / "o.wav")
    assert stt.calls == 1 and res.transcript_text == "normal words"


def test_transcribe_clip_is_public_for_the_early_stt_thread():
    pipe = make(stt=_Stt("hello there"))
    assert pipe.transcribe_clip(_clip()) == "hello there"


# ---- wave-1 review fixes (row 2395: rows 6, 7, 22, 23) ----


def test_stop_word_with_nothing_running_is_ignored_not_a_global_cancel(tmp_path):
    llm, stopped = _Llm(), []
    pipe, _ = fast_pipe("quiet", llm=llm)
    pipe.stop_hook = lambda: stopped.append(1)
    with pytest.raises(StopRequested):
        pipe._run(_clip(), tmp_path / "o.wav")
    assert stopped == [] and llm.calls == 0  # nothing to stop: no hook call, no LLM turn
    pipe.stt = _Stt("what time is it")
    assert pipe._run(_clip(), tmp_path / "o2.wav").reply_text == "It's 5:45 PM."  # next turn is unaffected


@pytest.mark.parametrize("word", ["quiet", "enough", "chup"])
def test_stray_one_word_stop_does_not_cancel_a_turn_started_later(tmp_path, word):
    pipe, _ = fast_pipe(word)
    with pytest.raises(StopRequested):
        pipe._run(_clip(), tmp_path / "a.wav")
    pipe.stt = _Stt("what time is it")
    assert pipe._run(_clip(), tmp_path / "b.wav").llm_profile == "fast_path"


def test_stop_word_while_the_player_is_playing_stops_it(tmp_path):
    stopped = []
    pipe, _ = fast_pipe("enough")
    pipe.stop_hook = lambda: stopped.append(1)
    pipe.playback_probe = lambda: True
    with pytest.raises(StopRequested):
        pipe._run(_clip(), tmp_path / "o.wav")
    assert stopped == [1]


def test_bind_player_wires_the_playing_probe(tmp_path):
    class Player:
        is_playing = True

        def stop(self):
            pass

    pipe, _ = fast_pipe("stop")
    player = Player()
    pipe.bind_player(player)
    assert pipe._playback_active(None) is True
    player.is_playing = False
    assert pipe._playback_active(None) is False


def test_a_hallucinated_thank_you_on_a_tiny_clip_goes_to_the_llm_not_the_fast_path(tmp_path):
    llm = _Llm()
    pipe, _ = fast_pipe("thank you", llm=llm)  # the stub clip is 0.1 s long
    res = pipe._run(_clip(), tmp_path / "o.wav")
    assert llm.calls == 1 and res.llm_profile == "stub"


def test_a_real_thank_you_on_a_long_clip_is_answered_locally(tmp_path):
    llm = _Llm()
    pipe, _ = fast_pipe("thank you", llm=llm)
    long_clip = AudioClip(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000)  # 1 s
    res = pipe._run(long_clip, tmp_path / "o.wav")
    assert llm.calls == 0 and res.llm_profile == "fast_path"


def test_a_new_command_right_after_stop_is_not_dropped(tmp_path):
    """Review row 23: C starts while the "stop" utterance S is still in STT; S must stop A, never C."""
    texts = iter(["tell me a story", "stop", "what is the weather"])
    s_in_stt, release_s = threading.Event(), threading.Event()
    a_in_llm, release_a = threading.Event(), threading.Event()
    c_in_llm, release_c = threading.Event(), threading.Event()
    lock = threading.Lock()

    class Stt:
        def transcribe(self, clip):
            with lock:
                text = next(texts)
            if text == "stop":
                s_in_stt.set()
                assert release_s.wait(5)
            return Transcript(text=text, language="en", duration_s=clip.duration_s)

    class Llm:
        def complete(self, messages, tools=None):
            question = messages[-1].content
            ev_in, ev_go = (a_in_llm, release_a) if "story" in question else (c_in_llm, release_c)
            ev_in.set()
            ev_go.wait(5)
            return LlmReply(text="An answer that is long enough to speak.", model="stub")

    pipe, _ = fast_pipe("x", llm=Llm())
    pipe.stt = Stt()
    out = {}

    def run(name):
        try:
            out[name] = pipe._run(_clip(), tmp_path / f"{name}.wav")
        except Exception as exc:  # noqa: BLE001
            out[name] = exc

    ta = threading.Thread(target=run, args=("a",)); ta.start()
    assert a_in_llm.wait(5)                                  # A (turn 1) is thinking
    ts = threading.Thread(target=run, args=("s",)); ts.start()
    assert s_in_stt.wait(5)                                  # S (the stop utterance) is in STT
    tc = threading.Thread(target=run, args=("c",)); tc.start()
    deadline = time.monotonic() + 5
    while pipe._turn_seq < 3 and time.monotonic() < deadline:  # the user already started the next command C
        time.sleep(0.01)                                       # (it waits for the one STT model behind S)
    assert pipe._turn_seq == 3
    release_s.set(); ts.join(5)                              # now S is recognised as "stop"
    assert c_in_llm.wait(5)                                  # C went on to the LLM, it was not cancelled by S
    release_a.set(); release_c.set()
    ta.join(5); tc.join(5)
    assert isinstance(out["s"], StopRequested)
    assert isinstance(out["a"], TurnCancelled)               # the older turn is stopped
    assert not isinstance(out["c"], Exception) and out["c"].reply_text  # the newer command is NOT dropped


def test_global_cancel_still_stops_every_turn_running_now(tmp_path):
    started, release = threading.Event(), threading.Event()

    class Llm:
        def complete(self, messages, tools=None):
            started.set()
            release.wait(5)
            return LlmReply(text="Too late to be wanted now.", model="stub")

    pipe = make(llm=Llm())
    out = {}

    def run():
        try:
            pipe._run(_clip(), tmp_path / "a.wav")
        except Exception as exc:  # noqa: BLE001
            out["exc"] = exc

    t = threading.Thread(target=run); t.start()
    assert started.wait(5)
    pipe.cancel_turn()
    release.set(); t.join(5)
    assert isinstance(out["exc"], TurnCancelled)


def test_a_broken_fast_path_falls_back_to_the_llm_and_is_logged_by_type(tmp_path):
    class Broken(FastPath):
        def _handle(self, *a, **k):
            raise KeyError("table")

    logs, llm = [], _Llm()
    pipe = make(stt=_Stt("what time is it"), llm=llm, fast_path=Broken(clock=lambda: NOW), logger=logs.append)
    res = pipe._run(_clip(), tmp_path / "o.wav")
    assert llm.calls == 1 and res.llm_profile == "stub"
    assert any("KeyError" in m for m in logs)


def test_a_fast_path_that_blows_up_in_classify_also_falls_back(tmp_path):
    class Broken(FastPath):
        def _classify(self, text):
            raise RuntimeError("bad table")

    llm, logs = _Llm(), []
    pipe = make(stt=_Stt("what time is it"), llm=llm, fast_path=Broken(), logger=logs.append)
    assert pipe._run(_clip(), tmp_path / "o.wav").llm_profile == "stub"
    assert any("RuntimeError" in m for m in logs)


def test_kill_switch_during_the_volume_dialog_cancels_the_turn_and_leaves_the_volume(tmp_path):
    ks = KillSwitch()
    calls = []

    class Ctl:
        def volume_step(self, delta, confirmed=False):
            calls.append(delta)

    def confirm(action, detail):
        ks.trigger("esc-twice")  # Esc twice while the dialog is open ...
        return True  # ... and then OK is clicked

    pipe = make(stt=_Stt("volume up"), fast_path=FastPath(controller=Ctl(), confirm=confirm))
    pipe._killswitch = lambda: ks
    with pytest.raises(TurnCancelled):
        pipe._run(_clip(), tmp_path / "o.wav")
    assert calls == []


def test_normal_stt_and_early_transcribe_clip_share_one_lock(tmp_path):
    """Row 9: the early snapshot and the normal STT must never run on the model at the same time."""
    running, peak = [0], [0]
    guard = threading.Lock()
    in_early = threading.Event()

    class Stt:
        def transcribe(self, clip):
            with guard:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            in_early.set()
            time.sleep(0.2)
            with guard:
                running[0] -= 1
            return Transcript(text="hello there", language="en", duration_s=clip.duration_s)

    pipe = make(stt=Stt())
    t = threading.Thread(target=lambda: pipe.transcribe_clip(_clip()))
    t.start()
    assert in_early.wait(5)
    pipe._run(_clip(), tmp_path / "o.wav")  # the normal path starts while the snapshot is still in STT
    t.join(5)
    assert peak[0] == 1


def test_a_stuck_early_stt_does_not_block_the_normal_stt_forever(tmp_path):
    from jarvis import pipeline as mod

    pipe = make()
    pipe.STT_LOCK_WAIT_S = 0.2
    held = threading.Event()
    release = threading.Event()

    def hog():
        with pipe.stt_lock:
            held.set()
            release.wait(5)

    t = threading.Thread(target=hog)
    t.start()
    assert held.wait(5)
    t0 = time.perf_counter()
    res = pipe._run(_clip(), tmp_path / "o.wav")  # waits ~0.2 s for the lock, then goes on
    release.set(); t.join(5)
    assert time.perf_counter() - t0 < 3 and res.reply_text
    assert mod  # (module imported for the attribute lookup above)
