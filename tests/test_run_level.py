"""Lane V2 (row 2372): run-level code-mix synthesis (Devanagari run vs Latin run, own voice each)."""

import numpy as np
import pytest

from jarvis.lang_route import RouteConfig, plan_utterance, split_runs
from jarvis.stages.tts import KokoroTts, crossfade

CFG = {"model_repo": "hexgrad/Kokoro-82M", "voice": "af_heart", "lang_code": "a",
       "speed": 1.0, "sample_rate": 24000}


def test_split_runs_devanagari_and_latin():
    runs = split_runs("आप का password बदल दें।")
    assert [(s, t) for s, t in runs] == [
        ("devanagari", "आप का"), ("latin", "password"), ("devanagari", "बदल दें।")]


def test_split_runs_punctuation_and_digits_attach_to_the_neighbour():
    runs = split_runs("meeting, कल 5 बजे है।")
    assert runs[0] == ("latin", "meeting,")
    assert runs[1][0] == "devanagari" and "5" in runs[1][1] and runs[1][1].endswith("है।")
    # leading neutrals join the first run, nothing is lost
    assert split_runs("... hello")[0] == ("latin", "... hello")
    assert "".join(t.replace(" ", "") for _s, t in split_runs("आज, the email 3।")) == "आज,theemail3।"


def test_split_runs_single_script_is_one_run_and_empty_is_none():
    assert split_runs("बस हिंदी") == [("devanagari", "बस हिंदी")]
    assert split_runs("only english, 123.") == [("latin", "only english, 123.")]
    assert split_runs("  ... ") == []
    assert split_runs("") == []


def test_danda_and_devanagari_digits_are_neutral():
    # a danda after a Latin word must not start a Hindi run
    assert split_runs("hello।") == [("latin", "hello।")]


def test_plan_run_level_splits_a_mixed_sentence_per_voice():
    cfg = RouteConfig(run_level=True)
    plan = plan_utterance("आप का password बदल दें।", cfg)
    assert [(r.voice, r.text) for r in plan] == [
        ("hf_alpha", "आप का"), ("af_heart", "password"), ("hf_alpha", "बदल दें।")]
    assert [r.joined for r in plan] == [False, True, True]


def test_plan_run_level_off_keeps_sentence_level():
    plan = plan_utterance("आप का password बदल दें।", RouteConfig(run_level=False))
    assert len(plan) == 1 and plan[0].voice == "hf_alpha"


def test_plan_run_level_romanized_hindi_loanwords_go_to_english_voice():
    plan = plan_utterance("Aaj ki meeting kal ke liye reschedule kar do.", RouteConfig(run_level=True))
    voices = [r.voice for r in plan]
    assert "af_heart" in voices and "hf_alpha" in voices
    assert any(r.text.startswith("meeting") for r in plan if r.voice == "af_heart")


def test_plan_run_level_pure_english_and_pure_hindi_unchanged():
    cfg = RouteConfig(run_level=True)
    en = plan_utterance("The weather is nice today.", cfg)
    assert len(en) == 1 and en[0].voice == "af_heart" and not en[0].joined
    hi = plan_utterance("आज मौसम बहुत अच्छा है।", cfg)
    assert len(hi) == 1 and hi[0].voice == "hf_alpha"


def test_plan_run_level_numbers_inside_hindi_stay_in_the_hindi_run():
    plan = plan_utterance("मीटिंग 10:30 बजे है।", RouteConfig(run_level=True))
    assert len(plan) == 1 and plan[0].voice == "hf_alpha"


def test_crossfade_equal_power_no_click_and_length():
    a = np.full(2400, 0.3, dtype=np.float32)
    b = np.full(2400, 0.3, dtype=np.float32)
    out = crossfade(a, b, 720)
    assert len(out) == len(a) + len(b) - 720
    # equal power: constant signals of equal level never dip below ~0.3 nor exceed 0.3*sqrt(2)
    assert out.min() >= 0.3 - 1e-5 and out.max() <= 0.3 * 1.4143
    assert np.abs(np.diff(out)).max() < 0.01  # no step at the join


def test_crossfade_handles_short_pieces_and_zero():
    a, b = np.ones(10, np.float32), np.ones(5, np.float32)
    assert len(crossfade(a, b, 0)) == 15
    assert len(crossfade(a, b, 720)) == 10  # fade clamps to the shorter piece (5): 10 + 5 - 5
    assert len(crossfade(np.zeros(0, np.float32), b, 100)) == 5


class _Fake:
    def __init__(self, level, fail=False):
        self.level, self.fail, self.calls = level, fail, []

    def __call__(self, text, voice=None, speed=None):
        self.calls.append({"text": text, "voice": voice})
        if self.fail:
            raise RuntimeError("missing")
        yield "g", "p", np.full(4800, self.level, dtype=np.float32)  # 0.2 s


def make(run_level=True, **extra):
    cfg = dict(CFG, routing={"enabled": True, "hindi_voice": "hf_alpha", "gap_ms": 50,
                             "run_level": run_level, "crossfade_ms": 30, **extra})
    tts = KokoroTts(cfg)
    en, hi = _Fake(0.2), _Fake(0.4)
    tts._pipeline, tts._extra_pipelines = en, {"h": hi}
    return tts, en, hi


def test_run_level_calls_each_voice_for_its_run_and_crossfades():
    tts, en, hi = make()
    clip = tts.synthesize("आप का password बदल दें।")
    assert [c["text"] for c in en.calls] == ["password"]
    assert [c["text"] for c in hi.calls] == ["आप का", "बदल दें।"]
    assert all(c["voice"] == "hf_alpha" for c in hi.calls) and en.calls[0]["voice"] == "af_heart"
    xf = int(24000 * 0.030)
    assert len(clip.samples) == 3 * 4800 - 2 * xf  # two joins, no gap
    assert np.isfinite(clip.samples).all() and np.abs(clip.samples).max() < 0.6


def test_run_level_off_is_the_sentence_level_path():
    tts, en, hi = make(run_level=False)
    tts.synthesize("आप का password बदल दें।")
    assert en.calls == [] and len(hi.calls) == 1


def test_run_level_hindi_voice_failure_falls_back_to_english_voice():
    tts, en, hi = make()
    tts._extra_pipelines = {"h": _Fake(0.4, fail=True)}
    with pytest.warns(RuntimeWarning):
        clip = tts.synthesize("आप का password बदल दें।")
    assert len(en.calls) == 3 and len(clip.samples) > 0


def test_spoken_text_is_the_normalised_mixed_script_text():
    tts, _en, _hi = make()
    assert tts.spoken_text("मीटिंग 10:30 बजे है, password मत बताना।").startswith("मीटिंग दस बजकर तीस")
    plain = KokoroTts(dict(CFG))
    assert plain.spoken_text("hello there") == "hello there"


def test_trim_silence_keeps_a_little_quiet_and_never_empties():
    from jarvis.stages.tts import trim_silence

    x = np.concatenate([np.zeros(1000), np.full(500, 0.3), np.zeros(1000)]).astype(np.float32)
    assert len(trim_silence(x, 100, end=True)) == 1000 + 500 + 100
    assert len(trim_silence(x, 100, end=False)) == 100 + 500 + 1000
    z = np.zeros(50, np.float32)
    assert len(trim_silence(z, 10, end=True)) == 50
