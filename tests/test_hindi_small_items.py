"""P1-15 (J-32, J-37): Hindi small items with no audio.

J-37: English loanwords inside Hindi sentences are respelled in Devanagari from
a map in config (never code). The map rides the existing
``tts.kokoro.routing.hindi_overrides`` path, so a pure English sentence keeps its
words and a Hindi/mixed sentence hands the Hindi G2P Devanagari.

J-32: a known STT mis-transcription of a stop word (``Bus.`` for ``bas``) counts
as a stop only while a turn or playback is active; it is never a general alias.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from jarvis.config import JarvisConfig
from jarvis.fast_path import FastPath
from jarvis.lang_route import RouteConfig, plan_utterance, route_sentence
from jarvis.stages.tts import KokoroTts
from jarvis.text_norm import apply_hindi_overrides

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config" / "jarvis.yaml"
FIXTURES = REPO / "tests" / "fixtures" / "voice_eval_hindi.json"
LATIN = re.compile(r"[A-Za-z]+")
DEVANAGARI = re.compile(r"[ऀ-ॿ]")


@pytest.fixture(autouse=True)
def _temp_home(tmp_path, monkeypatch):
    """Never read the real ~/.jarvis from these tests."""
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.fixture()
def shipped() -> JarvisConfig:
    return JarvisConfig.load(CONFIG, user_config=False)


def _loanword_sentences() -> list[dict]:
    data = json.loads(FIXTURES.read_text(encoding="utf-8"))
    return [s for s in data["sentences"] if s["cat"] == "loanword"]


def _map(shipped: JarvisConfig) -> dict:
    raw = shipped.raw["tts"]["kokoro"]["routing"]["hindi_overrides"]
    assert isinstance(raw, list)  # shipped shape: a list of written=respelling pairs
    return dict(item.split("=", 1) for item in raw)


@pytest.fixture()
def routing(shipped) -> RouteConfig:
    tts = KokoroTts(copy.deepcopy(shipped.raw["tts"]["kokoro"]))
    assert tts.routing is not None
    return tts.routing


# ---- J-37: the loanword map lives in config ---------------------------------


def test_shipped_config_carries_a_loanword_map(shipped):
    table = _map(shipped)
    assert isinstance(table, dict) and table
    for word in ("password", "calendar", "reminder", "settings", "meeting"):
        assert isinstance(table.get(word), str) and table[word].strip(), word
        # the target is Devanagari: no Latin letters may survive
        assert not any(ch.isascii() and ch.isalpha() for ch in table[word]), word


def test_map_covers_every_loanword_in_the_eval_set(shipped):
    measured = {w.lower() for s in _loanword_sentences() for w in LATIN.findall(s["text"])}
    mapped = {k.lower() for k in _map(shipped)}
    assert measured - mapped == set()


def test_config_map_reaches_the_routing_stage(shipped, routing):
    assert routing.hindi_overrides == _map(shipped)


def test_the_map_survives_the_api_config_redactor(shipped):
    """The shipped shape must not look like a credential to the line-based redactor."""
    import yaml

    dumped = yaml.safe_dump(shipped.raw, allow_unicode=True)
    assert "password:" not in dumped
    assert "password=पासवर्ड" in dumped


def test_hindi_overrides_accepts_a_list_or_a_mapping():
    base = {"model_repo": "hexgrad/Kokoro-82M", "voice": "af_heart", "lang_code": "a",
            "speed": 1.0, "sample_rate": 24000}
    listed = KokoroTts({**base, "routing": {
        "enabled": True, "hindi_voice": "hf_alpha",
        "hindi_overrides": ["password=पासवर्ड", "bad", 3, "x="]}})
    assert listed.routing is not None
    assert listed.routing.hindi_overrides == {"password": "पासवर्ड"}
    mapped = KokoroTts({**base, "routing": {
        "enabled": True, "hindi_voice": "hf_alpha", "hindi_overrides": {"Jarvis": "जार्विस"}}})
    assert mapped.routing is not None
    assert mapped.routing.hindi_overrides == {"Jarvis": "जार्विस"}


@pytest.mark.parametrize("sentence", _loanword_sentences(), ids=lambda s: s["id"])
def test_every_eval_loanword_is_spoken_in_devanagari(routing, sentence):
    spoken = " ".join(route.text for route in plan_utterance(sentence["text"], routing))
    assert not LATIN.search(spoken), spoken
    devanagari_ref = next(r for r in sentence["refs"] if not LATIN.search(r))
    assert spoken == devanagari_ref


def test_a_pure_english_sentence_keeps_its_loanwords(routing):
    route = route_sentence("Open settings and change your password.", routing)
    assert (route.lang, route.text) == ("en", "Open settings and change your password.")


def test_map_matches_whole_words_and_ignores_latin_case():
    table = {"password": "पासवर्ड", "on": "ऑन"}
    assert apply_hindi_overrides("Password और PASSWORD", table) == "पासवर्ड और पासवर्ड"
    assert apply_hindi_overrides("passwords और settingsx", table) == "passwords और settingsx"
    # Devanagari word boundaries still hold
    assert apply_hindi_overrides("पासवर्डों", table) == "पासवर्डों"


def test_junk_entries_in_the_map_are_ignored(routing):
    junk = copy.deepcopy(dict(routing.hindi_overrides))
    junk.update({"password": "   ", "x": None, 3: "तीन", "ok": "ठीक"})
    cfg = RouteConfig(hindi_voice="hf_alpha", hindi_overrides=junk)
    assert "password" in route_sentence("आपका password ठीक है", cfg).text
    assert route_sentence("यह text ठीक है", cfg).text  # never raises
    assert apply_hindi_overrides("text", {"x": "   "}) == "text"


# ---- J-32: misheard stop words only while a turn or playback is active ------


def test_bus_is_not_a_stop_word_without_a_mishearing_map():
    fast = FastPath(names=())
    assert not fast.is_stop("Bus.")
    assert not fast.is_stop("Bus.", active=True)


def test_a_configured_mishearing_stops_only_while_active():
    fast = FastPath(names=(), stop_mishearing={"bus": "bas"})
    assert not fast.is_stop("Bus.")
    assert not fast.is_stop("Bus.", active=False)
    assert fast.is_stop("Bus.", active=True)
    assert fast.is_stop("BUS!", active=True)  # canon drops case and punctuation


def test_a_mishearing_never_matches_a_longer_utterance():
    fast = FastPath(names=(), stop_mishearing={"bus": "bas"})
    assert not fast.is_stop("bus stop", active=True)
    assert not fast.is_stop("बस में बैठो", active=True)


def test_mishearing_map_comes_from_config_and_ignores_junk():
    fast = FastPath.from_config({
        "fast_path": {
            "enabled": True,
            "stop_mishearing": {"bus": "bas", "": "bas", "x": 5, 3: "bas", "y": "stop the timer"},
        }
    })
    assert fast is not None
    assert fast.stop_mishearing == {"bus": "bas", "y": "stop the timer"}
    assert fast.is_stop("Bus.", active=True)
    assert not fast.is_stop("x", active=True)  # a non-string value never maps
    # the mapped phrase must itself be a stop phrase: "stop the timer" is not one
    assert not fast.is_stop("y", active=True)


def test_stop_mishearing_can_be_switched_off_by_config():
    fast = FastPath.from_config({"fast_path": {"enabled": True, "stop_mishearing": {"bus": "bas"}}})
    fast.stop_words = False
    assert not fast.is_stop("Bus.", active=True)


def test_pipeline_ignores_bus_unless_playback_is_active(tmp_path):
    """The pipeline passes "is something playing or running" into the check (J-32)."""
    from jarvis.pipeline import StopRequested
    from tests.test_pipeline_w1 import NOW, _Llm, _clip, fast_pipe

    # Nothing playing: "Bus." is just a bus and reaches the LLM.
    llm = _Llm()
    pipe, _ = fast_pipe("Bus.", llm=llm)
    pipe.fast_path = FastPath(stop_mishearing={"bus": "bas"}, clock=lambda: NOW)
    pipe._run(_clip(), tmp_path / "idle.wav")
    assert llm.calls == 1

    # Playback active: the same transcript stops it.
    llm = _Llm()
    pipe, _ = fast_pipe("Bus.", llm=llm)
    pipe.fast_path = FastPath(stop_mishearing={"bus": "bas"}, clock=lambda: NOW)
    pipe.playback_probe = lambda: True
    with pytest.raises(StopRequested):
        pipe._run(_clip(), tmp_path / "playing.wav")
    assert llm.calls == 0
