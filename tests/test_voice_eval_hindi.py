"""Lane V: the eval script's pure scoring/fixture helpers (no models, no audio)."""

import importlib.util
import re
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "voice_eval_hindi.py"
spec = importlib.util.spec_from_file_location("voice_eval_hindi", SCRIPT)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

PROMPTS = Path(__file__).resolve().parent.parent / "docs" / "research" / "hindi-prompts.md"


def test_cer_wer_basics():
    assert ev.cer("hello world", "hello world") == 0.0
    assert ev.cer("abcd", "abxd") == pytest.approx(0.25)
    assert ev.wer("one two three", "one three") == pytest.approx(1 / 3)


def test_scoring_ignores_punctuation_case_nukta_and_expands_digits():
    assert ev.cer("Hello, World!", "hello world") == 0.0
    assert ev.cer("ज़रूरी है।", "जरूरी है") == 0.0
    # text_norm (row 2384) absorbs a trailing "बजे" into "दस बजकर तीस मिनट" (no doubled baje),
    # so the spoken form of "10:30 बजे" has no second "बजे": the ASR hears exactly that.
    assert ev.cer("मीटिंग 10:30 बजे", "मीटिंग दस बजकर तीस मिनट") == 0.0
    assert ev.cer("मीटिंग 10:30", "मीटिंग दस बजकर तीस मिनट") == 0.0


def test_best_over_refs_takes_the_closest_reference():
    r = ev.best_over_refs(["aaaa", "bbbb"], "bbbb")
    assert r["cer"] == 0.0


def test_fixture_set_shape():
    fx = ev.load_fixtures()
    assert len(fx) == 57
    assert {s["cat"] for s in fx} == set(ev.CATS)
    assert len({s["id"] for s in fx}) == 57
    assert len([s for s in fx if s["cat"] in ev.BASE_CATS]) == 40
    loan = [s for s in fx if s["cat"] == "loanword"]
    assert len(loan) >= 15
    # every loanword sentence is Devanagari Hindi with at least one Latin word, and has a Devanagari-spelt ref
    for s in loan:
        assert any("ऀ" <= c <= "ॿ" for c in s["text"]) and any("a" <= c.lower() <= "z" for c in s["text"])
        assert len(s["refs"]) >= 2 and s["stt"] is False
    items = ev.tts_items(fx)
    assert len(items) == 65 and sum(i["variant"] == "B" for i in items) == 8
    assert all(i["refs"] for i in items)
    assert 18 <= len(ev.stt_items(fx)) <= 30


def test_routing_report_beats_baseline_on_the_fixture_set():
    rep = ev.routing_report(ev.load_fixtures())["rows"]
    routed = sum(r["correct_routed"] for r in rep)
    baseline = sum(r["correct_baseline"] for r in rep)
    assert routed > baseline
    # Every Devanagari-containing sentence must reach the Hindi voice.
    for r in rep:
        if any("ऀ" <= ch <= "ॿ" for ch in r["spoken"]):
            assert "hf_alpha" in r["voices"], r


def test_recording_prompts_file_has_20_mixed_hindi_english_sentences():
    text = PROMPTS.read_text(encoding="utf-8")
    rows = re.findall(r"(?m)^\|\s*(\d{1,2})\s*\|\s*(.+?)\s*\|", text)
    assert [int(n) for n, _ in rows] == list(range(1, 21))
    prompts = [p for _, p in rows]
    assert len(set(prompts)) == 20
    for p in prompts:
        assert re.search(r"[\u0900-\u097F]", p), p  # Devanagari Hindi
        assert re.search(r"[A-Za-z]", p), p  # English words in the same sentence
    assert "tests/fixtures/hindi/" in text  # P2-04 reads them from here
