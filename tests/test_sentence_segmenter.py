"""Sentence segmenter: incremental, abbreviation-safe, flushes the tail."""

from jarvis.sentence_segmenter import SentenceSegmenter, split_sentences


def test_splits_simple_sentences():
    assert split_sentences("Hello there. How are you? Fine!") == [
        "Hello there.",
        "How are you?",
        "Fine!",
    ]


def test_does_not_split_decimals_or_abbreviations():
    text = "Dr. Smith paid 3.14 dollars, e.g. in cash. Done."
    assert split_sentences(text) == ["Dr. Smith paid 3.14 dollars, e.g. in cash.", "Done."]


def test_does_not_split_initials_or_urls():
    assert split_sentences("Ask J. K. Rowling at example.com now.") == [
        "Ask J. K. Rowling at example.com now."
    ]


def test_tail_without_punctuation_is_flushed():
    seg = SentenceSegmenter()
    out = seg.feed("First one. Second has no end")
    assert out == ["First one."]
    assert seg.flush() == ["Second has no end"]
    assert seg.flush() == []


def test_incremental_feed_matches_one_shot():
    text = "Alpha is first. Beta comes next! Gamma ends it."
    seg = SentenceSegmenter(min_chars=0)
    got = []
    for ch in text:  # worst case: one character at a time
        got.extend(seg.feed(ch))
    got.extend(seg.flush())
    assert got == split_sentences(text, min_chars=0)


def test_boundary_waits_for_whitespace():
    seg = SentenceSegmenter()
    # "3." could still become "3.14": do not emit until whitespace follows
    assert seg.feed("It costs 3.") == []
    assert seg.feed("14 dollars. ") == ["It costs 3.14 dollars."]


def test_short_fragments_merge_after_first_chunk():
    seg = SentenceSegmenter(min_chars=12, min_first_chars=0)
    out = seg.feed("Sure. Ok. This one is long enough to stand alone. ")
    assert out[0] == "Sure."  # first chunk goes out fast
    assert out[1].startswith("Ok. This one")


def test_newline_is_a_boundary():
    assert split_sentences("- item one\n- item two\n", min_chars=0) == [
        "- item one",
        "- item two",
    ]


def test_long_sentence_splits_on_clause():
    clause = "word " * 30
    text = f"{clause.strip()}, then {clause.strip()}."
    parts = split_sentences(text, max_chars=120)
    assert len(parts) >= 2
    assert all(len(p) <= 200 for p in parts)
    assert " ".join(parts).replace(" ,", ",") .count("word") == 60


# ---- Lane E hardening (row 2357) ----

def test_n7_devanagari_danda_splits_so_first_sound_is_early():
    text = "आज मौसम बहुत अच्छा है। कल बारिश होगी॥ ठीक है?"
    assert split_sentences(text) == ["आज मौसम बहुत अच्छा है।", "कल बारिश होगी॥", "ठीक है?"]
    seg = SentenceSegmenter(min_chars=1)
    assert seg.feed("आज मौसम बहुत अच्छा है। कल") == ["आज मौसम बहुत अच्छा है।"]


def test_n16_text_without_space_or_clause_is_hard_cut_at_max_chars():
    url = "https://example.com/" + "a" * 700
    parts = split_sentences(url, max_chars=100)
    assert all(len(p) <= 100 for p in parts) and "".join(parts) == url
    hindi = "नमस्ते" * 80  # no spaces, no terminators
    seg = SentenceSegmenter(max_chars=50)
    out = seg.feed(hindi) + seg.flush()
    assert all(len(p) <= 50 for p in out) and "".join(out) == hindi


def test_n16_hard_cut_does_not_split_a_combining_mark_from_its_letter():
    import unicodedata

    text = "कि" * 100
    seg = SentenceSegmenter(max_chars=51)
    out = seg.feed(text) + seg.flush()
    assert "".join(out) == text
    assert all(not unicodedata.category(p[0]).startswith("M") for p in out)


def test_new04_am_pm_do_not_split_mid_sentence():
    assert split_sentences("Dr. Smith met Mr. Rao at 5 p.m. today. Then left at 9 a.m. sharp.") == [
        "Dr. Smith met Mr. Rao at 5 p.m. today.",
        "Then left at 9 a.m. sharp.",
    ]


def test_rupee_and_devanagari_abbreviations_do_not_split():
    # Lane V: "Rs. 500" and "डॉ. शर्मा" are not sentence ends; the danda still is.
    assert split_sentences("It costs Rs. 500 today. Thanks.", min_chars=0) == [
        "It costs Rs. 500 today.", "Thanks."
    ]
    assert split_sentences("डॉ. शर्मा आ गए हैं। रु. 500 दीजिए।", min_chars=0) == [
        "डॉ. शर्मा आ गए हैं।", "रु. 500 दीजिए।"
    ]


def test_danda_without_following_space_at_end_and_decimal_in_hindi():
    assert split_sentences("तापमान 3.5 डिग्री है। ठीक है।", min_chars=0) == [
        "तापमान 3.5 डिग्री है।", "ठीक है।"
    ]
