"""Lane V: per-sentence script/language routing and romanized-Hindi transliteration."""

import pytest

from jarvis.lang_route import (
    RouteConfig,
    detect_script,
    is_romanized_hindi,
    plan_utterance,
    route_sentence,
    transliterate_hindi_words,
)

CFG = RouteConfig(english_voice="af_heart", hindi_voice="hf_alpha")


def test_detect_script_counts():
    assert detect_script("नमस्ते दोस्त") == "devanagari"
    assert detect_script("hello world") == "latin"
    assert detect_script("आज meeting है") == "mixed"
    assert detect_script("1234 !?") == "none"


@pytest.mark.parametrize(
    "text",
    [
        "Aaj mausam bahut accha hai",
        "Kal meeting ke liye ready ho jao",
        "Mujhe ek glass paani chahiye",
        "Yeh kaam nahi hoga",
        "Kya aap mujhe bata sakte hain",
    ],
)
def test_romanized_hindi_detected(text):
    assert is_romanized_hindi(text)


@pytest.mark.parametrize(
    "text",
    [
        "What is the weather like today",
        "Do you want some tea",
        "Please send me the report by Friday",
        "I will call you tomorrow",
        "Hi, how are you doing",
        "",
    ],
)
def test_english_is_not_romanized_hindi(text):
    assert not is_romanized_hindi(text)


def test_transliterate_only_hindi_words_keeps_english():
    assert transliterate_hindi_words("Aaj meeting hai") == "आज meeting है"
    assert transliterate_hindi_words("Kal ke liye reschedule kar do", in_hindi_sentence=True) == (
        "कल के लिए reschedule कर दो"
    )
    # An ambiguous word is only converted when the sentence is Hindi.
    assert transliterate_hindi_words("do it now") == "do it now"
    # Case and punctuation survive.
    assert transliterate_hindi_words("Aaj, bahut accha!") == "आज, बहुत अच्छा!"


def test_route_devanagari_goes_to_hindi_voice():
    r = route_sentence("नमस्ते, आप कैसे हैं?", CFG)
    assert (r.lang, r.voice, r.lang_code, r.script) == ("hi", "hf_alpha", "h", "devanagari")


def test_route_english_stays_on_english_voice():
    r = route_sentence("The weather is nice today.", CFG)
    assert (r.lang, r.voice, r.lang_code) == ("en", "af_heart", "a")


def test_route_romanized_hindi_is_transliterated_and_hindi_voiced():
    r = route_sentence("Aaj mausam bahut accha hai", CFG)
    assert (r.lang, r.voice, r.lang_code) == ("hi", "hf_alpha", "h")
    assert r.text == "आज मौसम बहुत अच्छा है"
    assert r.reason == "romanized-hindi"


def test_route_romanized_off_keeps_old_behaviour():
    cfg = RouteConfig(english_voice="af_heart", hindi_voice="hf_alpha", romanized=False)
    r = route_sentence("Aaj mausam bahut accha hai", cfg)
    assert r.voice == "af_heart" and r.text == "Aaj mausam bahut accha hai"


def test_route_mixed_devanagari_english_keeps_english_words_latin():
    r = route_sentence("आज meeting सुबह 10:30 बजे है।", CFG)
    assert r.voice == "hf_alpha"
    assert "meeting" in r.text and "दस बजकर तीस मिनट" in r.text


def test_route_normalizes_numbers_per_language():
    assert "पाँच सौ रुपये" in route_sentence("यह ₹500 का है", CFG).text
    assert "five hundred rupees" in route_sentence("It costs Rs. 500.", CFG).text


def test_route_hindi_overrides_apply_before_translit():
    cfg = RouteConfig(
        english_voice="af_heart", hindi_voice="hf_alpha", hindi_overrides={"Jarvis": "जार्विस"}
    )
    assert "जार्विस" in route_sentence("नमस्ते Jarvis जी", cfg).text


def test_route_empty_and_punctuation_only_are_none():
    assert route_sentence("   ", CFG) is None
    assert route_sentence("...", CFG) is None


def test_plan_utterance_merges_same_voice_neighbours():
    plan = plan_utterance(
        "Hello there. How are you? आज मौसम अच्छा है। कल मिलते हैं। Bye now.", CFG
    )
    assert [r.voice for r in plan] == ["af_heart", "hf_alpha", "af_heart"]
    assert plan[1].text.count("।") == 2


def test_plan_utterance_hindi_disabled_routes_everything_english():
    cfg = RouteConfig(english_voice="af_heart", hindi_voice="")
    plan = plan_utterance("आज मौसम अच्छा है। Hello.", cfg)
    assert {r.voice for r in plan} == {"af_heart"}


def test_more_everyday_hinglish_words_convert():
    assert transliterate_hindi_words("Yeh zaroori hai", in_hindi_sentence=True) == "यह ज़रूरी है"
    assert transliterate_hindi_words("email bhejne ke liye") == "email भेजने के लिए"


# ---- Lane W1 (row 2384): QA round 2 fixes ----


@pytest.mark.parametrize(
    "roman,deva",
    [
        ("khaunga", "खाऊँगा"),
        ("khayenge", "खाएँगे"),
        ("khaya", "खाया"),
        ("khao", "खाओ"),
        ("piyunga", "पिऊँगा"),
        ("peena", "पीना"),
        ("soyenge", "सोएँगे"),
        ("sona", "सोना"),
        ("uthunga", "उठूँगा"),
        ("baithunga", "बैठूँगा"),
        ("likhunga", "लिखूँगा"),
        ("padhunga", "पढ़ूँगा"),
        ("bolunga", "बोलूँगा"),
        ("dekhunga", "देखूँगा"),
        ("milunga", "मिलूँगा"),
        ("bhejunga", "भेजूँगा"),
        ("rakhunga", "रखूँगा"),
        ("chalunga", "चलूँगा"),
        ("lunga", "लूँगा"),
        ("karenge", "करेंगे"),
        ("aaunga", "आऊँगा"),
        ("pahunchunga", "पहुँचूँगा"),
    ],
)
def test_verb_forms_are_transliterated(roman, deva):
    assert transliterate_hindi_words(f"Main {roman}", in_hindi_sentence=True).endswith(deva)


def test_khaunga_sentence_is_fully_devanagari():
    out = transliterate_hindi_words("Main khaunga aur phir jaunga", in_hindi_sentence=True)
    assert "khaunga" not in out
    assert detect_script(out) == "devanagari"


def test_route_config_date_order_reaches_normalisation():
    en = route_sentence("It was on 03/04/2026.", RouteConfig(hindi_voice="hf_alpha"))
    assert en.text == "It was on March fourth, twenty twenty-six."
    en = route_sentence("It was on 03/04/2026.", RouteConfig(hindi_voice="hf_alpha", date_order="dmy"))
    assert en.text == "It was on third of April, twenty twenty-six."


def test_romanized_time_with_baje_not_doubled():
    r = route_sentence("Kal shaam 5:30 baje milte hain", CFG)
    assert r.lang == "hi"
    assert r.text.count("बजे") == 0 and "बजकर तीस मिनट" in r.text
