from jarvis.echo_guard import EchoGuard


def _guard(**kw):
    t = [100.0]
    g = EchoGuard(clock=lambda: t[0], **kw)
    return g, t


def test_inactive_until_speaking_then_tail_after_end():
    g, t = _guard(tail_s=0.8)
    assert not g.active
    g.begin_speaking()
    assert g.active and g.speaking
    t[0] += 5
    g.end_speaking()
    assert g.speaking is False and g.active  # tail
    t[0] += 0.7
    assert g.active
    t[0] += 0.2
    assert not g.active


def test_capture_overlapping_speech_or_tail_is_echo():
    g, t = _guard(tail_s=0.8)
    g.begin_speaking()  # 100.0
    t[0] = 103.0
    g.end_speaking()  # tail to 103.8
    assert g.overlaps_speech(101.0, 102.0)  # captured while speaking
    assert g.overlaps_speech(103.5, 104.5)  # started inside the tail
    assert not g.overlaps_speech(103.9, 105.0)
    assert not g.overlaps_speech(90.0, 99.0)


def test_disabled_guard_never_blocks():
    g, _ = _guard(enabled=False)
    g.begin_speaking()
    assert not g.active
    assert not g.overlaps_speech(0, 1e9)
    assert g.accept_frame(0.9) == "pass"
    g.note_reply("hello there my friend")
    assert not g.is_echo_text("hello there my friend")


def test_frames_ignored_while_speaking_passed_after_tail():
    g, t = _guard(tail_s=0.5)
    g.begin_speaking()
    assert g.accept_frame(0.9) == "ignore"
    g.end_speaking()
    assert g.accept_frame(0.9) == "ignore"
    t[0] += 0.6
    assert g.accept_frame(0.9) == "pass"


def test_voice_barge_in_needs_flag_and_sustained_loud_frames():
    g, _ = _guard(barge_in=True, barge_in_peak=0.3, barge_in_frames=3)
    g.begin_speaking()
    assert g.accept_frame(0.5) == "ignore"
    assert g.accept_frame(0.1) == "ignore"  # reset
    assert g.accept_frame(0.5) == "ignore"
    assert g.accept_frame(0.5) == "ignore"
    assert g.accept_frame(0.5) == "barge_in"
    g2, _ = _guard(barge_in=False)
    g2.begin_speaking()
    for _ in range(10):
        assert g2.accept_frame(0.9) == "ignore"


def test_text_echo_detection():
    g, _ = _guard()
    g.note_reply("The weather in Pune is thirty degrees and sunny today.")
    assert g.is_echo_text("the weather in Pune is thirty degrees and sunny")
    assert g.is_echo_text("Weather in Pune is thirty degrees and sunny today")
    assert not g.is_echo_text("what is the weather in Mumbai")
    assert not g.is_echo_text("sunny")  # too short to judge
    assert not g.is_echo_text("")


def test_text_echo_without_a_reply_is_false():
    g, _ = _guard()
    assert not g.is_echo_text("anything at all goes here")


def test_from_config_defaults_and_overrides():
    g = EchoGuard.from_config({})
    assert g.enabled and g.tail_s == 0.8 and g.barge_in is False
    g = EchoGuard.from_config(
        {"voice": {"echo_guard": {"enabled": False, "tail_s": 1.5, "barge_in": True}}}
    )
    assert not g.enabled and g.tail_s == 1.5 and g.barge_in is True


def test_n5_restating_the_previous_reply_later_is_not_an_echo():
    g, t = _guard(tail_s=0.8)
    reply = "the weather in Pune is thirty degrees and sunny"
    g.begin_speaking()
    g.note_reply(reply)
    t[0] += 4
    g.end_speaking()
    t[0] += 1.0  # just after the tail: still an echo candidate
    assert g.is_echo_text(reply)
    t[0] += 60  # a minute later the user may say the same words on purpose
    assert not g.is_echo_text(reply)
    assert not g.is_echo_text("the weather in Pune is thirty degrees and sunny today")


def test_n5_reply_noted_without_player_expires_too():
    g, t = _guard(tail_s=0.8)
    g.note_reply("the weather in Pune is thirty degrees and sunny")
    assert g.is_echo_text("the weather in Pune is thirty degrees and sunny")
    t[0] += 30
    assert not g.is_echo_text("the weather in Pune is thirty degrees and sunny")


def test_n5_still_echo_while_the_reply_is_being_spoken():
    g, t = _guard(tail_s=0.8)
    g.begin_speaking()
    g.note_reply("the weather in Pune is thirty degrees and sunny")
    t[0] += 120  # a very long reply
    assert g.is_echo_text("the weather in Pune is thirty degrees and sunny")


# ---- Lane V2 (row 2372): mixed-script replies with run-level code-mix on ----

MIXED_REPLY = "आपका password बदल दीजिए, यह calendar में reminder है।"


def test_danda_does_not_stick_to_the_last_word():
    g, _ = _guard()
    g.note_reply("आज मौसम बहुत अच्छा है।")
    assert g.is_echo_text("आज मौसम बहुत अच्छा है")


def test_devanagari_transcript_of_a_latin_loanword_reply_is_an_echo():
    # Whisper writes English loanwords in Devanagari when it hears Hindi.
    g, _ = _guard()
    g.note_reply(MIXED_REPLY)
    assert g.is_echo_text("आपका पासवर्ड बदल दीजिए यह कैलेंडर में रिमाइंडर है")


def test_latin_transcript_of_a_devanagari_reply_is_an_echo_and_other_text_is_not():
    g, _ = _guard()
    g.note_reply("आज मौसम बहुत अच्छा है और मीटिंग कल है।")
    assert g.is_echo_text("aaj mausam bahut accha hai aur meeting kal hai")
    assert not g.is_echo_text("मुझे कल का calendar दिखाओ")
    assert not g.is_echo_text("what is the weather in Mumbai today")


def test_spoken_text_is_a_second_reference_for_numbers_and_acronyms():
    g, _ = _guard()
    g.note_reply("मीटिंग 10:30 बजे है, UPI से भुगतान करें।", spoken="मीटिंग दस बजकर तीस मिनट बजे है, यू पी आई से भुगतान करें।")
    assert g.is_echo_text("मीटिंग दस बजकर तीस मिनट बजे है यू पी आई से भुगतान करें")
    assert g.is_echo_text("मीटिंग 10:30 बजे है UPI से भुगतान करें")  # the written form still works


def test_run_level_spoken_text_from_the_real_stage_is_accepted():
    from jarvis.stages.tts import KokoroTts

    tts = KokoroTts({"model_repo": "hexgrad/Kokoro-82M", "voice": "af_heart", "lang_code": "a", "speed": 1.0,
                     "sample_rate": 24000, "routing": {"enabled": True, "run_level": True}})
    g, _ = _guard()
    reply = "कल की meeting 10:30 बजे है, password मत बताना।"
    g.note_reply(reply, spoken=tts.spoken_text(reply))
    assert g.is_echo_text("कल की मीटिंग दस बजकर तीस मिनट बजे है पासवर्ड मत बताना")
    assert not g.is_echo_text("क्या आज बारिश होगी या धूप निकलेगी")


def test_script_fold_keys_match_loanwords_and_keep_short_english_words_apart():
    from jarvis.echo_guard import _key

    assert _key("password") == _key("पासवर्ड") and _key("calendar") == _key("कैलेंडर")
    assert _key("meeting") == _key("मीटिंग") and _key("reminder") == _key("रिमाइंडर")
    assert _key("hai") == _key("है") and _key("mausam") == _key("मौसम")  # lexicon word and Hindi word
    assert len({_key(w) for w in ("as", "is", "us", "at", "it")}) == 5
    assert _key("weather") != _key("मौसम")


def test_pipeline_gives_the_echo_guard_the_spoken_form():
    from jarvis.pipeline import VoicePipeline as P

    class _Tts:
        def spoken_text(self, text):
            return "दस बजकर तीस मिनट"

    p = P.__new__(P)
    p.tts = _Tts()
    p.pronunciation = None
    assert p._spoken_form("10:30") == "दस बजकर तीस मिनट"
    p.tts = object()
    assert p._spoken_form("10:30") is None
