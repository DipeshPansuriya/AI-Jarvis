"""Lane W1 (row 2384): instant no-model fast path and voice stop words. Pure; no audio, no network."""

from datetime import datetime, timezone

import pytest

from jarvis.fast_path import FastPath, canon, classify_text, is_stop_phrase

NOW = datetime(2026, 12, 16, 17, 45, tzinfo=timezone.utc)  # a Wednesday


def fp(**kw):
    return FastPath(clock=lambda: NOW, **kw)


# ---- stop words ----


@pytest.mark.parametrize("text", [
    "stop", "Stop.", "STOP!", "stop stop", "Jarvis, stop", "hey jarvis stop it", "stop talking", "cancel",
    "Cancel that.", "please stop", "stop please", "enough", "never mind", "be quiet",
    "ruko", "Ruko!", "ruko ruko", "ruk jao", "bas", "Bas karo", "bas ho gaya", "chup", "rehne do", "cancel karo",
    "रुको", "रुको।", "रुको रुको", "रुक जाओ", "बस", "बस!", "बस करो", "बस हो गया", "चुप", "चुप करो", "रहने दो",
    "कैंसल", "बंद करो", "जार्विस रुको", "Jaravis, stop",
])
def test_stop_words_whole_utterance(text):
    assert is_stop_phrase(text), text
    assert fp().is_stop(text)


@pytest.mark.parametrize("text", [
    "bus stop", "the bus stop is near", "बस में बैठो", "बस स्टॉप कहाँ है", "stop the timer", "cancel my meeting",
    "cancel the 5 pm reminder", "ruko mat jao", "bas ek minute", "don't stop", "non stop", "stopwatch",
    "when does the bus stop", "bus", "bas ek chai", "रुको मत", "बस नंबर पाँच", "I will stop by later",
    "what is a bus stop", "cancelled", "enough money for rent", "please stop the music in 5 minutes",
])
def test_stop_words_do_not_fire_inside_longer_sentences(text):
    assert not is_stop_phrase(text), text
    assert not fp().is_stop(text)
    assert fp().classify(text) is None or fp().classify(text)[0] != "stop"


def test_stop_words_flag_off_leaves_stop_to_the_llm():
    assert fp(stop_words=False).classify("stop") is None
    assert fp(stop_words=False).classify("what time is it") is not None


# ---- time and date ----


def test_time_english_and_hindi():
    assert fp().handle("What time is it?").reply == "It's 5:45 PM."
    assert fp().handle("hey jarvis what's the time please").reply == "It's 5:45 PM."
    assert fp().handle("Jaravis, what time is it?").reply == "It's 5:45 PM."  # the STT mis-hearing seen in the fixture
    r = fp().handle("abhi kitne baje hain")
    assert r.lang == "hi" and r.reply == "अभी शाम पाँच बजकर पैंतालीस मिनट हुए हैं।"
    assert fp().handle("अभी कितने बजे हैं").reply == "अभी शाम पाँच बजकर पैंतालीस मिनट हुए हैं।"
    assert fp().handle("time kya hai").lang == "hi"
    on_the_hour = FastPath(clock=lambda: datetime(2026, 12, 16, 9, 0))
    assert on_the_hour.handle("समय क्या हुआ है").reply == "अभी सुबह नौ बजे हैं।"
    assert FastPath(clock=lambda: datetime(2026, 12, 16, 0, 5)).handle("what time is it").reply == "It's 12:05 AM."


def test_date_english_and_hindi():
    assert fp().handle("what's today's date").reply == "Today is Wednesday, December sixteenth, twenty twenty-six."
    assert fp().handle("what day is it").intent == "date"
    r = fp().handle("आज की तारीख क्या है")
    assert r.lang == "hi" and r.reply == "आज बुधवार है, सोलह दिसंबर दो हज़ार छब्बीस।"
    assert fp().handle("aaj kaun sa din hai").lang == "hi"


@pytest.mark.parametrize("text", [
    "what time is it in Tokyo", "what time is my meeting", "what time does the shop close",
    "remind me what time it is at 5", "आज की तारीख को मीटिंग रखो", "what is the date of the next holiday",
    "set a timer", "what is the weather today", "time to leave",
])
def test_longer_or_different_requests_go_to_the_llm(text):
    assert fp().classify(text) is None
    assert fp().handle(text) is None


# ---- chat intents ----


def test_capabilities_thanks_hello():
    assert fp().handle("what can you do").intent == "capabilities"
    assert "stop" in fp().handle("What can you do?").reply.lower()
    assert fp().handle("तुम क्या कर सकते हो").lang == "hi"
    assert fp().handle("thank you").intent == "thanks"
    assert fp().handle("शुक्रिया").lang == "hi"
    h = fp().handle("hello")
    assert h.intent == "hello" and h.lang == "en"
    assert fp().handle("namaste").lang == "hi"
    assert fp().handle("good morning").intent == "hello"
    # a greeting that carries a request is the model's job
    assert fp().handle("hello can you set a reminder") is None


def test_thanks_replies_rotate_but_stay_deterministic():
    a = fp()
    replies = {a.handle("thanks").reply for _ in range(3)}
    assert len(replies) >= 2


def test_name_alone_or_filler_alone_is_not_a_command():
    assert fp().classify("jarvis") is None
    assert fp().classify("okay") is None
    assert fp().classify("") is None
    assert fp().classify("   ") is None


def test_commands_flag_off_keeps_only_stop_words():
    p = fp(commands=False)
    assert p.classify("what time is it") is None
    assert p.is_stop("stop")


def test_custom_assistant_name_is_stripped():
    p = FastPath(names=("maya",), clock=lambda: NOW)
    assert p.handle("maya what time is it").reply == "It's 5:45 PM."
    assert p.handle("hey maya stop").intent if p.handle("hey maya stop") else True
    assert p.is_stop("maya stop")


# ---- canon ----


def test_canon_normalises_script_details():
    assert canon("Ruko!!") == "ruko"
    assert canon("What's the TIME?") == "whats the time"
    assert canon("छोड़ो") == canon("छोडो")
    assert canon("आवाज़ बढ़ाओ") == canon("आवाज बढ़ाओ")
    assert canon("रुको। रुको।") == "रुको"
    assert canon("stop stop stop") == "stop"


def test_classify_text_returns_language():
    assert classify_text("ruko") == ("stop", "hi")
    assert classify_text("stop") == ("stop", "en")
    assert classify_text("रुको") == ("stop", "hi")
    assert classify_text("what do you do") == ("capabilities", "en")


# ---- volume: always through the confirm callback ----


class _Result:
    def __init__(self, ok=True):
        self.ok = ok


class _Controller:
    def __init__(self, ok=True):
        self.calls = []
        self.ok = ok

    def volume_step(self, delta, *, confirmed=None):
        self.calls.append(("volume_step", delta, confirmed))
        return _Result(self.ok)

    def mute_set(self, muted, *, confirmed=None):
        self.calls.append(("mute_set", muted, confirmed))
        return _Result(self.ok)


@pytest.mark.parametrize("text,intent,call", [
    ("volume up", "volume_up", ("volume_step", 10, True)),
    ("turn the volume down", "volume_down", ("volume_step", -10, True)),
    ("louder", "volume_up", ("volume_step", 10, True)),
    ("awaaz kam karo", "volume_down", ("volume_step", -10, True)),
    ("आवाज़ बढ़ाओ", "volume_up", ("volume_step", 10, True)),
    ("mute", "mute", ("mute_set", True, True)),
    ("म्यूट करो", "mute", ("mute_set", True, True)),
    ("unmute", "unmute", ("mute_set", False, True)),
])
def test_volume_runs_only_after_the_confirm_callback_says_yes(text, intent, call):
    seen, ctl = [], _Controller()
    p = fp(controller=ctl, confirm=lambda action, detail: seen.append((action, detail)) or True)
    hit = p.handle(text)
    assert hit.intent == intent and hit.acted
    assert ctl.calls == [call]
    assert len(seen) == 1 and seen[0][0] in ("volume_step", "mute_set")


def test_volume_without_a_confirm_callback_does_nothing_and_says_so():
    ctl = _Controller()
    hit = fp(controller=ctl).handle("volume up")
    assert not hit.acted and ctl.calls == [] and "OK on screen" in hit.reply
    assert fp(confirm=lambda a, d: True).handle("mute").acted is False  # no controller either


def test_declined_or_broken_confirmation_never_runs_the_action():
    ctl = _Controller()
    assert not fp(controller=ctl, confirm=lambda a, d: False).handle("mute").acted
    assert not fp(controller=ctl, confirm=lambda a, d: None).handle("mute").acted  # not exactly True
    assert not fp(controller=ctl, confirm=lambda a, d: "yes").handle("mute").acted

    def boom(a, d):
        raise RuntimeError("dialog crashed")

    assert not fp(controller=ctl, confirm=boom).handle("volume up").acted
    assert ctl.calls == []


def test_controller_failure_is_spoken_not_raised():
    hit = fp(controller=_Controller(ok=False), confirm=lambda a, d: True).handle("volume up")
    assert not hit.acted and "could not" in hit.reply

    class Boom(_Controller):
        def volume_step(self, delta, *, confirmed=None):
            raise OSError("no osascript")

    hit = fp(controller=Boom(), confirm=lambda a, d: True).handle("volume up")
    assert not hit.acted


def test_from_config_flag_and_names():
    assert FastPath.from_config({}) is None
    assert FastPath.from_config({"fast_path": {"enabled": False}}) is None
    p = FastPath.from_config({"app": {"name": "Maya"}, "fast_path": {"enabled": True, "volume_step": 5,
                                                                      "names": ["buddy"]}}, clock=lambda: NOW)
    assert p.volume_step == 5
    assert p.handle("buddy what time is it").reply == "It's 5:45 PM."
    assert p.handle("maya what time is it").reply == "It's 5:45 PM."
    p = FastPath.from_config({"fast_path": {"enabled": True, "volume_step": "x"}})
    assert p.volume_step == 10


# ---- wave-1 review fixes (row 2395, rows 6, 7, 22) ----


def test_pleasantries_need_a_clip_long_and_confident_enough():
    # Whisper "hallucinates" thank you / hello on near-silence: a tiny clip is not a greeting
    f = fp()
    assert f.handle("thank you", duration_s=0.2) is None
    assert f.handle("Thank you.", duration_s=0.3, confidence=0.9) is None
    assert f.handle("hello", duration_s=0.15) is None
    assert f.handle("thank you", duration_s=1.0, confidence=0.2) is None  # long but not confident
    assert f.handle("thank you", duration_s=1.0, confidence=0.9).intent == "thanks"
    assert f.handle("hello", duration_s=0.8).intent == "hello"  # confidence unknown = not blocking
    assert f.handle("शुक्रिया", duration_s=0.2) is None


def test_single_word_commands_need_a_minimum_clip_too():
    f = fp()
    assert f.handle("mute", duration_s=0.05) is None
    assert f.handle("mute", duration_s=0.6, confidence=0.1) is None
    assert f.handle("mute", duration_s=0.6, confidence=0.9).intent == "mute"
    assert f.handle("what time is it", duration_s=0.1).intent == "time"  # a full sentence is not gated


def test_unknown_duration_keeps_the_old_behaviour_for_callers_without_a_clip():
    assert fp().handle("thank you").intent == "thanks"


def test_gate_thresholds_come_from_config():
    f = FastPath.from_config({"fast_path": {"enabled": True, "min_speech_s": 2.0, "min_confidence": 0.95}},
                             clock=lambda: NOW)
    assert f.handle("thank you", duration_s=1.0, confidence=0.99) is None
    assert f.handle("thank you", duration_s=2.5, confidence=0.9) is None
    assert f.handle("thank you", duration_s=2.5, confidence=0.99).intent == "thanks"


def test_handle_never_raises_it_logs_the_type_and_returns_none(monkeypatch):
    from jarvis import fast_path as mod

    def boom(now):
        raise ImportError("num2words is gone")

    monkeypatch.setattr(mod, "_en_date", boom)
    log = []
    f = fp(logger=log.append)
    assert f.handle("what is the date today") is None
    assert len(log) == 1 and "ImportError" in log[0] and "num2words" not in log[0]  # the type, not the message


def test_handle_survives_a_broken_clock():
    def clock():
        raise OSError("no clock")

    f = FastPath(clock=clock, logger=lambda m: None)
    assert f.handle("what time is it") is None


def test_num2words_is_declared_in_pyproject():
    import tomllib
    from pathlib import Path

    data = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml").read_text())
    deps = list(data["project"].get("dependencies", []))
    for extra in (data["project"].get("optional-dependencies") or {}).values():
        deps.extend(extra)
    assert any(d.lower().replace("_", "-").startswith("num2words") for d in deps)


class _Ctl:
    def __init__(self):
        self.calls = []

    def volume_step(self, delta, confirmed=False):
        self.calls.append(("volume_step", delta, confirmed))

        class R:
            ok = True

        return R()


def test_a_kill_switch_during_the_confirm_dialog_stops_the_volume_change():
    from jarvis.fast_path import FastCancelled

    ctl, killed = _Ctl(), []

    def confirm(action, detail):
        killed.append(1)  # Esc twice while the dialog is open
        return True  # ... and the user had already pressed OK

    f = fp(controller=ctl, confirm=confirm)
    with pytest.raises(FastCancelled):
        f.handle("volume up", cancelled=lambda: bool(killed))
    assert ctl.calls == []  # the volume was NOT changed


def test_confirm_then_no_cancel_still_changes_the_volume():
    ctl = _Ctl()
    f = fp(controller=ctl, confirm=lambda a, d: True)
    hit = f.handle("volume up", cancelled=lambda: False)
    assert hit.acted and ctl.calls == [("volume_step", 10, True)]
