"""Instant no-model fast path and voice stop words (Lane W1, row 2384).

A spoken command that is ONE exact, known phrase never needs the LLM: it costs a
model round trip (1-17 s measured) for an answer the clock already knows. After
STT the transcript is matched against small deterministic phrase tables (English,
Hindi in Devanagari, romanized Hinglish):

  * stop words   "stop", "ruko", "रुको", "bas", "बस", "cancel" ...: stops playback
                 and cancels the turn (the pipeline does that, see `StopRequested`).
  * time / date  answered from the local clock.
  * volume       up / down / mute / unmute, through `DesktopController`'s public API and
                 only after the confirmation callback says yes (never without it).
  * tier-0 system reads  "battery", "system info", "what is using my CPU": answered from the
                 read-only probes in `system_info` (no confirmation, no model, no mutation).
  * what can you do, thanks, hello.
  * timers (set, time left, cancel): parsed by `timers.py`, kept in the reminder store.

Rules that keep it safe:
  * WHOLE utterance only. A phrase with anything extra ("stop the timer", "bus stop",
    "बस में बैठो", "what time is it in Tokyo") is not matched and goes to the LLM.
  * Wake-name ("Jarvis", also as mis-heard "Jaravis") and polite filler (please, zara,
    kripya) at the edges are ignored; nothing else is.
  * No confirmation is ever skipped: with no confirm callback, volume does nothing and
    says so.
  * Pure matching (`classify`, `is_stop`) has no side effects; only `handle` acts.
  * Whisper "hears" thank you / hello in near-silence, and a stray one-word clip is not a command:
    "thanks" and "hello" are answered only from a clip at least `min_speech_s` long, any other single
    word from `min_single_s`, and (when the STT reports one) a confidence of `min_confidence`. A caller
    that has no clip (duration None) is not gated. Stop words are gated by the PIPELINE, which honours
    them only while a turn or playback is running.
  * `handle` never raises: any failure is logged by exception type and means "not handled", so the
    LLM answers instead. A kill switch fired while the confirm dialog was open raises `FastCancelled`
    BEFORE the volume is touched (the pipeline turns it into a cancelled turn).

Ideas from other voice assistants (a no-model command path, whole-utterance stop words);
every phrase table below is our own.
"""

from __future__ import annotations

import itertools
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher

__all__ = ["FastCancelled", "FastHit", "FastPath", "canon", "classify_text", "is_stop_phrase"]


# ---- canonical form ----------------------------------------------------------------------

_NON_WORD = re.compile(r"[^\wऀ-ॿ]+")
_APOSTROPHES = str.maketrans("", "", "'’‘`´")


def canon(text: str) -> str:
    """Lower case, no punctuation, no nukta, one chandrabindu form, duplicate words collapsed."""
    t = unicodedata.normalize("NFC", text or "")
    t = t.replace("़", "").replace("ँ", "ं").replace("।", " ").replace("॥", " ")
    t = t.lower().translate(_APOSTROPHES)
    words = [w for w in _NON_WORD.split(t) if w]
    out: list[str] = []
    for w in words:
        if not out or out[-1] != w:  # "ruko ruko" -> "ruko", "stop stop" -> "stop"
            out.append(w)
    return " ".join(out)


def _canon_map(raw) -> dict[str, str]:
    """A small whole-utterance map (J-32): canonical keys/values, junk and self-maps dropped.

    At most 16 entries: this is a tuned mishearing list, not an alias system.
    """
    out: dict[str, str] = {}
    if not isinstance(raw, dict):
        return out
    for key, value in list(raw.items())[:16]:
        if not (isinstance(key, str) and isinstance(value, str)):
            continue
        k, v = canon(key), canon(value)
        if k and v and k != v:
            out[k] = v
    return out


_ALT = re.compile(r"\{([^{}]*)\}")


def _expand(*templates: str) -> frozenset[str]:
    """`{a|b|}` alternations in a template expand to every combination; result is canonical."""
    out: set[str] = set()
    for template in templates:
        parts = _ALT.split(template)  # literal, alt, literal, alt, ...
        literals, alts = parts[0::2], [a.split("|") for a in parts[1::2]]
        for combo in itertools.product(*alts):
            text = literals[0] + "".join(c + lit for c, lit in zip(combo, literals[1:]))
            c = canon(text)
            if c:
                out.add(c)
    return frozenset(out)


# ---- phrase tables (own wording) ------------------------------------------------------------

_STOP = _expand(
    # English
    "{stop|halt|cancel|quiet|silence|enough|never mind|nevermind|forget it|shush|shut up}",
    "stop {it|that|this|talking|speaking|now|right now|please}",
    "cancel {it|that|this|please|now}",
    "be quiet",
    "that is enough",
    "thats enough",
    # Hinglish
    "{ruko|ruk|rukiye|rukiyega|ruko zara|ruk ja|ruk jao|ruk jaao|ruk jaiye|rok do|roko}",
    "bas {|karo|kar|kijiye|kar do|ho gaya|bahut hua|itna hi|ab}",
    "{band karo|band kar do|band kijiye|chup|chup karo|chup ho jao|chup raho|mat bolo|bolna band karo}",
    "{rehne do|rahne do|chhodo|chhod do|chod do|cancel karo|cancel kar do|cancel kar}",
    # Devanagari
    "{रुको|रुक|रुकिए|रुकिये|रुको ज़रा|रुक जा|रुक जाओ|रुक जाइए|रोक दो|रोको}",
    "बस {|करो|कर|कीजिए|कीजिये|कर दो|हो गया|बहुत हुआ|इतना ही|अब}",
    "{बंद करो|बंद कर दो|बंद कीजिए|चुप|चुप करो|चुप हो जाओ|चुप रहो|मत बोलो|बोलना बंद करो}",
    "{रहने दो|छोड़ो|छोड़ दो|कैंसल|कैंसल करो|कैंसल कर दो}",
)

_TIME_EN = _expand(
    "{what is |whats |what |}{the |}{current |local |}time{ is it| it is|}{ right now| now| please|}",
    "{can you |could you |will you |}{please |}{tell|give} me the {current |local |}time{ now| right now|}",
    "do you {know|have} the time",
    "what time is it {currently|today}",
    "got the time",
)
_TIME_HI = _expand(
    "{abhi |}{time|samay|waqt} kya {hai|hua hai|hua|ho raha hai|ho gaya hai}",
    "{abhi |}kya {time|samay|waqt} {hai|hua hai|hua|ho raha hai|ho gaya hai}",
    "{abhi |}kitne baje {hain|hai|hue hain|hue hai|hue}",
    "{abhi ka |}{time|samay|waqt} {batao|bata do|bataiye|bata dijiye|batana}",
    "{time|samay|waqt} kitna {hua hai|hua|ho gaya hai}",
    "{अभी |}{टाइम|समय|वक्त|वक़्त} क्या {है|हुआ है|हुआ|हो रहा है|हो गया है}",
    "{अभी |}क्या {टाइम|समय|वक्त} {है|हुआ है|हुआ|हो रहा है|हो गया है}",
    "{अभी |}कितने बजे {हैं|है|हुए हैं|हुए हैं|हुए}",
    "{अभी का |}{टाइम|समय|वक्त} {बताओ|बता दो|बताइए|बताइये|बता दीजिए|बताना}",
    "{टाइम|समय|वक्त} कितना {हुआ है|हुआ|हो गया है}",
)

_DATE_EN = _expand(
    "{whats |what is |what |tell me |}{the |}{todays |}date{ today| please|}",
    "{can you |could you |}{please |}tell me {the |}{todays |}date",
    "what day is {it|it today|today}",
    "which day is {it|it today|today}",
    "{whats |what is |what }{the |}day{ today|}",
    "{whats |what is |}today",
)
_DATE_HI = _expand(
    "aaj {ki |ka |}{date|tarikh|tareekh} kya hai",
    "aaj kya {date|tarikh|tareekh} hai",
    "aaj {kaun sa|konsa|kaunsa|kya|kaun sa wala} din hai",
    "aaj ka din kya hai",
    "aaj kaun si {tarikh|date|tareekh} hai",
    "aaj kitni {tarikh|date|tareekh} hai",
    "{aaj ki |}{date|tarikh|tareekh} {batao|bata do|bataiye|bata dijiye}",
    "आज {की |का |}{डेट|तारीख} क्या है",
    "आज क्या {डेट|तारीख} है",
    "आज {कौन सा|कौनसा|क्या|कौन से} दिन है",
    "आज का दिन क्या है",
    "आज कौन सी {तारीख|डेट} है",
    "आज कितनी {तारीख|डेट} है",
    "{आज की |}{डेट|तारीख} {बताओ|बता दो|बताइए|बताइये|बता दीजिए}",
)

_SYSINFO_EN = _expand(
    "system {info|information|status|report}",
    "{tell me |give me |}{the |}system {info|information|status}",
    "how is {the |this |my |}system {doing|running|performing}",
    "how is {my |the |this |}mac {doing|running|performing}",
    "how is {my |the |this |}computer {doing|running|performing}",
)
_SYSINFO_HI = _expand(
    "system ki {jankari|jaankari|halat}",
    "system ka {status|haal}",
    "system {theek hai kya|kaisa chal raha hai}",
    "सिस्टम की {जानकारी|हालत}",
    "सिस्टम कैसा चल रहा है",
    "सिस्टम ठीक है क्या",
)

_BATTERY_EN = _expand(
    "battery{ level| status| percentage| percent| charge|}",
    "{what is|whats|how much is} {the |my |}battery{ level| percentage| percent| at|}",
    "how much battery {is left|is remaining|do i have|have i got}",
    "how much {charge|power} {is left|is remaining|do i have}",
)
_BATTERY_HI = _expand(
    "battery {kitni|kitna} {hai|bachi hai|bacha hai}",
    "battery kitne percent {hai|bachi hai}",
    "battery {status|level} {kya hai|batao|bata do}",
    "बैटरी {कितनी|कितना} {है|बची है|बचा है|प्रतिशत है}",
    "बैटरी {स्टेटस|प्रतिशत|लेवल}",
    "बैटरी {स्टेटस|प्रतिशत|लेवल} {क्या है|बताओ|बता दो}",
)

_CPU_EN = _expand(
    "what is using {my |the |}cpu",
    "whats using {my |the |}cpu",
    "what is eating {my |the |}cpu",
    "whats eating {my |the |}cpu",
    "what is taking {up |}the cpu",
    "what is taking {up |}cpu",
    "what is using {so much |all the |all this |}cpu",
    "whats using {so much |all the |all this |}cpu",
    "which {app|apps|process|processes|program|programs} {is|are} using {the |my |}cpu",
    "{what is|whats} my cpu {usage|load}",
    "cpu {usage|load}",
    "how much cpu {am i using|is being used|is in use}",
)
_CPU_HI = _expand(
    "cpu kya {use|istemal} kar raha hai",
    "cpu kaun {use kar raha hai|istemal kar raha hai}",
    "cpu {usage|load} kya hai",
    "सीपीयू {क्या|कौन} {इस्तेमाल|यूज़} कर रहा है",
)

_VOL_UP = _expand(
    "{turn |}{the |}volume up",
    "turn {it|the sound|the music} up",
    "turn up the volume",
    "{increase|raise|boost} {the |}volume",
    "{louder|a bit louder|make it louder|volume louder}",
    "{volume|awaaz|aawaz|avaaz|awaz} {badhao|badha do|badha dijiye|zyada karo|tez karo|upar karo}",
    "{volume|awaaz|aawaz|awaz} {up karo|increase karo}",
    "{आवाज|आवाज़|वॉल्यूम|वोल्यूम} {बढ़ाओ|बढ़ा दो|बढ़ा दीजिए|ज़्यादा करो|तेज़ करो|तेज करो|अप करो}",
)
_VOL_DOWN = _expand(
    "{turn |}{the |}volume down",
    "turn {it|the sound|the music} down",
    "turn down the volume",
    "{decrease|lower|reduce} {the |}volume",
    "{quieter|softer|a bit quieter|make it quieter|volume lower}",
    "{volume|awaaz|aawaz|avaaz|awaz} {kam karo|kam kar do|ghatao|ghata do|dheere karo|dhimi karo|neeche karo}",
    "{volume|awaaz|aawaz|awaz} {down karo|decrease karo}",
    "{आवाज|आवाज़|वॉल्यूम|वोल्यूम} {कम करो|कम कर दो|घटाओ|घटा दो|धीमी करो|धीरे करो|डाउन करो}",
)
_MUTE = _expand(
    "mute{ it| the sound| the volume| sound| audio|}",
    "{volume |sound |audio }mute",
    "mute karo",
    "{volume|awaaz|aawaz|awaz} mute karo",
    "{म्यूट|मूट} {करो|कर दो|कीजिए}",
    "{आवाज|आवाज़|वॉल्यूम} {म्यूट|मूट} {करो|कर दो}",
)
_UNMUTE = _expand(
    "unmute{ it| the sound| the volume| sound| audio|}",
    "{volume |sound |audio }unmute",
    "unmute karo",
    "{volume|awaaz|aawaz|awaz} unmute karo",
    "{awaaz|aawaz|awaz} chalu karo",
    "{अनम्यूट|अनमूट} {करो|कर दो|कीजिए}",
    "{आवाज|आवाज़|वॉल्यूम} {अनम्यूट|चालू} {करो|कर दो}",
)

_CAPS = _expand(
    "{what|which} {can|could} you do",
    "what do you do",
    "what can you do for me",
    "what are you able to do",
    "what are your {features|abilities|skills|capabilities}",
    "how can you help {me|}",
    "what can you help me with",
    "tell me what you can do",
    "{what can you do|help}{ please|}",
    "{tum|aap|tu} kya {kya |}kar {sakte|sakti|sakta|sakte hain} {ho|hai|hain}",
    "{tumhare|aapke} paas kya {kya |}{features|khoobiyan} hain",
    "{तुम|आप|तू} क्या {क्या |}कर {सकते|सकती|सकता|सकते हैं} {हो|है|हैं}",
    "{तुम्हारे|आपके} पास क्या {क्या |}फीचर्स हैं",
)

_THANKS = _expand(
    "{thanks|thank you|thankyou|thanks a lot|thank you so much|thank you very much|many thanks|cheers}",
    "{ok |okay |great |cool |nice |perfect }{thanks|thank you}",
    "{thanks|thank you} {a lot|so much|very much|again}",
    "{shukriya|dhanyavaad|dhanyawad|dhanyavad|thank you|thanks|shukriya ji}",
    "{bahut |}{shukriya|dhanyavaad|dhanyawad|dhanyavad}",
    "{शुक्रिया|धन्यवाद|थैंक यू|थैंक्स|थैंक्यू|बहुत शुक्रिया|बहुत धन्यवाद|शुक्रिया जी}",
)

_HELLO_EN = _expand(
    "{hello|hi|hey|hullo|hi there|hello there|hey there|howdy|yo}",
    "good {morning|afternoon|evening}",
)
_HELLO_HI = _expand(
    "{namaste|namaskar|pranam|ram ram|sat sri akal}",
    "{नमस्ते|नमस्कार|प्रणाम|राम राम|हेलो|हैलो|हलो|सुप्रभात}",
)


# ---- wake name and filler ---------------------------------------------------------------------

_LEAD_FILLER = frozenset({
    "please", "pls", "kripya", "zara", "jara", "toh", "to", "so", "ok", "okay", "hey", "um", "uh", "umm",
    "कृपया", "ज़रा", "जरा", "तो",
})
_TAIL_FILLER = frozenset({
    "please", "pls", "now", "kripya", "ji", "na", "yaar", "bhai", "zara", "jara", "कृपया", "जी", "ना", "यार",
})
_GREET_BEFORE_NAME = frozenset({"hey", "hi", "hello", "ok", "okay", "ए", "हे", "हेय"})
DEFAULT_NAMES = ("jarvis", "जार्विस", "जारविस", "जार्विश")


def _is_name(token: str, names: tuple[str, ...]) -> bool:
    for name in names:
        if token == name or SequenceMatcher(None, token, name).ratio() >= 0.8:
            return True
    return False


def _strip_edges(text: str, names: tuple[str, ...]) -> str:
    """Drop a wake name ("hey jarvis ...", "... jarvis") and edge filler words; nothing else."""
    words = text.split()
    if len(words) > 1 and words[0] in _GREET_BEFORE_NAME and _is_name(words[1], names):
        words = words[2:]
    elif words and _is_name(words[0], names) and len(words) > 1:
        words = words[1:]
    if len(words) > 1 and _is_name(words[-1], names):
        words = words[:-1]
    changed = True
    while changed and len(words) > 1:
        changed = False
        if words[0] in _LEAD_FILLER:
            words, changed = words[1:], True
        if len(words) > 1 and words[-1] in _TAIL_FILLER:
            words, changed = words[:-1], True
    return " ".join(words)


# ---- classification -----------------------------------------------------------------------------

_TABLES: tuple[tuple[str, str, frozenset[str]], ...] = (
    # (intent, lang, phrases); order = priority. "stop" always wins.
    ("stop", "any", _STOP),
    ("time", "en", _TIME_EN), ("time", "hi", _TIME_HI),
    ("date", "en", _DATE_EN), ("date", "hi", _DATE_HI),
    ("battery", "en", _BATTERY_EN), ("battery", "hi", _BATTERY_HI),
    ("cpu", "en", _CPU_EN), ("cpu", "hi", _CPU_HI),
    ("system_info", "en", _SYSINFO_EN), ("system_info", "hi", _SYSINFO_HI),
    ("volume_up", "any", _VOL_UP), ("volume_down", "any", _VOL_DOWN),
    ("unmute", "any", _UNMUTE), ("mute", "any", _MUTE),
    ("capabilities", "any", _CAPS),
    ("thanks", "any", _THANKS),
    ("hello", "en", _HELLO_EN), ("hello", "hi", _HELLO_HI),
)

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_HINDI_ROMAN = re.compile(
    r"\b(kya|hai|hain|hua|hue|baje|kitne|aaj|batao|bata|karo|awaaz|aawaz|awaz|kam|badhao|ghatao|"
    r"shukriya|dhanyavaad|dhanyawad|namaste|namaskar|pranam|ruko|bas|chup|tum|aap|tu|sakte|sakti|sakta|"
    r"tarikh|tareekh|samay|waqt|abhi|chalu|dheere|zyada|tez|rehne|rahne|chhodo|chhod)\b"
)


def _lang_of(phrase: str, table_lang: str) -> str:
    if table_lang in ("en", "hi"):
        return table_lang
    if _DEVANAGARI.search(phrase) or _HINDI_ROMAN.search(phrase):
        return "hi"
    return "en"


def _classify_full(text: str, names: tuple[str, ...]) -> tuple[str, str, int] | None:
    """(intent, lang, words in the matched phrase) or None."""
    c = canon(text)
    if not c:
        return None
    stripped = _strip_edges(c, names)
    for candidate in dict.fromkeys((stripped, c)):  # filler-stripped first, then as spoken
        for intent, lang, phrases in _TABLES:
            if candidate in phrases:
                return intent, _lang_of(candidate, lang), len(candidate.split())
    return None


def classify_text(text: str, names: tuple[str, ...] = DEFAULT_NAMES) -> tuple[str, str] | None:
    """(intent, lang) when the WHOLE utterance is one known phrase, else None. No side effects."""
    hit = _classify_full(text, names)
    return None if hit is None else (hit[0], hit[1])


def is_stop_phrase(text: str, names: tuple[str, ...] = DEFAULT_NAMES) -> bool:
    hit = classify_text(text, names)
    return hit is not None and hit[0] == "stop"


# ---- replies --------------------------------------------------------------------------------------

_HI_WEEKDAYS = ("सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार")
_EN_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_EN_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September",
              "October", "November", "December")
_HI_MONTHS = ("जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर",
              "नवंबर", "दिसंबर")

_STATIC = {
    "capabilities": {
        "en": "I can answer questions, set reminders, check your calendar and mail, look things up in "
              "your notes, and open apps and files. Say stop any time and I will stop.",
        "hi": "मैं सवालों के जवाब दे सकता हूँ, रिमाइंडर लगा सकता हूँ, आपका कैलेंडर और मेल देख सकता हूँ, "
              "नोट्स में खोज सकता हूँ और ऐप या फ़ाइलें खोल सकता हूँ। रुकवाना हो तो बस कहिए रुको।",
    },
    "thanks": {"en": ("You're welcome.", "Anytime.", "Happy to help."),
               "hi": ("कोई बात नहीं।", "ज़रूर, कभी भी।", "खुशी हुई।")},
    "hello": {"en": ("Hello! How can I help?", "Hi! What can I do for you?"),
              "hi": ("नमस्ते! बताइए, क्या मदद करूँ?", "नमस्ते! कहिए, क्या करना है?")},
}
_VOLUME_TEXT = {
    "volume_up": {"en": "Volume up.", "hi": "आवाज़ बढ़ा दी।"},
    "volume_down": {"en": "Volume down.", "hi": "आवाज़ कम कर दी।"},
    "mute": {"en": "Muted.", "hi": "आवाज़ बंद कर दी।"},
    "unmute": {"en": "Sound is back on.", "hi": "आवाज़ चालू कर दी।"},
}
_NEEDS_OK = {
    "en": "I need your OK on screen to change the volume, so I left it as it is.",
    "hi": "आवाज़ बदलने के लिए स्क्रीन पर आपकी मंज़ूरी चाहिए, इसलिए मैंने कुछ नहीं बदला।",
}
_VOLUME_FAILED = {"en": "I could not change the volume.", "hi": "मैं आवाज़ नहीं बदल पाया।"}
_VOLUME_DECLINED = {"en": "Okay, I left the volume as it is.", "hi": "ठीक है, आवाज़ वैसी ही रहने दी।"}

# intent -> (action id shown to the confirm callback, ControlResult call)
_VOLUME_ACTIONS = {"volume_up", "volume_down", "mute", "unmute"}


@dataclass(frozen=True)
class FastHit:
    intent: str  # time | date | battery | cpu | system_info | volume_up | ... | capabilities | thanks | hello
    reply: str  # what to speak (never empty for a hit)
    lang: str  # "en" | "hi"
    acted: bool = False  # a desktop action really ran


def _hi_time(now: datetime) -> str:
    from .text_norm import hindi_number_words

    h12 = now.hour % 12 or 12
    h = now.hour
    part = "सुबह" if 4 <= h < 12 else "दोपहर" if 12 <= h < 16 else "शाम" if 16 <= h < 20 else "रात"
    if now.minute == 0:
        return f"अभी {part} {hindi_number_words(h12)} बजे हैं।"
    return f"अभी {part} {hindi_number_words(h12)} बजकर {hindi_number_words(now.minute)} मिनट हुए हैं।"


def _en_time(now: datetime) -> str:
    h12 = now.hour % 12 or 12
    suffix = "AM" if now.hour < 12 else "PM"
    return f"It's {h12}:{now.minute:02d} {suffix}."


def _hi_date(now: datetime) -> str:
    from .text_norm import hindi_number_words

    return (f"आज {_HI_WEEKDAYS[now.weekday()]} है, {hindi_number_words(now.day)} "
            f"{_HI_MONTHS[now.month - 1]} {hindi_number_words(now.year)}।")


def _en_date(now: datetime) -> str:
    from num2words import num2words

    return (f"Today is {_EN_WEEKDAYS[now.weekday()]}, {_EN_MONTHS[now.month - 1]} "
            f"{num2words(now.day, lang='en', to='ordinal')}, {num2words(now.year, lang='en', to='year')}.")


# ---- tier-0 system reads (P3-05) -------------------------------------------------------------

#: intents answered from the read-only probes; they never touch the controller or the confirm dialog
_SYSTEM_READS = frozenset({"battery", "cpu", "system_info"})
_CPU_ROWS = 3

_NO_BATTERY = {"en": "This Mac has no battery.",
               "hi": "इस मैक में बैटरी नहीं है।"}
_UNREAD_BATTERY = {"en": "I could not read a battery level on this Mac.",
                   "hi": "इस मैक पर बैटरी का स्तर नहीं पढ़ पाया।"}
_CPU_IDLE = {"en": "The CPU is basically idle right now.",
             "hi": "सीपीयू अभी लगभग खाली है।"}


def _say(value) -> str:
    """A number the way it is spoken: 55.0 -> 55, 55.2 -> 55.2; a bad value says nothing."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return ""
    if math.isnan(num):  # NaN from a damaged probe
        return ""
    num = round(num, 1)
    return str(int(num)) if num == int(num) else f"{num:.1f}"


def _pct(value, lang: str) -> str:
    if lang != "hi":
        return _say(value)
    from .text_norm import hindi_number_words

    try:
        return hindi_number_words(int(round(float(value))))
    except (TypeError, ValueError):
        return _say(value)


def _and(parts: list[str], lang: str) -> str:
    word = "और" if lang == "hi" else "and"
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} {word} {parts[1]}"
    return ", ".join(parts[:-1]) + f", {word} {parts[-1]}"


def _battery_text(battery, lang: str) -> str:
    if not isinstance(battery, dict) or not battery.get("source"):
        return _UNREAD_BATTERY[lang]  # the probe itself failed: say so, never guess a level
    raw = battery.get("percent")
    if raw is None:
        return _NO_BATTERY[lang]  # the Mac answered and reports no battery (a desktop Mac)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not 0 <= float(raw) <= 100:
        return _UNREAD_BATTERY[lang]  # NaN or a charge outside 0-100 is a bad read
    pct = _say(raw)
    charging = battery.get("charging")
    if lang == "hi":
        n = _pct(pct, "hi")
        if charging is True:
            return f"बैटरी {n} प्रतिशत है और चार्ज हो रही है।"
        if charging is False:
            return f"बैटरी {n} प्रतिशत बची है।"
        return f"बैटरी {n} प्रतिशत है।"
    if charging is True:
        return f"Battery is at {pct}% and charging."
    if charging is False:
        return f"Battery is at {pct}%, running on battery power."
    return f"Battery is at {pct}%."


def _cpu_text(data, lang: str) -> str | None:
    rows: list[tuple[str, float]] = []
    for row in (data or {}).get("processes") or []:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        pct = row.get("cpu_percent")
        if not name or isinstance(pct, bool) or not isinstance(pct, (int, float)) or (isinstance(pct, float) and math.isnan(pct)):
            continue
        rows.append((name[:60], float(pct)))
    if not rows:
        return None  # nothing readable: the LLM answers instead of a made-up list
    rows.sort(key=lambda item: -item[1])
    top = rows[:_CPU_ROWS]
    if max(pct for _, pct in top) < 1.0:
        return _CPU_IDLE[lang]
    if lang == "hi":
        parts = [f"{name} {_pct(pct, 'hi')} प्रतिशत" for name, pct in top if pct > 0]
        return f"सबसे ज़्यादा सीपीयू: {_and(parts, 'hi')}।"
    parts = [f"{name} at {_say(pct)} percent" for name, pct in top if pct > 0]
    return f"Most CPU right now: {_and(parts, 'en')}."


def _sysinfo_text(data, lang: str) -> str | None:
    if not isinstance(data, dict):
        return None
    bits: list[str] = []
    if data.get("os"):
        bits.append(str(data["os"]))
    if lang == "en" and data.get("uptime"):
        bits.append(f"up {data['uptime']}")
    cpu = data.get("cpu") if isinstance(data.get("cpu"), dict) else {}
    busy = _say(cpu.get("busy_percent")) if cpu.get("busy_percent") is not None else ""
    if busy:
        bits.append(f"CPU about {busy}% busy" if lang == "en"
                    else f"सीपीयू लगभग {_pct(busy, 'hi')} प्रतिशत")
    memory = data.get("memory") if isinstance(data.get("memory"), dict) else {}
    used = _say(memory.get("used_percent")) if memory.get("used_percent") is not None else ""
    if used:
        bits.append(f"memory {used}% used" if lang == "en"
                    else f"मेमोरी {_pct(used, 'hi')} प्रतिशत इस्तेमाल")
    disk = data.get("disk") if isinstance(data.get("disk"), dict) else {}
    free = _say(disk.get("free_gb")) if disk.get("free_gb") is not None else ""
    if free:
        bits.append(f"{free} GB free on disk" if lang == "en" else f"डिस्क में {_pct(free, 'hi')} जीबी खाली")
    if len(bits) < 2:
        return None  # one lonely field (or none) is not a system report; the LLM answers instead
    return "; ".join(bits) + "." if lang == "en" else ", ".join(bits) + "।"


class FastCancelled(Exception):
    """The kill switch / Stop fired while a fast-path command waited for its confirmation."""


#: intents that Whisper invents out of near-silence ("thank you", "hello"): the strictest clip gate
_PLEASANTRIES = frozenset({"thanks", "hello"})
DEFAULT_MIN_SPEECH_S = 0.5  # thanks / hello: shorter than this is noise, not a greeting
DEFAULT_MIN_SINGLE_S = 0.25  # any other one-word command
DEFAULT_MIN_CONFIDENCE = 0.5  # only checked when the STT reports a confidence


class FastPath:
    """Matches a transcript and answers it locally. Build with `from_config`."""

    def __init__(self, *, names=DEFAULT_NAMES, controller=None, confirm=None, clock=None,
                 volume_step: int = 10, commands: bool = True, stop_words: bool = True, logger=None,
                 min_speech_s: float = DEFAULT_MIN_SPEECH_S, min_single_s: float = DEFAULT_MIN_SINGLE_S,
                 min_confidence: float = DEFAULT_MIN_CONFIDENCE, stop_mishearing=None,
                 system_runner=None, system_reader=None, timers=None):
        self.names = tuple(canon(n) for n in names if canon(n)) or DEFAULT_NAMES
        self.controller = controller  # DesktopController | None (public API only)
        #: confirm(action, detail) -> bool: the UI dialog. None = volume changes are refused.
        self.confirm = confirm
        self._clock = clock or (lambda: datetime.now().astimezone())
        self.volume_step = max(1, min(50, int(volume_step)))
        self.commands = bool(commands)
        self.stop_words = bool(stop_words)
        #: J-32: known STT mis-transcriptions -> stop phrase, used only while a turn or playback is active.
        self.stop_mishearing = _canon_map(stop_mishearing)
        self.logger = logger  # logger(message) | None; the pipeline wires its own
        self.min_speech_s = max(0.0, float(min_speech_s))
        self.min_single_s = max(0.0, float(min_single_s))
        self.min_confidence = max(0.0, min(1.0, float(min_confidence)))
        #: fake command runner for the tier-0 reads (`system_info`'s injectable runner), None = the real one
        self.system_runner = system_runner
        #: (intent) -> ControlResult | None, injects whole fake system info; None = the real read-only probes
        self.system_reader = system_reader
        self.timers = timers  # timers.Timers | None (no reminder store: the model takes timer phrases)
        self._turns = 0

    @classmethod
    def from_config(cls, raw: dict | None, controller=None, confirm=None, clock=None) -> "FastPath | None":
        """None when `fast_path.enabled` is false (the old behaviour: everything goes to the LLM)."""
        raw = raw or {}
        section = raw.get("fast_path")
        if not isinstance(section, dict) or not section.get("enabled", False):
            return None
        names = list(DEFAULT_NAMES)
        app_name = (raw.get("app") or {}).get("name")
        if isinstance(app_name, str) and app_name.strip():
            names.append(app_name.strip().lower())
        extra = section.get("names")
        if isinstance(extra, (list, tuple)):
            names.extend(str(n) for n in extra if str(n).strip())
        try:
            step = int(section.get("volume_step", 10))
        except (TypeError, ValueError):
            step = 10

        def number(key: str, default: float) -> float:
            value = section.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and math.isnan(value)) or value < 0:
                return default
            return float(value)

        timers = None
        tools_cfg = raw.get("tools") or {}
        if tools_cfg.get("enabled", False) and tools_cfg.get("reminders_db"):
            from .timers import Timers

            # the database is opened on the first timer phrase, not here
            timers = Timers(tools_cfg["reminders_db"], clock=clock, names=tuple(names))

        return cls(timers=timers, names=tuple(names), controller=controller, confirm=confirm, clock=clock, volume_step=step,
                   commands=bool(section.get("commands", True)), stop_words=bool(section.get("stop_words", True)),
                   stop_mishearing=section.get("stop_mishearing"),
                   min_speech_s=number("min_speech_s", DEFAULT_MIN_SPEECH_S),
                   min_single_s=number("min_single_s", DEFAULT_MIN_SINGLE_S),
                   min_confidence=number("min_confidence", DEFAULT_MIN_CONFIDENCE))

    # -- pure matching ------------------------------------------------------------------------

    def classify(self, text: str) -> tuple[str, str] | None:
        hit = self._classify(text)
        return None if hit is None else (hit[0], hit[1])

    def _classify(self, text: str) -> tuple[str, str, int] | None:
        hit = _classify_full(text, self.names)
        if hit is None:
            return None
        if hit[0] == "stop":
            return hit if self.stop_words else None
        return hit if self.commands else None

    def is_stop(self, text: str, active: bool = False) -> bool:
        """True when the whole utterance is a stop phrase.

        `active` is True only while a turn or playback is running. A configured
        mishearing ("Bus." for "bas", J-32) counts as a stop only then, and only
        when the mapped phrase is itself a stop phrase.
        """
        hit = self.classify(text)
        if hit is not None and hit[0] == "stop":
            return True
        if not (active and self.stop_words and self.stop_mishearing):
            return False
        phrase = self.stop_mishearing.get(canon(text))
        if phrase is None:
            return False
        hit = _classify_full(phrase, self.names)
        return hit is not None and hit[0] == "stop"

    def _clip_ok(self, intent: str, words: int, duration_s, confidence) -> bool:
        """The clip gate: a short or unsure clip never triggers a pleasantry or a one-word command."""
        gated = intent in _PLEASANTRIES or words == 1
        if not gated:
            return True
        if duration_s is not None:
            need = self.min_speech_s if intent in _PLEASANTRIES else self.min_single_s
            if float(duration_s) < need:
                return False
        if confidence is not None and float(confidence) < self.min_confidence:
            return False
        return True

    def _log(self, message: str) -> None:
        if self.logger is not None:
            try:
                self.logger(message)
            except Exception:  # noqa: BLE001 - logging never breaks a turn
                pass

    # -- acting ---------------------------------------------------------------------------------

    def handle(self, text: str, *, duration_s: float | None = None, confidence: float | None = None,
               cancelled=None) -> FastHit | None:
        """The local answer for a non-stop command, or None (the LLM takes the turn).

        Never raises (a failure is logged by type and returns None) except `FastCancelled`.
        `duration_s` / `confidence` describe the clip the text came from (None = unknown, not gated).
        `cancelled()` is polled after the confirmation dialog.
        """
        try:
            return self._handle(text, duration_s, confidence, cancelled)
        except FastCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - the LLM answers instead; one broken table never fails a turn
            self._log(f"fast_path: {type(exc).__name__} while answering; falling back to the LLM")
            return None

    def _handle(self, text: str, duration_s, confidence, cancelled) -> FastHit | None:
        if self.timers is not None and self.commands:
            timer = self.timers.handle(text)
            if timer is not None:
                return FastHit("timer", timer.text, timer.lang)
        hit = self._classify(text)
        if hit is None or hit[0] == "stop":
            return None
        intent, lang, words = hit
        if not self._clip_ok(intent, words, duration_s, confidence):
            self._log(f"fast_path: {intent!r} ignored (clip too short or unsure); the LLM decides")
            return None
        if intent == "time":
            now = self._clock()
            return FastHit(intent, _hi_time(now) if lang == "hi" else _en_time(now), lang)
        if intent == "date":
            now = self._clock()
            return FastHit(intent, _hi_date(now) if lang == "hi" else _en_date(now), lang)
        if intent in _SYSTEM_READS:
            return self._system(intent, lang)
        if intent in _VOLUME_ACTIONS:
            return self._volume(intent, lang, cancelled)
        options = _STATIC[intent][lang]
        if isinstance(options, tuple):
            self._turns += 1
            return FastHit(intent, options[self._turns % len(options)], lang)
        return FastHit(intent, options, lang)

    def _read_system(self, intent: str):
        """One tier-0 read: the injected reader, else the real read-only probes. Never a mutation."""
        if self.system_reader is not None:
            return self.system_reader(intent)
        from . import system_info as si

        if intent == "cpu":
            return si.top_processes(self.system_runner, by="cpu", limit=_CPU_ROWS)
        return si.system_info(runner=self.system_runner)

    def _system(self, intent: str, lang: str) -> "FastHit | None":
        result = self._read_system(intent)
        if result is None or not getattr(result, "ok", False):
            return None  # a read that failed is the LLM's turn, never a guess
        data = getattr(result, "data", None) or {}
        if intent == "battery":
            return FastHit(intent, _battery_text(data.get("battery"), lang), lang)
        text = _cpu_text(data, lang) if intent == "cpu" else _sysinfo_text(data, lang)
        return None if text is None else FastHit(intent, text, lang)

    def _volume(self, intent: str, lang: str, cancelled=None) -> FastHit:
        controller = self.controller
        detail = {"volume_up": f"volume up {self.volume_step} points", "volume_down":
                  f"volume down {self.volume_step} points", "mute": "mute the sound",
                  "unmute": "turn the sound back on"}[intent]
        action = "mute_set" if intent in ("mute", "unmute") else "volume_step"
        if controller is None or self.confirm is None:
            return FastHit(intent, _NEEDS_OK[lang], lang)
        try:
            allowed = self.confirm(action, detail) is True
        except Exception:  # noqa: BLE001 - a broken dialog must never run the action
            allowed = False
        if not allowed:
            return FastHit(intent, _VOLUME_DECLINED[lang], lang)
        if cancelled is not None and cancelled():
            raise FastCancelled("stopped while the volume dialog was open")  # Esc twice during the dialog
        try:
            if intent == "mute":
                result = controller.mute_set(True, confirmed=True)
            elif intent == "unmute":
                result = controller.mute_set(False, confirmed=True)
            else:
                step = self.volume_step if intent == "volume_up" else -self.volume_step
                result = controller.volume_step(step, confirmed=True)
        except Exception:  # noqa: BLE001 - the answer is spoken, never raised into the turn
            return FastHit(intent, _VOLUME_FAILED[lang], lang)
        if getattr(result, "ok", False):
            return FastHit(intent, _VOLUME_TEXT[intent][lang], lang, acted=True)
        return FastHit(intent, _VOLUME_FAILED[lang], lang)
