"""Named countdown timers (C-OT-06b): no model needed for the common phrases.

A timer is a row of the reminder store with ``kind='timer'`` (``text`` is its name),
so it survives a restart and the one `ReminderPoller` fires it. `parse` reads a WHOLE
utterance in English, Hindi or mixed Hinglish; anything extra is left to the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from .fast_path import DEFAULT_NAMES, _strip_edges, canon
from .reminders import Reminder, ReminderStore, to_local_naive

MAX_SECONDS = 24 * 3600
FOLLOW_UP_S = 30  # how long "which one?" waits for the answer
MAX_NAME_WORDS = 3


@dataclass(frozen=True)
class TimerCommand:
    action: str  # "set" | "status" | "cancel"
    seconds: int = 0
    name: str = ""
    all: bool = False
    explicit: bool = True  # False: "how long is left?", which only means a timer while one runs
    lang: str = "en"


@dataclass(frozen=True)
class TimerReply:
    text: str
    lang: str = "en"


_NUMBERS: dict[str, float] = {}
for _index, _group in enumerate((
    "zero", "one a an ek एक", "two do दो", "three teen तीन", "four char chaar चार",
    "five paanch panch पांच पाँच", "six chhe che chhah छह छः", "seven saat सात", "eight aath आठ",
    "nine nau नौ", "ten das dus दस", "eleven gyarah ग्यारह", "twelve barah baarah बारह", "thirteen terah तेरह",
    "fourteen chaudah चौदह", "fifteen pandrah पंद्रह", "sixteen solah सोलह", "seventeen satrah सत्रह",
    "eighteen atharah अठारह", "nineteen unnis उन्नीस", "twenty bees बीस",
)):
    for _word in _group.split():
        _NUMBERS[canon(_word)] = _index
for _value, _group in ((25, "pachees pacchis पच्चीस"), (30, "thirty tees तीस"), (40, "forty chalis चालीस"),
                       (45, "paintalis पैंतालीस"), (50, "fifty pachas पचास"), (60, "sixty saath साठ"),
                       (90, "ninety nabbe नब्बे"), (1.5, "dedh डेढ़"), (2.5, "dhai dhaai ढाई"),
                       (0.5, "half aadha aadhe आधा आधे"), (1.25, "sawa सवा")):
    for _word in _group.split():
        _NUMBERS[canon(_word)] = _value

_UNITS: dict[str, int] = {}
for _value, _group in ((1, "second seconds sec secs सेकंड सेकेंड"),
                       (60, "minute minutes min mins minat मिनट मिनिट"),
                       (3600, "hour hours hr hrs ghanta ghante ghanton घंटा घंटे")):
    for _word in _group.split():
        _UNITS[canon(_word)] = _value
_JOINERS = frozenset(canon(w) for w in ("and", "aur", "और"))


def _alternation(words) -> str:
    return "(?:" + "|".join(sorted((re.escape(w) for w in words), key=len, reverse=True)) + ")"


_DUR_TOKEN = rf"(?:\d+|{_alternation({*_NUMBERS, *_UNITS, *_JOINERS, 'point', 'saade', 'साढे'})})"
_DUR = rf"(?P<dur>{_DUR_TOKEN}(?: {_DUR_TOKEN})*)"


def parse_duration(text: str) -> int | None:
    """Seconds in "10 minutes", "an hour and a half", "dedh ghanta", "1 point 5 hours"; else None."""
    tokens = text.split()
    total, number, last_unit, i = 0.0, None, 0, 0
    while i < len(tokens):
        word = tokens[i]
        if word.isdigit():
            value = float(int(word))
            if tokens[i + 1:i + 2] == ["point"] and i + 2 < len(tokens) and tokens[i + 2].isdigit():
                value += float(f"0.{int(tokens[i + 2])}")
                i += 2
            number = value if number is None else number + value
        elif word in ("saade", "साढे"):
            number = 0.5
        elif word in _NUMBERS:
            value = _NUMBERS[word]
            if number is None:
                number = value
            elif word in ("a", "an"):
                pass  # "half an hour", "and a half"
            elif number == 1 and tokens[i - 1] in ("a", "an"):
                number = value  # "a half"
            else:
                number += value  # "twenty five", "saade teen"
        elif word in _UNITS:
            if number is None:
                return None
            last_unit = _UNITS[word]
            total += number * last_unit
            number = None
        elif word in _JOINERS:
            # "an hour and a half": the half belongs to the unit just read
            rest = [t for t in tokens[i + 1:] if t not in ("a", "an")]
            if rest == ["half"] and last_unit:
                return int(total + last_unit / 2)
        else:
            return None
        i += 1
    if number is not None or total <= 0:
        return None
    return int(total)


# ---- phrase templates (own wording) ---------------------------------------------------------

_NAME = r"(?P<name>[^ ]+(?: [^ ]+){0,2}?)"
_ASK = r"(?:(?:can|could|will) you )?"
_MAKE = r"(?:set|start|put|create|add)(?: me)?(?: up)?(?: a| an| the)?(?: new)?"
_T = r"(?:timer|टाइमर)"
_VERB = (r"(?:lagao|lagado|laga do|lagana|lagaiye|laga dijiye|set|set karo|set kar do|set kar|chalu karo|chalu kar do|"
         r"start|start karo|start kar do|लगाओ|लगा दो|लगा दीजिए|लगाइए|सेट करो|सेट कर दो|चालू करो|शुरू करो|शुरू कर दो)")
_KA = r"(?:ka|ke liye|का|के लिए)"

_SET = tuple(re.compile(p) for p in (
    rf"{_ASK}(?:{_MAKE} )?(?:{_NAME} )?{_T} (?:for |of )?{_DUR}(?: (?:called|named|for) (?P<name2>.+))?",
    rf"{_ASK}(?:{_MAKE} )?{_DUR} (?:{_NAME} )??{_T}(?: (?:called|named|for) (?P<name2>.+))?",
    rf"(?:{_NAME} (?:{_KA} )?)??{_DUR} (?:{_KA} )?(?:{_NAME.replace('name', 'name2')} (?:{_KA} )?)??{_T} (?:{_KA} )?{_VERB}",
    rf"(?:{_NAME} (?:{_KA} )?)??{_T} {_DUR} (?:{_KA} )?{_VERB}",
    rf"(?:{_NAME} (?:{_KA} )?)??{_DUR} (?:{_KA} )?{_T} (?:{_KA} )?{_VERB}",
    rf"(?:{_NAME} (?:{_KA} )?)??{_T} {_VERB} {_DUR}(?: {_KA})?",
))

_CANCEL_EN = r"(?:cancel|stop|delete|remove|clear|end|dismiss)"
_CANCEL_HI = (r"(?:band karo|band kar do|band kijiye|cancel|cancel karo|cancel kar do|hatao|hata do|rok do|roko|"
              r"बंद करो|बंद कर दो|कैंसल करो|कैंसल कर दो|हटाओ|हटा दो|रोक दो|रोको)")
_ALL = r"(?P<all>all|all the|all my|both|both the|sab|sabhi|saare|सब|सभी|सारे)"
_CANCEL = tuple(re.compile(p) for p in (
    rf"{_ASK}{_CANCEL_EN} {_ALL} ?(?:timers?|टाइमर)",
    rf"{_ASK}{_CANCEL_EN} (?:the |my |this |that )?(?:{_NAME} )??timers?(?: for {_DUR})?",
    rf"{_ALL} {_T}s? {_CANCEL_HI}",
    rf"(?:{_NAME} (?:{_KA} |wala |वाला )?)??{_T} (?:ko )?{_CANCEL_HI}",
))

_LEFT = r"(?:left|remaining)"
_ON = r"(?:on|for|in) (?:the |my )?"
_BACHA = r"(?:bacha|bachi|bache|baki|baaki|बचा|बची|बचे|बाकी)"
_TIME = r"(?:time|samay|waqt|der|टाइम|समय|वक्त|देर)"
_HAI = r"(?: (?:hai|hain|है|हैं))?"
# the second item says whether the words name a timer: without that, they need a running timer
_STATUS = tuple((re.compile(p), explicit) for p, explicit in (
    (rf"how (?:long|much time|much longer) (?:is )?(?:{_LEFT} )?{_ON}(?:{_NAME} )??{_T}", True),
    (rf"how (?:long|much time) (?:is )?(?:there )?{_LEFT}", False),
    (rf"(?:time {_LEFT}|how much longer)", False),
    (rf"(?:check |show |list )?(?:the |my )?(?:{_NAME} )??{_T}s?(?: status)?", True),
    (rf"(?:what|which) timers (?:are |do i have )?(?:running|set|on)?", True),
    (rf"(?:{_NAME} )??{_T} (?:(?:mein|me|pe|par|में|पर) )?(?:kitna|kitni|कितना|कितनी)(?: {_TIME})? {_BACHA}{_HAI}", True),
    (rf"(?:kitna|kitni|कितना|कितनी) {_TIME} {_BACHA}{_HAI}", False),
))

_HINDI = re.compile(r"[ऀ-ॿ]|\b(?:ka|ke|ko|karo|kar|do|lagao|lagado|laga|lagana|lagaiye|hatao|hata|band|bacha|bachi|bache|"
                    r"baki|baaki|kitna|kitni|hai|sab|saare|sabhi|roko|rok|wala)\b")
_RESERVED = frozenset({"a", "an", "the", "my", "new", "this", "that", "timer", "timers", "टाइमर", "for", "of",
                       "set", "start", "put", "create", "add", "cancel", "stop", "delete", "remove", "clear", "end",
                       "what", "check", "show", "list", "ka", "ke", "liye"})


def _normalise(text: str, names: tuple[str, ...]) -> str:
    t = re.sub(r"(\d)\.(\d)", r"\1 point \2", str(text or ""))
    t = re.sub(r"(\d)(?=[A-Za-z])", r"\1 ", t)
    return _strip_edges(canon(t), names)


def _name_of(match) -> str | None:
    """The captured name, "" when there is none, None when the words cannot be a name."""
    groups = match.groupdict()
    name = groups.get("name") or groups.get("name2") or ""
    words = name.split()
    if len(words) > MAX_NAME_WORDS or any(w in _RESERVED for w in words):
        return None
    return name


def parse(text: str, names: tuple[str, ...] = DEFAULT_NAMES) -> TimerCommand | None:
    t = _normalise(text, names)
    if not t:
        return None
    lang = "hi" if _HINDI.search(t) else "en"
    for pattern in _SET:
        m = pattern.fullmatch(t)
        if m:
            seconds, name = parse_duration(m.group("dur")), _name_of(m)
            if seconds and seconds <= MAX_SECONDS and name is not None:
                return TimerCommand("set", seconds=seconds, name=name, lang=lang)
    for pattern in _CANCEL:
        m = pattern.fullmatch(t)
        if m:
            name = _name_of(m)
            if m.groupdict().get("dur"):
                seconds = parse_duration(m.group("dur"))
                name = _duration_name(seconds) if seconds else None
            if name is not None:
                return TimerCommand("cancel", name=name, all=bool(m.groupdict().get("all")), lang=lang)
    for pattern, explicit in _STATUS:
        m = pattern.fullmatch(t)
        if m:
            name = _name_of(m)
            if name is not None:
                return TimerCommand("status", name=name, explicit=explicit, lang=lang)
    return None


# ---- wording --------------------------------------------------------------------------------


def _duration_name(seconds: int) -> str:
    """The name of an unnamed timer: "10 minute", "1 hour 30 minute"."""
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return " ".join(f"{n} {unit}" for n, unit in ((hours, "hour"), (minutes, "minute"), (secs, "second")) if n)


def spoken_duration(seconds: int, lang: str = "en") -> str:
    hours, rest = divmod(max(0, int(seconds)), 3600)
    minutes, secs = divmod(rest, 60)
    parts = []
    for n, en, hi in ((hours, "hour", "घंटे"), (minutes, "minute", "मिनट"), (secs, "second", "सेकंड")):
        if n:
            parts.append(f"{n} {hi}" if lang == "hi" else f"{n} {en}{'' if n == 1 else 's'}")
    return " ".join(parts) or ("0 सेकंड" if lang == "hi" else "0 seconds")


class Timers:
    """Set, read and cancel timers in the reminder store. Give `store` or `db_path` (opened on first use)."""

    def __init__(self, db_path=None, *, store: ReminderStore | None = None, clock=None,
                 names: tuple[str, ...] = DEFAULT_NAMES):
        self._path = db_path
        self._store = store
        self._clock = clock or datetime.now
        self.names = tuple(canon(n) for n in names if canon(n)) or DEFAULT_NAMES
        self._pending: tuple[datetime, tuple[int, ...], str] | None = None  # (expiry, ids, lang)

    def _now(self) -> datetime:
        return to_local_naive(self._clock())

    def _open(self) -> ReminderStore:
        if self._store is None:
            self._store = ReminderStore(self._path)
        return self._store

    def running(self) -> list[Reminder]:
        return [r for r in self._open().list_pending() if r.kind == "timer"]

    def _left(self, timer: Reminder) -> int:
        return max(0, round((datetime.fromisoformat(timer.fire_at) - self._now()).total_seconds()))

    def _matching(self, name: str, timers: list[Reminder]) -> list[Reminder]:
        wanted = canon(name)
        exact = [t for t in timers if canon(t.text) == wanted]
        return exact or [t for t in timers if f" {wanted} " in f" {canon(t.text)} "]

    def add(self, seconds: int, name: str = "") -> Reminder:
        seconds = int(seconds)
        if not 0 < seconds <= MAX_SECONDS:
            raise ValueError("a timer must be between 1 second and 24 hours")
        base = " ".join(str(name or "").split())[:40] or _duration_name(seconds)
        taken = {t.text for t in self.running()}
        label, n = base, 2
        while label in taken:
            label, n = f"{base} {n}", n + 1
        when = self._now() + timedelta(seconds=seconds)
        rid = self._open().add(label, when, kind="timer")
        return Reminder(rid, label, when.isoformat(), "once", None, "pending", None, "timer")

    def _cancel(self, timers: list[Reminder]) -> None:
        for timer in timers:
            self._open().cancel(timer.id)

    def _listing(self, timers: list[Reminder], lang: str) -> str:
        left = "बचे" if lang == "hi" else "left"
        return ", ".join(f"{t.text} ({spoken_duration(self._left(t), lang)} {left})" for t in timers)

    # -- phrases ------------------------------------------------------------------------------

    def handle(self, text: str) -> TimerReply | None:
        """The reply to a timer phrase, or None when it is not one (the model takes it)."""
        follow = self._follow_up(text)
        if follow is not None:
            return follow
        cmd = parse(text, self.names)
        if cmd is None:
            return None
        lang = cmd.lang
        hi = lang == "hi"
        if cmd.action == "set":
            timer = self.add(cmd.seconds, cmd.name)
            took = spoken_duration(cmd.seconds, lang)
            label = f"{cmd.name} " if cmd.name else ""
            said = f"{took} का {label}टाइमर लगा दिया।" if hi else (
                f"Timer {timer.text} set for {took}." if cmd.name else f"Timer set for {took}.")
            return TimerReply(said, lang)
        timers = self.running()
        if not timers:
            if not cmd.explicit:
                return None
            return TimerReply("कोई टाइमर नहीं चल रहा।" if hi else "No timer is running.", lang)
        picked = self._matching(cmd.name, timers) if cmd.name else timers
        if not picked:
            listing = self._listing(timers, lang)
            return TimerReply(f"{cmd.name} नाम का टाइमर नहीं है। चल रहे हैं: {listing}।" if hi
                              else f"There is no {cmd.name} timer. Running: {listing}.", lang)
        if cmd.action == "status":
            return TimerReply(self._status_text(picked, lang), lang)
        if cmd.all:
            self._cancel(timers)
            return TimerReply(f"{len(timers)} टाइमर बंद कर दिए।" if hi
                              else f"Cancelled {len(timers)} timer{'' if len(timers) == 1 else 's'}.", lang)
        if len(picked) > 1:
            self._pending = (self._now() + timedelta(seconds=FOLLOW_UP_S), tuple(t.id for t in picked), lang)
            listing = self._listing(picked, lang)
            return TimerReply(f"कौन सा टाइमर बंद करूँ: {listing}?" if hi
                              else f"Which one should I cancel: {listing}?", lang)
        return self._cancelled_one(picked[0], lang)

    def _cancelled_one(self, timer: Reminder, lang: str) -> TimerReply:
        self._cancel([timer])
        return TimerReply(f"{timer.text} टाइमर बंद कर दिया।" if lang == "hi"
                          else f"Cancelled the {timer.text} timer.", lang)

    def _status_text(self, timers: list[Reminder], lang: str) -> str:
        if len(timers) == 1:
            left = spoken_duration(self._left(timers[0]), lang)
            return (f"{timers[0].text} टाइमर में {left} बचे हैं।" if lang == "hi"
                    else f"{left} left on the {timers[0].text} timer.")
        listing = self._listing(timers, lang)
        return f"चल रहे टाइमर: {listing}।" if lang == "hi" else f"Timers running: {listing}."

    def _follow_up(self, text: str) -> TimerReply | None:
        """The answer to "which one?": a name, "the pasta one", "all". Anything else drops the question."""
        if self._pending is None:
            return None
        expiry, ids, lang = self._pending
        self._pending = None
        if self._now() > expiry:
            return None
        said = _normalise(text, self.names)
        said = re.sub(r"^(?:the )", "", said)
        said = re.sub(r" (?:one|timer|wala|वाला|टाइमर)$", "", said)
        timers = [t for t in self.running() if t.id in ids]
        if said in ("all", "both", "all of them", "sab", "dono", "सब", "दोनों"):
            self._cancel(timers)
            return TimerReply(f"{len(timers)} टाइमर बंद कर दिए।" if lang == "hi"
                              else f"Cancelled {len(timers)} timers.", lang)
        hits = [t for t in timers if canon(t.text) == said]
        return self._cancelled_one(hits[0], lang) if len(hits) == 1 else None

    # -- model tools --------------------------------------------------------------------------

    def tool_specs(self) -> list:
        from .tool_spec import ToolSpec

        def set_timer(hours: float = 0, minutes: float = 0, seconds: float = 0, name: str = "") -> str:
            try:
                timer = self.add(round(float(hours) * 3600 + float(minutes) * 60 + float(seconds)), name)
            except (TypeError, ValueError, OverflowError) as exc:
                return f"error: {exc}"
            return f"timer '{timer.text}' set for {spoken_duration(self._left(timer))}"

        def timer_status(name: str = "") -> str:
            timers = self.running()
            if name:
                timers = self._matching(name, timers)
            return self._status_text(timers, "en") if timers else "no matching timer is running"

        def cancel_timer(name: str = "", all: bool = False) -> str:  # noqa: A002 - the model's argument name
            timers = self.running()
            if name and all is not True:
                timers = self._matching(name, timers)
            if not timers:
                return "no matching timer is running"
            if len(timers) > 1 and all is not True:
                return (f"several timers are running: {self._listing(timers, 'en')}. "
                        "Ask the user which one. Nothing was cancelled.")
            self._cancel(timers)
            return "cancelled timer(s): " + ", ".join(t.text for t in timers)

        number = {"type": "number"}
        return [
            ToolSpec(
                name="set_timer",
                description="Start a countdown timer (e.g. minutes=10). Give a name when the user says one. "
                            "For a date or clock time use add_reminder instead.",
                parameters={"type": "object", "properties": {
                    "hours": number, "minutes": number, "seconds": number, "name": {"type": "string"}}},
                handler=set_timer,
            ),
            ToolSpec(
                name="timer_status",
                description="How much time is left on the running timers.",
                parameters={"type": "object", "properties": {"name": {"type": "string"}}},
                handler=timer_status,
                read_only=True,
            ),
            ToolSpec(
                name="cancel_timer",
                description="Cancel a running timer by name. If several match and the user did not say which, ask.",
                parameters={"type": "object", "properties": {
                    "name": {"type": "string"}, "all": {"type": "boolean"}}},
                handler=cancel_timer,
            ),
        ]
