"""Spoken-form normalisation for TTS text (Lane V, row 2366).

Turns what is written (``₹1,50,000``, ``16/12/2026``, ``10:30``, ``UPI``) into
what should be said, in Hindi (Devanagari words) or English. It runs on the
text sent to the synthesizer only, never on the transcript the user sees.

Own implementation: ``num2words`` has no Hindi, and its English output is used
only for the small English number cases below. Everything is pure and
deterministic; no model, no I/O.
"""

from __future__ import annotations

import re

from num2words import num2words

__all__ = [
    "apply_hindi_overrides",
    "english_number_words",
    "hindi_number_words",
    "normalize_for_speech",
]

_HI_UNDER_100 = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस "
    "पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस "
    "सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ "
    "बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर "
    "छिहत्तर सतहत्तर अठहत्तर उनासी अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी "
    "नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पंचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे"
).split()
assert len(_HI_UNDER_100) == 100

_HI_MONTHS = (
    "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर"
).split()
_EN_MONTHS = (
    "January February March April May June July August September October November December"
).split()

_HI_LETTERS = {
    "A": "ए", "B": "बी", "C": "सी", "D": "डी", "E": "ई", "F": "एफ़", "G": "जी", "H": "एच",
    "I": "आई", "J": "जे", "K": "के", "L": "एल", "M": "एम", "N": "एन", "O": "ओ", "P": "पी",
    "Q": "क्यू", "R": "आर", "S": "एस", "T": "टी", "U": "यू", "V": "वी", "W": "डब्ल्यू",
    "X": "एक्स", "Y": "वाई", "Z": "ज़ेड",
}

#: All-caps tokens that are said as words, not spelled out.
_SAY_AS_WORD = frozenset(
    {"OK", "NASA", "NATO", "PIN", "SIM", "RAM", "ISRO", "LASER", "WIFI", "COVID", "UNESCO", "ASAP", "AM", "PM"}
)

_EN_DIGITS = "zero one two three four five six seven eight nine".split()
_HI_DIGITS = "शून्य एक दो तीन चार पाँच छह सात आठ नौ".split()


def hindi_number_words(n: int) -> str:
    """Hindi (Indian grouping: hazaar/lakh/crore) words for a non-negative integer."""
    n = int(n)
    if n < 0:
        return "ऋण " + hindi_number_words(-n)
    if n < 100:
        return _HI_UNDER_100[n]
    parts: list[str] = []
    for unit, word in ((10**7, "करोड़"), (10**5, "लाख"), (10**3, "हज़ार")):
        count, n = divmod(n, unit)
        if count:
            # Lakh/hazaar counts are below 100; crore may be larger and recurses.
            parts.append(f"{hindi_number_words(count)} {word}")
    count, n = divmod(n, 100)
    if count:
        parts.append(f"{_HI_UNDER_100[count]} सौ")
    if n:
        parts.append(_HI_UNDER_100[n])
    return " ".join(parts)


def english_number_words(n: int) -> str:
    """English words using lakh/crore for 1,00,000 and above, else plain num2words."""
    n = int(n)
    if n < 100000:
        return num2words(n, lang="en").replace(" and ", " ")
    parts: list[str] = []
    for unit, word in ((10**7, "crore"), (10**5, "lakh")):
        count, n = divmod(n, unit)
        if count:
            parts.append(f"{english_number_words(count)} {word}")
    if n:
        parts.append(num2words(n, lang="en").replace(" and ", " "))
    return " ".join(parts)


def _words(n: int, lang: str) -> str:
    return hindi_number_words(n) if lang == "hi" else english_number_words(n)


def _digits_spoken(digits: str, lang: str) -> str:
    table = _HI_DIGITS if lang == "hi" else _EN_DIGITS
    return " ".join(table[int(d)] for d in digits)


def _num(token: str) -> int:
    return int(token.replace(",", ""))


_MONEY = re.compile(
    r"(?P<cur>₹|Rs\.?|INR|\$)\s*(?P<amt>\d[\d,]{0,29})(?:\.(?P<frac>\d{1,2}))?(?![\d])", re.IGNORECASE
)
_DATE_SLASH = re.compile(r"(?<![\d/.-])(\d{1,2})[/-](\d{1,2})[/-](\d{4})(?![\d/])")
_DATE_TEXT = re.compile(r"(?<![\d])(\d{1,2})\s+(" + "|".join(_EN_MONTHS) + r")\s+(\d{4})(?![\d])")
_TIME = re.compile(
    r"(?<![\d:.])(\d{1,2}):(\d{2})(?![\d:])(?:\s?(am|pm|AM|PM|a\.m\.|p\.m\.)(?![\w]))?"
    # "5:30 बजे": the spoken form already says बजे, so a written one right after is absorbed.
    r"(?P<baje>\s+बजे(?![\wऀ-ॿ]))?"
)
_PERCENT = re.compile(r"(?<![\w.])(\d{1,15}(?:,\d{1,3}){0,6})(?:\.(\d{1,15}))?\s?%")
_DECIMAL = re.compile(r"(?<![\w.,])(\d{1,30})\.(\d{1,30})(?![\w.]*\d)")
_LONG_DIGITS = re.compile(r"(?<![\d.,])(?:0\d{5,29}|\d{10,30})(?![\d,])")
# A code read out to someone (OTP 482910, PIN 4821, account number ...) is said digit by digit.
_CODE_DIGITS = re.compile(
    r"(?i)\b(?P<kw>otp|pin|code|number|no\.?|ओटीपी|पिन|कोड|नंबर|नम्बर)(?P<sep>\s*(?:is|are|=|[:#-])?\s*)(?P<d>\d{4,9})(?![\d,.])"
)
_INDIAN_GROUPED = re.compile(r"(?<![\d.,])(\d{1,2}(?:,\d{2})+,\d{3})(?![\d,])")
_INT = re.compile(r"(?<![\w.,])(\d[\d,]{0,29})(?![\w]|[.,]\d)")
_ACRONYM = re.compile(r"(?<![\w])([A-Z]{2,5})(?![\w])")


def _date_words(day: int, month: int, year: int, lang: str, month_first: bool = False) -> str:
    if lang == "hi":
        return f"{hindi_number_words(day)} {_HI_MONTHS[month - 1]} {hindi_number_words(year)}"
    ordinal = num2words(day, lang="en", to="ordinal")
    year_words = num2words(year, lang="en", to="year")
    if month_first:
        return f"{_EN_MONTHS[month - 1]} {ordinal}, {year_words}"
    return f"{ordinal} of {_EN_MONTHS[month - 1]}, {year_words}"


DATE_ORDERS = ("auto", "dmy", "mdy")


def _slash_date(a: int, b: int, order: str, lang: str) -> tuple[int, int, bool] | None:
    """(day, month, month_first) for the written `a/b/yyyy`, or None when it is not a date.

    A part above 12 can only be the day and decides the order whatever `order` says.
    `auto` reads English month-first (en-US) and Hindi day-first (India).
    """
    if a > 12 and b > 12:
        return None
    if a > 12:
        day, month, mdy = a, b, False
    elif b > 12:
        day, month, mdy = b, a, True
    else:
        mdy = order == "mdy" or (order == "auto" and lang == "en")
        day, month = (b, a) if mdy else (a, b)
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return day, month, mdy and lang == "en"


def _time_words(hour: int, minute: int, suffix: str | None, lang: str) -> str:
    sfx = (suffix or "").lower().replace(".", "")
    if lang == "hi":
        base = hindi_number_words(hour)
        if minute == 0:
            text = f"{base} बजे"
        else:
            text = f"{base} बजकर {hindi_number_words(minute)} मिनट"
        if sfx == "am":
            return f"सुबह {text}"
        if sfx == "pm":
            return f"शाम {text}" if hour >= 4 and hour < 12 else f"दोपहर {text}"
        return text
    base = num2words(hour, lang="en")
    if minute == 0:
        text = base if sfx else f"{base} o'clock"
    elif minute < 10:
        text = f"{base} oh {num2words(minute, lang='en')}"
    else:
        text = f"{base} {num2words(minute, lang='en').replace('-', ' ')}"
    if sfx in ("am", "pm"):
        text += f" {sfx[0].upper()} M"
    return text.replace(" and ", " ")


#: Longer input is returned as written: normalising it is pointless for one sentence and costs time.
#: Related cap: `lang_route.MAX_UTTERANCE_CHARS` (20,000) is the most text of ONE reply that is spoken;
#: the rest is cut for speech only (the transcript keeps it).
MAX_NORM_CHARS = 2000


def normalize_for_speech(text: str, lang: str, date_order: str = "auto") -> str:
    """The spoken form of `text` for lang "hi" (Hindi words) or "en" (English).

    `date_order` reads `03/04/2026`: "auto" (English month-first, Hindi day-first), "dmy" or "mdy".
    Never raises: input over `MAX_NORM_CHARS`, or text that makes a number conversion fail
    (huge digit runs), comes back as written.
    """
    if not text or len(text) > MAX_NORM_CHARS:
        return text
    order = date_order if date_order in DATE_ORDERS else "auto"
    try:
        return _normalize(text, lang, order)
    except (ValueError, OverflowError, RecursionError):
        return text


def _normalize(text: str, lang: str, order: str = "auto") -> str:
    lang = "hi" if lang == "hi" else "en"
    out = text

    def date_slash(m: re.Match) -> str:
        parsed = _slash_date(int(m.group(1)), int(m.group(2)), order, lang)
        if parsed is None:
            return m.group(0)
        day, month, month_first = parsed
        return _date_words(day, month, int(m.group(3)), lang, month_first)

    out = _DATE_SLASH.sub(date_slash, out)
    if lang == "hi":
        out = _DATE_TEXT.sub(
            lambda m: _date_words(int(m.group(1)), _EN_MONTHS.index(m.group(2)) + 1, int(m.group(3)), "hi"),
            out,
        )

    def time_sub(m: re.Match) -> str:
        h, mi = int(m.group(1)), int(m.group(2))
        if h > 24 or mi > 59:
            return m.group(0)
        spoken = _time_words(h, mi, m.group(3), lang)
        if m.group("baje") and lang != "hi":
            spoken += " बजे"  # not a Hindi sentence: leave the written word alone
        return spoken

    out = _TIME.sub(time_sub, out)

    def money(m: re.Match) -> str:
        cur = m.group("cur").lower()
        amount = _num(m.group("amt"))
        dollars = cur == "$"
        if lang == "hi":
            unit = "डॉलर" if dollars else "रुपये"
        else:
            unit = "dollars" if dollars else "rupees"
        spoken = f"{_words(amount, lang)} {unit}"
        if m.group("frac"):
            frac = m.group("frac").ljust(2, "0")
            if int(frac):
                small = "सेंट" if dollars else "पैसे"
                small_en = "cents" if dollars else "paise"
                spoken += f" {_words(int(frac), lang)} {small if lang == 'hi' else small_en}"
        return spoken

    out = _MONEY.sub(money, out)

    def percent(m: re.Match) -> str:
        whole = _words(_num(m.group(1)), lang)
        if m.group(2):
            point = "दशमलव" if lang == "hi" else "point"
            whole += f" {point} {_digits_spoken(m.group(2), lang)}"
        return f"{whole} {'प्रतिशत' if lang == 'hi' else 'percent'}"

    out = _PERCENT.sub(percent, out)

    out = _LONG_DIGITS.sub(lambda m: _digits_spoken(m.group(0), lang), out)
    out = _CODE_DIGITS.sub(
        lambda m: f"{m.group('kw')}{m.group('sep')}{_digits_spoken(m.group('d'), lang)}", out
    )
    out = _INDIAN_GROUPED.sub(lambda m: _words(_num(m.group(1)), lang), out)

    if lang == "hi":
        out = _DECIMAL.sub(
            lambda m: f"{hindi_number_words(int(m.group(1)))} दशमलव {_digits_spoken(m.group(2), 'hi')}",
            out,
        )
        out = _INT.sub(lambda m: hindi_number_words(_num(m.group(1))), out)

    def acronym(m: re.Match) -> str:
        token = m.group(1)
        if token in _SAY_AS_WORD:
            return token
        if lang == "hi":
            return " ".join(_HI_LETTERS[c] for c in token)
        return " ".join(token)

    out = _ACRONYM.sub(acronym, out)
    return out


_NOT_WORD = r"\wऀ-ॣ०-ॿ"


def apply_hindi_overrides(text: str, table: dict | None) -> str:
    """Whole-word respelling that is safe for Devanagari (matras count as word characters).

    Latin keys match any case; a blank key or value is ignored (a blank value would
    delete the word). The table is config, never code (J-37).
    """
    clean = {
        k.strip().lower(): v.strip() for k, v in (table or {}).items()
        if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip()
    }
    if not text or not clean:
        return text
    keys = sorted(clean, key=len, reverse=True)
    pattern = re.compile(
        rf"(?<![{_NOT_WORD}])(?:" + "|".join(re.escape(k) for k in keys) + rf")(?![{_NOT_WORD}])",
        re.IGNORECASE,
    )
    return pattern.sub(lambda m: clean[m.group(0).lower()], text)
