"""Scrub secret-looking tokens from free text before it reaches the LLM.

Clipboard and screen OCR text can hold passwords or API keys. This is a
best-effort filter for well-known token shapes and `secret = value` pairs; it
is not a replacement for keeping secrets out of the clipboard.

What it does (row 2394): matches on an NFKC-normalised copy with invisible format characters
(zero-width space/joiner, soft hyphen, BOM) removed, so ``sk-<zero-width>abc...`` and fullwidth
``ｓｋ-...`` do not slip through; spelled-out ``pass word: x``, ``token=abc`` style pairs, a
quoted passphrase, ``my password is x``, bearer/authorization headers, private-key blocks and the
common vendor token shapes (OpenAI/GitHub/Google/Hugging Face/AWS/Slack/JWT) are masked. If nothing
matched, the original text is returned byte for byte.

What it does NOT do (honest limits): it does not catch a bare base64 or hex secret with no
telling prefix or key name, a secret split across lines or words, a spoken or typed-out secret
("s k dash ..."), a password with no label, email addresses, phone numbers, names, addresses or any
other personal data. A pair value shorter than 3 characters is left alone. Treat it as a seat belt,
not a guarantee: do not put secrets in a prompt on purpose.
"""

from __future__ import annotations

import re
import unicodedata

REDACTED = "[redacted]"

_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S),
    re.compile(r"\b(?:sk|pk|rk)[-_][A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}"),
    re.compile(r"(?i)\bauthorization\s*[:=]\s*(?:basic|bearer|token|digest)?\s*[^\s'\"]{8,}"),
)
# A quoted value may hold spaces (a passphrase): redact up to the closing quote.
_KEY = (r"[A-Za-z0-9_.-]*(?:pass[ _-]?word|passwd|pass[ _-]?phrase|passcode|pwd|secret|token|api[_ -]?key|apikey|"
        r"private[_-]?key)[A-Za-z0-9_.-]*")
_DONE = r"(?!\*\*\*REDACTED\*\*\*|\[redacted\])"  # already masked by an earlier pass
_PAIR_QUOTED = re.compile(r"(?i)\b(" + _KEY + r")(\s*[:=]\s*)" + _DONE + r"([\"'])[^\"'\n]{1,200}\3")
# "my password is hunter2", "the passcode is 482913".
_SAID = re.compile(
    r"(?i)\b(pass\s?word|passwd|passphrase|passcode|api\s?key|secret(?:\s?key)?|token|otp)(\s+(?:is|was|are)\s+)"
    + _DONE + r"(?:([\"'])[^\"'\n]{1,200}\3|[^\s'\",;]{4,})"
)
_PAIR = re.compile(
    r"(?i)\b([A-Za-z0-9_.-]*(?:pass[ _-]?word|passwd|pwd|secret|token|api[_ -]?key|apikey|private[_-]?key)[A-Za-z0-9_.-]*)"
    r"(\s*[:=]\s*)" + _DONE + r"(['\"]?)([^\s'\"]{3,})\3"
)


# Hinglish and Hindi, as spoken: "mera password hunter2 hai", "OTP 482913 hai", "मेरा पिन 4321 है".
# \b is no use beside Devanagari vowel signs, so word edges are spelled out.
_EDGE_L, _EDGE_R = r"(?<![\w\u0900-\u097F])", r"(?![\w\u0900-\u097F])"
_SPOKEN_KEY = (r"(?:pass\s?word|passwd|passphrase|passcode|api\s?key|secret\s?key|token|otp|pin"
               r"|पासवर्ड|ओटीपी|पिन)")
_FILLER = r"(?:\s+(?:hai|he|ye|yeh|number|no\.?|है|ये|यह|नंबर)(?![\w\u0900-\u097F])|\s*[:=-])*"
_HAI = r"(?=\s+(?:hai|है)" + _EDGE_R + r")"
# A number: the digits of an OTP may be said one by one.
_SPOKEN_NUMBER = re.compile(r"(?i)(" + _EDGE_L + _SPOKEN_KEY + _EDGE_R + _FILLER + r"\s+)(\d(?:[ -]?\d){2,})(?!\d)")
_NUMBER_FIRST = re.compile(r"(?i)(?<!\d)(\d{4,8})(\s+(?:(?:mera|meri|मेरा)\s+)?(?:otp|pin|passcode|password|ओटीपी|पिन"
                           r"|पासवर्ड)\s+(?:hai|है))" + _EDGE_R)
_SPOKEN_WORD = re.compile(r"(?i)(" + _EDGE_L + _SPOKEN_KEY + _EDGE_R + _FILLER + r"\s+)([^\s,;।!?'\"]{3,})")
_IS_HAI = re.compile(r"(?i)" + _HAI)
# Words that follow "password" or come before "hai" in ordinary talk.
_ORDINARY = frozenset("""
change badalna badla badal reset galat sahi wrong correct right weak strong lamba chota naya purana same set
expire expired yaad nahi nahin kya kaha kahan kaun kaunsa bhool bhul chahiye karna karo diya gaya aaya mila
zaroori jaruri safe secure hai bhi toh abhi mera meri aapka tumhara wahi yahi kuch bahut thik theek sirf
missing required invalid valid limit bana banana badhiya accha achha kharab band chalu kaam problem issue
बदलना बदल बदला रीसेट गलत सही कमजोर मजबूत लंबा छोटा नया पुराना वही सेट याद नहीं क्या कहाँ कौन भूल चाहिए करना करो दिया गया आया
मिला ज़रूरी जरूरी सुरक्षित भी तो अभी मेरा मेरी आपका कुछ बहुत ठीक सिर्फ अच्छा खराब बंद चालू काम
""".split())


def _mask_word(m: re.Match) -> str:
    value = m.group(2).rstrip(".")
    lower = value.casefold()
    if lower in _ORDINARY or value.startswith(("[redacted]", "***")):
        return m.group(0)
    # A digit or a symbol inside marks a secret; a plain word needs "... hai" right after it.
    marked = any(c.isdigit() or c in "@#$%^&*!+~" for c in value)
    if not marked and not _IS_HAI.match(m.string, m.end()):
        return m.group(0)
    return m.group(1) + REDACTED + m.group(2)[len(value):]


def _normalised(text: str) -> str:
    """NFKC plus no invisible format characters (Cf: zero-width space/joiner, soft hyphen, BOM, ...)."""
    out = unicodedata.normalize("NFKC", text)
    if not out.isascii():
        out = "".join(ch for ch in out if unicodedata.category(ch) != "Cf")
    return out


def _on_copy(text: str, fn) -> str:
    """Run ``fn`` on a normalised copy; return the original text untouched when nothing was masked."""
    norm = _normalised(text)
    done = fn(norm)
    return text if done == norm else done


def _redact_pass(out: str) -> str:
    for pattern in _PATTERNS:
        out = pattern.sub(REDACTED, out)
    out = _PAIR_QUOTED.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", out)
    out = _SAID.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", out)
    out = _PAIR.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", out)
    out = _SPOKEN_NUMBER.sub(lambda m: m.group(1) + REDACTED, out)
    out = _NUMBER_FIRST.sub(lambda m: REDACTED + m.group(2), out)
    return _SPOKEN_WORD.sub(_mask_word, out)


def redact_free_text(text: str) -> str:
    """Return ``text`` with secret-shaped tokens replaced by ``[redacted]`` (best-effort, see the module limits).

    Matching runs on an NFKC-normalised copy without zero-width characters. When something was masked
    the normalised, masked copy is returned; when nothing matched the original comes back unchanged.
    It does not catch unlabelled base64/hex secrets, emails, phone numbers or other personal data.
    """
    return _on_copy(str(text or ""), _redact_pass)


def scrub(text: str, env_values: list[str] | None = None) -> str:
    """Scrub for anything stored or shown: YAML key lines, env secret values, token shapes (best-effort).

    Same limits as :func:`redact_free_text`: it hides what looks like a secret, it does not remove
    personal data (emails, phones, names) or secrets with no recognisable shape or label.
    """
    from .dashboard_data import redact_text

    return _on_copy(str(text or ""), lambda norm: _redact_pass(redact_text(norm, env_values)[0]))


def redact_value(value, env_values: list[str] | None = None):
    """Deep ``scrub`` of every string in a JSON-like structure (dict keys that look secret are masked)."""
    from .dashboard_data import redact_obj

    def walk(item):
        if isinstance(item, dict):
            return {k: walk(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [walk(v) for v in item]
        if isinstance(item, str):
            return redact_free_text(item)
        return item

    return walk(redact_obj(value, env_values))
