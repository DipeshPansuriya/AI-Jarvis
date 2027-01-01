"""Model/voice catalogs: the ids each provider's API accepts.

Single source of truth for config validation and for the adapters, so a default
or a user choice cannot name a model the provider would reject (or a speaker
that does not belong to the chosen model). Nothing here performs I/O.

Read 2026-12-16 from the Sarvam API reference (text-to-speech / speech-to-text)
and the Kokoro-82M voice list.
"""

from __future__ import annotations

# --- Sarvam Bulbul (TTS) ---------------------------------------------------

#: Models accepted by POST /text-to-speech. bulbul:v1/v2 are not in the API's
#: model enum (the API default is bulbul:v3), so they would be rejected 400.
SARVAM_TTS_MODELS = ("bulbul:v3", "bulbul:v4-flash")
SARVAM_TTS_DEFAULT_MODEL = "bulbul:v3"

#: bulbul:v3 speakers (37 named, lowercase/case-sensitive). bulbul:v4-flash
#: uses 200+ ``<name>_<language>_<style>`` personas, so it is not enumerated:
#: any non-empty persona is passed through and the API validates it.
SARVAM_TTS_SPEAKERS = {
    "bulbul:v3": (
        "shubh", "aditya", "ritu", "priya", "neha", "rahul", "pooja", "rohan",
        "simran", "kavya", "amit", "dev", "ishita", "shreya", "ratan", "varun",
        "manan", "sumit", "roopa", "kabir", "aayan", "ashutosh", "advait",
        "anand", "tanya", "tarun", "sunny", "mani", "gokul", "vijay", "shruti",
        "suhani", "mohit", "kavitha", "rehan", "soham", "rupali",
    ),
    "bulbul:v4-flash": None,  # unenumerated persona catalog
}

#: Hard limit: the API rejects text longer than 2,500 characters per request.
SARVAM_TTS_MAX_TEXT_CHARS = 2500

#: Speech sample rates the REST TTS endpoint accepts (default 22050).
SARVAM_TTS_SAMPLE_RATES = (8000, 16000, 22050, 24000, 32000, 44100, 48000)

# --- Sarvam Saaras (STT) ----------------------------------------------------

#: Models accepted by POST /speech-to-text. saaras:v4 is current; saaras:v3 is
#: legacy but still served. "sarvam-medium" is not a Saaras model id.
SARVAM_STT_MODELS = ("saaras:v4", "saaras:v3")
SARVAM_STT_DEFAULT_MODEL = "saaras:v4"

#: The sync REST endpoint accepts at most 30 s per request.
SARVAM_STT_MAX_SECONDS = 30.0

#: Input sample rates Sarvam recommends/supports for the sync endpoint.
SARVAM_STT_SAMPLE_RATES = (8000, 16000)

# --- Kokoro-82M ------------------------------------------------------------

#: Voice prefix -> Kokoro lang_code. KPipeline needs the code that matches the
#: voice family; sending "a" with a Hindi voice is a language mismatch.
KOKORO_LANG_BY_VOICE_PREFIX = {
    "af": "a", "am": "a",
    "bf": "b", "bm": "b",
    "ef": "e", "em": "e",
    "ff": "f", "fm": "f",
    "hf": "h", "hm": "h",
    "if": "i", "im": "i",
    "jf": "j", "jm": "j",
    "pf": "p", "pm": "p",
    "zf": "z", "zm": "z",
}


def kokoro_lang_for_voice(voice: str) -> str | None:
    """The lang_code a Kokoro voice belongs to, or None if unknown."""
    prefix = str(voice or "").split("_", 1)[0]
    return KOKORO_LANG_BY_VOICE_PREFIX.get(prefix)