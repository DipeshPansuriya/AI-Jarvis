"""Editable settings for the native app: read, validate, write the user override.

Rules this module enforces:

  * The tracked ``config/jarvis.yaml`` is NEVER written. Every change goes to
    the user override file (``$JARVIS_USER_CONFIG`` or ``~/.jarvis/config.yaml``),
    which ``JarvisConfig.load`` already deep-merges over the shipped config.
  * A change is validated *before* it is written: the merged result must build
    a ``JarvisConfig`` (all existing validation runs), and every edited field
    must satisfy its own type/range/choice rule. Invalid input is refused with
    a readable message; nothing lands on disk.
  * Secret fields hold an env-var NAME, never a secret. A value that is not an
    ALL_CAPS name is refused; a value that is a valid name but looks like a
    pasted credential gets a warning (and is still written, because only the
    name is stored - the warning tells the user to move it to the env).
  * One password field is the exception and is not config:
    ``voice_selection.sarvam.api_key``. A non-empty value is stored in the
    macOS Keychain (service AI-OS, account SARVAM_API_KEY) and the override
    only learns the env-var NAME + the enabled flag; the key itself is never
    written, logged, or returned in a result. An empty value keeps the stored
    key - removal is the explicit Remove key action.
  * Writes are atomic (temp file + ``os.replace``) and reported: the UI shows
    the exact file that was written.

``field_groups()`` describes the editor shape (label, kind, bounds, help) so
the Tk view stays a dumb renderer and the rules live here, testable without a
display.
"""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import i18n, keychain
from . import secrets as secrets_mod
from .config import USER_CONFIG_PATH, ConfigError, JarvisConfig, _deep_merge
from .voice_models import (
    SARVAM_TTS_DEFAULT_MODEL,
    SARVAM_TTS_MODELS,
    SARVAM_TTS_SPEAKERS,
)
from .mail import (
    EmailError,
    ImapEmailBackend,
    MailAccount,
    MailConfigError,
    mail_accounts,
)

__all__ = [
    "Field",
    "SettingsStore",
    "check_app_name",
    "check_secret_ref",
    "field_groups",
    "get_path",
    "set_path",
    "delete_path",
    "KOKORO_VOICES",
    "TTS_MODEL_KEY",
    "tts_model_options",
    "tts_model_target",
    "tts_model_value",
    "validate_tts_model",
    "test_calendar",
    "test_imap",
    "test_llm",
    "test_ollama",
    "mail_accounts_view",
    "save_mail_account",
    "remove_mail_account",
    "set_default_mail_account",
    "test_mail_account",
    "calendar_choices",
    "save_calendar_selection",
    "remove_sarvam_key",
    "SARVAM_KEY_FIELD",
    "SARVAM_API_KEY_ENV",
    "SARVAM_KEYCHAIN_SERVICE",
    "user_config_path",
]

ENV_NAME_RE = re.compile(r"[A-Z][A-Z0-9_]*")  # always fullmatch: `$` would accept a trailing newline
# A pasted credential that happens to be ALL_CAPS: base64/hex-ish, long, or
# containing a digit run. Only ever a warning - the field stores a NAME.
_SECRET_LOOKING_RE = re.compile(
    r"([A-Za-z0-9+/]{24,}={0,2})|([0-9a-fA-F]{24,})|([0-9]{6,})"
)

OVERRIDE_HEADER = (
    "# Jarvis user overrides - written by AI-OS Settings.\n"
    "# Merged over config/jarvis.yaml at load time; delete a key to fall back\n"
    "# to the shipped default (the Settings panel's 'Reset to default' does it).\n"
    "# Never put a secret here: password fields hold the env-var NAME only.\n"
)


def user_config_path(explicit: str | Path | None = None) -> Path:
    raw = explicit or os.environ.get("JARVIS_USER_CONFIG") or USER_CONFIG_PATH
    return Path(raw).expanduser()


# ---------------------------------------------------------------------------
# dotted-path helpers
# ---------------------------------------------------------------------------


def get_path(tree: dict, dotted: str, default=None):
    node = tree
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def set_path(tree: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    node = tree
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


def delete_path(tree: dict, dotted: str) -> bool:
    """Remove a key; prune the parents it leaves empty. True if it existed."""
    parts = dotted.split(".")
    stack: list[tuple[dict, str]] = []
    node = tree
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            return False
        stack.append((node, part))
        node = child
    if parts[-1] not in node:
        return False
    del node[parts[-1]]
    for parent, key in reversed(stack):
        if isinstance(parent.get(key), dict) and not parent[key]:
            del parent[key]
    return True


# ---------------------------------------------------------------------------
# field descriptions (the UI renders these; the rules live here)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    kind: str = "text"  # text | int | float | bool | choice | secret_name | list | secret
    # secret = a password field that is NOT config: SettingsStore sends the
    # value to the macOS Keychain and writes only the referenced env-var NAME
    # (plus any enable flag). Nothing secret is persisted or logged.
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    help: str = ""
    placeholder: str = ""
    # choice values that are not selectable right now (e.g. sarvam without an
    # API key), mapped to the reason shown in the UI. The store still refuses
    # to save such a value even if it arrives programmatically.
    disabled: dict[str, str] = field(default_factory=dict)
    # Optional display labels for choice values (the stored value stays the
    # key): e.g. "system" -> "Follow system".
    choice_labels: dict[str, str] = field(default_factory=dict)
    # Optional i18n key for the label. The rest of the schema is English by
    # design; new controls use this so their own text is translated too.
    i18n_key: str = ""


@dataclass(frozen=True)
class Group:
    title: str
    fields: tuple[Field, ...] = ()
    test: str | None = None  # llm | ollama | imap | calendar
    note: str = ""
    extra: dict = field(default_factory=dict)


LLM_PROFILES = ("splash", "ollama")

# ---------------------------------------------------------------------------
# TTS model catalog (Settings > Voice > Model)
# ---------------------------------------------------------------------------

# Kokoro-82M voices (hexgrad/Kokoro-82M). The model repo is fixed in
# config/jarvis.yaml (tts.kokoro.model_repo); the voice is the selectable
# part. These are the 36 voices shipped with Kokoro-82M.
KOKORO_VOICES: tuple[str, ...] = (
    "af_heart", "af_alloy", "af_aoede", "af_bella", "af_ames", "af_aroma",
    "af_nicole", "af_nova", "af_river", "af_sarah", "af_eden", "af_falko",
    "af_home",
    "am_adam", "am_michael", "am_eric", "am_echo", "am_fenrir", "am_liam",
    "am_onyx", "am_puck", "am_santa",
    "bf_emma", "bf_isabella", "bf_alice", "bf_olly", "bf_violet",
    "bm_george", "bm_dennis", "bm_fable", "bm_granola", "bm_luis",
    "bm_nova", "bm_sage", "bm_leona", "bm_dora",
)

# The Settings "Model" row is a provider-specific view of the TTS model: it
# writes the key the active provider actually reads (tts.kokoro.voice or
# voice_selection.sarvam.tts.model) but offers ONE control instead of two.
# The alias never appears in the config file.
TTS_MODEL_KEY = "voice_selection.tts.model"
SARVAM_TTS_MODEL = "bulbul:v3"


def _speaker_allowed(model_id: str, persona: str) -> bool:
    """True when the model accepts this speaker (v4-flash personas are open)."""
    speakers = SARVAM_TTS_SPEAKERS.get(model_id)
    return speakers is None or persona in speakers


def _sarvam_options(model: str, persona: str, language: str) -> list[dict]:
    """Model/persona pairs the Settings row can offer for Sarvam.

    The row stores only the model; the persona comes from config. Offer the
    configured pair when it is a real model+speaker combination, plus the
    default model when it fits the same persona. Anything the API would reject
    (bulbul:v1/v2, or a v3 speaker that does not exist) is not offered.
    """

    def entry(model_id: str, voice: str) -> dict:
        return {
            "id": model_id,
            "provider": "sarvam",
            "provider_name": "Sarvam",
            "model": model_id,
            "voice": voice,
            "language": language,
            "label": f"{model_id} · {voice}" if voice else model_id,
        }

    candidates: list[str] = []
    for model_id in (model, SARVAM_TTS_DEFAULT_MODEL):
        if (
            model_id in SARVAM_TTS_MODELS
            and _speaker_allowed(model_id, persona)
            and model_id not in candidates
        ):
            candidates.append(model_id)
    if not candidates:
        # The configured model is valid but this persona does not belong to it
        # (or the model is not a Bulbul id at all): offer nothing rather than a
        # pair that would be rejected on Save. Config validation reports the
        # real problem.
        return []
    return [entry(model_id, persona) for model_id in candidates]

# The password field is not config. On Save its value goes to the macOS
# Keychain (service AI-OS, account SARVAM_API_KEY); the override only ever
# learns the env-var NAME and the enabled flag, so the key itself can never
# land in the YAML, a log or an error message.
SARVAM_KEY_FIELD = "voice_selection.sarvam.api_key"
SARVAM_KEY_LABEL = "Sarvam key"
SARVAM_API_KEY_ENV = keychain.KEYCHAIN_ACCOUNT
SARVAM_KEYCHAIN_SERVICE = keychain.KEYCHAIN_SERVICE

# Appearance > Theme. "system" follows the OS colour scheme; the desktop
# resolves it with desktop_qt.resolve_theme (dark/light) and applies it live.
THEME_CHOICES: tuple[str, ...] = ("dark", "light", "system")
THEME_LABELS: dict[str, str] = {
    "dark": "theme.dark",
    "light": "theme.light",
    "system": "theme.system",
}


def tts_model_target(provider: str) -> str:
    """The config key the active TTS provider reads its model from."""
    return "tts.kokoro.voice" if provider == "kokoro" else "voice_selection.sarvam.tts.model"


def _voice_language(merged: dict) -> str:
    """The reply language shown next to the model (en / hi_en)."""
    language = str(((merged.get("app") or {}).get("language")) or "en")
    return "Hindi + English" if language == "hi_en" else "English"


def tts_model_options(
    merged: dict,
    provider: str | None = None,
    *,
    backend=None,
    available: bool | None = None,
) -> list[dict]:
    """The model/voice choices the voice control offers, for one provider.

    Kokoro: every built-in voice of the configured model repo (the repo is
    fixed in config; the voice is the choice). Sarvam: bulbul:v3 plus whatever
    model is already configured, and only when its key is reachable - in the
    environment or, failing that, the Keychain - there is no remote catalog, so
    without a key nothing is selectable.

    ``available`` overrides the key check (the Settings form passes True when
    the user just typed a key that has not been stored yet); ``backend`` is an
    injected Keychain (tests).

    Each entry: id (what is saved), provider, provider_name, model, voice,
    language, label (popup text).
    """
    voice_selection = merged.get("voice_selection") or {}
    provider = provider or str(voice_selection.get("provider") or "kokoro")
    if provider == "sarvam":
        sarvam = voice_selection.get("sarvam") or {}
        api_env = str(sarvam.get("api_key_env") or "SARVAM_API_KEY")
        if available is None:
            available = keychain.key_available(api_env, backend)
        if not available:
            return []
        tts_cfg = sarvam.get("tts") or {}
        model = str(tts_cfg.get("model") or SARVAM_TTS_DEFAULT_MODEL)
        persona = str(tts_cfg.get("persona") or "")
        language = _voice_language(merged)
        return _sarvam_options(model, persona, language)

    kokoro = ((merged.get("tts") or {}).get("kokoro") or {})
    repo = str(kokoro.get("model_repo") or "hexgrad/Kokoro-82M")
    language = _voice_language(merged)
    return [
        {
            "id": voice,
            "provider": "kokoro",
            "provider_name": "Kokoro",
            "model": repo,
            "voice": voice,
            "language": language,
            "label": voice,
        }
        for voice in KOKORO_VOICES
    ]


def tts_model_value(merged: dict, provider: str | None = None) -> str:
    """The model id the active provider currently has configured."""
    provider = provider or str(
        (merged.get("voice_selection") or {}).get("provider") or "kokoro"
    )
    return str(get_path(merged, tts_model_target(provider)) or "")


def validate_tts_model(
    merged: dict,
    value,
    provider: str | None = None,
    *,
    backend=None,
    available: bool | None = None,
) -> tuple[bool, str]:
    """Reject an unknown model before it is written.

    Returns (ok, message). The message is English (the store is also used by
    the CLI); the Settings panel localizes it with voice.model.invalid.
    ``available`` overrides the key check (a key typed but not yet stored).
    """
    provider = provider or str(
        (merged.get("voice_selection") or {}).get("provider") or "kokoro"
    )
    options = tts_model_options(
        merged, provider, backend=backend, available=available
    )
    text = "" if value is None else str(value).strip()
    if not options:
        if provider == "sarvam":
            sarvam = merged.get("voice_selection") or {}
            api_env = str(
                (sarvam.get("sarvam") or {}).get("api_key_env") or "SARVAM_API_KEY"
            )
            message = (
                f"Model: Sarvam is unavailable (${api_env} is not set and no key "
                "is stored in the Keychain), so no model can be selected. "
                "Add the key in Settings > Voice or export it, or choose Kokoro."
            )
            return False, message
        return False, "Model: no TTS model is configured."
    ids = [option["id"] for option in options]
    if provider == "sarvam":
        sarvam = merged.get("voice_selection") or {}
        persona = str(
            ((sarvam.get("sarvam") or {}).get("tts") or {}).get("persona") or ""
        )
        if text not in SARVAM_TTS_MODELS:
            return (
                False,
                f"Model: {text!r} is not a Bulbul model. "
                f"Choose one of: {', '.join(SARVAM_TTS_MODELS)}",
            )
        if not _speaker_allowed(text, persona):
            return (
                False,
                f"Model: {text!r} cannot use speaker {persona!r}; "
                f"choose a speaker for that model or another model.",
            )
    if text not in ids:
        return (
            False,
            f"Model: {text!r} is not an available {provider} model. "
            f"Choose one of: {', '.join(ids)}",
        )
    return True, ""


def field_groups(merged: dict, *, keychain_backend=None) -> list[Group]:
    """Editor schema for `merged` (the effective config), profile-aware.

    ``keychain_backend`` lets the UI pass its injected backend; by default the
    process-wide one is used, so a key stored in the Keychain makes Sarvam
    selectable even when the environment variable is unset.
    """
    llm = merged.get("llm") or {}
    active = str(llm.get("active_profile") or "splash")
    if active not in (llm.get("profiles") or {}):
        active = "splash"
    base = f"llm.profiles.{active}"
    wake_word = ((merged.get("wake") or {}).get("wake_word") or {})
    stt = ((merged.get("stt") or {}).get("faster_whisper") or {})
    tts = ((merged.get("tts") or {}).get("kokoro") or {})
    imap = ((merged.get("email") or {}).get("imap") or {})
    caps = ((merged.get("media") or {}).get("caps") or {})
    per_req = (caps.get("per_request_usd") or {})
    voice_selection = merged.get("voice_selection") or {}
    sarvam = voice_selection.get("sarvam") or {}
    api_env = str(sarvam.get("api_key_env") or "SARVAM_API_KEY")
    sarvam_ready = keychain.key_available(api_env, keychain_backend)
    sarvam_reason = None if sarvam_ready else (
        f"${api_env} is not set and no Sarvam key is stored in the Keychain "
        f"(service {keychain.KEYCHAIN_SERVICE}, account "
        f"{keychain.KEYCHAIN_ACCOUNT}). Add it in Settings > Voice or export "
        "it to enable Sarvam (the key is never stored in config)."
    )
    provider_disabled = {"sarvam": sarvam_reason} if sarvam_reason else {}

    return [
        Group(
            "Appearance",
            fields=(
                Field(
                    "app.theme",
                    "Theme",
                    "choice",
                    choices=THEME_CHOICES,
                    choice_labels=THEME_LABELS,
                    i18n_key="app.theme",
                    help="Light, dark, or the same as your Mac.",
                ),
            ),
            
        ),
        Group(
            "General",
            fields=(
                Field(
                    "app.name",
                    "Assistant name",
                    "text",
                    placeholder="Jarvis",
                    help="What I'm called. The wake phrase stays 'Hey Jarvis'.",
                ),
                Field(
                    "app.speak_replies",
                    "Speak every reply",
                    "bool",
                    help="Read every assistant reply out loud (voice and typed alike). "
                         "Off = text only.",
                ),
                Field(
                    "app.hands_free",
                    "Hands-free loop",
                    "bool",
                    help="After a reply finishes playing, re-arm the mic automatically "
                         "with a visible countdown. Off = tap the mic each turn.",
                ),
            ),
            
        ),
        Group(
            "Helpful extras",
            fields=(
                Field("chat.summarize", "Summarise long chats", "bool",
                      help="Keeps long chats quick. Done on this Mac only."),
                Field("proactive.quiet_hours.enabled", "Quiet hours", "bool",
                      help="I don't speak on my own between 10 pm and 7 am."),
                Field("learning_loop.skill_suggestions.enabled", "Suggest shortcuts from my habits", "bool",
                      help="Notes tasks you repeat and drafts a shortcut for you to check."),
                Field("proactive.enabled", "Let me speak up on my own", "bool",
                      help="Needed for the warnings below. Today they are only noted in the background; nothing is shown or said yet."),
                Field("proactive.alerts.enabled", "Battery, disk and busy-Mac warnings", "bool",
                      help="Checks for low battery, low disk space and a very busy Mac."),
            ),
        ),
        Group(
            "LLM",
            fields=(
                Field("llm.active_profile", "Active profile", "choice", choices=LLM_PROFILES,
                      help="splash = OpenAI-compatible on 127.0.0.1:8000, ollama = native /api/chat"),
                Field(f"{base}.base_url", f"{active} base URL", "text",
                      placeholder="http://127.0.0.1:8000/v1"),
                Field(f"{base}.model", f"{active} model", "text",
                      placeholder="model tag served by that endpoint"),
                Field("llm.timeout_s", "Request timeout (s)", "int", minimum=5, maximum=600),
            ),
            test="llm",
            note=f"Editing the {active} profile. Switch profile, save, then reopen to edit the other one.",
        ),
        Group(
            "Wake word",
            fields=(
                Field("wake.mode", "Wake mode", "choice",
                      choices=("openwakeword", "name", "push_to_talk"),
                      help='"hey jarvis" (openWakeWord), name-based (short windows + '
                           'STT), or push-to-talk. Set it explicitly; the YAML can '
                           'also leave wake.mode empty to derive it from '
                           'wake.wake_word.enabled.'),
                Field("wake.name.always_listen", "Always listen for my name", "bool",
                      help="On = the mic runs in short windows until you say your name. "
                           "Off = push-to-talk only, and the utterance must START with "
                           "your name (the mic stays closed otherwise)."),
                Field("wake.name.sensitivity", "Name match sensitivity", "float",
                      minimum=0.2, maximum=1.0, step=0.05,
                      help="Lower = looser (more false accepts, more STT drift tolerated); "
                           "higher = stricter (more misses). 0.6 default."),
                Field("wake.name.window_s", "Listen window (s)", "float",
                      minimum=0.5, maximum=10.0, step=0.5,
                      help="Short window transcribed per attempt."),
                Field("wake.name.max_windows", "Max windows", "int", minimum=1, maximum=200,
                      help="Attempts before giving up (window_s x max_windows is the budget)."),
                Field("wake.name.match_position", "Name position", "choice",
                      choices=("start", "any"),
                      help="start = the name must open the utterance (fewer false accepts); "
                           "any = the name can appear anywhere (more false accepts)."),
                Field("wake.name.alternate_wake_word", "Alternate wake phrase", "text",
                      placeholder="hey jarvis",
                      help="Also accepted when found in the transcript (detected after "
                           "STT, not an acoustic wake word). Empty disables."),
                Field("wake.wake_word.enabled", "Listen for \"hey jarvis\"", "bool"),
                Field("wake.wake_word.threshold", "Threshold", "float", minimum=0.2,
                      maximum=0.9, step=0.05,
                      help="Peak 80 ms score that counts as a wake; use Test wake word to see your score"),
                Field("wake.wake_word.model", "Model", "text", placeholder="hey_jarvis_v0.1"),
                Field("wake.wake_word.max_listen_s", "Listen window (s)", "int", minimum=5, maximum=120),
                Field("wake.wake_word.download", "Download models on first use", "bool"),
            ),
            test="wake",
        ),
        Group(
            "Voice",
            fields=(
                Field(
                    "app.language",
                    "Language",
                    "choice",
                    choices=i18n.LANGUAGES,
                    choice_labels={"en": "English", "hi_en": "Hindi + English"},
                    help="What you can speak and what you hear back. Screen labels stay in English.",
                ),
                Field(
                    "voice_selection.provider",
                    "Voice engine",
                    "choice",
                    choices=("kokoro", "sarvam"),
                    disabled=provider_disabled,
                    help="Kokoro runs on this Mac. Sarvam is a paid online voice that needs a key.",
                ),
                Field(
                    "voice_selection.sarvam.api_key_env",
                    "Sarvam key name",
                    "secret_name",
                    placeholder="SARVAM_API_KEY",
                    help="Only the NAME is stored; export the key in the environment. "
                         "Sarvam stays disabled until that variable is set.",
                ),
                Field(
                    SARVAM_KEY_FIELD,
                    "Sarvam API key",
                    "secret",
                    i18n_key="voice.sarvam.key",
                    help="Paste your Sarvam API key. On Save it goes to the macOS "
                         "Keychain (service AI-OS, account SARVAM_API_KEY) and "
                         "only the env-var NAME SARVAM_API_KEY is written to "
                         "config - the key itself never lands in the override, "
                         "logs or error messages. Leave empty to keep the stored "
                         "key; use Remove key to delete it and turn Sarvam off.",
                ),
                Field(
                    "voice_selection.sarvam.tts.persona",
                    "Sarvam voice persona",
                    "text",
                    placeholder="ritu",
                    help="Sarvam voice/persona id used when the provider is Sarvam.",
                ),
                Field(
                    TTS_MODEL_KEY,
                    "Model",
                    "model",
                    placeholder="af_heart",
                    i18n_key="voice.model",
                    choices=tuple(
                        option["id"]
                        for option in tts_model_options(merged)
                    ),
                    help="The active speech model/voice, per provider. Kokoro: any "
                         "of the 36 built-in voices of hexgrad/Kokoro-82M. "
                         "Sarvam: bulbul:v3 with your persona, available only "
                         "when SARVAM_API_KEY is set. An unknown id is refused "
                         "on Save and the previous model keeps working.",
                ),
                Field(
                    "tts.kokoro.speed",
                    "Speaking speed",
                    "float",
                    minimum=0.5,
                    maximum=2.0,
                    step=0.05,
                ),
                Field(
                    "pipeline.stages.stt",
                    "Speech recognition engine",
                    "choice",
                    choices=("faster_whisper", "sarvam"),
                    help="faster_whisper (local) or sarvam (needs the key; also used "
                         "by name-based wake).",
                ),
                Field(
                    "stt.faster_whisper.model",
                    "Speech recognition",
                    "choice",
                    choices=("tiny", "base", "small", "medium", "large-v3"),
                ),
                Field(
                    "voice_selection.sarvam.caps.per_request_usd",
                    "Per-request cost cap (USD)",
                    "float",
                    minimum=0,
                    maximum=100,
                    step=0.01,
                    help="Enforced before a Sarvam request is sent.",
                ),
                Field(
                    "voice_selection.sarvam.caps.monthly_usd",
                    "Monthly cost cap (USD)",
                    "float",
                    minimum=0,
                    maximum=10000,
                    step=1,
                    help="Cumulative ceiling; usage is appended to the usage log.",
                ),
                Field(
                    "voice_selection.sarvam.pricing.usd_per_million_chars",
                    "Price per 1M chars (USD)",
                    "float",
                    minimum=0,
                    maximum=1000,
                    step=0.01,
                    help="From Sarvam's published rate. 0.0 = unknown: usage is "
                         "logged but cannot be priced or capped.",
                ),
                Field(
                    "voice_selection.sarvam.caps.enabled",
                    "Enforce cost cap",
                    "bool",
                    help="Off = no ceiling (usage still logged, warning printed), so "
                         "the cap can be disabled without code.",
                ),
                Field(
                    "voice_selection.sarvam.enabled",
                    "Enable Sarvam provider",
                    "bool",
                    help="Off = never call Sarvam (switch to Kokoro). A config that "
                         "selects Sarvam while this is false is rejected.",
                ),
                Field(
                    "voice.showcase.enabled",
                    "Voice Showcase",
                    "bool",
                    help="Show the preview list (every model/voice with the fixed "
                         "sample). Off disables preview buttons everywhere.",
                ),
                Field(
                    "voice.showcase.require_confirmation",
                    "Confirm paid previews",
                    "bool",
                    help="Sarvam previews ask first and count against the budget. "
                         "Off skips the dialog, but the budget/cap and the usage "
                         "log still apply.",
                ),
                Field(
                    "voice.showcase.budget_usd",
                    "Paid preview budget (USD)",
                    "float",
                    minimum=0,
                    maximum=1000,
                    step=0.5,
                    help="Cumulative Sarvam preview budget across restarts. "
                         "$0 blocks paid previews. Kokoro previews are free.",
                ),
                Field(
                    "voice.showcase.max_previews",
                    "Paid preview cap",
                    "int",
                    minimum=1,
                    maximum=100,
                    help="Cumulative number of Sarvam previews across restarts. "
                         "Kokoro previews are free and are not counted.",
                ),
                Field(
                    "wake.push_to_talk.device",
                    "Microphone",
                    "text",
                    placeholder="Mac's default microphone",
                    help="If the bar below stays empty while you talk, choose another one.",
                ),
                Field(
                    "wake.push_to_talk.gain",
                    "Input gain",
                    "float",
                    minimum=0.1,
                    maximum=10.0,
                    step=0.5,
                    help="1.0 changes nothing. Raise it only if a working mic is too quiet.",
                ),
            ),
            note="Audio replies are written to ~/.jarvis/voice/reply.wav and played with afplay. "
                 "Sarvam is paid: caps are enforced in code before any request, and "
                 "usage is logged to voice_selection.sarvam.usage_log. Voice Showcase "
                 "previews are separate and logged to voice.showcase.usage_log.",
        ),
        Group(
            "Memory",
            fields=(
                Field("memory.enabled", "Enabled", "bool"),
                Field("memory.dir", "Memory directory", "text", placeholder="~/.jarvis/memory"),
                Field("memory.db_path", "Index database", "text", placeholder="~/.jarvis/memory.db"),
            ),
        ),
        Group(
            "Reminders",
            fields=(
                Field("tools.enabled", "Tools enabled", "bool"),
                Field("tools.reminders_db", "Reminders database", "text", placeholder="~/.jarvis/reminders.db"),
                Field("tools.reminder_poll_interval_s", "Poll interval (s)", "float", minimum=0.0, maximum=3600),
            ),
        ),
        Group(
            "Calendar",
            fields=(
                Field("calendar.enabled", "Enabled", "bool",
                      help="Reads events; grant Calendars access in System Settings after enabling"),
                Field("calendar.backend", "Backend", "choice", choices=("apple", "fake")),
                Field("calendar.add_event", "Allow creating events", "bool",
                      help="Off by default. When on, the assistant can add one event, "
                           "but only after you approve it in a confirmation window; "
                           "undo_calendar_add can remove events it just created."),
            ),
            test="calendar",
        ),
        Group(
            "Email",
            fields=(
                Field("email.enabled", "Enabled", "bool"),
                Field("email.backend", "Backend", "choice", choices=("imap", "fake")),
                Field("email.imap.host", "IMAP host", "text", placeholder="imap.fastmail.com"),
                Field("email.imap.port", "Port", "int", minimum=1, maximum=65535),
                Field("email.imap.username", "Username", "text", placeholder="me@example.com"),
                Field("email.imap.password_env", "Password env var NAME", "secret_name",
                      placeholder="JARVIS_EMAIL_PASSWORD",
                      help="Only the NAME is stored; the app password stays in the environment/keychain."),
            ),
            test="imap",
            note="Read-only: mailbox opens with readonly=True and BODY.PEEK[], nothing is marked seen.",
        ),
        Group(
            "Media",
            fields=(
                Field("media.enabled", "Enabled", "bool"),
                Field("media.backend", "Backend", "choice", choices=("fal", "fake")),
                Field("media.caps.per_request_usd.image", "Per-image cap (USD)", "float", minimum=0, maximum=100),
                Field("media.caps.per_request_usd.video", "Per-video cap (USD)", "float", minimum=0, maximum=500),
                Field("media.caps.monthly_usd", "Monthly ceiling (USD)", "float", minimum=0, maximum=10000),
            ),
            note="fal is metered; the caps are enforced in code before any spend.",
        ),
        Group(
            "Browser",
            fields=(
                Field("browser.enabled", "Enabled", "bool"),
                Field("browser.backend", "Backend", "choice", choices=("fake", "browser_use")),
                Field("browser.headless", "Headless", "bool"),
                Field("browser.dry_run", "Dry run (plan only)", "bool"),
                Field("browser.allowed_domains", "Allowed domains", "list",
                      placeholder="example.com, docs.example.com", help="Empty = any host not denied"),
                Field("browser.denied_domains", "Denied domains", "list", placeholder="bank.example"),
            ),
        ),
        Group(
            "Tools",
            fields=(
                Field("tools.max_iterations", "Max agent iterations", "int", minimum=1, maximum=20),
                Field("tools.sandbox_dir", "Sandbox directory", "text", placeholder="~/.jarvis/sandbox"),
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# secret-reference validation
# ---------------------------------------------------------------------------


def check_app_name(value) -> tuple[bool, str]:
    """Validate the assistant name: single line, non-empty, bounded length.

    The name is user-facing text shown in the window title, sidebar, chat and
    voice replies, so it must never contain control characters or be blank.
    """
    text = "" if value is None else str(value)
    if text != text.strip():
        return False, "Assistant name: remove leading or trailing spaces"
    if not text:
        return False, "Assistant name: cannot be empty"
    if len(text) > 40:
        return False, f"Assistant name: at most 40 characters (got {len(text)})"
    if any(ch in text for ch in "\r\n\t"):
        return False, "Assistant name: one line only, no line breaks"
    return True, ""


def _pasted_secret_message(label: str, value) -> str:
    """A refusal text when ``value`` (a string or a list of strings) looks like a pasted key/token, else "".

    The value is never part of the message. Covers sk-, ghp_, AIza, hf_, xox, JWT, AWS and private-key
    shapes plus long hex/base64 blobs (``secrets.looks_like_secret``).
    """
    items = value if isinstance(value, (list, tuple)) else [value]
    if any(isinstance(item, str) and secrets_mod.looks_like_secret(item) for item in items):
        return (
            f"{label}: this looks like a pasted key or token, and keys are never saved in the config "
            "file. Store it with `jarvis secrets set NAME` (or Settings > Keys) and keep only the NAME here."
        )
    return ""


def check_secret_ref(value) -> tuple[bool, str]:
    """Validate an env-var NAME field. Returns (ok, message).

    ok=False means: refuse to save (this is a value, not a name).
    ok=True with a non-empty message means: saved, but warn the user.
    """
    text = "" if value is None else str(value).strip()
    if not text:
        return True, ""
    if not ENV_NAME_RE.fullmatch(text):
        return False, (
            f"'{text}' is not an environment-variable NAME. Use an ALL_CAPS name "
            "(e.g. JARVIS_EMAIL_PASSWORD) and set the password in your environment "
            "or keychain - secrets are never stored in the config file."
        )
    if _SECRET_LOOKING_RE.search(text):
        return True, (
            f"'{text}' looks like it could be a pasted credential rather than the "
            "name of an env var. Only the NAME is stored - move the value to the "
            "environment and keep the name here."
        )
    return True, ""


# ---------------------------------------------------------------------------
# connection tests (cheap, read-only, never raise)
# ---------------------------------------------------------------------------


def _http_get(url: str, timeout: float = 5.0, headers: dict | None = None, kind: str = "web"):
    import json
    import urllib.request

    from . import egress

    request = urllib.request.Request(url, headers=headers or {"User-Agent": "jarvis-desktop/1.0"})
    received, ok = 0, False
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(200_000)
        received, ok = len(raw), True
    finally:
        egress.record_egress(kind, url, received=received, purpose="connection test", ok=ok)
    body = raw.decode("utf-8", "replace")
    try:
        return True, json.loads(body)
    except ValueError:
        return True, body


def test_llm(base_url: str, timeout: float = 5.0) -> tuple[bool, str]:
    """OpenAI-compatible check: GET {base_url}/models."""
    base = str(base_url or "").rstrip("/")
    if not base:
        return False, "no base_url configured"
    try:
        ok, payload = _http_get(f"{base}/models", timeout=timeout, kind="llm")
    except Exception as exc:  # noqa: BLE001 - clean message, no traceback
        return False, f"{base}/models unreachable: {type(exc).__name__}: {exc}"
    models = payload.get("data") if isinstance(payload, dict) else None
    count = len(models) if isinstance(models, list) else 0
    return True, f"reachable ({count} model{'s' if count != 1 else ''} listed)"


def test_ollama(base_url: str, timeout: float = 5.0) -> tuple[bool, str]:
    """Ollama check: GET {base_url}/api/tags."""
    base = str(base_url or "").rstrip("/")
    if not base:
        return False, "no base_url configured"
    try:
        ok, payload = _http_get(f"{base}/api/tags", timeout=timeout, kind="llm")
    except Exception as exc:  # noqa: BLE001
        return False, f"{base}/api/tags unreachable: {type(exc).__name__}: {exc}"
    models = payload.get("models") if isinstance(payload, dict) else None
    count = len(models) if isinstance(models, list) else 0
    return True, f"reachable ({count} local model{'s' if count != 1 else ''})"


def test_imap(host: str, port: int, username: str, password_env: str,
              timeout: float = 8.0) -> tuple[bool, str]:
    """Read-only IMAP login: connect, LOGIN, SELECT readonly, LOGOUT."""
    import imaplib

    host = str(host or "").strip()
    user = str(username or "").strip()
    env_name = str(password_env or "").strip()
    if not host or not user:
        return False, "host and username are required"
    ok, message = check_secret_ref(env_name)
    if not ok or not env_name:
        return False, message or "password_env must name an environment variable"
    try:  # env, Keychain or project .env: the one resolver (row 2397)
        found = secrets_mod.get_secret(env_name)
    except (secrets_mod.SecretError, keychain.KeychainError) as exc:
        return False, str(exc)
    if found is None:
        return False, (f"{env_name} is not set (run `jarvis secrets set {env_name}` or export it, then retry)")
    password = found.reveal()
    try:
        conn = imaplib.IMAP4_SSL(host, int(port or 993), timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return False, f"cannot connect to {host}:{port}: {type(exc).__name__}: {exc}"
    try:
        conn.login(user, password)
        typ, data = conn.select("INBOX", readonly=True)
        if typ != "OK":
            return False, f"login ok but INBOX could not be opened read-only: {data}"
        return True, "login ok, INBOX opened read-only"
    except Exception as exc:  # noqa: BLE001
        return False, f"IMAP login failed: {type(exc).__name__}: {exc}"
    finally:
        try:
            conn.logout()
        except Exception:  # noqa: BLE001 - best effort
            pass


def test_calendar(merged: dict, timeout: float = 10.0) -> tuple[bool, str]:
    """Build the configured calendar backend and read one day (read-only)."""
    from datetime import datetime, timedelta

    from .calendar import CalendarQuery, build_calendar_backend

    cal = dict(merged.get("calendar") or {})
    try:
        backend = build_calendar_backend({**cal, "enabled": True})
        if backend is None:
            return False, "no calendar backend configured"
        now = datetime.now().astimezone()
        start = datetime.combine(now.date(), datetime.min.time(), tzinfo=now.tzinfo)
        events = backend.list_events(CalendarQuery(start=start, end=start + timedelta(days=1), limit=1))
        return True, f"backend {cal.get('backend')!r} ok ({len(events)} event(s) today)"
    except Exception as exc:  # noqa: BLE001
        return False, f"calendar check failed: {type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# mail accounts + calendar selection management (Settings UI)
# ---------------------------------------------------------------------------


def mail_accounts_view(email_cfg: dict) -> list[dict]:
    """Non-secret account rows for the UI, with the default flagged."""
    accounts = mail_accounts(email_cfg)
    default = str(email_cfg.get("default_account") or "")
    if not default and len(accounts) == 1:
        default = accounts[0].name
    rows = [account.public_mapping() for account in accounts]
    for row in rows:
        row["is_default"] = row["name"] == default
    return rows


def _account_item(payload: dict) -> dict:
    """Build one validated account mapping from form values (no secrets)."""
    forbidden = {
        "password", "passwd", "secret", "token", "api_key", "apikey",
        "credentials", "authorization",
    }
    leaked = sorted(
        str(key) for key in payload
        if str(key).casefold() in forbidden
    )
    if leaked:
        raise MailConfigError(
            "mail account form must not contain secret values "
            f"(remove: {', '.join(leaked)}); put the password in an env var "
            "and pass its name instead"
        )
    name = str(payload.get("name") or "").strip()
    label = str(payload.get("label") or name).strip()
    backend = str(payload.get("backend") or "imap").strip().lower()
    enabled = bool(payload.get("enabled", True))
    common = {
        "name": name,
        "label": label,
        "backend": backend,
        "enabled": enabled,
        "limit": int(payload.get("limit") or 10),
        "body_char_limit": int(payload.get("body_char_limit") or 4000),
        "attachment_metadata_limit": int(payload.get("attachment_metadata_limit") or 20),
    }
    if backend == "fake":
        return {**common, "fake": {"fixtures": []}}
    imap = {
        "host": str(payload.get("host") or "").strip(),
        "port": int(payload.get("port") or 993),
        "username": str(payload.get("username") or "").strip(),
        "password_env": str(payload.get("password_env") or "").strip(),
        "mailbox": str(payload.get("mailbox") or "INBOX").strip(),
        "timeout_s": float(payload.get("timeout_s") or 15),
    }
    return {**common, "imap": imap}


def _configured_email_accounts(store: SettingsStore) -> list[MailAccount]:
    """Accounts explicitly configured under email.accounts (never the legacy
    single-account fallback, which must not be duplicated into the list)."""
    email_cfg = store.merged().get("email") or {}
    raw = email_cfg.get("accounts")
    if isinstance(raw, dict):
        return mail_accounts(email_cfg) if raw else []
    if isinstance(raw, list) and raw:
        return mail_accounts(email_cfg)
    return []


def save_mail_account(store: SettingsStore, payload: dict, *, set_default: bool | None = None) -> dict:
    """Add or update one mail account and write the override atomically.

    `payload` holds non-secret fields only (host/port/username/password_env).
    The password itself is never accepted or stored; Test uses the env var.
    """
    name = str(payload.get("name") or "").strip()
    if not name:
        return {"ok": False, "error": "mail account name is required", "warnings": []}
    try:
        item = _account_item(payload)
        validated = mail_accounts({"enabled": True, "accounts": [item], "default_account": name})
    except (MailConfigError, TypeError, ValueError) as exc:
        return {"ok": False, "error": str(exc), "warnings": []}
    try:
        existing = _configured_email_accounts(store)
    except (MailConfigError, ConfigError) as exc:
        return {"ok": False, "error": str(exc), "warnings": []}

    updated = [account for account in existing if account.name != name]
    updated.append(validated[0])
    names = {account.name for account in updated}
    current_default = str((store.merged().get("email") or {}).get("default_account") or "")
    if set_default is None:
        default = current_default if current_default in names else updated[0].name
    elif set_default:
        default = name
    else:
        default = current_default if current_default in names else updated[0].name

    mappings = [account.to_mapping() for account in updated]
    result = store.save(
        {"email.accounts": mappings, "email.default_account": default}
    )
    if result.get("ok"):
        result["accounts"] = mail_accounts_view(
            {**(store.merged().get("email") or {}), "accounts": mappings, "default_account": default}
        )
    return result


def remove_mail_account(store: SettingsStore, name: str) -> dict:
    """Remove an account; if it was last, fall back to the legacy section."""
    try:
        existing = _configured_email_accounts(store)
    except (MailConfigError, ConfigError) as exc:
        return {"ok": False, "error": str(exc), "warnings": []}
    if not existing:
        return store.reset(["email.accounts", "email.default_account"])
    if not any(account.name == name for account in existing):
        return {"ok": False, "error": f"unknown mail account {name!r}", "warnings": []}
    updated = [account for account in existing if account.name != name]
    if not updated:
        # No accounts left: drop the override so the legacy single-account
        # section (email.imap / email.fake) takes over again, if configured.
        return store.reset(["email.accounts", "email.default_account"])
    current_default = str((store.merged().get("email") or {}).get("default_account") or "")
    default = current_default if current_default in {a.name for a in updated} else updated[0].name
    mappings = [account.to_mapping() for account in updated]
    return store.save(
        {"email.accounts": mappings, "email.default_account": default}
    )


def set_default_mail_account(store: SettingsStore, name: str) -> dict:
    try:
        existing = _configured_email_accounts(store)
    except (MailConfigError, ConfigError) as exc:
        return {"ok": False, "error": str(exc), "warnings": []}
    if not existing:
        return {"ok": False, "error": "no mail accounts configured", "warnings": []}
    if not any(account.name == name for account in existing):
        return {"ok": False, "error": f"unknown mail account {name!r}", "warnings": []}
    return store.save({"email.default_account": name})


def test_mail_account(
    email_cfg: dict,
    name: str,
    *,
    imap_factory=None,
) -> tuple[bool, str]:
    """Read-only login test for one account. Never reads or stores the password."""
    try:
        accounts = mail_accounts(email_cfg)
    except MailConfigError as exc:
        return False, str(exc)
    account = next((item for item in accounts if item.name == name), None)
    if account is None:
        return False, (
            f"unknown mail account {name!r}; available: "
            + ", ".join(item.name for item in accounts)
        )
    if not account.enabled:
        return False, f"mail account {name!r} is disabled; enable it in Settings first"
    if account.backend == "fake":
        fixtures = len((account.fake or {}).get("fixtures") or [])
        return True, f"fake account {name}: {fixtures} fixture(s) (read-only)"
    backend = ImapEmailBackend(
        {
            "enabled": True,
            "backend": "imap",
            "limit": account.limit,
            "body_char_limit": account.body_char_limit,
            "attachment_metadata_limit": account.attachment_metadata_limit,
            "imap": account.imap,
        },
        imap_factory=imap_factory,
    )
    try:
        info = backend.check_connection()
    except EmailError as exc:
        return False, str(exc)
    finally:
        close = getattr(backend, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - best effort
                pass
    return (
        True,
        f"login ok, {info['messages']} message(s) in {info['mailbox']} at "
        f"{info['host']}:{info['port']} (readonly=True)",
    )


def calendar_choices(merged: dict) -> dict:
    """Enumerate calendars through the configured backend (read-only).

    Never prompts for EventKit access. Returns {"calendars": [...], "default",
    "configured": [...], "error": str|None}; on failure the configured list
    is still returned so the user can pick by name/id.
    """
    cal = dict(merged.get("calendar") or {})
    configured = [
        str(item)
        for item in (
            cal.get("calendars")
            or (cal.get("apple") or {}).get("calendars")
            or []
        )
    ]
    default = str(cal.get("default_calendar") or (configured[0] if configured else ""))
    if not cal.get("enabled", False):
        return {
            "calendars": [],
            "default": default,
            "configured": configured,
            "error": "calendar is disabled in config; enable it to enumerate calendars",
        }
    try:
        from .calendar import build_calendar_manager

        manager = build_calendar_manager({**cal, "enabled": True})
        if manager is None:  # pragma: no cover - enabled implies a backend
            return {
                "calendars": [],
                "default": default,
                "configured": configured,
                "error": "no calendar backend is configured",
            }
        info = manager.describe()
        info["configured"] = configured
        return info
    except (ConfigError, MailConfigError) as exc:
        return {
            "calendars": [],
            "default": default,
            "configured": configured,
            "error": str(exc),
        }
    except Exception as exc:  # noqa: BLE001 - a panel must not crash
        return {
            "calendars": [],
            "default": default,
            "configured": configured,
            "error": f"{type(exc).__name__}: {exc}",
        }


def save_calendar_selection(
    store: SettingsStore,
    *,
    default: str | None = None,
    calendars: list[str] | None = None,
) -> dict:
    """Set the default calendar and/or the allowlist in the override."""
    changes: dict[str, object] = {}
    reset: list[str] = []
    if calendars is not None:
        cleaned = [str(item).strip() for item in calendars if str(item).strip()]
        if not cleaned:
            return {"ok": False, "error": "calendar list cannot be empty", "warnings": []}
        changes["calendar.calendars"] = cleaned
        if default is None:
            default = cleaned[0]
    if default:
        changes["calendar.default_calendar"] = str(default)
    elif calendars is None:
        reset.append("calendar.default_calendar")
    if not changes and not reset:
        return {"ok": True, "error": None, "warnings": [], "written": None}
    return store.save(changes, reset=reset or None)


# ---------------------------------------------------------------------------
# the store
# ---------------------------------------------------------------------------


class SettingsStore:
    """Read/validate/write the user override; never touches the repo config."""

    def __init__(self, config_path: str | Path = "config/jarvis.yaml",
                 user_config: str | Path | None = None,
                 *, keychain: keychain.KeychainBackend | None = None):
        self.config_path = Path(config_path)
        self.user_path = user_config_path(user_config)
        # Injectable so tests (and callers) can use a fake Keychain; None means
        # the process-wide default (`security` on macOS).
        self.keychain = keychain

    def _backend(self) -> keychain.KeychainBackend:
        return self.keychain or keychain.default_backend()

    def _sarvam_ready(self, api_env: str, *, pending_key: str | None = None) -> bool:
        """Sarvam usable via the pending key, the env var, or the Keychain."""
        if pending_key:
            return True
        if os.environ.get(api_env):
            return True
        return keychain.key_available(api_env, self._backend())

    # -- reads ------------------------------------------------------------

    def base(self) -> dict:
        raw = yaml.safe_load(self.config_path.read_text())
        if not isinstance(raw, dict):
            raise ConfigError(f"config root must be a mapping: {self.config_path}")
        return raw

    def override(self) -> dict:
        if not self.user_path.exists():
            return {}
        raw = yaml.safe_load(self.user_path.read_text()) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"user override root must be a mapping: {self.user_path}")
        return raw

    def merged(self) -> dict:
        return _deep_merge(self.base(), self.override())

    def config(self) -> JarvisConfig:
        """The effective, validated config (base + override)."""
        return JarvisConfig.from_dict(self.merged(), self.config_path)

    # -- writes -----------------------------------------------------------

    def save(self, changes: dict[str, object], reset: list[str] | None = None) -> dict:
        """Validate + write `changes` (dotted key -> value) to the override.

        Returns {"ok", "error", "warnings", "path", "written"}. On any
        validation failure nothing is written and ok is False.

        Choosing a TTS provider also selects the matching pipeline stage
        (voice_selection.provider -> pipeline.stages.tts) so the two cannot
        disagree; resetting the provider resets the stage too.
        """
        warnings: list[str] = []
        try:
            override = self.override()
            base = self.base()
        except (OSError, ConfigError, yaml.YAMLError) as exc:
            return {"ok": False, "error": f"cannot read config: {exc}", "warnings": [], "path": str(self.user_path)}

        changes = dict(changes or {})
        reset = list(reset or [])

        # The password field is not config: a non-empty value is stored in the
        # Keychain and the override only learns the env-var NAME + the enabled
        # flag. An empty value means "keep the stored key"; removal is the
        # explicit Remove key action (so typing nothing never deletes a key).
        pending_key: str | None = None
        if SARVAM_KEY_FIELD in changes:
            raw_key = changes.pop(SARVAM_KEY_FIELD)
            if not isinstance(raw_key, str):
                return {
                    "ok": False,
                    "error": f"{SARVAM_KEY_LABEL}: expected text",
                    "warnings": [],
                    "path": str(self.user_path),
                }
            if raw_key.strip():
                pending_key = raw_key
                changes["voice_selection.sarvam.api_key_env"] = SARVAM_API_KEY_ENV
                changes["voice_selection.sarvam.enabled"] = True

        provider_change = changes.get("voice_selection.provider")
        provider_reset = "voice_selection.provider" in reset
        if provider_change is not None:
            # Keep the pipeline stage in lockstep with the provider field.
            changes["pipeline.stages.tts"] = provider_change
        if provider_reset and "pipeline.stages.tts" not in reset:
            # Reset both the provider and the stage derived from it; the
            # provider key stays in the reset list so it falls back to the
            # shipped default.
            reset.append("pipeline.stages.tts")

        # The Settings "Model" row is a provider-specific view of the TTS
        # model. Persist it under the key the active provider reads, so the
        # override file stays in the config's own shape. An unknown id is
        # refused before anything is written.
        model_change = changes.get(TTS_MODEL_KEY)
        if model_change is not None and not str(model_change).strip():
            # An editor that leaves the model box empty (or the Tk form
            # prefilled with "") is not making a model change: keep the
            # current model instead of writing an invalid empty one.
            changes.pop(TTS_MODEL_KEY)
            model_change = None
        model_reset = TTS_MODEL_KEY in reset
        model_target: str | None = None
        model_values: dict[str, object] = {}
        if model_change is not None or model_reset:
            current = _deep_merge(base, override)
            provider = str(
                changes.get("voice_selection.provider")
                or get_path(current, "voice_selection.provider")
                or "kokoro"
            )
            model_target = tts_model_target(provider)
            if model_reset:
                reset.append(model_target)
            elif model_change is not None:
                model_values[model_target] = changes.pop(TTS_MODEL_KEY)
                changes[model_target] = model_values[model_target]
        # A direct write to either provider's key is validated too.
        for key in {
            model_target,
            tts_model_target("kokoro"),
            tts_model_target("sarvam"),
        }:
            if key in changes and key not in model_values:
                model_values[key] = changes[key]

        candidate = yaml.safe_load(yaml.safe_dump(override)) or {}  # deep copy
        for key in reset:
            delete_path(candidate, key)
        for key, value in changes.items():
            set_path(candidate, key, value)

        merged = _deep_merge(base, candidate)
        if model_values:
            # Validate against the config before this edit (plus the pending
            # provider). Validating the candidate would let a Sarvam model
            # pass just because it is the value being written.
            probe = _deep_merge(base, override)
            if "voice_selection.provider" in changes:
                probe = _deep_merge(
                    probe,
                    {"voice_selection.provider": changes["voice_selection.provider"]},
                )
            for key, value in model_values.items():
                if get_path(override, key) == value:
                    continue  # unchanged
                provider = "kokoro" if key == tts_model_target("kokoro") else "sarvam"
                available = (
                    True if (pending_key is not None and provider == "sarvam") else None
                )
                ok, message = validate_tts_model(
                    probe,
                    value,
                    provider=provider,
                    backend=self._backend(),
                    available=available,
                )
                if not ok:
                    return {
                        "ok": False,
                        "error": message,
                        "warnings": warnings,
                        "path": str(self.user_path),
                    }
        try:
            cfg = JarvisConfig.from_dict(merged, self.config_path)
        except ConfigError as exc:
            return {"ok": False, "error": str(exc), "warnings": warnings, "path": str(self.user_path)}
        except (ValueError, TypeError) as exc:
            return {"ok": False, "error": f"invalid value: {exc}", "warnings": warnings, "path": str(self.user_path)}

        # Field-level rules (types/bounds/choices/secret names) on the edited keys.
        for key, value in (changes or {}).items():
            spec = self._spec(key, merged)
            # A pasted key/token must never land in the config file, whatever field it was typed into.
            pasted = _pasted_secret_message(spec.label if spec is not None else key, value)
            if pasted:
                return {"ok": False, "error": pasted, "warnings": warnings, "path": str(self.user_path)}
            if spec is None:
                continue
            ok, message = self._check_value(spec, value)
            if not ok:
                return {"ok": False, "error": message, "warnings": warnings, "path": str(self.user_path)}
            if message:
                warnings.append(message)

        # A profile must exist for the active_profile choice (config validates
        # the mapping, this makes the error say which key is wrong).
        active = get_path(merged, "llm.active_profile")
        if active not in (get_path(merged, "llm.profiles") or {}):
            return {"ok": False, "error": f"llm.active_profile: unknown profile {active!r}",
                    "warnings": warnings, "path": str(self.user_path)}

        # Sarvam is selectable only with a key reachable in the environment or the
        # Keychain. The config stores the env-var NAME, never the key itself.
        provider = get_path(merged, "voice_selection.provider")
        if provider == "sarvam":
            api_env = str(
                get_path(merged, "voice_selection.sarvam.api_key_env") or "SARVAM_API_KEY"
            )
            if not self._sarvam_ready(api_env, pending_key=pending_key):
                return {
                    "ok": False,
                    "error": (
                        f"voice_selection.provider is sarvam but ${api_env} is not "
                        "set in the environment and no Sarvam key is stored in the "
                        f"Keychain (service {SARVAM_KEYCHAIN_SERVICE}, account "
                        f"{SARVAM_API_KEY_ENV}). Add the key in Settings > Voice, "
                        "export the environment variable, or choose kokoro."
                    ),
                    "warnings": warnings,
                    "path": str(self.user_path),
                }

        if pending_key is not None:
            # All validations passed: store the secret before the config write
            # so a failed write cannot leave the config pointing at a key that
            # was never stored, and a failed store cannot leave a half-written
            # config behind.
            try:
                self._backend().add(
                    SARVAM_KEYCHAIN_SERVICE, SARVAM_API_KEY_ENV, pending_key
                )
            except keychain.KeychainError as exc:
                return {
                    "ok": False,
                    "error": (
                        "could not store the Sarvam key in the macOS Keychain: "
                        f"{exc}"
                    ),
                    "warnings": warnings,
                    "path": str(self.user_path),
                }

        written = None
        if candidate != override:
            try:
                self._write(candidate)
                written = str(self.user_path)
            except OSError as exc:
                message = f"could not write {self.user_path}: {exc}"
                if pending_key is not None:
                    message += (
                        " (the key itself was stored in the Keychain; retry Save "
                        "to write the config)"
                    )
                return {
                    "ok": False,
                    "error": message,
                    "warnings": warnings,
                    "path": str(self.user_path),
                }
        return {
            "ok": True,
            "error": None,
            "warnings": warnings,
            "path": str(self.user_path),
            "written": written,
            "config": cfg,
            "secret_saved": pending_key is not None,
        }

    def reset(self, keys: list[str]) -> dict:
        """Remove keys from the override (back to the shipped default)."""
        keys = list(keys or [])
        # The Model row is persisted under the provider's key, so a reset of
        # the row must reset that key too.
        if TTS_MODEL_KEY in keys:
            current = _deep_merge(self.base(), self.override())
            provider = str(
                get_path(current, "voice_selection.provider") or "kokoro"
            )
            keys[keys.index(TTS_MODEL_KEY)] = tts_model_target(provider)
        return self.save({}, reset=keys)

    def clear(self) -> dict:
        """Delete the whole override file."""
        try:
            if self.user_path.exists():
                self.user_path.unlink()
        except OSError as exc:
            return {"ok": False, "error": f"could not delete {self.user_path}: {exc}", "path": str(self.user_path)}
        return {"ok": True, "error": None, "path": str(self.user_path), "written": str(self.user_path)}

    # -- internals --------------------------------------------------------

    def _write(self, override: dict) -> None:
        self.user_path.parent.mkdir(parents=True, exist_ok=True)
        body = OVERRIDE_HEADER + yaml.safe_dump(override, sort_keys=False, allow_unicode=True)
        fd, tmp = tempfile.mkstemp(prefix=".jarvis-config-", suffix=".yaml", dir=str(self.user_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.user_path)
            os.chmod(self.user_path, 0o600)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def _spec(self, key: str, merged: dict) -> Field | None:
        for group in field_groups(merged):
            for spec in group.fields:
                if spec.key == key:
                    return spec
        return None

    @staticmethod
    def _check_value(spec: Field, value) -> tuple[bool, str]:
        if spec.kind == "bool":
            if not isinstance(value, bool):
                return False, f"{spec.label}: expected on/off"
            return True, ""
        if spec.kind == "choice":
            if str(value) not in spec.choices:
                return False, f"{spec.label}: choose one of {', '.join(spec.choices)}"
            return True, ""
        if spec.kind in ("int", "float"):
            try:
                number = int(value) if spec.kind == "int" else float(value)
            except (TypeError, ValueError):
                return False, f"{spec.label}: expected a number, got {value!r}"
            if spec.minimum is not None and number < spec.minimum:
                return False, f"{spec.label}: must be >= {spec.minimum:g}"
            if spec.maximum is not None and number > spec.maximum:
                return False, f"{spec.label}: must be <= {spec.maximum:g}"
            return True, ""
        if spec.kind == "secret_name":
            return check_secret_ref(value)
        if spec.key == "app.name":
            return check_app_name(value)
        if spec.kind == "list":
            if isinstance(value, str):
                value = [part.strip() for part in value.split(",") if part.strip()]
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                return False, f"{spec.label}: expected a comma-separated list"
            return True, ""
        if not isinstance(value, str):
            return False, f"{spec.label}: expected text"
        return True, ""


def remove_sarvam_key(
    store: SettingsStore,
    *,
    keychain_backend: keychain.KeychainBackend | None = None,
    confirmed: bool = True,
) -> dict:
    """Delete the stored Sarvam key and turn the provider off.

    The UI asks for confirmation before calling this: the deletion cannot be
    undone, and it also switches the provider/stage to Kokoro because a config
    that selects Sarvam with ``voice_selection.sarvam.enabled: false`` is
    rejected by the config validator.

    Order is deliberate: disable Sarvam in the config first, then delete the
    item. If the deletion fails, the key remains but Sarvam is off - fail
    closed, with an error the UI can show. Returns {"ok", "deleted", "error"}.
    """
    if not confirmed:
        return {"ok": False, "error": "not confirmed", "deleted": False}
    backend = keychain_backend if keychain_backend is not None else store._backend()
    result = store.save(
        {
            "voice_selection.sarvam.enabled": False,
            "voice_selection.provider": "kokoro",
            "pipeline.stages.tts": "kokoro",
        }
    )
    if not result.get("ok"):
        return {
            "ok": False,
            "error": result.get("error") or "could not disable Sarvam",
            "deleted": False,
            "key_still_stored": True,
        }
    try:
        deleted = backend.delete(SARVAM_KEYCHAIN_SERVICE, SARVAM_API_KEY_ENV)
    except keychain.KeychainError as exc:
        return {
            "ok": False,
            "error": f"could not delete the Keychain item: {exc}",
            "deleted": False,
            "config": result,
        }
    return {"ok": True, "deleted": deleted, "config": result}
