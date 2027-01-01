"""Stage registries and builders: stage name -> implementation class.

Selection happens here by NAME from config; nothing imports a concrete
stage at module load except through these registries.
"""

import warnings
import sys

from ..config import ConfigError, name_wake_cfg, voice_selection_cfg
from .base import (
    AudioClip,
    ChatMessage,
    LlmReply,
    SpeechSegment,
    StageError,
    Transcript,
)
from .llm import LlmError, OllamaNativeLlm, OpenAiCompatibleLlm
from .maya_stt import MayaTranscribeError, MayaTranscribeStt
from .maya_tts import Maya2Tts
from .sarvam import SarvamError, SarvamFundingError, SarvamStt, SarvamTts
from .stt import FasterWhisperStt, SttError
from .tts import KokoroTts, TtsError
from .vad import PassthroughVad, SileroVad, VadError
from .wake import PushToTalkWake, WakeError
from .wake_name import NameWake, WakeGateError
from .wake_openwakeword import (
    DependencyError,
    ModelUnavailableError,
    OpenWakeWordWake,
    WakeEvent,
)

REGISTRIES = {
    "wake": {"push_to_talk": PushToTalkWake, "openwakeword": OpenWakeWordWake, "name": NameWake},
    "vad": {"silero": SileroVad, "passthrough": PassthroughVad},
    "stt": {"faster_whisper": FasterWhisperStt, "sarvam": SarvamStt, "maya_transcribe": MayaTranscribeStt},
    "llm": {"openai_compatible": OpenAiCompatibleLlm, "ollama_native": OllamaNativeLlm},
    "tts": {"kokoro": KokoroTts, "sarvam": SarvamTts, "maya2": Maya2Tts},
}


def _resolve(registry: str, name: str):
    try:
        return REGISTRIES[registry][name]
    except KeyError:
        known = sorted(REGISTRIES.get(registry, {}))
        raise StageError(f"unknown {registry} stage {name!r}; known: {known}") from None


def _stage_cfg(cfg, section: str, name: str) -> dict:
    """cfg.raw[section][name] with a clean ConfigError when missing (QA
    BUG-3): a registered stage selected in pipeline.stages must have its
    config section; a raw KeyError would escape the CLI's error handling."""
    try:
        return cfg.raw[section][name]
    except KeyError:
        raise ConfigError(
            f"missing config section: {section}.{name!r} is required "
            f"because pipeline.stages.{section} = {name!r}"
        ) from None


def _endpointing_cfg(cfg) -> dict | None:
    """`voice.endpointing` when enabled (default on), else None = fixed window."""
    section = (cfg.raw.get("voice") or {}).get("endpointing")
    if section is None:
        return {}
    if not isinstance(section, dict) or not section.get("enabled", True):
        return None
    return section


def _apply_mic_options(cfg) -> None:
    """`wake.push_to_talk.persistent_stream` (opt-in): keep one input stream open."""
    from .. import mic

    ptt = cfg.raw.get("wake", {}).get("push_to_talk") or {}
    keep = ptt.get("persistent_stream")
    if keep:
        mic.enable_persistent_stream(60.0 if keep is True else float(keep))


def build_wake(cfg, stt=None):
    """Build the wake stage from `wake.mode` (see config.wake_mode).

    mode "name" -> NameWake (short windows + STT, matched against app.name).
    mode "push_to_talk" -> the PTT stage (explicit; the always-on loop must
    not run for it).
    mode "openwakeword" -> the openWakeWord engine; requires
    wake.wake_word.enabled: true and falls back to PTT when the models are
    missing and the fallback policy allows.
    `stt` is injected by the pipeline so name wake reuses the same STT model
    (and provider) as the turn; when omitted (standalone use) it is built
    lazily from pipeline.stages.stt.
    """
    from .. import mic

    wake_word = cfg.raw["wake"].get("wake_word") or {}
    if not isinstance(wake_word, dict):
        raise ConfigError("wake.wake_word must be a mapping")
    mode = cfg.wake_mode()
    mic.set_gain((cfg.raw["wake"].get("push_to_talk") or {}).get("gain", 1.0))  # every mode
    if mode == "name":
        ptt = cfg.raw["wake"].get("push_to_talk") or {}
        sample_rate = int(ptt.get("sample_rate") or 16000)
        factory = None if stt is not None else (lambda: build_stt(cfg))
        return NameWake(
            cfg.name_wake_config(),
            stt=stt,
            stt_factory=factory,
            sample_rate=sample_rate,
        )
    _apply_mic_options(cfg)
    if mode == "push_to_talk":
        return _resolve("wake", "push_to_talk")(
            _stage_cfg(cfg, "wake", "push_to_talk"), endpointing=_endpointing_cfg(cfg)
        )
    # openwakeword
    if not wake_word.get("enabled"):
        raise ConfigError(
            "wake.mode 'openwakeword' requires wake.wake_word.enabled: true"
        )
    engine = wake_word.get("engine")
    if engine != "openwakeword":
        raise StageError(
            f"wake.wake_word.enabled is true but engine is {engine!r}; "
            "the supported wake-word engine is 'openwakeword' "
            "(set wake.wake_word.engine: openwakeword)"
        )
    try:
        return OpenWakeWordWake(wake_word)
    except ModelUnavailableError as exc:
        if wake_word.get("fallback_to_push_to_talk", True):
            warnings.warn(
                f"wake word unavailable ({exc}); falling back to push_to_talk",
                RuntimeWarning,
                stacklevel=2,
            )
            return PushToTalkWake(
                _stage_cfg(cfg, "wake", "push_to_talk"), endpointing=_endpointing_cfg(cfg)
            )
        raise


def build_vad(cfg):
    name = cfg.raw["pipeline"]["stages"]["vad"]
    return _resolve("vad", name)(_stage_cfg(cfg, "vad", name))


def _build_stt_named(cfg, name: str, section: dict | None = None):
    if name == "sarvam":
        # Provider flag wins; the key comes from the environment at call time.
        return SarvamStt(cfg.sarvam_stt_config())
    return _resolve("stt", name)(section if section is not None else _stage_cfg(cfg, "stt", name))


def _build_tts_named(cfg, name: str):
    if name == "sarvam":
        return SarvamTts(cfg.sarvam_tts_config())
    return _resolve("tts", name)(_stage_cfg(cfg, "tts", name))


def _maya_stage_cfg(cfg, section: str, stage: str) -> dict:
    """Return `maya.<section>` for a selected Maya stage, or raise ConfigError.

    Maya is opt-in twice on purpose: the stage selector AND maya.enabled. The
    default config keeps both off, so the shipped stack is untouched.
    """
    maya = cfg.raw.get("maya")
    if not isinstance(maya, dict):
        raise ConfigError(
            f"pipeline.stages.{stage} is a Maya stage but there is no `maya` "
            "config section; add one (see config/jarvis.yaml) or revert to the "
            "default stage"
        )
    if not maya.get("enabled", False):
        raise ConfigError(
            f"pipeline.stages.{stage} is a Maya stage but maya.enabled is not "
            "true. Set maya.enabled: true (and check the maya.* section), or "
            "revert pipeline.stages to the default stage. Maya is OFF by default."
        )
    section = maya.get(section)
    if not isinstance(section, dict):
        raise ConfigError(f"maya.{section} must be a mapping when {stage} is selected")
    return section


def _stt_name_list(cfg) -> str:
    """Names Whisper should know: app name, roster agents and project names (row 2598).

    Built from config only (plus the team roster when it is reachable without
    reading user state); the result is appended to any configured
    `initial_prompt` and capped so a long roster cannot bloat every request.
    """
    import os

    names: list[str] = []

    def add(value) -> None:
        text = str(value or "").strip()
        if text and text not in names:
            names.append(text)

    try:
        add(getattr(cfg, "assistant_name", lambda: "")())
    except Exception:  # noqa: BLE001 - a config without a name is fine
        pass

    # Roster agents: the team bridge's roster when importable and reachable.
    # The env roster is used because building the bridge can read user state;
    # both paths are guarded and a failure simply adds no names.
    try:
        # team_bridge lives next to this package (jarvis.team_bridge), not in
        # jarvis.stages; the import is guarded so a missing module is harmless.
        from .. import team_bridge

        getter = getattr(team_bridge, "default_roster", None)
        if callable(getter):
            for name in getter() or ():
                add(name)
        env_name = getattr(team_bridge, "ROSTER_ENV", "JARVIS_TEAM_ROSTER")
        env = os.environ.get(env_name)
        if env:
            parser = getattr(team_bridge, "_roster_from_text", None)
            if parser is None:
                parser = lambda value: [part.strip() for part in value.replace(";", ",").split(",") if part.strip()]
            for name in parser(env):
                add(name)
    except Exception:  # noqa: BLE001 - no team_bridge, no env: just the app name
        pass

    # Project names: config can carry a list or a mapping of project -> anything.
    raw = getattr(cfg, "raw", {}) or {}
    projects = raw.get("projects")
    if isinstance(projects, dict):
        for key in projects:
            add(key)
    elif isinstance(projects, (list, tuple, set)):
        for item in projects:
            add(item.get("name") if isinstance(item, dict) else item)
    app_cfg = raw.get("app") if isinstance(raw.get("app"), dict) else {}
    for key in (app_cfg.get("projects") or []):
        add(key.get("name") if isinstance(key, dict) else key)

    # Cap: a long prompt on every transcription is waste, and Whisper only
    # uses it as a hint. ~400 chars is plenty for names.
    prompt = ", ".join(names[:40])
    if len(prompt) > 400:
        prompt = prompt[:400]
    return prompt


def _stt_prompt_section(cfg, section: dict) -> dict:
    """Merge the name-aware initial prompt into an STT stage section.

    Appended to any configured `initial_prompt` (so an explicit prompt always
    wins its own text) and capped in total length.
    """
    if not isinstance(section, dict):
        return section
    extra = _stt_name_list(cfg)
    if not extra:
        return section
    existing = str(section.get("initial_prompt") or "").strip()
    merged = f"{existing}\n{extra}" if existing else extra
    merged = merged[:400]
    out = dict(section)
    out["initial_prompt"] = merged
    return out


def build_stt(cfg):
    name = cfg.raw["pipeline"]["stages"]["stt"]
    if name == "maya_transcribe":
        section = _maya_stage_cfg(cfg, "stt", name)
        fallback_name = section.get("fallback_to") or "faster_whisper"
        if fallback_name == name:
            raise ConfigError(
                "maya.stt.fallback_to cannot be the selected stage 'maya_transcribe'"
            )
        try:
            fallback = _build_stt_named(cfg, fallback_name) if fallback_name else None
        except (StageError, ConfigError) as exc:
            raise ConfigError(
                f"maya.stt.fallback_to {fallback_name!r} is not a usable STT "
                f"stage: {exc}"
            ) from exc
        # The adapter is lazy: no model load here. If loading/inference fails
        # at runtime, the adapter falls back to this instance (and warns once).
        return MayaTranscribeStt(section, fallback=fallback)
    if name == "sarvam":
        # Sarvam's STT block lives under voice_selection.sarvam.stt, not
        # stt.sarvam; it has no per-stage prompt section to merge. Handling it
        # here keeps the QA BUG-3 missing-section guard for real stage blocks.
        return _build_stt_named(cfg, name)
    return _build_stt_named(
            cfg, name, _stt_prompt_section(cfg, _stage_cfg(cfg, "stt", name))
        )


def _kokoro_stage_cfg(cfg) -> dict:
    """The Kokoro stage config from a raw Jarvis config (voice included)."""
    kokoro = ((cfg.raw.get("tts") or {}).get("kokoro") or {})
    if not kokoro.get("model_repo"):
        raise ConfigError("tts.kokoro.model_repo is required (config, not code)")
    return {
        # No literal fallback: the model repo is config, never code.
        "model_repo": kokoro.get("model_repo"),
        "voice": kokoro.get("voice") or "af_heart",
        "lang_code": kokoro.get("lang_code", "a"),
        "speed": float(kokoro.get("speed", 1.0)),
        "sample_rate": int(kokoro.get("sample_rate", 24000)),
        "routing": kokoro.get("routing"),
    }


def _warn_no_sarvam_key(logger) -> None:
    """Say why the engine is Kokoro (paid provider selected, key missing)."""
    message = (
        "voice: Sarvam is selected but no key is in the environment or the "
        "Keychain; the TTS engine is Kokoro (local, free). Add the key in "
        "Settings > Voice to use Sarvam."
    )
    if logger is not None:
        logger(message)
    else:
        print(f"jarvis: {message}", file=sys.stderr)


def build_tts(cfg, logger=None):
    """The TTS stage named by pipeline.stages.tts, wrapped by `voice.preset` when one is set."""
    from ..voice_presets import PresetError, wrap_tts_with_preset

    tts = _build_tts_base(cfg, logger)
    try:
        return wrap_tts_with_preset(tts, cfg.raw)
    except PresetError as exc:
        raise ConfigError(f"voice.preset: {exc}") from exc


def _build_tts_base(cfg, logger=None):
    """Build the TTS stage named by pipeline.stages.tts.

    A Sarvam stage with no key in the environment or Keychain cannot spend
    anything, so the effective engine is Kokoro: the app speaks locally
    instead of failing on the first reply. With a key reachable, the stage is
    exactly the selected one (no behavior change for working Sarvam setups).
    """
    name = cfg.raw["pipeline"]["stages"]["tts"]
    if name == "sarvam":
        from ..config import effective_tts_provider

        if effective_tts_provider(cfg.raw) == "kokoro":
            _warn_no_sarvam_key(logger)
            return KokoroTts(_kokoro_stage_cfg(cfg))
    if name == "maya2":
        section = _maya_stage_cfg(cfg, "tts", name)
        fallback_name = section.get("fallback_to") or "kokoro"
        if fallback_name == name:
            raise ConfigError("maya.tts.fallback_to cannot be the selected stage 'maya2'")
        try:
            fallback = _build_tts_named(cfg, fallback_name) if fallback_name else None
        except (StageError, ConfigError) as exc:
            raise ConfigError(
                f"maya.tts.fallback_to {fallback_name!r} is not a usable TTS "
                f"stage: {exc}"
            ) from exc
        # Lazy: the Maya 2 engine is not imported/loaded here, so building the
        # pipeline never fails on a host without the CUDA engine. On first use
        # the adapter falls back to this instance and warns once.
        return Maya2Tts(section, fallback=fallback)
    return _build_tts_named(cfg, name)


def build_llm(profile: dict):
    """Build the LLM stage from a resolved profile dict (profile['stage'] names the client)."""
    return _resolve("llm", profile["stage"])(profile)


__all__ = [
    "REGISTRIES",
    "AudioClip",
    "ChatMessage",
    "DependencyError",
    "FasterWhisperStt",
    "KokoroTts",
    "LlmError",
    "LlmReply",
    "ModelUnavailableError",
    "NameWake",
    "OllamaNativeLlm",
    "OpenAiCompatibleLlm",
    "OpenWakeWordWake",
    "PassthroughVad",
    "PushToTalkWake",
    "SarvamError",
    "SarvamFundingError",
    "SarvamStt",
    "SarvamTts",
    "SileroVad",
    "SpeechSegment",
    "StageError",
    "SttError",
    "Transcript",
    "TtsError",
    "VadError",
    "WakeError",
    "WakeEvent",
    "WakeGateError",
    "build_llm",
    "build_stt",
    "build_tts",
    "build_vad",
    "build_wake",
    "Maya2Tts",
    "MayaTranscribeError",
    "MayaTranscribeStt",
    "name_wake_cfg",
    "voice_selection_cfg",
]
