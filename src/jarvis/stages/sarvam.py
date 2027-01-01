"""Sarvam AI TTS/STT adapters, opt-in behind the voice provider flag.

Contract: text in -> AudioClip out (TTS); AudioClip in -> Transcript out
(STT), same as the Kokoro/faster-whisper stages. The API key is read at call
time from the environment (default ``SARVAM_API_KEY``) and, when that variable
is unset, from the macOS Keychain (service ``AI-OS``, account
``SARVAM_API_KEY``); it is never stored in config or logged. Spend is tracked
per request and against a per-request / monthly ceiling before the request is
sent.

Verified contract (Sarvam API docs, read 2026-12-16; no live paid call is
made by this repository - every test injects a fake transport):

TTS ``POST /text-to-speech`` (JSON):
  request  model in {bulbul:v3, bulbul:v4-flash}, text (<= 2500 chars),
           language_code (required BCP-47, e.g. en-IN / hi-IN),
           speaker (model-specific; bulbul:v3 has 37 named speakers,
           bulbul:v4-flash has 200+ persona ids), speech_sample_rate
           (8000/16000/22050/24000/32000/44100/48000, default 22050)
  response ``audios``: list of base64 WAV strings (NOT a top-level ``audio``
           string, NOT ``voice``/``sample_rate`` request fields).

STT ``POST /speech-to-text`` (multipart/form-data):
  request file (WAV/MP3/...), model (saaras:v4 current; saaras:v3 legacy),
  mode=transcribe, optional language_code (BCP-47), optional keyterms.
  Max 30 s per request, so long clips are split here.
  response ``transcript`` (NOT ``text``) and ``language_code`` (BCP-47).

Honest limitations, kept visible instead of hidden:

* The HTTP envelope (headers, JSON fields, response shape) follows Sarvam's
  documented API as of this writing. This repository makes NO live paid calls
  in tests: every test injects a fake transport or blocks networking, so the
  wire format is verified by review and by fake-transport tests, not by a live
  call. If Sarvam changes the contract you get a clear ``SarvamError`` naming
  the unexpected field, not silent garbage audio/text.
* ``price_usd_per_million_chars`` defaults to 0.0 (unknown). Usage is still
  logged, but an unpriced request cannot be priced or capped; the first
  request prints a one-time warning. Set the price from Sarvam's published
  rate to enforce the ceiling.
* Audio is assumed to be either a WAV (RIFF) payload or raw s16le PCM at the
  configured sample rate; anything else raises ``SarvamError``.
"""

from __future__ import annotations

import base64
import io
import json
import secrets
import sys
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import egress
from .. import keychain as keychain_mod
from .. import secrets as secrets_mod
from ..voice_models import (
    SARVAM_STT_MAX_SECONDS,
    SARVAM_STT_MODELS,
    SARVAM_STT_DEFAULT_MODEL,
    SARVAM_TTS_MAX_TEXT_CHARS,
    SARVAM_TTS_MODELS,
    SARVAM_TTS_SPEAKERS,
    SARVAM_TTS_DEFAULT_MODEL,
    SARVAM_TTS_SAMPLE_RATES,
)
from .base import AudioClip, StageError, Transcript

TTS_ENDPOINT = "https://api.sarvam.ai/text-to-speech"
STT_ENDPOINT = "https://api.sarvam.ai/speech-to-text"
DEFAULT_API_KEY_ENV = "SARVAM_API_KEY"
DEFAULT_HEADERS = {"API-Subscription-Key": ""}  # filled per request

# ---------------------------------------------------------------------------
# Model tables live in jarvis.voice_models (shared with config validation).
# ---------------------------------------------------------------------------

#: Config language codes -> BCP-47. Anything already hyphenated is passed
#: through; a bare two-letter code gets -IN (the Indian-English/Hindi defaults).
_LANGUAGE_CODES = {"en": "en-IN", "hi": "hi-IN", "en-in": "en-IN", "hi-in": "hi-IN"}


class SarvamError(StageError):
    """Any Sarvam adapter failure (network, payload, audio, budget)."""


class SarvamFundingError(SarvamError):
    """The provider is not usable right now: no key, disabled, or over cap."""


class TransportError(SarvamError):
    """The transport could not complete a request."""


# ---------------------------------------------------------------------------
# HTTP transport (injected in tests; never called by the suite for real)
# ---------------------------------------------------------------------------


def _parse_json(raw: bytes) -> dict:
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise SarvamError("Sarvam returned a non-JSON response") from exc
    if not isinstance(payload, dict):
        raise SarvamError("Sarvam response is not a JSON object")
    return payload


class HttpTransport:
    """Minimal JSON/multipart POST transport using the standard library only."""

    def __init__(self, timeout_s: float = 30.0):
        self.timeout_s = float(timeout_s)

    def _post(self, url: str, body: bytes, headers: dict) -> bytes:
        request = urllib.request.Request(
            url, data=body, headers=headers, method="POST"
        )
        kind = "stt" if "speech-to-text" in url else "tts"
        received, ok = 0, False
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read()
                received, ok = len(raw), True
                return raw
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:800].decode("utf-8", "replace")
            raise SarvamError(f"Sarvam HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise TransportError(f"Sarvam request failed: {exc.reason}") from exc
        except TimeoutError as exc:
            raise TransportError(f"Sarvam request timed out after {self.timeout_s}s") from exc
        except OSError as exc:
            raise TransportError(f"Sarvam request failed: {exc}") from exc
        finally:
            egress.record_egress(kind, url, sent=len(body), received=received, purpose="sarvam", ok=ok)

    def post_json(self, url: str, payload: dict, headers: dict) -> dict:
        body = json.dumps(egress.scrub_payload(url, payload)).encode("utf-8")
        return _parse_json(
            self._post(url, body, {**headers, "Content-Type": "application/json"})
        )

    def post_bytes(self, url: str, payload: bytes, headers: dict) -> bytes:
        return self._post(
            url, payload, {**headers, "Content-Type": "application/octet-stream"}
        )

    def post_multipart(
        self,
        url: str,
        fields: dict[str, str],
        files: dict[str, tuple[str, bytes, str]],
        headers: dict,
    ) -> dict:
        body, content_type = _encode_multipart(fields, files)
        return _parse_json(
            self._post(url, body, {**headers, "Content-Type": content_type})
        )


def _encode_multipart(
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes, str]],
) -> tuple[bytes, str]:
    """Build a multipart/form-data body and its content type.

    Stdlib only: the STT endpoint is multipart (a file part plus small text
    fields), so the adapter must not pretend it is JSON.
    """
    boundary = "----jarvis-sarvam-" + secrets.token_hex(12)
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )
    for name, (filename, data, content_type) in files.items():
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"; '
            f'filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
            + data
            + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


# ---------------------------------------------------------------------------
# Cost tracking / ceiling
# ---------------------------------------------------------------------------


@dataclass
class _Usage:
    requests: int = 0
    chars: int = 0
    seconds: float = 0.0
    cost_usd: float = 0.0


class SarvamBudget:
    """Pre-spend ceiling + post-spend usage log.

    ``caps.enabled: false`` disables the ceiling but still counts usage and
    still logs, so a user can run uncapped without losing the record.
    """

    def __init__(
        self,
        caps: dict,
        price_usd_per_million_chars: float,
        usage_log: str | None,
        *,
        enabled: bool = True,
    ):
        self.caps = dict(caps or {})
        self.price = float(price_usd_per_million_chars or 0.0)
        self.usage_log = str(usage_log) if usage_log else None
        self.enabled = bool(enabled)
        self._usage = _Usage()
        self._warned_unpriced = False
        self._warned_uncapped = False

    # -- costing ----------------------------------------------------------

    def cost(self, chars: int, seconds: float = 0.0) -> float:
        del seconds  # priced per character; seconds are tracked for STT logs
        return max(0, int(chars)) / 1_000_000.0 * self.price

    def check(self, chars: int, seconds: float = 0.0) -> None:
        """Raise before spending if this request would breach a ceiling."""
        if not self.enabled:
            return
        if self.caps.get("enabled") is False:
            if not self._warned_uncapped:
                print(
                    "jarvis: Sarvam spend ceiling is disabled "
                    "(voice.sarvam.caps.enabled: false); usage is still logged",
                    file=sys.stderr,
                )
                self._warned_uncapped = True
            return
        if self.price <= 0:
            if not self._warned_unpriced:
                print(
                    "jarvis: Sarvam usage is unpriced "
                    "(voice.sarvam.pricing.usd_per_million_chars is 0.0); "
                    "spend cannot be priced or capped until you set it",
                    file=sys.stderr,
                )
                self._warned_unpriced = True
            return
        cost = self.cost(chars, seconds)
        per_request = float(self.caps.get("per_request_usd") or 0.0)
        monthly = float(self.caps.get("monthly_usd") or 0.0)
        if per_request and cost > per_request:
            raise SarvamFundingError(
                f"Sarvam per-request cap exceeded: ${cost:.6f} for {chars} chars "
                f"> ${per_request:.6f}. Shorten the text or raise "
                "voice.sarvam.caps.per_request_usd."
            )
        projected = self._usage.cost_usd + cost
        if monthly and projected > monthly:
            raise SarvamFundingError(
                f"Sarvam monthly ceiling reached: ${projected:.6f} projected "
                f"> ${monthly:.6f} (used ${self._usage.cost_usd:.6f}). "
                "Raise voice.sarvam.caps.monthly_usd, set "
                "voice.sarvam.caps.enabled: false, or switch to Kokoro."
            )

    def record(self, chars: int, seconds: float = 0.0) -> dict:
        self._usage.requests += 1
        self._usage.chars += max(0, int(chars))
        self._usage.seconds += max(0.0, float(seconds))
        self._usage.cost_usd += self.cost(chars, seconds)
        entry = {
            "requests": self._usage.requests,
            "chars": self._usage.chars,
            "seconds": round(self._usage.seconds, 3),
            "cost_usd": round(self._usage.cost_usd, 8),
            "this_chars": max(0, int(chars)),
            "this_seconds": round(max(0.0, float(seconds)), 3),
        }
        self._append(entry)
        return entry

    def _append(self, entry: dict) -> None:
        if not self.usage_log:
            return
        try:
            path = Path(self.usage_log).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            entry["ts"] = _iso_now()
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, sort_keys=True) + "\n")
        except OSError as exc:  # best effort: never fail a turn over the log
            print(f"jarvis: could not write Sarvam usage log: {exc}", file=sys.stderr)

    def summary(self) -> dict:
        return {
            "requests": self._usage.requests,
            "chars": self._usage.chars,
            "seconds": round(self._usage.seconds, 3),
            "cost_usd": round(self._usage.cost_usd, 8),
            "price_per_million_chars": self.price,
            "cap_enabled": bool(self.enabled and self.caps.get("enabled", True)),
        }


def _iso_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _api_key(cfg: dict, keychain=None) -> str:
    """The key for one request: env var first, then the Keychain.

    ``keychain`` is a KeychainBackend (None = the app default). It is injected
    so tests can exercise the fallback with a fake and no real key.
    """
    env_name = str(cfg.get("api_key_env") or DEFAULT_API_KEY_ENV)
    try:
        found = secrets_mod.get_secret(
            env_name, backend=keychain, keychain_account=keychain_mod.KEYCHAIN_ACCOUNT, raise_keychain=True
        )
        key = found.reveal() if found else None
    except keychain_mod.KeychainError as exc:
        raise SarvamFundingError(
            f"voice provider is sarvam but the macOS Keychain could not be read "
            f"({exc}). Add the key in Settings > Voice or export ${env_name}."
        ) from exc
    if not key:
        raise SarvamFundingError(
            f"voice provider is sarvam but ${env_name} is not set and no Sarvam "
            f"key is stored in the Keychain "
            f"(service {keychain_mod.KEYCHAIN_SERVICE}, account "
            f"{keychain_mod.KEYCHAIN_ACCOUNT}). Add the key in Settings > Voice "
            f"or run `jarvis secrets set {env_name}`, or export ${env_name} in the "
            f"environment; set voice.provider to "
            "kokoro to stay fully local."
        )
    return key


def _headers(cfg: dict, key: str) -> dict:
    headers = dict(DEFAULT_HEADERS)
    headers["API-Subscription-Key"] = key
    return headers


def _language_code(language: str | None) -> str | None:
    """Config language code -> the BCP-47 code Sarvam's API requires."""
    if language is None:
        return None
    text = str(language).strip()
    if not text:
        return None
    if text in _LANGUAGE_CODES:
        return _LANGUAGE_CODES[text]
    if "-" in text:
        return text
    return f"{text}-IN"


def _chunk_text(text: str, max_chars: int) -> list[str]:
    """Split on sentence/word boundaries so chunks stay under max_chars."""
    text = " ".join(str(text or "").split())
    if not text:
        return []
    if max_chars <= 0:
        raise SarvamError("max_text_chars must be positive")
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    rest = text
    while len(rest) > max_chars:
        window = rest[:max_chars]
        cut = max(window.rfind(". "), window.rfind("! "), window.rfind("? "), window.rfind(" "))
        if cut < max_chars // 2:  # never split so early that chunks explode
            cut = max_chars - 1
        piece = rest[: cut + 1]
        if not piece.strip():
            piece = rest[:max_chars]
        # Keep the separator so re-joining the chunks is lossless.
        chunks.append(piece)
        rest = rest[len(piece) :]
    if rest.strip():
        chunks.append(rest.strip())
    return chunks


def _wav_from_float(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono float32 in [-1, 1] as a 16-bit PCM WAV (RIFF)."""
    pcm = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes((pcm * 32767.0).astype("<i2").tobytes())
    return buffer.getvalue()


def _decode_pcm(raw: bytes, sample_rate: int) -> np.ndarray:
    """Decode a WAV (RIFF) or raw s16le payload to mono float32."""
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw), "rb") as wav:
                channels = wav.getnchannels()
                width = wav.getsampwidth()
                rate = wav.getframerate()
                data = wav.readframes(wav.getnframes())
        except wave.Error as exc:
            raise SarvamError(f"Sarvam returned an unreadable WAV: {exc}") from exc
        if width == 2:
            samples = np.frombuffer(data, dtype="<i2")
            audio = samples.astype(np.float32) / 32768.0
        elif width == 1:
            audio = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 4:
            audio = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise SarvamError(f"unsupported Sarvam WAV sample width: {width * 8} bit")
        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)
        if rate != sample_rate:
            audio = _resample(audio, rate, sample_rate)
        return np.ascontiguousarray(audio, dtype=np.float32)
    if len(raw) % 2:
        raise SarvamError("Sarvam audio payload is not whole s16le frames")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return audio
    n_out = int(round(len(audio) * dst_rate / src_rate))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.interp(
        np.linspace(0, len(audio) - 1, n_out),
        np.arange(len(audio)),
        audio,
    ).astype(np.float32)


def _split_audio(samples: np.ndarray, rate: int, max_seconds: float) -> list[np.ndarray]:
    """Split mono audio into <= max_seconds pieces (the API's 30 s limit)."""
    max_frames = max(1, int(round(max_seconds * rate)))
    return [
        samples[start : start + max_frames]
        for start in range(0, len(samples), max_frames)
    ]


def _extract_tts_audio(response: dict, sample_rate: int) -> np.ndarray:
    """Read the ``audios`` list (base64 WAV items) from a TTS response."""
    audios = response.get("audios")
    if audios is None:
        # legacy envelopes: single top-level audio or a dict wrapper
        legacy = response.get("audio")
        if isinstance(legacy, dict):
            legacy = legacy.get("audio_base64") or legacy.get("base64") or legacy.get("data")
        if isinstance(legacy, str) and not legacy.startswith(("http://", "https://")):
            audios = [legacy]
        elif isinstance(legacy, str):
            raise SarvamError("Sarvam returned an audio URL instead of inline audio; this adapter does not fetch URLs")
        else:
            raise SarvamError(
                "Sarvam TTS response has no 'audio' or 'audios' field; "
                "check the model/speaker and the API contract "
                f"(response keys: {sorted(response)})"
            )
    if not isinstance(audios, list):
        raise SarvamError("Sarvam TTS 'audios' must be a list of base64 strings")
    if not audios:
        raise SarvamError("Sarvam TTS 'audios' is an empty 'audios' list")
    pieces: list[np.ndarray] = []
    for item in audios:
        if not isinstance(item, str):
            raise SarvamError("Sarvam TTS 'audios' items must be base64 strings")
        if item.startswith(("http://", "https://")):
            raise SarvamError("Sarvam returned an audio URL instead of inline audio; this adapter does not fetch URLs")
        try:
            raw = base64.b64decode(item, validate=False)
        except Exception as exc:  # noqa: BLE001 - base64 raises binascii.Error
            raise SarvamError("Sarvam TTS audio is not valid base64") from exc
        if not raw:
            raise SarvamError("Sarvam TTS returned an empty audio item")
        pieces.append(_decode_pcm(raw, sample_rate))
    if not pieces:
        raise SarvamError("Sarvam TTS returned zero samples")
    return np.concatenate(pieces)


def _extract_stt_response(response: dict) -> tuple[str, str | None]:
    """Read ``transcript`` / ``language_code`` from an STT response."""
    if "transcript" not in response:
        raise SarvamError(
            "Sarvam STT response has no 'transcript' field; response keys: "
            f"{sorted(response)}"
        )
    text = str(response.get("transcript") or "").strip()
    language = response.get("language_code")
    return text, (str(language) if language else None)


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------


class SarvamTts:
    """Sarvam Bulbul TTS behind the provider flag.

    ``cfg`` is the flat dict from config.sarvam_tts_config(). Construct it
    without a network call; the first synthesize() reads the key and spends.
    """

    name = "sarvam"

    def __init__(self, cfg: dict, transport=None, keychain=None):
        self.model = str(cfg.get("model") or SARVAM_TTS_DEFAULT_MODEL)
        if self.model not in SARVAM_TTS_MODELS:
            raise SarvamError(
                f"voice.sarvam.tts.model {self.model!r} is not a valid Bulbul "
                f"model (use one of {', '.join(SARVAM_TTS_MODELS)})"
            )
        self.persona = str(cfg.get("persona") or "")
        if not self.persona:
            raise SarvamError("voice.sarvam.tts.persona is required (config, not code)")
        speakers = SARVAM_TTS_SPEAKERS.get(self.model)
        if speakers is not None and self.persona not in speakers:
            raise SarvamError(
                f"voice.sarvam.tts.persona {self.persona!r} is not a speaker for "
                f"{self.model}; valid speakers include "
                f"{', '.join(speakers[:8])} ... (the API returns the full list "
                "on a 400)"
            )
        self.api_key_env = str(cfg.get("api_key_env") or DEFAULT_API_KEY_ENV)
        self.keychain = keychain
        self.language = str(cfg.get("language") or "en")
        self.sample_rate = int(cfg.get("sample_rate") or 22050)
        if self.sample_rate not in SARVAM_TTS_SAMPLE_RATES:
            raise SarvamError(
                f"voice.sarvam.tts.sample_rate must be one of "
                f"{'/'.join(str(rate) for rate in SARVAM_TTS_SAMPLE_RATES)}, "
                f"got {self.sample_rate}"
            )
        self.max_text_chars = int(cfg.get("max_text_chars") or SARVAM_TTS_MAX_TEXT_CHARS)
        if self.max_text_chars > SARVAM_TTS_MAX_TEXT_CHARS:
            raise SarvamError(
                f"voice.sarvam.tts.max_text_chars is {self.max_text_chars}; "
                f"Bulbul accepts at most {SARVAM_TTS_MAX_TEXT_CHARS} characters "
                "per request"
            )
        if self.max_text_chars <= 0:
            raise SarvamError("voice.sarvam.tts.max_text_chars must be positive")
        self.enabled = bool(cfg.get("enabled", True))
        self.budget = SarvamBudget(
            cfg.get("caps") or {},
            float(cfg.get("price_usd_per_million_chars") or 0.0),
            cfg.get("usage_log"),
            enabled=self.enabled,
        )
        self.transport = transport or HttpTransport()
        self.last_usage: dict | None = None

    def _require_enabled(self) -> None:
        if not self.enabled:
            raise SarvamFundingError(
                "voice.sarvam.enabled is false, so Sarvam is not used. "
                "Set voice.provider to kokoro (local) or enable Sarvam in config."
            )

    def synthesize(self, text: str) -> AudioClip:
        text = (text or "").strip()
        if not text:
            raise SarvamError("nothing to synthesize (empty text)")
        self._require_enabled()
        key = _api_key({"api_key_env": self.api_key_env}, self.keychain)
        language = _language_code(self.language)
        clips: list[AudioClip] = []
        for chunk in _chunk_text(text, self.max_text_chars):
            self.budget.check(len(chunk))
            payload = {
                "model": self.model,
                "text": chunk,
                "language_code": language,
                "speaker": self.persona,
                "speech_sample_rate": self.sample_rate,
            }
            response = self.transport.post_json(
                TTS_ENDPOINT, payload, _headers({}, key)
            )
            audio = _extract_tts_audio(response, self.sample_rate)
            if audio.size == 0:
                raise SarvamError("Sarvam TTS returned zero samples")
            seconds = audio.size / self.sample_rate
            self.last_usage = self.budget.record(len(chunk), seconds)
            clips.append(AudioClip(samples=audio, sample_rate=self.sample_rate, source="sarvam"))
        if not clips:
            raise SarvamError("Sarvam TTS produced no audio")
        return AudioClip(
            samples=np.concatenate([clip.samples for clip in clips]),
            sample_rate=clips[0].sample_rate,
            source="sarvam",
        )


# ---------------------------------------------------------------------------
# STT
# ---------------------------------------------------------------------------


class SarvamStt:
    """Sarvam speech-to-text behind pipeline.stages.stt = 'sarvam'."""

    name = "sarvam"

    def __init__(self, cfg: dict, transport=None, keychain=None):
        self.model = str(cfg.get("model") or SARVAM_STT_DEFAULT_MODEL)
        if self.model not in SARVAM_STT_MODELS:
            raise SarvamError(
                f"voice.sarvam.stt.model {self.model!r} is not a valid Saaras "
                f"model (use one of {', '.join(SARVAM_STT_MODELS)})"
            )
        self.language = cfg.get("language")
        self.api_key_env = str(cfg.get("api_key_env") or DEFAULT_API_KEY_ENV)
        self.keychain = keychain
        self.sample_rate = int(cfg.get("sample_rate") or 16000)
        if self.sample_rate <= 0:
            raise SarvamError("voice.sarvam.stt.sample_rate must be positive")
        self.enabled = bool(cfg.get("enabled", True))
        self.budget = SarvamBudget(
            cfg.get("caps") or {},
            float(cfg.get("price_usd_per_million_chars") or 0.0),
            cfg.get("usage_log"),
            enabled=self.enabled,
        )
        self.transport = transport or HttpTransport()
        self.last_usage: dict | None = None

    def _require_enabled(self) -> None:
        if not self.enabled:
            raise SarvamFundingError(
                "voice.sarvam.enabled is false, so Sarvam is not used. "
                "Set pipeline.stages.stt to 'faster_whisper' or enable Sarvam."
            )

    def transcribe(self, clip: AudioClip) -> Transcript:
        if clip.samples.size == 0:
            raise SarvamError("cannot transcribe an empty clip")
        self._require_enabled()
        if clip.sample_rate != self.sample_rate:
            audio = _resample(clip.samples, clip.sample_rate, self.sample_rate)
        else:
            audio = clip.samples
        if audio.size == 0:
            raise SarvamError("cannot transcribe an empty clip")
        key = _api_key({"api_key_env": self.api_key_env}, self.keychain)
        # The sync endpoint caps a request at 30 s; split before spending so a
        # long clip cannot be rejected for length.
        self.budget.check(0, clip.duration_s)
        fields = {"model": self.model, "mode": "transcribe"}
        language = _language_code(self.language)
        if language:
            fields["language_code"] = language
        texts: list[str] = []
        languages: list[str | None] = []
        for piece in _split_audio(audio, self.sample_rate, SARVAM_STT_MAX_SECONDS):
            payload = dict(fields)
            wav = _wav_from_float(piece, self.sample_rate)
            response = self.transport.post_multipart(
                STT_ENDPOINT,
                payload,
                {"file": ("audio.wav", wav, "audio/wav")},
                _headers({"api_key_env": self.api_key_env}, key),
            )
            text, language_code = _extract_stt_response(response)
            texts.append(text)
            languages.append(language_code)
        transcript = " ".join(text for text in texts if text).strip()
        resolved = next((lang for lang in languages if lang), None) or language
        self.last_usage = self.budget.record(0, clip.duration_s)
        return Transcript(
            text=transcript,
            language=resolved,
            duration_s=clip.duration_s,
        )