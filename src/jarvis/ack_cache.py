"""Cached acknowledgement clips ("Okay", "One second", "ठीक है") for slow turns (Lane W1, row 2384).

A tool-using turn can take many seconds before the first word of the real answer. A short
acknowledgement played at once tells the user they were heard. The clips are rendered by the
configured TTS ONCE and kept as small wav files, so playing one costs no synthesis.

  * Lazy: nothing is rendered until `warm_async()` (the pipeline calls it after a turn); `get()` only
    reads memory or disk and never synthesizes, so it can never delay a turn.
  * Private: the directory is 0700 and every file 0600 (default `~/.jarvis/cache`).
  * Keyed per voice setup: the file name is a hash of the TTS stage, voice, Hindi voice, speed and
    voice preset plus the phrase, so changing any of them renders new clips and never plays old ones.
    The key is recomputed on every use (`key_parts` may be a callable, see `live_key_parts`), so a voice
    or preset changed while the app runs never plays the old voice's clip (row 2395).
  * `warm_async()` also preloads the existing clips into memory, so `get()` normally never reads the
    disk, and when it must, it reads outside the lock.
  * Never fatal: a failed render, a corrupt file or an unwritable directory just means no ack.
  * Local engines only (`acks.engines`, default kokoro): a paid engine never pre-renders phrases.

The pipeline plays an ack through the same chunk sink as the reply, so the audio player, the echo
guard and Stop treat it like any other clip. It is never put in the transcript or the reply wav.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Callable

from .stages.base import AudioClip

__all__ = ["AckCache", "DEFAULT_PHRASES", "build_ack_cache", "cache_key_parts", "live_key_parts"]

DEFAULT_PHRASES = {
    "en": ["Okay", "One second"],
    "hi": ["ठीक है", "एक सेकंड", "Ek second"],
}
DEFAULT_DIR = "~/.jarvis/cache"
DEFAULT_DELAY_MS = 450
SAMPLE_RATE = 24000


class AckCache:
    def __init__(self, synth: Callable[[str], AudioClip], cache_dir, key_parts, phrases: dict | None = None,
                 *, enabled: bool = True, delay_ms: int = DEFAULT_DELAY_MS, post=None):
        self._synth = synth
        self.dir = Path(cache_dir).expanduser()
        #: a dict (fixed) or a callable returning one (read again on every use: a live voice change)
        self._key_parts = key_parts
        self.phrases = {k: list(v) for k, v in (phrases or DEFAULT_PHRASES).items() if v}
        self.enabled = bool(enabled)
        self.delay_s = max(0.0, int(delay_ms) / 1000.0)
        self._post = post  # clip -> clip applied to a fresh render (edge-silence trim)
        self._mem: dict[str, list[AudioClip]] = {}
        self._mem_key: str | None = None  # the key `_mem` was loaded for; another key empties it
        self._turn = 0
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    # -- paths ------------------------------------------------------------------------------

    def _key_now(self) -> str:
        parts = self._key_parts() if callable(self._key_parts) else self._key_parts
        return json.dumps(parts, sort_keys=True, default=str)

    def path_for(self, text: str, key: str | None = None) -> Path:
        digest = hashlib.sha256(f"{key if key is not None else self._key_now()}\0{text}".encode("utf-8")).hexdigest()[:24]
        return self.dir / f"ack-{digest}.wav"

    def _ensure_dir(self) -> None:
        """Create the cache folder 0700. Folders created here on the way (``~/.jarvis``) are 0700 too; a
        parent that already existed is left alone, except a ``.jarvis`` folder, which is ours."""
        missing = []
        for folder in (self.dir, *self.dir.parents):
            if folder.exists():
                break
            missing.append(folder)
        for folder in reversed(missing):
            with contextlib.suppress(FileExistsError):
                folder.mkdir(mode=0o700)  # `mkdir(parents=True, mode=)` would give the parents default rights
            os.chmod(folder, 0o700)
        os.chmod(self.dir, 0o700)  # also tightens a directory that existed with looser rights
        if self.dir.parent.name == ".jarvis":
            os.chmod(self.dir.parent, 0o700)

    # -- reading (never synthesizes) -----------------------------------------------------------

    def _load_disk(self, lang: str, key: str | None = None) -> list[AudioClip]:
        from .io import read_wav

        key = key if key is not None else self._key_now()
        clips = []
        for text in self.phrases.get(lang, []):
            path = self.path_for(text, key)
            if not path.is_file():
                continue
            try:
                clip = read_wav(path, target_rate=SAMPLE_RATE)
            except Exception:  # noqa: BLE001 - a corrupt file is skipped, not fatal
                continue
            if len(clip.samples):
                clips.append(AudioClip(samples=clip.samples, sample_rate=clip.sample_rate, source="ack"))
        return clips

    def get(self, lang: str) -> AudioClip | None:
        """The next ack clip for "en" / "hi" (rotating), or None when none is rendered yet."""
        if not self.enabled:
            return None
        lang = "hi" if lang == "hi" else "en"
        key = self._key_now()
        with self._lock:
            if key != self._mem_key:  # the voice setup changed: nothing loaded for the old one may play
                self._mem.clear()
                self._mem_key = key
            clips = self._mem.get(lang)
        if not clips:
            loaded = self._load_disk(lang, key)  # outside the lock: a slow disk never blocks other callers
            with self._lock:
                if key == self._mem_key and loaded:
                    self._mem.setdefault(lang, loaded)
                clips = self._mem.get(lang) if key == self._mem_key else loaded
        if not clips:
            return None
        with self._lock:
            self._turn += 1
            return clips[self._turn % len(clips)]

    # -- rendering (background) ------------------------------------------------------------------

    def warm_async(self) -> None:
        """Render the missing clips in a daemon thread. Idempotent; a second call while busy is a no-op."""
        if not self.enabled:
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._render_missing, name="ack-warm", daemon=True)
            self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        t = self._thread
        if t is not None:
            t.join(timeout)

    def _render_missing(self) -> None:
        from .io import write_wav

        key = self._key_now()  # one voice setup for the whole run, even if it changes meanwhile
        for texts in self.phrases.values():
            for text in texts:
                path = self.path_for(text, key)
                if path.is_file() and self._readable(path):
                    continue
                tmp = None
                try:
                    clip = self._synth(text)
                    if self._post is not None:
                        clip = self._post(clip)
                    self._ensure_dir()
                    fd, name = tempfile.mkstemp(dir=self.dir, prefix=path.stem + ".", suffix=".tmp")  # unique, 0600
                    tmp = Path(name)
                    os.close(fd)
                    write_wav(tmp, clip)
                    os.chmod(tmp, 0o600)
                    os.replace(tmp, path)
                    tmp = None
                except Exception:  # noqa: BLE001 - no clip is fine; the turn just has no ack
                    if tmp is not None:
                        with contextlib.suppress(Exception):
                            tmp.unlink()
        # preload what exists for this key, off the turn's path: get() then reads memory only
        loaded = {lang: self._load_disk(lang, key) for lang in self.phrases}
        with self._lock:
            self._mem.clear()
            self._mem_key = key
            self._mem.update({lang: clips for lang, clips in loaded.items() if clips})

    @staticmethod
    def _readable(path: Path) -> bool:
        from .io import read_wav

        try:
            return len(read_wav(path, target_rate=SAMPLE_RATE).samples) > 0
        except Exception:  # noqa: BLE001
            return False


def cache_key_parts(raw: dict) -> dict:
    """The settings that decide how an ack sounds. Names only; no keys, no secrets."""
    raw = raw or {}
    kokoro = ((raw.get("tts") or {}).get("kokoro") or {})
    routing = kokoro.get("routing") if isinstance(kokoro.get("routing"), dict) else {}
    sarvam_tts = (((raw.get("voice_selection") or {}).get("sarvam") or {}).get("tts") or {})
    return {
        "stage": ((raw.get("pipeline") or {}).get("stages") or {}).get("tts"),
        "voice": kokoro.get("voice"),
        "hindi_voice": routing.get("hindi_voice"),
        "speed": kokoro.get("speed", 1.0),
        "preset": (raw.get("voice") or {}).get("preset", "none"),
        "persona": sarvam_tts.get("persona") if kokoro.get("voice") is None else None,
    }


def live_key_parts(raw: dict, tts=None) -> dict:
    """`cache_key_parts(raw)` plus what the RUNNING TTS stage uses now (voice, speed, Hindi voice).

    Pass this as a callable to `AckCache` (``lambda: live_key_parts(cfg.raw, pipe.tts)``) so a voice changed
    at runtime changes the key. Names and numbers only.
    """
    parts = cache_key_parts(raw)
    if tts is not None:
        routing = getattr(tts, "routing", None)
        parts["live"] = {
            "voice": getattr(tts, "voice", None),
            "speed": getattr(tts, "speed", None),
            "hindi_voice": getattr(routing, "hindi_voice", None) if routing is not None else None,
        }
    return parts


def build_ack_cache(raw: dict, synth, post=None, key_parts=None) -> AckCache | None:
    """None when `acks.enabled` is false or the TTS engine is not in `acks.engines` (default kokoro).

    `key_parts`: a dict or a callable (see `live_key_parts`); default = the config as it is now."""
    section = (raw or {}).get("acks")
    if not isinstance(section, dict) or not section.get("enabled", False):
        return None
    engines = section.get("engines") or ["kokoro"]
    stage = (((raw.get("pipeline") or {}).get("stages")) or {}).get("tts")
    if stage not in engines:
        return None
    phrases = {}
    custom = section.get("phrases")
    for lang in ("en", "hi"):
        items = custom.get(lang) if isinstance(custom, dict) else None
        phrases[lang] = [str(p).strip() for p in items if str(p).strip()] if isinstance(items, list) and items \
            else list(DEFAULT_PHRASES[lang])
    try:
        delay = int(section.get("delay_ms", DEFAULT_DELAY_MS))
    except (TypeError, ValueError):
        delay = DEFAULT_DELAY_MS
    return AckCache(synth, section.get("dir") or DEFAULT_DIR, key_parts or cache_key_parts(raw), phrases,
                    enabled=True, delay_ms=delay, post=post)
