"""Environment freshness: are the local model server and voice models the ones this release was tested with?

Row 2400, lane K4. Read-only and offline: it asks the LOCAL server on this Mac (loopback only) for its version
and model list, and reads the Hugging Face cache folder on disk. It compares with the pins in config
(``update.pins``: ``ollama``, ``kokoro_revision``, ``whisper_revision``). It says "newer available" only when a
pin proves it (a pin is the version the release was tested with; an update of the repo can raise it), and it
NEVER downloads or installs anything. Shown by ``jarvis update env``.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse

LOOPBACK = ("localhost", "127.0.0.1", "::1")
NOTE = "Offline check: I downloaded nothing and changed nothing. Pins come from update.pins in your config."


@dataclass
class EnvCheck:
    name: str
    status: str  # current | newer_available | newer_than_pin | differs | unknown | not_running | missing | not_downloaded | skipped
    detail: str


def compare_versions(a: str, b: str) -> int | None:
    """-1, 0, 1 comparing the numeric parts of two versions; None when either has no numbers."""
    def parts(v: str) -> list[int]:
        return [int(x) for x in re.findall(r"\d+", str(v))]

    pa, pb = parts(a), parts(b)
    if not pa or not pb:
        return None
    n = max(len(pa), len(pb))
    pa, pb = pa + [0] * (n - len(pa)), pb + [0] * (n - len(pb))
    return (pa > pb) - (pa < pb)


def _fetch_json(url: str, timeout: float):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - loopback URL only (checked by caller)
            return json.loads(resp.read(2_000_000).decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001 - not reachable / not JSON is an answer
        return None


def _hf_cache() -> Path:
    explicit = os.environ.get("HF_HUB_CACHE")
    if explicit:
        return Path(explicit).expanduser()
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home).expanduser() / "hub"
    return Path("~/.cache/huggingface/hub").expanduser()


def _is_loopback(url: str) -> bool:
    return (urlparse(url).hostname or "") in LOOPBACK


def _models(profile: dict, fetch, base: str) -> list[str] | None:
    if profile.get("stage") == "ollama_native":
        data = fetch(base + "/api/tags", 2.0)
        if not isinstance(data, dict):
            return None
        return [str(m.get("name") or m.get("model") or "") for m in (data.get("models") or []) if isinstance(m, dict)]
    data = fetch(base.rstrip("/") + "/models", 2.0)
    if not isinstance(data, dict):
        return None
    return [str(m.get("id") or "") for m in (data.get("data") or []) if isinstance(m, dict)]


def _llm_checks(raw: dict, pins: dict, fetch) -> list[EnvCheck]:
    llm = raw.get("llm") if isinstance(raw.get("llm"), dict) else {}
    name = llm.get("active_profile")
    profile = (llm.get("profiles") or {}).get(name) if isinstance(llm.get("profiles"), dict) else None
    if not isinstance(profile, dict):
        return [EnvCheck("llm server", "unknown", f"active profile {name!r} is not defined")]
    base = str(profile.get("base_url") or "").rstrip("/")
    if not _is_loopback(base):
        return [EnvCheck("llm server", "skipped", f"{name} is not a server on this Mac, so I did not ask it")]
    ollama = profile.get("stage") == "ollama_native"
    try:
        models = _models(profile, fetch, base)
        version = ""
        if ollama and models is not None:
            data = fetch(base + "/api/version", 2.0)
            version = str((data or {}).get("version") or "") if isinstance(data, dict) else ""
    except Exception:  # noqa: BLE001 - a broken probe is a row, not a crash
        models, version = None, ""
    if models is None:
        return [EnvCheck("llm server", "not_running", f"{name} does not answer at {base}")]
    kind = "Ollama" if ollama else "the local model server"
    pin = str(pins.get("ollama" if ollama else "splash") or "")
    if not version:
        server = EnvCheck("llm server", "unknown", f"{kind} is running; it does not report a version")
    elif not pin:
        server = EnvCheck("llm server", "unknown", f"{kind} {version} is running; no pinned version to compare")
    else:
        cmp = compare_versions(version, pin)
        if cmp is None:
            server = EnvCheck("llm server", "unknown", f"{kind} {version}; could not compare with pin {pin}")
        elif cmp < 0:
            server = EnvCheck("llm server", "newer_available",
                              f"{kind} is {version}; this release was tested with {pin}. A newer one is available.")
        elif cmp > 0:
            server = EnvCheck("llm server", "newer_than_pin", f"{kind} is {version}, newer than the tested {pin}")
        else:
            server = EnvCheck("llm server", "current", f"{kind} {version} matches the tested version")
    want = str(profile.get("model") or "")
    if want and want in models:
        model = EnvCheck("llm model", "current", f"{want} is installed on the server")
    elif want:
        model = EnvCheck("llm model", "missing", f"{want} is not in the server's list ({len(models)} models)")
    else:
        model = EnvCheck("llm model", "unknown", "no model is named for this profile")
    return [server, model]


def _hf_revision(cache: Path, repo: str) -> str | None:
    ref = cache / ("models--" + repo.replace("/", "--")) / "refs" / "main"
    try:
        return ref.read_text(encoding="utf-8").strip()
    except OSError:
        return "" if (cache / ("models--" + repo.replace("/", "--"))).is_dir() else None


def _hf_check(name: str, cache: Path, repo: str, pin: str) -> EnvCheck:
    rev = _hf_revision(cache, repo)
    if rev is None:
        return EnvCheck(name, "not_downloaded", f"{repo} is not downloaded yet")
    rev_show = rev[:12] or "unknown revision"
    if not pin:
        return EnvCheck(name, "unknown", f"{repo} at {rev_show}; no pinned revision to compare")
    if rev and (rev == pin or pin.startswith(rev) or rev.startswith(pin)):
        return EnvCheck(name, "current", f"{repo} at {rev_show} matches the pinned revision")
    return EnvCheck(name, "differs", f"{repo} is at {rev_show}; the pinned revision is {pin[:12]}. "
                                      "I cannot tell which is newer without the internet.")


def run(raw: dict | None, *, fetch_json: Callable[[str, float], object] | None = None,
        hf_cache_dir: Path | None = None) -> list[EnvCheck]:
    raw = raw if isinstance(raw, dict) else {}
    upd = raw.get("update") if isinstance(raw.get("update"), dict) else {}
    pins = upd.get("pins") if isinstance(upd.get("pins"), dict) else {}
    fetch = fetch_json or _fetch_json
    cache = Path(hf_cache_dir) if hf_cache_dir is not None else _hf_cache()
    checks = _llm_checks(raw, pins, fetch)
    tts = ((raw.get("tts") or {}).get("kokoro") or {}) if isinstance(raw.get("tts"), dict) else {}
    stt = ((raw.get("stt") or {}).get("faster_whisper") or {}) if isinstance(raw.get("stt"), dict) else {}
    checks.append(_hf_check("voice model (tts)", cache, str(tts.get("model_repo") or "hexgrad/Kokoro-82M"),
                            str(pins.get("kokoro_revision") or "")))
    checks.append(_hf_check("speech model (stt)", cache, f"Systran/faster-whisper-{stt.get('model') or 'small'}",
                            str(pins.get("whisper_revision") or "")))
    return checks


def run_cli(raw: dict, as_json: bool = False) -> int:
    checks = run(raw, fetch_json=_fetch_json, hf_cache_dir=_hf_cache())
    if as_json:
        print(json.dumps({"checks": [asdict(c) for c in checks], "note": NOTE}, indent=2))
        return 0
    for c in checks:
        print(f"{c.name:<20} {c.status:<16} {c.detail}")
    print(NOTE)
    return 0
