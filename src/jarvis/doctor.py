"""Preflight diagnostics: microphone permission, responsible binary, reply path.

macOS never lets an app grant itself a privacy permission. The user owns the
switch in System Settings, and the only thing an app can do is (a) make one
real request so the system shows its prompt and records the requesting
process, and (b) say exactly which binary macOS will attribute that request
to, so it can be added by hand with "+" when the prompt never appears.

Two binaries matter here:

  * the venv entry point, e.g. ``~/AI-OS/app/.venv/bin/python3.12`` (what the
    launcher runs and what a person recognises);
  * the resolved interpreter it is a symlink to, e.g.
    ``~/.local/share/uv/python/cpython-3.12.14-.../bin/python3.12`` - macOS
    TCC records the Mach-O image that actually called the API, i.e. the
    resolved path.

Microphone state comes from AVFoundation's AVCaptureDevice. The
pyobjc-framework-AVFoundation package is not installed, but pyobjc-core can
load the system framework at runtime, which needs no extra dependency.

Everything here is read-only except ``request_mic_access``, which is the one
explicit TCC request; it never retries and never claims a grant it did not
observe.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from .voice_models import kokoro_lang_for_voice

__all__ = [
    "Check",
    "run_full_check",
    "format_table",
    "checks_payload",
    "overall_exit_code",
    "DEVICE_PROBE_S",
    "MIC_DEAD_EPS",
    "MIC_QUIET_PEAK",
    "MIC_STATUS_NAMES",
    "device_probe",
    "format_report",
    "mic_status",
    "request_mic_access",
    "responsible_binary",
    "run_mic_check",
    "venv_python",
    "venv_python_312",
]

# AVCaptureDevice.authorizationStatusForMediaType_ return values.
MIC_STATUS_NAMES = {
    0: "notDetermined",
    1: "restricted",
    2: "denied",
    3: "authorized",
}

# AVMediaTypeAudio; spelled out so no constant lookup is needed.
_MEDIA_TYPE_AUDIO = "soun"

DEVICE_PROBE_S = 0.5

# Stream health lives in `jarvis.mic`: dead means all zeros, not "quiet". A
# quiet room (~0.0009) is healthy and must never be reported as bad.
MIC_DEAD_EPS = 1e-6

# Human label only: below this it is a quiet room, above it clearly speech.
MIC_QUIET_PEAK = 0.01

_AVFRAMEWORK_PATH = "/System/Library/Frameworks/AVFoundation.framework"


def venv_python() -> str:
    """The interpreter the launcher invokes (``.../.venv/bin/python3.12``)."""
    return str(Path(sys.executable))


def venv_python_312() -> str:
    """The venv's python3.12 entry point (what the "+" dialog wants to see)."""
    candidate = Path(sys.executable).with_name("python3.12")
    if candidate.exists():
        return str(candidate)
    return venv_python()


def responsible_binary() -> str:
    """The binary macOS attributes a TCC request to: sys.executable resolved.

    The venv python is a symlink; TCC keys the decision on the resolved image.
    """
    return os.path.realpath(sys.executable)


def _av_capture_device():
    """Return AVCaptureDevice or None (pyobjc-core loads the framework)."""
    try:
        import objc  # noqa: PLC0415 - optional at runtime, absent on non-macOS
        from Foundation import NSDate, NSDefaultRunLoopMode, NSRunLoop  # noqa: PLC0415
    except ImportError:
        return None
    try:
        bundle = objc.loadBundle(
            "AVFoundation",
            {},
            bundle_path=_AVFRAMEWORK_PATH,
            scan_classes=False,
        )
    except Exception:  # noqa: BLE001 - framework missing/renamed: report unknown
        return None
    if bundle is None:
        return None
    # Re-load into a namespace so the class name is available.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        namespace: dict = {}
        objc.loadBundle(
            "AVFoundation",
            namespace,
            bundle_path=_AVFRAMEWORK_PATH,
            scan_classes=True,
        )
    device = namespace.get("AVCaptureDevice")
    if device is None:
        return None
    return device, NSDate, NSDefaultRunLoopMode, NSRunLoop


def mic_status() -> tuple[str, str]:
    """Return (status, detail) for the microphone, never raising.

    status is one of authorized / denied / restricted / notDetermined /
    unknown. detail explains which source produced it.
    """
    loaded = _av_capture_device()
    if loaded is None:
        return "unknown", "AVFoundation unavailable (pyobjc-core not importable)"
    device, _date, _mode, _loop = loaded
    try:
        raw = int(device.authorizationStatusForMediaType_(_MEDIA_TYPE_AUDIO))
    except Exception as exc:  # noqa: BLE001 - never fail the launcher on a probe
        return "unknown", f"AVFoundation status query failed: {exc}"
    return MIC_STATUS_NAMES.get(raw, f"unknown({raw})"), "AVFoundation AVCaptureDevice"


def request_mic_access(timeout_s: float = 60.0) -> tuple[str, str]:
    """Ask macOS once for microphone access, then return (status, detail).

    Shows the system prompt when the decision is notDetermined. If a decision
    already exists this returns immediately (no prompt). If the prompt is
    shown but nobody answers within timeout_s, the status stays
    notDetermined and detail says so - the caller must not pretend otherwise.
    """
    loaded = _av_capture_device()
    if loaded is None:
        # No AVFoundation in this runtime (pyobjc-core is a dev/calendar dep
        # here). Opening the input device is still a real TCC request: macOS
        # attributes it to the responsible app and shows its prompt, and it is
        # the only way to surface the dialog without PyObjC.
        probe = device_probe(seconds=1.0)
        if probe["ok"]:
            level = _level_label(probe.get("peak"))
            return (
                "unknown",
                f"opened the input device to surface the macOS prompt "
                f"({probe['device'] or 'default input'}, level {level}); "
                "AVFoundation is not available here to read the decision",
            )
        return "denied", f"could not open the input device: {probe['error']}"
    device, NSDate, NSDefaultRunLoopMode, NSRunLoop = loaded

    state: dict[str, object] = {"done": False, "granted": None}

    def _handler(granted) -> None:  # noqa: ANN001 - ObjC block signature
        state["granted"] = bool(granted)
        state["done"] = True

    try:
        device.requestAccessForMediaType_completionHandler_(
            _MEDIA_TYPE_AUDIO, _handler
        )
    except Exception as exc:  # noqa: BLE001 - report, never crash the app
        return "unknown", f"requestAccess failed: {exc}"

    deadline = time.monotonic() + max(0.0, float(timeout_s))
    run_loop = NSRunLoop.currentRunLoop()
    while not state["done"] and time.monotonic() < deadline:
        run_loop.runMode_beforeDate_(
            NSDefaultRunLoopMode, NSDate.dateWithTimeIntervalSinceNow_(0.1)
        )

    status, _detail = mic_status()
    if state["done"]:
        return status, "system prompt answered"
    return status, f"no answer within {timeout_s:.0f}s (prompt dismissed or unseen)"


def device_probe(seconds: float = DEVICE_PROBE_S, device=None, fallbacks=None) -> dict:
    """Open an input for `seconds` and report the level.

    Walks the same fallback chain as the wake loop (`jarvis.mic`), so the
    number this prints is the number the app will actually hear. An all-zero
    capture is reported as silence: it is the fingerprint of a denied
    microphone or a deaf device, but it is not proof, so the caller prints it
    as a hint next to the TCC status.
    """
    from . import mic

    result: dict = {"ok": False, "device": None, "rms": None, "peak": None, "error": None,
                    "fallback_used": False, "label": None}
    try:
        clip, info = mic.capture_with_fallback(
            16000,
            max(0.5, float(seconds)),
            primary=device,
            fallbacks=fallbacks,
            logger=None,
            # A quiet window is not a dead device: sample several before deciding.
            probe_windows=mic.PROBE_WINDOWS,
        )
    except Exception as exc:  # noqa: BLE001 - PortAudio errors are strings, not types
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    import numpy as np

    samples = np.nan_to_num(np.asarray(clip.samples, dtype=np.float32),
                            nan=0.0, posinf=0.0, neginf=0.0)
    samples = np.clip(samples, -1.0, 1.0)
    result["ok"] = True
    result["device"] = info.get("device") or info.get("label")
    result["label"] = info.get("label")
    result["rms"] = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
    result["peak"] = mic.peak_of(samples)
    result["level"] = mic.level_label(result["peak"])
    result["fallback_used"] = bool(info.get("fallback_used"))
    return result


def run_mic_check(request: bool = False, timeout_s: float = 60.0, device=None,
                  device_fallback=None) -> dict:
    """Collect the full microphone picture: binaries, TCC status, device probe.

    Order matters: the TCC status is read *before* anything opens the device
    (that is the decision the caller must act on), the one explicit request is
    made only when the state is undecided, and the status is read again after
    the probe because opening the input can itself settle the decision. The
    final status is what gets reported; the initial one is kept alongside it.
    """
    status, detail = mic_status()
    initial_status, initial_detail = status, detail
    payload: dict = {
        "venv_python": venv_python(),
        "venv_python_312": venv_python_312(),
        "responsible_binary": responsible_binary(),
        "status_initial": initial_status,
        "status_initial_detail": initial_detail,
        "requested": False,
        "prompted": False,
    }
    if request and status in ("notDetermined", "unknown"):
        payload["requested"] = True
        status, detail = request_mic_access(timeout_s=timeout_s)
        payload["prompted"] = True
    elif request and status == "denied":
        detail = "already denied; enable it in System Settings"

    probe_kwargs: dict = {"seconds": max(0.5, DEVICE_PROBE_S), "device": device}
    if device_fallback is not None:
        # Only passed when a caller configured a chain, so the long-standing
        # device_probe(seconds, device) signature still works for callers/tests.
        probe_kwargs["fallbacks"] = device_fallback
    probe = device_probe(**probe_kwargs)
    payload["device"] = probe["device"]
    payload["device_fallbacks"] = device_fallback
    payload["device_fallback_used"] = bool(probe.get("fallback_used"))
    payload["device_ok"] = probe["ok"]
    payload["device_rms"] = probe["rms"]
    payload["device_peak"] = probe.get("peak")
    payload["device_error"] = probe["error"]
    peak = probe.get("peak") or 0.0
    payload["peak"] = peak
    # "granted" is the measured answer: did the device open AND return real
    # samples? A quiet room (peak 0.0009, thousands of nonzero samples) is a
    # working microphone; only an all-zero stream is a failure.
    payload["granted"] = bool(probe["ok"] and peak > MIC_DEAD_EPS)

    final_status, final_detail = mic_status()
    # A successful open is real evidence; never downgrade it to "unknown".
    if final_status == "unknown" and status != "unknown":
        final_status, final_detail = status, detail
    payload["status"] = final_status
    payload["status_detail"] = final_detail
    return payload


def _level_label(peak) -> str:
    """'dead' / 'quiet room' / 'ok' - never 'silence' for a live stream."""
    if peak is None:
        return "not measured"
    try:
        value = float(peak)
    except (TypeError, ValueError):
        return "not measured"
    if value <= MIC_DEAD_EPS:
        return "dead (all zeros)"
    return "quiet room" if value < MIC_QUIET_PEAK else "ok"


def _device_name(payload: dict) -> str:
    """The real resolved device name, e.g. 'Wireless Microphone (system default)'."""
    name = str(payload.get("device") or payload.get("label") or "").strip()
    if not name or name in ("default input", "system default"):
        from . import mic

        name = mic.resolved_label(None)
        return f"{name} (system default)"
    return name


def format_report(payload: dict) -> list[str]:
    """Stable, greppable lines. Apps log them verbatim into app.log."""
    lines = [f"mic binary: {payload['venv_python']}"]
    if payload.get("venv_python_312") and payload["venv_python_312"] != payload["venv_python"]:
        lines.append(f"mic venv python3.12: {payload['venv_python_312']}")
    lines.append(f"mic responsible binary: {payload['responsible_binary']}")

    peak = payload.get("peak")
    if payload.get("device_ok"):
        peak_text = f"{peak:.4f}" if isinstance(peak, (int, float)) else "n/a"
        lines.append(
            f"mic device: {_device_name(payload)} (peak {peak_text}, {_level_label(peak)})"
        )
        if isinstance(peak, (int, float)) and peak <= MIC_DEAD_EPS:
            lines.append(f"mic warning: {_device_name(payload)} is silent; check it is on and not muted")
        if payload.get("device_fallback_used"):
            lines.append(
                f"mic fallback: captured from {_device_name(payload)} (primary was dead)"
            )
    elif payload.get("device_error"):
        lines.append(f"mic device: open failed - {payload['device_error']}")

    if "granted" in payload:
        peak_text = f"{peak:.4f}" if isinstance(peak, (int, float)) else "n/a"
        lines.append(f"mic check: peak={peak_text} granted={payload['granted']}")

    detail = payload.get("status_detail") or ""
    # Informational only: AI-OS is a script bundle, so macOS records the mic
    # decision against the interpreter, never against an "AI-OS" entry.
    lines.append(f"mic tcc status: {payload['status']}" + (f" ({detail})" if detail else ""))

    initial = payload.get("status_initial")
    if initial and initial != payload.get("status"):
        lines.append(f"mic status at start: {initial}")
    if payload.get("prompted"):
        lines.append("mic prompt: requested once (system dialog, if any, is macOS-owned)")
    return lines


def dumps(payload: dict) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)


# ---------------------------------------------------------------------------
# Full `jarvis doctor` (ledger row 2352 item 4)
#
# One row per check: pass / warn / fail, a short detail and a fix hint. Every
# probe is injectable so tests touch no mic, network, disk or Keychain. Key
# checks report env-var NAMES only; a value is never read into a report.
# ---------------------------------------------------------------------------

MIN_DISK_FAIL_GB = 2.0
MIN_DISK_WARN_GB = 5.0
_ENV_NAME_RE = re.compile(r"[A-Z][A-Z0-9_]{2,}")  # always fullmatch: `$` accepts a trailing newline
_NPX_VERSION_RE = re.compile(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?")


@dataclass
class Check:
    name: str
    status: str  # pass | warn | fail
    detail: str = ""
    fix: str = ""


def _http_ok(url: str, timeout: float) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - local config URL
            return 200 <= int(resp.status) < 500
    except Exception:  # noqa: BLE001 - unreachable is the answer, not an error
        return False


def _disk_free_gb(path: Path) -> float:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free / 1e9


def _hf_cache_dir() -> Path:
    explicit = os.environ.get("HF_HUB_CACHE")
    if explicit:
        return Path(explicit).expanduser()
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home).expanduser() / "hub"
    return Path("~/.cache/huggingface/hub").expanduser()


def _hf_present(cache: Path, repo: str) -> bool:
    return (cache / ("models--" + repo.replace("/", "--"))).is_dir()


def _check_mic(mic: Callable[[], tuple[str, str]]) -> Check:
    status, detail = mic()
    if status == "authorized":
        return Check("microphone", "pass", "access granted")
    if status == "notDetermined":
        return Check("microphone", "warn", "not asked yet",
                     "Run: jarvis doctor mic --request (macOS shows the permission prompt once)")
    if status in ("denied", "restricted"):
        return Check("microphone", "fail", f"access {status}",
                     "System Settings > Privacy & Security > Microphone: switch the Jarvis/Python entry on, "
                     "or add it with '+' (jarvis doctor mic prints the exact binary)")
    return Check("microphone", "warn", f"state unknown ({detail})", "Run: jarvis doctor mic")


def _check_stt(raw: dict, cache: Path) -> Check:
    stage = ((raw.get("pipeline") or {}).get("stages") or {}).get("stt", "faster_whisper")
    if stage != "faster_whisper":
        return Check("stt model", "pass", f"stage '{stage}' needs no local Whisper download")
    size = ((raw.get("stt") or {}).get("faster_whisper") or {}).get("model") or "small"
    repo = f"Systran/faster-whisper-{size}"
    if _hf_present(cache, repo):
        return Check("stt model", "pass", f"faster-whisper {size} cached")
    return Check("stt model", "fail", f"faster-whisper {size} not downloaded",
                 "It downloads on first run (internet needed once). Or run: jarvis run --mode file "
                 "--input tests/fixtures/hello.wav")


def _has_english_helper() -> bool:
    """A real load (about 1 s): the package can be there and still fail, e.g. with a too-new torch."""
    try:
        import spacy

        spacy.load("en_core_web_sm")
    except Exception:  # noqa: BLE001 - any failure means English speech will not work
        return False
    return True


def _check_tts(raw: dict, cache: Path, english_helper: Callable[[], bool]) -> Check:
    stage = ((raw.get("pipeline") or {}).get("stages") or {}).get("tts", "kokoro")
    if stage != "kokoro":
        return Check("tts model", "pass", f"stage '{stage}' needs no local Kokoro download")
    kokoro = (raw.get("tts") or {}).get("kokoro") or {}
    voice = (kokoro.get("routing") or {}).get("english_voice") or kokoro.get("voice") or "af_heart"
    if kokoro_lang_for_voice(voice) in ("a", "b") and not english_helper():
        return Check("tts model", "fail", f"English voice {voice} needs en_core_web_sm, which cannot be loaded (missing or broken)",
                     'Go online and run "Install AI-OS.command" again (it installs en_core_web_sm)')
    repo = kokoro.get("model_repo") or "hexgrad/Kokoro-82M"
    if _hf_present(cache, repo):
        return Check("tts model", "pass", f"{repo} cached")
    return Check("tts model", "fail", f"{repo} not downloaded",
                 "It downloads on first run (internet needed once; about 330 MB)")


def _llm_health_url(profile: dict) -> str:
    base = str(profile.get("base_url") or "").rstrip("/")
    if profile.get("stage") == "ollama_native":
        return base + "/api/tags"
    return base + "/models"


def _check_llm(cfg, http_get: Callable[[str, float], bool]) -> Check:
    raw = cfg.raw
    name = (raw.get("llm") or {}).get("active_profile")
    profiles = (raw.get("llm") or {}).get("profiles") or {}
    profile = profiles.get(name)
    if not profile:
        return Check("llm server", "fail", f"active profile {name!r} is not defined",
                     "Set llm.active_profile to one of: " + ", ".join(sorted(profiles)))
    url = _llm_health_url(profile)
    try:
        up = http_get(url, 2.0)
    except Exception as exc:  # noqa: BLE001 - a broken probe is a failed row, not a crash
        return Check("llm server", "fail", f"{name}: probe error {type(exc).__name__}: {exc}", "Check llm.profiles base_url")
    if up:
        return Check("llm server", "pass", f"{name} answers at {profile.get('base_url')}")
    hint = ("Start Splash (Splash.app, port 8000)" if profile.get("stage") != "ollama_native"
            else "Start Ollama (ollama serve)")
    return Check("llm server", "fail", f"{name} not reachable at {profile.get('base_url')}",
                 f"{hint}, or switch llm.active_profile")


def _env_names(node, found: set[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if str(key).endswith("_env") and isinstance(value, str) and _ENV_NAME_RE.fullmatch(value.strip()):
                found.add(value.strip())
            _env_names(value, found)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _env_names(item, found)


class _KeychainProbe:
    """A Keychain stand-in built from an injected ``key_in_keychain(name)`` probe (tests, dry runs)."""

    def __init__(self, probe: Callable[[str], bool]):
        self._probe = probe

    def get(self, service: str, account: str) -> str | None:
        return "present" if self._probe(account) else None


def _check_keys(raw: dict, env: dict, key_in_keychain: Callable[[str], bool]) -> Check:
    names: set[str] = set()
    _env_names(raw, names)
    sarvam = ((raw.get("voice_selection") or {}).get("sarvam") or {}).get("api_key_env")
    if isinstance(sarvam, str):
        names.add(sarvam)
    if not names:
        return Check("keys", "pass", "no key variables configured")
    present, missing = [], []
    for name in sorted(names):
        has = bool((env.get(name) or "").strip())
        if not has and name == sarvam:
            try:
                has = bool(key_in_keychain(name))
            except Exception:  # noqa: BLE001
                has = False
        (present if has else missing).append(name)
    detail = "set: " + (", ".join(present) or "none")
    if not missing:
        return Check("keys", "pass", detail)
    return Check("keys", "warn", detail + "; not set (only needed for that feature): " + ", ".join(missing),
                 "Put NAME=value in your .env or the macOS Keychain for: " + ", ".join(missing)
                 + ". Names only are shown here, never values.")


def _check_disk(path: Path, disk_free_gb: Callable[[Path], float]) -> Check:
    free = float(disk_free_gb(path))
    detail = f"{free:.1f} GB free"
    if free < MIN_DISK_FAIL_GB:
        return Check("disk space", "fail", detail, "Free at least 5 GB: models and voice replies are stored under ~/.jarvis and ~/.cache")
    if free < MIN_DISK_WARN_GB:
        return Check("disk space", "warn", detail, "Free some space: under 5 GB left")
    return Check("disk space", "pass", detail)


def _command_name(command: str) -> str:
    """The executable's bare name, lower-case, without a Windows launcher suffix."""
    name = command.replace("\\", "/").rsplit("/", 1)[-1].lower()
    for suffix in (".cmd", ".exe", ".bat"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _npx_package(args) -> str:
    """The package spec npx would fetch: the first argument that is not an option."""
    for arg in args:
        if isinstance(arg, str) and not arg.startswith("-"):
            return arg
    return ""


def _is_pinned_npm_spec(spec: str) -> bool:
    """True only for a bare package with an exact ``@x.y.z`` version (no tag, no range)."""
    at = spec.find("@", 1) if spec.startswith("@") else spec.rfind("@")
    return at >= 0 and bool(_NPX_VERSION_RE.fullmatch(spec[at + 1:]))


def _check_mcp(raw: dict) -> Check:
    """J-38: ``npx -y <package>`` fetches whatever the registry serves that day.

    Read-only: the config is inspected, no server is started and nothing is resolved on PATH.
    A trailing ``@x.y.z`` is the only pinned form; ``@latest``, a range or no suffix all float.
    """
    section = raw.get("mcp") if isinstance(raw, dict) else None
    if not isinstance(section, dict):
        return Check("mcp servers", "pass", "no MCP servers configured")
    servers = section.get("servers")
    if not isinstance(servers, dict) or not servers:
        return Check("mcp servers", "pass", "no MCP servers configured")
    unpinned: list[str] = []
    for name, server in sorted(servers.items()):
        if not isinstance(server, dict):
            continue
        command, args = server.get("command"), server.get("args")
        if not isinstance(command, str) or _command_name(command) != "npx":
            continue
        if not isinstance(args, (list, tuple)) or not any(a in ("-y", "--yes") for a in args):
            continue
        package = _npx_package(args)
        if package and not _is_pinned_npm_spec(package):
            unpinned.append(f"{name} ({package})")
    if not unpinned:
        return Check("mcp servers", "pass", f"{len(servers)} configured, no unpinned npx -y")
    detail = "unpinned npx -y: " + ", ".join(unpinned)
    if section.get("enabled") is not True:
        detail += " (MCP is off; the risk starts when you enable it)"
    return Check(
        "mcp servers",
        "warn",
        detail,
        'Pin the package version, e.g. args: ["-y", "some-mcp-server@1.2.3"], or point command '
        "at an installed server binary",
    )


def mic_signal_probe(device) -> dict:
    """About 2 s from one device (no fallback: the point is to judge this one)."""
    from . import mic

    return mic.probe_device(device, windows=mic.PROBE_WINDOWS)


def _check_mic_signal(raw: dict, probe: Callable[[object], dict]) -> Check:
    from . import mic

    mic.set_gain(((raw.get("wake") or {}).get("push_to_talk") or {}).get("gain", 1.0))
    configured = ((raw.get("wake") or {}).get("push_to_talk") or {}).get("device")
    device, missing = mic.choose_input(configured)
    result = probe(device)
    name = mic.resolved_label(device)
    peak = result.get("peak")
    prefix = f"'{missing}' not found, using the system default; " if missing else ""
    if peak is None:
        return Check("mic signal", "warn", f"{prefix}could not record from '{name}': {result.get('error')}",
                     "Check the mic is connected, or pick another in Settings > Voice > Input device")
    if not mic.stream_alive(peak):
        return Check("mic signal", "warn", f"{prefix}'{name}' is silent (peak {peak:.4f})",
                     "Check it is on, charged and not muted, or pick another in Settings > Voice > Input device")
    return Check("mic signal", "warn" if missing else "pass", f"{prefix}'{name}' peak {peak:.4f}",
                 "Pick the mic again in Settings > Voice > Input device" if missing else "")


def run_full_check(
    cfg,
    *,
    mic_signal: Callable[[object], dict] | None = None,
    mic: Callable[[], tuple[str, str]] | None = None,
    http_get: Callable[[str, float], bool] | None = None,
    which: Callable[[str], str | None] | None = None,
    disk_free_gb: Callable[[Path], float] | None = None,
    hf_cache_dir: Path | None = None,
    env: dict | None = None,
    key_in_keychain: Callable[[str], bool] | None = None,
    hardware_stats: tuple[float | None, float | None] | None = None,
    english_helper: Callable[[], bool] | None = None,
) -> list[Check]:
    """Run every preflight check; a probe that raises becomes a failed row.

    ``hardware_stats`` is ``(ram_gb, free_disk_gb)`` for the hardware advice row;
    None reads the real machine (sysctl + the injected ``disk_free_gb`` probe).
    """
    mic = mic or mic_status
    http_get = http_get or _http_ok
    which = which or shutil.which
    disk_free_gb = disk_free_gb or _disk_free_gb
    cache = Path(hf_cache_dir) if hf_cache_dir is not None else _hf_cache_dir()
    env = os.environ if env is None else env
    secrets_backend = None  # None = the real Keychain backend; an injected probe becomes a fake one
    if key_in_keychain is None:
        from . import keychain

        key_in_keychain = lambda name: keychain.key_available(name)  # noqa: E731
    else:
        secrets_backend = _KeychainProbe(key_in_keychain)
    raw = cfg.raw

    def ffmpeg() -> Check:
        found = which("ffmpeg")
        if found:
            return Check("ffmpeg", "pass", "found")
        return Check("ffmpeg", "fail", "not on PATH", "Install it: brew install ffmpeg (browser voice and audio conversion need it)")

    probes: list[tuple[str, Callable[[], Check]]] = [
        ("microphone", lambda: _check_mic(mic)),
        ("stt model", lambda: _check_stt(raw, cache)),
        ("tts model", lambda: _check_tts(raw, cache, english_helper or _has_english_helper)),
        ("llm server", lambda: _check_llm(cfg, http_get)),
        ("mcp servers", lambda: _check_mcp(raw)),
        ("ffmpeg", ffmpeg),
        ("disk space", lambda: _check_disk(Path("~/.jarvis").expanduser(), disk_free_gb)),
    ]
    # Row 2426: listen to the chosen mic, only when the caller gives a probe and access is already granted
    # (opening an undecided mic would raise the macOS prompt).
    if mic_signal is not None and mic()[0] == "authorized":
        probes.insert(1, ("mic signal", lambda: _check_mic_signal(raw, mic_signal)))
    # P3-14 (C-OJ-11): hardware-aware first-run advice, behind `doctor.hardware_advice`.
    # Read-only: RAM from hw.memsize, free disk from the injected probe, download sizes
    # from this app's own model table. No install, no download, no other project's tiers.
    from . import doctor_hardware

    if doctor_hardware.advice_enabled(raw):
        def hardware() -> Check:
            if hardware_stats is not None:
                ram_gb, free_gb = hardware_stats
            else:
                ram_gb = doctor_hardware.total_ram_gb()
                try:
                    free_gb = float(disk_free_gb(Path("~/.jarvis").expanduser()))
                except Exception:  # noqa: BLE001 - an unreadable disk leaves the field None
                    free_gb = None
            advice = doctor_hardware.advise(raw, ram_gb=ram_gb, free_disk_gb=free_gb)
            return Check("hardware", advice.status, advice.detail, advice.fix)

        probes.append(("hardware", hardware))
    out: list[Check] = []
    for name, probe in probes:
        try:
            out.append(probe())
        except Exception as exc:  # noqa: BLE001
            out.append(Check(name, "fail", f"{type(exc).__name__}: {exc}", "Run this check alone and report the error"))
    # Row 2397: the secret checks (.env mode and git-ignore; keys needed by features that are on) use the
    # one resolver: environment, Keychain, project .env. They replace the older name-only "keys" probe.
    from . import doctor_secrets

    out.extend(doctor_secrets.run_checks(raw, env=env, backend=secrets_backend))
    return out


def overall_exit_code(checks: list[Check]) -> int:
    return 1 if any(c.status == "fail" for c in checks) else 0


def format_table(checks: list[Check]) -> list[str]:
    passed = sum(c.status == "pass" for c in checks)
    lines = [f"jarvis doctor: {passed}/{len(checks)} checks passed", ""]
    for c in checks:
        lines.append(f"{c.status.upper():<5} {c.name:<12} {c.detail}")
        if c.fix and c.status != "pass":
            lines.append(f"      fix: {c.fix}")
    return lines


def checks_payload(checks: list[Check]) -> dict:
    return {"ok": overall_exit_code(checks) == 0, "checks": [asdict(c) for c in checks]}
