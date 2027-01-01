"""Hardware-aware first-run advice for ``jarvis doctor`` (P3-14 / C-OJ-11).

Tells a new user, before the first download, what this machine can carry:
total RAM, free disk, the approximate first-run download for the configured
models and one suggested hardware profile. All probes are injectable, so tests
never read the real machine.

The profile table is this project's own: it is keyed by RAM and names the
faster-whisper model this app already ships or can run locally. It is not a copy
of another assistant's model table, and it never installs or downloads
anything; it only prints advice.

Config: ``doctor.hardware_advice: true`` (default false) adds one ``hardware``
row to ``jarvis doctor``. The row is read-only: ``sysctl -n hw.memsize`` and
``shutil.disk_usage``.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "KOKORO_DOWNLOAD_MB",
    "MIN_RAM_FAIL_GB",
    "MIN_RAM_WARN_GB",
    "PROFILE_TIERS",
    "TIER_BY_NAME",
    "WAKE_WORD_DOWNLOAD_MB",
    "WHISPER_DOWNLOAD_MB",
    "Advice",
    "DownloadEstimate",
    "Tier",
    "advice_enabled",
    "advise",
    "estimate_download",
    "format_mb",
    "free_disk_gb",
    "suggest_tier",
    "total_ram_gb",
]

# Approximate on-disk download for the faster-whisper repos this app names
# (Systran/faster-whisper-<size>). Numbers are rounded and only used for
# first-run advice, never for a check that claims an exact size.
WHISPER_DOWNLOAD_MB: dict[str, int] = {
    "tiny": 75,
    "tiny.en": 75,
    "base": 145,
    "base.en": 145,
    "small": 484,
    "small.en": 484,
    "medium": 1_530,
    "medium.en": 1_530,
    "large-v2": 3_090,
    "large-v3": 3_090,
}

KOKORO_DOWNLOAD_MB = 330  # hexgrad/Kokoro-82M, the shipped TTS model
WAKE_WORD_DOWNLOAD_MB = 4  # openWakeWord v0.5.1 assets (~3.70 MB)

MIN_RAM_FAIL_GB = 4.0
MIN_RAM_WARN_GB = 8.0
DISK_HEADROOM_GB = 2.0
DISK_WARN_HEADROOM_GB = 5.0


@dataclass(frozen=True)
class Tier:
    """One hardware profile: a name, the RAM it starts at, and its STT model."""

    name: str
    min_ram_gb: float
    stt_model: str
    note: str


# Highest first: suggest_tier picks the first tier the machine reaches.
PROFILE_TIERS: tuple[Tier, ...] = (
    Tier("quality", 32.0, "medium", "medium Whisper + Kokoro; room for the LLM beside it"),
    Tier("balanced", 16.0, "small", "the shipped default: small Whisper + Kokoro"),
    Tier("light", 8.0, "base", "base Whisper + Kokoro; lighter and faster"),
    Tier("minimal", 0.0, "tiny", "tiny Whisper + Kokoro; weakest accuracy, especially Hindi"),
)
TIER_BY_NAME = {tier.name: tier for tier in PROFILE_TIERS}


@dataclass(frozen=True)
class DownloadEstimate:
    """First-run download for the models this config names."""

    total_mb: float
    parts: tuple[tuple[str, float], ...] = ()
    unknown: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "total_mb": round(self.total_mb),
            "parts": [{"name": name, "mb": round(mb)} for name, mb in self.parts],
            "unknown": list(self.unknown),
        }


@dataclass(frozen=True)
class Advice:
    status: str  # pass | warn | fail
    detail: str
    fix: str = ""
    ram_gb: float | None = None
    free_disk_gb: float | None = None
    estimated_download_mb: float = 0.0
    suggested_profile: str = ""
    suggested_stt_model: str = ""
    suggested_llm_profile: str = ""
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "detail": self.detail,
            "fix": self.fix,
            "ram_gb": None if self.ram_gb is None else round(self.ram_gb, 1),
            "free_disk_gb": None if self.free_disk_gb is None else round(self.free_disk_gb, 1),
            "estimated_download_mb": round(self.estimated_download_mb),
            "suggested_profile": self.suggested_profile,
            "suggested_stt_model": self.suggested_stt_model,
            "suggested_llm_profile": self.suggested_llm_profile,
            "notes": list(self.notes),
        }


def advice_enabled(raw: dict | None) -> bool:
    """The flag: ``doctor.hardware_advice`` (default false)."""
    section = (raw or {}).get("doctor")
    if not isinstance(section, dict):
        return False
    from .memory import flag_enabled

    return flag_enabled(section.get("hardware_advice", False))


def _memsize_bytes() -> int | None:
    """Physical RAM in bytes via the read-only ``sysctl`` (macOS)."""
    try:
        out = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        value = int(out.stdout.strip())
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def total_ram_gb(read_bytes=None) -> float | None:
    """Total physical RAM in GB as macOS labels it (GiB); None when unreadable."""
    try:
        value = read_bytes() if read_bytes is not None else _memsize_bytes()
        if value is None:
            return None
        gb = float(value) / (1024 ** 3)
    except (TypeError, ValueError, OSError):
        return None
    return gb if gb > 0 else None


def free_disk_gb(path: str | Path = "~/.jarvis") -> float | None:
    """Free space on the volume holding ``path`` (walks up to the first existing parent)."""
    probe = Path(path).expanduser()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free / 1e9
    except OSError:
        return None


def format_mb(mb: float) -> str:
    """Human size: MB under 1 GB, GB with one decimal above."""
    if mb >= 1000:
        return f"{mb / 1000:.1f} GB"
    return f"{max(0, round(mb))} MB"


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _stt_model(raw: dict) -> str:
    stages = _dict(_dict(raw.get("pipeline")).get("stages"))
    if stages.get("stt", "faster_whisper") != "faster_whisper":
        return ""
    return str(_dict(_dict(raw.get("stt")).get("faster_whisper")).get("model") or "small")


def _tts_repo(raw: dict) -> str:
    stages = _dict(_dict(raw.get("pipeline")).get("stages"))
    if stages.get("tts", "kokoro") != "kokoro":
        return ""
    return str(_dict(_dict(raw.get("tts")).get("kokoro")).get("model_repo") or "hexgrad/Kokoro-82M")


def _wake_enabled(raw: dict) -> bool:
    return bool(_dict(_dict(raw.get("wake")).get("wake_word")).get("enabled", True))


def estimate_download(raw: dict) -> DownloadEstimate:
    """Approximate first-run download for the configured STT, TTS and wake assets."""
    parts: list[tuple[str, float]] = []
    unknown: list[str] = []
    stt = _stt_model(raw)
    if stt:
        size = WHISPER_DOWNLOAD_MB.get(stt)
        if size is None:
            unknown.append(f"faster-whisper {stt}")
        else:
            parts.append((f"faster-whisper {stt}", float(size)))
    repo = _tts_repo(raw)
    if repo:
        if repo == "hexgrad/Kokoro-82M":
            parts.append(("Kokoro", float(KOKORO_DOWNLOAD_MB)))
        else:
            unknown.append(repo)
    if _wake_enabled(raw):
        parts.append(("wake word", float(WAKE_WORD_DOWNLOAD_MB)))
    return DownloadEstimate(total_mb=sum(mb for _name, mb in parts), parts=tuple(parts), unknown=tuple(unknown))


def suggest_tier(ram_gb: float | None) -> Tier:
    """The first profile the machine reaches; unknown RAM gets the shipped default."""
    if ram_gb is None:
        return TIER_BY_NAME["balanced"]
    for tier in PROFILE_TIERS:
        if ram_gb >= tier.min_ram_gb:
            return tier
    return TIER_BY_NAME["minimal"]


def _active_llm(raw: dict) -> str:
    return str(_dict(raw.get("llm")).get("active_profile") or "")


def advise(
    raw: dict,
    *,
    ram_gb: float | None,
    free_disk_gb: float | None,
    active_llm: str | None = None,
) -> Advice:
    """One advice row: RAM, disk, download estimate and the suggested profile."""
    tier = suggest_tier(ram_gb)
    estimate = estimate_download(raw)
    stt = _stt_model(raw)
    llm = (active_llm if active_llm is not None else _active_llm(raw)).strip()

    ram_text = "RAM unknown" if ram_gb is None else f"{ram_gb:.1f} GB RAM"
    disk_text = "free disk unknown" if free_disk_gb is None else f"{free_disk_gb:.1f} GB free"
    download_text = f"first-run download about {format_mb(estimate.total_mb)}"
    if estimate.unknown:
        download_text += " (plus " + ", ".join(estimate.unknown) + ", size unknown)"
    detail = f"{ram_text}, {disk_text}; {download_text}; suggested profile: {tier.name} ({tier.stt_model})"
    notes = [tier.note]

    status = "pass"
    fixes: list[str] = []

    if ram_gb is None:
        status = "warn"
        fixes.append("RAM could not be read; run `sysctl -n hw.memsize` by hand to confirm this Mac's memory")
    elif ram_gb < MIN_RAM_FAIL_GB:
        status = "fail"
        fixes.append(
            f"{ram_gb:.1f} GB RAM is below the {MIN_RAM_FAIL_GB:.0f} GB floor: use the minimal profile "
            f"(stt.faster_whisper.model: {TIER_BY_NAME['minimal'].stt_model})"
        )
    elif ram_gb < MIN_RAM_WARN_GB:
        status = "warn"
        fixes.append(
            f"{ram_gb:.1f} GB RAM is tight: set stt.faster_whisper.model: {tier.stt_model} and keep one app open"
        )

    needed_gb = (estimate.total_mb / 1000.0) + DISK_HEADROOM_GB
    if free_disk_gb is not None:
        if free_disk_gb < needed_gb:
            status = "fail"
            fixes.append(
                f"free at least {needed_gb:.1f} GB before the first run "
                f"({format_mb(estimate.total_mb)} download + {DISK_HEADROOM_GB:.0f} GB headroom)"
            )
        elif free_disk_gb < needed_gb + DISK_WARN_HEADROOM_GB:
            if status == "pass":
                status = "warn"
            fixes.append(f"only {free_disk_gb:.1f} GB free; the first run needs about {needed_gb:.1f} GB")

    if stt and stt != tier.stt_model and stt in WHISPER_DOWNLOAD_MB:
        configured_mb = WHISPER_DOWNLOAD_MB[stt]
        tier_mb = WHISPER_DOWNLOAD_MB.get(tier.stt_model, 0)
        if configured_mb > tier_mb:
            fixes.append(
                f"stt.faster_whisper.model is {stt!r} ({format_mb(configured_mb)}); "
                f"{tier.stt_model!r} ({format_mb(tier_mb)}) suits this machine better"
            )

    suggested_llm = llm
    if ram_gb is not None and ram_gb < 16.0 and llm == "splash":
        # Splash's shipped profile carries a 16 GiB memory cap (config comment);
        # below that, the Ollama profile is the honest suggestion.
        suggested_llm = "ollama"
        fixes.append("below 16 GB RAM, llm.active_profile: ollama fits better than Splash's 16 GiB model")

    return Advice(
        status=status,
        detail=detail,
        fix=" ".join(fixes),
        ram_gb=ram_gb,
        free_disk_gb=free_disk_gb,
        estimated_download_mb=estimate.total_mb,
        suggested_profile=tier.name,
        suggested_stt_model=tier.stt_model,
        suggested_llm_profile=suggested_llm,
        notes=tuple(notes + list(estimate.unknown)),
    )
