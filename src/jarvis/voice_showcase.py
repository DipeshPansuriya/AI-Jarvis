"""Voice Showcase: hear every model/voice with one fixed sample before choosing.

The showcase is the "try before you select" control for Settings > Voice. It
lists the catalog (``settings.tts_model_options``): all 36 Kokoro-82M voices,
plus Sarvam bulbul:v3 (and any already-configured Sarvam model) only when
``SARVAM_API_KEY`` is set. Without the key Sarvam is listed disabled with the
reason, never silently dropped.

Contract:
  * one fixed Hinglish sample (``SHOWCASE_SAMPLE``) is synthesized for every
    preview, so entries are comparable to each other;
  * Kokoro is local and free - no key, no network, no confirmation;
  * Sarvam is paid. A preview requires explicit confirmation (unless the user
    turned it off) and is counted in an append-only usage ledger that enforces
    a USD budget and a preview cap. Nothing is ever previewed automatically:
    every entry needs a click, and only one preview runs at a time;
  * the API key is read from the environment by the Sarvam adapter and is
    never stored, logged or returned here.

Synthesize/playback stay separate: this module synthesizes and books usage;
the Qt panel writes the clip to a temp wav and plays it through the same
afplay path as replies (see ``voice_showcase_ui``). Tests inject a fake
synthesizer/player, so the suite makes no live paid calls and touches no audio
hardware.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import keychain
from .config import sarvam_tts_cfg
from .settings import KOKORO_VOICES, tts_model_options
from .stages import KokoroTts, SarvamTts
from .stages.base import AudioClip

# Fixed sample for every preview. Hinglish, ~5-8s at Kokoro's default speed,
# short enough that a paid Sarvam preview stays cheap. Deliberately not
# configurable: the point is that every entry is heard with the same words.
SHOWCASE_SAMPLE = (
    "Namaste! Main Jarvis hoon. Aap kaise hain? "
    "Kya aapko bataoonga, ya kuch aur?"
)
SAMPLE_CHARS = len(" ".join(SHOWCASE_SAMPLE.split()))

DEFAULT_BUDGET_USD = 1.0
DEFAULT_MAX_PREVIEWS = 10
DEFAULT_USAGE_LOG = "~/.jarvis/voice/showcase_usage.jsonl"


class PreviewError(RuntimeError):
    """Base class for a refused or failed preview."""


class PreviewUnavailable(PreviewError):
    """The entry cannot be previewed right now (no key, disabled, off)."""


class PreviewConfirmationRequired(PreviewError):
    """A paid preview needs explicit confirmation before spending."""

    def __init__(self, plan: "PreviewPlan"):
        super().__init__(plan.reason or "paid preview requires confirmation")
        self.plan = plan


class PreviewBudgetExceeded(PreviewError):
    """The preview budget/cap would be exceeded by this preview."""

    def __init__(self, message: str):
        super().__init__(message)


# ---------------------------------------------------------------------------
# targets and catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreviewTarget:
    """One model/voice to synthesize the fixed sample with."""

    id: str
    provider: str  # "kokoro" | "sarvam"
    model: str
    voice: str


@dataclass(frozen=True)
class PreviewPlan:
    """The decision for one target, computed before any spend."""

    target: PreviewTarget
    available: bool
    paid: bool
    requires_confirmation: bool
    estimated_cost_usd: float
    priced: bool
    reason: str = ""
    budget_reason: str = ""

    @property
    def disabled(self) -> bool:
        return not self.available


@dataclass(frozen=True)
class ShowcaseEntry:
    """A catalog row: a target plus its current availability snapshot."""

    target: PreviewTarget
    available: bool
    reason: str = ""


def target_from_entry(entry: dict) -> PreviewTarget:
    """Build a target from a ``tts_model_options`` row."""
    provider = str(entry.get("provider") or "kokoro")
    if provider == "kokoro":
        return PreviewTarget(
            id=str(entry["id"]),
            provider="kokoro",
            model=str(entry.get("model") or "hexgrad/Kokoro-82M"),
            voice=str(entry["voice"]),
        )
    return PreviewTarget(
        id=str(entry["id"]),
        provider="sarvam",
        model=str(entry.get("model") or ""),
        voice=str(entry.get("voice") or ""),
    )


def showcase_catalog(
    merged: dict, *, backend: keychain.KeychainBackend | None = None
) -> list[ShowcaseEntry]:
    """Every previewable entry, with Sarvam present-but-disabled when keyless.

    Kokoro: all 36 voices. Sarvam: bulbul:v3 plus any configured model, only
    when its key is reachable - the env var or the Keychain, the same source
    the Settings form uses; without a key one disabled row carrying the reason,
    so the UI can explain instead of silently omitting it.

    ``backend`` is an injected Keychain (tests); None means the process default.
    """
    entries: list[ShowcaseEntry] = [
        ShowcaseEntry(target=target_from_entry(option), available=True)
        for option in tts_model_options(merged, "kokoro", backend=backend)
    ]
    sarvam_options = tts_model_options(merged, "sarvam", backend=backend)
    if sarvam_options:
        entries.extend(
            ShowcaseEntry(target=target_from_entry(option), available=True)
            for option in sarvam_options
        )
    else:
        sarvam = ((merged.get("voice_selection") or {}).get("sarvam") or {})
        api_env = str(sarvam.get("api_key_env") or "SARVAM_API_KEY")
        model = str(((sarvam.get("tts") or {}).get("model")) or "bulbul:v3")
        persona = str(((sarvam.get("tts") or {}).get("persona")) or "")
        entries.append(
            ShowcaseEntry(
                target=PreviewTarget(
                    id=f"disabled:{model}",
                    provider="sarvam",
                    model=model,
                    voice=persona,
                ),
                available=False,
                reason=f"${api_env} is not set, so Sarvam previews are unavailable",
            )
        )
    return entries


def target_for_model(merged: dict, model_id: str, provider: str | None = None) -> PreviewTarget:
    """Target for the Settings model row's current value (draft or saved)."""
    provider = provider or str(
        ((merged.get("voice_selection") or {}).get("provider")) or "kokoro"
    )
    model_id = str(model_id or "").strip()
    if provider == "kokoro":
        kokoro = ((merged.get("tts") or {}).get("kokoro") or {})
        return PreviewTarget(
            id=model_id,
            provider="kokoro",
            model=str(kokoro.get("model_repo") or "hexgrad/Kokoro-82M"),
            voice=model_id,
        )
    sarvam = ((merged.get("voice_selection") or {}).get("sarvam") or {})
    return PreviewTarget(
        id=model_id,
        provider="sarvam",
        model=model_id,
        voice=str(((sarvam.get("tts") or {}).get("persona")) or ""),
    )


# ---------------------------------------------------------------------------
# plans and cost gates
# ---------------------------------------------------------------------------


def showcase_config(merged: dict) -> dict:
    """Showcase settings with defaults for older configs (never raises)."""
    voice = merged.get("voice") if isinstance(merged, dict) else None
    showcase = voice.get("showcase") if isinstance(voice, dict) else None
    showcase = showcase if isinstance(showcase, dict) else {}
    return {
        "enabled": bool(showcase.get("enabled", True)),
        "require_confirmation": bool(showcase.get("require_confirmation", True)),
        "budget_usd": float(showcase.get("budget_usd", DEFAULT_BUDGET_USD)),
        "max_previews": int(showcase.get("max_previews", DEFAULT_MAX_PREVIEWS)),
        "usage_log": str(showcase.get("usage_log") or DEFAULT_USAGE_LOG),
    }


def _sarvam_price(merged: dict) -> float:
    sarvam = ((merged.get("voice_selection") or {}).get("sarvam") or {})
    pricing = sarvam.get("pricing") or {}
    try:
        return float(pricing.get("usd_per_million_chars") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _sarvam_api_env(merged: dict) -> str:
    sarvam = ((merged.get("voice_selection") or {}).get("sarvam") or {})
    return str(sarvam.get("api_key_env") or "SARVAM_API_KEY")


def plan_preview(
    merged: dict,
    target: PreviewTarget,
    ledger: "ShowcaseLedger | None" = None,
    *,
    backend: keychain.KeychainBackend | None = None,
) -> PreviewPlan:
    """Decide whether ``target`` can be previewed, before spending anything.

    Kokoro: available, free, no confirmation. Sarvam: available only with its
    key reachable - the env var or the Keychain, same precedence as the rest
    of the app - plus the enabled flag and budget; it requires confirmation
    unless the user disabled it, and always when the price is unknown (0.0),
    because an unpriced request cannot be capped in USD.

    ``backend`` is an injected Keychain (tests); None means the process default.
    """
    cfg = showcase_config(merged)
    if not cfg["enabled"]:
        return PreviewPlan(target, False, False, False, 0.0, True,
                          "voice.showcase is disabled in Settings > Voice")

    if target.provider == "kokoro":
        if target.voice not in KOKORO_VOICES:
            return PreviewPlan(target, False, False, False, 0.0, True,
                               f"{target.voice!r} is not one of the 36 Kokoro voices")
        kokoro = ((merged.get("tts") or {}).get("kokoro") or {})
        if not kokoro.get("model_repo"):
            return PreviewPlan(target, False, False, False, 0.0, True,
                               "tts.kokoro.model_repo is not configured")
        ok, budget_reason = ledger.can_afford(0.0) if ledger is not None else (True, "")
        return PreviewPlan(
            target,
            available=ok,
            paid=False,
            requires_confirmation=False,
            estimated_cost_usd=0.0,
            priced=True,
            budget_reason=budget_reason,
        )

    # Sarvam: paid, gated by key + enabled flag + budget. The key comes from
    # the env var or the Keychain (keychain.api_key precedence), matching what
    # the Settings form offers - a key stored in the Keychain must be enough
    # to preview, or the form would list a model the Preview button refuses.
    api_env = _sarvam_api_env(merged)
    if not keychain.key_available(api_env, backend):
        return PreviewPlan(
            target, False, True, True, 0.0, False,
            f"${api_env} is not set in the environment or the Keychain, so "
            "Sarvam previews are unavailable",
        )
    sarvam = ((merged.get("voice_selection") or {}).get("sarvam") or {})
    if sarvam.get("enabled") is False:
        return PreviewPlan(
            target, False, True, True, 0.0, False,
            "voice_selection.sarvam.enabled is false, so Sarvam is not used",
        )
    price = _sarvam_price(merged)
    estimate = SAMPLE_CHARS / 1_000_000.0 * price
    priced = price > 0
    requires_confirmation = cfg["require_confirmation"] or not priced
    ok, budget_reason = (
        ledger.can_afford(estimate) if ledger is not None else (True, "")
    )
    if not ok:
        return PreviewPlan(
            target, False, True, requires_confirmation, estimate, priced,
            budget_reason=budget_reason,
        )
    return PreviewPlan(
        target,
        available=True,
        paid=True,
        requires_confirmation=requires_confirmation,
        estimated_cost_usd=round(estimate, 10),
        priced=priced,
    )


# ---------------------------------------------------------------------------
# usage ledger (append-only, survives restarts, enforces the cap)
# ---------------------------------------------------------------------------


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class ShowcaseLedger:
    """Counts Sarvam previews and enforces the budget/cap before spending.

    The log is append-only JSONL: one line per preview attempt (success or
    failure), with provider/model/voice/char/seconds/cost/confirmed/priced/ok.
    ``used_usd`` sums successful, priced Sarvam previews, so restarting the app
    still respects the cap. Local Kokoro previews are not logged as paid usage
    (they are free); they are not counted against the Sarvam cap.
    """

    def __init__(
        self,
        *,
        budget_usd: float = DEFAULT_BUDGET_USD,
        max_previews: int = DEFAULT_MAX_PREVIEWS,
        log_path: str | Path = DEFAULT_USAGE_LOG,
        entries: list[dict] | None = None,
    ):
        self.budget_usd = max(0.0, float(budget_usd))
        self.max_previews = max(0, int(max_previews))
        self.log_path = Path(log_path).expanduser()
        self.entries: list[dict] = list(entries or [])
        self._load()

    def _load(self) -> None:
        if not self.log_path.exists():
            return
        try:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue  # a torn last line must not break the cap
            if isinstance(entry, dict):
                self.entries.append(entry)

    # -- counters ----------------------------------------------------------

    @property
    def paid_previews(self) -> int:
        return sum(
            1
            for entry in self.entries
            if entry.get("provider") == "sarvam" and entry.get("ok")
        )

    @property
    def failed_previews(self) -> int:
        return sum(
            1
            for entry in self.entries
            if entry.get("provider") == "sarvam" and not entry.get("ok", True)
        )

    @property
    def used_usd(self) -> float:
        total = sum(
            float(entry.get("cost_usd") or 0.0)
            for entry in self.entries
            if entry.get("provider") == "sarvam" and entry.get("ok")
        )
        return round(total, 10)

    def can_afford(self, estimate_usd: float = 0.0) -> tuple[bool, str]:
        """True if one more preview fits the cap and (priced) the budget."""
        if self.paid_previews >= self.max_previews:
            return False, (
                f"preview cap reached ({self.paid_previews} of {self.max_previews}); "
                "raise voice.showcase.max_previews or switch to Kokoro"
            )
        if self.budget_usd <= 0:
            return False, (
                "paid preview budget is $0.00; set voice.showcase.budget_usd "
                "or switch to Kokoro"
            )
        estimate = max(0.0, float(estimate_usd or 0.0))
        if estimate and self.used_usd + estimate > self.budget_usd + 1e-12:
            return False, (
                f"preview budget would be exceeded (${self.used_usd:.6f} used + "
                f"~${estimate:.6f} > ${self.budget_usd:.6f})"
            )
        return True, ""

    # -- recording ---------------------------------------------------------

    def record(
        self,
        *,
        target: PreviewTarget,
        chars: int,
        seconds: float,
        cost_usd: float,
        confirmed: bool,
        priced: bool,
        ok: bool = True,
        error: str = "",
    ) -> dict:
        """Append one attempt and return it. Never raises for log problems."""
        entry = {
            "ts": _iso_now(),
            "preview": True,
            "provider": target.provider,
            "model": target.model,
            "voice": target.voice,
            "chars": max(0, int(chars)),
            "seconds": round(max(0.0, float(seconds)), 3),
            "cost_usd": round(max(0.0, float(cost_usd)), 10),
            "confirmed": bool(confirmed),
            "priced": bool(priced),
            "ok": bool(ok),
            "error": error if not ok else "",
        }
        self.entries.append(entry)
        if target.provider == "sarvam":
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry, sort_keys=True) + "\n")
            except OSError as exc:  # best effort: never fail a preview over the log
                print(f"jarvis: could not write showcase usage log: {exc}")
        return entry

    def summary(self) -> dict:
        return {
            "previews": self.paid_previews,
            "failed": self.failed_previews,
            "used_usd": self.used_usd,
            "budget_usd": self.budget_usd,
            "max_previews": self.max_previews,
            "remaining_usd": round(max(0.0, self.budget_usd - self.used_usd), 10),
            "log_path": str(self.log_path),
        }

    def configure(self, *, budget_usd: float, max_previews: int) -> None:
        """Apply a new budget/cap (Settings save) without losing usage."""
        self.budget_usd = max(0.0, float(budget_usd))
        self.max_previews = max(0, int(max_previews))


def ledger_for_config(merged: dict) -> ShowcaseLedger:
    cfg = showcase_config(merged)
    return ShowcaseLedger(
        budget_usd=cfg["budget_usd"],
        max_previews=cfg["max_previews"],
        log_path=cfg["usage_log"],
    )


# ---------------------------------------------------------------------------
# synthesis (the only place that touches a model or the network)
# ---------------------------------------------------------------------------

Synthesizer = Callable[[dict, PreviewTarget, str], AudioClip]

_PREVIEW_LOCK = threading.Lock()
_KOKORO_STAGES: dict[tuple, KokoroTts] = {}
_SARVAM_STAGES: dict[tuple, SarvamTts] = {}


def _kokoro_stage(merged: dict, voice: str) -> KokoroTts:
    """One KokoroTts per model config; the voice is the per-preview part."""
    kokoro = ((merged.get("tts") or {}).get("kokoro") or {})
    key = (
        str(kokoro.get("model_repo") or "hexgrad/Kokoro-82M"),
        str(kokoro.get("lang_code", "a")),
        float(kokoro.get("speed", 1.0)),
        int(kokoro.get("sample_rate", 24000)),
    )
    stage = _KOKORO_STAGES.get(key)
    if stage is None:
        stage = KokoroTts(kokoro_tts_config(merged, voice))
        _KOKORO_STAGES[key] = stage
    stage.voice = voice
    return stage


def _sarvam_stage(merged: dict, target: PreviewTarget) -> SarvamTts:
    """One SarvamTts per model/persona/caps config (keeps its budget alive)."""
    cfg = sarvam_tts_config_for(merged, target)
    key = (
        cfg["model"],
        cfg["persona"],
        cfg["api_key_env"],
        int(cfg["sample_rate"]),
        int(cfg["max_text_chars"]),
        float(cfg["price_usd_per_million_chars"]),
        json.dumps(cfg["caps"], sort_keys=True, default=str),
        str(cfg["usage_log"]),
        bool(cfg["enabled"]),
    )
    stage = _SARVAM_STAGES.get(key)
    if stage is None:
        stage = SarvamTts(cfg)
        _SARVAM_STAGES[key] = stage
    return stage


def kokoro_tts_config(merged: dict, voice: str) -> dict:
    """KokoroTts config for one voice, from the effective merged config."""
    kokoro = ((merged.get("tts") or {}).get("kokoro") or {})
    return {
        "model_repo": kokoro.get("model_repo") or "hexgrad/Kokoro-82M",
        "voice": voice,
        "lang_code": kokoro.get("lang_code", "a"),
        "speed": float(kokoro.get("speed", 1.0)),
        "sample_rate": int(kokoro.get("sample_rate", 24000)),
    }


def sarvam_tts_config_for(merged: dict, target: PreviewTarget) -> dict:
    """SarvamTts config for a target (model/persona overridden)."""
    cfg = dict(sarvam_tts_cfg(merged))
    cfg["model"] = target.model
    cfg["persona"] = target.voice
    return cfg


def default_synthesizer(merged: dict, target: PreviewTarget, text: str) -> AudioClip:
    """Build the right stage for the target and synthesize the fixed text.

    Stages are cached per model/voice config: Kokoro's pipeline is expensive
    to load, so every voice preview must not re-load it. The cache is guarded
    by a lock because previews are serialized (the UI allows one at a time);
    the Sarvam stage keeps its own budget/caps across previews instead of
    rebuilding a fresh one per click.
    """
    with _PREVIEW_LOCK:
        if target.provider == "kokoro":
            stage = _kokoro_stage(merged, target.voice)
            return stage.synthesize(text)
        stage = _sarvam_stage(merged, target)
        return stage.synthesize(text)


def synthesize_preview(
    merged: dict,
    target: PreviewTarget,
    *,
    text: str = SHOWCASE_SAMPLE,
    confirmed: bool = False,
    synthesizer: Synthesizer | None = None,
    ledger: ShowcaseLedger | None = None,
) -> tuple[AudioClip, dict]:
    """Synthesize ``text`` (fixed by default) for ``target`` and book usage.

    Raises PreviewUnavailable / PreviewConfirmationRequired /
    PreviewBudgetExceeded before any synthesis. On a synthesis failure, a
    failed entry is logged and the error propagates. Returns the clip and a
    small info dict (plan, chars, seconds, cost_usd).
    """
    cfg = showcase_config(merged)
    if not cfg["enabled"]:
        raise PreviewUnavailable("voice.showcase is disabled in Settings > Voice")
    ledger = ledger if ledger is not None else ledger_for_config(merged)
    plan = plan_preview(merged, target, ledger=ledger)
    if not plan.available:
        if plan.budget_reason:
            raise PreviewBudgetExceeded(plan.budget_reason)
        raise PreviewUnavailable(plan.reason or "preview unavailable")
    if plan.paid and plan.requires_confirmation and not confirmed:
        raise PreviewConfirmationRequired(plan)
    if plan.paid and not plan.priced:
        # Unpriced: confirmation is mandatory (plan.requires_confirmation is
        # true in that case), but refuse anyway if a caller bypassed the flag.
        if not confirmed:
            raise PreviewConfirmationRequired(plan)

    synthesize = synthesizer or default_synthesizer
    try:
        clip = synthesize(merged, target, text)
    except Exception as exc:  # noqa: BLE001 - surfaced as a preview error
        if ledger is not None:
            ledger.record(
                target=target,
                chars=len(text),
                seconds=0.0,
                cost_usd=0.0,
                confirmed=confirmed,
                priced=plan.priced,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        raise
    if clip.samples.size == 0:
        if ledger is not None:
            ledger.record(
                target=target,
                chars=len(text),
                seconds=0.0,
                cost_usd=0.0,
                confirmed=confirmed,
                priced=plan.priced,
                ok=False,
                error="empty audio",
            )
        raise PreviewUnavailable("the preview produced no audio")

    seconds = clip.duration_s
    chars = len(text)
    cost = 0.0
    if target.provider == "sarvam":
        price = _sarvam_price(merged)
        cost = chars / 1_000_000.0 * price if plan.priced else 0.0
    if ledger is not None:
        ledger.record(
            target=target,
            chars=chars,
            seconds=seconds,
            cost_usd=cost,
            confirmed=confirmed,
            priced=plan.priced,
        )
    return clip, {
        "plan": plan,
        "chars": chars,
        "seconds": seconds,
        "cost_usd": cost,
    }