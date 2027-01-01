"""AI-OS native desktop app, PySide6 (Qt 6) edition.

    jarvis desktop [--ui qt] [--config config/jarvis.yaml]

Same product as `desktop.py`, a different toolkit: one QMainWindow, a dark
theme built from a Qt stylesheet (Fusion base, no default gray), a left rail
with icons, and one page per feature behind a QStackedWidget. Row 2498 makes
the HUD Command Center the startup page and mounts the optional chat dock
(``jarvis.ui.chat_dock``) on its right when that lane is merged.

Division of labour (the rule that keeps this file honest):

  * ``dashboard_data.DashboardData`` owns every read. The panels below only
    format the dicts it returns - no SQL, no config parsing.
  * ``settings.SettingsStore`` owns validation and the write. The Settings
    panel renders ``settings.field_groups()`` and calls ``save()``; it never
    writes YAML itself and never stores a secret (secret fields hold the
    NAME of an env var).
  * ``doctor`` owns the microphone/TCC picture. The app only prints it.
  * ``native_common`` owns the pieces both native apps share (reply path,
    afplay, one-shot recording, the input-level meter, the app log).

Anything slow (LLM calls, STT/TTS, a connection test, a 5 s wake capture)
runs on a worker QThread and reports back through signals, so the window
never freezes. The wake-word loop is a plain Python thread that emits Qt
signals (queued across threads, which is what makes that safe).
"""

from __future__ import annotations

import argparse
import functools
import importlib
import inspect
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QFontDatabase,
    QIcon,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QRadialGradient,
    QShortcut,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from . import agent, doctor, hotkey as hotkey_mod, i18n, keychain as keychain_mod, mic, teams
from .config import assistant_name, sarvam_key_available
from .dashboard_data import VERSION, DashboardData
from .keychain import KeychainError
from .ui import a11y
from .ui import tray as tray_mod
from .ui.notice import Notice, classify
from .ui.settings_page import Section
from .ui.hotkey_settings import HotkeySettingsGroup, MainThreadCall
from .ui.orb import VoiceOrb
from .ui.voice_activity import MIC_TROUBLE
from .ui.things import ThingsPage
from .ui.memory_page import build_memory_page
from .ui import settings_split
from .ui.teams_page import build_teams_page
from .ui.team_page import build_team_page
from .ui.core_page import build_core_page
from .ui.browser_page import build_browser_page
from .ui.media_page import build_media_page
from .ui.things_page import build_things_page
from .ui.chat_page import build_chat_page
from .ui.settings_page import build_settings_page
from .ui.agent_page import build_agent_page
from .ui import agent_integrations  # row 2478 (lane U4): Agent & Integrations
from .ui.agent_integrations import build_integrations_page
from .session_compression import _CLOUD_MODEL_MARKERS, local_llm_refusal
from .ui.command_page import build_command_page
from .ui.hud_command import build_page
from .ui import palette as palette_mod  # row 2496: the Cmd+K command palette
from .ui.approvals_page import build_approvals_page
from .ui.calendar_page import build_calendar_page
from .ui.voice_extras import VoiceExtrasGroup
from .ui.chat_history import HistoryPanel
from .ui.onboarding import OnboardingActions, OnboardingDialog
from .ui.trace_card import TraceCard
from .ui.feedback_bar import FeedbackBar, FeedbackBinding
from .ui.privacy_panel import PrivacyPanel
from .ui.schedules_panel import SchedulesPanel
from .ui import k4_panels  # row 2400 (lane K4): Updates + What I learned about you
from .ui.keys_panel import KeysPanel
from .ui import system_panel  # row 2401 (lane K5): Settings > System access
from .ui.toast import Toast
from .ui import design
from .ui.theme import finalize_qss, focus_qss  # noqa: F401 - re-exported for tests/panels
from .settings import (
    SARVAM_API_KEY_ENV,
    SARVAM_KEYCHAIN_SERVICE,
    SARVAM_KEY_FIELD,
    SettingsStore,
    Field,
    field_groups,
    get_path,
    remove_sarvam_key,
    tts_model_options,
    tts_model_target,
    tts_model_value,
    validate_tts_model,
)
from .native_common import (
    AppLog,
    LevelMeter,
    has_override,
    play_wav,
    record_clip,
    reply_path,
    stop_audio_streams,
    voice_dir,
)
from .stages.reasoning import ReasoningFilter, public_reply_text
from .settings import (
    TTS_MODEL_KEY,
    Field,
    SettingsStore,
    field_groups,
    get_path,
    tts_model_options,
    tts_model_target,
    tts_model_value,
    validate_tts_model,
)
from .voice_showcase import ledger_for_config
from .voice_showcase_ui import VoiceShowcasePanel, synthesize_preview
from .haru.audio import SounddeviceCapture, SounddevicePlayer, resample_linear
from .haru.client import HaruClient
from .haru.errors import HaruError
from .haru.session import HaruSession, HaruState
from .haru.settings import HaruSettings, helper_running, settings_from_config
from .haru.splash import SplashController

__all__ = [
    "DesktopWindow",
    "FunctionWorker",
    "MicLevelBar",
    "MicRecorder",
    "ensure_app",
    "main",
    "qt_available",
]

# ---------------------------------------------------------------------------
# design tokens - every colour in this file comes from here (no ad-hoc hex)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# design tokens - colours, scales and the stylesheet live in ui/design.py
#
# ``TOKENS``/``THEMES`` are the same dicts the design module builds, kept as
# aliases so painted widgets, icons and tests read one table (row 2477).
# ---------------------------------------------------------------------------

TOKENS: dict[str, str] = design.TOKENS
THEMES: dict[str, dict[str, str]] = design.THEMES

#: ``_mic_permission`` while the mic does not work -> the notice kind for it.
MIC_KINDS = {"denied": "mic_denied", "silent": "mic_silent", "no_device": "no_mic"}


def mic_state_of(payload: dict) -> str:
    """``granted`` | ``denied`` | ``no_device`` | ``silent`` from a mic-check answer.

    ``payload["granted"]`` means "real sound arrived", not macOS permission.
    """
    if payload.get("granted"):
        return "granted"
    if payload.get("status") in ("denied", "restricted"):
        return "denied"
    if payload.get("device_ok") is False or payload.get("device_error"):
        return "no_device"
    return "silent"


BG = TOKENS["bg"]
BG_ALT = TOKENS["surface"]
BG_INPUT = TOKENS["surface_alt"]
BG_RAIL = TOKENS["bg_rail"]
BG_HOVER = TOKENS["bg_hover"]
FG = TOKENS["text"]
FG_MUTED = TOKENS["text_dim"]
FG_DIM = TOKENS["text_faint"]
ACCENT = TOKENS["accent"]
ACCENT_TEXT = TOKENS["accent_ink"]
ACCENT_FAINT = TOKENS["accent_faint"]
CYAN = TOKENS["accent2"]
OK = TOKENS["success"]
BAD = TOKENS["danger"]
WARN = TOKENS["warn"]
BORDER = TOKENS["border"]
BORDER_SOFT = TOKENS["border_soft"]
BORDER_GLOW = TOKENS["border_glow"]


def _colour(role: str, alpha: int | None = None) -> QColor:
    """A QColor from the running theme (painted widgets follow a live switch).

    Alpha values were tuned against the dark surface; on light they read
    weaker, so they are lifted a little. Fully opaque colours are untouched.
    """
    table = design.active_tokens()
    colour = QColor(table.get(role) or design.TOKENS.get(role) or table["text"])
    if alpha is not None:
        if alpha and 0 < alpha < 255 and design.active_theme() == "light":
            alpha = int(min(255, round(alpha * 1.45)))
        colour.setAlpha(max(0, min(255, int(alpha))))
    return colour


# ---------------------------------------------------------------------------
# themes: dark and light, plus "follow the system"
#
# Both tables (and every key in them) live in ``ui/design.py``; light is tuned
# for contrast: body text >= 7:1 on the window, secondary text >= 4.5:1, and
# the accent/border still visible on white cards (see tests/test_ui_theme.py).
# ---------------------------------------------------------------------------

THEME_NAMES: tuple[str, ...] = design.THEME_NAMES
DEFAULT_THEME = design.DEFAULT_THEME

MIC_MIN_HOLD_S = 0.35  # shorter than this counts as a click (latch mode)
METER_FULL_SCALE = 0.2  # a 0.2 peak fills the bar
METER_INTERVAL_MS = 200

# Voice-first surface. One listen starts on a click and ends by itself after
# this much silence (Dipesh: "press the mic, speak, hear the answer").
VOICE_SILENCE_STOP_S = 1.2   # trailing silence that ends the turn
VOICE_MIN_LISTEN_S = 0.6     # never auto-stop sooner than this
VOICE_SPEECH_FLOOR = 0.02    # peak that counts as "you are speaking"
VOICE_POLL_MS = 80           # silence/level polling while listening
HANDS_FREE_COUNTDOWN_S = 1   # short grace so the tail of the reply isn't cut off
# A turn with nothing usable is not an error. Hands-free re-arms itself, so
# showing the bubble every turn stacked one per minute while idle. Only an
# explicit mic tap with a short-but-real transcript gets one bubble, and at
# most once per NOT_CAUGHT_BUBBLE_COOLDOWN_S.
NOT_CAUGHT_BUBBLE_COOLDOWN_S = 20.0
NOT_CAUGHT_SILENCE_MARKERS = ("VAD found no speech", "empty transcript")
VOICE_SPINNER_FRAMES = ("◐", "◓", "◑", "◒")
VOICE_STATES = ("idle", "listening", "thinking", "speaking")
CHAT_TIMEOUT_S = 120.0       # a typed turn's deadline (tools may take longer than a spoken turn)
TURN_TIMEOUT_S = 60          # a turn longer than this is cancelled, not hung
WAKE_SUPERVISE_MS = 5000     # how often the wake thread is checked
WAKE_MAX_RESTARTS = 3        # per minute, so a broken model cannot spin

# The HUD lane (row 2483) is its own nav section and comes first: this is the
# "command center" face of the app. Row 2496 wires the five sibling HUD pages
# into it: each module exposes ``build_page(window)`` (+ PAGE_KEY, NAV_LABEL,
# NAV_SUBTITLE) and is appended in the order below. The key, label and subtitle
# live here, not only in the lane module, so the nav order and the labels can
# never drift when a lane lands (one lane had already called its page
# "Scheduler", another declared "hud-projects-team"), and an absent module is
# skipped silently - which is what lets the lanes merge in any order.
HUD_PAGE: tuple[str, str, str] = (
    "hud",
    "Home",
    "Talk or type",
)

#: module name, nav key, label, subtitle - one row per sibling HUD page.
HUD_NAV_PAGES: tuple[tuple[str, str, str, str], ...] = (
    ("hud_projects_team", "hud-projects", "Projects",
     "Ledger projects, roster, live agents and activity"),
    ("hud_workspace", "hud-workspace", "Workspace",
     "To-do by project, project status and memory health"),
    ("hud_memory", "hud-memory", "Memory",
     "What I remember about you"),
    ("hud_calendar", "hud-calendar", "Calendar", "Day and week timeline"),
    ("hud_jobs", "hud-jobs", "Jobs", "Jobs, runs and failures"),
)
HUD_EXTENSION_MODULES: tuple[str, ...] = tuple(row[0] for row in HUD_NAV_PAGES)
#: The HUD section in nav order, Command Center first. Row 2498 makes it the
#: startup page and removes the legacy ``command``/``chat``/``memory`` rows
#: from the rail (their pages stay routable through ``show_panel``).
HUD_PAGE_KEYS: tuple[str, ...] = (HUD_PAGE[0], *tuple(row[1] for row in HUD_NAV_PAGES))
_HUD_SPECS: dict[str, tuple[str, str, str]] = {
    module: (key, label, subtitle) for module, key, label, subtitle in HUD_NAV_PAGES
}


@dataclass(frozen=True)
class HudExtension:
    """One optional sibling HUD page, discovered by import."""

    key: str
    label: str
    subtitle: str
    builder: Callable


def _extension_label(module_name: str) -> str:
    stem = module_name[4:] if module_name.startswith("hud_") else module_name
    return stem.replace("_", " ").title()


def hud_extensions() -> tuple[HudExtension, ...]:
    """The sibling HUD pages installed right now, in nav order (empty is normal).

    A lane that is not merged yet, or whose import is broken, is skipped: the
    window must start on every branch of the HUD series. The canonical key and
    label win over a module's own ``PAGE_KEY``/``NAV_LABEL`` (see
    ``HUD_NAV_PAGES``); the module attributes are the fallback for a module
    added to the tuple without a spec row.
    """
    found: list[HudExtension] = []
    keys: set[str] = set()
    for module_name in HUD_EXTENSION_MODULES:
        try:
            module = importlib.import_module(f"{__package__}.ui.{module_name}")
        except Exception:  # noqa: BLE001 - the lane is not merged yet: skip it
            continue
        builder = getattr(module, "build_page", None)
        if not callable(builder):
            continue
        spec = _HUD_SPECS.get(module_name)
        if spec is None:
            spec = (
                str(getattr(module, "PAGE_KEY", "") or module_name),
                str(getattr(module, "NAV_LABEL", "") or _extension_label(module_name)),
                str(getattr(module, "NAV_SUBTITLE", "") or "HUD lane page"),
            )
        key, label, subtitle = spec
        if key in keys:  # one page per nav key: a duplicate would shadow a panel
            continue
        keys.add(key)
        found.append(HudExtension(key=key, label=label, subtitle=subtitle, builder=builder))
    order = {key: index for index, key in enumerate(HUD_PAGE_KEYS)}
    found.sort(key=lambda extension: (order.get(extension.key, len(order)), extension.key))
    return tuple(found)


_HUD_EXTENSIONS = hud_extensions()

_EXTENSION_ROWS = {ext.key: (ext.key, ext.label, ext.subtitle) for ext in _HUD_EXTENSIONS}

#: Six everyday pages in the sidebar; every other page is under "Advanced tools",
#: shown only when Advanced is on.
_EVERYDAY: tuple[tuple[str, str, str], ...] = tuple(
    row for row in (
        HUD_PAGE,
        ("history", "History", "Your past chats"),
        ("things", "Tasks", "Your to-do list"),
        _EXTENSION_ROWS.get("hud-calendar"),
        _EXTENSION_ROWS.get("hud-memory"),
        ("settings", "Settings", "Change how your assistant behaves"),
    ) if row
)
_ADVANCED_TOOLS: tuple[tuple[str, str, str], ...] = (
    ("hud-dashboard", "System dashboard", "Health, briefing and quick actions"),
    *(row for key, row in _EXTENSION_ROWS.items() if key not in ("hud-calendar", "hud-memory")),
    ("core", "AI Core", "Model, prompt and stage stack"),
    ("agent", "AI Agent", "Allowlisted actions, confirmation-gated"),
    ("integrations", "Integrations", "Skills, MCP servers and plugins"),
    ("teams", "Teams", "AI-agent crews: personas, roles, scoped actions"),
    ("team", "Team", "Roster, open assignments and a one-click hand-off"),
    ("media", "Media", "Metered generation and its spend log"),
    ("browser", "Browser", "Audit log and screenshots"),
)
NAV_SECTIONS: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    ("HUD", _EVERYDAY),
    ("MAIN", _ADVANCED_TOOLS),
)

#: Pages that left the rail in row 2498 but must stay routable: old shortcuts,
#: the palette history and the pre-row-2498 tests still open them by key. They
#: are built into the stack without a nav button (the ChatDock now owns chat,
#: and the HUD Command Center/memory console replace the two legacy surfaces).
LEGACY_PANELS: tuple[tuple[str, str, str], ...] = (
    ("command", "Command Center", "Live view of the local stack"),
    ("chat", "Chat", "Text or voice, straight to the configured model"),
    ("memory", "Memory", "Full-text index over your local notes"),
)

PRIMARY_NAV: tuple[str, ...] = tuple(row[0] for row in _EVERYDAY)
# Old page names still work: they open the Tasks page on that tab. The calendar
# tab and the empty approvals card show only under Advanced.
THINGS_TABS: tuple[str, ...] = ("tasks", "approvals", "calendar")
MORE_NAV: tuple[str, ...] = tuple(row[0] for row in _ADVANCED_TOOLS)

PANELS: tuple[tuple[str, str, str], ...] = tuple(
    item for _section, items in NAV_SECTIONS for item in items
)
#: Every page the stack builds: the rail's pages plus the legacy keys above.
ALL_PANELS: tuple[tuple[str, str, str], ...] = PANELS + LEGACY_PANELS

#: The right-side chat dock (row 2498): default width and its hard floor.
CHAT_DOCK_WIDTH = 340
CHAT_DOCK_MIN_WIDTH = 280
CHAT_DOCK_PIN_KEY = "app.chat_dock_pinned"

#: Row 2515: how much of the last conversation a restart brings back. The
#: history and transcript get the last 20 user/assistant turns (the prompt
#: seed), the dock gets the last 12 (a compact mirror, not the full thread).
RESUME_TURNS = 20
RESUME_DOCK_TURNS = 12

# The HUD rail (row 2506): a 216 px expanded rail that folds to a 64 px icon
# strip. The toggle lives in the brand row and the choice is persisted as
# `app.rail_collapsed`, so the next launch opens the way it was left.
RAIL_WIDTH_EXPANDED = 216
RAIL_WIDTH_COLLAPSED = 64
RAIL_ROW_HEIGHT = 40
RAIL_ICON_SIZE = 18
RAIL_COLLAPSE_KEY = "app.rail_collapsed"
# Outer padding: roomier when open, tight when the rail is an icon strip.
RAIL_MARGINS_EXPANDED = (10, 14, 10, 12)
RAIL_MARGINS_COLLAPSED = (4, 10, 4, 10)


# ---------------------------------------------------------------------------
# availability + application bootstrap
# ---------------------------------------------------------------------------


def qt_available() -> tuple[bool, str]:
    """(can this interpreter build a Qt window, why not if it cannot)."""
    try:
        import PySide6  # noqa: F401
        from PySide6 import QtWidgets  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - a missing/broken wheel is normal
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""


_UI_SCALE = 1.0  # app.ui_scale, 0.9 to 1.4; set before the QSS is built


def _qss(theme: str = DEFAULT_THEME) -> str:
    """The app stylesheet for a theme, built by ``ui.design`` (row 2477).

    One builder for every surface, control and state: pages name roles, never
    colours, so a new page cannot drift from light/dark parity.
    """
    return design.build_qss(theme, scale=_UI_SCALE)


def ensure_app(argv: list[str] | None = None) -> QApplication:
    """The one QApplication, themed. Safe to call twice (tests do)."""
    app = QApplication.instance()
    if app is not None:
        return app
    # Qt 6 scales automatically; passing scale factors through keeps a 1.5x
    # display from being rounded to 1x (blurry) or 2x (everything huge).
    try:
        from PySide6.QtGui import QGuiApplication

        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
    except Exception:  # noqa: BLE001 - only available before the app exists
        pass
    app = QApplication(argv or [sys.argv[0]])
    app.setApplicationName("AI-OS")
    app.setApplicationDisplayName("AI-OS")
    app.setOrganizationName("Dipesh")
    app.setApplicationVersion(VERSION)
    app.setStyle("Fusion")
    apply_theme(app)
    return app


def _system_color_scheme() -> str:
    """'light' or 'dark' from the OS style hints (dark when unknown)."""
    try:
        hints = QApplication.styleHints()
        return "light" if hints.colorScheme() == Qt.ColorScheme.Light else "dark"
    except Exception:  # noqa: BLE001 - very old Qt: stay dark
        return "dark"


def resolve_theme(name: str | None, scheme: str | None = None) -> str:
    """Map a stored theme name to a built theme: dark/light/system.

    ``system`` - and an empty/absent value, which is the shipped default -
    asks the OS (or the injected `scheme` in tests) and follows it. A value
    that is neither of the three is a typo, and falls back to dark rather than
    guessing: the startup apply, the Settings row and the live switch all call
    this one function, so they can never disagree.
    """
    key = str(name or "").strip().lower()
    if key in ("dark", "light"):
        return key
    if key not in ("", "system"):
        return DEFAULT_THEME
    if scheme is None:
        scheme = _system_color_scheme()
    return "light" if str(scheme).lower().startswith("light") else "dark"


def apply_theme(
    app: QApplication,
    theme: str = DEFAULT_THEME,
    *,
    repolish_all: bool = True,
) -> str:
    """Apply a theme (dark/light/system) to a running app: palette + QSS.

    Returns the resolved theme name. Safe to call repeatedly - this is the
    live switch path (Settings > Appearance > Theme). `repolish_all` re-polishes
    every widget because QSS rules and objectName/property selectors are
    evaluated per widget; children created before the switch pick the new
    stylesheet up without being rebuilt.

    The resolved name is also recorded on ``ui.design`` first, so painted
    widgets (the HUD cards, the orb, the gauges) repaint in the new palette.
    """
    resolved = resolve_theme(theme)
    design.set_active(resolved)
    t = THEMES[resolved]
    palette = QPalette()
    roles = QPalette.ColorRole
    palette.setColor(roles.Window, QColor(t["bg"]))
    palette.setColor(roles.WindowText, QColor(t["text"]))
    palette.setColor(roles.Base, QColor(t["surface_alt"]))
    palette.setColor(roles.AlternateBase, QColor(t["surface"]))
    palette.setColor(roles.Text, QColor(t["text"]))
    palette.setColor(roles.Button, QColor(t["bg_hover"]))
    palette.setColor(roles.ButtonText, QColor(t["text"]))
    palette.setColor(roles.BrightText, QColor(t["danger"]))
    palette.setColor(roles.Highlight, QColor(t["accent"]))
    palette.setColor(roles.HighlightedText, QColor(t["accent_ink"]))
    palette.setColor(roles.Link, QColor(t["accent"]))
    palette.setColor(roles.ToolTipBase, QColor(t["bg_hover"]))
    palette.setColor(roles.ToolTipText, QColor(t["text"]))
    palette.setColor(roles.PlaceholderText, QColor(t["text_faint"]))
    palette.setColor(roles.Light, QColor(t["surface"]))
    palette.setColor(roles.Midlight, QColor(t["border"]))
    palette.setColor(roles.Mid, QColor(t["border_strong"]))
    palette.setColor(roles.Dark, QColor(t["border"]))
    palette.setColor(roles.Shadow, QColor(t["shadow"]))
    palette.setColor(QPalette.ColorGroup.Disabled, roles.Text, QColor(t["text_faint"]))
    palette.setColor(QPalette.ColorGroup.Disabled, roles.ButtonText, QColor(t["text_faint"]))
    app.setPalette(palette)

    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    font.setPointSize(13)
    app.setFont(font)
    app.setStyleSheet(_qss(resolved))
    if repolish_all:
        for widget in app.allWidgets():
            repolish(widget)
    return resolved


def mono_font(size: int = 12) -> QFont:
    size = max(12, int(size))  # nothing below 12 (ui/theme.MIN_FONT_PX)
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    font.setPointSize(size)
    return font


def system_snapshot() -> dict:
    """CPU / RAM / disk as 0..1 fractions, with no extra dependency.

    psutil is not a project dependency (and adding one for a gauge is not worth
    it): CPU comes from os.getloadavg, disk from shutil, memory from vm_stat on
    macOS (the same numbers Activity Monitor shows, roughly).
    """
    out = {"cpu": 0.0, "mem": 0.0, "disk": 0.0}
    try:
        count = os.cpu_count() or 1
        out["cpu"] = max(0.0, min(1.0, float(os.getloadavg()[0]) / count))
    except (OSError, AttributeError):
        pass
    try:
        usage = shutil.disk_usage(str(Path.home()))
        out["disk"] = (usage.used / usage.total) if usage.total else 0.0
    except OSError:
        pass
    try:
        out["mem"] = _macos_memory_fraction()
    except Exception:  # noqa: BLE001 - a gauge may be blank, never fatal
        pass
    return out


def _macos_memory_fraction() -> float:
    """Used/total physical memory from vm_stat + hw.memsize (macOS only).

    "Used" is active + wired + compressed pages, the same rough number Activity
    Monitor shows. Summing every `Pages *` line over-counts (free/inactive/
    speculative are also listed), which is what made the RAM gauge read 100%.
    """
    import re

    proc = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, timeout=2.0)
    if proc.returncode != 0:
        return 0.0
    lines = proc.stdout.splitlines()
    page_size = 4096
    if lines:
        match = re.search(r"page size of (\d+) bytes", lines[0])
        if match:
            page_size = int(match.group(1))
    stats: dict[str, int] = {}
    for line in lines[1:]:
        key, _, value = line.partition(":")
        value = value.strip().rstrip(".")
        if value.isdigit():
            stats[key.strip()] = int(value)
    try:
        total = int(
            subprocess.run(
                ["/usr/sbin/sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=2.0,
            ).stdout.strip()
        )
    except (ValueError, OSError):
        return 0.0
    used_pages = (
        stats.get("Pages active", 0)
        + stats.get("Pages wired down", 0)
        + stats.get("Pages occupied by compressor", 0)
    )
    if total <= 0:
        return 0.0
    return max(0.0, min(1.0, (used_pages * page_size) / total))


def repolish(widget: QWidget) -> None:
    """Re-evaluate QSS after a dynamic property changed (stateful styling)."""
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


# ---------------------------------------------------------------------------
# icons: painted, no asset files, no theme dependency
# ---------------------------------------------------------------------------


def _icon_pixmap(name: str, colour: str, size: int = 20) -> QPixmap:
    scale = 2
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(float(scale))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(colour))
    # Stroke width follows the icon size: a 54 px mic with a 1.6 px hairline
    # looked like a smudge on the big voice button.
    pen.setWidthF(max(1.3, float(size) * 0.08))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    s = float(size)

    if name == "history":
        # A clock face: the past.
        painter.drawEllipse(QRectF(3.0, 3.0, s - 6.0, s - 6.0))
        painter.drawLine(QRectF(s / 2, s / 2, 0.0, 0.0).topLeft(),
                         QRectF(s / 2, 5.5, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(s / 2, s / 2, 0.0, 0.0).topLeft(),
                         QRectF(s - 6.5, s / 2 + 2.0, 0.0, 0.0).topLeft())
    elif name in ("hud", "hud-dashboard"):
        # A radar sweep: one ring, a needle and the core dot.
        painter.drawEllipse(QRectF(2.5, 2.5, s - 5.0, s - 5.0))
        painter.drawArc(QRectF(5.2, 5.2, s - 10.4, s - 10.4), 40 * 16, 70 * 16)
        painter.drawLine(QRectF(s / 2, s / 2, 0.0, 0.0).topLeft(),
                         QRectF(s / 2 + 5.0, s / 2 - 5.0, 0.0, 0.0).topLeft())
        painter.drawEllipse(QRectF(s / 2 - 1.6, s / 2 - 1.6, 3.2, 3.2))
    elif name == "command":
        painter.drawEllipse(QRectF(3.0, 3.0, s - 6.0, s - 6.0))
        painter.drawEllipse(QRectF(s / 2 - 1.6, s / 2 - 1.6, 3.2, 3.2))
        painter.drawLine(QRectF(s / 2, 1.0, 0.0, 0.0).topLeft(),
                         QRectF(s / 2, 4.4, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(s / 2, s - 1.0, 0.0, 0.0).topLeft(),
                         QRectF(s / 2, s - 4.4, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(1.0, s / 2, 0.0, 0.0).topLeft(),
                         QRectF(4.4, s / 2, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(s - 1.0, s / 2, 0.0, 0.0).topLeft(),
                         QRectF(s - 4.4, s / 2, 0.0, 0.0).topLeft())
    elif name == "core":
        painter.drawEllipse(QRectF(2.5, 2.5, s - 5.0, s - 5.0))
        painter.drawEllipse(QRectF(6.0, 6.0, s - 12.0, s - 12.0))
        painter.drawEllipse(QRectF(s / 2 - 1.4, s / 2 - 1.4, 2.8, 2.8))
    elif name in ("tasks", "things"):
        for index in range(3):
            y = 4.5 + index * 5.2
            painter.drawEllipse(QRectF(2.6, y - 1.0, 2.0, 2.0))
            painter.drawLine(QRectF(8.0, y, 0.0, 0.0).topLeft(),
                             QRectF(s - 3.0, y, 0.0, 0.0).topLeft())
    elif name == "approvals":
        path = QPainterPath()
        path.moveTo(s / 2, 2.4)
        path.lineTo(s - 4.2, 5.4)
        path.lineTo(s - 5.2, s - 6.6)
        path.lineTo(s / 2, s - 2.4)
        path.lineTo(5.2, s - 6.6)
        path.lineTo(4.2, 5.4)
        path.closeSubpath()
        painter.drawPath(path)
        painter.drawLine(QRectF(7.4, s / 2, 0.0, 0.0).topLeft(),
                         QRectF(9.4, s / 2 + 2.2, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(9.4, s / 2 + 2.2, 0.0, 0.0).topLeft(),
                         QRectF(13.0, s / 2 - 2.4, 0.0, 0.0).topLeft())
    elif name in ("overview", "command"):
        cell = (s - 3.0 * 2.0 - 2.0) / 2.0
        for index in range(4):
            x = 2.0 + (index % 2) * (cell + 2.0)
            y = 2.0 + (index // 2) * (cell + 2.0)
            painter.drawRoundedRect(QRectF(x, y, cell, cell), 1.8, 1.8)
    elif name == "chat":
        painter.drawRoundedRect(QRectF(2.5, 4.0, s - 5.0, s - 9.0), 3.2, 3.2)
        path_pen = painter.pen()
        painter.setPen(path_pen)
        painter.drawLine(QRectF(6.0, s - 5.0, 0.0, 0.0).topLeft(),
                         QRectF(6.0, s - 2.0, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(6.0, s - 2.0, 0.0, 0.0).topLeft(),
                         QRectF(9.5, s - 5.0, 0.0, 0.0).topLeft())
    elif name in ("memory", "hud-memory"):
        painter.drawEllipse(QRectF(3.5, 2.5, s - 7.0, 4.6))
        painter.drawLine(QRectF(3.5, 4.8, 0.0, 0.0).topLeft(),
                         QRectF(3.5, s - 4.8, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(s - 3.5, 4.8, 0.0, 0.0).topLeft(),
                         QRectF(s - 3.5, s - 4.8, 0.0, 0.0).topLeft())
        painter.drawArc(QRectF(3.5, s - 9.4, s - 7.0, 4.6), 180 * 16, 180 * 16)
        painter.drawArc(QRectF(3.5, s - 14.0, s - 7.0, 4.6), 180 * 16, 180 * 16)
    elif name == "reminders":
        painter.drawEllipse(QRectF(2.5, 2.5, s - 5.0, s - 5.0))
        painter.drawLine(QRectF(6.2, s / 2 + 0.4, 0.0, 0.0).topLeft(),
                         QRectF(8.8, s / 2 + 3.0, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(8.8, s / 2 + 3.0, 0.0, 0.0).topLeft(),
                         QRectF(13.8, s / 2 - 2.6, 0.0, 0.0).topLeft())
    elif name in ("calendar", "hud-calendar"):
        painter.drawRoundedRect(QRectF(2.5, 4.0, s - 5.0, s - 6.5), 2.6, 2.6)
        painter.drawLine(QRectF(2.5, 7.6, 0.0, 0.0).topLeft(),
                         QRectF(s - 2.5, 7.6, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(6.4, 2.0, 0.0, 0.0).topLeft(),
                         QRectF(6.4, 5.0, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(s - 6.4, 2.0, 0.0, 0.0).topLeft(),
                         QRectF(s - 6.4, 5.0, 0.0, 0.0).topLeft())
    elif name == "team":
        # Two heads and shoulders: a roster, not a single persona.
        painter.drawEllipse(QRectF(s * 0.14, s * 0.16, s * 0.26, s * 0.26))
        painter.drawEllipse(QRectF(s * 0.60, s * 0.16, s * 0.26, s * 0.26))
        painter.drawArc(QRectF(s * 0.02, s * 0.54, s * 0.50, s * 0.46), 20 * 16, 140 * 16)
        painter.drawArc(QRectF(s * 0.48, s * 0.54, s * 0.50, s * 0.46), 20 * 16, 140 * 16)
    elif name == "media":
        painter.drawEllipse(QRectF(2.5, 2.5, s - 5.0, s - 5.0))
        painter.drawLine(QRectF(8.2, 6.6, 0.0, 0.0).topLeft(),
                         QRectF(13.4, s / 2, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(13.4, s / 2, 0.0, 0.0).topLeft(),
                         QRectF(8.2, s - 6.6, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(8.2, s - 6.6, 0.0, 0.0).topLeft(),
                         QRectF(8.2, 6.6, 0.0, 0.0).topLeft())
    elif name == "browser":
        painter.drawEllipse(QRectF(2.5, 2.5, s - 5.0, s - 5.0))
        painter.drawEllipse(QRectF(7.0, 2.5, s - 14.0, s - 5.0))
        painter.drawLine(QRectF(2.8, s / 2, 0.0, 0.0).topLeft(),
                         QRectF(s - 2.8, s / 2, 0.0, 0.0).topLeft())
    elif name == "settings":
        painter.drawEllipse(QRectF(s / 2 - 3.4, s / 2 - 3.4, 6.8, 6.8))
        for step in range(8):
            angle = math.radians(step * 45.0)
            painter.drawLine(
                QRectF(s / 2 + math.cos(angle) * 6.2, s / 2 + math.sin(angle) * 6.2, 0, 0).topLeft(),
                QRectF(s / 2 + math.cos(angle) * 8.6, s / 2 + math.sin(angle) * 8.6, 0, 0).topLeft(),
            )
    elif name == "integrations":
        # A hub with three spokes: skills, servers and plugins feed the agent.
        painter.drawEllipse(QRectF(s / 2 - 2.4, s / 2 - 2.4, 4.8, 4.8))
        for dx, dy in ((0.0, -1.0), (0.87, 0.5), (-0.87, 0.5)):
            painter.drawLine(
                QRectF(s / 2 + dx * 3.4, s / 2 + dy * 3.4, 0.0, 0.0).topLeft(),
                QRectF(s / 2 + dx * 7.0, s / 2 + dy * 7.0, 0.0, 0.0).topLeft(),
            )
    elif name == "hud-projects":
        # A briefcase: the project ledger and the crew around it.
        painter.drawRoundedRect(QRectF(2.6, s * 0.34, s - 5.2, s * 0.46), 2.2, 2.2)
        painter.drawRoundedRect(QRectF(s * 0.34, s * 0.18, s * 0.32, s * 0.20), 1.4, 1.4)
        painter.drawLine(QRectF(2.6, s * 0.54, 0.0, 0.0).topLeft(),
                         QRectF(s - 2.6, s * 0.54, 0.0, 0.0).topLeft())
    elif name == "hud-workspace":
        # A split canvas: the workspace layout (list beside detail).
        painter.drawRoundedRect(QRectF(2.6, 3.2, s - 5.2, s - 6.4), 2.4, 2.4)
        painter.drawLine(QRectF(s * 0.42, 3.2, 0.0, 0.0).topLeft(),
                         QRectF(s * 0.42, s - 3.2, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(s * 0.42, s * 0.50, 0.0, 0.0).topLeft(),
                         QRectF(s - 2.6, s * 0.50, 0.0, 0.0).topLeft())
    elif name == "hud-jobs":
        # A clock: scheduled runs and the time they fire.
        painter.drawEllipse(QRectF(2.5, 2.5, s - 5.0, s - 5.0))
        painter.drawLine(QRectF(s / 2, s / 2, 0.0, 0.0).topLeft(),
                         QRectF(s / 2, s * 0.28, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(s / 2, s / 2, 0.0, 0.0).topLeft(),
                         QRectF(s * 0.70, s / 2, 0.0, 0.0).topLeft())
    elif name == "teams":
        # Three heads: the wider crew (teams) vs. the pair on the Team page.
        for cx, cy, r in ((s * 0.50, s * 0.22, s * 0.13),
                          (s * 0.22, s * 0.34, s * 0.12),
                          (s * 0.78, s * 0.34, s * 0.12)):
            painter.drawEllipse(QRectF(cx - r, cy - r, r * 2.0, r * 2.0))
        painter.drawArc(QRectF(s * 0.30, s * 0.48, s * 0.40, s * 0.44), 20 * 16, 140 * 16)
        painter.drawArc(QRectF(s * 0.02, s * 0.60, s * 0.36, s * 0.34), 20 * 16, 140 * 16)
        painter.drawArc(QRectF(s * 0.62, s * 0.60, s * 0.36, s * 0.34), 20 * 16, 140 * 16)
    elif name == "agent":
        # A persona with an orbit: one assistant, one scoped action surface.
        painter.drawEllipse(QRectF(s * 0.30, s * 0.16, s * 0.40, s * 0.40))
        painter.drawArc(QRectF(s * 0.16, s * 0.56, s * 0.68, s * 0.38), 0 * 16, 180 * 16)
        painter.drawEllipse(QRectF(s * 0.72, s * 0.12, s * 0.14, s * 0.14))
    elif name in ("collapse", "expand"):
        # Two chevrons pointing the way the rail will move.
        left = name == "collapse"
        tip_x = s * (0.38 if left else 0.62)
        base_x = s * (0.62 if left else 0.38)
        painter.drawLine(QRectF(base_x, s * 0.22, 0.0, 0.0).topLeft(),
                         QRectF(tip_x, s * 0.50, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(tip_x, s * 0.50, 0.0, 0.0).topLeft(),
                         QRectF(base_x, s * 0.78, 0.0, 0.0).topLeft())
        painter.drawLine(QRectF(base_x, s * 0.22, 0.0, 0.0).topLeft(),
                         QRectF(base_x + (s * 0.16 if left else -s * 0.16),
                                s * 0.22, 0.0, 0.0).topLeft())
    elif name == "more":
        # Three dots: the overflow drawer.
        for step in range(3):
            painter.drawEllipse(QRectF(s * 0.22 + step * s * 0.24, s * 0.44,
                                       s * 0.12, s * 0.12))
    elif name == "mic":
        # Proportional to `size`: the old fixed 20 px literals collapsed into a
        # dot + sliver once the voice-first button asked for a 54 px mic.
        painter.drawRoundedRect(
            QRectF(s * 0.35, s * 0.11, s * 0.30, s * 0.48), s * 0.15, s * 0.15
        )
        painter.drawArc(
            QRectF(s * 0.23, s * 0.32, s * 0.54, s * 0.43), 180 * 16, 180 * 16
        )
        painter.drawLine(QRectF(s * 0.5, s * 0.75, 0.0, 0.0).topLeft(),
                         QRectF(s * 0.5, s * 0.90, 0.0, 0.0).topLeft())
    painter.end()
    return pixmap


def make_icon(name: str, colour: str = FG_MUTED, size: int = 20) -> QIcon:
    return QIcon(_icon_pixmap(name, colour, size))


def logo_pixmap(size: int = 34, colour: str = ACCENT) -> QPixmap:
    """Rail brand mark: the Voice Orb (accent orb, three bars, navy tile)."""
    scale = 2
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(float(scale))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    ink = QColor(design.LOGO_INK)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(ink)
    painter.drawRoundedRect(QRectF(0, 0, size, size), size * 0.22, size * 0.22)
    painter.setBrush(QColor(colour))
    painter.drawEllipse(QRectF(size * 0.0625, size * 0.0625, size * 0.875, size * 0.875))
    painter.setPen(QPen(ink, size * 0.125, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    for x, half in ((0.3125, 0.0625), (0.5, 0.15625), (0.6875, 0.0625)):
        painter.drawLine(QPointF(size * x, size * (0.5 - half)), QPointF(size * x, size * (0.5 + half)))
    painter.end()
    return pixmap


# ---------------------------------------------------------------------------
# worker plumbing
# ---------------------------------------------------------------------------


def qt_safe(func):
    """Never let a Python exception escape a C++ virtual (Qt calls us back).

    An exception raised inside `QThread.run` (or a `paintEvent`) reaches
    PySide6's `storePythonOverrideErrorOrPrint` -> `PyErr_PrintEx` ->
    `Py_Exit` -> `Py_FinalizeEx`, which waits for every thread - including the
    one raising. That is the deadlock behind the stuck "Thinking…" and the
    SIGSEGV on quit. Every override in this file goes through this wrapper.
    """

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        try:
            return func(self, *args, **kwargs)
        except BaseException:  # noqa: BLE001 - deliberate: nothing may escape
            detail = traceback.format_exc()
            try:
                log = getattr(self, "_log_exception", None)
                if callable(log):
                    log(f"{func.__name__} raised", detail)
                else:
                    print(detail, file=sys.stderr)
            except BaseException:
                pass
            return None

    return wrapper


CONFIRM_TIMEOUT_S = 60.0  # a spoken "volume up" waits this long for the on-screen OK, then says no


def _is_quiet_turn_error(exc) -> bool:
    """A turn that ended on purpose or by echo (stop word, Stop button, its own voice): no error shown."""
    try:
        from .pipeline import EchoDetected  # StopRequested and TurnCancelled are subclasses

        if isinstance(exc, EchoDetected):
            return True
    except Exception:  # noqa: BLE001 - fall back to the class name
        pass
    return any(name in type(exc).__name__ for name in ("EchoDetected", "StopRequested", "TurnCancelled"))


class FunctionWorker(QThread):
    """Run one callable off the GUI thread; carry the result back by signal.

    A QThread subclass is the simplest correct shape here: the callable is a
    plain Python function with no Qt objects inside, and the only QObject it
    touches is this thread's own signals (delivered queued to the window).

    `run()` is wrapped in `try/except BaseException`: an exception escaping a
    Python override of a C++ virtual makes PySide6 call Py_Exit, which waits
    for this very thread and deadlocks the whole app.
    """

    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, work: Callable[[], object], label: str = "task", parent=None):
        super().__init__(parent)
        self._work = work
        self.label = label
        self.traceback: str | None = None

    @qt_safe
    def run(self) -> None:  # noqa: D102 - QThread API
        try:
            result = self._work()
        except BaseException as exc:  # noqa: BLE001 - must never escape run()
            self.traceback = traceback.format_exc()
            try:
                self.failed.emit(f"{type(exc).__name__}: {exc}")
            except BaseException:  # noqa: BLE001 - emitting can fail at teardown
                pass
            return
        try:
            self.succeeded.emit(result)
        except BaseException:  # noqa: BLE001 - same, on the happy path
            pass


_ORPHAN_WORKERS: set = set()


def _orphan_worker(worker: "FunctionWorker") -> None:
    """Let a still-running worker outlive its window without crashing Qt.

    Deleting a parent QObject while its QThread child runs aborts the process
    ("QThread: Destroyed while thread is still running"). So a worker that did
    not finish inside shutdown is detached from the window, cut off from its
    slots (the window is going away) and kept alive here until it finishes.
    """
    for signal in (worker.succeeded, worker.failed):
        try:
            signal.disconnect()
        except (RuntimeError, TypeError):
            pass
    worker.setParent(None)
    _ORPHAN_WORKERS.add(worker)
    worker.finished.connect(lambda w=worker: _ORPHAN_WORKERS.discard(w))


class Bridge(QObject):
    """Signals the wake-word thread and mic worker use to reach the GUI thread."""

    status = Signal(str)
    voice = Signal(str)
    chat = Signal(str, str)
    failed = Signal(str, str)  # (where, message)
    player = Signal(str)       # AudioPlayer state from the audio thread: "playing" | "idle"


class MicRecorder:
    """Streaming capture for the Chat Mic button (press to record, release to stop).

    PortAudio's callback appends copies of each block; `stop()` glues them into
    the AudioClip `pipeline.run_clip` expects. Nothing here touches Qt, so it
    can be started and stopped from the GUI thread while a worker does the
    slow transcription.
    """

    def __init__(self, sample_rate: int = 16000, device=None):
        self.sample_rate = int(sample_rate)
        self.device = device
        self.peak = 0.0
        self.max_peak = 0.0  # loudest sample of this capture: 0 means a dead mic (row 2426)
        self.error: str | None = None
        self.started_at: float | None = None
        self._blocks: list = []
        self._fed = 0
        self._stream = None

    def unfed_blocks(self) -> list:
        """Blocks recorded since the last call (once each): the UI feeds them to `mic.EarlyStt`
        from its own timer, so no speech model ever runs inside the audio callback."""
        blocks = self._blocks
        end = len(blocks)
        out, self._fed = blocks[self._fed:end], end
        return out

    @property
    def running(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        import numpy as np
        import sounddevice as sd

        self._blocks = []
        self._fed = 0
        self.peak = 0.0
        self.max_peak = 0.0
        self.error = None

        def callback(indata, frames, _time_info, _status) -> None:
            if not frames:
                return
            block = np.nan_to_num(np.asarray(indata[:, 0], dtype=np.float32),
                                  nan=0.0, posinf=0.0, neginf=0.0)
            block = mic.apply_gain(block)
            self._blocks.append(block.copy())
            self.peak = float(min(1.0, float(np.max(np.abs(block)))))
            self.max_peak = max(self.max_peak, self.peak)

        self._stream = sd.InputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32",
            callback=callback, device=self.device,
        )
        self._stream.start()
        self.started_at = time.monotonic()

    def stop(self):
        """Close the stream and return an AudioClip (None when nothing landed)."""
        import numpy as np

        from .stages.base import AudioClip

        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001 - closing a dead stream is fine
                pass
        blocks, self._blocks = self._blocks, []
        self._fed = 0
        if not blocks:
            return None
        samples = np.concatenate(blocks).astype(np.float32, copy=False)
        return AudioClip(samples=samples, sample_rate=self.sample_rate, source="mic")

    def elapsed_s(self) -> float:
        return 0.0 if self.started_at is None else max(0.0, time.monotonic() - self.started_at)


class MicLevelBar(QWidget):
    """Segmented input-level bar (green -> amber -> red), peak scaled to 0.2."""

    SEGMENTS = 44
    activated = Signal()  # Space/Enter on the focused bar (keyboard 'press')

    def __init__(self, parent=None):
        super().__init__(parent)
        self._peak = 0.0
        self._db = -120.0
        self._state = "idle"
        self.setMinimumHeight(16)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip("Live input level from the configured microphone")
        a11y.describe(
            self, "Microphone level",
            "Shows how loud the microphone is. Press Space to start or stop listening.",
        )

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if a11y.is_activation(event):
            self.activated.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusInEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().focusOutEvent(event)
        self.update()

    # -- state ------------------------------------------------------------

    def set_level(self, peak: float, db: float, state: str = "") -> None:
        self._peak = max(0.0, min(1.0, float(peak)))
        self._db = float(db)
        self._state = state
        self.update()

    @property
    def peak(self) -> float:
        return self._peak

    @property
    def db(self) -> float:
        return self._db

    @property
    def state(self) -> str:
        return self._state

    def _filled(self) -> int:
        if self._peak < 0.004:
            return 0
        return int(round(min(1.0, self._peak / METER_FULL_SCALE) * self.SEGMENTS))

    # -- painting ---------------------------------------------------------

    @qt_safe
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        outer = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
        painter.setBrush(_colour("surface_sunken"))
        painter.drawRoundedRect(outer, 5.0, 5.0)

        inner = outer.adjusted(3.0, 3.0, -3.0, -3.0)
        gap = 2.0
        width = max(1.0, (inner.width() - gap * (self.SEGMENTS - 1)) / self.SEGMENTS)
        filled = self._filled()
        for index in range(self.SEGMENTS):
            x = inner.left() + index * (width + gap)
            rect = QRectF(x, inner.top(), width, inner.height())
            if index < filled:
                ratio = index / self.SEGMENTS
                colour = (_colour("success") if ratio < 0.62 else
                          (_colour("warn") if ratio < 0.86 else _colour("danger")))
            else:
                colour = _colour("border")
            painter.setBrush(colour)
            painter.drawRoundedRect(rect, 1.5, 1.5)
        if self.hasFocus():
            a11y.paint_focus_ring(
                painter, outer, design.active_tokens().get("focus_ring", ACCENT), 5.0
            )
        painter.end()


# ---------------------------------------------------------------------------
# painted widgets: HUD panels, AI core orb, system gauges, pulse dot
# ---------------------------------------------------------------------------


def _bevel_path(rect: QRectF, cut: float = 8.0) -> QPainterPath:
    """A rectangle with 8px cut corners (the HUD panel silhouette)."""
    path = QPainterPath()
    path.moveTo(rect.left() + cut, rect.top())
    path.lineTo(rect.right() - cut, rect.top())
    path.lineTo(rect.right(), rect.top() + cut)
    path.lineTo(rect.right(), rect.bottom() - cut)
    path.lineTo(rect.right() - cut, rect.bottom())
    path.lineTo(rect.left() + cut, rect.bottom())
    path.lineTo(rect.left(), rect.bottom() - cut)
    path.lineTo(rect.left(), rect.top() + cut)
    path.closeSubpath()
    return path


class HudPanel(QWidget):
    """Beveled panel: gradient surface, fading 1px cyan stroke, inner glow."""

    def __init__(self, cut: float = 8.0, parent=None):
        super().__init__(parent)
        self._cut = cut
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(118)

    @qt_safe
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = _bevel_path(rect, self._cut)

        fill = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        fill.setColorAt(0.0, _colour("surface"))
        fill.setColorAt(1.0, _colour("surface_alt"))
        painter.fillPath(path, fill)

        stroke = QLinearGradient(rect.topLeft(), rect.bottomRight())
        stroke.setColorAt(0.0, _colour("accent", 150))
        stroke.setColorAt(0.55, _colour("accent", 60))
        stroke.setColorAt(1.0, _colour("accent", 16))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(stroke, 1.0))
        painter.drawPath(path)

        inner = _bevel_path(rect.adjusted(1.6, 1.6, -1.6, -1.6), max(2.0, self._cut - 1.6))
        painter.setPen(QPen(_colour("accent", 26), 1.0))
        painter.drawPath(inner)
        painter.end()


class HeroPanel(HudPanel):
    """The AI-core card: beveled panel plus four corner brackets."""

    @qt_safe
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        super().paintEvent(_event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(_colour("accent", 155), 2.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        rect = QRectF(self.rect()).adjusted(10.0, 10.0, -10.0, -10.0)
        arm = 14.0
        corners = (
            (rect.left(), rect.top(), 1.0, 1.0),
            (rect.right(), rect.top(), -1.0, 1.0),
            (rect.left(), rect.bottom(), 1.0, -1.0),
            (rect.right(), rect.bottom(), -1.0, -1.0),
        )
        for x, y, dx, dy in corners:
            painter.drawLine(QRectF(x, y, 0, 0).topLeft(), QRectF(x + arm * dx, y, 0, 0).topLeft())
            painter.drawLine(QRectF(x, y, 0, 0).topLeft(), QRectF(x, y + arm * dy, 0, 0).topLeft())
        painter.end()


class HudHeader(QWidget):
    """Section header: diamond bullet + letterspaced caps + cyan underline."""

    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        self._text = str(text).upper()
        self.setFixedHeight(20)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        metrics = self.fontMetrics()
        width = metrics.horizontalAdvance(self._text) + 34
        return QSize(max(60, width), 20)

    def set_text(self, text: str) -> None:
        self._text = str(text).upper()
        self.updateGeometry()
        self.update()

    @qt_safe
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        font = QFont(self.font())
        font.setPointSize(8)
        font.setBold(True)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.4)
        painter.setFont(font)
        painter.setPen(_colour("accent"))
        # diamond bullet
        painter.save()
        painter.translate(5.0, 9.0)
        painter.rotate(45.0)
        painter.fillRect(QRectF(-2.2, -2.2, 4.4, 4.4), _colour("accent"))
        painter.restore()
        painter.setPen(_colour("text_dim"))
        painter.drawText(QRectF(16.0, 0.0, self.width() - 16.0, 16.0),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         self._text)
        underline = QRectF(16.0, 17.0, min(58.0, float(self.width()) - 16.0), 2.0)
        painter.fillRect(underline, _colour("accent", 180))
        painter.end()


class HudBackdrop(QWidget):
    """Command Center background: radial navy deep, faint 32px grid, particles."""

    MAX_PARTICLES = 40

    def __init__(self, parent=None):
        super().__init__(parent)
        import random

        random.seed(7)
        self._particles = [
            [random.random(), random.random(), 0.006 + random.random() * 0.02,
             1.0 + random.random() * 1.8, random.random()]
            for _ in range(self.MAX_PARTICLES)
        ]
        self._phase = 0.0
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def tick(self, dt: float) -> None:
        self._phase += dt
        for particle in self._particles:
            particle[1] -= particle[2] * dt
            if particle[1] < -0.02:
                particle[1] = 1.02
        self.update()

    @qt_safe
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), _colour("bg"))

        glow = QRadialGradient(self.width() * 0.42, self.height() * 0.18,
                               max(self.width(), self.height()) * 0.85)
        glow.setColorAt(0.0, _colour("surface", 235))
        glow.setColorAt(0.55, _colour("surface", 160))
        glow.setColorAt(1.0, _colour("bg", 255))
        painter.fillRect(self.rect(), glow)

        grid_pen = QPen(_colour("accent", 12), 1.0)
        painter.setPen(grid_pen)
        step = 32
        for x in range(0, self.width(), step):
            painter.drawLine(x, 0, x, self.height())
        for y in range(0, self.height(), step):
            painter.drawLine(0, y, self.width(), y)

        painter.setPen(Qt.PenStyle.NoPen)
        width, height = float(self.width()), float(self.height())
        for x_norm, y_norm, _speed, size, seed in self._particles:
            alpha = int(24 + 46 * (0.5 + 0.5 * math.sin(self._phase * 1.6 + seed * 6.28)))
            painter.setBrush(_colour("accent", max(10, alpha)))
            radius = size / 2.0
            painter.drawEllipse(QRectF(x_norm * width - radius, y_norm * height - radius,
                                       size, size))
        painter.end()


class CoreOrb(QWidget):
    """The Command Center hero: a painted cyan core with rings, no images.

    One QTimer in the window calls `tick(dt)` at ~30 fps; nothing here starts
    its own timer, so the animation stops the moment the window hides.
    """

    activated = Signal()  # Space/Enter on the focused orb

    def __init__(self, diameter: int = 200, parent=None):
        super().__init__(parent)
        self._phase = 0.0
        self._level = 0.0
        a11y.describe(
            self, "Voice orb",
            "The assistant's core. Press Space to start or stop listening.",
        )
        self.setMinimumSize(diameter, diameter)
        self.setMaximumHeight(diameter + 40)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setToolTip("Local AI core - the pipeline is warm while this pulses")

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if a11y.is_activation(event):
            self.activated.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusInEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().focusOutEvent(event)
        self.update()

    def set_reduced_motion(self, on: bool) -> None:
        self._reduced = bool(on)
        if self._reduced:
            self._phase = 0.0
            self._level = 0.0
        self.update()

    _reduced = False

    def tick(self, dt: float, level: float | None = None) -> None:
        if self._reduced:
            return
        self._phase = (self._phase + dt) % 1000.0
        if level is not None:
            self._level = max(0.0, min(1.0, float(level)))
        self.update()

    @property
    def phase(self) -> float:
        return self._phase

    @qt_safe
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        import math

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        side = float(min(self.width(), self.height()))
        cx, cy = self.width() / 2.0, self.height() / 2.0
        radius = max(20.0, side / 2.0 - 12.0)
        pulse = 0.5 + 0.5 * math.sin(self._phase)
        glow = 60.0 + 40.0 * pulse + 40.0 * self._level

        halo = QRadialGradient(cx, cy, radius)
        halo.setColorAt(0.0, _colour("accent", int(min(255, 120 + glow))))
        halo.setColorAt(0.38, _colour("accent", int(min(180, 50 + glow * 0.6))))
        halo.setColorAt(0.75, _colour("accent2", int(18 + 18 * pulse)))
        halo.setColorAt(1.0, _colour("accent", 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(QRectF(cx - radius, cy - radius, radius * 2, radius * 2))

        for index, factor in enumerate((0.42, 0.58, 0.74, 0.9)):
            ring = radius * factor
            alpha = 45 + 25 * index + int(20 * pulse)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(_colour("accent", min(200, alpha)), 1.0))
            painter.drawEllipse(QRectF(cx - ring, cy - ring, ring * 2, ring * 2))

        # Two counter-rotating arcs: the "activity" read.
        arc_rect = QRectF(cx - radius * 0.86, cy - radius * 0.86, radius * 1.72, radius * 1.72)
        painter.setPen(QPen(_colour("accent2", 210), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        start = int((self._phase * 55.0) % 360)
        painter.drawArc(arc_rect, start * 16, 64 * 16)
        painter.setPen(QPen(_colour("accent", 120), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(arc_rect, (-start * 2 + 180) * 16, 42 * 16)

        core_radius = radius * (0.26 + 0.03 * pulse + 0.05 * self._level)
        core = QRadialGradient(cx, cy, core_radius)
        core.setColorAt(0.0, _colour("accent_hi").lighter(110))
        core.setColorAt(0.35, _colour("accent_hi", 235))
        core.setColorAt(0.8, _colour("accent", 150))
        core.setColorAt(1.0, _colour("accent", 0))
        painter.setBrush(core)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QRectF(cx - core_radius, cy - core_radius, core_radius * 2, core_radius * 2))
        if self.hasFocus():
            a11y.paint_focus_ring(painter, QRectF(0.0, 0.0, float(self.width()), float(self.height())),
                              design.active_tokens().get("focus_ring", ACCENT), 12.0)
        painter.end()


class SystemGauges(QWidget):
    """CPU / RAM / disk as three painted 270-degree ring gauges."""

    NAMES = ("CPU", "RAM", "DISK")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._values = (0.0, 0.0, 0.0)
        self._detail = ("", "", "")
        self.setMinimumHeight(132)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def set_values(self, cpu: float, mem: float, disk: float,
                   detail: tuple[str, str, str] | None = None) -> None:
        self._values = tuple(max(0.0, min(1.0, float(v))) for v in (cpu, mem, disk))
        if detail is not None:
            self._detail = detail
        self.update()

    @property
    def values(self) -> tuple[float, float, float]:
        return self._values  # type: ignore[return-value]

    @qt_safe
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setFont(mono_font(9))
        slot = self.width() / 3.0
        side = min(float(self.height()) - 42.0, slot - 14.0)
        side = max(40.0, side)
        for index, (name, value) in enumerate(zip(self.NAMES, self._values)):
            cx = slot * (index + 0.5)
            cy = 8.0 + side / 2.0
            rect = QRectF(cx - side / 2.0, cy - side / 2.0, side, side)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(_colour("gauge_track"), 5.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(rect, 225 * 16, -270 * 16)
            # 0..100 tick marks around the arc (11 ticks, every 27 degrees)
            import math

            tick_pen = QPen(_colour("accent", 90), 1.0)
            painter.setPen(tick_pen)
            centre_x, centre_y = rect.center().x(), rect.center().y()
            inner_r = side / 2.0 - 9.0
            outer_r = side / 2.0 - 4.0
            for step in range(11):
                angle = math.radians(225 - step * 27)
                painter.drawLine(
                    QRectF(centre_x + math.cos(angle) * inner_r,
                           centre_y - math.sin(angle) * inner_r, 0, 0).topLeft(),
                    QRectF(centre_x + math.cos(angle) * outer_r,
                           centre_y - math.sin(angle) * outer_r, 0, 0).topLeft(),
                )
            colour = (_colour("success") if value < 0.75 else
                      (_colour("warn") if value < 0.9 else _colour("danger")))
            painter.setPen(QPen(colour, 5.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(rect, 225 * 16, int(-270 * 16 * value))
            painter.setPen(_colour("text"))
            painter.setFont(mono_font(11))
            painter.drawText(
                QRectF(rect.left(), rect.center().y() - 9, rect.width(), 18),
                Qt.AlignmentFlag.AlignCenter,
                f"{value * 100:.0f}%",
            )
            painter.setPen(_colour("text_faint"))
            painter.setFont(mono_font(8))
            painter.drawText(
                QRectF(rect.left() - 8, rect.bottom() + 12, rect.width() + 16, 14),
                Qt.AlignmentFlag.AlignCenter,
                name,
            )
        painter.end()


class PulseDot(QWidget):
    """A small dot that breathes while `active`."""

    def __init__(self, colour: str = ACCENT, parent=None):
        super().__init__(parent)
        self._colour = colour
        self._phase = 0.0
        self._active = True
        self.setFixedSize(14, 14)

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        self.update()

    def tick(self, dt: float) -> None:
        if not self._active:
            return
        self._phase = (self._phase + dt) % 10.0
        self.update()

    @qt_safe
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        import math

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        if self._active:
            wave = 0.5 + 0.5 * math.sin(self._phase * 4.0)
            halo = QColor(self._colour)
            halo.setAlpha(int(45 + 60 * wave))
            painter.setBrush(halo)
            painter.drawEllipse(QRectF(0.0, 0.0, 14.0, 14.0))
        dot = QColor(self._colour)
        painter.setBrush(dot)
        painter.drawEllipse(QRectF(4.0, 4.0, 6.0, 6.0))
        painter.end()


# ---------------------------------------------------------------------------
# chat input
# ---------------------------------------------------------------------------


class ChatInput(QTextEdit):
    """Multiline composer: Enter sends, Shift+Enter adds a line."""

    submit = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("chatInput")
        self.setPlaceholderText("Ask the assistant…   Enter sends · Shift+Enter adds a line")
        self.setAcceptRichText(False)
        self.setFixedHeight(66)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setTabChangesFocus(True)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        is_enter = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if is_enter and not shift:
            self.submit.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def text(self) -> str:  # noqa: A003 - mirrors QLineEdit's API for the window code
        return self.toPlainText()

    def setText(self, value: str) -> None:  # noqa: N802 - mirrors QLineEdit
        self.setPlainText(value)

    def clear(self) -> None:
        self.setPlainText("")


# ---------------------------------------------------------------------------
# settings rows
# ---------------------------------------------------------------------------


@dataclass
class FieldRow:
    """One editable setting: the widget, its rule, and an inline error line."""

    spec: Field
    widget: QWidget
    error: QLabel
    container: QWidget
    # The row's horizontal layout, so the provider choice can be rebuilt in
    # place when the Sarvam key field changes (same-Save flow).
    row_layout: QHBoxLayout | None = None

    def value(self):
        spec = self.spec
        # The model combo is editable: the line is the value, so a typed id
        # that has not been committed yet is still validated/reverted on Save
        # instead of silently falling back to the old item.
        if isinstance(self.widget, TtsModelCombo):
            return self.widget.value()
        # Type first: the device field is a combo while its schema kind is text.
        if isinstance(self.widget, QCheckBox):
            return bool(self.widget.isChecked())
        if isinstance(self.widget, QComboBox):
            # Data carries the real value (the display text can carry a
            # "unavailable: reason" suffix for disabled choices).
            data = self.widget.currentData()
            return str(data if data is not None else self.widget.currentText()).strip()
        if isinstance(self.widget, QSpinBox):
            return int(self.widget.value())
        if isinstance(self.widget, QDoubleSpinBox):
            return float(self.widget.value())
        if spec.kind == "list":
            text = str(self.widget.text())
            return [part.strip() for part in text.split(",") if part.strip()]
        return str(self.widget.text()).strip()

    def set_error(self, message: str | None) -> None:
        self.error.setText(message or "")
        self.error.setVisible(bool(message))


def voice_name(voice_id: str) -> str:
    """``af_heart`` -> ``Heart (American, female)``; other ids are shown as they are."""
    match = re.fullmatch(r"([ab])([fm])_([a-z]+)", str(voice_id))
    if not match:
        return str(voice_id)
    accent = "American" if match[1] == "a" else "British"
    gender = "female" if match[2] == "f" else "male"
    return f"{match[3].title()} ({accent}, {gender})"


class TtsModelCombo(QComboBox):
    """Editable TTS model combo with type-to-filter suggestions.

    Shows the active model id; the popup lists the active provider's
    models/voices (Kokoro's 36 voices, or Sarvam's bulbul:v3 when its key is
    set). Typing filters the list. The value is committed on Save; an unknown
    id is refused there and the caller reverts to the last working model.
    """

    def __init__(self, options: list[dict], current: str, parent=None):
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setMaxVisibleItems(max(6, min(len(options) or 6, 12)))
        self._options = list(options)
        self._last_good = str(current or "")
        self._rebuild()
        completer = QCompleter([voice_name(option["id"]) for option in self._options], self)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        line_edit = self.lineEdit()
        if line_edit is not None:
            line_edit.setCompleter(completer)
            line_edit.returnPressed.connect(self._commit_text)
            line_edit.editingFinished.connect(self._commit_text)
        self.currentTextChanged.connect(self._sync_index_from_text)

    def _sync_index_from_text(self, _text: str | None = None) -> None:
        """Commit a typed id that exactly matches an option.

        QComboBox.setCurrentText only edits the line; without this the value
        would stay on the old item until the next interaction.
        """
        text = self.currentText().strip()
        index = self.findData(text)
        if index < 0:
            index = self.findText(text)
        if index >= 0 and self.currentIndex() != index:
            self.setCurrentIndex(index)

    def _commit_text(self) -> None:
        self._sync_index_from_text()

    def _rebuild(self) -> None:
        self.blockSignals(True)
        self.clear()
        for option in self._options:
            # A readable name on screen; value() gives back the id.
            self.addItem(voice_name(option["id"]), option["id"])
        self.blockSignals(False)
        if self._options:
            index = self.findData(self._last_good)
            if index >= 0:
                self.setCurrentIndex(index)
            else:
                self.setEditText(self._last_good)
        else:
            # Sarvam without its key: show the configured id, read-only.
            self.setEditable(False)
            if self._last_good:
                # A single non-selectable row keeps the current model visible
                # (an empty combo would render blank and look dirty).
                self.addItem(voice_name(self._last_good), self._last_good)
                self.setCurrentIndex(0)
            else:
                self.clear()

    def value(self) -> str:
        """The id to save: the picked item's, else whatever was typed."""
        text = self.currentText().strip()
        index = self.currentIndex()
        if index >= 0 and text == self.itemText(index):
            return str(self.itemData(index))
        return text

    def set_options(self, options: list[dict], current: str) -> None:
        self._options = list(options)
        self._last_good = str(current or "")
        self._rebuild()

    def revert_to(self, value: str) -> None:
        """Put the control back on a model that actually works."""
        self._last_good = str(value or "")
        index = self.findData(self._last_good)
        if index >= 0:
            self.setCurrentIndex(index)
        else:
            self.setEditText(self._last_good)


# ---------------------------------------------------------------------------
# the window
# ---------------------------------------------------------------------------


#: Settings shown first, in this order (UX 8).
BASIC_KEYS = (
    "app.name", "app.language", TTS_MODEL_KEY, "wake.push_to_talk.device", "app.theme",
)
APPLY_DELAY_MS = 500
_RERENDER_KEYS = {"llm.active_profile", "voice_selection.provider", "app.language", "app.name"}
_ASK_FIRST = ("media.", "browser.", "tools.", "email.", "calendar.", "system.")


def _needs_ok(key: str, value: object) -> bool:
    """A change that can cost money, send data out or widen access still asks."""
    if key == "voice_selection.provider":
        return value == "sarvam"
    if key.startswith("llm.profiles.") and key.endswith(".base_url"):
        return True
    return key.startswith(_ASK_FIRST) and value is not False


def _sends_text_out(changes: dict, merged: dict) -> bool:
    """True when these changes would send text to a cloud or non-loopback model."""
    for key, value in changes.items():
        if key.endswith(".model") and any(tag in str(value).lower() for tag in _CLOUD_MODEL_MARKERS):
            return True
    for key in ("llm.active_profile", "llm.fallback_profile"):
        name = changes.get(key)
        if not name:
            continue
        profile = get_path(merged, f"llm.profiles.{name}") or {}
        target = {
            field: changes.get(f"llm.profiles.{name}.{field}", profile.get(field))
            for field in ("base_url", "model")
        }
        if local_llm_refusal(SimpleNamespace(**target)):
            return True
    return False


def _ui_language(store) -> str:
    """UI language: app.ui_language if set, else the reply language."""
    merged = store.merged()
    app = merged.get("app") if isinstance(merged, dict) else None
    raw_ui = app.get("ui_language") if isinstance(app, dict) else None
    # normalize(None) returns "en", so an unset ui_language must fall through
    # to app.language instead of being mistaken for an explicit English choice.
    if raw_ui is None or not str(raw_ui).strip():
        return i18n.language_of(merged)
    return i18n.normalize(raw_ui)


class _TeamEditorDialog(QDialog):
    """Create or edit a team in a modal dialog.

    Create asks for the id (auto-slugged from the name when blank), name,
    description, the team's action list and one first member (the lead).
    Edit asks for name, description and the action list only. The store
    enforces the real rules; the dialog shapes the input and shows refusals
    inline, so an invalid save never leaves a half-applied change.
    """

    def __init__(self, store, team, t, actor_id: str = "", parent=None):
        super().__init__(parent)
        self.store = store
        self.team = team
        self.t = t
        self.actor_id = actor_id
        self.setWindowTitle(t("teams.edit_team") if team else t("teams.new_team"))
        self.setMinimumWidth(560)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(8)
        self.id_edit: QLineEdit | None = None
        if team is None:
            self.id_edit = QLineEdit()
            self.id_edit.setPlaceholderText("e.g. ops")
            form.addRow(t("teams.team_id"), self.id_edit)
        self.name_edit = QLineEdit(team.name if team else "")
        self.name_edit.setPlaceholderText(t("teams.team_name"))
        form.addRow(t("teams.team_name"), self.name_edit)
        self.description_edit = QLineEdit(team.description if team else "")
        form.addRow(t("teams.description"), self.description_edit)
        layout.addLayout(form)

        layout.addWidget(QLabel(t("teams.actions") + ":"))
        self.action_boxes = self._build_action_boxes(
            team.actions if team else tuple(action.id for action in agent.ALLOWED)
        )
        layout.addWidget(self._action_host(self.action_boxes))

        if team is None:
            box = QGroupBox(f"{t('teams.members')} — first member (lead)")
            member_layout = QVBoxLayout(box)
            self.member_name = QLineEdit()
            member_layout.addWidget(self.member_name)
            self.member_prompt = QPlainTextEdit()
            self.member_prompt.setPlaceholderText(t("teams.member_prompt"))
            self.member_prompt.setFixedHeight(72)
            member_layout.addWidget(self.member_prompt)
            self.member_role = QComboBox()
            a11y.describe(self.member_role, "Member role", focus=False)
            for role in teams.ROLES:
                self.member_role.addItem(role, role)
            self.member_role.setCurrentIndex(0)  # the creator is the lead
            member_layout.addWidget(self.member_role)
            member_layout.addWidget(QLabel(t("teams.member_actions") + ":"))
            self.member_action_boxes = self._build_action_boxes(
                tuple(action.id for action in agent.ALLOWED)
            )
            member_layout.addWidget(self._action_host(self.member_action_boxes))
            layout.addWidget(box)

        self.error = QLabel("")
        self.error.setWordWrap(True)
        layout.addWidget(self.error)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(t("button.save"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(t("button.cancel"))
        buttons.accepted.connect(self._submit)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _build_action_boxes(self, selected: Sequence[str]) -> list[tuple[QCheckBox, str]]:
        chosen = set(selected)
        boxes: list[tuple[QCheckBox, str]] = []
        for action in agent.ALLOWED:
            box = QCheckBox(self.t(f"agent.action.{action.id}.label"))
            box.setToolTip(self.t(f"agent.action.{action.id}.hint"))
            box.setChecked(action.id in chosen)
            boxes.append((box, action.id))
        return boxes

    @staticmethod
    def _action_host(boxes) -> QWidget:
        host = QWidget()
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        for box, _action_id in boxes:
            layout.addWidget(box)
        return host

    @staticmethod
    def _selected_actions(boxes) -> list[str]:
        return [action_id for box, action_id in boxes if box.isChecked()]

    def _submit(self) -> None:
        self.error.setText("")
        try:
            if self.team is None:
                team_actions = self._selected_actions(self.action_boxes)
                if not team_actions:
                    self.error.setText(self.t("teams.error.no_actions"))
                    return
                member_actions = self._selected_actions(self.member_action_boxes)
                if not member_actions:
                    self.error.setText(self.t("teams.error.no_member_actions"))
                    return
                self.store.create_team(
                    name=self.name_edit.text().strip(),
                    team_id=self.id_edit.text().strip() if self.id_edit else None,
                    actions=team_actions,
                    description=self.description_edit.text().strip(),
                    members=[
                        {
                            "id": teams.slugify(self.member_name.text()) or "lead",
                            "name": self.member_name.text().strip(),
                            "prompt": self.member_prompt.toPlainText().strip(),
                            "role": self.member_role.currentData() or teams.ROLE_LEAD,
                            "actions": member_actions,
                        }
                    ],
                )
            else:
                team_actions = self._selected_actions(self.action_boxes)
                if not team_actions:
                    self.error.setText(self.t("teams.error.no_actions"))
                    return
                self.store.update_team(
                    self.team.id,
                    actor_id=self.actor_id,
                    name=self.name_edit.text().strip(),
                    description=self.description_edit.text().strip(),
                    actions=self._selected_actions(self.action_boxes),
                )
            self.accept()
        except teams.TeamError as exc:
            self.error.setText(str(exc))


class HudSplitter(QSplitter):
    """The Command Center | ChatDock splitter: the dock starts at 340 px.

    The sizes are placed on the first real resize, not at construction: before
    the window is laid out the splitter has no width, and a pre-layout
    ``setSizes`` leaves Qt to split the first real width 50/50. The page is
    allowed to shrink below its layout hint so the dock keeps the default;
    the dock's own 280 px minimum stays the hard floor.
    """

    def __init__(self, dock_width: int = CHAT_DOCK_WIDTH, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._dock_width = int(dock_width)
        self._placed = False

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if not self._placed and self.width() > self._dock_width:
            self._placed = True
            self.setSizes([self.width() - self._dock_width, self._dock_width])


class DesktopWindow(QMainWindow):
    """One window, one process, no network listener."""

    def __init__(
        self,
        config_path: str = "config/jarvis.yaml",
        voice_log: str | None = None,
        app_log: str | None = None,
        enable_wake: bool = True,
        parent: QWidget | None = None,
        *,
        keychain: keychain_mod.KeychainBackend | None = None,
        tray=None,
        enable_tray: bool | None = None,
    ):
        super().__init__(parent)
        self.config_path = str(config_path)
        # Injected in tests (fake Keychain); production uses the real login
        # Keychain through `security`. Never a real key in the suite.
        self.keychain = keychain or keychain_mod.default_backend()
        self.store = SettingsStore(self.config_path, keychain=self.keychain)
        self._reduce_motion = self._read_reduce_motion()
        self._advanced_widgets: list[QWidget] = []
        self._advanced = bool(get_path(self.store.merged(), "app.advanced"))
        self._mic_permission = "unknown"  # granted / denied / silent / no_device after the check
        self._heard_mark = 0  # mic.heard_count() when the mic was last found broken
        self._llm_ok = None                # None until the self-check answers
        self._problem: tuple[str, str] | None = None
        self._last_turn_failed = False
        self.data = DashboardData(self.config_path)
        self.language = _ui_language(self.store)
        self._theme_name = design.active_theme()  # replaced by _sync_theme_from_config()
        self._i18n: list[tuple[object, str, str]] = []
        self.log = AppLog(app_log)
        self.voice_log_path = Path(voice_log).expanduser() if voice_log else None
        if self.voice_log_path is not None:
            self.voice_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.enable_wake = enable_wake

        self.history: list[dict] = []
        self.bridge = Bridge(self)
        self._threads: set[FunctionWorker] = set()
        self._last_worker: FunctionWorker | None = None
        self._running = True
        # Menu-bar tray (P3-02): installed at the end of __init__, off unless
        # `app.tray`, JARVIS_QT_TRAY=1 or --tray asks for it.
        self._tray = None
        self._tray_quit = False

        self._pipeline = None
        self._pipeline_error: str | None = None
        self._pipeline_lock = threading.Lock()
        # Haru-4B pilot (opt-in, off by default). The helper process owns the
        # MLX model; this window owns 24 kHz capture/playback and the UI.
        self._haru_settings: HaruSettings | None = None
        self._haru_session: HaruSession | None = None
        self._haru_client: HaruClient | None = None
        self._haru_splash: SplashController | None = None
        self._haru_capture = None
        self._haru_player = None
        self._haru_timer: QTimer | None = None
        self._haru_audio_started = False
        self._haru_live_row = None
        self._haru_live_label = None
        self._haru_live_text = ""
        self._haru_reason_filter = None
        self._haru_user_initiated = False
        self._haru_failing = False
        self._haru_stopping = False
        self._haru_last_log = 0.0
        self._haru_proc = None
        self._haru_log_fh = None
        self._load_haru_settings()
        self._wake_thread: threading.Thread | None = None
        self._wake_stop = threading.Event()
        # Row 2598: the always-on loop's policy objects. Silence is not an
        # error (SilenceGovernor), a stalled/missing mic reopens with backoff
        # (MicRecovery), and a captured turn that had nothing usable arms the
        # backoff instead of logging an error and spinning.
        self._wake_capture_stop = threading.Event()
        self._wake_backoff_s = 0.0
        from .voice_loop import MicRecovery, SilenceGovernor

        self._voice_governor = SilenceGovernor(logger=self.log.write, wake_available=self._wake_listening)
        self._silent_shown: str | None = None  # the silent mic already warned about
        self._listen_peak = 0.0
        self._chat_seq = 0  # a timed-out typed turn's late reply is dropped (M7)
        self._mic_recovery = MicRecovery(logger=self.log.write)
        self._wake_paused = False
        self._talk_gen = 0  # counts Talk recordings
        self._talk_turn: object | None = None  # the Talk turn being worked on
        self._silent_warning = ""  # the silent-mic warning on screen
        self._last_capture_peak = 0.0
        self._mic_ready = False
        self._turn_abandoned = False
        self._stop_epoch = 0  # bumped by every Stop; a turn from an older epoch stays silent
        # Whether the current turn was started by an explicit mic tap (PTT) or
        # by an automated start (hands-free re-arm). Only PTT turns may surface
        # a "didn't catch that" bubble; automated turns stay quiet and re-arm.
        self._turn_user_initiated = False
        self._last_not_caught_bubble_at = 0.0
        self._input_device = self._configured_device()
        self._saved_device = mic.normalize_device(self._input_device)  # the user's own choice
        self._apply_mic_gain()
        self._fallbacks = self._configured_fallbacks()
        self.mic_info: dict = {}
        # Tests (and CI) set JARVIS_QT_NO_MIC: no PortAudio input streams at all.
        self._mic_enabled = not os.environ.get("JARVIS_QT_NO_MIC")
        self.meter = LevelMeter(device=self._input_device)

        self._chat_busy = False
        self._mic_recording = False
        self._mic_latched = False
        self._mic_release_stop = False
        self._mic_press_ts = 0.0
        self.recorder = MicRecorder(device=self._input_device)
        self._auto_stop = QTimer(self)
        self._auto_stop.setSingleShot(True)
        self._auto_stop.timeout.connect(self._auto_stop_recording)

        # Voice-first state machine (idle -> listening -> thinking -> speaking).
        # The chat panel and the bottom bar both drive this one machine, so the
        # two mics are never out of step.
        self._voice_state = "idle"
        self._speak_replies, self._hands_free = self._voice_flags()
        self._play_holder: list = []
        self._conversations = None     # ConversationStore (Lane C2), opened on first use
        self._conversation_id: int | None = None
        self._early = None             # mic.EarlyStt (Lane W1), built with the pipeline when the flag is on
        self._early_active = False     # fed during this listening turn
        self._feedback = None          # FeedbackStore (Lane W4), opened on first thumb
        self._last_user_text = ""      # the question the next assistant reply answers
        from .trace import TraceRecorder

        observer, keep_calls, self._routine_save_enabled = self._learning_loop_wiring()
        self.trace = TraceRecorder(observer=observer, keep_calls=keep_calls)
        self._player = None            # AudioPlayer (Lane B), created with the pipeline
        self._player_backend = None    # tests inject a NullBackend here
        self._player_lock = threading.Lock()
        self._interrupted = False
        self._last_voice_ts = 0.0
        self._handsfree_left = 0
        self._spinner_phase = 0
        self._listen_timer = QTimer(self)
        self._listen_timer.setInterval(VOICE_POLL_MS)
        self._listen_timer.timeout.connect(self._poll_listening)
        self._handsfree_timer = QTimer(self)
        self._handsfree_timer.setInterval(1000)
        self._handsfree_timer.timeout.connect(self._handsfree_tick)
        # A turn that hangs must not leave the UI on "Thinking…" forever.
        self._turn_timer = QTimer(self)
        self._turn_timer.setSingleShot(True)
        self._turn_timer.setInterval(int(TURN_TIMEOUT_S * 1000))
        self._turn_timer.timeout.connect(self._on_turn_timeout)
        self._chat_timer = QTimer(self)  # typed turns: their own, longer deadline (M7)
        self._chat_timer.setSingleShot(True)
        self._chat_timer.timeout.connect(self._on_chat_timeout)

        self._settings_rows: dict[str, FieldRow] = {}
        self._settings_original: dict[str, object] = {}
        self._settings_groups: list = []
        self._settings_merged: dict = {}
        self._settings_override: dict = {}
        self._model_labels: dict[str, tuple[QComboBox, QLabel, QLabel]] = {}
        self._model_preview_buttons: dict[str, QPushButton] = {}
        self._sarvam_key_assumed = False
        # Voice Showcase seam: tests can replace the ledger (tmp log) and the
        # panel's synthesizer/player/confirm; production defaults are used.
        self._showcase_ledger = None
        self._model_preview_notes: dict[str, QLabel] = {}
        self.panels: dict[str, QWidget] = {}
        self.nav_buttons: dict[str, QPushButton] = {}
        self.nav_bars: dict[str, QFrame] = {}
        # Row 2498: the right-side chat dock is optional (jarvis.ui.chat_dock
        # may not be merged yet) and lives beside the HUD page in a splitter.
        self.chat_dock: QWidget | None = None
        self.hud_splitter: QSplitter | None = None
        # Row 2478: tests (and a future lane) may inject managers before the page
        # is built; production builds the lazy defaults from the merged config.
        self.integration_managers: dict[str, object] = {}
        self._greeting_shown = False

        self.setWindowTitle(self._t("window.title", name=self.name))
        self.resize(1320, 860)
        self.setMinimumSize(1100, 720)
        self._initial_panel = "hud"
        self._overview_columns = 0
        self._restore_state()

        # Row 2508: resolve and apply the saved theme before the rail and the
        # HUD pages are built. The pages paint from the window's resolved
        # theme at construction time; building them under the running default
        # left a dark navy page under a light rail on a Light-mode Mac.
        self._apply_initial_theme()

        self._build_menus()
        self._build_shell()
        self._setup_hotkey()
        self._setup_killswitch()
        self._attach_palette()
        self.show_panel(self._initial_panel)
        self._sync_theme_from_config()

        self.log.write(f"desktop app started (qt ui, config={self.config_path})")
        self.log.write(f"voice dir={voice_dir()} reply={reply_path()}")

        self.bridge.status.connect(self._set_status)
        self.bridge.voice.connect(self._write_voice_log)
        self.bridge.chat.connect(self._append_chat)
        self.bridge.failed.connect(self._on_bridge_error)
        self.bridge.player.connect(self._on_player_state)

        self._meter_timer = QTimer(self)
        self._meter_timer.setInterval(METER_INTERVAL_MS)
        self._meter_timer.timeout.connect(self._update_meter)
        self._meter_timer.start()

        self._start_wake_supervisor()
        # First start: the welcome screen has its own microphone step, so nothing opens
        # or asks for the mic until it is finished or skipped.
        self._mic_held = self._welcome_pending()
        if not self._mic_held:
            self._start_device_autodetect()
        self._install_tray(tray=tray, enabled=enable_tray)

    # -- shell ------------------------------------------------------------

    def _build_shell(self) -> None:
        central = QWidget(self)
        central.setObjectName("body")
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_rail())

        body = QWidget()
        body.setObjectName("body")
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(24, 16, 24, 14)
        body_layout.setSpacing(10)
        body_layout.addWidget(self._build_topbar())
        body_layout.addWidget(self.status_panel)

        self.banner = QLabel("", self)
        self.banner.setObjectName("banner")
        self.banner.setWordWrap(True)
        self.banner.setVisible(False)
        body_layout.addWidget(self.banner)
        self.notice = Notice()
        self.notice.action.connect(self._on_notice_action)
        self.notice.dismissed.connect(self._clear_problem)
        body_layout.addWidget(self.notice)

        self.stack = QStackedWidget(self)
        for key, _label, _sub in ALL_PANELS:
            panel = self._build_panel(key)
            if key == "hud":
                panel = self._mount_chat_dock(panel)
            self.panels[key] = panel
            self.stack.addWidget(panel)
        body_layout.addWidget(self.stack, 1)

        # Row 2515: the chat page (transcript) and the dock both exist now, so
        # reopen the newest saved conversation once, before the first paint.
        self._resume_last_conversation()
        self.things.set_advanced(self._advanced)

        root.addWidget(body, 1)
        self.setCentralWidget(central)
        self._tick_clock()
        self._start_animation()
        self._apply_language_ui()
        self._apply_accessibility()
        self._apply_tab_order()

    # -- first-run welcome (4 steps) -----------------------------------------

    def _maybe_onboard(self) -> None:
        """Offer the welcome once, on a real first launch (never headless)."""
        if getattr(self, "_onboard_checked", False):
            return
        self._onboard_checked = True
        if self._welcome_pending():
            QTimer.singleShot(700, self.show_onboarding)

    def _welcome_pending(self) -> bool:
        """True on a real first start (never headless) until the welcome screen is closed."""
        if os.environ.get("JARVIS_QT_NO_MIC") or os.environ.get("JARVIS_NO_ONBOARDING"):
            return False
        return not get_path(self.store.merged(), "app.onboarded")

    def _release_mic(self, *_) -> None:
        """The welcome screen is gone (finished, skipped or closed): start the mic now."""
        if self._mic_held:
            self._mic_held = False
            self._start_device_autodetect()

    def _onboarding_actions(self) -> OnboardingActions:
        def save_name(text: str) -> str | None:
            if not text:
                return "Please type a name."
            result = self.store.save({"app.name": text})
            if not result.get("ok"):
                return str(result.get("error") or "That name could not be saved.")
            self.reload_settings()
            return None

        def request_mic(done) -> None:
            def work():
                return doctor.run_mic_check(
                    request=True, timeout_s=60.0, device=self._input_device,
                    device_fallback=self._fallbacks,
                )

            def finished(result: dict) -> None:
                granted = bool((result or {}).get("granted"))
                self._apply_mic_result(result or {})
                if granted:
                    done(True, "")
                else:
                    done(False, self._problem[1], self._mic_permission)

            self._run_bg(work, finished, label="mic permission")

        def check_brain(done) -> None:
            def work():
                from . import settings as st

                merged = self.store.merged()
                profile = str(get_path(merged, "llm.active_profile") or "splash")
                prof = dict(get_path(merged, f"llm.profiles.{profile}") or {})
                base = prof.get("base_url", "")
                if prof.get("stage") == "ollama_native":
                    return st.test_ollama(base)
                return st.test_llm(base)

            def finished(result) -> None:
                ok, message = result
                self._set_check("llm", ok, "ready" if ok else "offline", str(message))
                done(bool(ok), "" if ok else "Start your model app (Splash or Ollama), then press Retry.")

            self._run_bg(work, finished, label="brain check")

        def finish(skipped: bool) -> None:
            self.store.save({"app.onboarded": True})
            self.log.write(f"onboarding: {'skipped' if skipped else 'finished'}")

        return OnboardingActions(
            save_name=save_name, request_mic=request_mic, check_brain=check_brain,
            play_sample=lambda: self._speak_greeting(force=True), finish=finish,
            open_privacy_settings=self._open_mic_privacy,
        )

    def _open_mic_privacy(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl(
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
        ))

    def show_onboarding(self) -> OnboardingDialog:
        """Open the four-step welcome (also reachable from Help > Welcome tour)."""
        dialog = OnboardingDialog(
            self._onboarding_actions(), name=self.name, parent=self, language=self.language
        )
        self._onboarding = dialog
        dialog.finished.connect(self._release_mic)
        dialog.open()
        return dialog

    # -- accessibility (R24) ------------------------------------------------

    def _apply_accessibility(self) -> None:
        """Names, descriptions, focus policy, tab order and keyboard activation.

        Runs after the shell is built and again after a panel is rebuilt, so a
        control added later is named too (the test lists any that are not).
        """
        name = self.name
        for widget, label, desc in (
            (getattr(self, "big_mic", None), f"Talk to {name}",
             "Starts or stops listening. While the assistant speaks, it interrupts."),
            (getattr(self, "stop_button", None), "Stop",
             "Stops speaking and listening right away."),
            (getattr(self, "search", None), "Search panels and settings",
             "Type to filter. Press Control K for the command palette."),
            (getattr(self, "chat_input", None), "Type a message",
             "Press Return to send."),
        ):
            if widget is not None:
                a11y.describe(widget, label, desc)
        for key, button in self.nav_buttons.items():
            a11y.describe(button, i18n.t(f"nav.{key}", self.language), self._panel_subtitle(key))
        orb = getattr(self, "orb", None)
        if orb is not None and not getattr(orb, "_a11y_wired", False):
            orb.activated.connect(self._on_voice_click)
            orb._a11y_wired = True
        bar = getattr(self, "voice_level", None)
        if bar is not None and not getattr(bar, "_a11y_wired", False):
            bar.activated.connect(self._on_voice_click)
            bar._a11y_wired = True
        for key, panel in self.panels.items():
            for readout in panel.findChildren(QTextEdit):
                if readout.objectName() == "readout" and not readout.accessibleName():
                    readout.setAccessibleName(
                        f"{i18n.t(f'nav.{key}', self.language)} details"
                    )
        self._a11y_unnamed = a11y.apply_names(self, self.language)
        # Tab order: search, the rail toggle, the rail rows, then the mic.
        a11y.tab_chain(
            [getattr(self, "search", None), getattr(self, "rail_toggle", None)]
            + [self.nav_buttons[k] for k in self.nav_buttons]
            + [getattr(self, "big_mic", None), getattr(self, "stop_button", None),
               getattr(self, "chat_input", None), getattr(self, "send_button", None)]
        )

    # -- i18n --------------------------------------------------------------

    def _bind(self, widget, key: str, prop: str = "text") -> None:
        """Register a widget for translation (text or placeholder)."""
        self._i18n.append((widget, key, prop))

    # -- assistant name ---------------------------------------------------

    @property
    def name(self) -> str:
        """The configured assistant name (default "Jarvis"), live from the store.

        Read from the merged config on every use, so renaming in Settings
        applies without a restart (save_settings reloads the UI anyway).
        """
        try:
            return assistant_name(self.store.merged())
        except Exception:  # noqa: BLE001 - a broken config must not kill the UI
            return "Jarvis"

    def _t(self, key: str, **kwargs) -> str:
        """i18n.t with placeholder interpolation for name-aware strings."""
        text = i18n.t(key, self.language)
        if not kwargs:
            return text
        try:
            return text.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            return text

    @property
    def greeting_text(self) -> str:
        """The spoken greeting: always the configured assistant name.

        The wake word stays "hey jarvis" (the openWakeWord model is fixed), but
        everything the user *hears* as identity uses the configured name.
        """
        return self._t("voice.greeting", name=self.name)

    def _speak_greeting(self, force: bool = False) -> None:
        """Speak the greeting once, on window show, with the configured name.

        `force` is the onboarding "Hear my voice" button: it plays even when
        spoken replies are off, because the user asked to hear it.
        """
        if (not self._speak_replies and not force) or self._voice_state != "idle":
            return
        text = self.greeting_text
        self.log.write(f"voice: greeting: {text}")

        def work():
            try:
                from .io import write_wav

                pipe = self._get_pipeline()
                audio = pipe.tts.synthesize(text)
                return write_wav(reply_path(), audio)
            except Exception as exc:  # a failed greeting must not disturb the app
                self.log.write(f"greeting: skipped: {exc}")
                return None

        self._run_bg(
            work,
            lambda path: self._speak_reply(path) if path else None,
            label="tts-greeting",
        )

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._sync_animation_timer()
        self._maybe_onboard()
        if self._greeting_shown:
            return
        self._greeting_shown = True
        if self._speak_replies:
            # Let the window and the pipeline settle before speaking.
            QTimer.singleShot(1200, self._speak_greeting)

    def _apply_language_ui(self) -> None:
        for widget, key, prop in self._i18n:
            text = i18n.t(key, self.language)
            try:
                if prop == "placeholder":
                    widget.setPlaceholderText(text)
                else:
                    widget.setText(text)
            except RuntimeError:  # noqa: PERF203 - widget deleted during a rebuild
                continue
        self._on_language_changed()
        self._refresh_toggle_text()
        history_panel = getattr(self, "history_panel", None)
        if history_panel is not None:
            history_panel.set_language(self.language)
        privacy_panel = getattr(self, "privacy_panel", None)
        if privacy_panel is not None:
            privacy_panel.set_language(self.language)
        if getattr(self, "heard_panel", None) is not None:
            self.heard_panel.set_language(self.language)
        schedules_panel = getattr(self, "schedules_panel", None)
        if schedules_panel is not None:
            schedules_panel.set_language(self.language)
        k4_panels.set_language(self, self.language)  # row 2400 (lane K4)
        keys_panel = getattr(self, "keys_panel", None)
        if keys_panel is not None:
            keys_panel.set_language(self.language)
        system_panel.set_language(self, self.language)  # row 2401 (lane K5)
        agent_integrations.set_language(self, self.language)  # row 2478 (lane U4)
        things = getattr(self, "things", None)
        if things is not None:
            things.set_language(self.language)
        for page in self._hud_extension_pages():  # row 2496: sibling HUD pages
            set_language = getattr(page, "set_language", None)
            if callable(set_language):
                set_language(self.language)
        # Name-aware strings use interpolation, so they are refreshed here
        # rather than through _bind (which stores a plain key).
        brand_label = getattr(self, "brand_label", None)
        if brand_label is not None:
            brand_label.setText(self._t("brand.name", name=self.name))
        self._refresh_rail_labels()
        self.setWindowTitle(self._t("window.title", name=self.name))
        chat_header = getattr(self, "chat_header", None)
        if chat_header is not None:
            chat_header.setText(self._t("chat.header", name=self.name))
        chat_greeting = getattr(self, "chat_greeting", None)
        if chat_greeting is not None:
            chat_greeting.setText(self._t("chat.greeting", name=self.name))
        chat_input = getattr(self, "chat_input", None)
        if chat_input is not None:
            chat_input.setPlaceholderText(self._t("talk.placeholder", name=self.name))
        agent_input = getattr(self, "agent_input", None)
        if agent_input is not None:
            agent_input.setPlaceholderText(self._t("agent.placeholder", name=self.name))
        agent_header = getattr(self, "agent_header", None)
        if agent_header is not None:
            agent_header.setText(self._t("agent.header", name=self.name))
        teams_header = getattr(self, "teams_header", None)
        if teams_header is not None:
            teams_header.setText(self._t("teams.header", name=self.name))
        teams_task = getattr(self, "teams_task", None)
        if teams_task is not None:
            teams_task.setPlaceholderText(self._t("teams.task_placeholder"))
        team_header = getattr(self, "team_header", None)
        if team_header is not None:
            team_header.setText(self._t("team.header", name=self.name))
        team_page = getattr(self, "team_page", None)
        if team_page is not None:
            team_page.set_language(self.language)
        render_lists = getattr(self, "_render_agent_lists", None)
        if callable(render_lists):
            render_lists()
        render_teams = getattr(self, "_render_teams", None)
        if callable(render_teams):
            render_teams()

    def _on_language_changed(self) -> None:
        """Refresh the texts that are set outside _bind (state-dependent)."""
        if hasattr(self, "title_label"):
            key = self._current_key() if hasattr(self, "stack") else "command"
            self.title_label.setText(i18n.t(f"nav.{key}", self.language))
            self.subtitle_label.setText(self._panel_subtitle(key))
        if hasattr(self, "talk_label") and self._voice_state == "idle":
            self.talk_label.setText(i18n.t("voice.idle", self.language))
        if hasattr(self, "voice_state_label") and self._voice_state == "idle":
            self._set_voice_state("idle")
        if hasattr(self, "type_link"):
            self.type_link.setText(
                i18n.t(
                    "voice.hide_typing" if not self.composer.isHidden() else "voice.type_instead",
                    self.language,
                )
            )
        if hasattr(self, "action_label") and self.action_label.text() in (
            "ready", i18n.t("status.ready", "en"), i18n.t("status.ready", "hi_en")
        ):
            self.action_label.setText(i18n.t("status.ready", self.language))
        if hasattr(self, "voice_model"):
            self._refresh_voice_model_label()

    # -- simple view: Advanced and More ----------------------------------------

    def _advanced_only(self, widget: QWidget) -> QWidget:
        """Register a widget that only shows under 'Advanced' (paths, logs, raw numbers)."""
        self._advanced_widgets.append(widget)
        widget.setVisible(self._advanced)
        return widget

    def _set_advanced(self, on: bool) -> None:
        self._advanced = bool(on)
        for widget in self._advanced_widgets:
            try:
                widget.setVisible(self._advanced)
            except RuntimeError:  # deleted during a rebuild
                continue
        # A collapsed rail has no room for the voice/paths block, even when
        # Advanced is on: reopening the rail restores it (row 2506).
        if getattr(self, "_rail_collapsed", False):
            voice = getattr(self, "voice_block", None)
            if voice is not None:
                voice.setVisible(False)
        self._apply_advanced_nav()
        note = getattr(self, "core_hidden_note", None)
        if note is not None:
            note.setVisible(not self._advanced)
        more = getattr(self, "settings_more_note", None)
        if more is not None:
            more.setVisible(not self._advanced)
        if getattr(self, "_settings_boxes", None):
            self._apply_settings_filter(self.settings_filter.text())
        self._save_voice_flag("app.advanced", self._advanced)
        self.log.write(f"ui: advanced={self._advanced}")

    def _apply_advanced_nav(self) -> None:
        button = getattr(self, "more_button", None)
        if button is None:
            return
        button.setVisible(self._advanced)
        if not self._advanced:
            button.setChecked(False)
            self._set_more_open(False)
            if hasattr(self, "stack") and self._current_key() in MORE_NAV:
                self.show_panel("hud")
        things = getattr(self, "things", None)
        if things is not None:
            things.set_advanced(self._advanced)

    def _toggle_more(self, on: bool) -> None:
        """Open/close the power-page drawer without changing the rail width."""
        self._set_more_open(bool(on))
        self._refresh_more_button()

    def _set_more_open(self, on: bool) -> None:
        """Show/hide the MAIN group and the extra HUD/SYSTEM rows in place."""
        box = getattr(self, "more_box", None)
        if box is not None:
            box.setVisible(bool(on))
        for key in MORE_NAV:
            row = getattr(self, "_nav_rows", {}).get(key)
            if row is not None:
                row.setVisible(bool(on))

    def _refresh_more_button(self) -> None:
        """The More/Fewer label (or icon only) and its tooltip."""
        button = getattr(self, "more_button", None)
        if button is None:
            return
        on = button.isChecked()
        collapsed = bool(getattr(self, "_rail_collapsed", False))
        label = i18n.t("nav.fewer" if on else "nav.more", self.language)
        arrow = "\u25b4" if on else "\u25be"
        button.setText("" if collapsed else f"{label}  {arrow}")
        button.setIcon(
            make_icon("more", self._theme_tokens()["text_dim"], RAIL_ICON_SIZE)
        )
        button.setIconSize(QSize(RAIL_ICON_SIZE, RAIL_ICON_SIZE))
        button.setToolTip(label)
        button.setProperty("collapsed", collapsed)
        repolish(button)

    def _rail_collapsed_preference(self) -> bool:
        """`app.rail_collapsed` from the merged config; absent means open."""
        try:
            return bool(get_path(self.store.merged(), RAIL_COLLAPSE_KEY, False))
        except Exception:  # noqa: BLE001 - a view preference never blocks launch
            return False

    def _rail_tooltip(self, key: str) -> str:
        """Full label + subtitle: the only label a collapsed icon row has."""
        label = i18n.t(f"nav.{key}", self.language)
        subtitle = self._panel_subtitle(key)
        return f"{label} \u2014 {subtitle}" if subtitle else label

    def _rail_caption(self, section: str) -> QLabel:
        """One micro-caps section caption (HUD, MAIN, INTELLIGENCE, SYSTEM)."""
        label = QLabel(section)
        label.setObjectName("railCaption")
        font = QFont(label.font())
        font.setCapitalization(QFont.Capitalization.AllUppercase)
        font.setWeight(QFont.Weight.ExtraBold)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.8)
        label.setFont(font)
        return label

    def toggle_rail(self) -> None:
        """Fold the rail to its icon strip, or open it again (brand toggle)."""
        self.set_rail_collapsed(not bool(getattr(self, "_rail_collapsed", False)))

    def set_rail_collapsed(self, collapsed: bool, *, save: bool = True) -> None:
        """Set the rail state; persists `app.rail_collapsed` by default."""
        self._apply_rail_state(collapsed, save=save)

    def _apply_rail_state(self, collapsed: bool, *, save: bool = False) -> None:
        """Paint 216 px expanded / 64 px collapsed and swap labels for tips."""
        collapsed = bool(collapsed)
        self._rail_collapsed = collapsed
        rail = getattr(self, "rail", None)
        if rail is None:
            return
        tokens = self._theme_tokens()
        rail.setFixedWidth(RAIL_WIDTH_COLLAPSED if collapsed else RAIL_WIDTH_EXPANDED)
        rail.setProperty("collapsed", collapsed)
        repolish(rail)
        self._rail_layout.setContentsMargins(
            *(RAIL_MARGINS_COLLAPSED if collapsed else RAIL_MARGINS_EXPANDED)
        )
        self._brand_layout.setSpacing(0 if collapsed else 8)
        self.brand_text.setVisible(not collapsed)
        logo_size = 26 if collapsed else 28
        self.brand_logo.setFixedSize(logo_size, logo_size)
        self.brand_logo.setPixmap(logo_pixmap(logo_size, tokens["accent"]))
        for caption in self._nav_captions.values():
            # The six everyday pages need no group title.
            caption.setVisible(not collapsed and caption is not self._nav_captions.get("HUD"))
            caption.setProperty("collapsed", collapsed)
            repolish(caption)
        for key, button in self.nav_buttons.items():
            button.setText("" if collapsed else i18n.t(f"nav.{key}", self.language))
            button.setToolTip(self._rail_tooltip(key))
            button.setProperty("collapsed", collapsed)
            repolish(button)
        self.advanced_toggle.setText(
            "" if collapsed else i18n.t("advanced.show", self.language)
        )
        self.advanced_toggle.setToolTip(
            "Show technical details: file paths, logs, model names, raw numbers."
        )
        self.advanced_toggle.setProperty("collapsed", collapsed)
        repolish(self.advanced_toggle)
        self._refresh_more_button()
        self.rail_toggle.setIcon(
            make_icon("expand" if collapsed else "collapse", tokens["text_dim"], 16)
        )
        self.rail_toggle.setIconSize(QSize(16, 16))
        toggle_hint = "Expand sidebar" if collapsed else "Collapse sidebar"
        self.rail_toggle.setToolTip(toggle_hint)
        self.rail_toggle.setAccessibleName(toggle_hint)
        self.rail_toggle.setAccessibleDescription(
            "Folds the navigation rail to icons, or opens the full rail."
        )
        self.action_label.setVisible(bool(self._advanced) and not collapsed)
        self.voice_block.setVisible(bool(self._advanced) and not collapsed)
        if save:
            self._save_voice_flag(RAIL_COLLAPSE_KEY, collapsed)
            self.log.write(f"ui: rail_collapsed={collapsed}")

    def _refresh_rail_labels(self) -> None:
        """Re-apply nav/More/Advanced text after a language change."""
        collapsed = bool(getattr(self, "_rail_collapsed", False))
        for key, button in getattr(self, "nav_buttons", {}).items():
            button.setText("" if collapsed else i18n.t(f"nav.{key}", self.language))
            button.setToolTip(self._rail_tooltip(key))
        self._refresh_more_button()
        box = getattr(self, "advanced_toggle", None)
        if box is not None:
            box.setText("" if collapsed else i18n.t("advanced.show", self.language))

    def _build_rail(self) -> QWidget:
        """The collapsible HUD rail (row 2506).

        Grouped exactly like ``NAV_SECTIONS`` so the captions (HUD, MAIN,
        INTELLIGENCE, SYSTEM), the row order and the tab order cannot drift.
        Rows whose key is in ``MORE_NAV`` are the power pages: MAIN is the
        drawer, while HUD and SYSTEM keep their primary row visible and tuck
        only their extras into it. The drawer lives between the captions it
        belongs to, so opening it never reorders the rail.
        """
        self._rail_collapsed = self._rail_collapsed_preference()
        self._nav_rows: dict[str, QFrame] = {}
        self._nav_captions: dict[str, QLabel] = {}
        self._nav_glow: dict[str, QGraphicsDropShadowEffect] = {}
        self._section_keys: dict[str, tuple[str, ...]] = {}

        rail = QWidget(self)
        rail.setObjectName("rail")
        self.rail = rail
        rail.setFixedWidth(
            RAIL_WIDTH_COLLAPSED if self._rail_collapsed else RAIL_WIDTH_EXPANDED
        )
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(
            *(RAIL_MARGINS_COLLAPSED if self._rail_collapsed else RAIL_MARGINS_EXPANDED)
        )
        layout.setSpacing(4)
        self._rail_layout = layout

        # Brand row: glyph + wordmark (hidden when folded) + the toggle.
        brand_row = QWidget()
        brand_row.setObjectName("railBrand")
        brand_layout = QHBoxLayout(brand_row)
        brand_layout.setContentsMargins(0, 0, 0, 0)
        brand_layout.setSpacing(8)
        self._brand_layout = brand_layout
        logo = QLabel()
        self.brand_logo = logo
        logo.setPixmap(logo_pixmap(28, self._theme_tokens()["accent"]))
        logo.setFixedSize(28, 28)
        brand_layout.addWidget(logo)
        self.brand_text = QWidget()
        brand_text_layout = QVBoxLayout(self.brand_text)
        brand_text_layout.setContentsMargins(0, 0, 0, 0)
        brand_text_layout.setSpacing(1)
        brand = QLabel(self._t("brand.name", name=self.name))
        brand.setObjectName("brand")
        brand_font = QFont(brand.font())
        # JARVIS in the rail even though the text (and every test/i18n path)
        # keeps the configured name: capitalisation is a font property.
        brand_font.setCapitalization(QFont.Capitalization.AllUppercase)
        brand.setFont(brand_font)
        self.brand_label = brand
        sub = QLabel(i18n.t("app.tagline", self.language))
        sub.setObjectName("brandSub")
        self._bind(sub, "app.tagline")
        brand_text_layout.addWidget(brand)
        brand_text_layout.addWidget(sub)
        brand_layout.addWidget(self.brand_text, 1)
        self.rail_toggle = QPushButton()
        self.rail_toggle.setObjectName("railToggle")
        self.rail_toggle.setFixedSize(24, 24)
        self.rail_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rail_toggle.clicked.connect(self.toggle_rail)
        brand_layout.addWidget(self.rail_toggle, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(brand_row)

        # Nav list. A scroll area keeps the last row reachable when "More" is
        # open on a short window; the rail's own width never changes with it.
        nav_scroll = QScrollArea()
        nav_scroll.setObjectName("railScroll")
        nav_scroll.setWidgetResizable(True)
        nav_scroll.setFrameShape(QFrame.Shape.NoFrame)
        nav_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        nav_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        nav_host = QWidget()
        nav_host.setObjectName("railNavHost")
        nav_layout = QVBoxLayout(nav_host)
        nav_layout.setContentsMargins(0, 0, 0, 0)
        nav_layout.setSpacing(2)
        nav_scroll.setWidget(nav_host)
        self._nav_scroll = nav_scroll
        self._nav_layout = nav_layout
        layout.addWidget(nav_scroll, 1)

        labels = {key: (label, sub) for _sec, items in NAV_SECTIONS for key, label, sub in items}
        assert set(PRIMARY_NAV) | set(MORE_NAV) == set(labels)

        def nav_row(key: str, parent_layout: QVBoxLayout) -> None:
            row = QFrame()
            row.setObjectName("navRow")
            row.setFixedHeight(RAIL_ROW_HEIGHT)
            row.setProperty("active", False)
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(0)
            bar = QFrame()
            bar.setObjectName("navBar")
            bar.setFixedWidth(2)
            bar.setFixedHeight(RAIL_ROW_HEIGHT)
            bar.setVisible(False)
            glow = QGraphicsDropShadowEffect(bar)
            glow.setBlurRadius(18.0)
            glow.setOffset(0.0, 0.0)
            glow_colour = QColor(self._theme_tokens()["accent"])
            glow_colour.setAlpha(170)
            glow.setColor(glow_colour)
            glow.setEnabled(False)
            bar.setGraphicsEffect(glow)
            row_layout.addWidget(bar)
            button = QPushButton(i18n.t(f"nav.{key}", self.language))
            self._bind(button, f"nav.{key}")
            button.setObjectName("nav")
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFixedHeight(RAIL_ROW_HEIGHT)
            button.setIconSize(QSize(RAIL_ICON_SIZE, RAIL_ICON_SIZE))
            button.setIcon(
                make_icon(key, self._theme_tokens()["text_faint"], RAIL_ICON_SIZE)
            )
            button.clicked.connect(lambda _checked=False, k=key: self.show_panel(k))
            row_layout.addWidget(button, 1)
            parent_layout.addWidget(row)
            self.nav_buttons[key] = button
            self.nav_bars[key] = bar
            self._nav_rows[key] = row
            self._nav_glow[key] = glow

        def caption(section: str, parent_layout: QVBoxLayout) -> QLabel:
            label = self._rail_caption(section)
            parent_layout.addWidget(label)
            self._nav_captions[section] = label
            return label

        # Section groups in NAV_SECTIONS order: HUD, MAIN, INTELLIGENCE, SYSTEM.
        for section, items in NAV_SECTIONS:
            self._section_keys[section] = tuple(key for key, _label, _sub in items)
            if section == "MAIN":
                self.more_box = QWidget()
                self.more_box.setObjectName("railMore")
                more_layout = QVBoxLayout(self.more_box)
                more_layout.setContentsMargins(0, 0, 0, 0)
                more_layout.setSpacing(2)
                caption(section, more_layout)
                for key, _label, _sub in items:
                    nav_row(key, more_layout)
                self.more_box.setVisible(False)
                nav_layout.addWidget(self.more_box)
                continue
            caption(section, nav_layout).setVisible(False)  # six pages need no group title
            for key, _label, _sub in items:
                nav_row(key, nav_layout)
        nav_layout.addStretch(1)

        voice = QFrame()
        voice.setObjectName("voiceBlock")
        voice_layout = QVBoxLayout(voice)
        voice_layout.setContentsMargins(10, 9, 10, 9)
        voice_layout.setSpacing(6)
        header_row = QHBoxLayout()
        header_row.setSpacing(6)
        self.voice_dot = PulseDot(ACCENT)
        header_row.addWidget(self.voice_dot)
        voice_caption = QLabel(i18n.t("voice.status", self.language))
        self._bind(voice_caption, "voice.status")
        voice_caption.setObjectName("railSection")
        voice_caption.setContentsMargins(0, 0, 0, 0)
        header_row.addWidget(voice_caption)
        header_row.addStretch(1)
        voice_layout.addLayout(header_row)
        self.voice_device = QLabel("probing input…")
        self.voice_device.setObjectName("mono")
        self.voice_device.setWordWrap(True)
        voice_layout.addWidget(self.voice_device)
        self.voice_model = QLabel("")
        self.voice_model.setObjectName("modelActive")
        self.voice_model.setWordWrap(True)
        voice_layout.addWidget(self.voice_model)
        self.voice_block = voice
        self._advanced_only(voice)
        layout.addWidget(voice)
        layout.addSpacing(6)

        self.action_label = QLabel("ready")
        self.action_label.setObjectName("mono")
        self.action_label.setWordWrap(True)
        self.action_label.setMinimumHeight(30)
        layout.addWidget(self.action_label)
        self.status_label = self.action_label
        self._advanced_only(self.action_label)
        self.advanced_toggle = QCheckBox(i18n.t("advanced.show", self.language))
        self.advanced_toggle.setObjectName("toggle")
        self.advanced_toggle.setChecked(self._advanced)
        self.advanced_toggle.setToolTip(
            "Show technical details: file paths, logs, model names, raw numbers."
        )
        self.advanced_toggle.toggled.connect(self._set_advanced)
        layout.addWidget(self.advanced_toggle)
        # Bottom cluster: Advanced and More sit on the same left edge, in the
        # same 40 px row language as the nav above them.
        self.more_button = QPushButton(i18n.t("nav.more", self.language) + "  \u25be")
        self.more_button.setObjectName("moreNav")
        self.more_button.setCheckable(True)
        self.more_button.setFixedHeight(RAIL_ROW_HEIGHT)
        self.more_button.setIconSize(QSize(RAIL_ICON_SIZE, RAIL_ICON_SIZE))
        self.more_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more_button.toggled.connect(self._toggle_more)
        layout.addWidget(self.more_button)
        self._refresh_voice_model_label()
        self._set_more_open(False)
        self.more_button.setVisible(self._advanced)
        self._apply_rail_state(self._rail_collapsed)
        return rail

    def _build_topbar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("topBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 10)
        layout.setSpacing(14)

        text_box = QVBoxLayout()
        text_box.setSpacing(1)
        self.title_label = QLabel("Command Center")
        self.title_label.setObjectName("panelTitle")
        self.subtitle_label = QLabel("")
        self.subtitle_label.setObjectName("panelSub")
        text_box.addWidget(self.title_label)
        text_box.addWidget(self.subtitle_label)
        layout.addLayout(text_box)
        layout.addStretch(1)

        self.search = QLineEdit()
        self.search.setObjectName("search")
        self.search.setPlaceholderText("Search panels & settings   ⌘K")
        self.search.setFixedWidth(250)
        self.search.textChanged.connect(self._on_search)
        self.search.returnPressed.connect(self._on_search_submit)
        layout.addWidget(self.search, 0, Qt.AlignmentFlag.AlignVCenter)

        # One status dot instead of three jargon chips. Clicking it opens a
        # small panel with the three facts in plain words (Brain, Microphone,
        # Wake word); the chips live there.
        self.check_widgets: dict[str, tuple[QLabel, QLabel, QLabel]] = {}
        self.check_chips: dict[str, QFrame] = {}
        self._check_ok: dict[str, bool | None] = {}
        self.status_pill = QPushButton("\u25cf  " + i18n.t("status.checking", self.language))
        self.status_pill.setObjectName("statusPill")
        self.status_pill.setCheckable(True)
        self.status_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.status_pill.setToolTip("Click to see the brain, microphone and wake word")
        self.status_pill.toggled.connect(self._on_status_pill)
        layout.addWidget(self.status_pill, 0, Qt.AlignmentFlag.AlignVCenter)
        self.status_panel = QFrame()
        self.status_panel.setObjectName("statusPanel")
        panel_layout = QHBoxLayout(self.status_panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(10)
        for key, caption in (("llm", "Brain"), ("mic", "Microphone"), ("wake", "Wake word")):
            panel_layout.addWidget(self._status_chip(key, caption))
        panel_layout.addStretch(1)
        self.status_panel.setVisible(False)

        clock_box = QVBoxLayout()
        clock_box.setSpacing(0)
        self.clock_label = QLabel("--:--:--")
        self.clock_label.setObjectName("clock")
        self.clock_label.setFont(mono_font(12))
        self.clock_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.clock_date = QLabel("")
        self.clock_date.setObjectName("clockDate")
        self.clock_date.setAlignment(Qt.AlignmentFlag.AlignRight)
        clock_box.addWidget(self.clock_label)
        clock_box.addWidget(self.clock_date)
        self._advanced_only(self.clock_label)
        self._advanced_only(self.clock_date)
        layout.addLayout(clock_box)
        return bar

    def _status_chip(self, key: str, caption: str) -> QFrame:
        chip = QFrame()
        chip.setObjectName("chip")
        layout = QHBoxLayout(chip)
        layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(6)
        dot = QLabel("●")
        dot.setObjectName("dotMuted")
        dot.setFixedWidth(10)
        cap = QLabel(i18n.t(f"chip.{key}", self.language))
        self._bind(cap, f"chip.{key}")
        cap.setObjectName("chipCaption")
        value = QLabel("—")
        value.setObjectName("chipValue")
        layout.addWidget(dot)
        layout.addWidget(cap)
        layout.addWidget(value)
        reason = QLabel("")
        reason.setVisible(False)
        chip.setToolTip(f"{caption}: checking…")
        self.check_widgets[key] = (dot, value, reason)
        self.check_chips[key] = chip
        return chip

    def _build_voice_options(self) -> QWidget:
        """Under the orb: two plain on/off switches and the 'Type instead' link.

        There is no bottom bar and no second microphone: the orb is the only
        mic control (one purpose per screen).
        """
        row = QWidget()
        row.setObjectName("voiceOptions")
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(18)
        layout.addStretch(1)

        self.speak_check = QCheckBox("")
        self.speak_check.setObjectName("toggle")
        self.speak_check.setToolTip(i18n.t("voice.idle_hint", self.language))
        self.speak_check.setChecked(bool(self._speak_replies))
        self.speak_check.toggled.connect(self._on_speak_toggled)
        layout.addWidget(self.speak_check)

        self.hands_free_check = QCheckBox("")
        self.hands_free_check.setObjectName("toggle")
        self.hands_free_check.setToolTip(i18n.t("voice.hands_free_hint", self.language))
        self.hands_free_check.setChecked(bool(self._hands_free))
        self.hands_free_check.toggled.connect(self._on_hands_free_toggled)
        layout.addWidget(self.hands_free_check)

        self.type_link = QPushButton(i18n.t("voice.type_instead", self.language))
        self._bind(self.type_link, "voice.type_instead")
        self.type_link.setObjectName("typeLink")
        self.type_link.setCursor(Qt.CursorShape.PointingHandCursor)
        self.type_link.setToolTip("Show the text box instead of talking")
        self.type_link.clicked.connect(self._show_composer)
        layout.addWidget(self.type_link)
        self.history_button = QPushButton("History")
        self.history_button.setObjectName("typeLink")
        self.history_button.setCheckable(True)
        self.history_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.history_button.setToolTip("Saved conversations: search, open, rename, delete")
        self.history_button.toggled.connect(self._toggle_history)
        layout.addWidget(self.history_button)
        layout.addStretch(1)
        self._refresh_toggle_text()
        return row

    def _toggle_history(self, on: bool) -> None:
        self.history_panel.setVisible(bool(on))
        if on:
            self.history_panel.reload()

    def _refresh_toggle_text(self) -> None:
        """'Speak replies: On' - the word, not only the box, says on or off."""
        for box, key in (
            (getattr(self, "speak_check", None), "voice.speak_replies"),
            (getattr(self, "hands_free_check", None), "voice.hands_free"),
        ):
            if box is None:
                continue
            state = "On" if box.isChecked() else "Off"
            box.setText(f"{i18n.t(key, self.language)}: {state}")

    def _toggle_talk(self) -> None:
        """Rail 'Tap to talk': same entry point as every other mic."""
        self._on_voice_click()

    # -- animation + clock -------------------------------------------------

    def _read_reduce_motion(self) -> bool:
        """`app.reduce_motion`; when the user never set it, follow the macOS
        "Reduce motion" preference (C1-09). The user's own choice always wins."""
        try:
            value = get_path(self.store.merged(), "app.reduce_motion")
        except Exception:  # noqa: BLE001 - a view preference never blocks start
            return False
        if value is None:
            return a11y.os_reduce_motion()
        return bool(value)

    def _set_reduce_motion(self, on: bool) -> None:
        """Apply now and persist; a still orb, no 30 fps timer."""
        self._reduce_motion = bool(on)
        self._save_voice_flag("app.reduce_motion", bool(on))
        self._sync_animation_timer()
        orb = getattr(self, "orb", None)
        if orb is not None:
            orb.set_reduced_motion(bool(on))
        hud_page = getattr(self, "hud_page", None)
        if hud_page is not None:
            hud_page.set_reduced_motion(bool(on))
        self.log.write(f"ui: reduce_motion={bool(on)}")

    def _sync_animation_timer(self) -> None:
        """30 fps while visible and motion is on; stopped when hidden or reduced."""
        timer = getattr(self, "_anim", None)
        if timer is None:
            return
        want = (not self._reduce_motion) and self.isVisible() and not self.isMinimized()
        if want and not timer.isActive():
            timer.start()
        elif not want and timer.isActive():
            timer.stop()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().hideEvent(event)
        self._sync_animation_timer()

    def _start_animation(self) -> None:
        self._anim_phase = 0.0
        self._anim = QTimer(self)
        self._anim.setInterval(33)  # ~30 fps, one timer for orb + mic pulse
        self._anim.timeout.connect(self._animate)
        if not self._reduce_motion:
            self._anim.start()
        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(1000)
        self._clock_timer.timeout.connect(self._tick_clock)
        self._clock_timer.start()

    def _animate(self) -> None:
        self._anim_phase = (self._anim_phase + 0.033) % 1000.0
        if self._current_key() == "command" and hasattr(self, "backdrop"):
            self.backdrop.tick(0.033)
        orb = getattr(self, "orb", None)
        if orb is not None and self._current_key() == "command":
            level = self.level_bar.peak if hasattr(self, "level_bar") else 0.0
            orb.tick(0.033, level)
        if hasattr(self, "voice_dot"):
            self.voice_dot.tick(0.033)
        if hasattr(self, "voice_spinner") and self.voice_spinner.isVisible():
            frame = VOICE_SPINNER_FRAMES[int(self._anim_phase / 0.28) % len(VOICE_SPINNER_FRAMES)]
            if self.voice_spinner.text() != frame:
                self.voice_spinner.setText(frame)
        if hasattr(self, "big_mic"):
            if self._voice_state == "listening" and hasattr(self, "level_bar"):
                self.big_mic.set_level(min(1.0, self.level_bar.peak / METER_FULL_SCALE))
            self.big_mic.tick(0.033)
            on = int(self._anim_phase / 0.5) % 2 == 1
            if on != self._pulse_on:
                self._pulse_on = on

    def _tick_clock(self) -> None:
        now = datetime.now()
        self.clock_label.setText(now.strftime("%H:%M:%S"))
        self.clock_date.setText(now.strftime("%a %d %b").upper())

    def _on_search(self, text: str) -> None:
        """The top search filters Settings; on any other panel it filters panels."""
        if self._current_key() == "settings":
            self.settings_filter.setText(text)

    def _focus_search(self) -> None:
        self.search.setFocus()
        self.search.selectAll()

    def _on_search_submit(self) -> None:
        needle = self.search.text().strip().lower()
        if not needle:
            return
        for key, label, _sub in PANELS:
            if not self._advanced and key not in PRIMARY_NAV:
                continue
            if needle in label.lower() or needle in key:
                self.show_panel(key)
                return
        self.show_panel("settings")
        self.settings_filter.setText(needle)

    def _build_menus(self) -> None:
        bar = self.menuBar()
        bar.setNativeMenuBar(True)

        app_menu = bar.addMenu("AI-OS")
        about = QAction("About AI-OS", self)
        about.setMenuRole(QAction.MenuRole.AboutRole)
        about.triggered.connect(self._about)
        app_menu.addAction(about)
        app_menu.addSeparator()
        prefs = QAction("Settings…", self)
        prefs.setShortcut(QKeySequence("Ctrl+,"))
        prefs.setMenuRole(QAction.MenuRole.PreferencesRole)
        prefs.triggered.connect(lambda: self.show_panel("settings"))
        app_menu.addAction(prefs)
        app_menu.addSeparator()
        quit_action = QAction("Quit AI-OS", self)
        quit_action.setShortcut(QKeySequence("Ctrl+Q"))
        quit_action.setMenuRole(QAction.MenuRole.QuitRole)
        quit_action.triggered.connect(self.close)
        app_menu.addAction(quit_action)

        file_menu = bar.addMenu("&File")
        reload_action = QAction("Reload config", self)
        reload_action.setShortcut(QKeySequence("Ctrl+R"))
        reload_action.triggered.connect(self.reload_settings)
        file_menu.addAction(reload_action)
        reveal = QAction("Show override file in Finder", self)
        reveal.triggered.connect(self._reveal_override)
        file_menu.addAction(reveal)
        save_action = QAction("Save settings", self)
        save_action.setShortcut(QKeySequence("Ctrl+S"))
        save_action.triggered.connect(self.save_settings)
        file_menu.addAction(save_action)
        open_log = QAction("Open app log", self)
        open_log.triggered.connect(self._open_app_log)
        file_menu.addAction(open_log)
        file_menu.addSeparator()
        close_action = QAction("Close Window", self)
        close_action.setShortcut(QKeySequence("Ctrl+W"))
        close_action.triggered.connect(self.close)
        file_menu.addAction(close_action)

        edit_menu = bar.addMenu(self._t("menu.edit"))
        self.undo_action = QAction(self._t("button.undo_last"), self)
        self.undo_action.setEnabled(False)  # armed only when there is something to undo
        self.undo_action.triggered.connect(self.agent_undo_last)
        self._bind(self.undo_action, "button.undo_last")
        edit_menu.addAction(self.undo_action)

        go_menu = bar.addMenu("&Go")
        for index, (key, label, _sub) in enumerate(PANELS, start=1):
            action = QAction(label, self)
            action.setShortcut(QKeySequence(f"Ctrl+{index}"))
            action.triggered.connect(lambda _checked=False, k=key: self.show_panel(k))
            go_menu.addAction(action)

        help_menu = bar.addMenu("&Help")
        mic_check = QAction("Microphone check…", self)
        mic_check.triggered.connect(self._run_mic_diagnostics)
        help_menu.addAction(mic_check)
        tour = QAction("Welcome tour…", self)
        tour.triggered.connect(lambda: self.show_onboarding())
        help_menu.addAction(tour)
        privacy_help = QAction(i18n.t("privacy.title", self.language), self)
        privacy_help.triggered.connect(self.show_privacy)
        help_menu.addAction(privacy_help)
        about_help = QAction("About this build", self)
        about_help.triggered.connect(self._about)
        help_menu.addAction(about_help)

        # Cmd+Enter sends from anywhere in the window (Enter alone also sends
        # from the composer, Shift+Enter adds a line).
        self._send_shortcut = QShortcut(QKeySequence("Ctrl+Return"), self)
        self._send_shortcut.activated.connect(self.send_chat)
        self._stop_shortcut = QShortcut(QKeySequence("Esc"), self)
        self._stop_shortcut.setAutoRepeat(False)  # a held Esc must not count as a second press
        self._stop_shortcut.activated.connect(self._on_escape)
        self._search_shortcut = QShortcut(QKeySequence("Ctrl+K"), self)
        self._search_shortcut.activated.connect(self._focus_search)

    # -- panel plumbing ---------------------------------------------------

    # -- talk key (hold-to-talk) ---------------------------------------------

    def _setup_hotkey(self) -> None:
        """Wire the talk key to the orb's own actions. Nothing here asks macOS for permission."""
        self._hotkey_filter = None
        self._hotkey_system = None
        self._hotkey_source_factory = getattr(self, "_hotkey_source_factory", None)
        self._hotkey_call = MainThreadCall(self)
        self._hotkey_cfg = hotkey_mod.HotkeyConfig.from_raw(self.store.merged())
        for problem in self._hotkey_cfg.problems:
            self.log.write(f"hotkey: {problem}")
        self._hotkey_hold = hotkey_mod.HoldToTalk(
            mode=self._hotkey_cfg.mode,
            start=self._on_voice_click,        # same entry point as the orb
            finish=self._on_voice_click,
            stop=self._stop_voice_via_hotkey,  # same as the Stop button and Esc
            state=lambda: self._voice_state,
            guard_active=self._hotkey_guard_active,
        )
        self._apply_hotkey_config()

    def _stop_voice_via_hotkey(self) -> None:
        self._stop_voice()

    def _hotkey_guard_active(self) -> bool:
        guard = self._echo_guard()
        return bool(guard is not None and getattr(guard, "active", False))

    def _apply_hotkey_config(self) -> None:
        cfg = self._hotkey_cfg
        app = QApplication.instance()
        old = self._hotkey_filter
        if old is not None and app is not None:
            app.removeEventFilter(old)
            old.deleteLater()
        self._hotkey_filter = None
        self._hotkey_hold.mode = cfg.mode
        if cfg.in_app and app is not None:
            self._hotkey_filter = hotkey_mod.make_qt_filter(cfg.spec, self._hotkey_hold, self)
            app.installEventFilter(self._hotkey_filter)
        if self._hotkey_system is not None:
            self._hotkey_system.stop()
        source = self._hotkey_source_factory() if self._hotkey_source_factory else None
        self._hotkey_system = hotkey_mod.SystemHotkey(
            cfg, self._hotkey_hold, source, dispatch=self._hotkey_call.call.emit
        )
        status = self._hotkey_system.start()
        self.log.write(f"hotkey: in_app={cfg.in_app} key={cfg.key} mode={cfg.mode} "
                       f"system_wide={cfg.system_wide} status={status.state}")
        group = getattr(self, "hotkey_group", None)
        if group is not None:
            group.set_config(cfg)
            group.set_status(status)

    def _on_voice_extras_changed(self, changes: dict) -> None:
        try:
            result = self.store.save(dict(changes))
            if not result.get("ok"):
                self.log.write(f"voice extras: could not save {sorted(changes)}: {result.get('error')}")
                return
        except Exception as exc:  # noqa: BLE001 - a preference never crashes the app
            self.log.write(f"voice extras: could not save {sorted(changes)}: {exc}")
            return
        self.log.write(f"voice extras: saved {sorted(changes)}")

    def _on_hotkey_changed(self, key: str, value) -> None:
        try:
            result = self.store.save({key: value})
            if not result.get("ok"):
                self.log.write(f"hotkey: could not save {key}: {result.get('error')}")
                return
        except Exception as exc:  # noqa: BLE001 - a preference never crashes the app
            self.log.write(f"hotkey: could not save {key}: {exc}")
            return
        self._hotkey_cfg = hotkey_mod.HotkeyConfig.from_raw(self.store.merged())
        self._apply_hotkey_config()

    def _teardown_hotkey(self) -> None:
        system = getattr(self, "_hotkey_system", None)
        if system is not None:
            try:
                system.stop()
            except Exception:  # noqa: BLE001 - shutdown must never raise
                pass
        flt = getattr(self, "_hotkey_filter", None)
        app = QApplication.instance()
        if flt is not None and app is not None:
            try:
                app.removeEventFilter(flt)
                flt.deleteLater()
            except RuntimeError:  # already deleted at quit
                pass
        self._hotkey_filter = None

    def _escape_stops_voice(self) -> None:
        """Esc stops speaking/listening; with nothing going on it does nothing."""
        if self._voice_state != "idle":
            self._stop_voice()

    # -- kill switch (Lane W2 owns killswitch.py; this is the window side) ------------

    def _setup_killswitch(self) -> None:
        self._killswitch = None
        self._ks_off = None
        self._stopped = False
        self._ks_call = MainThreadCall(self)  # a trigger may come from the hotkey thread
        self.toast = Toast(self)
        self.toast.style_from(self._theme_tokens())
        self._stopped_timer = QTimer(self)
        self._stopped_timer.setSingleShot(True)
        self._stopped_timer.timeout.connect(self._clear_stopped)
        self.wire_killswitch()

    def wire_killswitch(self, switch=None) -> None:
        """Hook this window to the kill switch: a stop action and a 'Stopped' listener."""
        import weakref

        self.unwire_killswitch()
        if switch is None:
            try:
                from . import killswitch

                switch = killswitch.get_killswitch()
            except Exception as exc:  # noqa: BLE001 - no kill switch must never stop the window opening
                self.log.write(f"kill switch unavailable: {type(exc).__name__}: {exc}")
                return
        self._killswitch = switch
        me = weakref.ref(self)

        def live():
            window = me()
            ok = window is not None and not getattr(window, "_shutdown_done", False) \
                and window._killswitch is switch
            return window if ok else None

        def listener(report: dict) -> None:
            window = live()
            if window is not None:
                window._ks_call.call.emit(lambda r=report: window._on_killswitch(r))

        def action() -> None:
            window = live()
            if window is not None:
                window._ks_call.call.emit(window._stop_voice)

        self._ks_off = switch.register_listener(listener)
        switch.register_action("ui_stop_voice", action)

    def unwire_killswitch(self) -> None:
        off, self._ks_off = getattr(self, "_ks_off", None), None
        self._killswitch = None
        if off is not None:
            try:
                off()
            except Exception:  # noqa: BLE001 - unhooking never raises
                pass

    def _on_escape(self) -> None:
        """Esc: stop the voice as always; two quick Escs also stop everything (kill switch)."""
        busy = self._voice_state != "idle"
        self._escape_stops_voice()
        switch = self._killswitch
        if switch is None or not switch.enabled:
            return
        if not switch.on_esc() and busy:
            self.toast.show_message(i18n.t("killswitch.armed", self.language),
                                    ms=int(switch.window_s * 1000), announce_text="")

    def _on_killswitch(self, report: dict) -> None:
        """The switch fired (Esc twice, a button or the system key): calm 'Stopped', orb at rest."""
        self._stopped = True
        self._stopped_timer.start(4000)
        self.toast.style_from(self._theme_tokens())
        self.toast.show_message(
            i18n.t("killswitch.stopped", self.language),
            detail=i18n.t("killswitch.stopped_detail", self.language),
            announce_text=i18n.t("killswitch.announce", self.language),
        )
        self.log.write(f"kill switch: stopped ({report.get('reason', 'unknown')})")
        self._set_voice_state("idle")

    def _clear_stopped(self) -> None:
        self._stopped_timer.stop()
        was = self._stopped
        self._stopped = False
        self.toast.hide_message()
        if was and self._voice_state == "idle":
            self._set_voice_state("idle")

    def _build_history(self) -> QWidget:
        from .ui.chat_history import HistoryPanel

        panel = HistoryPanel(self.conversation_store(), language=self.language)
        panel.fill_page()
        panel.opened.connect(self._open_from_history)
        panel.new_requested.connect(self._start_new_chat)
        panel.deleted.connect(self._on_conversation_deleted)
        self.history_page = panel
        return panel

    def _refresh_history(self) -> None:
        self.history_page.reload()

    def _open_from_history(self, cid: int) -> None:
        self._open_conversation(cid)
        self.show_panel("hud")

    def _start_new_chat(self) -> None:
        if self._chat_busy:
            return
        self._new_conversation()
        self.show_panel("hud")

    def _add_chat_header_buttons(self, dock) -> None:
        """"History" and "New chat" at the top of the chat."""
        expanded = getattr(dock, "expanded", None)
        body = expanded.layout() if expanded is not None else None
        header = body.itemAt(0).layout() if body is not None else None
        if header is None:
            return
        at = header.indexOf(dock.pin_button)
        self.chat_history_button = QPushButton(i18n.t("nav.history", self.language))
        self.chat_history_button.clicked.connect(lambda *_: self.show_panel("history"))
        self.new_chat_button = QPushButton(i18n.t("chat.new", self.language))
        self.new_chat_button.clicked.connect(lambda *_: self._start_new_chat())
        for offset, button in enumerate((self.chat_history_button, self.new_chat_button)):
            button.setObjectName("chatDockPin")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFixedHeight(22)
            header.insertWidget(at + offset, button)

    def _build_dashboard(self) -> QWidget:
        from .ui.hud_command import build_dashboard_page

        return build_dashboard_page(self)

    def quick_action(self, kind: str) -> None:
        """New reminder / Add event from the everyday pages (same dialog as the dashboard)."""
        self.panels["hud-dashboard"]._run_quick_action(kind)

    def _apply_tab_order(self) -> None:
        """Keyboard order: the pages, then Advanced, then header and content."""
        chain = [self.nav_buttons[key] for key in PRIMARY_NAV if key in self.nav_buttons]
        chain += [self.advanced_toggle, self.more_button]
        chain += [self.nav_buttons[key] for key in MORE_NAV if key in self.nav_buttons]
        chain += [self.rail_toggle, self.search, self.status_pill]
        for first, second in zip(chain, chain[1:]):
            QWidget.setTabOrder(first, second)

    def _focus_message_box(self) -> None:
        field = getattr(self.chat_dock, "input", None)
        if field is not None:
            field.setFocus()

    def _build_things(self) -> QWidget:
        return build_things_page(self)

    def _refresh_things(self) -> None:
        refresh = getattr(self, f"_refresh_{self.things.current_key()}", None)
        if callable(refresh):
            refresh()

    def show_panel(self, key: str) -> None:
        key = {"config": "settings", "overview": "command", "reminders": "tasks"}.get(key, key)
        if key == "calendar" and not self._advanced:
            key = "hud-calendar"
        tab = key if key in THINGS_TABS else None
        if tab is not None:
            key = "things"
        if key not in self.panels:
            key = "command"
        if tab is not None:
            self.things.select(tab)
        self.stack.setCurrentWidget(self.panels[key])
        if key == "hud":
            self._focus_message_box()
        if key in MORE_NAV and self._advanced and hasattr(self, "more_button") and not self.more_button.isChecked():
            self.more_button.setChecked(True)
        self.title_label.setText(i18n.t(f"nav.{key}", self.language))
        self.subtitle_label.setText(self._panel_subtitle(key))
        for name, button in self.nav_buttons.items():
            active = name == key
            button.setChecked(active)
            tokens = self._theme_tokens()
            button.setIcon(
                make_icon(
                    name,
                    tokens["accent"] if active else tokens["text_faint"],
                    RAIL_ICON_SIZE,
                )
            )
            self.nav_bars[name].setVisible(active)
            row = getattr(self, "_nav_rows", {}).get(name)
            if row is not None:
                row.setProperty("active", active)
                repolish(row)
            glow = getattr(self, "_nav_glow", {}).get(name)
            if glow is not None:
                glow.setEnabled(active)
        self.refresh_current_panel()
        self._a11y_unnamed = a11y.apply_names(self, self.language)

    def _build_panel(self, key: str) -> QWidget:
        builders: dict[str, Callable[[], QWidget]] = {
            "hud": self._build_hud,
            "command": self._build_command,
            "core": self._build_core,
            "chat": self._build_chat,
            "agent": self._build_agent,
            "integrations": self._build_integrations,
            "teams": self._build_teams,
            "team": self._build_team,
            "things": self._build_things,
            "memory": self._build_memory,
            "media": self._build_media,
            "browser": self._build_browser,
            "history": self._build_history,
            "hud-dashboard": self._build_dashboard,
            "settings": self._build_settings,
        }
        # Sibling HUD lanes add their pages by being importable (row 2483), in
        # the registry's nav order; the frozen tuple is what NAV_SECTIONS was
        # built from, so the stack and the rail can never disagree (row 2496).
        for extension in _HUD_EXTENSIONS:
            builders[extension.key] = functools.partial(extension.builder, self)
        return builders[key]()

    def refresh_current_panel(self) -> None:
        key = self._current_key()
        refresh = getattr(self, f"_refresh_{key}", None)
        if callable(refresh):
            refresh()
            return
        # Sibling HUD pages: one public ``refresh()`` on the page is the whole
        # contract, so a lane needs no snake_case method guess in this file.
        page = self.panels.get(key)
        page_refresh = getattr(page, "refresh", None)
        if callable(page_refresh):
            page_refresh()

    def _current_key(self) -> str:
        current = self.stack.currentWidget() if hasattr(self, "stack") else None
        for key, widget in self.panels.items():
            if widget is current:
                return key
        return "overview"

    # -- background work --------------------------------------------------

    def _run_bg(self, work: Callable[[], object], done=None, label: str = "task", always=None):
        worker = FunctionWorker(work, label=label, parent=self)
        self._threads.add(worker)
        self._last_worker = worker
        if done is not None:
            worker.succeeded.connect(lambda result, fn=done: fn(result))
        worker.failed.connect(
            lambda message, where=label, w=worker: self._on_task_error(
                where, message, getattr(w, "traceback", "")
            )
        )
        if always is not None:  # success or failure; connected before start so it is never missed
            worker.finished.connect(lambda fn=always: fn())
        worker.finished.connect(lambda w=worker: self._reap(w))
        worker.start()
        return worker

    def _reap(self, worker: FunctionWorker) -> None:
        self._threads.discard(worker)
        worker.deleteLater()

    def _on_task_error(self, where: str, message: str, detail: str = "") -> None:
        self._turn_timer.stop()
        if where == "haru-start":
            self._wake_paused = False
        self.log.write(f"error in {where}: {message}")
        if detail:
            # The full traceback, so the next failure is diagnosable from app.log.
            self.log.write(f"traceback ({where}):\n{detail.rstrip()}")
            self._append_voice_log(f"{where} error (details in app.log)")
        not_caught = any(
            marker in message
            for marker in (
                "transcript too short",
                "empty transcript",
                "VAD found no speech",
                "EchoDetected",  # it heard its own reply: drop silently
                "StopRequested",  # a spoken "stop": nothing to say, nothing to show (Lane W1)
                "TurnCancelled",  # Stop / Esc cancelled the turn
            )
        )
        if where in ("mic", "voice", "tts", "chat"):
            self._last_turn_failed = not_caught is False
            self._sync_orb()
        if where == "chat":
            self._chat_timer.stop()
            self._chat_busy = False
            self.send_button.setEnabled(True)
            self.chat_status.clear()
            self._show_problem(message, where)
        if where in ("mic", "voice", "tts"):
            self._set_mic_idle()
            if not_caught:
                # Nothing usable: log it, keep the chat bubble out of it, and
                # let the state machine return to idle/listening. A hands-free
                # turn re-arms itself, so a bubble per turn was spam.
                self._note_no_catch(where, message)
                return
            self.chat_status.clear()
            self._set_status("")
            self._show_problem(message, where)
        if where == "afplay":
            self._set_voice_state("idle")
            self.chat_status.clear()
            self._show_problem(message, where)
        if where == "wake test":
            self._set_wake_result(message, ok=False)
        if where in ("test llm", "test imap", "test calendar"):
            self._set_settings_status(f"test failed: {message}", ok=False)

    def _note_no_catch(self, where: str, message: str) -> None:
        """Log a turn with nothing usable and keep the chat clean.

        Silence is not a mis-hear: an automated (hands-free) turn must never
        append the bubble, and a mic tap that captured no audio at all has
        nothing to mis-hear either. A short but real transcript (PTT) gets one
        bubble, at most once per cooldown.
        """
        self.chat_status.clear()
        if not self._turn_user_initiated:
            self.log.write(
                f"voice: no usable transcript ({message}); automated turn, no bubble"
            )
            self._append_voice_log(
                f"voice: nothing usable ({message}); listening again, no bubble"
            )
        elif any(marker in message for marker in NOT_CAUGHT_SILENCE_MARKERS):
            # The tap captured no speech at all - there is no mis-hear to report.
            self.log.write(f"voice: mic tap captured nothing ({message}); no bubble")
            self._append_voice_log(
                f"voice: mic tap captured nothing ({message}); no bubble"
            )
        else:
            # 'transcript too short': something was heard, so one bubble is
            # fair - but never a stream of them.
            now = time.monotonic()
            if now - self._last_not_caught_bubble_at < NOT_CAUGHT_BUBBLE_COOLDOWN_S:
                self.log.write("voice: short transcript ignored (bubble cooldown active)")
                self._append_voice_log(
                    "voice: transcript too short - bubble suppressed (cooldown)"
                )
            else:
                self._last_not_caught_bubble_at = now
                text = i18n.t("voice.not_caught", self.language)
                self.chat_status.setText(text)
                self._append_chat("system", text)
                self._append_voice_log("voice: short transcript, one bubble shown")
        # Quiet status line; the raw message stays in app.log/voice.log.
        self._set_status(f"{where}: nothing usable, listening again")
        # Hands-free re-arms from idle; a plain PTT turn falls back to idle.
        self._voice_turn_finished()

    def _on_bridge_error(self, where: str, message: str) -> None:
        self.log.write(f"error in {where}: {message}")
        self._set_status("")
        self._show_problem(message, where)

    # -- one plain notice per failure (UX 3 and 12) ------------------------------

    def _show_problem(self, raw: str, where: str = "", *, kind: str = "", text: str = "") -> None:
        """One notice with one button. ``raw`` only picks the wording; app.log has it."""
        kind = kind or classify(raw, where)
        if kind == "mic":  # a known reason beats the general "can't hear"
            kind = MIC_KINDS.get(self._mic_permission, kind)
        key = f"problem.{kind}"
        if kind == "model" and self._active_profile() == "splash":
            key = "problem.model_splash"
        body = i18n.t(key, self.language)
        if kind == "mic_silent":
            body = body.format(name=mic.resolved_label(self._input_device))
        self._problem = (kind, text or body)
        notice = getattr(self, "notice", None)
        if notice is not None:
            notice.show_problem(
                kind, self._problem[1], self.language,
                button="problem.try_again" if text else "",
            )
        self._refresh_status_pill()

    def _clear_problem(self) -> None:
        """The failure is over (success, dismissed or acted on): forget it everywhere."""
        self._problem = None
        self._last_turn_failed = False
        dock_clear = self._dock_hook("clear_failed")
        if dock_clear is not None:
            dock_clear()
        self._sync_orb()
        notice = getattr(self, "notice", None)
        if notice is not None:
            notice.hide()
        self._refresh_status_pill()

    def _active_profile(self) -> str:
        try:
            return str(get_path(self.store.merged(), "llm.active_profile") or "splash")
        except Exception:  # noqa: BLE001 - wording only
            return ""

    def _on_notice_action(self, kind: str) -> None:
        self._clear_problem()
        if kind == "mic_denied":
            self._open_mic_privacy()
            return
        if kind in ("mic", "mic_silent", "no_mic", "key"):
            self.show_panel("settings")
            return
        if self._last_user_text and not self._chat_busy:
            if self.history and self.history[-1].get("role") == "user":
                self.history.pop()  # the failed turn is sent again, not twice
            self._send_text(self._last_user_text)

    def _on_status_pill(self, on: bool) -> None:
        """Show the three facts and, when something is wrong, what to do about it."""
        self.status_panel.setVisible(bool(on))
        if not on:
            return
        if self._problem:
            self._show_problem("", kind=self._problem[0], text="")
        elif self._mic_permission in MIC_KINDS or self._check_ok.get("mic") is False:
            self._show_problem("", kind="mic")
        elif self._check_ok.get("llm") is False:
            self._show_problem("", kind="model")

    def _set_status(self, message: str) -> None:
        self.status_label.setText(message)

    def _append_voice_log(self, message: str) -> None:
        if self.voice_log_path is None:
            return
        try:
            with self.voice_log_path.open("a", encoding="utf-8") as handle:
                stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                handle.write(f"[{stamp}] {message}\n")
        except OSError:
            pass

    def _write_voice_log(self, message: str) -> None:
        self._set_status(message)
        self._append_voice_log(message)

    def _pipeline_log(self, message: str) -> None:
        """Pipeline stage timings: app.log for diagnosis, voice.log for the user."""
        self.log.write(message)
        self._append_voice_log(message)

    def _log_exception(self, where: str, detail: str) -> None:
        """Full traceback into app.log for anything a Qt virtual swallowed."""
        try:
            self.log.write(f"{where}:\n{detail.rstrip()}")
            last = detail.strip().splitlines()[-1] if detail.strip() else ""
            self._write_voice_log(f"{where}: {last.split(':', 1)[0]}")
        except BaseException:  # noqa: BLE001 - logging must never raise
            pass

    # -- banners ----------------------------------------------------------

    def show_banner(self, text: str, bad: bool = False) -> None:
        self.banner.setText(text)
        self.banner.setProperty("bad", "true" if bad else "false")
        repolish(self.banner)
        self.banner.setVisible(True)

    def hide_banner(self) -> None:
        self.banner.setVisible(False)

    # -- shared card/chip builders ---------------------------------------

    def _panel_card(self, caption: str) -> tuple[QWidget, QVBoxLayout]:
        """A beveled HUD card with a section header and an empty body layout."""
        card = HudPanel()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 12, 16, 14)
        layout.setSpacing(6)
        layout.addWidget(HudHeader(caption))
        return card, layout

    def _card(self, caption: str) -> tuple[QFrame, QLabel, QLabel]:
        card = QFrame()
        card.setObjectName("card")
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        card.setMinimumHeight(104)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(4)
        cap = QLabel(caption.upper())
        cap.setObjectName("cardCaption")
        value = QLabel("…")
        value.setObjectName("cardValue")
        value.setWordWrap(True)
        detail = QLabel("")
        detail.setObjectName("cardDetail")
        detail.setWordWrap(True)
        layout.addWidget(cap)
        layout.addWidget(value)
        layout.addWidget(detail)
        layout.addStretch(1)
        return card, value, detail

    def _chip(self, caption: str, value: str = "…") -> tuple[QFrame, QLabel]:
        chip = QFrame()
        chip.setObjectName("chip")
        layout = QVBoxLayout(chip)
        layout.setContentsMargins(14, 9, 14, 9)
        layout.setSpacing(1)
        cap = QLabel(caption.upper())
        cap.setObjectName("chipCaption")
        val = QLabel(value)
        val.setObjectName("chipValue")
        layout.addWidget(cap)
        layout.addWidget(val)
        return chip, val

    def _stat_strip(self, items: list[tuple[str, str]]) -> tuple[QWidget, dict[str, QLabel]]:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        labels: dict[str, QLabel] = {}
        for caption, value in items:
            chip, label = self._chip(caption, value)
            row.addWidget(chip)
            labels[caption] = label
        row.addStretch(1)
        return holder, labels

    def _readout(self) -> QTextEdit:
        text = QTextEdit()
        text.setObjectName("readout")
        text.setReadOnly(True)
        text.setFont(mono_font(11))
        text.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        text.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        return text

    def _readonly_panel(self, key: str, stats: list[tuple[str, str]]) -> tuple[QWidget, dict[str, QLabel], QTextEdit]:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        strip, labels = self._stat_strip(stats)
        layout.addWidget(strip)
        text = self._readout()
        layout.addWidget(text, 1)
        panel.readout = text  # type: ignore[attr-defined]
        return panel, labels, text

    # -- command center ----------------------------------------------------

    def _build_command(self) -> QWidget:
        return build_command_page(self)

    def _build_hud(self) -> QWidget:
        return build_page(self)

    # -- chat dock (row 2498) ----------------------------------------------

    def _chat_dock_pinned(self) -> bool:
        """`app.chat_dock_pinned` (default true): a broken config keeps it pinned."""
        try:
            return bool(get_path(self.store.merged(), CHAT_DOCK_PIN_KEY, True))
        except Exception:  # noqa: BLE001 - a preference must never block launch
            return True

    def _persist_chat_dock_pinned(self, pinned: bool) -> None:
        """Save the dock's pin state (the dock calls this when pin is toggled)."""
        try:
            result = self.store.save({CHAT_DOCK_PIN_KEY: bool(pinned)})
        except Exception as exc:  # noqa: BLE001 - shown in the log, never fatal
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if not result.get("ok"):
            self.log.write(f"chat dock: pin not saved: {result.get('error')}")
        else:
            self.log.write(f"chat dock: pinned={bool(pinned)}")

    @staticmethod
    def _call_dock_factory(factory, *, window, send, pinned, on_pin):
        """Call a ChatDock factory with only the names it declares.

        The lane is optional, so the seam accepts the documented names
        (``window``/``send``/``pinned``/``on_pin``) and the common aliases
        (``parent``, ``on_send``/``sender``, ``pin_changed``). A factory that
        takes ``**kwargs`` gets the documented names.
        """
        try:
            params = inspect.signature(factory).parameters
        except (TypeError, ValueError):  # builtins, C++ classes: ask positionally
            params = {}
        names = set(params)
        accepts_any = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in params.values()
        )

        def alias(*choices: str) -> str | None:
            if accepts_any:
                return choices[0]
            return next((name for name in choices if name in names), None)

        kwargs: dict[str, object] = {}
        host = alias("window", "host", "parent")
        if host:
            kwargs[host] = window
        send_name = alias("send", "on_send", "sender", "send_text")
        if send_name:
            kwargs[send_name] = send
        if accepts_any or "pinned" in names:
            kwargs["pinned"] = pinned
        pin_name = alias("on_pin", "pin_changed")
        if pin_name:
            kwargs[pin_name] = on_pin
        if host or accepts_any:
            return factory(**kwargs)  # type: ignore[misc]
        return factory(window, **kwargs)  # type: ignore[misc]

    def _build_chat_dock(self) -> QWidget | None:
        """Build ``jarvis.ui.chat_dock`` when that lane is merged, else None."""
        try:
            chat_dock = importlib.import_module(f"{__package__}.ui.chat_dock")
        except Exception:  # noqa: BLE001 - the lane is not merged yet: skip it
            return None
        factory = getattr(chat_dock, "build_dock", None)
        if not callable(factory):
            factory = getattr(chat_dock, "ChatDock", None)
        if not callable(factory):
            self.log.write("chat dock: module has no build_dock/ChatDock")
            return None
        pinned = self._chat_dock_pinned()
        try:
            dock = self._call_dock_factory(
                factory,
                window=self,
                send=self._send_text,
                pinned=pinned,
                on_pin=self._persist_chat_dock_pinned,
            )
        except Exception:  # noqa: BLE001 - one broken lane must not kill the window
            self.log.write(
                "chat dock: could not build the lane:\n" + traceback.format_exc()
            )
            return None
        if not isinstance(dock, QWidget):
            self.log.write(f"chat dock: factory returned {type(dock).__name__}, not a widget")
            return None
        dock.setObjectName(dock.objectName() or "chatDock")
        set_pinned = getattr(dock, "set_pinned", None)
        if callable(set_pinned):
            try:
                set_pinned(pinned)
            except Exception:  # noqa: BLE001 - the config value is still honoured
                self.log.write("chat dock: set_pinned failed:\n" + traceback.format_exc())
        # Enforce the window's contract after the dock applied its own layout.
        dock.setMinimumWidth(CHAT_DOCK_MIN_WIDTH)
        set_agent_name = getattr(dock, "set_agent_name", None)
        if callable(set_agent_name):
            try:
                set_agent_name(
                    str(get_path(self.store.merged(), "app.name", "AI assistant"))
                )
            except Exception:  # noqa: BLE001 - naming must never block the dock
                self.log.write("chat dock: set_agent_name failed:\n" + traceback.format_exc())
        # Row 2509: the dock's mic is the window's existing talk/stop path.
        controller = getattr(dock, "set_voice_controller", None)
        if callable(controller):
            try:
                controller(start=self._on_voice_click, stop=self._stop_voice)
            except Exception:  # noqa: BLE001 - an older lane still mounts
                self.log.write(
                    "chat dock: set_voice_controller failed:\n" + traceback.format_exc()
                )
        self.chat_dock = dock
        return dock

    # -- voice <-> chat dock (row 2509) ------------------------------------

    def _dock_hook(self, name: str):
        """The dock's callable ``name``, or None when this lane lacks it.

        The dock is optional and may be an older build, so every hook is
        looked up defensively and a missing one is skipped without noise.
        """
        dock = getattr(self, "chat_dock", None)
        if dock is None:
            return None
        hook = getattr(dock, name, None)
        return hook if callable(hook) else None

    def _forward_voice_state(self, state: str) -> None:
        """Tell the dock the pipeline moved to a new voice state."""
        hook = self._dock_hook("set_voice_state")
        if hook is None:
            return
        try:
            hook(state)
        except Exception:  # noqa: BLE001 - the dock must never stop a voice turn
            self.log.write("chat dock: set_voice_state failed:\n" + traceback.format_exc())

    def _forward_voice_turn(self, who: str, text: str) -> None:
        """Append one spoken turn to the dock, tagged ``voice``."""
        hook = self._dock_hook("append")
        if hook is None:
            return
        try:
            hook(text, who, source="voice")
        except Exception:  # noqa: BLE001 - a missing bubble is not a lost turn
            self.log.write("chat dock: append(voice) failed:\n" + traceback.format_exc())

    def _forward_voice_level(self, peak: float, db: float = -120.0) -> None:
        """Feed the live microphone level to the dock's wave, when it exists."""
        hook = self._dock_hook("set_voice_level")
        if hook is None:
            return
        try:
            hook(peak, db)
        except Exception:  # noqa: BLE001 - a level tick must never break capture
            self.log.write("chat dock: set_voice_level failed:\n" + traceback.format_exc())

    def _mount_chat_dock(self, page: QWidget) -> QWidget:
        """Put the dock to the right of ``page`` in a horizontal splitter.

        Without the ChatDock lane this is the identity: the HUD page mounts
        alone, so a branch where the dock is not merged still starts.
        """
        dock = self._build_chat_dock()
        if dock is None:
            return page
        splitter = HudSplitter(CHAT_DOCK_WIDTH)
        splitter.setObjectName("hudSplit")
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(1)
        splitter.addWidget(page)
        splitter.addWidget(dock)
        # The HUD layout's minimumSizeHint is wider than (window - 340); let it
        # shrink under the splitter so the dock keeps its default width. The
        # page reflows at runtime, and the dock's own 280 px floor still holds.
        page_policy = page.sizePolicy()
        page.setSizePolicy(QSizePolicy.Policy.Ignored, page_policy.verticalPolicy())
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        self.hud_splitter = splitter
        self._add_chat_header_buttons(dock)
        return splitter

    def _refresh_hud(self) -> None:
        """Start one background refresh of the Command Center (row 2483)."""
        page = getattr(self, "hud_page", None)
        if page is not None:
            page.refresh()

    def _hud_extension_pages(self) -> list[QWidget]:
        """The sibling HUD pages that exist right now (row 2496)."""
        panels = getattr(self, "panels", {})
        return [
            panels[extension.key]
            for extension in _HUD_EXTENSIONS
            if extension.key in panels
        ]

    # -- Cmd+K palette (row 2496) ------------------------------------------

    def _attach_palette(self) -> None:
        """Install the Cmd+K palette on this window (actions rebuilt per open)."""
        search_shortcut = getattr(self, "_search_shortcut", None)
        if search_shortcut is not None:
            # Two Ctrl+K shortcuts on one window make Qt treat the key as
            # ambiguous and neither fires. The palette owns Cmd+K now; the
            # search box is still one Tab away and the palette searches pages.
            search_shortcut.setEnabled(False)
        try:
            self._palette_controller = palette_mod.attach(self, self.palette_actions)
        except Exception:  # noqa: BLE001 - a missing shortcut beats a dead window
            self._palette_controller = None
            self.log.write("palette: could not install Ctrl+K:\n" + traceback.format_exc())

    @property
    def palette_controller(self):
        """The live PaletteController, or None when it could not be installed."""
        return getattr(self, "_palette_controller", None)

    def palette_actions(self) -> list[palette_mod.Action]:
        """The Cmd+K catalogue: pages, memory ask, team status, task, settings.

        Built fresh on every open, so labels follow the language and the page
        list follows the registry. Never raises: the palette is a convenience,
        never a reason the shortcut stops working.
        """
        try:
            return self._build_palette_actions()
        except Exception:  # noqa: BLE001 - one broken row must not close the door
            self.log.write("palette: building actions failed:\n" + traceback.format_exc())
            return [self._palette_settings_action()]

    def _palette_text(self, key: str, fallback: str) -> str:
        """A translated label, or ``fallback`` when the catalog lacks the key."""
        try:
            text = i18n.t(key, self.language)
        except Exception:  # noqa: BLE001 - a broken catalog is English
            return fallback
        return fallback if not text or text == key else text

    def _palette_subtitle(self, key: str) -> str:
        return self._palette_text(f"panel.{key}", "")

    def _palette_action(
        self, action_id: str, label: str, run, hint: str, section: str, keywords
    ) -> palette_mod.Action:
        return palette_mod.Action(
            id=action_id, label=label, run=run, hint=hint, section=section, keywords=keywords
        )

    def _build_palette_actions(self) -> list[palette_mod.Action]:
        pages_section = self._palette_text("palette.section.pages", "Pages")
        actions_section = self._palette_text("palette.section.actions", "Actions")
        actions: list[palette_mod.Action] = []
        # Every HUD page, in nav order. The run is guarded: a sibling page that
        # is not merged yet is listed but opens nothing, never an error.
        for key in HUD_PAGE_KEYS:
            subtitle = self._palette_subtitle(key)
            if key not in getattr(self, "panels", {}):
                # A lane that is not merged yet: still listed (the list is the
                # nav contract), but the row says why picking it does nothing.
                subtitle = self._palette_text(
                    "palette.not_installed", "Not installed in this build"
                )
            actions.append(
                self._palette_action(
                    f"page:{key}",
                    self._palette_text(f"nav.{key}", key),
                    functools.partial(self._palette_show, key),
                    subtitle,
                    pages_section,
                    ("go", "open", "page", key),
                )
            )
        query = self._memory_ask_query()
        ask_label = self._palette_text("palette.ask_memory", "Ask memory")
        if query:
            ask_label = f"{ask_label}: {query}"
        actions.append(
            self._palette_action(
                "memory.ask",
                ask_label,
                self._palette_ask_memory,
                self._palette_text(
                    "palette.ask_memory.hint", "Open the memory console and ask it a question"
                ),
                actions_section,
                ("memory", "ask", "recall", "search"),
            )
        )
        actions.append(
            self._palette_action(
                "team.status",
                self._palette_text("palette.team_status", "Team status"),
                lambda: self._palette_show_first("hud-projects", "teams"),
                self._palette_text("palette.team_status.hint", "Open Projects & Team"),
                actions_section,
                ("team", "projects", "roster", "agents", "status"),
            )
        )
        actions.append(
            self._palette_action(
                "tasks.add",
                self._palette_text("palette.add_task", "Add task"),
                self._palette_add_task,
                self._palette_text("palette.add_task.hint", "Open the workspace"),
                actions_section,
                ("task", "todo", "add", "new", "workspace"),
            )
        )
        actions.append(self._palette_settings_action())
        return actions

    def _palette_settings_action(self) -> palette_mod.Action:
        return self._palette_action(
            "settings.open",
            self._palette_text("palette.open_settings", "Open settings"),
            functools.partial(self._palette_show, "settings"),
            self._palette_subtitle("settings"),
            self._palette_text("palette.section.actions", "Actions"),
            ("settings", "preferences", "prefs", "config"),
        )

    def _palette_show(self, key: str) -> bool:
        """Open ``key`` when that page exists (sibling lanes are optional)."""
        if key not in self.panels:
            return False
        self.show_panel(key)
        return True

    def _palette_show_first(self, *keys: str) -> bool:
        for key in keys:
            if self._palette_show(key):
                return True
        return False

    def _memory_ask_query(self) -> str:
        """The question the Ask-memory action should carry (may be empty)."""
        panels = getattr(self, "panels", {})
        boxes = (
            getattr(panels.get("hud-memory"), "ask_input", None),
            getattr(self, "memory_query", None),
        )
        for box in boxes:
            if box is not None and hasattr(box, "text"):
                text = str(box.text()).strip()
                if text:
                    return text
        # A voice turn may park a question here for the palette to pick up.
        return str(getattr(self, "memory_ask_query", "") or "").strip()

    def _palette_ask_memory(self) -> bool:
        """Open the memory console (HUD when present, legacy otherwise) and prefill."""
        query = self._memory_ask_query()
        page = self.panels.get("hud-memory")
        if page is not None:
            self.show_panel("hud-memory")
            box = getattr(page, "ask_input", None)
        elif self._palette_show("memory"):
            box = getattr(self, "memory_query", None)
        else:
            return False
        if box is not None:
            if query:
                box.setText(query)
            box.setFocus()
        return True

    def _palette_add_task(self) -> bool:
        """Open the workspace, falling back to the Things page's Tasks tab."""
        if self._palette_show("hud-workspace"):
            page = self.panels["hud-workspace"]
            for name in ("add_input", "task_input", "new_task", "add_box"):
                box = getattr(page, name, None)
                if box is not None and hasattr(box, "setFocus"):
                    box.setFocus()
                    break
            return True
        if "things" not in self.panels:
            return False
        self.show_panel("tasks")  # the Things page, on its Tasks tab
        panel = getattr(getattr(self, "things", None), "tasks_panel", None)
        box = getattr(panel, "add_box", None)
        if box is not None:
            box.setFocus()
        return True

    def _uninstall_palette(self) -> None:
        """Drop the shortcut and the card (close, or a rebuild in tests)."""
        controller = getattr(self, "_palette_controller", None)
        self._palette_controller = None
        if controller is None:
            return
        try:
            controller.uninstall()
        except RuntimeError:  # the C++ side is already gone
            pass

    def _recent_activity(self, limit: int = 4) -> list[str]:
        """Last few log lines, so the Command Center shows something real."""
        for path in (self.voice_log_path, getattr(self.log, "path", None)):
            if not path:
                continue
            try:
                if not Path(path).is_file():
                    continue
                lines = Path(path).read_text(errors="replace").splitlines()
            except OSError:
                continue
            tail = [line.strip() for line in lines[-limit:] if line.strip()]
            if tail:
                return [line[-96:] for line in tail]
        return []

    def _refresh_command(self) -> None:
        def work() -> dict:
            payload = self.data.overview()
            payload["system"] = system_snapshot()
            payload["activity"] = self._recent_activity()
            return payload

        def done(payload: dict) -> None:
            status = payload["status"]
            llm = status["llm"]
            self.core_state.setText("ONLINE")
            self.core_detail.setText(
                f"{llm['profile']} · {llm['model']}\n{llm['base_url']}"
            )
            wake = status.get("wake_word")
            self.core_voice.setText(
                ("wake word on · " if wake else "push-to-talk · ")
                + f"STT {status['stages']['stt']} · TTS {status['stages']['tts']}"
            )

            reminders = payload["reminders"]
            if reminders.get("error"):
                self.command_tasks.setText("All clear" if "not found" in reminders["error"] else "")
                self.command_tasks_detail.setText(
                    "No reminders yet" if "not found" in reminders["error"] else "I couldn't read your reminders."
                )
            else:
                pending = reminders.get("pending", 0)
                self.command_tasks.setText(f"{pending} pending" if pending else "All clear")
                self.command_tasks_detail.setText(
                    f"{reminders.get('total', 0)} total · {Path(reminders.get('db', '')).name}"
                )

            system = payload.get("system") or {}
            self.gauges.set_values(system.get("cpu", 0.0), system.get("mem", 0.0),
                                   system.get("disk", 0.0))

            memory = payload["memory"]
            if memory.get("error"):
                missing = "not found" in memory["error"]
                self.command_memory.setText(self._t("command.memory.none") if missing else "")
                self.command_memory_detail.setText("" if missing else "I couldn't read what I remember.")
            else:
                chunks = memory.get("chunks", 0)
                self.command_memory.setText(
                    self._t("command.memory.some", n=chunks) if chunks else self._t("command.memory.none")
                )
                self.command_memory_detail.setText("")

            self.command_llm.setText(llm["profile"])
            self.command_llm_detail.setText(f"{llm['model']}\n{llm['base_url']}")

            activity = payload.get("activity") or []
            self.command_activity.setText(
                "\n".join(activity) if activity else "no activity yet"
            )
            self._set_status("ready")
            self._command_columns = 0  # force a reflow on the next resize
            self._reflow_cards()

        self._run_bg(work, done, label="command")

    def _set_value(self, key: str, value: str, detail: str) -> None:
        widgets = getattr(self, "overview_values", {})
        if key in widgets:
            widgets[key].setText(value)
            widgets[key + "_detail"].setText(detail)

    # -- AI core -----------------------------------------------------------

    def _build_core(self) -> QWidget:
        return build_core_page(self)

    def _refresh_core(self) -> None:
        def work() -> dict:
            status = self.data.status()
            merged = self.store.merged()
            return {"status": status, "merged": merged}

        def done(payload: dict) -> None:
            status = payload["status"]
            merged = payload["merged"]
            llm = status["llm"]
            active = str(get_path(merged, "llm.active_profile") or "")
            profile = dict(get_path(merged, f"llm.profiles.{active}") or {})
            self.core_stats["Profile"].setText(llm["profile"])
            self.core_stats["Model"].setText(Path(str(llm["model"])).name[:28] or "—")
            self.core_stats["Timeout"].setText(f"{get_path(merged, 'llm.timeout_s', '—')}s")
            self.core_stats["Wake word"].setText("on" if status.get("wake_word") else "off")
            lines = [
                f"profile: {llm['profile']}  (stage {profile.get('stage', '?')})",
                f"model:   {llm['model']}",
                f"base:    {llm['base_url']}",
                "",
                f"system prompt: {str(merged.get('llm', {}).get('system_prompt', '')).strip()}",
                "",
                f"stages: wake={status['stages']['wake']} vad={status['stages']['vad']} "
                f"stt={status['stages']['stt']} tts={status['stages']['tts']}",
                "",
                f"features: " + "  ".join(
                    f"{name}={'on' if flag else 'off'}"
                    for name, flag in (status.get("features") or {}).items()
                ),
                "",
                f"config:   {status['config']}",
                f"override: {self.store.user_path}",
                f"replies:  {reply_path()}",
                "",
                f"profiles: {', '.join(llm.get('profiles') or [])}",
            ]
            self.core_readout.setPlainText("\n".join(lines))

        self._run_bg(work, done, label="core")

    # -- approvals ---------------------------------------------------------

    def _build_approvals(self) -> QWidget:
        return build_approvals_page(self)

    def _refresh_approvals(self) -> None:
        self._set_status("ready")

    def _update_meter(self) -> None:
        if not self._running:
            return
        wake_active = bool(self._wake_thread and self._wake_thread.is_alive())
        if (
            self._mic_enabled
            and not wake_active
            and not self._mic_recording
            and self._mic_ready
            and self._current_key() in ("command", "settings")
            and not self.meter.running
            and not self.meter.error
        ):
            self.meter.start()
            self._meter_for_settings = self._current_key() == "settings"
        elif (getattr(self, "_meter_for_settings", False)
                and self._current_key() not in ("command", "settings")):
            self.meter.stop()  # the mic is not left open after leaving Settings
            self._meter_for_settings = False

        if self._mic_permission in MIC_KINDS and self._mic_heard():
            self._mic_recovered()

        silent = mic.silent_device() if wake_active else None
        if silent != self._silent_shown:
            self._silent_shown = silent
            if silent:
                if self._mic_permission not in MIC_KINDS:  # else the notice already says it
                    self._warn_mic("mic.warn_silent", name=silent)
            elif wake_active:
                self._clear_silent_warning()

        if self.recorder.running:
            peak = max(0.0, min(1.0, self.recorder.peak))
            db = 20.0 * math.log10(peak) if peak > 1e-6 else -120.0
            window = f" · recording {self.recorder.elapsed_s():.1f}s"
        elif wake_active:
            peak = max(0.0, min(1.0, self._last_capture_peak))
            db = 20.0 * math.log10(peak) if peak > 1e-6 else -120.0
            window = " (wake window)"
        else:
            peak, db = self.meter.level()
            window = ""

        state = "no signal" if peak <= mic.DEAD_STREAM_EPS else (
            "quiet room" if peak < mic.QUIET_PEAK else "hearing you"
        )
        self.level_bar.set_level(peak, db, state)
        mic_bar = getattr(self, "mic_level", None)
        if mic_bar is not None:
            try:
                mic_bar.setValue(int(min(1.0, peak / METER_FULL_SCALE) * 100))
            except RuntimeError:  # the Settings rows were just rebuilt
                pass
        if self.meter.error and not self.recorder.running:
            self.meter_label.setText("mic unavailable")
        elif not self._mic_ready and not self.recorder.running:
            self.meter_label.setText("checking microphone…")
        else:
            self.meter_label.setText(f"peak {peak:.4f} · {db:6.1f} dB · {state}{window}")

        if self._voice_state == "listening" and hasattr(self, "talk_label"):
            elapsed = self.recorder.elapsed_s()
            self.talk_label.setText(
                f"{i18n.t('voice.listening', self.language)} {elapsed:.1f}s"
            )

    def _set_input_label(self, text: str, warn: bool = False) -> None:
        self.input_label.setText(text)
        self.input_label.setObjectName("statusBad" if warn else "mono")
        repolish(self.input_label)
        if hasattr(self, "voice_device"):
            self.voice_device.setText(text.replace("Input: ", ""))

    def _set_check(self, key: str, ok: bool | None, value: str, reason: str) -> None:
        widgets = self.check_widgets.get(key)
        if widgets is None:
            return
        dot, value_label, reason_label = widgets
        if ok is None:
            name = "dotMuted"
        elif ok:
            name = "dotOk"
        else:
            name = "dotBad"
        self._check_ok[key] = ok
        self._refresh_status_pill()
        if key == "llm":
            self._llm_ok = ok
            self._sync_orb()
        dot.setObjectName(name)
        value_label.setText(value or "—")
        reason_label.setText(reason or "")
        chip = getattr(self, "check_chips", {}).get(key)
        if chip is not None:
            chip.setToolTip(f"{key.upper()}: {reason}" if reason else f"{key.upper()}: {value}")
            repolish(chip)

    def _refresh_status_pill(self) -> None:
        """Green 'Ready' / amber 'Needs attention' from the brain and microphone
        checks (the wake word is informational: off is a choice, not a fault)."""
        pill = getattr(self, "status_pill", None)
        if pill is None:
            return
        facts = [self._check_ok.get(k) for k in ("llm", "mic")]
        if (getattr(self, "_problem", None) or any(v is False for v in facts)
                or getattr(self, "_mic_permission", "") in MIC_KINDS):
            key, tone = "status.attention", "warn"
        elif any(v is None for v in facts):
            key, tone = "status.checking", "muted"
        else:
            key, tone = "status.ok", "ok"
        word = i18n.t(key, self.language)
        pill.setText("\u25cf  " + word)
        pill.setProperty("tone", tone)
        pill.setAccessibleName(f"Status: {word}")
        pill.setAccessibleDescription("Press to see the brain, microphone and wake word.")
        repolish(pill)

    def _run_selfcheck(self) -> None:
        """Three red/green chips so "not working" always has a visible cause."""
        for key in self.check_widgets:
            self._set_check(key, None, "checking…", "")

        def work() -> dict:
            report: dict = {}
            try:
                from . import settings as st

                merged = self.store.merged()
                profile = str(get_path(merged, "llm.active_profile") or "splash")
                prof = dict(get_path(merged, f"llm.profiles.{profile}") or {})
                base = prof.get("base_url", "")
                if prof.get("stage") == "ollama_native":
                    ok, message = st.test_ollama(base)
                else:
                    ok, message = st.test_llm(base)
                report["llm"] = {"ok": ok, "value": profile, "reason": message}
            except Exception as exc:  # noqa: BLE001 - a chip, never a crash
                report["llm"] = {"ok": False, "value": "unavailable",
                                 "reason": f"{type(exc).__name__}: {exc}"}

            info = dict(self.mic_info or {})
            peak = info.get("peak")
            measured = isinstance(peak, (int, float))
            alive = bool(measured and mic.stream_alive(peak))
            name = mic.describe_device(
                self._input_device, fallback=bool(info.get("fallback_only"))
            )
            if measured:
                level = mic.level_label(peak)
                words = {"dead": "dead stream", "quiet": "quiet room"}.get(level, "ok")
                reason = f"{name}, peak {float(peak):.4f}, {words}"
            else:
                reason = info.get("error") or "not measured"
            report["mic"] = {
                # A quiet room is a healthy mic: only an all-zero stream is bad.
                "ok": alive,
                "value": info.get("label") or name,
                "reason": reason,
            }

            if not self.enable_wake:
                report["wake"] = {"ok": None, "value": "off", "reason": "--no-wake"}
            else:
                try:
                    pipe = self._get_pipeline()
                    threshold = float(
                        get_path(self.store.merged(), "wake.wake_word.threshold", 0.4) or 0.4
                    )
                    report["wake"] = {
                        "ok": True,
                        "value": type(pipe.wake).__name__,
                        "reason": f"model loaded · threshold {threshold:.2f}",
                    }
                except Exception as exc:  # noqa: BLE001
                    report["wake"] = {"ok": False, "value": "not loaded",
                                      "reason": f"{type(exc).__name__}: {exc}"}
            return report

        def done(report: dict) -> None:
            for key, item in (report or {}).items():
                if key in self.check_widgets:
                    self._set_check(key, item.get("ok"), str(item.get("value") or ""),
                                    str(item.get("reason") or ""))
            self.log.write(
                "self-check: "
                + " | ".join(
                    f"{key}={'ok' if item.get('ok') else 'bad'} ({item.get('reason')})"
                    for key, item in (report or {}).items()
                )
            )

        self._run_bg(work, done, label="self-check")

    # -- chat -------------------------------------------------------------

    def _build_chat(self) -> QWidget:
        return build_chat_page(self)

    def _refresh_chat(self) -> None:
        if not self.composer.isHidden():
            self.chat_input.setFocus()

    def _show_composer(self, show: bool | None = None) -> None:
        """'Type instead' / 'Talk instead': reveal or hide the text box."""
        target = self.composer.isHidden() if show is None else bool(show)
        self.composer.setVisible(target)
        self.type_link.setText(
            i18n.t("voice.hide_typing" if target else "voice.type_instead", self.language)
        )
        if target:
            # Row 2597: with the dock open, typing must not jump to the center
            # chat page - the dock is the surface. Without a dock (legacy), the
            # composer only makes sense on the chat page.
            if getattr(self, "chat_dock", None) is None:
                self.show_panel("chat")
            self.chat_input.setFocus()
        self.log.write(f"voice: text box {'shown' if target else 'hidden'}")

    def _bubble(self, role: str, text: str, thinking: bool = False,
                trace: list | None = None, message_id: int | None = None,
                conversation_id: int | None = None,
                prompt: str = "") -> tuple[QWidget, QLabel]:
        frame = QFrame()
        frame.setMaximumWidth(680)
        names = {"user": "bubbleUser", "assistant": "bubbleAssistant"}
        frame.setObjectName("bubbleThinking" if thinking else names.get(role, "bubbleSystem"))
        frame.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)
        box = QVBoxLayout(frame)
        box.setContentsMargins(14, 10, 14, 9)
        box.setSpacing(4)
        body = QLabel(text)
        body.setObjectName("bubbleMeta" if thinking else "bubbleText")
        body.setWordWrap(True)
        body.setTextFormat(Qt.TextFormat.PlainText)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        # Wrapped QLabels shrink to the longest word inside a Maximum-policy
        # frame, so give the bubble a measured width (clamped to the max).
        metrics = body.fontMetrics()
        width = min(600, max(170, metrics.horizontalAdvance(text) + 10))
        body.setMinimumWidth(width)
        body.setMaximumWidth(width)
        box.addWidget(body)
        meta = QLabel(datetime.now().strftime("%H:%M"))  # who spoke is clear from the side
        meta.setAccessibleName(  # ...and is still read out to a screen reader
            f"{'You' if role == 'user' else self._t('bubble.assistant', name=self.name)}, {meta.text()}"
        )
        meta.setObjectName("bubbleMeta")
        meta.setAlignment(
            Qt.AlignmentFlag.AlignRight if role == "user" else Qt.AlignmentFlag.AlignLeft
        )
        box.addWidget(meta)
        if trace:
            # collapsed: "Used 2 tools"; P3-14 adds "Save as routine" only while routines are on
            box.addWidget(TraceCard(trace, language=self.language,
                                    on_save_routine=(self._save_routine_action
                                                     if getattr(self, "_routine_save_enabled", False) else None)))
        if role == "assistant" and not thinking and text.strip():
            bar = FeedbackBar(language=self.language)
            bar.binding = FeedbackBinding(
                bar, self.feedback_store, prompt=prompt, reply=text,
                conversation_id=conversation_id, message_id=message_id,
            )
            bar.binding.load()
            box.addWidget(bar)
            bar.reveal_on(frame)

        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        if role == "user":
            layout.addStretch(1)
            layout.addWidget(frame)
        else:
            layout.addWidget(frame)
            layout.addStretch(1)
        return row, body

    def _append_chat(self, role: str, text: str, trace: list | None = None,
                     persist: bool = True, *, message_id: int | None = None,
                     conversation_id: int | None = None) -> None:
        self._clear_thinking()
        if role == "assistant":
            # Never render reasoning/thinking, even if a client or proxy
            # slipped it into content; reasoning-only output gets no bubble.
            text = public_reply_text(text)
            if not text.strip():
                return
        if persist:  # save first: the thumbs under a reply are keyed by its saved id
            message_id = self._persist_message(role, text, trace)
            conversation_id = self._conversation_id
        prompt = self._last_user_text if role == "assistant" else ""
        if role == "user":
            self._last_user_text = text
        row, _body = self._bubble(role, text, trace=trace, message_id=message_id,
                                  conversation_id=conversation_id, prompt=prompt)
        self.transcript_layout.insertWidget(self.transcript_layout.count() - 1, row)
        self._scroll_to_end()

    # -- saved conversations (Lane C2 store) ------------------------------------

    def conversation_store(self):
        """The ConversationStore, opened once. `JARVIS_CONVERSATIONS_DB` overrides the path."""
        if self._conversations is None:
            from .conversations import DEFAULT_DB, ConversationStore

            self._conversations = ConversationStore(
                os.environ.get("JARVIS_CONVERSATIONS_DB")
                or get_path(self.store.merged(), "memory.conversations_db")
                or DEFAULT_DB
            )
        return self._conversations

    def feedback_store(self):
        """The FeedbackStore (thumbs), opened once. `JARVIS_FEEDBACK_DB` overrides the path; a test
        that isolates `JARVIS_CONVERSATIONS_DB` gets a sibling file, so nothing lands in ~/.jarvis."""
        if self._feedback is None:
            from .feedback import DEFAULT_DB, FeedbackStore

            path = os.environ.get("JARVIS_FEEDBACK_DB")
            if not path and os.environ.get("JARVIS_CONVERSATIONS_DB"):
                path = str(Path(os.environ["JARVIS_CONVERSATIONS_DB"]).expanduser().with_name("feedback.db"))
            self._feedback = FeedbackStore(path or DEFAULT_DB)
        return self._feedback

    def _persist_message(self, role: str, text: str, trace: list | None = None) -> int | None:
        """Save one message; returns its saved id (None when not saved)."""
        if role not in ("user", "assistant") or not str(text).strip():
            return None
        try:
            store = self.conversation_store()
            if self._conversation_id is None:
                self._conversation_id = store.create()
            message_id = store.append(self._conversation_id, role, text, trace=trace or None)
            panel = getattr(self, "history_panel", None)
            if panel is not None and panel.isVisible():
                panel.reload()
            return message_id
        except Exception as exc:  # noqa: BLE001 - history is a convenience, never blocks a chat
            self.log.write(f"history: could not save a message: {type(exc).__name__}: {exc}")
            return None

    def _clear_transcript(self, greeting: bool) -> None:
        layout = self.transcript_layout
        # The greeting label lives in the first row: rescue it before the row is deleted.
        self.chat_greeting.setParent(self.transcript_host)
        self.chat_greeting.setVisible(False)
        while layout.count() > 1:  # keep the trailing stretch
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._thinking_row = None
        if greeting:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(self.chat_greeting, 1)
            self.chat_greeting.setVisible(True)
            layout.insertWidget(0, row)

    def _new_conversation(self) -> None:
        self._conversation_id = None
        self._last_user_text = ""
        self.history.clear()
        self._clear_transcript(greeting=True)
        # Row 2515: the dock mirrors one conversation, so a new chat empties it.
        self._restore_dock([], "")
        self.history_panel.setVisible(False)
        self.history_button.setChecked(False)

    def _open_conversation(self, cid: int) -> None:
        try:
            convo = self.conversation_store().open(cid)
        except Exception as exc:  # noqa: BLE001
            self.chat_status.setText(f"could not open that conversation: {exc}")
            return
        if convo is None:
            return
        self._clear_transcript(greeting=False)
        self.history.clear()
        self._last_user_text = ""
        rendered: list[dict] = []
        for message in convo.messages:
            if message.role not in ("user", "assistant"):
                continue
            self._append_chat(message.role, message.text, trace=message.trace or None,
                              persist=False, message_id=message.id, conversation_id=cid)
            self.history.append({"role": message.role, "content": message.text})
            rendered.append({"who": message.role, "text": message.text, "source": "text"})
        self._conversation_id = cid
        # Row 2597: opening a conversation loads it into the dock (below) and
        # leaves the current page alone - the center chat page is no longer the
        # destination for a dock-era flow. The page stays routable by key.
        self._restore_dock(rendered, self._conversation_title(convo.title))
        self.history_panel.setVisible(False)
        self.history_button.setChecked(False)

    # -- resume the last conversation on startup (row 2515) ------------------

    @staticmethod
    def _conversation_title(title: str | None) -> str:
        """A title worth showing; the store's placeholder counts as none."""
        from .conversations import DEFAULT_TITLE

        text = " ".join(str(title or "").split())
        return "" if text in ("", DEFAULT_TITLE) else text

    def _restore_dock(self, turns: list[dict], title: str) -> None:
        """Replace the dock's bubbles with ``turns`` and mark the conversation.

        Row 2515: the dock mirrors exactly one conversation, so every path that
        changes the open conversation (resume, open, new, delete) goes through
        here. ``restore`` clears first; an older dock without it gets the same
        effect from clear + append. A dock failure is logged and never reaches
        the chat: the mirror is a convenience, not the source of truth.
        """
        restore = self._dock_hook("restore")
        if restore is not None:
            try:
                restore(turns)
            except Exception:  # noqa: BLE001 - the mirror must not break chat
                self.log.write("chat dock: restore failed:\n" + traceback.format_exc())
        else:
            clear = self._dock_hook("clear")
            append = self._dock_hook("append")
            try:
                if clear is not None:
                    clear()
                if append is not None:
                    for turn in turns:
                        append(turn["text"], turn["who"],
                               source=turn.get("source", "text"))
            except Exception:  # noqa: BLE001 - an older dock is still optional
                self.log.write("chat dock: mirror failed:\n" + traceback.format_exc())
        set_title = self._dock_hook("set_conversation_title")
        if set_title is not None:
            try:
                set_title(title)
            except Exception:  # noqa: BLE001 - a tooltip is never worth a crash
                self.log.write(
                    "chat dock: set_conversation_title failed:\n"
                    + traceback.format_exc()
                )

    def _resume_last_conversation(self) -> None:
        """Reopen the newest saved conversation so a restart keeps its context.

        Row 2515: before this, every launch began a blank chat even though
        conversations.db held the turns, so the agent answered "I don't have
        context from our previous conversation". This seeds ``self.history``
        (the list the next prompt carries), paints the same tail into the chat
        transcript with the stored message ids, and mirrors the last 12 turns
        into the dock. Any failure is logged and leaves a clean new
        conversation: restoring history must never block startup.
        """
        try:
            store = self.conversation_store()
            summaries = store.list(limit=1)
            if not summaries:
                return
            convo = store.open(summaries[0].id)
            if convo is None:
                return
            turns = [
                message
                for message in convo.messages
                if message.role in ("user", "assistant") and str(message.text).strip()
            ][-RESUME_TURNS:]
            if not turns:
                return
            self.history.clear()
            self._last_user_text = ""
            self._clear_transcript(greeting=False)
            for message in turns:
                self._append_chat(
                    message.role,
                    message.text,
                    trace=message.trace or None,
                    persist=False,
                    message_id=message.id,
                    conversation_id=convo.id,
                )
                self.history.append({"role": message.role, "content": message.text})
            self._conversation_id = convo.id
            self._restore_dock(
                [
                    {"who": message.role, "text": message.text, "source": "text"}
                    for message in turns[-RESUME_DOCK_TURNS:]
                ],
                self._conversation_title(convo.title),
            )
            self.log.write(
                f"history: resumed conversation {convo.id} ({len(turns)} turns)"
            )
        except Exception as exc:  # noqa: BLE001 - startup must never block on history
            self.log.write(
                "history: could not resume the last conversation: "
                f"{type(exc).__name__}: {exc}"
            )
            try:
                self._new_conversation()
            except Exception:  # noqa: BLE001 - a reset failure must not crash either
                self.log.write("history: could not reset after a failed resume")

    def _on_conversation_deleted(self, cid: int) -> None:
        if cid == self._conversation_id:
            self._new_conversation()
            self.history_panel.setVisible(True)
            self.history_button.setChecked(True)

    def _scroll_to_end(self) -> None:
        bar = self.transcript.verticalScrollBar()
        QTimer.singleShot(0, lambda: bar.setValue(bar.maximum()))

    def _show_thinking(self) -> None:
        self._clear_thinking()
        row, body = self._bubble("assistant", "thinking", thinking=True)
        self.transcript_layout.insertWidget(self.transcript_layout.count() - 1, row)
        self._thinking_row = row
        self._thinking_label = body
        self._thinking_phase = 0
        self._thinking_timer.start()
        self._scroll_to_end()

    def _tick_thinking(self) -> None:
        if self._thinking_label is None:
            return
        self._thinking_phase = (self._thinking_phase + 1) % 4
        self._thinking_label.setText("thinking" + "·" * self._thinking_phase)

    def _clear_thinking(self) -> None:
        self._thinking_timer.stop()
        row, self._thinking_row = self._thinking_row, None
        self._thinking_label = None
        if row is not None:
            row.setParent(None)
            row.deleteLater()

    def _tick_pulse(self) -> None:
        # Retained for callers from before the single-timer animation pass:
        # the real pulse is driven by _animate().
        self._pulse_on = not self._pulse_on

    def _learning_loop_wiring(self):
        """P3-14: (suggestion observer, keep raw calls, routines on) from config, all default OFF.

        A broken config must never stop the window from opening: every failure
        here means "off".
        """
        try:
            from . import routines, skill_suggestions

            raw = self.data.cfg().raw
            routines_on = routines.enabled(raw)
            return skill_suggestions.build_observer(raw), routines_on, routines_on
        except Exception:  # noqa: BLE001 - see the docstring
            return None, False, False

    def _save_routine_action(self) -> None:
        """'Save this as a routine': capture the last finished turn, ask a name, store it."""
        from PySide6.QtWidgets import QInputDialog

        from . import routines

        title = i18n.t("routine.save", self.language)
        turn = self.trace.last_turn() if hasattr(self.trace, "last_turn") else {"cards": [], "calls": []}
        if not turn.get("calls"):
            QMessageBox.information(self, title, "There is no finished task with tools to save yet.")
            return
        name, accepted = QInputDialog.getText(self, title, "Name for this routine:", text="")
        if not accepted or not str(name).strip():
            return
        try:
            routine = routines.save_from_turn(turn["cards"], turn["calls"], name=name,
                                              raw=self.data.cfg().raw)
        except routines.RoutineError as exc:
            QMessageBox.warning(self, title, str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - shown, never fatal
            QMessageBox.warning(self, title, f"{type(exc).__name__}: {exc}")
            return
        self._append_chat(
            "system",
            f"Saved routine '{routine.name}' ({routine.id}). Run it with "
            f"`jarvis learn routines run {routine.id}` or schedule it.",
            persist=False,
        )

    def send_chat(self) -> None:
        self._send_text(self.chat_input.text())

    def _send_text(self, text: str, mirror_dock: bool = True) -> bool:
        """Send one user turn; the composer and the ChatDock share this path.

        Row 2597: the text lane runs the same agent brain as the voice lane -
        the pipeline's tool registry (with the window's confirm dispatcher) and
        memory recall - and streams the reply into one dock bubble and the
        transcript. Returns False when the text is empty or a turn is already
        running, so a dock can queue instead of dropping it.

        ``mirror_dock=False`` is used for a message the dock already showed
        (its queued draft), so it is not painted twice.
        """
        self._last_turn_failed = False
        text = str(text or "").strip()
        if not text or self._chat_busy:
            return False
        # The dock appended the user bubble itself when it sent; the center
        # page is the transcript mirror and still records the turn.
        from_dock = getattr(self.chat_dock, "pending_dock_text", None) == text
        self.chat_input.clear()
        self._append_chat("user", text)
        if mirror_dock and not from_dock and self.chat_dock is not None and hasattr(self.chat_dock, "append"):
            try:
                self.chat_dock.append(text, "user")
            except Exception:  # noqa: BLE001 - the mirror must not break chat
                self.log.write("chat dock: user mirror failed")
        self.history.append({"role": "user", "content": text})
        self._chat_busy = True
        self.send_button.setEnabled(False)
        self.chat_status.setText("thinking…")
        self._chat_seq += 1
        seq = self._chat_seq
        self._chat_timer.start(int(float(getattr(self, "_chat_deadline_s", CHAT_TIMEOUT_S)) * 1000))
        previous = list(self.history[:-1])
        dock = self.chat_dock
        if dock is not None and hasattr(dock, "begin_stream"):
            try:
                dock.begin_stream()
            except Exception:  # noqa: BLE001 - streaming is an optimisation
                self.log.write("chat dock: stream begin failed")
        self._begin_transcript_stream()
        self._chat_deltas = queue.Queue()
        self._ensure_stream_timer().start(40)
        if dock is not None and hasattr(dock, "set_stopper"):
            try:
                dock.set_stopper(self._stop_agent_turn)
            except Exception:  # noqa: BLE001 - the stopper is optional
                pass
        self._turn_cancel = threading.Event()
        self._run_bg(
            lambda: self._agent_turn(text, previous),
            lambda payload: self._chat_result(seq, payload),
            label="chat",
        )
        return True

    def _chat_result(self, seq: int, payload: dict) -> None:
        if seq != self._chat_seq:
            self.log.write("chat: late reply dropped (the turn had timed out)")
            return
        self._chat_done(payload)

    def _on_chat_timeout(self) -> None:
        """A typed turn over its deadline: cancel it for real, then close it on screen (M7)."""
        cancel = getattr(self, "_turn_cancel", None)
        if cancel is not None:
            cancel.set()
        self._chat_seq += 1
        message = i18n.t("voice.timeout", self.language)
        self.log.write("chat: turn timed out - cancelled")
        self._chat_done({"ok": False, "error": message, "hint": "", "streamed": False})

    def _ensure_stream_timer(self) -> "QTimer":
        """The 40ms timer that moves worker deltas onto the GUI thread."""
        timer = getattr(self, "_chat_stream_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setInterval(40)
            timer.timeout.connect(self._drain_chat_deltas)
            self._chat_stream_timer = timer
        return timer

    def _stop_agent_turn(self) -> None:
        """Stop the running typed turn (the dock's Stop button).

        The worker polls the flag between model/tool rounds, so it lands at the
        next checkpoint; the turn is then dropped silently, not error bubble.
        """
        cancel = getattr(self, "_turn_cancel", None)
        if cancel is not None:
            cancel.set()
        self.chat_status.setText("stopping\u2026")

    def _remember_text_turn(self, user_text: str, reply: str, memory=None) -> None:
        """Remember a typed turn when the memory service supports it (row 2597).

        The memory lane owns memory.py; this is a getattr-guarded hook so the
        text lane never depends on a method that may not exist yet.
        """
        if memory is None:
            try:
                memory = getattr(self._get_pipeline(), "memory", None)
            except Exception:  # noqa: BLE001 - no pipeline, nothing to remember
                memory = None
        remember = getattr(memory, "remember_turn", None) if memory is not None else None
        if not callable(remember):
            return
        extra = {}
        if self._conversation_id is not None and hasattr(memory, "conversations_db"):
            # The chat lives in the window's database, which may not be the one memory was configured
            # with: link the copy to the right one, or deleting the chat would leave it behind.
            memory.conversations_db = str(self.conversation_store().path)
            extra["conversation_id"] = self._conversation_id
        try:
            remember(user_text, reply, "text", **extra)
        except Exception as exc:  # noqa: BLE001 - memory is a convenience
            self.log.write(f"memory remember_turn skipped: {type(exc).__name__}: {exc}")

    def _summarised(self, history: list[dict], llm) -> list:
        """What the model is sent. A long chat's oldest turns become one summary, written by a
        loopback model only (chat.summarize); ``history`` and the saved chat are never changed."""
        from .session_compression import compress_chat_history
        from .stages.base import ChatMessage

        try:
            result = compress_chat_history(
                history, llm, self.data.cfg().chat_cfg(),
                message_max_chars=sys.maxsize, logger=self.log.write,  # recent turns ride uncut
            )
            if result.compressed:
                return list(result.messages)
        except Exception as exc:  # noqa: BLE001 - a summary is optional, the chat is not
            self.log.write(f"chat: summary skipped: {type(exc).__name__}")
        return [ChatMessage(role=m.get("role", "user"), content=m.get("content", "")) for m in history]

    def _agent_turn(self, text: str, history: list[dict]) -> dict:
        """Run one typed turn off the GUI thread (row 2597).

        Uses the voice pipeline's llm + tool registry + memory, so tools run
        with the same guards and the window's confirm dispatcher, and memory
        recall rides in the prompt. When no registry can be built it falls
        back to the plain dashboard chat so typed chat never breaks.
        """
        from .agent_turn import TurnCancelled, run_text_turn
        from .pipeline import with_turn_context
        from .stages.base import ChatMessage

        registry = None
        memory = None
        llm = None
        system_prompt = ""
        try:
            pipeline = self._get_pipeline()
            # H5: pick the model per turn, as voice does, without touching pipeline.llm from this thread.
            router = getattr(pipeline, "llm_router", None)
            llm = router.turn()[0] if router is not None else getattr(pipeline, "llm", None)
            registry = getattr(pipeline, "tool_registry", None)
            memory = getattr(pipeline, "memory", None)
            system_prompt = with_turn_context(
                getattr(pipeline, "system_prompt", ""), registry is not None
            )
        except Exception as exc:
            # No pipeline/registry (tools off, model unavailable): plain chat.
            self.log.write(f"chat: no agent registry ({type(exc).__name__}: {exc}); plain chat")
            result = self.data.chat(text, history=history)
            if not result.get("ok"):
                return {
                    "ok": False,
                    "error": result.get("error") or "chat failed",
                    "hint": result.get("hint") or "",
                    "streamed": False,
                }
            return {"ok": True, "data": dict(result.get("data") or {}), "streamed": False}

        if registry is None:
            # Row 2597 fallback: no tool registry (tools off, backend missing)
            # means the plain dashboard chat, never a bare model call.
            self.log.write("chat: no tool registry; plain dashboard chat")
            result = self.data.chat(text, history=history)
            if not result.get("ok"):
                return {
                    "ok": False,
                    "error": result.get("error") or "chat failed",
                    "hint": result.get("hint") or "",
                    "streamed": False,
                }
            return {"ok": True, "data": dict(result.get("data") or {}), "streamed": False}

        # Row 2597: calendar/skill tools read registry.confirm at call time
        # (calendar.py), and the pipeline builds the registry with no UI
        # callback - point the same registry at the window's dialog so a
        # confirm-gated write asks the window and never auto-approves.
        current_confirm = getattr(registry, "confirm", None)
        if current_confirm is not self._tool_confirm:
            try:
                registry.confirm = self._tool_confirm
            except Exception:  # noqa: BLE001 - a read-only registry still chat
                self.log.write("chat: registry confirm hook failed")

        deltas = getattr(self, "_chat_deltas", None)  # this turn's queue, never a later turn's

        def on_delta(chunk: str) -> None:
            # The GUI timer drains this queue and paints dock + transcript.
            (deltas if deltas is not None else self._chat_deltas).put(chunk)

        cancel = getattr(self, "_turn_cancel", None)
        try:
            reply = run_text_turn(
                llm=llm,
                registry=registry,
                user_text=text,
                system_prompt=system_prompt,
                history=self._summarised(history, llm),
                memory=memory,
                delta=on_delta,
                deadline_s=float(getattr(self, "_chat_deadline_s", 120.0)),
                is_cancelled=(cancel.is_set if cancel is not None else None),
            )
        except TurnCancelled:
            return {"ok": True, "data": {"reply": "", "cancelled": True}, "streamed": True}
        except Exception as exc:
            self.log.write(f"agent turn failed: {type(exc).__name__}: {exc}")
            return {"ok": False, "error": f"chat failed: {exc}", "hint": "", "streamed": False}
        if cancel is not None and cancel.is_set():
            return {"ok": True, "data": {"reply": "", "cancelled": True}, "streamed": True}
        self._remember_text_turn(text, reply, memory)
        return {"ok": True, "data": {"reply": reply}, "streamed": True}

    def _drain_chat_deltas(self) -> None:
        """Apply streamed reply deltas to the dock bubble and the transcript."""
        dock = getattr(self, "chat_dock", None)
        queue_obj = getattr(self, "_chat_deltas", None)
        if queue_obj is None:
            return
        while True:
            try:
                chunk = queue_obj.get_nowait()
            except queue.Empty:
                return
            except Exception:  # noqa: BLE001 - a broken queue must not spin
                return
            if dock is not None and hasattr(dock, "append_stream"):
                try:
                    dock.append_stream(chunk)
                except Exception:  # noqa: BLE001 - a paint bug must not stop the turn
                    self.log.write("chat dock: stream append failed")
            self._stream_transcript(chunk)

    # -- transcript streaming (row 2597) -----------------------------------

    def _begin_transcript_stream(self) -> None:
        """Turn the thinking row into the transcript's streaming assistant bubble."""
        self._show_thinking()
        self._thinking_timer.stop()
        if self._thinking_label is not None:
            # The row exists; the first delta fills it instead of "thinking…".
            self._thinking_label.setText("")
        self._stream_label = self._thinking_label
        self._stream_row = self._thinking_row

    def _stream_transcript(self, delta: str) -> None:
        label = getattr(self, "_stream_label", None)
        if label is None:
            return
        self._thinking_timer.stop()
        try:
            label.setText((label.text() or "") + str(delta))
        except RuntimeError:
            # The row was deleted (chat cleared mid-turn); stop streaming into it.
            self._stream_label = None
            return
        self._scroll_to_end()

    def _end_transcript_stream(self, reply: str) -> None:
        """Finalize the transcript's assistant bubble (and its feedback bar)."""
        label = getattr(self, "_stream_label", None)
        row = getattr(self, "_stream_row", None)
        self._stream_label = None
        self._stream_row = None
        self._thinking_timer.stop()
        if label is not None:
            try:
                label.setText(reply)
            except RuntimeError:
                label = None
        if not reply.strip():
            if row is not None:
                row.setParent(None)
                row.deleteLater()
            return
        # The row existed before the text was known, so add the feedback bar now.
        frame = None
        layout = row.layout() if row is not None else None
        if layout is not None and layout.count() > 0:
            frame = layout.itemAt(0).widget()
        if frame is None:
            return
        try:
            bar = FeedbackBar(language=self.language)
            bar.binding = FeedbackBinding(
                bar,
                self.feedback_store,
                prompt=self._last_user_text,
                reply=reply,
                conversation_id=self._conversation_id,
                message_id=self._persist_message("assistant", reply),
            )
            bar.binding.load()
            frame.layout().addWidget(bar)
            bar.reveal_on(frame)
        except Exception as exc:  # noqa: BLE001 - a control must never break chat
            self.log.write(f"chat: feedback bar failed: {type(exc).__name__}")

    def _chat_done(self, payload: dict) -> None:
        self._chat_timer.stop()
        self._chat_busy = False
        self.send_button.setEnabled(True)
        try:
            self._ensure_stream_timer().stop()
        except Exception:  # noqa: BLE001 - the timer is a UI nicety
            pass
        self._drain_chat_deltas()
        dock = self.chat_dock
        if dock is not None and hasattr(dock, "set_busy"):
            try:
                dock.set_busy(False)
            except Exception:  # noqa: BLE001 - the dock is optional
                pass
        queued = ""
        if dock is not None and hasattr(dock, "take_queued"):
            try:
                queued = dock.take_queued()
            except Exception:  # noqa: BLE001
                queued = ""
        if not payload.get("ok"):
            message = payload.get("error") or "chat failed"
            hint = payload.get("hint") or ""
            self.log.write(f"chat failed: {message}" + (f" ({hint})" if hint else ""))
            self.chat_status.clear()
            self._end_transcript_stream("")
            timed_out = message == i18n.t("voice.timeout", self.language)
            self._last_turn_failed = True
            self._show_problem(f"{message} {hint}", "chat", text=message if timed_out else "")
            if queued:
                # Row 2597: an error never drops the drafts the dock queued.
                self._send_text(queued, mirror_dock=False)
            return
        data = payload.get("data") or {}
        from .stages.reasoning import public_reply_text

        self._last_turn_failed = False
        self._clear_problem()

        reply = public_reply_text(str(data.get("reply") or ""))
        if data.get("cancelled"):
            self.chat_status.setText("stopped")
            self._end_transcript_stream("")
            if queued:
                self._send_text(queued, mirror_dock=False)
            return
        if not reply.strip():
            self.chat_status.setText("no answer")
            self._end_transcript_stream("")
            if queued:
                self._send_text(queued, mirror_dock=False)
            return
        self.history.append({"role": "assistant", "content": reply})
        # Row 2597: the dock bubble already streamed; make sure it shows the
        # exact final reply and finalize it (one bubble, never per chunk).
        stream_active = dock is not None and getattr(dock, "_stream", None) is not None
        if stream_active and hasattr(dock, "set_stream_text"):
            try:
                dock.set_stream_text(reply)
            except Exception:  # noqa: BLE001 - fall through to a plain append
                stream_active = False
        if stream_active and hasattr(dock, "end_stream"):
            try:
                dock.end_stream()
            except Exception:  # noqa: BLE001
                pass
        elif dock is not None and hasattr(dock, "append"):
            try:
                dock.append(reply, "assistant")
            except Exception:  # noqa: BLE001
                self.log.write("chat dock: final reply mirror failed")
        if payload.get("streamed"):
            self._end_transcript_stream(reply)
        else:
            self._append_chat("assistant", reply)
        self.chat_status.setText(
            f"{data.get('profile') or 'agent'} \u00b7 {data.get('elapsed_ms', 0)} ms"
        )
        # Voice-first: a typed reply is spoken too, not only a spoken one.
        self._speak_typed_reply(reply)
        if queued:
            self._send_text(queued, mirror_dock=False)

    def _speak_typed_reply(self, text: str) -> None:
        """Synthesize + play a reply that came back as text (composer or chat)."""
        if not self._speak_replies or not str(text or "").strip():
            return
        self._set_voice_state("thinking")

        def work():
            from .io import write_wav

            pipe = self._get_pipeline()
            audio = pipe.tts.synthesize(text)
            return write_wav(reply_path(), audio)

        self._run_bg(work, lambda path: self._speak_reply(path), label="tts")

    # -- microphone turns -------------------------------------------------

    def _configured_device(self):
        """`wake.push_to_talk.device` (name or index), None = system default."""
        try:
            value = self.data.cfg().raw.get("wake", {}).get("push_to_talk", {}).get("device")
        except Exception:  # noqa: BLE001 - a broken config still gets the default mic
            return None
        if value in (None, "", "default"):
            return None
        if isinstance(value, str) and value.isdigit():
            return int(value)
        return value

    def _configured_fallbacks(self) -> list:
        """`device_fallback` from push_to_talk (else wake_word, else the default)."""
        try:
            wake = (self.data.cfg().raw.get("wake") or {})
        except Exception:  # noqa: BLE001 - a broken config keeps the shipped fallback
            return list(mic.DEFAULT_FALLBACK_DEVICES)
        for section in ("push_to_talk", "wake_word"):
            value = (wake.get(section) or {}).get("device_fallback")
            if value:
                return mic.fallback_list(value)
        return list(mic.DEFAULT_FALLBACK_DEVICES)

    def _start_device_autodetect(self) -> None:
        """Probe every input once and adopt the one that actually hears you.

        Runs off the GUI thread; a dead USB receiver (opens, records 0.0000)
        cannot win. Configured fallbacks are measured but never promoted to
        primary - they are the safety net the capture chain reaches for.
        """
        self._set_input_label("Input: probing devices…", warn=False)

        def work() -> dict:
            return mic.autodetect_input(exclude=self._fallbacks, logger=self.log.write)

        def done(result: dict) -> None:
            named, missing = self._input_device, None
            if named is not None:  # a mic chosen by name stays chosen; the probe only reports on it
                _, missing = mic.choose_input(named)
                probe = next((p for p in (result or {}).get("probes") or []
                              if str(p.get("device_value")) == str(named)), {})
                result = {"device": None if missing else named, "label": mic.describe_device(named),
                          "peak": probe.get("peak"), "fallback_only": False, "error": None}
            self.mic_info = dict(result or {})
            chosen = (result or {}).get("device")
            peak = (result or {}).get("peak")
            label = (result or {}).get("label")
            if chosen and str(chosen) != str(self._input_device or ""):
                self._input_device = chosen
                mic.remember_device(chosen)  # this session only: not the user's own choice
            elif chosen:
                mic.remember_device(chosen)
            suffix = ""
            if isinstance(peak, (int, float)):
                suffix = f" · peak {peak:.4f} ({mic.level_label(peak)})"
            fallback_only = bool((result or {}).get("fallback_only"))
            if fallback_only:
                # The device that actually captured is the fallback's own name.
                device_text = str((result or {}).get("label") or "").strip() or mic.DEFAULT_LABEL
                device_text = f"{device_text} (fallback)"
            else:
                device_text = mic.describe_device(chosen)
            text = "Input: " + device_text + suffix
            self._set_input_label(text, warn=bool((result or {}).get("error")))
            self.meter.device = None if missing else mic.preferred_device(self._input_device)
            heard_nothing = isinstance(peak, (int, float)) and not mic.stream_alive(peak)
            if missing:
                self._warn_mic("mic.warn_missing", name=missing, default=mic.resolved_label(None))
            elif heard_nothing:
                self._warn_mic("mic.warn_silent", name=mic.resolved_label(chosen))
            self.log.write(
                "mic device: "
                + device_text
                + f" (peak {'n/a' if not isinstance(peak, (int, float)) else f'{peak:.4f}'}, "
                + f"{mic.level_label(peak) if isinstance(peak, (int, float)) else 'not measured'})"
            )
            self.log.write(
                f"mic: input selected label={label or 'system default'} "
                f"peak={peak if isinstance(peak, (int, float)) else 'n/a'} "
                f"fallback_only={bool((result or {}).get('fallback_only'))}"
            )
            self._start_mic_check()
            self._run_selfcheck()

        self._run_bg(work, done, label="mic autodetect")

    def _voice_flags(self) -> tuple[bool, bool]:
        """`app.speak_replies` (default on) and `app.hands_free` (default off)."""
        try:
            app = self.store.merged().get("app") or {}
        except Exception:  # noqa: BLE001 - a broken config keeps the defaults
            app = {}
        return bool(app.get("speak_replies", True)), bool(app.get("hands_free", False))

    def _sync_voice_flags(self) -> None:
        """Re-read the two switches (after a Settings save) without looping."""
        self._speak_replies, self._hands_free = self._voice_flags()
        for check, value in (
            (getattr(self, "speak_check", None), self._speak_replies),
            (getattr(self, "hands_free_check", None), self._hands_free),
        ):
            if check is None:
                continue
            blocked = check.blockSignals(True)
            check.setChecked(value)
            check.blockSignals(blocked)
        if self._voice_state == "idle":
            self._set_voice_state("idle")
        tray = getattr(self, "_tray", None)
        if tray is not None:
            tray.set_muted(self.is_muted())
        self._sync_wake_loop()

    def _wake_mode_now(self) -> str:
        """The effective wake mode from the current override/base config."""
        merged = self.store.merged()
        mode = str(get_path(merged, "wake.mode") or "")
        if not mode:
            mode = (
                "openwakeword"
                if get_path(merged, "wake.wake_word.enabled")
                else "push_to_talk"
            )
        return mode

    def _wake_loop_wanted(self) -> bool:
        """Whether the always-on mic loop should run for the current settings.

        push_to_talk: never (the mic button is the trigger). name with
        always_listen off: never (PTT-gated: the utterance must start with
        the name). Otherwise (openwakeword, or name + always_listen) yes.
        """
        if not self.enable_wake or not getattr(self, "_mic_ready", False):
            return False
        merged = self.store.merged()
        mode = str(get_path(merged, "wake.mode") or "")
        if not mode:
            mode = (
                "openwakeword"
                if get_path(merged, "wake.wake_word.enabled")
                else "push_to_talk"
            )
        if mode == "push_to_talk":
            return False
        if mode == "name" and not get_path(merged, "wake.name.always_listen", True):
            return False
        return True

    def _sync_wake_loop(self) -> None:
        """Start the always-on loop when the settings ask for it.

        The loop also re-checks this every iteration, so switching to a
        push-to-talk/name-gated mode makes it idle without killing a thread
        mid-capture.
        """
        if self._wake_loop_wanted():
            thread = getattr(self, "_wake_thread", None)
            if thread is None or not thread.is_alive():
                self._start_wake_thread()
        else:
            self.log.write("wake: always-on loop idle for the current wake mode")

    def _save_voice_flag(self, key: str, value: bool) -> None:
        try:
            result = self.store.save({key: bool(value)})
            if not result.get("ok"):
                self.log.write(f"voice: could not save {key}: {result.get('error')}")
        except Exception as exc:  # noqa: BLE001 - a preference never crashes the app
            self.log.write(f"voice: could not save {key}: {exc}")

    def _on_speak_toggled(self, checked: bool) -> None:
        self._speak_replies = bool(checked)
        self._refresh_toggle_text()
        self._save_voice_flag("app.speak_replies", bool(checked))
        self.log.write(f"voice: speak_replies={bool(checked)}")
        if not checked:
            self._stop_playback()
        tray = getattr(self, "_tray", None)
        if tray is not None:
            tray.set_muted(self.is_muted())

    def _on_hands_free_toggled(self, checked: bool) -> None:
        self._hands_free = bool(checked)
        self._refresh_toggle_text()
        self._save_voice_flag("app.hands_free", bool(checked))
        self.log.write(f"voice: hands_free={bool(checked)}")
        if not checked:
            self._handsfree_timer.stop()
            self._handsfree_left = 0
            if self._voice_state == "idle":
                self._set_voice_state("idle")
        elif self._voice_state == "idle":
            self._start_handsfree_countdown()

    def _set_voice_state(self, state: str, detail: str = "", hint: str = "") -> None:
        """Paint one of the four explicit states on every surface at once."""
        state = state if state in VOICE_STATES else "idle"
        self._voice_state = state
        label = detail or i18n.t(f"voice.{state}", self.language)
        hint = hint or i18n.t(f"voice.{state}_hint", self.language)
        if hint == f"voice.{state}_hint":
            hint = ""
        if state == "idle" and not self._speak_replies:
            hint = i18n.t("voice.speak_off", self.language)

        if hasattr(self, "voice_state_label"):
            self.voice_state_label.setText(label)
            self.voice_state_label.setProperty("voice", state)
            repolish(self.voice_state_label)
        if hasattr(self, "voice_hint"):
            self.voice_hint.setText(hint)
        if hasattr(self, "voice_spinner"):
            spinning = False  # the orb draws the thinking arc now
            self.voice_spinner.setVisible(spinning)
            if not spinning:
                self.voice_spinner.setText("")
        self._sync_orb()
        if hasattr(self, "stop_button"):
            self.stop_button.setEnabled(state != "idle")
        if hasattr(self, "talk_label"):
            self.talk_label.setText(
                i18n.t("voice.idle", self.language) if state == "idle" else label
            )
            self.talk_label.setProperty(
                "recording", "true" if state in ("listening", "speaking") else "false"
            )
            repolish(self.talk_label)
        if hasattr(self, "voice_level"):
            if state in ("idle", "thinking"):
                self.voice_level.set_level(0.0, -120.0, state)
            # The level bar only matters while listening: otherwise it is noise.
            self.voice_level.setVisible(state == "listening")
            if hasattr(self, "voice_level_caption"):
                self.voice_level_caption.setVisible(state == "listening")
        tray = getattr(self, "_tray", None)
        if tray is not None:
            tray.set_state(state, label)
        # Row 2509: the chat dock mirrors the same four states.
        self._forward_voice_state(state)

    # -- orb: eight honest states ------------------------------------------

    def _orb_state(self) -> str:
        """idle/listening/thinking/speaking from the voice machine, else the
        reason the app cannot listen: permission, mic off, offline, error."""
        if self._voice_state != "idle":
            self._stopped = False  # talking again ends the 'Stopped' moment
            return self._voice_state
        if getattr(self, "_stopped", False):
            return "stopped"
        permission = getattr(self, "_mic_permission", "unknown")
        if permission == "denied":
            return "needs_permission"
        if not self._mic_enabled:
            return "muted"
        if permission in MIC_TROUBLE:
            return MIC_TROUBLE[permission]
        if getattr(self, "_llm_ok", None) is False:
            return "offline"
        if getattr(self, "_last_turn_failed", False):
            return "error"
        return "idle"

    def _sync_orb(self) -> None:
        orb = getattr(self, "big_mic", None)
        if orb is None:
            return
        orb.set_state(self._orb_state())
        label = getattr(self, "voice_state_label", None)
        if label is not None and self._voice_state == "idle" and orb.state != "idle":
            label.setText(orb.label)

    def _on_voice_click(self) -> None:
        """The one entry point: talk, stop-and-send, or barge in."""
        if self._haru_settings is not None and self._haru_settings.enabled:
            if self._haru_session is not None or self._haru_audio_started:
                self._haru_stop(user_initiated=True)
                return
            if self._voice_state == "thinking":
                return
            self._haru_start(user_initiated=True)
            return
        if self._voice_state == "speaking":
            self._stop_playback()
            self._write_voice_log(i18n.t("voice.barge_in", self.language))
            # User action (barge-in): this turn may report a mis-hear.
            self._begin_listening(user_initiated=True)
            return
        if self._voice_state == "listening":
            self._finish_listening()
            return
        if self._voice_state == "thinking":
            return
        # User action (PTT): the one turn that may show a "didn't catch that"
        # bubble; _begin_listening records the flag.
        self._begin_listening(user_initiated=True)

    def _begin_listening(self, user_initiated: bool = True) -> None:
        """Start a capture.

        `user_initiated` is False for automated starts (the hands-free
        re-arm). Only an explicit mic tap may surface a "didn't catch that"
        bubble, because a hands-free turn in a quiet room would otherwise
        produce one every minute. The flag describes the turn that is about
        to run, so every start path sets it in one place.
        """
        self._turn_user_initiated = user_initiated
        self._last_turn_failed = False
        self._handsfree_timer.stop()
        self._handsfree_left = 0
        self._listen_timer.stop()
        self._mic_recording = False
        self._set_voice_state("listening")
        if hasattr(self, "chat_status"):
            self.chat_status.setText("")
        if not self._mic_enabled:
            self._write_voice_log("voice: microphone disabled in this session")
            return
        try:
            self.recorder.device = self._choose_mic()
            self._listen_peak = 0.0
            self.recorder.start()
            self._early_begin()
        except Exception as exc:  # noqa: BLE001 - missing extra / TCC denial
            from .voice_loop import is_mic_failure

            if is_mic_failure(exc):
                # Row 2598: stalled or missing device - dock notice + backoff
                # (the wake loop picks it up on its next window).
                self._mic_failed(exc)
            else:
                self._set_voice_state("idle")
                self.log.write(f"mic capture failed: {type(exc).__name__}: {exc}")
                self._show_problem(str(exc), "mic", kind="mic")
            return
        self._mic_recording = True
        self._talk_gen += 1
        self._mic_latched = False
        self._last_voice_ts = time.monotonic()
        self._listen_timer.start()
        # Safety cap only: the turn normally ends on silence, not on the clock.
        self._auto_stop.start(int(self._push_to_talk_seconds() * 1000))
        self._write_voice_log(
            f"voice: listening (auto-stop after {VOICE_SILENCE_STOP_S:.1f}s of silence)"
        )

    def _poll_listening(self) -> None:
        """Live level + the silence timer that ends the turn by itself."""
        if self._voice_state != "listening" or not self._mic_recording:
            return
        self._feed_early()
        peak = max(0.0, min(1.0, float(self.recorder.peak)))
        db = 20.0 * math.log10(peak) if peak > 1e-6 else -120.0
        self._forward_voice_level(peak, db)
        if hasattr(self, "voice_level"):
            self.voice_level.set_level(
                peak, db, "hearing you" if peak >= VOICE_SPEECH_FLOOR else "silent"
            )
        self._listen_peak = max(self._listen_peak, peak, float(getattr(self.recorder, "max_peak", 0.0)))
        if not mic.stream_alive(self._listen_peak):
            # All zeros so far: wait for the verdict instead of ending this on "silence".
            if mic.is_silent(self._listen_peak, self.recorder.elapsed_s()):
                self._finish_silent_mic()
            return
        now = time.monotonic()
        if peak >= VOICE_SPEECH_FLOOR:
            self._last_voice_ts = now
        quiet_for = now - self._last_voice_ts
        if (
            self.recorder.elapsed_s() >= VOICE_MIN_LISTEN_S
            and quiet_for >= VOICE_SILENCE_STOP_S
        ):
            if mic.is_faint(self._listen_peak, self.recorder.elapsed_s()):
                self._finish_silent_mic()  # next to nothing came in: say so, do not transcribe it
                return
            self._write_voice_log(
                f"voice: {quiet_for:.1f}s of silence — stopping the turn"
            )
            self._finish_listening()

    def _finish_silent_mic(self) -> None:
        """The capture is all zeros or next to it: say which mic, do not transcribe nothing (row 2426)."""
        self._listen_timer.stop()
        self._auto_stop.stop()
        self._early_active = False
        try:
            self.recorder.stop()
        except Exception:  # noqa: BLE001 - a dead stream is being thrown away
            pass
        self._mic_recording = False
        self._set_voice_state("idle")
        self._warn_mic("mic.warn_silent", name=mic.resolved_label(self.recorder.device))
        if self._turn_user_initiated:
            self._voice_turn_finished()
        else:
            self._rearm_after_empty("no_speech")

    def _warn_mic(self, key: str, **values) -> None:
        text = i18n.t(key, self.language).format(**values)
        if key == "mic.warn_silent":
            self._silent_warning = text  # taken down again when sound returns
        self.chat_status.setText(text)
        self._set_input_label(text, warn=True)
        self._notify_voice_notice(text)
        self._write_voice_log(f"voice: {text}")

    def _clear_silent_warning(self) -> None:
        """Sound is back: take the silent-mic warning off the screen."""
        warning, self._silent_warning = self._silent_warning, ""
        if not warning:
            return
        if self.chat_status.text() == warning:
            self.chat_status.clear()
        if self.input_label.text() == warning:
            self._set_input_label("Input: " + mic.describe_device(self._input_device), warn=False)
        self._notify_voice_notice("")

    def _choose_mic(self):
        """The input to open now: the named mic, or (with a warning) the system default."""
        _, missing = mic.choose_input(self._input_device)
        if missing:
            self._warn_mic("mic.warn_missing", name=missing, default=mic.resolved_label(None))
            return None
        return mic.preferred_device(self._input_device)

    def _apply_mic_gain(self) -> None:
        try:
            mic.set_gain(get_path(self.store.merged(), "wake.push_to_talk.gain", 1.0))
        except Exception:  # noqa: BLE001 - a broken config means no gain
            mic.set_gain(1.0)

    def _apply_mic_settings(self) -> None:
        """A saved gain or mic choice applies now, not at the next launch."""
        self._apply_mic_gain()
        device = mic.normalize_device(get_path(self.store.merged(), "wake.push_to_talk.device"))
        if device == self._saved_device:
            return  # the choice did not change: keep the mic picked for this session
        self._saved_device = device
        mic.reset_session()  # the last winner must not outrank the new choice
        self._input_device = self.recorder.device = device
        self.meter.stop()
        self.meter.device, self.meter.error = device, None
        wake = getattr(self._pipeline, "wake", None)
        if wake is not None and hasattr(wake, "device"):
            wake.device = device

    def _save_privacy_switch(self, key: str, value) -> bool:
        """The Privacy panel's own switches: saved at once, applied to the running pipeline."""
        result = self.store.save({key: value})
        if not result.get("ok"):
            self.log.write(f"privacy: could not save {key}: {result.get('error')}")
            return False
        self.data = DashboardData(self.config_path)
        extractor = getattr(self._pipeline, "fact_extractor", None)
        if key == "memory.auto_facts" and extractor is not None:
            from .fact_extractor import is_local_profile
            from .learning import parse_mode

            mode = parse_mode(value)
            allowed = mode != "off" and is_local_profile(self.data.cfg().llm_profile())
            extractor.mode = mode if allowed else "off"
            extractor.enabled = allowed and extractor.llm is not None and extractor.memory is not None
        return True

    def _finish_listening(self) -> None:
        """Stop capturing and hand the clip to the STT -> LLM -> TTS worker."""
        self._listen_timer.stop()
        self._auto_stop.stop()
        clip = None
        early, early_clip = None, None
        if self._mic_recording:
            try:
                self._feed_early()
                if self._early_active and self._early is not None:
                    early = self._early
                    early_clip = early.ep.clip()  # the audio an early transcript would be for
                self._early_active = False
                clip = self.recorder.stop()
            except Exception as exc:  # noqa: BLE001 - never leave the UI stuck
                self.chat_status.setText(f"mic stop failed: {exc}")
            # Marked busy before "recording" ends: the wake thread must see no gap.
            self._talk_turn = object()
            self._mic_recording = False
        if hasattr(self, "voice_level"):
            self.voice_level.set_level(0.0, -120.0, "idle")
        if clip is None or getattr(clip.samples, "size", 0) == 0:
            self._talk_turn = None
            self._set_voice_state("idle")
            self.chat_status.setText("nothing recorded")
            return
        self._mic_ok()
        turn = self._talk_turn
        seconds = clip.duration_s
        self._set_voice_state("thinking")
        self._turn_abandoned = False
        self._turn_timer.start()
        self.chat_status.setText(f"recorded {seconds:.1f}s · transcribing…")
        self._write_voice_log(f"recorded {seconds:.1f}s; transcribing")

        self._interrupted = False
        epoch = self._stop_epoch
        # H3: an automated (hands-free) turn that hears nothing is quiet, not an error.
        extra = {} if self._turn_user_initiated else {"quiet": True}

        def work():
            pipe = self._get_pipeline()
            player, sink = self._turn_sink(pipe)
            if sink is not None and epoch != self._stop_epoch:
                sink = lambda clip: False  # noqa: E731 - Stop came before the player existed
            # Lane W1 early STT: text made inside the end-of-speech pause, used only when it was made
            # from exactly this audio (EarlyStt.take checks sample for sample); else normal STT.
            text, run_input = None, clip
            if early is not None and early_clip is not None:
                try:
                    text = early.take(early_clip)
                except Exception:  # noqa: BLE001
                    text = None
                if text:
                    run_input = early_clip
                    self._write_voice_log("voice: early transcript used (STT ran during the pause)")
            try:
                if getattr(pipe.wake, "name", None) == "name" and not getattr(
                    pipe.wake, "always_listen", True
                ):
                    # PTT-gated name mode: the mic is open on demand, so require
                    # the name to open the utterance. One transcription, reused
                    # by the turn (no double STT pass).
                    return pipe.run_clip(run_input, reply_path(), require_wake=True,
                                         chunk_sink=sink, transcript=text, **extra)
                return pipe.run_clip(run_input, reply_path(), chunk_sink=sink, transcript=text, **extra)
            finally:
                if player is not None:
                    player.end_turn()  # an errored turn must still close the player's turn

        def run():
            try:
                return work()
            finally:  # also after an error: the wake loop must come back
                if self._talk_turn is turn:
                    self._talk_turn = None

        self._run_bg(run, self._voice_done, label="voice")

    def _voice_done(self, result) -> None:
        self._turn_timer.stop()
        if self._turn_abandoned:
            self._turn_abandoned = False
            self.log.write("voice: late result dropped (turn was cancelled)")
            return
        if getattr(result, "quiet", False):
            # Row 2598: a turn with nothing usable is not an error. One debug
            # line, no bubble, no "no answer": re-arm and wait for the next
            # utterance (or the backoff the wake loop already applied).
            self._note_quiet_result(result)
            return
        self._voice_governor.note_utterance()
        self._append_chat("user", result.transcript_text)
        self._forward_voice_turn("user", result.transcript_text)
        if self._current_key() == "agent":
            # Voice-first: on the AI Agent page a spoken request runs the same
            # allowlist + confirmation path as text, then speaks the result.
            reply = self.agent_handle(result.transcript_text, echo=False)
            if reply is not None:
                # One clean copy: bubble, history, log and speech (row 2327).
                reply = public_reply_text(reply)
                if not reply.strip():
                    self._append_chat("system", "no answer")
                    return
                self._append_chat("assistant", reply)
                self._forward_voice_turn("assistant", reply)
                self.history.append({"role": "user", "content": result.transcript_text})
                self.history.append({"role": "assistant", "content": reply})
                self._agent_log(self._agent_reply_text(reply))
                self._write_voice_log(f"agent reply: {len(reply)} characters")
                self.chat_status.setText(reply[:300])
                if self._speak_replies:
                    # Spoken identity uses the configured name, not "Jarvis".
                    self._speak_typed_reply(f"{self.name} here. {reply}")
                return
        reply = public_reply_text(result.reply_text)
        if not reply.strip():
            self._append_chat("system", "no answer")
            return
        self._append_chat("assistant", reply, trace=self.trace.drain() or None)
        self._forward_voice_turn("assistant", reply)
        self._clear_problem()
        self.history.append({"role": "user", "content": result.transcript_text})
        self.history.append({"role": "assistant", "content": reply})
        self._write_voice_log(f"transcript: {len(result.transcript_text)} characters")
        self._write_voice_log(f"reply ({result.llm_profile}): {len(reply)} characters")
        self.chat_status.setText(
            i18n.t("voice.reply_saved", self.language).format(path=result.output_path)
            if self._advanced else ""
        )
        player = self._player
        if player is not None and self._streaming_enabled():
            # The sentences were already handed to the player while the reply
            # was made; the player's idle event ends the turn.
            if player.is_playing:
                self._set_voice_state("speaking")
            elif self._voice_state in ("thinking", "speaking"):
                self._set_voice_state("idle")
                self._voice_turn_finished()
            return
        self._speak_or_finish(Path(result.output_path))

    def _speak_or_finish(self, path=None) -> None:
        """Auto-play the reply, or go straight back to idle when audio is off."""
        if not self._speak_replies:
            self.chat_status.setText(i18n.t("voice.speak_off", self.language))
            self._set_voice_state("idle")
            self._voice_turn_finished()
            return
        self._speak_reply(path)

    def _push_to_talk_seconds(self) -> float:
        try:
            ptt = (self.data.cfg().raw.get("wake") or {}).get("push_to_talk") or {}
            return float(ptt.get("duration_s") or ptt.get("max_seconds") or 30.0)
        except Exception:  # noqa: BLE001 - a broken config still gets a mic
            return 30.0

    def _play_reply(self) -> None:
        """Kept for the wake-word path: play whatever reply.wav holds."""
        self._speak_reply(reply_path())

    # -- streaming playback (Lane B AudioPlayer) -----------------------------

    def _streaming_enabled(self) -> bool:
        """Sentence-by-sentence playback with an instant Stop.

        On by default (`voice.stream_playback.enabled`). Off when replies are
        muted, and in headless runs (no mic = no sound device) unless a test
        injected a backend. False means the old one-wav afplay path.
        """
        if not self._speak_replies:
            return False
        if self._player_backend is None and os.environ.get("JARVIS_QT_NO_MIC"):
            return False
        try:
            section = (get_path(self.store.merged(), "voice.stream_playback") or {})
            return bool(section.get("enabled", True))
        except Exception:  # noqa: BLE001 - a broken config keeps the old path
            return False

    def _get_player(self, pipe=None):
        """The one AudioPlayer. Needs the pipeline's echo guard, so callers pass `pipe`."""
        with self._player_lock:
            if self._player is not None:
                return self._player
            from .audio_player import AudioPlayer

            guard = getattr(pipe if pipe is not None else self._pipeline, "echo_guard", None)
            self._player = AudioPlayer(
                sample_rate=24000,
                backend=self._player_backend,
                echo_guard=guard,
                on_state=lambda state: self.bridge.player.emit(state),
            )
            owner = pipe if pipe is not None else self._pipeline
            bind = getattr(owner, "bind_player", None)
            if callable(bind):  # Lane W1: a spoken stop and the kill switch silence this player
                try:
                    bind(self._player)
                except Exception as exc:  # noqa: BLE001 - the player works without it
                    self.log.write(f"bind_player failed: {type(exc).__name__}: {exc}")
            return self._player

    def _echo_guard(self):
        return getattr(self._pipeline, "echo_guard", None)

    def _turn_sink(self, pipe):
        """(player, chunk_sink) for one turn, or (None, None) on the wav path.

        The sink carries the player's generation, so a sentence that finishes
        after Stop is dropped and the pipeline stops synthesizing.
        """
        if not self._streaming_enabled():
            return None, None
        player = self._get_player(pipe)
        generation = player.generation
        return player, (lambda clip, g=generation: player.enqueue(clip, generation=g))

    def _on_player_state(self, state: str) -> None:
        """GUI thread: the player began or finished speaking."""
        if state == "playing":
            if self._voice_state in ("thinking", "idle"):
                self._set_voice_state("speaking")
            return
        if self._interrupted:  # Stop / barge-in already moved the machine on
            self._interrupted = False
            return
        if self._voice_state == "speaking":
            self._write_voice_log("played reply (streamed)")
            self._set_voice_state("idle")
            self._voice_turn_finished()

    def _speak_reply(self, path=None) -> None:
        path = Path(path) if path is not None else reply_path()
        if not path.is_file():
            self._set_voice_state("idle")
            self._voice_turn_finished()
            return
        self._interrupted = False
        if self._pipeline is not None and self._streaming_enabled():
            # Same player as streamed turns, so Stop and the echo guard cover it.
            try:
                from .io import read_wav

                clip = read_wav(path, target_rate=24000)
                player = self._get_player(self._pipeline)
                self._set_voice_state("speaking")
                self._write_voice_log(f"voice: playing {path.name} (player)")
                player.play(clip)
                return
            except Exception as exc:  # noqa: BLE001 - fall back to afplay below
                self.log.write(f"player failed, using afplay: {type(exc).__name__}: {exc}")
        self._set_voice_state("speaking")
        self._write_voice_log(f"voice: playing {path.name}")
        self._run_bg(
            lambda: play_wav(path, proc_holder=self._play_holder),
            self._played,
            label="afplay",
        )

    def _stop_playback(self) -> None:
        """Kill afplay right now (Stop button and barge-in both come here)."""
        running = bool(self._play_holder)
        self._stop_epoch += 1
        player = self._player
        if player is not None:
            # Always stop: this bumps the generation, so a sentence that is
            # still being made (state "thinking") is rejected when it arrives.
            was_playing = player.is_playing
            player.stop()  # instant: the next audio block (about 20 ms) is silence
            running = running or was_playing
        if running:
            for proc in list(self._play_holder):
                try:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                except Exception:  # noqa: BLE001 - a dead process is the goal
                    pass
            self._play_holder.clear()
        if running or self._voice_state == "speaking":
            self._interrupted = True
            self._write_voice_log("voice: playback stopped")
        if hasattr(self, "voice_level"):
            self.voice_level.set_level(0.0, -120.0, "idle")
        self._set_voice_state("idle")

    def _played(self, result) -> None:
        code, detail = result
        if code == 0:
            self._write_voice_log("played reply (afplay exit 0)")
        elif self._interrupted:
            self._write_voice_log("playback interrupted (afplay killed)")
        else:
            self._write_voice_log(f"afplay failed (exit {code}): {detail}")
        if self._interrupted:
            # A barge-in already moved the state machine to listening.
            self._interrupted = False
            return
        self._set_voice_state("idle")
        self._voice_turn_finished()

    def _voice_turn_finished(self) -> None:
        if self._hands_free and self._voice_state == "idle":
            self._start_handsfree_countdown()

    def _start_handsfree_countdown(self) -> None:
        if not self._hands_free:
            return
        self._handsfree_left = HANDS_FREE_COUNTDOWN_S
        self._handsfree_timer.start()
        self._paint_handsfree_countdown()

    def _paint_handsfree_countdown(self) -> None:
        text = i18n.t("voice.hands_free_in", self.language).format(
            s=max(1, int(self._handsfree_left))
        )
        if hasattr(self, "voice_state_label"):
            self.voice_state_label.setText(text)
        if hasattr(self, "voice_hint"):
            self.voice_hint.setText(i18n.t("voice.hands_free_hint", self.language))
        if hasattr(self, "talk_label"):
            self.talk_label.setText(text)

    def _handsfree_tick(self) -> None:
        self._handsfree_left -= 1
        if self._handsfree_left <= 0:
            guard = self._echo_guard()
            if guard is not None and guard.active:
                # Still speaking or inside the echo tail: listening now would
                # hear our own voice. Look again in a second.
                self._handsfree_left = 1
                self._write_voice_log("voice: hands-free waiting for the echo tail")
                return
            self._handsfree_timer.stop()
            self._handsfree_left = 0
            # Automated start: a quiet room must not produce a chat bubble.
            self._begin_listening(user_initiated=False)
            return
        self._paint_handsfree_countdown()

    def _stop_voice(self) -> None:
        """Stop/Interrupt: kill playback and listening, back to idle."""
        pipe = self._pipeline
        if pipe is not None:  # also end a turn still thinking on another thread (Lane W1)
            try:
                pipe.cancel_turn()
            except Exception as exc:  # noqa: BLE001 - Stop always stops
                self.log.write(f"stop: cancel_turn failed: {type(exc).__name__}: {exc}")
        if self._haru_settings is not None and self._haru_settings.enabled:
            if self._haru_session is not None or self._haru_audio_started:
                self._haru_stop(user_initiated=True)
                return
        self._handsfree_timer.stop()
        self._handsfree_left = 0
        was_speaking = self._voice_state == "speaking"
        if self._voice_state == "thinking":
            # Stop while the reply is still being made: abandon the turn so a
            # late result is dropped and cannot flip the UI to "speaking".
            self._turn_abandoned = True
            self._turn_timer.stop()
        self._stop_playback()
        self._listen_timer.stop()
        self._auto_stop.stop()
        if self._mic_recording:
            try:
                self.recorder.stop()
            except Exception:  # noqa: BLE001 - the stream is being thrown away
                pass
            self._mic_recording = False
        self._mic_latched = False
        self._talk_turn = None
        self._set_voice_state("idle")
        if hasattr(self, "voice_level"):
            self.voice_level.set_level(0.0, -120.0, "idle")
        self.chat_status.setText(i18n.t("voice.stop", self.language))
        self._write_voice_log(
            "voice: stopped by the user" + (" (playback killed)" if was_speaking else "")
        )

    # -- Haru-4B pilot (opt-in, off by default) ---------------------------
    # The helper process owns the model; this window owns 24 kHz capture and
    # playback. Splash is unloaded for the session (the spike's coexistence
    # NO-GO) and restored in every teardown path. If the helper is missing,
    # crashes or trips the resource guard, the user's tap falls through to
    # the standard PTT pipeline with a clear system bubble.

    def _load_haru_settings(self) -> None:
        try:
            settings = settings_from_config(self.data.cfg().raw)
        except Exception as exc:  # noqa: BLE001 - a bad block must not kill the UI
            self._haru_settings = None
            self.log.write(f"haru: config could not be read: {exc}")
            return
        self._haru_settings = settings
        if not settings.enabled:
            self.log.write("haru: pilot disabled (app.haru.enabled=false)")
            return
        # Create the pump timer even when misconfigured: a tap must be able
        # to fail over to the standard pipeline through the same path.
        self._haru_timer = QTimer(self)
        self._haru_timer.setInterval(50)
        self._haru_timer.timeout.connect(self._haru_pump)
        self._haru_timer.start()
        problems = settings.problems()
        if problems:
            self.log.write("haru: pilot enabled but misconfigured: " + "; ".join(problems))
            return
        self.log.write(
            f"haru: pilot enabled model={settings.model_path} loader={settings.loader} "
            f"endpoint={settings.host}:{settings.port} splash={settings.splash_action}"
        )

    def _haru_start(
        self,
        *,
        initial_clip=None,
        user_initiated: bool = True,
    ) -> None:
        """Start (or restart) the helper and a duplex session; async."""
        settings = self._haru_settings
        if settings is None or not settings.enabled:
            return
        if self._haru_session is not None or self._haru_audio_started:
            return
        problems = settings.problems()
        if problems:
            self._haru_fail("config_invalid", "; ".join(problems), user_initiated=user_initiated)
            return
        self._haru_failing = False
        self._haru_user_initiated = bool(user_initiated)
        self._haru_last_log = time.monotonic()
        self._set_voice_state(
            "thinking",
            i18n.t("voice.haru_loading", self.language),
            hint=i18n.t("voice.haru_loading_hint", self.language),
        )
        self.chat_status.setText(i18n.t("voice.haru_loading", self.language))
        self._write_voice_log(
            f"haru: start (user={bool(user_initiated)}, "
            f"initial_clip={'yes' if initial_clip is not None else 'no'})"
        )
        if self._haru_timer is not None and not self._haru_timer.isActive():
            self._haru_timer.start()

        initial = None
        if initial_clip is not None:
            import numpy as np

            initial = np.asarray(initial_clip, dtype=np.float32).reshape(-1)
            if initial.size == 0:
                initial = None

        def work():
            splash = SplashController(
                action=settings.splash_action,
                relaunch=settings.splash_relaunch,
                logger=self.log.write,
            )
            try:
                helper_proc, note = self._ensure_helper(settings)
                self.log.write(f"haru: helper: {note}")
                if helper_proc is not None:
                    self._haru_proc = helper_proc
                if helper_proc is None and note != "existing":
                    return (
                        "error",
                        f"harud is not running on {settings.host}:{settings.port} "
                        f"({note}); start it or set app.haru.auto_start: true",
                        None,
                        splash,
                    )
                if settings.splash_action == "quit":
                    result = splash.stop()
                    self.log.write(f"haru: splash unload: {result.message}")
                    if not result.ok:
                        return ("error", f"could not unload Splash: {result.message}", None, splash)
                client = HaruClient(
                    settings.host,
                    settings.port,
                    timeout_s=3.0,
                    start_timeout_s=settings.timeout_s,
                )
                try:
                    client.connect()
                except HaruError as exc:
                    restore = splash.restore()
                    self.log.write(f"haru: connect failed: {exc}; splash restore: {restore.message}")
                    return ("error", str(exc), None, splash)
                session = HaruSession(
                    client,
                    on_text=self._haru_on_text,
                    on_audio=self._haru_on_audio,
                    on_state=self._haru_on_state,
                    on_error=self._haru_on_error,
                    max_process_rss_mb=settings.max_process_rss_mb,
                    logger=self.log.write,
                )
                try:
                    session.begin(str(settings.card_path), str(settings.reference_path))
                except HaruError as exc:
                    client.close()
                    restore = splash.restore()
                    self.log.write(f"haru: start failed: {exc}; splash restore: {restore.message}")
                    return ("error", str(exc), None, splash)
                if initial is not None:
                    session.push_audio(initial)
                return ("ok", session, client, splash)
            except Exception as exc:  # noqa: BLE001 - a start bug is a pilot failure, not a crash
                self.log.write(f"haru: start worker failed: {type(exc).__name__}: {exc}")
                try:
                    splash.restore()
                except Exception:  # noqa: BLE001 - best effort
                    pass
                return ("error", f"{type(exc).__name__}: {exc}", None, splash)

        self._run_bg(
            work,
            lambda payload: self._haru_started(payload, user_initiated),
            label="haru-start",
        )

    def _ensure_helper(self, settings: HaruSettings) -> tuple[object | None, str]:
        """Return (process_or_None, note); start harud when auto_start allows.

        The helper binds its socket before it loads the model, so a short
        poll for the port is enough; the model load happens on the first
        session start and is reported by the app's "Loading Haru" state.
        """
        if helper_running(settings.port, settings.host):
            return None, "existing"
        if not settings.auto_start:
            return None, "auto_start is false"
        log_path = settings.log_dir_path / "harud.log"
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._haru_log_fh = open(log_path, "ab", buffering=0)
        except Exception:  # noqa: BLE001 - logging must not block startup
            self._haru_log_fh = None
            log_path = None
        cmd = settings.launch_command()
        self.log.write("haru: spawning: " + " ".join(cmd))
        try:
            proc = subprocess.Popen(
                cmd,
                env=settings.environment(),
                stdout=self._haru_log_fh if self._haru_log_fh is not None else subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except Exception as exc:  # noqa: BLE001 - missing interpreter etc.
            if self._haru_log_fh is not None:
                try:
                    self._haru_log_fh.close()
                except Exception:  # noqa: BLE001
                    pass
                self._haru_log_fh = None
            return None, f"could not start the helper: {exc}"
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if helper_running(settings.port, settings.host):
                return proc, f"started on {settings.host}:{settings.port}" + (
                    f" (log {log_path})" if log_path else ""
                )
            if proc.poll() is not None:
                return proc, f"exited with code {proc.returncode}" + (
                    f" (log {log_path})" if log_path else ""
                )
            time.sleep(0.1)
        return proc, f"started but the port is not open yet (log {log_path})" if log_path else "started but the port is not open yet"

    def _haru_started(self, payload, user_initiated: bool) -> None:
        if not payload or payload[0] != "ok":
            message = payload[1] if payload and len(payload) > 1 else "unknown start failure"
            splash = payload[3] if payload and len(payload) > 3 else None
            if splash is not None:
                restore = splash.restore()
                self.log.write(f"haru: splash restore after failed start: {restore.message}")
                self._haru_splash = None
            self._haru_timer.stop()
            self._haru_fail(
                "haru_start_failed",
                message,
                user_initiated=user_initiated,
                splash=None,
            )
            return
        _kind, session, client, splash = payload
        self._haru_session = session
        self._haru_client = client
        self._haru_splash = splash
        self._haru_audio_started = False
        self._haru_live_text = ""
        self._haru_reason_filter = None
        self._haru_live_row = None
        self._haru_live_label = None
        self._haru_failing = False
        if self._haru_timer is not None:
            self._haru_timer.start()
        self.log.write("haru: helper connected; waiting for model ready")

    def _haru_on_state(self, state: HaruState) -> None:
        if state is HaruState.STARTING:
            self._set_voice_state(
                "thinking",
                i18n.t("voice.haru_loading", self.language),
                hint=i18n.t("voice.haru_loading_hint", self.language),
            )
            return
        if state is HaruState.LISTENING:
            if not self._haru_audio_started:
                self._haru_start_audio()
            self._set_voice_state(
                "listening",
                i18n.t("voice.haru_listening", self.language),
                hint=i18n.t("voice.haru_listening_hint", self.language),
            )
            self.chat_status.setText(i18n.t("voice.haru_listening", self.language))
            return
        if state is HaruState.SPEAKING:
            self._set_voice_state(
                "speaking",
                i18n.t("voice.haru_speaking", self.language),
                hint=i18n.t("voice.haru_speaking_hint", self.language),
            )
            return
        if state is HaruState.ERROR:
            self._haru_on_error("haru_error", "session reported an error state")
            return
        if state is HaruState.IDLE:
            if self._haru_stopping:
                return
            self._haru_after_stop(
                reason="helper ended the session",
                user_initiated=self._haru_user_initiated,
                restore_splash=True,
            )

    def _haru_start_audio(self) -> None:
        if self._haru_audio_started:
            return
        try:
            self._haru_player = SounddevicePlayer(logger=self.log.write)
            self._haru_capture = SounddeviceCapture(
                device=self._input_device,
                on_block=self._haru_session.push_audio if self._haru_session is not None else (lambda _b: None),
                logger=self.log.write,
            )
            self._haru_player.start()
            self._haru_capture.start()
            self._haru_audio_started = True
            self.log.write(
                "haru: audio devices running "
                f"(capture {self._haru_capture.actual_rate} Hz, "
                f"playback {self._haru_player.actual_rate} Hz)"
            )
        except Exception as exc:  # noqa: BLE001 - no device / no permission / no 24k
            self._haru_on_error("audio_error", f"could not open audio devices: {exc}")

    def _haru_on_audio(self, audio) -> None:
        player = self._haru_player
        if player is not None:
            player.push(audio)

    def _haru_on_text(self, text: str) -> None:
        chunk = str(text or "")
        if not chunk:
            return
        # Reasoning/thinking blocks are filtered incrementally so the live
        # bubble, the transcript and the history never show them (row 2327).
        if self._haru_reason_filter is None:
            self._haru_reason_filter = ReasoningFilter()
        clean = self._haru_reason_filter.feed(chunk)
        if not clean:
            return
        self._haru_live_text += clean
        if self._haru_live_row is None:
            row, body = self._bubble("assistant", "")
            self.transcript_layout.insertWidget(self.transcript_layout.count() - 1, row)
            self._haru_live_row = row
            self._haru_live_label = body
        if self._haru_live_label is not None:
            self._haru_live_label.setText(self._haru_live_text)
        self._scroll_to_end()
        self._write_voice_log(f"haru: chunk ({len(str(chunk))} characters)")

    def _haru_on_error(self, code: str, message: str) -> None:
        self._write_voice_log(f"haru: error {code}")
        self._haru_fail(code, message, user_initiated=self._haru_user_initiated)

    def _haru_pump(self) -> None:
        session = self._haru_session
        if session is None:
            return
        try:
            session.pump(timeout_s=0.05)
        except HaruError as exc:
            self._haru_fail(
                getattr(exc, "code", "haru_error"),
                str(exc),
                user_initiated=self._haru_user_initiated,
            )
            return
        now = time.monotonic()
        if now - self._haru_last_log >= 5.0:
            self._haru_last_log = now
            metrics = session.metrics.as_dict()
            self.log.write(
                "haru: "
                f"state={metrics['state']} first_audio={metrics['first_audio_s']}s "
                f"frames={metrics['received_frames']} dropped={metrics['dropped_frames']} "
                f"rss={metrics['rss_mb']}MB peak={metrics['peak_mb']}MB "
                f"step_p95~={metrics['last_step_ms']}ms"
            )
        if session.state is HaruState.ERROR:
            self._haru_fail(
                "haru_error",
                session.metrics.last_error or "session in error state",
                user_initiated=self._haru_user_initiated,
            )

    def _haru_finalize(self) -> None:
        if self._haru_reason_filter is not None:
            tail = self._haru_reason_filter.finish()
            self._haru_reason_filter = None
            if tail:
                self._haru_live_text += tail
        # One clean copy for the bubble, history and log (row 2327).
        self._haru_live_text = public_reply_text(self._haru_live_text)
        if self._haru_live_row is not None and self._haru_live_label is not None:
            self._haru_live_label.setText(self._haru_live_text)
            if self._haru_live_text.strip():
                self.history.append({"role": "assistant", "content": self._haru_live_text})
                self._write_voice_log(f"haru: reply: {len(self._haru_live_text)} characters")
            else:
                row, self._haru_live_row = self._haru_live_row, None
                self._haru_live_label = None
                row.setParent(None)
                row.deleteLater()
        self._haru_live_text = ""

    def _haru_stop_audio(self) -> None:
        if self._haru_capture is not None:
            try:
                self._haru_capture.stop()
            except Exception:  # noqa: BLE001 - teardown must not raise
                pass
            self._haru_capture = None
        if self._haru_player is not None:
            try:
                self._haru_player.stop()
                self._haru_player.clear()
            except Exception:  # noqa: BLE001 - teardown must not raise
                pass
            self._haru_player = None
        self._haru_audio_started = False

    def _haru_after_stop(
        self,
        *,
        reason: str,
        user_initiated: bool,
        restore_splash: bool,
    ) -> None:
        self._haru_timer.stop()
        self._haru_stop_audio()
        session = self._haru_session
        metrics = session.metrics.as_dict() if session is not None else {}
        self._haru_session = None
        self._haru_client = None
        if restore_splash and self._haru_splash is not None:
            result = self._haru_splash.restore()
            self.log.write(f"haru: splash restore: {result.message}")
            if not result.ok:
                self.show_banner(
                    i18n.t("voice.haru_splash_restore_failed", self.language), bad=True
                )
            self._haru_splash = None
        self._haru_finalize()
        self._set_voice_state("idle")
        if metrics:
            self.log.write(f"haru: {reason} metrics={metrics}")
            self.chat_status.setText(i18n.t("voice.haru_stopped", self.language))
        else:
            self.chat_status.setText("")
        self._haru_failing = False

    def _haru_fail(
        self,
        code: str,
        message: str,
        *,
        user_initiated: bool | None = None,
        splash: SplashController | None = None,
    ) -> None:
        if self._haru_stopping:
            return
        if user_initiated is None:
            user_initiated = self._haru_user_initiated
        self._haru_failing = True
        self._write_voice_log(f"haru: failure ({code})")
        self._haru_stopping = True
        try:
            session = self._haru_session
            if session is not None:
                session.stop()  # emits IDLE; _haru_on_idle returns while stopping
            if splash is not None:
                self._haru_splash = splash
            self._haru_after_stop(
                reason=f"failure {code}: {message}",
                user_initiated=bool(user_initiated),
                restore_splash=True,
            )
        finally:
            self._haru_stopping = False

        text_key = "voice.haru_resource" if code == "resource_guard" else "voice.haru_fallback"
        text = i18n.t(text_key, self.language).format(reason=message)
        self._append_chat("system", text)
        self._set_status(text)  # the helper's message stays out of voice.log
        self._append_voice_log(i18n.t(text_key, self.language).format(reason=code))
        if user_initiated and self._running:
            # The tap still does something: the standard PTT pipeline.
            self._wake_paused = False  # an earlier wake-start failure must not stay
            self._begin_listening(user_initiated=True)
        elif not user_initiated:
            # A wake-triggered start failed: pause the always-on loop so it
            # does not spin, and let the user tap (PTT fallback) to retry.
            self._wake_paused = True

    def _haru_stop(self, user_initiated: bool = True) -> None:
        if self._haru_session is None and not self._haru_audio_started:
            self._set_voice_state("idle")
            return
        self._haru_user_initiated = bool(user_initiated)
        self._haru_stopping = True
        try:
            session = self._haru_session
            if session is not None:
                session.stop()  # IDLE -> _haru_on_idle returns while stopping
            self._haru_after_stop(
                reason="user stopped",
                user_initiated=bool(user_initiated),
                restore_splash=True,
            )
        finally:
            self._haru_stopping = False
        self._wake_paused = False

    def _on_turn_timeout(self) -> None:
        """A turn exceeded TURN_TIMEOUT_S: cancel it instead of hanging forever."""
        self._turn_abandoned = True
        self._talk_turn = None
        self.log.write(f"voice: turn exceeded {TURN_TIMEOUT_S:.0f}s - cancelled")
        self._write_voice_log(f"voice: turn exceeded {TURN_TIMEOUT_S:.0f}s - cancelled")
        self._set_voice_state("idle")
        message = i18n.t("voice.timeout", self.language)
        self.chat_status.setText(message)
        self._append_chat("system", message)
        self._voice_turn_finished()

    def _auto_stop_recording(self) -> None:
        """Watchdog for a turn that never goes quiet (max_seconds in config)."""
        if self._voice_state == "listening":
            self._finish_listening()

    def _set_mic_idle(self) -> None:
        self._mic_recording = False
        self._mic_latched = False
        self._mic_release_stop = False
        self._auto_stop.stop()
        self._pulse_on = False
        self._set_voice_state("idle")

    # -- voice pipeline + wake word ---------------------------------------

    def _get_pipeline(self):
        with self._pipeline_lock:
            if self._pipeline is not None:
                return self._pipeline
            if self._pipeline_error:
                raise RuntimeError(self._pipeline_error)
            from .pipeline import VoicePipeline

            try:
                self._pipeline = VoicePipeline.from_config(
                    self.data.cfg(),
                    logger=self._pipeline_log,
                    llm_notice=self._notify_llm_offline,
                )
                # Row 2598: the typed chat path shares the same router (so a
                # down local model also falls back there, and reports which
                # profile answered in its reply metadata).
                if getattr(self._pipeline, "llm_router", None) is not None:
                    self.data.llm_router = self._pipeline.llm_router
                # Barge-in goes through the window: dock -> listening, the
                # interrupted bubble is marked, then the new turn runs.
                if getattr(self._pipeline, "barge_in", False):
                    self._pipeline.attach_barge_in(
                        handler=self._on_barge_in_turn, auto_turn=False
                    )
                registry = getattr(self._pipeline, "tool_registry", None)
                if registry is not None:  # record each tool call for the trace cards
                    self._pipeline.tool_registry = self.trace.wrap(registry)
                self._wire_pipeline_hooks(self._pipeline)
            except Exception as exc:  # noqa: BLE001 - shown in the window
                self._pipeline_error = f"{type(exc).__name__}: {exc}"
                raise
            return self._pipeline

    # -- Lane W1 hooks: spoken stop, turn cancel, spoken volume confirmation ----------

    def _wire_pipeline_hooks(self, pipe) -> None:
        pipe.stop_hook = self._stop_hook_threadsafe
        self._early = self._build_early(pipe)
        fast = getattr(pipe, "fast_path", None)
        if fast is not None:
            fast.confirm = self._fast_path_confirm  # no callback = volume is refused, never skipped
        # Tool writes (calendar_add_event, add_schedule, delete_task, ...) need the
        # same on-screen yes. The registry reads `confirm` at call time; the trace
        # wrapper delegates attribute reads, but handlers close over the inner one.
        registry = getattr(pipe, "tool_registry", None)
        inner = getattr(registry, "_inner", registry)
        if inner is not None:
            try:
                inner.confirm = self._tool_confirm
            except Exception:  # noqa: BLE001 - a read-only registry needs no dialog
                pass

    def _build_early(self, pipe):
        """mic.EarlyStt for the recorder, or None (flag off, or no transcribe_clip on this pipeline)."""
        transcribe = getattr(pipe, "transcribe_clip", None)
        if not callable(transcribe):
            return None
        try:
            raw = self.store.merged()
            ep = mic.Endpointer.from_config(raw, logger=self.log.write)
            return mic.EarlyStt.from_config(raw, ep, transcribe)
        except Exception as exc:  # noqa: BLE001 - early STT is an optimisation, never a blocker
            self.log.write(f"early stt unavailable: {type(exc).__name__}: {exc}")
            return None

    def _early_begin(self) -> None:
        """A listening turn starts: forget the last turn's snapshot (only when the pipeline is up)."""
        early = self._early if self._pipeline is not None else None
        self._early_active = early is not None
        if early is not None:
            try:
                early.reset()
            except Exception:  # noqa: BLE001
                self._early_active = False

    def _feed_early(self) -> None:
        """Give the recorder's new blocks to EarlyStt (UI timer; a failure just turns it off for the turn)."""
        early = self._early
        if not self._early_active or early is None:
            return
        try:
            for block in self.recorder.unfed_blocks():
                early.feed(block)
        except Exception as exc:  # noqa: BLE001
            self._early_active = False
            self.log.write(f"early stt: stopped for this turn ({type(exc).__name__}: {exc})")

    def _stop_hook_threadsafe(self) -> None:
        """The pipeline calls this from the voice thread when it hears "stop": stop on the UI thread."""
        self._ks_call.call.emit(self._stop_playback)

    def _fast_path_confirm(self, action: str, detail: str) -> bool:
        """The on-screen OK for a spoken volume change. Runs the existing dialog on the UI thread and
        waits for the answer; no answer in CONFIRM_TIMEOUT_S, or any error, means no."""
        title = i18n.t("fastpath.confirm_title", self.language)
        text = i18n.t("fastpath.confirm_text", self.language).format(detail=detail)
        return self._ask_confirm(title, text)

    def _tool_confirm(self, action: str, detail: str) -> bool:
        """The on-screen OK for a calendar event (P3-13).

        ``detail`` is the tool's own plain-English preview; the model never
        supplies the answer. Other tool writes keep their previous fail-closed
        behaviour until their own lane wires a dialog. Same UI thread + timeout
        rule as the volume dialog.
        """
        if action not in ("calendar_add_event", "skill_enable", "skill_disable", "forget_fact"):
            return False
        return self._ask_confirm(self._t("agent.confirm.title"), detail)

    def _ask_confirm(self, title: str, text: str) -> bool:
        """Show ``title``/``text`` on the UI thread and wait; anything but OK is no."""
        if threading.current_thread() is threading.main_thread():
            try:
                return bool(self._confirm(title, text))
            except Exception:  # noqa: BLE001 - a broken dialog never runs the action
                return False
        done = threading.Event()
        answer: list[bool] = []

        def ask() -> None:
            try:
                answer.append(bool(self._confirm(title, text)))
            except Exception:  # noqa: BLE001
                answer.append(False)
            finally:
                done.set()

        self._ks_call.call.emit(ask)
        if not done.wait(CONFIRM_TIMEOUT_S):
            return False
        return bool(answer and answer[0])

    def _start_wake_thread(self) -> None:
        """Always-on "hey jarvis": the loop runs until the app quits.

        Dipesh: "mujhe mic button pe click kyun karna pade — detect hoke start
        ho jana chahiye." So nothing here may end the thread: every window is
        either a wake hit (turn) or "listening again", and every failure is
        logged with its traceback and retried after a 1 s backoff.
        """
        if self._wake_thread is not None and self._wake_thread.is_alive():
            return
        self._wake_stop = threading.Event()

        def loop() -> None:
            thread_name = threading.current_thread().name
            try:
                self._wake_loop(thread_name)
            except BaseException:  # noqa: BLE001 - a thread of ours must outlive any bug
                detail = traceback.format_exc()
                self.log.write(f"wake loop died:\n{detail}")
                self.bridge.failed.emit("wake", detail.strip().splitlines()[-1])
                self.bridge.status.emit("wake loop died - see app.log")
            finally:
                self.bridge.status.emit('wake word stopped')

        self._wake_thread = threading.Thread(target=loop, name="wake", daemon=True)
        self._wake_thread.start()

    def _wake_loop(self, thread_name: str) -> None:
        try:
            if self._haru_settings is not None and self._haru_settings.enabled:
                # Haru owns the voice path: build only the wake stage so the
                # pipeline's STT/TTS/LLM are not loaded during a session.
                from .stages import build_wake

                class _WakeOnly:
                    def __init__(self, wake):
                        self.wake = wake

                pipe = _WakeOnly(build_wake(self.data.cfg()))
            else:
                pipe = self._get_pipeline()
        except Exception as exc:  # noqa: BLE001
            self.log.write(f"wake: pipeline unavailable: {exc}")
            self.bridge.failed.emit("wake", f"voice pipeline unavailable: {exc}")
            self.bridge.status.emit("wake word off (pipeline unavailable)")
            return
        self.log.write(
            f"wake: loop started (model={type(pipe.wake).__name__}, "
            f"threshold={getattr(pipe.wake, 'threshold', 0.0):.2f})"
        )
        # Row 2598: every capture in this loop must be abortable on shutdown
        # (50 ms stream abort, not a 1 s window tail).
        try:
            if hasattr(pipe, "wake") and pipe.wake is not None:
                pipe.wake.stop_event = self._wake_capture_stop
                pipe.wake.log_fn = self.log.write
        except Exception:  # noqa: BLE001 - a wake stage that refuses plumbing
            self.log.write("wake: stop-event plumbing unavailable")
        self.bridge.status.emit('listening for "hey jarvis"')
        while self._running and not self._wake_stop.is_set():
            try:
                if self._wake_paused or self._talk_busy():
                    time.sleep(0.2)
                    continue
                if not self._wake_loop_wanted():
                    # PTT or name-gated mode: stay alive but keep the mic closed.
                    self._wake_stop.wait(0.5)
                    continue
                self._wake_one_turn(pipe)
                # Row 2598: a quiet turn may ask for a backoff before the next
                # window (a wait, not a busy spin); Stop still interrupts it.
                delay = float(getattr(self, "_wake_backoff_s", 0.0) or 0.0)
                self._wake_backoff_s = 0.0
                if delay:
                    self._wake_stop.wait(delay)
            except BaseException as exc:  # noqa: BLE001 - log + retry, never exit
                detail = traceback.format_exc()
                self.log.write(f"wake: iteration failed, retrying in 1s:\n{detail}")
                self.bridge.voice.emit(
                    "wake loop error (details in app.log); listening again"
                )
                self._wake_stop.wait(1.0)
        self.log.write("wake: loop stopped (app quitting)")

    # ---------- row 2598: mic recovery, barge-in wiring, LLM offline notice ----------

    def _mic_failed(self, exc: Exception) -> float:
        """Record a mic failure, back off, and tell the dock. Returns the delay.

        Uses the guarded dock hooks (set_voice_state / set_voice_notice); when
        they are absent the log still gets one line and the wake loop backs off.
        """
        delay = self._mic_recovery.failed(f"{type(exc).__name__}: {exc}")
        self.log.write(self._mic_recovery.notice())

        def on_ui() -> None:
            self._set_voice_state("idle")
            self._show_problem(str(exc), "mic", kind="mic")

        self._ks_call.call.emit(on_ui)  # H4: the wake thread must not touch widgets
        self.bridge.voice.emit(f"microphone unavailable; retrying in {int(delay)}s")
        return delay

    def _mic_ok(self) -> None:
        """A capture worked: end the outage (notice away, barge-in re-armed)."""
        if not self._mic_recovery.opened(self._input_device, mic.describe_device(self._input_device)):
            return

        def on_ui() -> None:
            self._notify_voice_notice("")
            if self._problem and self._problem[0] == "mic":
                self._clear_problem()
            self._reattach_barge_in()

        self._ks_call.call.emit(on_ui)  # may run on the wake thread

    def _talk_busy(self) -> bool:
        """Talk is recording, or that turn is still being worked on: no wake window then."""
        recording = self._mic_recording and self._voice_state == "listening"
        return recording or self._talk_turn is not None

    def _reattach_barge_in(self) -> None:
        """Re-arm barge-in after the mic recovers (it died with the capture)."""
        pipe = getattr(self, "_pipeline", None)
        if pipe is None or not getattr(pipe, "barge_in", False):
            return
        try:
            if hasattr(pipe, "start_barge_capture"):
                pipe.start_barge_capture()
        except Exception:
            self.log.write("barge-in: re-arm failed")

    def _notify_voice_notice(self, text: str) -> None:
        """Guarded dock notice: no dock API, no crash (the chat lane owns the dock)."""
        hook = self._dock_hook("set_voice_notice")
        if hook is None:
            return
        try:
            hook(text)
        except Exception:
            self.log.write("chat dock: set_voice_notice failed:\n" + traceback.format_exc())

    def _notify_llm_offline(self, text: str) -> None:
        """LLM router notice -> the same guarded dock notice (row 2598), on the UI thread."""
        self._ks_call.call.emit(lambda: self._notify_voice_notice(text))

    def _on_barge_in_turn(self, clip) -> None:
        """Barge-in: dock shows listening, the interrupted bubble is marked, the
        new turn runs in a worker (the barge thread must not block the UI).

        Called on the barge thread: everything here is handed to the UI thread (H4)."""

        def on_ui() -> None:
            self._turn_user_initiated = False  # an automated turn: quiet means quiet
            self._interrupted = True
            self._set_voice_state("listening")
            self._mark_interrupted_bubble()
            try:
                pipe = self._get_pipeline()
            except Exception as exc:
                self.log.write(f"barge-in: pipeline unavailable: {exc}")
                return
            if pipe is None:
                return

            def work():
                player, sink = self._turn_sink(pipe)
                try:
                    return pipe.run_clip(clip, reply_path(), chunk_sink=sink, quiet=True)
                finally:
                    if player is not None:
                        player.end_turn()

            self._run_bg(work, self._voice_done, label="barge-in")

        self._ks_call.call.emit(on_ui)

    def _mark_interrupted_bubble(self) -> None:
        """Mark the assistant bubble the user just interrupted, if the dock has
        that API (guarded: the chat lane owns the dock)."""
        hook = self._dock_hook("mark_interrupted")
        if hook is None:
            return
        try:
            hook()
        except Exception:
            self.log.write("chat dock: mark_interrupted failed:\n" + traceback.format_exc())

    def _note_quiet_result(self, result) -> None:
        """Row 2598: a quiet turn (silence / empty / too-short) - one debug line.

        No bubble, no "no answer", no error line: the window re-arms (or the
        wake loop applies the backoff). The dock keeps its last voice state.
        """
        self.log.write(f"voice: quiet turn ({result.reason or 'no_speech'}); no bubble")
        if getattr(self, "_voice_state", "idle") in ("listening", "thinking"):
            self._set_voice_state("idle")  # M6: a quiet barge-in must not leave "listening" on screen
        if getattr(self, "_turn_user_initiated", True):
            self._voice_turn_finished()
        else:
            self._rearm_after_empty(result.reason or "no_speech")

    def _rearm_after_empty(self, reason: str) -> None:
        """Hands-free after an empty capture: re-arm, back off, or leave it to the wake word (H3)."""
        action, delay = self._voice_governor.note_empty(reason)
        if action == "wake":
            return
        self._voice_turn_finished()
        if action == "backoff" and self._handsfree_timer.isActive():
            self._handsfree_left = max(self._handsfree_left, int(delay))
            self._paint_handsfree_countdown()

    def _wake_listening(self) -> bool:
        """True when the always-on wake loop is really running."""
        thread = getattr(self, "_wake_thread", None)
        return thread is not None and thread.is_alive() and self._wake_loop_wanted()

    def _wake_status_label(self) -> str:
        """Human label for the status line: the active wake phrase."""
        if self._wake_mode_now() == "name":
            name = str(get_path(self.store.merged(), "app.name", "Jarvis"))
            return f"your name ({name})"
        return '"hey jarvis"'

    def _wake_one_turn(self, pipe) -> None:
        """One wake window: detect, then run the full turn, then listen again."""
        from .voice_loop import is_mic_failure

        self.bridge.voice.emit(f"Listening for {self._wake_status_label()}…")
        talk = getattr(self, "_talk_gen", 0)
        try:
            clip = pipe.wake.capture_utterance(mode="mic")
        except Exception as exc:  # noqa: BLE001 - WakeError = "no wake in window"
            if is_mic_failure(exc):
                # Row 2598: the device is gone or stalled - reopen with backoff
                # and tell the dock, instead of looping once a second.
                self._wake_backoff_s = self._mic_failed(exc)
                return
            if type(exc).__name__.startswith("Wake"):  # it listened: only the word was missing
                self._mic_ok()
            self.bridge.voice.emit(
                f"no wake word in this window; listening again ({type(exc).__name__})"
            )
            self._wake_stop.wait(1.0)
            return
        self._mic_ok()
        if getattr(self, "_talk_gen", 0) != talk or (hasattr(self, "_talk_busy") and self._talk_busy()):
            self.log.write("wake: Talk was used during this window; wake hit dropped")
            return
        if self._haru_settings is not None and self._haru_settings.enabled:
            # Wake word starts the duplex session with the wake clip as the
            # first user audio; the session then stays open (duplex) and the
            # always-on loop pauses until the user stops it.
            import numpy as np

            samples = np.asarray(getattr(clip, "samples", []), dtype=np.float32)
            initial = None
            if samples.size:
                rate = int(getattr(clip, "sample_rate", 16000) or 16000)
                initial = samples if rate == 24000 else resample_linear(samples, rate, 24000)
            self._wake_paused = True
            # Haru paints widgets and starts a timer: both belong to the GUI thread.
            self._ks_call.call.emit(
                lambda: self._haru_start(initial_clip=initial, user_initiated=False)
            )
            return
        try:
            import numpy as np

            samples = np.asarray(getattr(clip, "samples", []), dtype=np.float32)
            if samples.size:
                self._last_capture_peak = float(
                    min(1.0, float(np.max(np.abs(np.nan_to_num(samples)))))
                )
        except Exception:  # noqa: BLE001 - the meter is optional
            pass
        event = getattr(pipe.wake, "last_event", None)
        score = getattr(event, "score", None)
        self.bridge.voice.emit(
            "wake word detected "
            + (f"(score {score:.2f} > {getattr(pipe.wake, 'threshold', 0.0):.2f})"
               if isinstance(score, (int, float))
               else "(no score on this stage)")
            + "; transcribing…"
        )
        self.bridge.status.emit("heard you - thinking…")
        player, sink = self._turn_sink(pipe)
        try:
            result = pipe.run_clip(clip, reply_path(), chunk_sink=sink, quiet=True)
        except Exception as exc:  # noqa: BLE001 - stage errors are normal here
            if is_mic_failure(exc):
                self._wake_backoff_s = self._mic_failed(exc)
                return
            self.log.write(f"wake turn failed: {type(exc).__name__}: {exc}")
            if not _is_quiet_turn_error(exc):  # our own voice, a stop word, a cancel: stay quiet
                # a name-gate error quotes what it heard
                shown = type(exc).__name__ if "Wake" in type(exc).__name__ else exc
                self.bridge.voice.emit(f"voice error: {shown}; listening again")
            self._wake_stop.wait(0.5)
            return
        finally:
            if player is not None:
                player.end_turn()
        if getattr(result, "quiet", False):
            # Row 2598: silence / empty / too-short is a quiet turn, not an
            # error: no bubble, at most one debug line, and the governor may
            # ask for backoff (or to drop back to wake-word listening).
            action, delay = self._voice_governor.note_empty(
                result.reason or "no_speech", after_wake=True
            )
            self.log.write(f"voice: quiet turn ({result.reason}); automated turn, no bubble")
            if action == "backoff":  # M5: the wake loop itself never sleeps, the wake word stays live
                self.log.write(f"voice: hands-free backing off ({int(delay)}s)")
            elif action == "wake":
                self.bridge.voice.emit("hands-free paused; listening for the wake word")
            return
        self._voice_governor.note_utterance()
        self.bridge.chat.emit("user", result.transcript_text)
        self.bridge.chat.emit("assistant", result.reply_text)
        if player is not None:
            player.wait(120.0)  # the echo guard keeps the mic closed meanwhile
            self.bridge.voice.emit("played reply (streamed)")
        else:
            code, detail = play_wav(result.output_path)
            if code == 0:
                self.bridge.voice.emit("played reply (afplay exit 0)")
            else:
                self.bridge.voice.emit(f"afplay failed (exit {code}): {detail}")
        self.bridge.voice.emit(
            f"Listening for {self._wake_status_label()}… (turn complete)"
        )

    def _start_wake_supervisor(self) -> None:
        """Restart the always-on loop if it ever stops (max 3 restarts/minute)."""
        self._wake_restarts: list[float] = []
        self._wake_supervisor = QTimer(self)
        self._wake_supervisor.setInterval(WAKE_SUPERVISE_MS)
        self._wake_supervisor.timeout.connect(self._supervise_wake)
        self._wake_supervisor.start()

    def _supervise_wake(self) -> None:
        if not self._wake_loop_wanted():
            return
        thread = self._wake_thread
        if thread is not None and thread.is_alive():
            return
        now = time.monotonic()
        self._wake_restarts = [stamp for stamp in self._wake_restarts if now - stamp < 60]
        if len(self._wake_restarts) >= WAKE_MAX_RESTARTS:
            self.log.write(
                f"wake: not alive and {WAKE_MAX_RESTARTS} restarts used in the last "
                "minute - leaving it off until the next launch"
            )
            self._wake_supervisor.stop()
            return
        self._wake_restarts.append(now)
        self.log.write("wake: thread was not alive - restarting the wake loop")
        self._wake_thread = None
        self._start_wake_thread()

    def test_wake_word(self, origin: str = "overview") -> None:
        """Record 5 s, score it with the wake model, print pass/fail + score."""
        seconds = 5.0
        threshold = float(get_path(self._effective_raw(), "wake.wake_word.threshold", 0.4) or 0.4)
        self._wake_paused = True
        button = getattr(self, "wake_test_button", None)  # the page with it may not be built
        if button is not None:
            button.setEnabled(False)
        self._set_wake_result(f"recording {seconds:.0f}s — say \"hey jarvis\" now…", ok=None)
        if origin == "settings":
            self._set_settings_status(f"recording {seconds:.0f}s — say \"hey jarvis\" now…", ok=None)

        def work():
            pipe = self._get_pipeline()
            clip = record_clip(seconds, device=self._input_device,
                               fallbacks=self._fallbacks, logger=self.log.write)
            wake = pipe.wake
            if not hasattr(wake, "max_score"):
                return 0.0, threshold, "this wake stage does not expose a score"
            return float(wake.max_score(clip)), threshold, None

        def release() -> None:
            self._wake_paused = False
            if button is not None:
                button.setEnabled(True)

        def done(result) -> None:
            score, limit, error = result
            if error:
                self._set_wake_result(error, ok=False)
                if origin == "settings":
                    self._set_settings_status(error, ok=False)
                return
            passed = score >= limit
            verdict = "PASS" if passed else "FAIL"
            detail = "detected" if passed else "not detected: say it closer, or lower the threshold"
            message = f"wake score {score:.2f} · threshold {limit:.2f} → {verdict} ({detail})"
            self._set_wake_result(message, ok=passed)
            if origin == "settings":
                self._set_settings_status(message, ok=passed)
            self.log.write(f"wake test: score={score:.2f} threshold={limit:.2f} pass={passed}")

        self._run_bg(work, done, label="wake test", always=release)

    def _set_wake_result(self, message: str, ok: bool | None) -> None:
        if not hasattr(self, "wake_result"):
            return
        self.wake_result.setText(message)
        self.wake_result.setObjectName(
            "statusOk" if ok else ("statusBad" if ok is False else "statusMuted")
        )
        repolish(self.wake_result)

    def _effective_raw(self) -> dict:
        try:
            return self.store.merged()
        except Exception:  # noqa: BLE001 - a broken config must not break the button
            return {}

    # -- microphone permission (TCC) --------------------------------------

    def _log_mic_payload(self, payload: dict) -> None:
        """Log the mic-check facts; a stub payload may miss keys (J-39), so use ``.get``."""
        self.log.write(f"mic binary: {payload.get('venv_python') or '?'}")
        self.log.write(f"mic venv python3.12: {payload.get('venv_python_312')}")
        self.log.write(f"mic responsible binary: {payload.get('responsible_binary') or '?'}")

    def _start_mic_check(self) -> None:
        """One guided microphone step: explain, then let macOS ask.

        Not modal and off the GUI thread, so a launch never hangs.
        """
        marker = Path("~/.jarvis/.mic-asked").expanduser()
        first_run = not marker.exists()

        def done(payload: dict) -> None:
            granted = payload.get("granted")
            peak = payload.get("peak")
            peak_text = f"{peak:.4f}" if isinstance(peak, (int, float)) else "n/a"
            self._log_mic_payload(payload)
            if payload.get("device_ok"):
                for line in doctor.format_report(payload):
                    if line.startswith("mic device:") or line.startswith("mic fallback:"):
                        self.log.write(line)
            elif payload.get("device_error"):
                self.log.write(f"mic device: open failed - {payload['device_error']}")
            self.log.write(f"mic tcc status: {payload.get('status')}")
            self.log.write(f"mic check: peak={peak_text} granted={granted}")
            self._mic_ready = True
            if self._wake_loop_wanted() and self._wake_thread is None:
                self._start_wake_thread()  # also when silent: switching the mic on is enough
            undecided = payload.get("status") not in ("authorized", "denied", "restricted")
            if granted or not first_run or not undecided or mic_state_of(payload) == "no_device":
                self._apply_mic_result(payload)
                return
            self.show_banner(
                'Microphone: AI-OS listens for "hey jarvis" and answers out loud. '
                "macOS will ask once in a moment — click Allow. macOS never lets an "
                "app grant this itself."
            )
            QTimer.singleShot(1200, lambda: self._request_mic_once(marker))

        self._run_bg(
            lambda: doctor.run_mic_check(request=False, timeout_s=30.0,
                                         device=self._input_device,
                                         device_fallback=self._fallbacks),
            done,
            label="mic check",
        )

    def _request_mic_once(self, marker: Path) -> None:
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(datetime.now().isoformat(timespec="seconds") + "\n")
        except OSError:
            pass

        def done(result: dict) -> None:
            peak = result.get("peak")
            peak_text = f"{peak:.4f}" if isinstance(peak, (int, float)) else "n/a"
            self.log.write(f"mic check: peak={peak_text} granted={result.get('granted')}")
            if result.get("status_detail"):
                self.log.write(f"mic status detail: {result.get('status_detail')}")
            self._apply_mic_result(result)
            if result.get("granted"):
                self._set_status("microphone granted")

        self._run_bg(
            lambda: doctor.run_mic_check(request=True, timeout_s=60.0,
                                         device=self._input_device,
                                         device_fallback=self._fallbacks),
            done,
            label="mic permission",
        )

    def _apply_mic_result(self, payload: dict) -> None:
        """One mic-check answer -> the same state on the orb, Home, the pill and the notice."""
        state = mic_state_of(payload)
        if state == "granted":
            self._mic_recovered()
            return
        self.log.write(f"mic state: {state} (status={payload.get('status')}, "
                       f"entry is {doctor.responsible_binary()})")
        if payload.get("device_error"):
            self.log.write(f"mic device error: {payload['device_error']}")
        self._mic_permission = state
        self._heard_mark = mic.heard_count()
        self.hide_banner()
        self._clear_silent_warning()
        self._show_problem("", kind=MIC_KINDS[state])
        self._refresh_mic_views()

    def _mic_heard(self) -> bool:
        """Has any capture (wake window, Talk, level meter) brought real sound?"""
        if mic.heard_count() != self._heard_mark:
            return True
        if self.recorder.running:
            return float(self.recorder.peak) > mic.FAINT_PEAK
        return self.meter.running and self.meter.level()[0] > mic.FAINT_PEAK  # stopped = stale

    def _mic_recovered(self) -> None:
        """The mic works: take down everything that said otherwise. GUI thread only."""
        was_broken = self._mic_permission in MIC_KINDS
        self._mic_permission = "granted"
        self.hide_banner()
        if was_broken:
            self.log.write("mic state: granted (sound is arriving)")
            self._clear_silent_warning()
            if self._problem and self._problem[0] in MIC_KINDS.values():
                self._clear_problem()
            self._set_check("mic", True, mic.describe_device(self._input_device), "")
        self._refresh_mic_views()

    def _refresh_mic_views(self) -> None:
        if self._voice_state == "idle":
            self._set_voice_state("idle")  # rewrites the line under the orb
        self._sync_orb()
        self._refresh_status_pill()
        home = getattr(self, "hud_page", None)
        if home is not None:
            home.sync_state()

    def _run_mic_diagnostics(self) -> None:
        def done(payload: dict) -> None:
            lines = doctor.format_report(payload)
            self.log.write("doctor mic (qt menu): " + " | ".join(lines))
            QMessageBox.information(self, "Microphone check", "\n".join(lines))

        self._run_bg(lambda: doctor.run_mic_check(request=False, timeout_s=30.0,
                                                  device=self._input_device), done, label="doctor")

    # -- read-only panels -------------------------------------------------

    def _build_memory(self) -> QWidget:
        return build_memory_page(self)

    def _refresh_memory(self) -> None:
        query = self.memory_query.text().strip()

        def done(payload: dict) -> None:
            self.memory_stats["Chunks"].setText(str(payload.get("chunks", 0)))
            self.memory_stats["Index"].setText(Path(payload.get("db", "")).name or "—")
            if payload.get("error"):
                self.memory_text.setPlainText(f"Memory unavailable\n\n{payload['error']}")
                return
            lines = [f"{payload['chunks']} chunks · {payload['db']}", ""]
            for hit in payload.get("hits", []):
                lines.append(f"[{hit['score']:.3f}] {hit['text'][:400]}")
                lines.append(f"    source: {hit['source']}")
                lines.append("")
            self.memory_text.setPlainText("\n".join(lines) or "No memory chunks yet.")

        self._run_bg(lambda: self.data.memory(query=query, k=20), done, label="memory")

    def _build_calendar(self) -> QWidget:
        return build_calendar_page(self)

    def _refresh_calendar(self) -> None:
        def done(payload: dict) -> None:
            self.calendar_stats["Events"].setText(str(payload.get("count", 0)))
            self.calendar_stats["Today"].setText(str(payload.get("today_count", 0)))
            self.calendar_stats["Backend"].setText(str(payload.get("backend") or "—"))
            if payload.get("error"):
                self.calendar_text.setPlainText(f"Calendar unavailable\n\n{payload['error']}")
                return
            lines = [f"backend {payload['backend']} · {payload['count']} event(s) · next 7 days", ""]
            if payload.get("note"):
                lines += [payload["note"], ""]
            for event in payload.get("events", []):
                lines.append(
                    f"{str(event.get('start', ''))[:16]}  {event.get('title', '')}"
                    f"  [{event.get('calendar', '')}]"
                )
            self.calendar_text.setPlainText("\n".join(lines))

        self._run_bg(lambda: self.data.calendar(days=7), done, label="calendar")

    def _build_media(self) -> QWidget:
        return build_media_page(self)

    def _refresh_media(self) -> None:
        def done(payload: dict) -> None:
            self.media_stats["Used"].setText(f"${payload.get('used_usd', 0):.4f}")
            self.media_stats["Cap"].setText(f"${payload.get('cap_usd', 0):.2f}/mo")
            self.media_stats["Calls"].setText(str(payload.get("count", 0)))
            lines = [
                f"${payload['used_usd']:.4f} used of ${payload['cap_usd']:.2f} this month"
                f" · {payload['count']} call(s)",
                f"log: {payload['log']}",
                "",
            ]
            for entry in payload.get("entries", []):
                lines.append(str(entry))
            self.media_text.setPlainText("\n".join(lines))

        self._run_bg(self.data.media, done, label="media")

    def _build_browser(self) -> QWidget:
        return build_browser_page(self)

    def _refresh_browser(self) -> None:
        def done(payload: dict) -> None:
            self.browser_stats["Backend"].setText(str(payload.get("backend") or "—"))
            self.browser_stats["Dry run"].setText("yes" if payload.get("dry_run") else "no")
            self.browser_stats["Entries"].setText(str(payload.get("count", 0)))
            self.browser_stats["Shots"].setText(str(len(payload.get("shots", []))))
            lines = [
                f"backend {payload['backend']} · dry_run={payload['dry_run']}"
                f" · {payload['count']} audit entr(ies) · {len(payload.get('shots', []))} screenshot(s)",
                f"audit: {payload['audit_log']}",
                "",
            ]
            for entry in payload.get("entries", []):
                lines.append(str(entry))
            self.browser_text.setPlainText("\n".join(lines))

        self._run_bg(self.data.browser, done, label="browser")

    # -- teams -------------------------------------------------------------

    def _teams_store(self) -> teams.TeamsStore:
        """Teams store for the per-user files (env-overridable, used by tests)."""
        return teams.TeamsStore(
            config_path=os.environ.get("JARVIS_TEAMS_CONFIG"),
            audit_path=os.environ.get("JARVIS_TEAMS_AUDIT"),
            execution_config_path=self.config_path,
        )

    def _build_teams(self) -> QWidget:
        return build_teams_page(self)

    # -- team (roster, assignments, quick assign; row 2476) -----------------

    def _team_bridge(self):
        """The team hub bridge, or None when this build has no hub support.

        `jarvis.team_bridge` is optional: a build without it still shows the
        page, disabled and with a plain-language hint. A test or a caller can
        inject one by replacing this method (or passing it to `_build_team`).
        """
        cached = getattr(self, "_team_bridge_obj", None)
        if cached is not None:
            return cached
        try:
            from . import team_bridge
        except Exception:  # noqa: BLE001 - no bridge is a normal state, not an error
            return None
        factory = getattr(team_bridge, "default_bridge", None)
        if not callable(factory):
            factory = getattr(team_bridge, "TeamBridge", None)
        if not callable(factory):
            return None
        try:
            bridge = factory()
        except Exception:  # noqa: BLE001 - a broken bridge must not kill the UI
            return None
        self._team_bridge_obj = bridge
        return bridge

    def _build_team(self) -> QWidget:
        return build_team_page(self)

    def _refresh_team(self) -> None:
        page = getattr(self, "team_page", None)
        if page is not None:
            page.refresh()

    def _teams_selected_id(self) -> str:
        item = self.teams_list.currentItem()
        if item is None:
            return ""
        team_id = item.data(Qt.ItemDataRole.UserRole)
        return "" if team_id is None else str(team_id)

    def _teams_selected_team(self) -> teams.Team | None:
        team_id = self._teams_selected_id()
        if not team_id:
            return None
        try:
            return self._teams_store().get_team(team_id)
        except teams.TeamError:
            return None

    def _teams_detail_message(self, text: str) -> None:
        self._clear_layout(self.teams_detail_layout)
        label = QLabel(text)
        label.setWordWrap(True)
        label.setObjectName("muted")
        self.teams_detail_layout.addWidget(label)
        self.teams_detail_layout.addStretch(1)
        self.teams_edit.setEnabled(False)
        self.teams_delete.setEnabled(False)
        if hasattr(self, "_teams_add_box"):
            self._teams_add_box.setVisible(False)

    def _render_teams(self) -> None:
        """Rebuild the list and selected team (also called on language change)."""
        if not hasattr(self, "teams_list"):
            return
        selected = self._teams_selected_id()
        try:
            team_list = self._teams_store().teams()
        except teams.TeamError as exc:
            self.teams_list.clear()
            self._teams_detail_message(self._t("teams.error.file", detail=str(exc)))
            return
        self.teams_list.blockSignals(True)
        self.teams_list.clear()
        if not team_list:
            self.teams_list.addItem(self._t("teams.no_teams"))
            self.teams_list.item(0).setData(Qt.ItemDataRole.UserRole, None)
            self.teams_list.blockSignals(False)
            self._teams_detail_message(self._t("teams.select_team"))
            return
        for team in team_list:
            item = QListWidgetItem(
                f"{team.name} · {self._t('teams.member_count', count=len(team.members))}"
            )
            item.setData(Qt.ItemDataRole.UserRole, team.id)
            self.teams_list.addItem(item)
        self.teams_list.blockSignals(False)
        chosen = next((team for team in team_list if team.id == selected), team_list[0])
        self._select_team_row(chosen.id)
        self._render_teams_detail(chosen)

    def _refresh_teams(self) -> None:
        """Reload the team list from disk (manual refresh or panel show)."""
        self._render_teams()

    def _select_team_row(self, team_id: str) -> None:
        for index in range(self.teams_list.count()):
            item = self.teams_list.item(index)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == team_id:
                self.teams_list.blockSignals(True)
                self.teams_list.setCurrentRow(index)
                self.teams_list.blockSignals(False)
                return

    def _teams_selection_changed(self, current, previous) -> None:
        team_id = self._teams_selected_id()
        if not team_id:
            self._render_teams_detail(None)
            return
        try:
            team = self._teams_store().get_team(team_id)
        except teams.TeamError:
            team = None
        self._render_teams_detail(team)

    def _render_teams_detail(self, team: teams.Team | None) -> None:
        self._clear_layout(self.teams_detail_layout)
        self._teams_add_box = None
        if team is None:
            self._teams_detail_message(self._t("teams.select_team"))
            return

        title = QLabel(team.name)
        title.setObjectName("panelTitle")
        self.teams_detail_layout.addWidget(title)
        if team.description:
            description = QLabel(team.description)
            description.setObjectName("muted")
            description.setWordWrap(True)
            self.teams_detail_layout.addWidget(description)

        actions_text = ", ".join(
            self._t(f"agent.action.{action_id}.label") for action_id in team.actions
        ) or self._t("teams.actions_none")
        actions_label = QLabel(f"{self._t('teams.actions')}: {actions_text}")
        actions_label.setWordWrap(True)
        self.teams_detail_layout.addWidget(actions_label)

        self.teams_detail_layout.addWidget(QLabel(self._t("teams.members")))
        if not team.members:
            empty = QLabel(self._t("teams.error.no_members"))
            empty.setWordWrap(True)
            self.teams_detail_layout.addWidget(empty)
        for member in team.members:
            self._teams_member_row(team, member)

        # The task bar's "Act as" must match the team being shown.
        self.teams_actor.blockSignals(True)
        self.teams_actor.clear()
        for member in team.members:
            self.teams_actor.addItem(f"{member.name} ({member.role})", member.id)
        lead = next(
            (member for member in team.members if member.role == teams.ROLE_LEAD),
            team.members[0],
        )
        self.teams_actor.setCurrentIndex(max(0, self.teams_actor.findData(lead.id)))
        self.teams_actor.blockSignals(False)

        actor_id = self.teams_actor.currentData() or ""
        can_manage = team.can_manage(actor_id)
        self.teams_edit.setEnabled(can_manage)
        self.teams_delete.setEnabled(can_manage)
        if can_manage:
            self._teams_add_box = self._build_add_member_box(team)
            self.teams_detail_layout.addWidget(self._teams_add_box)
        else:
            note = QLabel(self._t("teams.lead_only"))
            note.setWordWrap(True)
            note.setObjectName("muted")
            self.teams_detail_layout.addWidget(note)
        self.teams_actor_note.setText("")

    def _teams_member_row(self, team: teams.Team, member: teams.TeamMember) -> None:
        row = QFrame()
        row.setObjectName("agentRow")
        layout = QVBoxLayout(row)
        layout.setContentsMargins(9, 6, 9, 6)
        layout.setSpacing(2)
        heading = QLabel(f"{member.name}  ·  {member.role}")
        heading.setObjectName("agentRowTitle")
        heading.setWordWrap(True)
        layout.addWidget(heading)
        actions = ", ".join(
            self._t(f"agent.action.{action_id}.label") for action_id in member.actions
        ) or self._t("teams.actions_none")
        detail = QLabel(actions)
        detail.setObjectName("agentRowDetail")
        detail.setWordWrap(True)
        layout.addWidget(detail)

        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        role_combo = QComboBox()
        a11y.describe(role_combo, "Role", focus=False)
        for role in teams.ROLES:
            role_combo.addItem(role, role)
        index = role_combo.findData(member.role)
        role_combo.setCurrentIndex(index if index >= 0 else 0)
        role_combo.setMinimumWidth(110)
        role_combo.currentIndexChanged.connect(
            lambda _index, team_id=team.id, member_id=member.id: self._change_member_role(
                team_id, member_id, role_combo.currentData()
            )
        )
        buttons.addWidget(role_combo)
        remove_button = QPushButton(self._t("teams.remove_member"))
        remove_button.clicked.connect(lambda: self._remove_member(team.id, member.id))
        buttons.addWidget(remove_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.teams_detail_layout.addWidget(row)

    def _build_add_member_box(self, team: teams.Team) -> QGroupBox:
        box = QGroupBox(self._t("teams.add_member"))
        layout = QVBoxLayout(box)
        self._teams_member_name = QLineEdit()
        self._teams_member_name.setPlaceholderText(self._t("teams.member_name"))
        layout.addWidget(self._teams_member_name)
        self._teams_member_prompt = QPlainTextEdit()
        self._teams_member_prompt.setPlaceholderText(self._t("teams.member_prompt"))
        self._teams_member_prompt.setFixedHeight(64)
        layout.addWidget(self._teams_member_prompt)
        self._teams_member_role = QComboBox()
        a11y.describe(self._teams_member_role, "New member role", focus=False)
        for role in teams.ROLES:
            self._teams_member_role.addItem(role, role)
        self._teams_member_role.setCurrentIndex(1)  # a new member, not the lead
        layout.addWidget(self._teams_member_role)
        layout.addWidget(QLabel(self._t("teams.member_actions") + ":"))
        self._teams_member_boxes: list[tuple[QCheckBox, str]] = [
            (QCheckBox(self._t(f"agent.action.{action.id}.label")), action.id)
            for action in agent.ALLOWED
        ]
        for checkbox, _action_id in self._teams_member_boxes:
            checkbox.setChecked(True)
            layout.addWidget(checkbox)
        self._teams_member_error = QLabel("")
        self._teams_member_error.setWordWrap(True)
        layout.addWidget(self._teams_member_error)
        add_button = QPushButton(self._t("teams.add_member"))
        add_button.clicked.connect(lambda: self._add_team_member(team.id))
        layout.addWidget(add_button)
        return box

    def _add_team_member(self, team_id: str) -> None:
        team = self._teams_store().get_team(team_id)
        if team is None:
            self._teams_log(self._t("teams.error.unknown_team", team_id=team_id))
            return
        actor = self.teams_actor.currentData() or ""
        name = self._teams_member_name.text().strip()
        prompt = self._teams_member_prompt.toPlainText().strip()
        role = self._teams_member_role.currentData() or teams.ROLE_MEMBER
        actions = [
            action_id
            for _box, action_id in self._teams_member_boxes
            if _box.isChecked()
        ]
        member = {
            "id": teams.slugify(name) or f"member{len(team.members) + 1}",
            "name": name,
            "prompt": prompt,
            "role": role,
            "actions": actions,
        }
        try:
            self._teams_store().add_member(team_id, member, actor_id=actor)
        except teams.TeamError as exc:
            self._teams_member_error.setText(str(exc))
            return
        self._teams_member_error.setText("")
        self._teams_member_name.clear()
        self._teams_member_prompt.clear()
        self._teams_log(self._t("teams.status_added", name=name, role=role))
        self._render_teams()

    def _change_member_role(
        self, team_id: str, member_id: str, role: str | None
    ) -> None:
        if role not in teams.ROLES:
            return
        actor = self.teams_actor.currentData() or ""
        try:
            team = self._teams_store().set_member_role(
                team_id, member_id, role, actor_id=actor
            )
        except teams.TeamError as exc:
            self._teams_log(str(exc))
            return
        member = team.member(member_id)
        self._teams_log(
            self._t(
                "teams.status_role",
                name=member.name if member else member_id,
                role=role,
            )
        )
        self._render_teams()

    def _remove_member(self, team_id: str, member_id: str) -> None:
        team = self._teams_store().get_team(team_id)
        if team is None:
            self._teams_log(self._t("teams.error.unknown_team", team_id=team_id))
            return
        member = team.member(member_id)
        if member is None:
            self._teams_log(
                self._t(
                    "teams.error.unknown_member",
                    member_id=member_id,
                    team_id=team_id,
                )
            )
            return
        actor = self.teams_actor.currentData() or ""
        if not self._confirm_teams(
            self._t("teams.remove_member"),
            self._t("teams.remove_confirm", name=member.name, team=team.name),
        ):
            return
        try:
            self._teams_store().remove_member(team_id, member_id, actor_id=actor)
        except teams.TeamError as exc:
            self._teams_log(str(exc))
            return
        self._teams_log(self._t("teams.status_removed", name=member.name))
        self._render_teams()

    def _create_team(self) -> None:
        dialog = _TeamEditorDialog(
            self._teams_store(), None, self._t, self._teams_actor_id(), self
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._teams_log(self._t("teams.status_saved"))
            self._render_teams()

    def _edit_team(self) -> None:
        team = self._teams_selected_team()
        if team is None:
            self._teams_log(self._t("teams.select_team"))
            return
        dialog = _TeamEditorDialog(
            self._teams_store(), team, self._t, self._teams_actor_id(), self
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._teams_log(self._t("teams.status_updated"))
            self._render_teams()

    def _delete_team(self) -> None:
        team = self._teams_selected_team()
        if team is None:
            self._teams_log(self._t("teams.select_team"))
            return
        actor = self.teams_actor.currentData() or ""
        if not self._confirm_teams(
            self._t("teams.delete_team"),
            self._t("teams.delete_question", name=team.name),
        ):
            return
        try:
            self._teams_store().delete_team(team.id, actor_id=actor)
        except teams.TeamError as exc:
            self._teams_log(str(exc))
            return
        self._teams_log(self._t("teams.status_deleted"))
        self._render_teams()

    def _teams_actor_id(self) -> str:
        return self.teams_actor.currentData() or ""

    def _teams_actor_changed(self) -> None:
        team = self._teams_selected_team()
        if team is None:
            self.teams_edit.setEnabled(False)
            self.teams_delete.setEnabled(False)
            if hasattr(self, "_teams_add_box"):
                self._teams_add_box.setVisible(False)
            self.teams_actor_note.setText(self._t("teams.select_team"))
            return
        can_manage = team.can_manage(self._teams_actor_id())
        self.teams_edit.setEnabled(can_manage)
        self.teams_delete.setEnabled(can_manage)
        if hasattr(self, "_teams_add_box"):
            self._teams_add_box.setVisible(can_manage)
        self.teams_actor_note.setText("" if can_manage else self._t("teams.lead_only"))

    def _run_team_task(self) -> None:
        team = self._teams_selected_team()
        if team is None:
            self._teams_log(self._t("teams.select_team"))
            return
        request = self.teams_task.text().strip()
        if not request:
            self._teams_log(self._t("teams.task.empty"))
            return
        actor = self._teams_actor_id()
        self.teams_run.setEnabled(False)
        try:
            result = self._teams_store().run_task(team.id, actor, request)
        finally:
            self.teams_run.setEnabled(True)
        if result.ok:
            self._teams_log(self._t("teams.task.executed", detail=result.detail))
        elif result.audit_error:
            self._teams_log(self._t("teams.error.audit", detail=result.audit_error))
        else:
            text = self._t(result.reason, **result.params) if result.reason else result.detail
            if result.reason == "teams.task.denied" and result.params.get("reason"):
                text = text.format(reason=self._t(result.params["reason"]))
            self._teams_log(text)
        self.teams_task.clear()

    def _show_teams_audit(self) -> None:
        try:
            entries = self._teams_store().read_audit(50)
        except teams.TeamError as exc:
            self._teams_log(self._t("teams.error.file", detail=str(exc)))
            return
        if not entries:
            self._teams_log(self._t("teams.audit_empty"))
            return
        lines = [self._t("teams.audit_title", count=len(entries)), ""]
        for entry in entries:
            lines.append(
                self._t(
                    "teams.audit_entry",
                    ts=str(entry.get("ts", "")),
                    event=str(entry.get("event", "")),
                    outcome=str(entry.get("outcome", "")),
                    team=str(entry.get("team_id") or "-"),
                    member=str(entry.get("member_id") or "-"),
                    detail=str(entry.get("detail", "")),
                )
            )
        self._teams_log("\n".join(lines))

    def _teams_log(self, text: str) -> None:
        if not hasattr(self, "teams_output"):
            return
        stamp = datetime.now().strftime("%H:%M:%S")
        self.teams_output.appendPlainText(f"[{stamp}] {text}")
        self.log.write(f"teams: {text}")

    def _confirm_teams(self, title: str, text: str) -> bool:
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setText(text)
        box.setIcon(QMessageBox.Icon.Warning)
        yes = box.addButton(self._t("button.yes"), QMessageBox.ButtonRole.YesRole)
        box.setDefaultButton(yes)
        box.exec()
        return box.clickedButton() is yes

    # -- settings editor --------------------------------------------------

    # -- AI Agent ------------------------------------------------------------

    def _build_agent(self) -> QWidget:
        return build_agent_page(self)

    def _build_integrations(self) -> QWidget:
        """Row 2478: skills, MCP servers and plugins (three tabs)."""
        return build_integrations_page(self)

    def _agent_list_column(self, allowed: bool) -> QVBoxLayout:
        caption_key = "agent.actions.caption" if allowed else "agent.disabled.caption"
        box = QFrame()
        box.setObjectName("card")
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(10, 8, 10, 8)
        box_layout.setSpacing(4)
        caption = QLabel(self._t(caption_key))
        caption.setObjectName("cardCaption")
        box_layout.addWidget(caption)
        host = QWidget()
        list_layout = QVBoxLayout(host)
        list_layout.setContentsMargins(0, 0, 0, 0)
        list_layout.setSpacing(4)
        if allowed:
            self._agent_allowed_list = list_layout
        else:
            self._agent_disabled_list = list_layout
            self._advanced_only(box)  # the "not enabled" column is not for end users
        box_layout.addWidget(host, 1)
        wrapper = QVBoxLayout()
        wrapper.addWidget(box, 1)
        return wrapper

    def _agent_row(self, label: str, detail: str, enabled: bool) -> QFrame:
        row = QFrame()
        row.setObjectName("agentRow" if enabled else "agentRowOff")
        layout = QVBoxLayout(row)
        layout.setContentsMargins(9, 6, 9, 6)
        layout.setSpacing(1)
        cap = QLabel(label)
        cap.setObjectName("agentRowTitle" if enabled else "agentRowOffTitle")
        cap.setWordWrap(True)
        desc = QLabel(detail)
        desc.setObjectName("agentRowDetail" if enabled else "agentRowOffDetail")
        desc.setWordWrap(True)
        layout.addWidget(cap)
        layout.addWidget(desc)
        return row

    def _render_agent_lists(self) -> None:
        """Rebuild the two lists from the catalog (called on language change)."""
        allowed_layout = getattr(self, "_agent_allowed_list", None)
        disabled_layout = getattr(self, "_agent_disabled_list", None)
        if allowed_layout is None or disabled_layout is None:
            return
        for target in (allowed_layout, disabled_layout):
            while target.count():
                item = target.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.setParent(None)
                    widget.deleteLater()
        for action in agent.ALLOWED:
            allowed_layout.addWidget(
                self._agent_row(
                    self._t(f"agent.action.{action.id}.label"),
                    self._t(f"agent.action.{action.id}.hint"),
                    True,
                )
            )
        for _key, reason_key in agent.DISABLED:
            disabled_layout.addWidget(
                self._agent_row(
                    self._t(reason_key),
                    self._t("agent.disabled.hint"),
                    False,
                )
            )

    def _agent_log(self, line: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        cursor = self.agent_log.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.agent_log.setTextCursor(cursor)
        self.agent_log.insertPlainText(f"[{stamp}] {line}\n")
        bar = self.agent_log.verticalScrollBar()
        QTimer.singleShot(0, lambda: bar.setValue(bar.maximum()))

    def _clear_agent_log(self) -> None:
        self.agent_log.clear()
        self.agent_log.setPlaceholderText(self._t("agent.empty"))
        self.log.write("agent: log cleared")

    def _target_text(self, intent: agent.Intent) -> str:
        if intent.action_id == "launch_app":
            return str(intent.params.get("app") or "")
        if intent.action_id == "open_url":
            return str(intent.params.get("url") or "")
        if intent.action_id == "open_file":
            return str(intent.params.get("path") or "")
        return ""

    def agent_handle(self, text: str, *, echo: bool = True) -> str | None:
        """Run one request on the AI Agent page.

        Returns the reply text for every classified request (action, denied or
        unknown), or None if the text is not an agent action and the caller
        should fall back to the LLM. The confirmation gate is here: nothing
        executes until the user presses Run in the dialog.
        """
        raw = " ".join(str(text or "").split())
        if echo:
            self._agent_log(f"you: {raw}")
        intent = agent.route(raw)

        if intent.kind in (agent.UNKNOWN, agent.DENIED):
            reason = self._t(intent.reason)
            self._agent_log(
                self._t("agent.log.unknown" if intent.kind == agent.UNKNOWN
                        else "agent.log.denied", reason=reason)
            )
            self.log.write(
                f"agent: {intent.kind} ({intent.reason}): {raw[:200]}"
            )
            self._write_voice_log(f"agent: {intent.kind}")
            return reason

        ok, detail = agent.check_target(intent.action_id, intent.params)
        if not ok:
            reply = self._t("agent.invalid", detail=detail)
            self._agent_log(reply)
            self.log.write(f"agent: invalid target {intent.action_id}: {detail}")
            return reply

        what = self._t(f"agent.action.{intent.action_id}.what", target=self._target_text(intent))
        read_only = agent.ALLOWED_BY_ID[intent.action_id].read_only
        box = QMessageBox(self)
        box.setWindowTitle(self._t("agent.confirm.title"))
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(what)
        info = self._t("agent.readonly.note" if read_only else "agent.write.note")
        if not read_only:
            # Say BEFORE the action whether Undo can reverse it.
            info += "\n\n" + self._t(f"agent.undo.{intent.action_id}")
        box.setInformativeText(info)
        run_button = box.addButton(
            self._t("agent.confirm.run"), QMessageBox.ButtonRole.AcceptRole
        )
        cancel_button = box.addButton(
            self._t("agent.confirm.cancel"), QMessageBox.ButtonRole.RejectRole
        )
        box.setDefaultButton(cancel_button)
        box.exec()
        if box.clickedButton() is not run_button:
            # The caller logs the reply once (text: agent_submit, voice: chat).
            self.log.write(f"agent: declined {intent.action_id} target={intent.params!r}")
            self._write_voice_log(f"agent: declined {intent.action_id}")
            return self._t("agent.log.declined")

        self._agent_log(self._t("agent.log.confirmed", what=what))
        self.log.write(f"agent: confirmed {intent.action_id} target={intent.params!r}")
        self._write_voice_log(f"agent: confirmed {intent.action_id}")
        controller = self.desktop_controller()
        was_running = None
        if controller is not None and intent.action_id == "launch_app":
            was_running = controller.is_app_running(str(intent.params.get("app") or ""))
        result = agent.execute_logged(
            intent.action_id,
            intent.params,
            log=self.log.write,
            voice_log=self._write_voice_log,
            config_path=self.config_path,
        )
        if result.ok:
            reply = f"{self._t('agent.result.done')} — {' '.join(result.lines)}"
            if controller is not None and intent.action_id == "launch_app":
                # Never a confident "Done": re-read the app list and say what we saw.
                check = controller.adopt_launch(str(intent.params.get("app") or ""), was_running)
                reply = f"{self._t('outcome.' + check.outcome)} — {check.detail}"
                self.log.write(f"agent: launch_app outcome={check.outcome} {check.detail!r}")
            elif controller is not None and intent.action_id == "open_url":
                reply = (f"{self._t('outcome.unverified')} — {' '.join(result.lines)} "
                         f"{self._t('agent.open_url.unverified')}")
            self._agent_log(reply)
            self._refresh_undo_button()
            self._set_status(f"agent: {intent.action_id} done")
        else:
            reply = f"{self._t('agent.result.failed')} — {result.detail}"
            self._agent_log(reply)
            self._set_status(f"agent: {intent.action_id} failed")
        return reply

    def desktop_controller(self):
        """The DesktopController behind actions and Undo; None in headless runs unless injected."""
        controller = getattr(self, "_controller", None)
        if controller is None and QApplication.platformName() != "offscreen":
            from .desktop_control import DesktopController

            controller = self._controller = DesktopController()
        return controller

    def _refresh_undo_button(self) -> None:
        button = getattr(self, "agent_undo", None)
        controller = getattr(self, "_controller", None)
        if button is None:
            return
        can = bool(controller is not None and controller.can_undo())
        entry = controller.peek_undo() if controller is not None else None
        action = getattr(self, "undo_action", None)
        if action is not None:
            action.setEnabled(can)
        button.setEnabled(can)
        button.setToolTip(entry.description if (can and entry) else self._t("agent.undo.nothing"))

    def agent_undo_last(self) -> None:
        """Undo the last reversible action. A step that needs a yes asks here, never the model."""
        controller = self.desktop_controller()
        entry = controller.peek_undo() if controller is not None else None
        if controller is None or entry is None:
            self._agent_log(self._t("agent.undo.nothing"))
            return
        confirmed = None
        if entry.needs_confirm:
            box = QMessageBox(self)
            box.setWindowTitle(self._t("agent.confirm.title"))
            box.setIcon(QMessageBox.Icon.Question)
            box.setText(self._t("agent.undo.confirm", what=entry.description))
            run_button = box.addButton(self._t("agent.confirm.run"), QMessageBox.ButtonRole.AcceptRole)
            cancel_button = box.addButton(self._t("agent.confirm.cancel"), QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(cancel_button)
            box.exec()
            if box.clickedButton() is not run_button:
                self._agent_log(self._t("agent.log.declined"))
                return
            confirmed = True

        def done(result) -> None:
            self._agent_log(f"{self._t('outcome.' + result.outcome)} — {result.detail}")
            self.log.write(f"agent: undo outcome={result.outcome} {result.detail!r}")
            self._refresh_undo_button()

        self._run_bg(lambda: controller.undo_last(confirmed=confirmed), done, label="undo")

    def agent_submit(self) -> None:
        text = self.agent_input.text().strip()
        if not text:
            return
        self.agent_input.clear()
        reply = self.agent_handle(text)
        if reply is not None:
            self._agent_log(self._agent_reply_text(reply))

    def _agent_reply_text(self, reply: str) -> str:
        """Log form of an agent reply, carrying the configured assistant name."""
        return f"{self.name}: {reply}"

    def _refresh_agent(self) -> None:
        self._render_agent_lists()

    def _build_settings(self) -> QWidget:
        return build_settings_page(self)

    def _refresh_settings(self) -> None:
        if not self._settings_rows:
            self._render_settings()
        panel = getattr(self, "privacy_panel", None)
        if panel is not None:
            panel.refresh()
        k4_panels.refresh(self)  # row 2400 (lane K4)

    def show_privacy(self) -> None:
        """Help > Where is my data going?: open Settings at the privacy panel."""
        self.show_panel("settings")
        panel = getattr(self, "privacy_panel", None)
        if panel is not None:
            panel.refresh()
            panel.setFocus()
            for scroll in self.panels["settings"].findChildren(QScrollArea):
                scroll.ensureWidgetVisible(panel)

    def _clear_layout(self, layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            child = item.layout()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
            elif child is not None:
                self._clear_layout(child)

    def _render_settings(self) -> None:
        self._rendering_settings = True
        self._clear_layout(self.settings_layout)
        self._settings_rows.clear()
        self._settings_original.clear()
        self._settings_boxes: list[tuple[object, QGroupBox, list[str]]] = []
        self._basic_rows: list[str] = []
        self._group_sections: list = []
        self._clear_layout(self.basics_layout)
        basics: dict[str, QWidget] = {}
        try:
            merged = self.store.merged()
            override = self.store.override()
        except Exception as exc:  # noqa: BLE001 - never crash the window
            self._rendering_settings = False
            self._set_settings_status(f"cannot read config: {exc}", ok=False)
            return
        self._settings_merged = merged
        self._settings_override = override
        self._settings_groups = field_groups(merged, keychain_backend=self.keychain)
        self._sarvam_key_assumed = False
        self.override_path_label.setText(f"writes {self.store.user_path}")

        for index, group in enumerate(self._settings_groups):
            box = QGroupBox(group.title.upper())
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(12, 16, 12, 10)
            box_layout.setSpacing(6)
            if group.note:
                note = QLabel(group.note)
                note.setObjectName("muted")
                note.setWordWrap(True)
                box_layout.addWidget(note)
                if _PATH_IN_TEXT.search(group.note):
                    self._advanced_only(note)  # file paths are for Advanced (N-4)
            keys: list[str] = []
            for spec in group.fields:
                row_widget = self._field_row(spec, merged, override)
                if spec.key in BASIC_KEYS:
                    basics[spec.key] = row_widget
                    continue
                box_layout.addWidget(row_widget)
                keys.append(spec.key)

            if group.test or group.fields:
                actions = QHBoxLayout()
                actions.setSpacing(8)
                if group.test:
                    test_button = QPushButton(i18n.t("button.test", self.language))
                    test_button.clicked.connect(
                        lambda _checked=False, g=group: self.test_connection(g)
                    )
                    actions.addWidget(test_button)
                reset_button = QPushButton("Reset")
                reset_button.setToolTip(f"Reset every {group.title} override to the shipped default")
                reset_button.clicked.connect(lambda _checked=False, g=group: self.reset_group(g))
                actions.addWidget(reset_button)
                self._advanced_only(reset_button)
                actions.addStretch(1)
                box_layout.addLayout(actions)
            box_layout.addStretch(1)
            box.setTitle("")
            section = Section(group.title, box, self.settings_open)
            self.settings_layout.addWidget(section, index, 0)
            self._group_sections.append(section)
            self._settings_boxes.append((group, box, keys))

        self.settings_layout.setColumnStretch(0, 1)
        for key in BASIC_KEYS:
            if key in basics:
                self.basics_layout.addWidget(basics[key])
                self._basic_rows.append(key)
        if "wake.push_to_talk.device" in basics:
            self.mic_level = QProgressBar()
            self.mic_level.setRange(0, 100)
            self.mic_level.setTextVisible(False)
            self.mic_level.setFixedHeight(6)
            self.mic_level.setAccessibleName("Microphone level")
            after = self.basics_layout.indexOf(basics["wake.push_to_talk.device"]) + 1
            self.basics_layout.insertWidget(after, self.mic_level)
        self._rendering_settings = False
        self._apply_settings_filter(self.settings_filter.text())
        self._wire_tts_model()
        self._refresh_model_labels(TTS_MODEL_KEY)
        self._refresh_voice_model_label()
        self._showcase_box.setTitle(i18n.t("voice.showcase.title", self.language))
        self._showcase.set_merged(merged, language=self.language)
        self.unsaved_dot.setVisible(False)
        self._sync_theme_from_config()
        self._set_settings_status(
            f"Changes are saved on this Mac · base config {self.store.config_path}"
            if self._advanced else "Changes are saved on this Mac.", ok=None
        )

    def _apply_settings_filter(self, text: str) -> None:
        """Hide fields (and whole sections) that do not match the filter box."""
        needle = str(text or "").strip().lower()
        # Basic/Advanced: with no search text only basic fields show. A search
        # looks through everything, so a hidden Advanced setting can still be found.
        everything = bool(needle) or self._advanced
        for key in getattr(self, "_basic_rows", []):
            row = self._settings_rows[key]
            haystack = f"{row.spec.label} {key} {row.spec.help or ''}".lower()
            row.container.setVisible(not needle or needle in haystack)
        for section, (group, box, keys) in zip(
            getattr(self, "_group_sections", []), getattr(self, "_settings_boxes", [])
        ):
            visible = 0
            for key in keys:
                row = self._settings_rows.get(key)
                if row is None:
                    continue
                haystack = " ".join(
                    [row.spec.label, key, row.spec.help or "", row.spec.placeholder or ""]
                ).lower()
                match = not needle or needle in haystack
                shown = match and (everything or settings_split.field_is_basic(group.title, key))
                row.container.setVisible(shown)
                visible += int(shown)
            section.setVisible(visible > 0)
            if needle and visible:
                section.set_open(True)

    # -- apply at once (UX 8) ---------------------------------------------------

    def _schedule_apply(self) -> None:
        timer = getattr(self, "_apply_timer", None)
        if timer is None:
            timer = self._apply_timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(APPLY_DELAY_MS)
            timer.timeout.connect(self._auto_apply)
        timer.start()

    def _typing_in_settings(self) -> bool:
        focus = QApplication.focusWidget()
        return isinstance(focus, QLineEdit) and focus.isModified() and any(
            row.widget is focus or row.widget.isAncestorOf(focus)
            for row in self._settings_rows.values()
        )

    def _auto_apply(self) -> None:
        if self._typing_in_settings():
            return  # editingFinished comes back here
        changes = self._collect_settings_changes()
        changes.pop(SARVAM_KEY_FIELD, None)  # a key is only stored by pressing Save
        if not changes:
            return
        if (any(_needs_ok(key, value) for key, value in changes.items())
                or _sends_text_out(changes, self.store.merged())):
            names = ", ".join(sorted(self._settings_rows[key].spec.label for key in changes))
            if not self._confirm(
                "Please confirm",
                f"Change {names}? This can cost money, send data out or give more access.",
            ):
                self._render_settings()
                return
        self.save_settings(only=changes)

    def _update_dirty(self) -> None:
        if getattr(self, "_rendering_settings", False) or not self._settings_rows:
            return
        changes = self._collect_settings_changes()
        key_waiting = changes.pop(SARVAM_KEY_FIELD, None) is not None
        self.unsaved_dot.setVisible(key_waiting)
        self.save_button.setVisible(self._advanced or key_waiting)
        if key_waiting:
            self._set_settings_status("Press Save to store the key.", ok=None)
        if changes:
            self._schedule_apply()

    def _build_choice_combo(
        self, spec: Field, merged: dict, current, original
    ) -> QComboBox:
        """A choice combo: unavailable choices are shown with their reason and
        snap back to the first selectable one (the store refuses them too)."""
        combo = QComboBox()
        disabled_choices = dict(getattr(spec, "disabled", {}) or {})
        labels = dict(getattr(spec, "choice_labels", {}) or {})

        def label_for(choice: str) -> str:
            """Display text for a choice: an i18n key if it names one."""
            label = str(labels.get(choice, choice))
            if label in i18n.STRINGS.get("en", {}) or label in i18n.STRINGS.get(
                "hi_en", {}
            ):
                return i18n.t(label, self.language)
            return label

        for choice in spec.choices:
            text = str(choice)
            reason = disabled_choices.get(text)
            label = label_for(text)
            if reason:
                # Shown with its reason and refused by the store on Save;
                # the guard below stops it being left selected.
                combo.addItem(f"{label} (unavailable: {reason})", text)
                combo.setItemData(
                    combo.count() - 1, reason, Qt.ItemDataRole.ToolTipRole
                )
            else:
                combo.addItem(label, text)
        current_text = "" if current is None else str(current)
        index = combo.findData(current_text)
        current_is_disabled = index >= 0 and current_text in disabled_choices
        if index < 0 and current_text:
            # A saved value that is no longer selectable (e.g. the API key
            # was removed): show it so the user sees why Save is refused.
            combo.addItem(f"{current_text} (unavailable)", current_text)
            index = combo.count() - 1
            combo.setItemData(
                index,
                disabled_choices.get(current_text, "not available"),
                Qt.ItemDataRole.ToolTipRole,
            )
        if index >= 0:
            combo.setCurrentIndex(index)
        if disabled_choices and not current_is_disabled:
            fallback = combo.findData(str(original))
            if fallback < 0:
                fallback = next(
                    i for i in range(combo.count())
                    if combo.itemData(i) not in disabled_choices
                )

            def _guard(_text, _combo=combo, _fallback=fallback,
                       _disabled=disabled_choices):
                if _combo.currentData() in _disabled:
                    _combo.setCurrentIndex(_fallback)

            combo.currentTextChanged.connect(_guard)
        return combo

    def _field_row(self, spec: Field, merged: dict, override: dict) -> QWidget:
        container = QWidget()
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 2, 0, 2)
        outer.setSpacing(1)

        row = QHBoxLayout()
        row.setSpacing(10)
        overridden = has_override(override, spec.key)
        current = get_path(merged, spec.key)
        if spec.kind == "model":
            # The row is a provider-specific view: its value lives under the
            # provider's key, not under the schema alias.
            current = tts_model_value(merged)
        self._settings_original[spec.key] = current

        label = QLabel(f"{spec.label}{' *' if overridden else ''}")
        label.setObjectName("fieldLabel")
        label.setWordWrap(True)
        if spec.i18n_key:
            label.setText(f"{i18n.t(spec.i18n_key, self.language)}{' *' if overridden else ''}")
        if overridden:
            label.setToolTip(f"overridden in {self.store.user_path}")
        outer.addWidget(label)

        widget: QWidget
        if spec.kind == "bool":
            box = QCheckBox("On")
            box.setObjectName("toggle")
            box.setChecked(bool(current))
            box.toggled.connect(lambda on, b=box: b.setText("On" if on else "Off"))
            box.setText("On" if box.isChecked() else "Off")
            widget = box
            row.addWidget(box)
            row.addStretch(1)
        elif spec.kind == "choice":
            combo = self._build_choice_combo(
                spec,
                merged,
                current,
                self._settings_original.get(spec.key),
            )
            widget = combo
            row.addWidget(combo)
            row.addStretch(1)
        elif spec.kind == "model":
            # One control for the active provider: Kokoro voices, or Sarvam's
            # bulbul:v3 (only with its key). The popup is filterable as you
            # type; an unknown id is refused on Save and reverted.
            host = QWidget()
            host_layout = QVBoxLayout(host)
            host_layout.setContentsMargins(0, 0, 0, 0)
            host_layout.setSpacing(2)
            combo = TtsModelCombo(
                tts_model_options(merged), tts_model_value(merged)
            )
            active = QLabel("")
            active.setObjectName("modelActive")
            active.setWordWrap(True)
            note = QLabel("")
            note.setObjectName("muted")
            note.setWordWrap(True)
            preview_button = QPushButton("Hear it")
            preview_button.setObjectName("modelPreviewButton")
            preview_button.setToolTip(
                "Hear the fixed sample with the selected model/voice"
            )
            preview_button.clicked.connect(
                lambda *_, key=spec.key, c=combo: self._preview_model_row(c)
            )
            self._model_preview_buttons[spec.key] = preview_button
            model_row = QHBoxLayout()
            model_row.setSpacing(6)
            model_row.addWidget(combo, 1)
            model_row.addWidget(preview_button, 0, Qt.AlignmentFlag.AlignVCenter)
            host_layout.addLayout(model_row)
            host_layout.addWidget(active)
            host_layout.addWidget(note)
            self._advanced_only(active)
            self._advanced_only(note)
            preview_note = QLabel("")
            preview_note.setObjectName("muted")
            preview_note.setWordWrap(True)
            host_layout.addWidget(preview_note)
            self._model_preview_notes[spec.key] = preview_note
            widget = combo
            row.addWidget(host, 1)
            self._model_labels[spec.key] = (combo, active, note)
            combo.currentTextChanged.connect(
                lambda *_, key=spec.key: self._refresh_model_labels(key)
            )
            combo.editTextChanged.connect(
                lambda *_, key=spec.key: self._refresh_model_labels(key)
            )
            combo.currentTextChanged.connect(
                lambda *_, key=spec.key: self._clear_model_preview_note(key)
            )
        elif spec.kind == "int":
            spin = QSpinBox()
            spin.setRange(int(spec.minimum if spec.minimum is not None else -1_000_000),
                          int(spec.maximum if spec.maximum is not None else 1_000_000))
            try:
                spin.setValue(int(current if current is not None else 0))
            except (TypeError, ValueError):
                spin.setValue(0)
            widget = spin
            row.addWidget(spin)
            row.addStretch(1)
        elif spec.kind == "float":
            spin_f = QDoubleSpinBox()
            spin_f.setDecimals(2)
            spin_f.setSingleStep(float(spec.step or 0.05))
            spin_f.setRange(float(spec.minimum if spec.minimum is not None else -1_000_000.0),
                            float(spec.maximum if spec.maximum is not None else 1_000_000.0))
            try:
                spin_f.setValue(float(current if current is not None else 0.0))
            except (TypeError, ValueError):
                spin_f.setValue(0.0)
            widget = spin_f
            row.addWidget(spin_f)
            row.addStretch(1)
        elif spec.key == "wake.push_to_talk.device":
            # Manual override for the auto-detected input. Editable so a name
            # that PortAudio reports differently can still be typed in.
            combo = QComboBox()
            combo.setEditable(True)
            combo.addItem("", "")
            combo.lineEdit().setPlaceholderText("Mac's default microphone")
            try:
                for entry in mic.list_input_devices():
                    combo.addItem(entry["name"], entry["name"])
            except Exception:  # noqa: BLE001 - no PortAudio: the box still works
                pass
            current_text = "" if current is None else str(current)
            index = combo.findData(current_text)
            if index >= 0:
                combo.setCurrentIndex(index)
            else:
                combo.setEditText(current_text)
            combo.setToolTip(
                "Empty = system default. Auto-detected at launch; device_fallback "
                "in config/jarvis.yaml covers a dead primary."
            )
            widget = combo
            row.addWidget(combo, 1)
        else:
            line = QLineEdit()
            if spec.kind == "list":
                text = ", ".join(str(item) for item in current) if isinstance(current, list) \
                    else str(current or "")
            else:
                text = "" if current is None else str(current)
            line.setText(text)
            if spec.placeholder:
                line.setPlaceholderText(spec.placeholder)
            if spec.kind == "secret_name":
                line.setToolTip("The NAME of an environment variable, never the secret itself")
            if spec.kind == "secret":
                # Password-style: masked in the UI, never echoed. The value is
                # not config - it goes to the Keychain on Save and the override
                # only gets the env-var NAME.
                line.setEchoMode(QLineEdit.EchoMode.Password)
                line.setPlaceholderText(
                    spec.placeholder or "Paste the key (stored in the Keychain)"
                )
                line.setToolTip(
                    "Stored in the macOS Keychain, never in config or logs. "
                    "Leave empty to keep the stored key."
                )
                # Typing a key makes Sarvam selectable in the same form/Save.
                line.textChanged.connect(lambda *_: self._on_sarvam_key_edited())
            widget = line
            row.addWidget(line, 1)
        outer.addLayout(row)

        if spec.key == SARVAM_KEY_FIELD:
            self._add_sarvam_key_controls(outer, row)

        # "unsaved changes" dot: every widget reports edits through _update_dirty.
        if isinstance(widget, QCheckBox):
            widget.toggled.connect(lambda *_: self._update_dirty())
        elif isinstance(widget, QComboBox):
            widget.currentTextChanged.connect(lambda *_: self._update_dirty())
        elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            widget.valueChanged.connect(lambda *_: self._update_dirty())
        elif isinstance(widget, QLineEdit):
            widget.textChanged.connect(lambda *_: self._update_dirty())
            if spec.key != SARVAM_KEY_FIELD:
                widget.editingFinished.connect(
                    lambda w=widget: (w.setModified(False), self._schedule_apply())
                )

        if isinstance(widget, QWidget):
            a11y.describe(widget, spec.label, spec.help or "", focus=False)

        if spec.help:
            help_label = QLabel(spec.help)
            help_label.setObjectName("muted")
            help_label.setWordWrap(True)
            help_label.setContentsMargins(0, 0, 0, 2)
            if spec.key == TTS_MODEL_KEY:  # model ids and key names
                self._advanced_only(help_label)
            outer.addWidget(help_label)

        if spec.key == "app.theme" and isinstance(widget, QComboBox):
            # A view preference: apply it immediately and persist it in the
            # override (see _set_theme_live); it is not a Save-only field.
            # currentIndexChanged + itemData, not currentTextChanged: the
            # label may be translated ("Follow system") while the stored
            # value must stay the key ("system").
            widget.currentIndexChanged.connect(
                lambda _index: self._set_theme_live(str(widget.itemData(_index)))
            )
            motion = QCheckBox("Reduce motion (still orb, no pulsing)")
            motion.setObjectName("reduceMotion")
            motion.setChecked(self._reduce_motion)
            motion.setAccessibleName("Reduce motion")
            motion.setAccessibleDescription(
                "Turns off the orb animation and the pulsing microphone."
            )
            motion.toggled.connect(self._set_reduce_motion)
            outer.addWidget(motion)
            self.reduce_motion_box = motion

        error = QLabel("")
        error.setObjectName("error")
        error.setWordWrap(True)
        error.setContentsMargins(0, 0, 0, 2)
        error.setVisible(False)
        outer.addWidget(error)

        self._settings_rows[spec.key] = FieldRow(
            spec, widget, error, container, row_layout=row
        )
        return container

    # -- Sarvam key (Keychain) controls -----------------------------------

    def _add_sarvam_key_controls(self, outer: QVBoxLayout, row: QHBoxLayout) -> None:
        """Show whether a key is stored and offer 'Remove key' (with confirm)."""
        try:
            stored = self.keychain.contains(
                SARVAM_KEYCHAIN_SERVICE, SARVAM_API_KEY_ENV
            )
        except KeychainError as exc:
            stored = False
            note = f"Keychain unavailable: {exc}"
        else:
            note = (
                "Stored in the macOS Keychain (service AI-OS, account "
                "SARVAM_API_KEY)."
                if stored
                else "No key stored in the Keychain. Paste one above and Save."
            )
        status = QLabel(note)
        status.setObjectName("muted")
        status.setWordWrap(True)
        outer.addWidget(status)
        if not stored:
            return
        remove = QPushButton(i18n.t("voice.sarvam.key.remove", self.language))
        remove.setObjectName("danger")
        remove.setToolTip(
            "Delete the stored key from the Keychain and turn Sarvam off "
            "(provider and TTS stage switch to Kokoro)."
        )
        remove.clicked.connect(self._remove_sarvam_key)
        row.addWidget(remove)

    def _on_sarvam_key_edited(self) -> None:
        """Keep the provider choice in sync with an unsaved key in the form.

        The row was built before the key existed, so Sarvam was rendered as
        unavailable; typing a key (and later clearing it) rebuilds that one
        combo in place so the user can pick Sarvam and the model in the same
        Save. Only the provider row is touched - the form is not rebuilt, so
        focus and the other fields are untouched.
        """
        row = self._settings_rows.get("voice_selection.provider")
        if row is None or not isinstance(row.widget, QComboBox):
            return
        secret = self._settings_rows.get(SARVAM_KEY_FIELD)
        widget = secret.widget if secret is not None else None
        text = widget.text().strip() if isinstance(widget, QLineEdit) else ""
        if text:
            if "sarvam" not in (row.spec.disabled or {}):
                return  # already selectable
            self._sarvam_key_assumed = True
            disabled = {k: v for k, v in row.spec.disabled.items() if k != "sarvam"}
        else:
            if not getattr(self, "_sarvam_key_assumed", False):
                return
            self._sarvam_key_assumed = False
            disabled = dict(row.spec.disabled)
        fresh = replace(row.spec, disabled=disabled)
        current = str(
            get_path(self._settings_merged, "voice_selection.provider") or "kokoro"
        )
        combo = self._build_choice_combo(
            fresh,
            self._settings_merged,
            current,
            self._settings_original.get(row.spec.key),
        )
        layout = row.row_layout
        old = row.widget
        if layout is None or not isinstance(old, QComboBox):
            return
        layout.removeWidget(old)
        old.deleteLater()
        layout.insertWidget(max(layout.count() - 1, 0), combo)
        row.widget = combo
        row.spec = fresh
        self._settings_rows["voice_selection.provider"] = row
        self._retarget_tts_model()
        self._refresh_model_labels()
        self._update_dirty()

    def _remove_sarvam_key(self) -> None:
        """Delete the stored key after confirmation, then disable Sarvam."""
        if not self._confirm(
            i18n.t("voice.sarvam.key.remove.title", self.language),
            i18n.t("voice.sarvam.key.remove.message", self.language),
        ):
            return
        result = remove_sarvam_key(self.store, keychain_backend=self.keychain)
        if not result.get("ok"):
            self._set_settings_status(
                f"not saved: {result.get('error')}", ok=False
            )
            return
        self.log.write(
            "settings: removed the Sarvam key from the Keychain and disabled Sarvam"
        )
        self._render_settings()
        self._refresh_voice_model_label()
        self._reload_data_after_save()
        self._set_settings_status(
            i18n.t("voice.sarvam.key.removed", self.language), ok=True
        )

    # -- TTS model control ------------------------------------------------

    def _model_provider(self) -> str:
        """The provider selected in the form (live widget, not the disk)."""
        row = self._settings_rows.get("voice_selection.provider")
        widget = row.widget if row is not None else None
        if isinstance(widget, QComboBox):
            data = widget.currentData()
            if data:
                return str(data)
        return str(get_path(self._settings_merged, "voice_selection.provider") or "kokoro")

    def _provider_name(self, provider: str) -> str:
        return "Sarvam" if provider == "sarvam" else "Kokoro"

    def _sarvam_reason(self) -> str:
        sarvam = get_path(self.store.merged(), "voice_selection.sarvam") or {}
        api_env = str(sarvam.get("api_key_env") or "SARVAM_API_KEY")
        return f"${api_env} is not set"

    def _model_options(self, provider: str) -> list[dict]:
        """Model options for the form's provider.

        An unsaved key in the password field counts as available, so the user
        can pick a Sarvam model in the same Save as pasting the key.
        """
        available = None
        if provider == "sarvam":
            row = self._settings_rows.get(SARVAM_KEY_FIELD)
            widget = row.widget if row is not None else None
            if isinstance(widget, QLineEdit) and widget.text().strip():
                available = True
        return tts_model_options(self._settings_merged, provider, available=available)

    def _model_preview_reason(self) -> str:
        """Why Preview is disabled (empty string when it is available)."""
        provider = self._model_provider()
        if provider == "sarvam" and not self._model_options(provider):
            # No key in the environment or the Keychain: the selected Sarvam
            # model cannot be previewed (or spoken) - say so, in the warning
            # style, and keep the Kokoro engine as the real one.
            return self._t("voice.model.sarvam_unavailable")
        return ""

    def _update_model_preview_state(self, key: str = TTS_MODEL_KEY) -> None:
        button = self._model_preview_buttons.get(key)
        if button is None:
            return
        reason = self._model_preview_reason()
        button.setEnabled(not reason)
        button.setToolTip(
            reason or "Hear the fixed sample with the selected model/voice"
        )

    def _refresh_model_labels(self, key: str = TTS_MODEL_KEY) -> None:
        """Refresh the active-model line under the model control."""
        pair = getattr(self, "_model_labels", {}).get(key)
        if pair is None:
            return
        _combo, active, note = pair
        provider = self._model_provider()
        options = self._model_options(provider)
        text = _combo.value()
        if not options:
            # Sarvam selected with no key: never render the selection as the
            # active engine - warn in the warning style and name Kokoro.
            active.setObjectName("modelBad")
            if provider == "sarvam":
                active.setText(self._t("voice.model.sarvam_unavailable"))
                note.setText(self._t("voice.model.engine_kokoro"))
            else:
                active.setText(
                    self._t("voice.model.unavailable", reason=self._sarvam_reason())
                )
                note.setText(
                    self._t("voice.model.none", provider=self._provider_name(provider))
                )
            self._update_model_preview_state(key)
            repolish(active)
            return
        self._update_model_preview_state(key)
        option = next((o for o in options if o["id"] == text), None)
        if option is None:
            active.setObjectName("modelBad")
            active.setText(
                self._t(
                    "voice.model.pending",
                    value=text or "—",
                    provider=self._provider_name(provider),
                )
            )
            note.setText(self._t("voice.model.hint"))
            repolish(active)
            return
        active.setObjectName("modelActive")
        active.setText(
            self._t(
                "voice.model.active",
                provider=option["provider_name"],
                model=option["model"],
                voice=option["voice"],
                language=option["language"],
            )
        )
        note.setText(
            self._t(
                "voice.model.count_one" if len(options) == 1 else "voice.model.count",
                n=len(options),
            )
        )
        repolish(active)

    def _clear_model_preview_note(self, key: str) -> None:
        note = self._model_preview_notes.get(key)
        if note is not None:
            note.setText("")
            note.setVisible(False)

    def _preview_model_row(self, combo) -> None:
        """Preview the model/voice in the model row (draft or saved)."""
        provider = self._model_provider()
        reason = self._model_preview_reason()
        if reason:
            # Disabled button, but keyboard/queue paths can still call here:
            # refuse with the same warning instead of spending a preview.
            note = self._model_preview_notes.get(TTS_MODEL_KEY)
            if note is not None:
                note.setText(reason)
                note.setVisible(True)
            return
        model_id = combo.value()
        if not model_id:
            note = self._model_preview_notes.get(TTS_MODEL_KEY)
            if note is not None:
                note.setText(
                    self._t(
                        "voice.model.pending",
                        value="—",
                        provider=self._provider_name(provider),
                    )
                )
                note.setVisible(True)
            return
        self._showcase.preview_model(model_id, provider)

    def _on_showcase_state(self, target_id: str, state: str, message: str) -> None:
        """Mirror a showcase preview onto the model row's status line."""
        note = self._model_preview_notes.get(TTS_MODEL_KEY)
        if note is None:
            return
        row = self._settings_rows.get(TTS_MODEL_KEY)
        combo = row.widget if row is not None else None
        current = combo.value() if isinstance(combo, TtsModelCombo) else ""
        if target_id != current:
            return
        note.setText(message or "")
        note.setVisible(bool(message))

    def _ensure_showcase_ledger(self):
        """The showcase ledger (cumulative Sarvam cap, tmp log in tests)."""
        if self._showcase_ledger is None:
            self._showcase_ledger = ledger_for_config(self.store.merged())
        return self._showcase_ledger

    def _retarget_tts_model(self) -> None:
        """Point the model control at the provider selected in the form."""
        row = self._settings_rows.get(TTS_MODEL_KEY)
        if row is None or not isinstance(row.widget, TtsModelCombo):
            return
        provider = self._model_provider()
        options = self._model_options(provider)
        current = tts_model_value(self._settings_merged, provider)
        row.widget.set_options(options, current)
        self._settings_original[TTS_MODEL_KEY] = current
        self._clear_model_preview_note(TTS_MODEL_KEY)
        self._refresh_model_labels(TTS_MODEL_KEY)
        self._update_dirty()

    def _wire_tts_model(self) -> None:
        """Keep the model control in sync when the provider changes."""
        row = self._settings_rows.get("voice_selection.provider")
        if row is None or not isinstance(row.widget, QComboBox):
            return
        row.widget.currentTextChanged.connect(lambda _text: self._retarget_tts_model())

    def _voice_model_option(self) -> dict | None:
        merged = self.store.merged()
        provider = str(get_path(merged, "voice_selection.provider") or "kokoro")
        options = tts_model_options(merged, provider, backend=self.keychain)
        value = tts_model_value(merged, provider)
        if not options:
            return None
        return next((o for o in options if o["id"] == value), options[0])

    def _kokoro_option(self, merged: dict) -> dict | None:
        """The Kokoro voice the fallback engine would use."""
        options = tts_model_options(merged, "kokoro", backend=self.keychain)
        if not options:
            return None
        value = str(get_path(merged, "tts.kokoro.voice") or "")
        return next((o for o in options if o["id"] == value), options[0])

    def _voice_model_state(self) -> tuple[str, str]:
        """(text, objectName) for the sidebar voice-model line.

        Sarvam selected without a key is a selection, not an active engine:
        show the warning (modelBad) and never the green "active" style.
        """
        merged = self.store.merged()
        provider = str(get_path(merged, "voice_selection.provider") or "kokoro")
        if provider == "sarvam" and not sarvam_key_available(merged, self.keychain):
            return self._t("voice.model.sarvam_unavailable"), "modelBad"
        option = self._voice_model_option()
        if option is None:
            return self._t("voice.model.unavailable", reason=self._sarvam_reason()), "modelBad"
        return (
            self._t(
                "voice.model.panel",
                provider=option["provider_name"],
                model=option["model"],
                voice=option["voice"],
                language=option["language"],
            ),
            "modelActive",
        )

    def _voice_model_text(self) -> str:
        """The sidebar's active-model line (provider + model + voice + language)."""
        option = self._voice_model_option()
        if option is None:
            return self._t("voice.model.unavailable", reason=self._sarvam_reason())
        return self._t(
            "voice.model.panel",
            provider=option["provider_name"],
            model=option["model"],
            voice=option["voice"],
            language=option["language"],
        )

    def _voice_model_short(self) -> str:
        """Compact model suffix for subtitles and bubble meta.

        With Sarvam selected but keyless the pipeline falls back to Kokoro,
        so the short label names the engine that actually runs instead of
        advertising the unavailable selection.
        """
        merged = self.store.merged()
        provider = str(get_path(merged, "voice_selection.provider") or "kokoro")
        if provider == "sarvam" and not sarvam_key_available(merged, self.keychain):
            option = self._kokoro_option(merged)
            if option is None:
                return self._t("voice.model.sarvam_unavailable")
            return self._t(
                "voice.model.bubble",
                provider=option["provider_name"],
                voice=option["voice"],
                language=option["language"],
            )
        option = self._voice_model_option()
        if option is None:
            return self._t("voice.model.unavailable", reason=self._sarvam_reason())
        return self._t(
            "voice.model.bubble",
            provider=option["provider_name"],
            voice=option["voice"],
            language=option["language"],
        )

    def _refresh_voice_model_label(self) -> None:
        label = getattr(self, "voice_model", None)
        if label is None:
            return
        text, object_name = self._voice_model_state()
        label.setText(text)
        if label.objectName() != object_name:
            # The same words must not be green while Sarvam is unavailable.
            label.setObjectName(object_name)
            repolish(label)

    def _apply_initial_theme(self) -> None:
        """Apply the saved theme before the shell is built (row 2508).

        ``_sync_theme_from_config`` only reacts when the stored theme differs
        from the running one. That is right for a live reload, but wrong at
        construction: on a fresh ``QApplication`` (scripts, a real launch
        without ``ensure_app``) the names match while no stylesheet has been
        installed yet, leaving a bare light rail above a dark HUD canvas.
        Applying here always is idempotent and makes the resolved theme the
        one every page records at build time.
        """
        stored = str(get_path(self.store.merged(), "app.theme") or "system")
        self._apply_theme_to_window(stored)

    def _sync_theme_from_config(self) -> None:
        """Apply the saved app.theme if it differs from the running theme."""
        theme = str(get_path(self.store.merged(), "app.theme") or "system")
        resolved = resolve_theme(theme)
        if getattr(self, "_theme_name", "dark") != resolved:
            self._apply_theme_to_window(theme)

    def _theme_tokens(self) -> dict[str, str]:
        """The token set of the running theme (for painted icons)."""
        return THEMES.get(getattr(self, "_theme_name", DEFAULT_THEME), THEMES[DEFAULT_THEME])

    def _apply_theme_to_window(self, theme: str) -> str:
        """Apply a theme to the running app and repaint painted icons."""
        app = QApplication.instance()
        if not isinstance(app, QApplication):
            app = ensure_app()
        resolved = apply_theme(app, theme)
        self._theme_name = resolved
        dock = getattr(self, "chat_dock", None)
        apply_dock_theme = getattr(dock, "apply_theme", None)
        if callable(apply_dock_theme):
            try:
                apply_dock_theme(resolved)
            except Exception:  # noqa: BLE001 - one widget must not stop a theme switch
                self.log.write("chat dock: apply_theme failed:\n" + traceback.format_exc())
        tokens = THEMES[resolved]
        logo = getattr(self, "brand_logo", None)
        if logo is not None:
            logo_size = 26 if getattr(self, "_rail_collapsed", False) else 28
            logo.setFixedSize(logo_size, logo_size)
            logo.setPixmap(logo_pixmap(logo_size, tokens["accent"]))
        for name, button in self.nav_buttons.items():
            button.setIcon(
                make_icon(
                    name,
                    tokens["accent"] if button.isChecked() else tokens["text_faint"],
                    RAIL_ICON_SIZE,
                )
            )
        for glow in getattr(self, "_nav_glow", {}).values():
            glow_colour = QColor(tokens["accent"])
            glow_colour.setAlpha(170)
            glow.setColor(glow_colour)
        rail_toggle = getattr(self, "rail_toggle", None)
        if rail_toggle is not None:
            rail_toggle.setIcon(
                make_icon(
                    "expand" if getattr(self, "_rail_collapsed", False) else "collapse",
                    tokens["text_dim"],
                    16,
                )
            )
        self._refresh_more_button()
        hud_page = getattr(self, "hud_page", None)
        if hud_page is not None:
            hud_page.apply_theme(resolved)
        for page in self._hud_extension_pages():  # row 2496: sibling HUD pages
            apply = getattr(page, "apply_theme", None)
            if callable(apply):
                apply(resolved)
        return resolved

    def _set_theme_live(self, value: str) -> None:
        """Apply the picked theme now and persist it as app.theme.

        Theme is a view preference, so it is written as soon as it is picked
        (no need to press Save for it); Save still owns every other field.
        """
        resolved = self._apply_theme_to_window(value)
        current = str(get_path(self._settings_merged, "app.theme") or "system")
        if str(value) != current:
            result = self.store.save({"app.theme": value})
            if result.get("ok"):
                self._settings_merged = self.store.merged()
                self._settings_original["app.theme"] = value
                self.log.write(f"theme: {value} (applied as {resolved})")
            else:
                self._set_settings_status(
                    f"theme not saved: {result.get('error')}", ok=False
                )
        self._update_dirty()

    def _panel_subtitle(self, key: str) -> str:
        if key == "chat":  # no subtitle; the voice model is an Advanced detail
            return self._voice_model_short() if self._advanced else ""
        return i18n.t(f"panel.{key}", self.language)

    def _collect_settings_changes(self) -> dict[str, object]:
        changes: dict[str, object] = {}
        for key, row in self._settings_rows.items():
            value = row.value()
            original = self._settings_original.get(key)
            if _same_value(original, value):
                continue
            changes[key] = value
        return changes

    def _clear_field_errors(self) -> None:
        for row in self._settings_rows.values():
            row.set_error(None)

    def save_settings(self, _checked: bool = False, *, only: dict | None = None) -> dict:
        """Validate and write; returns the store result (also used by tests)."""
        self._clear_field_errors()
        changes = dict(only) if only is not None else self._collect_settings_changes()
        if not changes:
            self._set_settings_status("nothing changed", ok=None)
            return {"ok": True, "changes": {}, "written": None}

        # Same rule the store enforces, applied per field first so the message
        # can point at the row the user has to fix. The model row is skipped:
        # its valid values depend on the active provider, and the store (which
        # sees the pending provider change) owns that check.
        for group in self._settings_groups:
            for spec in group.fields:
                if spec.key not in changes:
                    continue
                if spec.kind == "model":
                    continue
                ok, message = SettingsStore._check_value(spec, changes[spec.key])
                if not ok:
                    row = self._settings_rows.get(spec.key)
                    if row is not None:
                        row.set_error(message)
                    self._set_settings_status(f"not saved: {message}", ok=False)
                    return {"ok": False, "error": message, "changes": changes}

        # Validate the model against the active provider's catalog and revert
        # the control to the last working model, with a localized reason.
        if TTS_MODEL_KEY in changes:
            provider = str(
                changes.get("voice_selection.provider")
                or get_path(self._settings_merged, "voice_selection.provider")
                or "kokoro"
            )
            # A key typed in the password field (not stored yet) makes the
            # Sarvam model available for this same Save.
            pending_key = None
            if SARVAM_KEY_FIELD in changes:
                raw = changes[SARVAM_KEY_FIELD]
                pending_key = "" if raw is None else str(raw)
            available = (
                True
                if provider == "sarvam" and pending_key and pending_key.strip()
                else None
            )
            ok, message = validate_tts_model(
                self._settings_merged,
                changes[TTS_MODEL_KEY],
                provider=provider,
                available=available,
            )
            if not ok:
                options = tts_model_options(
                    self._settings_merged, provider, available=available
                )
                row = self._settings_rows.get(TTS_MODEL_KEY)
                previous = self._settings_original.get(TTS_MODEL_KEY)
                if row is not None and isinstance(row.widget, TtsModelCombo):
                    row.widget.revert_to(str(previous or ""))
                if row is not None:
                    row.set_error(
                        self._t(
                            "voice.model.invalid",
                            value=changes[TTS_MODEL_KEY],
                            provider=self._provider_name(provider),
                            options=", ".join(o["id"] for o in options),
                        )
                    )
                self._set_settings_status("not saved: model unavailable", ok=False)
                return {"ok": False, "error": message, "changes": changes}

        if "wake.push_to_talk.device" in changes:  # one mic choice for talk key and wake word
            changes["wake.wake_word.device"] = changes["wake.push_to_talk.device"]
        result = self.store.save(changes)
        if not result.get("ok"):
            message = result.get("error") or "save failed"
            self._set_settings_status(f"not saved: {message}", ok=False)
            for key in changes:
                row = self._settings_rows.get(key)
                if row is None:
                    continue
                if key == TTS_MODEL_KEY and isinstance(row.widget, TtsModelCombo):
                    row.widget.revert_to(str(self._settings_original.get(key) or ""))
                row.set_error("not saved - see the message above")
            return result

        warnings = result.get("warnings") or []
        where = result.get("written") or str(self.store.user_path)
        text = f"saved to {where}"
        if result.get("secret_saved"):
            text += " · key stored in the Keychain"
        if warnings:
            text += " · " + " · ".join(warnings)
        # Log field names only: the password field is not config and its value
        # must never reach the app log.
        logged = [key for key in sorted(changes) if key != SARVAM_KEY_FIELD]
        if result.get("secret_saved"):
            logged.append("voice_selection.sarvam.api_key (→ Keychain)")
        self.log.write(f"settings saved: {', '.join(logged)} -> {where}")
        self.language = _ui_language(self.store)
        if only is None or _RERENDER_KEYS & set(changes):
            self._render_settings()
        else:
            self._settings_original.update(changes)
        self._refresh_voice_model_label()
        self._set_settings_status(text if self._advanced else "Saved.", ok=True)
        self._reload_data_after_save()
        self._sync_voice_flags()
        self._apply_language_ui()
        return result

    def _reload_data_after_save(self) -> None:
        self.data = DashboardData(self.config_path)
        self._apply_mic_settings()
        for key in self.panels:
            if key not in ("settings", "chat"):
                refresh = getattr(self, f"_refresh_{key}", None)
                if callable(refresh):
                    try:
                        refresh()
                    except Exception:  # noqa: BLE001 - a panel must not block a save
                        pass
        # D6: the dock mounted with the old name keeps the old hint, so every
        # apply/rename path re-pushes the name into it (guarded; never blocks).
        self._sync_dock_agent_name()

    def _sync_dock_agent_name(self) -> None:
        """Push the current agent name into the chat dock and every built page.

        D6: they mount with the name from the store, but a later rename in
        Settings or the welcome screen never reached them. Anything with a
        ``set_agent_name`` gets it here; this is the single guarded hook for
        every save/reload/reset path, and it never changes the current page.
        """
        dock = getattr(self, "chat_dock", None)  # first and by name: it may not be our child
        for widget in dict.fromkeys([dock, *self.findChildren(QWidget)]):
            set_name = getattr(widget, "set_agent_name", None)
            if not callable(set_name):
                continue
            try:
                set_name(str(get_path(self.store.merged(), "app.name", "AI assistant")))
            except Exception:  # noqa: BLE001 - one broken page must not stop the others
                self.log.write(f"{type(widget).__name__}: set_agent_name failed:\n"
                               + traceback.format_exc())

    def reload_settings(self) -> None:
        self.store = SettingsStore(self.config_path, keychain=self.keychain)
        self.data = DashboardData(self.config_path)
        self.language = _ui_language(self.store)
        self._render_settings()
        self._refresh_voice_model_label()
        self._reload_data_after_save()
        self._set_settings_status("reloaded from disk", ok=None)
        self._sync_voice_flags()
        self._apply_language_ui()
        self.log.write("settings reloaded")

    def reset_all_settings(self) -> None:
        if not self._confirm("Reset every override?", 
                             f"Delete {self.store.user_path} and fall back to the shipped config?"):
            return
        result = self.store.clear()
        if not result.get("ok"):
            self._set_settings_status(f"reset failed: {result.get('error')}", ok=False)
            return
        self.log.write(f"settings override cleared: {self.store.user_path}")
        self._render_settings()
        self._set_settings_status(f"override cleared ({self.store.user_path})", ok=None)
        self._sync_dock_agent_name()

    def reset_group(self, group) -> None:
        keys = [spec.key for spec in group.fields if has_override(self._settings_override, spec.key)]
        # The Model row lives under the provider's key in the override.
        provider = str(
            get_path(self._settings_merged, "voice_selection.provider") or "kokoro"
        )
        target = tts_model_target(provider)
        if has_override(self._settings_override, target) and target not in keys:
            keys.append(target)
        if not keys:
            self._set_settings_status(f"{group.title}: nothing to reset", ok=None)
            return
        result = self.store.reset(keys)
        if not result.get("ok"):
            self._set_settings_status(f"reset failed: {result.get('error')}", ok=False)
            return
        self._render_settings()
        self._set_settings_status(f"{group.title}: reset to defaults ({len(keys)} key(s))", ok=None)

    def test_connection(self, group) -> None:
        if group.test == "wake":
            self.test_wake_word("settings")
            return
        merged = dict(self._settings_merged)
        self._set_settings_status(f"testing {group.test}…", ok=None)

        def work() -> tuple[bool, str]:
            from . import settings as st

            if group.test == "imap":
                imap = ((merged.get("email") or {}).get("imap") or {})
                return st.test_imap(imap.get("host", ""), imap.get("port", 993),
                                    imap.get("username", ""), imap.get("password_env", ""))
            if group.test == "calendar":
                return st.test_calendar(merged)
            profile = str(get_path(merged, "llm.active_profile") or "splash")
            prof = dict(get_path(merged, f"llm.profiles.{profile}") or {})
            base = prof.get("base_url", "")
            if prof.get("stage") == "ollama_native":
                return st.test_ollama(base)
            return st.test_llm(base)

        def done(result) -> None:
            ok, message = result
            self._set_settings_status(
                f"{group.title} test: {'ok' if ok else 'failed'} — {message}", ok=ok
            )

        self._run_bg(work, done, label=f"test {group.test}")

    def _set_settings_status(self, message: str, ok: bool | None) -> None:
        self.config_status.setText(message)
        self.config_status.setObjectName(
            "statusOk" if ok else ("statusBad" if ok is False else "statusMuted")
        )
        repolish(self.config_status)

    def _confirm(self, title: str, text: str) -> bool:
        if len(text) > 400 or text.count("\n") > 8:
            return self._confirm_long(title, text)
        answer = QMessageBox.question(
            self, title, text,
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Ok,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Ok

    def _confirm_long(self, title: str, text: str) -> bool:
        """A long preview scrolls, so OK and Cancel stay on screen. Cancel is the default."""
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        layout = QVBoxLayout(dialog)
        view = QPlainTextEdit()
        view.setPlainText(text)  # plain text: a saved fact cannot inject markup
        view.setReadOnly(True)
        layout.addWidget(view)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok
        )
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setDefault(True)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        screen = self.screen().availableGeometry()
        dialog.resize(min(560, screen.width() - 80), min(460, screen.height() - 120))
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        dialog.deleteLater()
        return accepted

    def _reveal_override(self) -> None:
        path = self.store.user_path
        try:
            subprocess.run(["/usr/bin/open", "-R", str(path)], check=False)
        except OSError:
            pass
        self._set_settings_status(f"override file: {path}", ok=None)

    def _open_app_log(self) -> None:
        if self.log.path is None:
            self._set_status("no app log configured")
            return
        try:
            subprocess.run(["/usr/bin/open", str(self.log.path)], check=False)
        except OSError:
            self._set_status(f"app log: {self.log.path}")

    def _about(self) -> None:
        QMessageBox.about(
            self,
            "About AI-OS",
            f"<b>AI-OS</b> {VERSION}<br>"
            "Native desktop shell - PySide6 / Qt 6.<br><br>"
            f"config: {self.config_path}<br>"
            f"override: {self.store.user_path}<br>"
            f"replies: {reply_path()}<br><br>"
            "Everything runs locally on this Mac.",
        )

    # -- layout / persistence ---------------------------------------------

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._reflow_cards()

    def _reflow_cards(self) -> None:
        """2-4 card columns depending on the window width (never 1, never 5)."""
        grid = getattr(self, "command_grid", None)
        cards = getattr(self, "command_cards", None)
        if grid is None or not cards:
            return
        width = max(
            self.stack.width() if hasattr(self, "stack") else 0,
            self.width() - 260,
        )
        columns = max(2, min(4, max(2, int(width) // 260)))  # 3 tiles fit one row from ~780 px
        columns = min(columns, len(cards))  # 3 tiles: one row when there is room
        if columns == getattr(self, "_command_columns", 0):
            return
        self._command_columns = columns
        for card in cards:
            grid.removeWidget(card)
        for index, card in enumerate(cards):
            grid.addWidget(card, index // columns, index % columns)
        for column in range(4):
            grid.setColumnStretch(column, 1 if column < columns else 0)
        rows = (len(cards) + columns - 1) // columns
        # The Advanced activity strip always sits under the tiles, never over them.
        extra = getattr(self, "command_activity_card", None)
        if extra is not None:
            grid.removeWidget(extra)
            grid.addWidget(extra, rows, 0, 1, columns)
        for row in range(4):
            grid.setRowStretch(row, 1 if row < rows else 0)

    def _settings_file(self):
        return QSettings("Dipesh", "AI-OS")

    def _restore_state(self) -> None:
        """Remember the panel and window size (skipped in tests via env)."""
        if os.environ.get("JARVIS_NO_QSETTINGS"):
            return
        try:
            settings = self._settings_file()
            size = settings.value("window/size")
            if size is not None:
                self.resize(size)
            panel = settings.value("window/panel")
            if panel:
                self._initial_panel = str(panel)
        except Exception as exc:  # noqa: BLE001 - a preference must never block launch
            self.log.write(f"could not restore window state: {exc}")

    def _save_state(self) -> None:
        if os.environ.get("JARVIS_NO_QSETTINGS"):
            return
        try:
            settings = self._settings_file()
            settings.setValue("window/size", self.size())
            settings.setValue("window/panel", self._current_key())
        except Exception as exc:  # noqa: BLE001
            self.log.write(f"could not save window state: {exc}")

    # -- tray (P3-02 / C-OJ-06) -------------------------------------------

    def _tray_flag(self) -> bool:
        """Is the tray wanted? `app.tray` (off by default), env wins."""
        env = os.environ.get("JARVIS_QT_TRAY")
        if env is not None:
            return env.strip().lower() in ("1", "true", "yes", "on")
        try:
            return bool(get_path(self.store.merged(), "app.tray", False))
        except Exception:  # noqa: BLE001 - a broken config keeps the default
            return False

    def _install_tray(self, *, tray=None, enabled: bool | None = None) -> None:
        """Attach the menu-bar tray; an injected `tray` is the test seam.

        No login item is installed here or anywhere else (D-16): this only
        owns the icon and its four actions.
        """
        wanted = self._tray_flag() if enabled is None else bool(enabled)
        controller = tray_mod.create_tray(self, tray=tray, enabled=wanted, parent=self)
        if controller is None:
            if wanted:
                self.log.write("tray: unavailable on this platform; window only")
            else:
                self.log.write("tray: off (enable app.tray or --tray)")
            return
        self._tray = controller
        self._tray.set_state(self._voice_state)
        self._tray.set_muted(self.is_muted())
        self.log.write("tray: installed (mute, state, stop, quit)")

    def is_muted(self) -> bool:
        """True when replies are text-only (`app.speak_replies` off)."""
        return not bool(self._speak_replies)

    def set_replies_muted(self, muted: bool) -> None:
        """The one mute switch, shared by the Settings checkbox and the tray."""
        wanted = not bool(muted)
        box = getattr(self, "speak_check", None)
        if box is not None and box.isChecked() != wanted:
            box.setChecked(wanted)  # emits toggled -> _on_speak_toggled (saves)
        elif self._speak_replies != wanted:
            self._on_speak_toggled(wanted)
        else:
            self._refresh_toggle_text()
        if self._tray is not None:
            self._tray.set_muted(self.is_muted())

    def show_from_tray(self) -> None:
        """Bring the window back (tray click or a second launch)."""
        self.show()
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def focus_from_second_launch(self) -> None:
        """A second `jarvis desktop` asked this process to come forward."""
        self.log.write("desktop: second launch asked this window to focus")
        self.show_from_tray()

    def stop_from_tray(self) -> None:
        """Tray Stop: the same path as the Stop button and Esc."""
        self.log.write("tray: stop")
        self._stop_voice()

    def quit_from_tray(self) -> None:
        """Tray Quit: one close (runs teardown), then leave the event loop."""
        self._tray_quit = True
        self.log.write("tray: quit")
        try:
            self.close()
        finally:
            app = QApplication.instance()
            if app is not None:
                app.quit()

    # -- lifecycle --------------------------------------------------------

    def shutdown(self) -> None:
        """Idempotent teardown: no thread, stream or subprocess outlives it.

        macOS crash 64A6AFCD (SIGSEGV at quit) was an order-of-teardown bug:
        Python finalized its modules while sounddevice / openWakeWord /
        faster-whisper / torch threads were still live, and a cffi callback
        landed in freed memory. So: stop the loops, kill afplay, close and
        stop PortAudio, join the Python and Qt threads, then drop the model
        references *after* the joins.
        """
        if getattr(self, "_shutdown_done", False):
            return
        self._shutdown_done = True
        self._running = False
        self.log.write("desktop app shutting down")
        tray, self._tray = getattr(self, "_tray", None), None
        if tray is not None:
            try:
                tray.shutdown()  # remove the menu-bar icon first
            except Exception:  # noqa: BLE001 - shutdown must never raise
                self.log.write("shutdown: could not remove the tray icon")
        self._teardown_hotkey()
        self.unwire_killswitch()
        self._uninstall_palette()
        # Stop a showcase preview first: its QThread must not outlive the
        # window (shutdown's contract is "no thread outlives it"), and a live
        # worker at exit made Qt abort with "QThread: Destroyed while thread
        # is still running".
        showcase = getattr(self, "_showcase", None)
        if showcase is not None and getattr(showcase, "_busy", False):
            try:
                showcase.stop()
            except Exception:  # noqa: BLE001 - shutdown must never raise
                self.log.write("shutdown: could not stop the showcase preview")
        try:
            if self._haru_settings is not None and self._haru_settings.enabled:
                # Stops capture/playback, unloads the helper and restores
                # Splash before any Qt/audio teardown.
                self._haru_stop(user_initiated=False)
        except Exception:  # noqa: BLE001 - shutdown must never raise
            self.log.write("shutdown: haru teardown failed:\n" + traceback.format_exc())

        for name in (
            "_meter_timer", "_anim", "_clock_timer", "_auto_stop",
            "_listen_timer", "_handsfree_timer", "_thinking_timer",
            "_wake_supervisor", "_turn_timer", "_chat_timer",
        ):
            timer = getattr(self, name, None)
            if timer is not None:
                try:
                    timer.stop()
                except RuntimeError:  # noqa: PERF203 - a deleted QObject at quit
                    pass
        self._handsfree_left = 0

        # 0) Haru helper: stop the session/helper we spawned, restore Splash
        if getattr(self, "_haru_proc", None) is not None:
            try:
                self._haru_proc.terminate()
                try:
                    self._haru_proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._haru_proc.kill()
            except Exception:  # noqa: BLE001 - best effort
                pass
            self._haru_proc = None
        if getattr(self, "_haru_log_fh", None) is not None:
            try:
                self._haru_log_fh.close()
            except Exception:  # noqa: BLE001 - best effort
                pass
            self._haru_log_fh = None

        # 1) audio out: kill afplay so no subprocess survives the window
        try:
            self._stop_playback()
        except Exception:  # noqa: BLE001 - best effort on shutdown
            self.log.write("shutdown: could not stop playback")
        # Refuse new audio now (closed flag + generation bump); the player and
        # pipeline are really closed only after the workers are joined (step 4).
        player, self._player = self._player, None
        if player is not None:
            try:
                player.begin_close()
            except Exception:  # noqa: BLE001 - best effort on shutdown
                self.log.write("shutdown: could not stop the audio player")

        # 2) audio in: the recorder stream, the meter stream, then PortAudio
        if self.recorder.running:
            try:
                self.recorder.stop()
            except Exception:  # noqa: BLE001 - best effort on shutdown
                pass
        try:
            self.meter.stop()
        except Exception:  # noqa: BLE001 - best effort on shutdown
            pass
        try:
            stop_audio_streams()
        except Exception:  # noqa: BLE001 - best effort on shutdown
            pass

        # 3) the wake-word loop (a plain thread that may be mid-capture)
        try:
            self._wake_stop.set()
        except BaseException:  # noqa: BLE001 - best effort on shutdown
            pass
        # Row 2598: the capture layer aborts the stream within ~50 ms, so the
        # wake thread finishes its iteration quickly (no 2 s join, no log).
        try:
            self._wake_capture_stop.set()
        except BaseException:
            pass
        thread = self._wake_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
            if thread.is_alive():
                self.log.write("shutdown: wake thread still alive after 1s")

        # 4) Qt workers: ask, then wait briefly; never block the quit forever
        deadline = time.monotonic() + 2.0
        for worker in list(self._threads):
            remaining = max(0.0, deadline - time.monotonic())
            try:
                worker.quit()
                if not worker.wait(int(remaining * 1000)):
                    self.log.write(f"shutdown: worker still running: {worker.label}")
                    _orphan_worker(worker)
            except RuntimeError:  # noqa: PERF203 - already deleted
                continue
        self._threads.clear()

        # 4b) the audio stream closes only after no worker can still feed it
        if player is not None:
            try:
                player.close()
            except Exception:  # noqa: BLE001 - best effort on shutdown
                self.log.write("shutdown: could not close the audio player")

        # 5) models last: STT/TTS/wake objects are const-refs to native threads
        if self._pipeline is not None:
            try:
                self._pipeline.close()  # stops the reminder poller (R14)
            except Exception:  # noqa: BLE001 - best effort on shutdown
                self.log.write("shutdown: pipeline close failed")
        self._pipeline = None
        self._pipeline_error = None
        self.log.write("desktop app stopped (threads joined, audio closed)")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._save_state()
        try:
            self.shutdown()
        except Exception:  # noqa: BLE001 - a close must never raise
            self.log.write("shutdown failed:\n" + traceback.format_exc())
        super().closeEvent(event)


# A note that names a file: ~/..., /Users/..., or a .wav/.jsonl/.yaml name.
_PATH_IN_TEXT = re.compile(r"(~/|/Users/|\.wav\b|\.jsonl\b|\.ya?ml\b)")


def _same_value(original, value) -> bool:
    """Editor equality: an absent key and an empty string are the same thing."""
    if original is None and value in ("", []):
        return True
    if value is None and original in ("", []):
        return True
    if isinstance(original, list) or isinstance(value, list):
        return list(original or []) == list(value or [])
    if isinstance(original, (int, float)) and isinstance(value, (int, float)):
        return float(original) == float(value)
    return original == value


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def _single_instance_wanted(explicit: bool | None) -> bool:
    """--single-instance wins, then JARVIS_QT_SINGLE_INSTANCE, else on.

    On by default because two windows mean two microphones and two audio
    players fighting over the same speakers; the env var is the escape hatch.
    """
    if explicit is not None:
        return bool(explicit)
    env = os.environ.get("JARVIS_QT_SINGLE_INSTANCE")
    if env is None:
        return True
    return env.strip().lower() in ("1", "true", "yes", "on")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jarvis desktop --ui qt",
                                     description="AI-OS native desktop app (PySide6)")
    parser.add_argument("--config", default="config/jarvis.yaml")
    parser.add_argument("--voice-log", default=None)
    parser.add_argument("--app-log", default=None)
    parser.add_argument("--no-wake", action="store_true")
    parser.add_argument(
        "--tray",
        dest="tray",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="menu-bar tray with mute, state, Stop and quit "
             "(default: app.tray, off; no login item is installed)",
    )
    parser.add_argument(
        "--single-instance",
        dest="single_instance",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="focus the first window instead of starting a second one "
             "(default: on; JARVIS_QT_SINGLE_INSTANCE=0 turns it off)",
    )
    parser.add_argument(
        "--no-fast-exit",
        action="store_true",
        help="let Python finalize normally instead of os._exit after app.exec() "
             "(the escape hatch for tests and debugging)",
    )
    parser.add_argument(
        "--quit-after",
        type=float,
        default=0.0,
        help="quit by itself after N seconds (smoke test: proves the shutdown "
             "sequence and the exit code without a mouse)",
    )
    args = parser.parse_args(argv)

    voice_log = args.voice_log or str(Path("out/voice.log"))
    app_log = args.app_log or str(Path("out/app.log"))

    ok, reason = qt_available()
    if not ok:
        print(f"error: PySide6 is not usable in this interpreter ({reason})", file=sys.stderr)
        AppLog(app_log).write(f"qt desktop unavailable: {reason}")
        return 1

    app = ensure_app()

    guard = None
    if _single_instance_wanted(args.single_instance):
        guard = tray_mod.SingleInstance(tray_mod.instance_key(args.config))
        if guard.acquire():
            AppLog(app_log).write("desktop: this process owns the single-instance lock")
        else:
            focused = guard.wake_existing()
            guard.release()  # a failed acquire owns nothing; release is a no-op
            guard = None
            if focused:
                message = "AI-OS is already running; focused the existing window."
                print(message)
                AppLog(app_log).write(f"desktop: {message}")
                return 0
            # The lock is held but nobody answered: a lockout is worse than a
            # duplicate window, so start anyway and say so in the log.
            AppLog(app_log).write(
                "desktop: single-instance lock is held but the first window did "
                "not answer; starting anyway"
            )

    try:
        window = DesktopWindow(
            config_path=args.config,
            voice_log=voice_log,
            app_log=app_log,
            enable_wake=not args.no_wake,
            enable_tray=args.tray,
        )
    except Exception:  # noqa: BLE001 - report the crash in the log, then exit
        traceback.print_exc()
        AppLog(app_log).write("qt desktop failed to start:\n" + traceback.format_exc())
        if guard is not None:
            guard.release()
        return 1

    if guard is not None:
        guard.focus_requested.connect(window.focus_from_second_launch)
    window.show()
    window.raise_()
    window.activateWindow()
    # Cmd+Q leaves the window open in the Qt event loop, so closeEvent alone
    # is not enough: aboutToQuit is the hook that always fires.
    app.aboutToQuit.connect(window.shutdown)
    if args.quit_after > 0:
        QTimer.singleShot(int(args.quit_after * 1000), app.quit)
    try:
        code = app.exec()
    except KeyboardInterrupt:
        code = 0
    finally:
        try:
            window.shutdown()  # idempotent: closeEvent may already have run it
        except Exception:  # noqa: BLE001 - quitting must not raise
            AppLog(app_log).write("shutdown at exit failed:\n" + traceback.format_exc())
        if guard is not None:
            guard.release()

    # PySide6 + cffi (sounddevice) + onnxruntime + torch tear down badly while
    # Python finalizes: a worker callback runs into freed memory (SIGSEGV in
    # gc_collect_main / `_cffi_backend.cdata_call`, macOS crash 64A6AFCD).
    # Everything we own has been joined above, so skipping interpreter
    # finalization is safe and is the standard cure for this crash.
    fast_exit = not args.no_fast_exit
    if os.environ.get("PYTEST_CURRENT_TEST"):
        fast_exit = False  # never os._exit() out from under a test runner
    if os.environ.get("JARVIS_QT_NO_FAST_EXIT"):
        fast_exit = False
    if fast_exit:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:  # noqa: BLE001 - a closed stream must not block the exit
            pass
        os._exit(int(code))
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
