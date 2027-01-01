"""The Settings page: filter row, scroll deck, sections and the footer bar.

Extracted unchanged from ``desktop_qt.DesktopWindow._build_settings`` (J-26).
Sets the ``settings_*`` widgets and the persistent panels (privacy, schedules,
keys, hotkey, showcase) on the window; render and save code stay there."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


class Section(QWidget):
    """A titled block that starts closed, so Settings reads as a short list."""

    def __init__(self, title: str, body: QWidget, opened: set[str]):
        super().__init__()
        self.title, self.body, self._opened = title, body, opened
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.header = QPushButton()
        self.header.setObjectName("sectionHeader")
        self.header.setCheckable(True)
        self.header.setAccessibleName(title)
        self.header.toggled.connect(self.set_open)
        layout.addWidget(self.header)
        layout.addWidget(body)
        self.header.setChecked(title in opened)
        self.set_open(title in opened)

    def set_open(self, on: bool) -> None:
        self.header.blockSignals(True)
        self.header.setChecked(on)
        self.header.blockSignals(False)
        self.header.setText(("\u25be  " if on else "\u25b8  ") + self.title.replace("&", "&&"))
        (self._opened.add if on else self._opened.discard)(self.title)
        self.body.setVisible(on)


# Persistent panels (not rebuilt with the grid), by the window attribute or class.
_TITLES = {
    "PrivacyPanel": "Your data and privacy",
    "SchedulesPanel": "Schedules",
    "LearnedPanel": "What I learned about you",
    "UpdatePanel": "Updates",
    "VoiceExtrasGroup": "Voice tuning",
    "HotkeySettingsGroup": "Talk key",
    "KeysPanel": "Keys and passwords",
    "SystemPanel": "Access to your Mac",
}


def _fold_panels(window) -> None:
    layout = window.settings_content_layout
    window.settings_sections = []
    for index in range(layout.count()):
        widget = layout.itemAt(index).widget()
        if widget is None or widget in (window.settings_inner, window.basics_box, window.settings_more_note):
            continue
        if widget is window._showcase_box:
            title = "Try other voices"
        else:
            title = _TITLES.get(type(widget).__name__)
        if title is None:
            title = widget.title() if isinstance(widget, QGroupBox) else type(widget).__name__
        section = Section(title, widget, window.settings_open)
        layout.insertWidget(index, section)
        window.settings_sections.append(section)


def build_settings_page(window) -> QWidget:
    from .heard_panel import HeardPanel
    from .. import hotkey as hotkey_mod, i18n
    from ..native_common import play_wav
    from ..voice_showcase_ui import VoiceShowcasePanel, synthesize_preview
    from . import k4_panels, system_panel
    from .fonts import mono_font
    from .hotkey_settings import HotkeySettingsGroup
    from .keys_panel import KeysPanel
    from .privacy_panel import PrivacyPanel
    from .schedules_panel import SchedulesPanel
    from .voice_extras import VoiceExtrasGroup

    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(10)

    filter_row = QHBoxLayout()
    filter_row.setSpacing(8)
    window.settings_filter = QLineEdit()
    window.settings_filter.setPlaceholderText("Search settings")
    window.settings_filter.setClearButtonEnabled(True)
    window.settings_filter.textChanged.connect(window._apply_settings_filter)
    filter_row.addWidget(window.settings_filter, 1)
    window.settings_open = set()  # sections the user has opened
    window.unsaved_dot = QLabel("● unsaved")
    window.unsaved_dot.setObjectName("unsavedDot")
    window.unsaved_dot.setVisible(False)
    filter_row.addWidget(window.unsaved_dot)
    layout.addLayout(filter_row)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    window.settings_inner = QWidget()
    window.settings_layout = QGridLayout(window.settings_inner)
    window.basics_box = QGroupBox("BASICS")
    window.basics_layout = QVBoxLayout(window.basics_box)
    window.basics_layout.setContentsMargins(12, 16, 12, 10)
    window.settings_layout.setContentsMargins(4, 12, 10, 10)
    window.settings_layout.setHorizontalSpacing(12)
    window.settings_layout.setVerticalSpacing(12)

    # The showcase is a persistent section inside the scroll area: the
    # grid is rebuilt on every render, the panel (and its ledger/worker)
    # is not.
    window.settings_content = QWidget()
    window.settings_content_layout = QVBoxLayout(window.settings_content)
    window.settings_content_layout.setContentsMargins(0, 0, 0, 0)
    window.settings_content_layout.setSpacing(0)
    # Lane W4: where my data goes (reads the egress record; plain words, one screen). First, so a
    # person sees it without hunting through the groups below.
    window.settings_content_layout.addWidget(window.basics_box)
    window.privacy_panel = PrivacyPanel(language=window.language)
    window.settings_content_layout.addWidget(window.privacy_panel)
    # Row 2426 + L3: "What I heard", its opt-in correction log and the facts switch, inside the Privacy panel.
    window.heard_panel = HeardPanel(lambda: window.store.merged(), window._save_privacy_switch,
                                    language=window.language)
    window.privacy_panel.layout().addWidget(window.heard_panel)
    # Row 2399 (lane K3): schedules (list, add in plain words, pause, run now, history, delete with undo).
    window.schedules_panel = SchedulesPanel.from_config(window.store.merged(), window.config_path, window.language)
    window.settings_content_layout.addWidget(window.schedules_panel)
    k4_panels.add_panels(window)  # row 2400 (lane K4): What I learned about you + Updates
    window.settings_content_layout.addWidget(window.settings_inner, 1)
    # Lane V asks: Hindi voice routing, listening language, voice character.
    window.voice_extras = VoiceExtrasGroup(window.store.merged(), language=window.language)
    window.voice_extras.changed.connect(window._on_voice_extras_changed)
    window.settings_content_layout.addWidget(window.voice_extras)
    # Talk key: a persistent group (not rebuilt with the grid), above the showcase.
    window.hotkey_group = HotkeySettingsGroup(
        hotkey_mod.HotkeyConfig.from_raw(window.store.merged()),
        hotkey_mod.HotkeyStatus("off", ""), language=window.language,
    )
    window.hotkey_group.changed.connect(window._on_hotkey_changed)
    window.hotkey_group.privacy_requested.connect(lambda pane: hotkey_mod.open_privacy_pane(pane))
    window.settings_content_layout.addWidget(window.hotkey_group)
    # Row 2397 (lane K1): keys and passwords (status table; values are never shown).
    window.keys_panel = KeysPanel(raw_provider=lambda: window.store.merged(), language=window.language, backend=window.keychain)
    window.settings_content_layout.addWidget(window.keys_panel)
    system_panel.add_panel(window)  # row 2401 (lane K5): tiers, approved folders, audit; also installs the confirm dialog
    window.settings_more_note = QLabel(window._t("settings.more_note"))
    window.settings_more_note.setObjectName("muted")
    window.settings_more_note.setWordWrap(True)
    window.settings_more_note.setVisible(not window._advanced)
    window.settings_content_layout.addWidget(window.settings_more_note)
    window._showcase_box = QGroupBox(i18n.t("voice.showcase.title", window.language))
    window._showcase_box.setObjectName("showcaseBox")
    window._showcase_layout = QVBoxLayout(window._showcase_box)
    window._showcase_layout.setContentsMargins(4, 8, 8, 8)
    window._showcase = VoiceShowcasePanel(
        window.store.merged(),
        language=window.language,
        ledger_provider=window._ensure_showcase_ledger,
        keychain=window.keychain,
        synthesizer=synthesize_preview,
        player=play_wav,
        parent=window,
    )
    window._showcase.state_changed.connect(window._on_showcase_state)
    window._showcase_layout.addWidget(window._showcase)
    window._advanced_only(window._showcase.footer_label)  # shows a log file path (N-4)
    window.settings_content_layout.addWidget(window._showcase_box)
    _fold_panels(window)
    window.settings_content_layout.addStretch(1)
    scroll.setWidget(window.settings_content)
    layout.addWidget(scroll, 1)

    footer = QWidget()
    footer.setObjectName("settingsFooter")
    footer_layout = QVBoxLayout(footer)
    footer_layout.setContentsMargins(0, 8, 0, 0)
    footer_layout.setSpacing(6)
    window.config_status = QLabel("")
    window.config_status.setObjectName("statusMuted")
    window.config_status.setWordWrap(True)
    footer_layout.addWidget(window.config_status)

    bar = QHBoxLayout()
    bar.setSpacing(8)
    window.save_button = QPushButton(i18n.t("button.save", window.language))
    window._bind(window.save_button, "button.save")
    window.save_button.setObjectName("accent")
    window.save_button.setToolTip("Validate, then write the override file (⌘S)")
    window.save_button.clicked.connect(window.save_settings)
    bar.addWidget(window.save_button)
    window.reload_button = QPushButton(i18n.t("button.reload", window.language))
    window._bind(window.reload_button, "button.reload")
    window.reload_button.clicked.connect(window.reload_settings)
    bar.addWidget(window.reload_button)
    window.reset_button = QPushButton(i18n.t("button.reset", window.language))
    window._bind(window.reset_button, "button.reset")
    window.reset_button.setToolTip("Delete the override file and fall back to the shipped config")
    window.reset_button.clicked.connect(window.reset_all_settings)
    bar.addWidget(window.reset_button)
    window.reveal_button = QPushButton("Show file")
    window.reveal_button.clicked.connect(window._reveal_override)
    bar.addWidget(window.reveal_button)
    for button in (window.reload_button, window.reset_button, window.reveal_button):
        window._advanced_only(button)  # changes apply at once; these are upkeep
    window.save_button.setVisible(window._advanced)
    bar.addStretch(1)

    window.override_path_label = QLabel(f"writes {window.store.user_path}")
    window.override_path_label.setObjectName("footerPath")
    window.override_path_label.setFont(mono_font(12))
    window._advanced_only(window.override_path_label)
    window.override_path_label.setTextInteractionFlags(
        Qt.TextInteractionFlag.TextSelectableByMouse
    )
    window.override_path_label.setToolTip("The tracked config/jarvis.yaml is never written")
    bar.addWidget(window.override_path_label, 0, Qt.AlignmentFlag.AlignRight)
    footer_layout.addLayout(bar)
    layout.addWidget(footer)
    window._render_settings()
    return panel
