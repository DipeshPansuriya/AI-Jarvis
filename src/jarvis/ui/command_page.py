"""The Command Center page: AI core hero, input meter and three tiles.

Extracted unchanged from ``desktop_qt.DesktopWindow._build_command`` (J-26).
Sets the ``command_*`` widgets, ``orb``, ``level_bar``, ``meter_label``,
``input_label`` and ``gauges`` on the window; refresh code stays there."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


def build_command_page(window) -> QWidget:
    from ..desktop_qt import (  # late: desktop_qt imports this package
        CoreOrb,
        HeroPanel,
        HudBackdrop,
        HudHeader,
        MicLevelBar,
        SystemGauges,
        mono_font,
    )

    window.backdrop = HudBackdrop()
    panel = window.backdrop
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(0, 0, 2, 0)
    layout.setSpacing(12)

    hero = HeroPanel()
    hero_layout = QHBoxLayout(hero)
    hero_layout.setContentsMargins(20, 14, 20, 14)
    hero_layout.setSpacing(22)
    window.orb = CoreOrb(180)
    window.orb.set_reduced_motion(window._reduce_motion)
    hero_layout.addWidget(window.orb, 0, Qt.AlignmentFlag.AlignVCenter)

    hero_text = QVBoxLayout()
    hero_text.setSpacing(4)
    hero_text.addWidget(HudHeader("AI CORE"))
    window.core_state = QLabel("ONLINE")
    window.core_state.setObjectName("heroValue")
    window.core_detail = QLabel("loading the local stack…")
    window.core_detail.setObjectName("muted")
    window.core_detail.setWordWrap(True)
    window.core_voice = QLabel("")
    window.core_voice.setObjectName("mono")
    window.core_voice.setWordWrap(True)
    hero_text.addWidget(window.core_state)
    hero_text.addWidget(window.core_detail)
    hero_text.addWidget(window.core_voice)

    level_row = QHBoxLayout()
    level_row.setSpacing(10)
    window.level_bar = MicLevelBar()
    level_row.addWidget(window.level_bar, 1)
    window.meter_label = QLabel("—")
    window.meter_label.setObjectName("mono")
    window.meter_label.setFont(mono_font(10))
    window.meter_label.setMinimumWidth(230)
    window.meter_label.setAlignment(
        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
    )
    level_row.addWidget(window.meter_label)
    window._advanced_only(window.meter_label)
    hero_text.addLayout(level_row)

    window.input_label = QLabel("Input: checking…")
    window.input_label.setObjectName("mono")
    window.input_label.setWordWrap(True)
    hero_text.addWidget(window.input_label)
    window._advanced_only(window.input_label)
    window.wake_result = QLabel("")
    window.wake_result.setObjectName("statusMuted")
    window.wake_result.setWordWrap(True)
    hero_text.addWidget(window.wake_result)
    hero_text.addStretch(1)

    hero_actions = QHBoxLayout()
    hero_actions.setSpacing(8)
    # No "Talk to JARVIS" button here: the mic in the bottom bar (and the
    # big mic in the Chat panel) is the single entry point, by design.
    test_mic = QPushButton("Test mic")
    test_mic.setObjectName("ghost")
    test_mic.setFixedWidth(104)
    test_mic.clicked.connect(window._run_mic_diagnostics)
    hero_actions.addWidget(test_mic)
    test_wake = QPushButton("Test wake")
    test_wake.setObjectName("ghost")
    test_wake.setFixedWidth(104)
    test_wake.clicked.connect(lambda: window.test_wake_word("command"))
    hero_actions.addWidget(test_wake)
    window.wake_test_button = test_wake
    hero_actions.addStretch(1)
    hero_text.addLayout(hero_actions)
    hero_layout.addLayout(hero_text, 1)
    layout.addWidget(hero, 0)

    grid = QGridLayout()
    grid.setSpacing(12)
    window.command_grid = grid
    window.command_cards: list[QWidget] = []

    card, body = window._panel_card(window._t("command.tile.tasks"))
    window.command_tasks = QLabel("…")
    window.command_tasks.setObjectName("cardValue")
    window.command_tasks_detail = QLabel("")
    window.command_tasks_detail.setObjectName("cardDetail")
    window.command_tasks_detail.setWordWrap(True)
    body.addWidget(window.command_tasks)
    body.addWidget(window.command_tasks_detail)
    body.addStretch(1)
    window.command_cards.append(card)
    grid.addWidget(card, 0, 0)

    card, body = window._panel_card(window._t("command.tile.mac"))
    window.gauges = SystemGauges()
    body.addWidget(window.gauges)
    window.command_cards.append(card)
    grid.addWidget(card, 0, 1)

    # Third tile: the brain (model) and what it remembers, in plain words.
    card, body = window._panel_card(window._t("command.tile.brain"))
    window.command_llm = QLabel("…")
    window.command_llm.setObjectName("cardValue")
    window.command_llm_detail = QLabel("")
    window.command_llm_detail.setObjectName("cardDetail")
    window.command_llm_detail.setWordWrap(True)
    window.command_memory = QLabel("…")
    window.command_memory.setObjectName("cardDetail")
    window.command_memory_detail = QLabel("")
    window.command_memory_detail.setObjectName("cardDetail")
    window.command_memory_detail.setWordWrap(True)
    body.addWidget(window.command_llm)
    body.addWidget(window.command_memory)
    body.addWidget(window.command_llm_detail)
    body.addWidget(window.command_memory_detail)
    window._advanced_only(window.command_llm_detail)
    window._advanced_only(window.command_memory_detail)
    body.addStretch(1)
    window.command_cards.append(card)
    grid.addWidget(card, 0, 2)

    # Not a tile: the raw log tail is for Advanced only, under the three tiles.
    activity_card, body = window._panel_card("RECENT ACTIVITY")
    window._advanced_only(activity_card)
    window.command_activity_card = activity_card
    activity_card.setMaximumHeight(120)  # keep the three tiles tall enough for their gauges
    window.command_activity = QLabel("no activity yet")
    window.command_activity.setObjectName("mono")
    window.command_activity.setWordWrap(True)
    window.command_activity.setAlignment(Qt.AlignmentFlag.AlignTop)
    body.addWidget(window.command_activity)
    grid.addWidget(activity_card, 1, 0, 1, 3)

    for column in range(3):
        grid.setColumnStretch(column, 1)
    grid.setRowStretch(0, 1)
    window._command_columns = 3
    # `1` (not `addStretch`) so the grid fills the whole panel height: the
    # shipped build left a dead HUD-grid strip below the cards.
    layout.addLayout(grid, 1)
    return panel
