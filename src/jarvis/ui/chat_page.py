"""The Chat page: transcript, voice deck (orb, Stop, level) and composer.

Extracted unchanged from ``desktop_qt.DesktopWindow._build_chat`` (J-26).
Sets the ``chat_*``, ``voice_*``, ``transcript*`` and mic widgets on the
window; the turn, history and refresh code stay there."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


def build_chat_page(window) -> QWidget:
    """The voice conversation surface: transcript above, one big mic below."""

    from .. import i18n
    from ..desktop_qt import MicLevelBar  # late: desktop_qt imports this package
    from .chat_history import HistoryPanel
    from .orb import VoiceOrb

    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(10)

    window.chat_header = QLabel(window._t("chat.header", name=window.name))
    window.chat_header.setObjectName("panelTitle")
    layout.addWidget(window.chat_header)
    window.chat_header.setVisible(False)  # the page title already says it

    # Transcript: a scroll area of real bubble widgets (rounded corners are
    # not possible in QTextEdit rich text, and this keeps timestamps easy).
    window.transcript = QScrollArea()
    window.transcript.setObjectName("transcript")
    window.transcript.setWidgetResizable(True)
    window.transcript.setFrameShape(QFrame.Shape.NoFrame)
    window.transcript.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    window.transcript_host = QWidget()
    window.transcript_host.setObjectName("transcriptHost")
    window.transcript_layout = QVBoxLayout(window.transcript_host)
    window.transcript_layout.setContentsMargins(4, 4, 10, 4)
    window.transcript_layout.setSpacing(8)
    window.transcript_layout.addStretch(1)
    window.transcript.setWidget(window.transcript_host)
    layout.addWidget(window.transcript, 1)
    window._thinking_row = None
    window._thinking_label = None
    window._thinking_timer = QTimer(window)
    window._thinking_timer.setInterval(420)
    window._thinking_timer.timeout.connect(window._tick_thinking)
    window._thinking_phase = 0
    window._pulse_on = False

    window.chat_status = QLabel("")
    window.chat_status.setObjectName("mono")
    window.chat_status.setWordWrap(True)
    layout.addWidget(window.chat_status)

    # -- voice deck: state + big mic + level + Stop + hidden composer --
    deck = QWidget()
    deck.setObjectName("voiceDeck")
    deck_layout = QVBoxLayout(deck)
    deck_layout.setContentsMargins(0, 4, 0, 2)
    deck_layout.setSpacing(8)

    state_line = QHBoxLayout()
    state_line.setSpacing(8)
    state_line.addStretch(1)
    window.voice_spinner = QLabel("")
    window.voice_spinner.setObjectName("voiceSpinner")
    window.voice_spinner.setFixedWidth(26)
    window.voice_spinner.setAlignment(Qt.AlignmentFlag.AlignCenter)
    window.voice_spinner.setVisible(False)
    state_line.addWidget(window.voice_spinner)
    window.voice_state_label = QLabel(i18n.t("voice.idle", window.language))
    window.voice_state_label.setObjectName("voiceState")
    window.voice_state_label.setProperty("voice", "idle")
    window.voice_state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    state_line.addWidget(window.voice_state_label)
    state_line.addStretch(1)
    deck_layout.addLayout(state_line)

    window.voice_hint = QLabel(i18n.t("voice.idle_hint", window.language))
    window.voice_hint.setObjectName("voiceHint")
    window.voice_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
    window.voice_hint.setWordWrap(True)
    deck_layout.addWidget(window.voice_hint)

    mic_line = QHBoxLayout()
    mic_line.setSpacing(16)
    mic_line.addStretch(1)
    window.big_mic = VoiceOrb(window._theme_tokens, 176)
    window.big_mic.set_reduced_motion(window._reduce_motion)
    window.big_mic.clicked.connect(window._on_voice_click)
    # One mic: every old name points at the orb.
    window.mic_button = window.talk_button = window.big_mic
    mic_line.addWidget(window.big_mic, 0, Qt.AlignmentFlag.AlignVCenter)
    window.stop_button = QPushButton(i18n.t("voice.stop", window.language))
    window._bind(window.stop_button, "voice.stop")
    window.stop_button.setObjectName("stopVoice")
    window.stop_button.setFixedWidth(118)
    window.stop_button.setCursor(Qt.CursorShape.PointingHandCursor)
    window.stop_button.setToolTip("Stop playback and listening immediately")
    window.stop_button.setEnabled(False)
    window.stop_button.clicked.connect(window._stop_voice)
    mic_line.addWidget(window.stop_button, 0, Qt.AlignmentFlag.AlignVCenter)
    mic_line.addStretch(1)
    deck_layout.addLayout(mic_line)

    level_line = QHBoxLayout()
    level_line.setSpacing(10)
    level_caption = QLabel(i18n.t("voice.level", window.language))
    window._bind(level_caption, "voice.level")
    level_caption.setObjectName("cardCaption")
    level_line.addWidget(level_caption)
    window.voice_level_caption = level_caption
    window.voice_level = MicLevelBar()
    window.voice_level.setVisible(False)
    level_caption.setVisible(False)
    level_line.addWidget(window.voice_level, 1)
    deck_layout.addLayout(level_line)

    deck_layout.addWidget(window._build_voice_options())
    # Text stays, but behind the 'Type instead' link under the orb.
    window.composer = QWidget()
    composer_layout = QHBoxLayout(window.composer)
    composer_layout.setContentsMargins(0, 2, 0, 0)
    composer_layout.setSpacing(8)
    window.chat_input = QLineEdit()
    window.chat_input.setObjectName("commandInput")
    window.chat_input.setPlaceholderText(window._t("talk.placeholder", name=window.name))
    window.chat_input.returnPressed.connect(window.send_chat)
    composer_layout.addWidget(window.chat_input, 1)
    window.send_button = QPushButton(i18n.t("button.send", window.language))
    window._bind(window.send_button, "button.send")
    window.send_button.setObjectName("accent")
    window.send_button.setFixedWidth(78)
    window.send_button.clicked.connect(window.send_chat)
    composer_layout.addWidget(window.send_button)
    window.composer.setVisible(False)
    deck_layout.addWidget(window.composer)

    # Talk-first: the orb leads, the conversation sits below it.
    layout.insertWidget(1, deck, 0)
    window.history_panel = HistoryPanel(window.conversation_store(), language=window.language)
    window.history_panel.opened.connect(window._open_conversation)
    window.history_panel.new_requested.connect(window._new_conversation)
    window.history_panel.deleted.connect(window._on_conversation_deleted)
    window.history_panel.setVisible(False)
    layout.insertWidget(2, window.history_panel)

    window.chat_greeting = QLabel(window._t("chat.greeting", name=window.name))
    window.chat_greeting.setObjectName("bubbleText")
    window.chat_greeting.setWordWrap(True)
    window.chat_greeting.setTextFormat(Qt.TextFormat.PlainText)
    greeting_row = QWidget()
    greeting_row_layout = QHBoxLayout(greeting_row)
    greeting_row_layout.setContentsMargins(0, 0, 0, 0)
    greeting_row_layout.addWidget(window.chat_greeting, 1)
    window.transcript_layout.insertWidget(0, greeting_row)
    return panel
