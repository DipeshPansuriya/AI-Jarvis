"""The AI Agent page: plain-text request box, log and allow/deny lists.

Extracted unchanged from ``desktop_qt.DesktopWindow._build_agent`` (J-26).
Sets the ``agent_*`` widgets on the window; submit, render and refresh code
stay there."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


def build_agent_page(window) -> QWidget:
    """Natural-language actions: allowlist, confirmation, audit log."""

    from ..desktop_qt import mono_font  # late: desktop_qt imports this package

    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(10)

    window.agent_header = QLabel(window._t("agent.header", name=window.name))
    window.agent_header.setObjectName("panelTitle")
    layout.addWidget(window.agent_header)
    window.agent_header.setVisible(False)  # the window header already names the page

    window.agent_intro = QLabel(window._t("agent.intro"))
    window.agent_intro.setObjectName("muted")
    window.agent_intro.setWordWrap(True)
    layout.addWidget(window.agent_intro)

    row = QHBoxLayout()
    row.setSpacing(8)
    window.agent_input = QLineEdit()
    window.agent_input.setObjectName("commandInput")
    window.agent_input.setPlaceholderText(window._t("agent.placeholder", name=window.name))
    window.agent_input.setToolTip(
        "Type a request in plain text. Only allowlisted actions run, and each "
        "one asks for confirmation first. Sending, buying, changing permissions "
        "and deleting are not enabled."
    )
    window.agent_input.returnPressed.connect(window.agent_submit)
    row.addWidget(window.agent_input, 1)
    window.agent_send = QPushButton(window._t("button.agent_ask"))
    window.agent_send.setObjectName("accent")
    window.agent_send.clicked.connect(window.agent_submit)
    row.addWidget(window.agent_send)
    window.agent_clear = QPushButton(window._t("button.clear"))
    window.agent_clear.clicked.connect(window._clear_agent_log)
    row.addWidget(window.agent_clear)
    window.agent_undo = QPushButton(window._t("button.undo_last"))
    window.agent_undo.setObjectName("agentUndo")
    window.agent_undo.setToolTip(window._t("agent.undo.launch_app"))
    window.agent_undo.setEnabled(False)  # armed only when there is something to undo
    window.agent_undo.clicked.connect(window.agent_undo_last)
    window._bind(window.agent_undo, "button.undo_last")
    row.addWidget(window.agent_undo)
    layout.addLayout(row)

    window.agent_status = QLabel("")
    window.agent_status.setWordWrap(True)
    layout.addWidget(window.agent_status)

    window.agent_log = QTextEdit()
    window.agent_log.setObjectName("readout")
    window.agent_log.setReadOnly(True)
    window.agent_log.setFont(mono_font(11))
    window.agent_log.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
    window.agent_log.setPlaceholderText(window._t("agent.empty"))
    layout.addWidget(window.agent_log, 1)

    lists_scroll = QScrollArea()
    lists_scroll.setWidgetResizable(True)
    lists_scroll.setFrameShape(QFrame.Shape.NoFrame)
    lists_host = QWidget()
    lists_layout = QHBoxLayout(lists_host)
    lists_layout.setContentsMargins(0, 0, 0, 0)
    lists_layout.setSpacing(10)
    lists_layout.addLayout(window._agent_list_column(True), 1)
    lists_layout.addLayout(window._agent_list_column(False), 1)
    lists_scroll.setWidget(lists_host)
    layout.addWidget(lists_scroll, 0)

    window._render_agent_lists()
    return panel
