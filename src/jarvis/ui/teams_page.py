"""The Teams page: crews, members, scoped actions and audited tasks.

Extracted unchanged from ``desktop_qt.DesktopWindow._build_teams`` (row 2369).
Builds the widgets and sets the ``teams_*`` attributes on the window; the
handlers (refresh, create, edit, delete, run, audit) stay on the window.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .page_text import bind_accessible


def build_teams_page(window) -> QWidget:
    """AI-agent crews: personas, roles, scoped actions and audited tasks."""
    from ..desktop_qt import mono_font  # late: desktop_qt imports this package

    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(10)

    window.teams_header = QLabel(window._t("teams.header", name=window.name))
    window.teams_header.setObjectName("panelTitle")
    layout.addWidget(window.teams_header)
    window.teams_header.setVisible(False)  # the window header already names the page

    window.teams_intro = QLabel(window._t("teams.intro"))
    window.teams_intro.setObjectName("muted")
    window.teams_intro.setWordWrap(True)
    layout.addWidget(window.teams_intro)

    bar = QHBoxLayout()
    bar.setSpacing(8)
    window.teams_refresh = QPushButton(window._t("teams.refresh"))
    window.teams_refresh.clicked.connect(window._refresh_teams)
    bar.addWidget(window.teams_refresh)
    window.teams_new = QPushButton(window._t("teams.new_team"))
    window.teams_new.setObjectName("accent")
    window.teams_new.clicked.connect(window._create_team)
    bar.addWidget(window.teams_new)
    window.teams_edit = QPushButton(window._t("teams.edit_team"))
    window.teams_edit.clicked.connect(window._edit_team)
    bar.addWidget(window.teams_edit)
    window.teams_delete = QPushButton(window._t("teams.delete_team"))
    window.teams_delete.clicked.connect(window._delete_team)
    bar.addWidget(window.teams_delete)
    bar.addStretch(1)
    layout.addLayout(bar)

    splitter = QSplitter()
    splitter.setOrientation(Qt.Orientation.Horizontal)
    left = QWidget()
    left_layout = QVBoxLayout(left)
    left_layout.setContentsMargins(0, 0, 0, 0)
    window.teams_list = QListWidget()
    window.teams_list.setWordWrap(True)
    window.teams_list.setResizeMode(QListView.ResizeMode.Adjust)
    window.teams_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    bind_accessible(window, window.teams_list, "teams.name.list", "teams.desc.list")
    window.teams_list.currentItemChanged.connect(window._teams_selection_changed)
    left_layout.addWidget(window.teams_list, 1)
    splitter.addWidget(left)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    window.teams_detail_host = QWidget()
    window.teams_detail_layout = QVBoxLayout(window.teams_detail_host)
    window.teams_detail_layout.setContentsMargins(0, 0, 0, 0)
    window.teams_detail_layout.setSpacing(8)
    scroll.setWidget(window.teams_detail_host)
    splitter.addWidget(scroll)
    splitter.setSizes([340, 900])
    layout.addWidget(splitter, 1)

    task_bar = QHBoxLayout()
    task_bar.setSpacing(8)
    act_label = QLabel(window._t("teams.act_as"))
    window._bind(act_label, "teams.act_as")
    task_bar.addWidget(act_label)
    window.teams_actor = QComboBox()
    bind_accessible(window, window.teams_actor, "teams.name.actor", "teams.desc.actor")
    window.teams_actor.currentIndexChanged.connect(window._teams_actor_changed)
    task_bar.addWidget(window.teams_actor, 1)
    window.teams_task = QLineEdit()
    window.teams_task.setPlaceholderText(window._t("teams.task_placeholder"))
    window.teams_task.returnPressed.connect(window._run_team_task)
    task_bar.addWidget(window.teams_task, 2)
    window.teams_run = QPushButton(window._t("teams.run_task"))
    window.teams_run.setObjectName("accent")
    window.teams_run.clicked.connect(window._run_team_task)
    task_bar.addWidget(window.teams_run)
    layout.addLayout(task_bar)

    window.teams_actor_note = QLabel("")
    window.teams_actor_note.setObjectName("muted")
    window.teams_actor_note.setWordWrap(True)
    layout.addWidget(window.teams_actor_note)

    window.teams_output = QPlainTextEdit()
    window.teams_output.setReadOnly(True)
    window.teams_output.setFont(mono_font(11))
    window.teams_output.setPlaceholderText(window._t("teams.output"))
    layout.addWidget(window.teams_output, 1)

    audit_bar = QHBoxLayout()
    audit_bar.setSpacing(8)
    window.teams_audit = QPushButton(window._t("teams.audit"))
    window.teams_audit.clicked.connect(window._show_teams_audit)
    audit_bar.addWidget(window.teams_audit)
    audit_bar.addStretch(1)
    layout.addLayout(audit_bar)

    window._bind(window.teams_task, "teams.task_placeholder", "placeholder")
    window._bind(window.teams_output, "teams.output", "placeholder")
    window._bind(window.teams_intro, "teams.intro")
    window._bind(window.teams_refresh, "teams.refresh")
    window._bind(window.teams_new, "teams.new_team")
    window._bind(window.teams_edit, "teams.edit_team")
    window._bind(window.teams_delete, "teams.delete_team")
    window._bind(window.teams_run, "teams.run_task")
    window._bind(window.teams_audit, "teams.audit")
    window._render_teams()
    return panel
