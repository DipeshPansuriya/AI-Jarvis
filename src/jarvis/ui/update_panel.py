"""Settings > "Updates": version, last checked, Check now, what is new, Update now (row 2400, lane K4).

Plain words, nothing automatic: the panel only looks when you press "Check now" (or at launch when
``update.check_on_launch: true``), and it only installs after you confirm the exact steps. Git work runs on a
worker thread, never the UI thread. The logic lives in ``UpdateController`` (no Qt, testable); the panel is the view.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QFrame, QLabel, QMessageBox, QPushButton, QVBoxLayout

from .. import i18n
from .. import update as upd
from .. import version as ver
from . import a11y

log = logging.getLogger(__name__)

MAX_SHOWN = 20


@dataclass
class UpdateView:
    version: str
    last_checked: str = ""
    behind: int = 0
    commits: list[dict] = field(default_factory=list)
    check_on_launch: bool = False
    has_repo: bool = True


class UpdateController:
    """What the panel needs, with no Qt. ``raw`` is a callable returning the merged config dict."""

    def __init__(self, raw: Callable[[], dict] | None = None, state_path=None):
        self._raw = raw or (lambda: {})
        self.state_path = state_path
        self._plan: upd.ApplyPlan | None = None

    def settings(self) -> upd.UpdateSettings:
        return upd.settings(self._raw())

    def repo(self):
        return upd.resolve_repo(self.settings())

    def snapshot(self) -> UpdateView:
        cfg = self.settings()
        state = upd.load_state(self.state_path)
        return UpdateView(ver.version_string(), str(state.get("last_checked") or ""), int(state.get("behind") or 0),
                          list(state.get("commits") or []), cfg.check_on_launch, self.repo() is not None)

    def check(self) -> upd.CheckResult:
        cfg, repo = self.settings(), self.repo()
        if repo is None:
            return upd.CheckResult(message="no_repo")
        return upd.check(repo, remote=cfg.remote, branch=cfg.branch, state_path=self.state_path)

    def plan(self) -> upd.ApplyPlan:
        cfg, repo = self.settings(), self.repo()
        if repo is None:
            return upd.ApplyPlan(refusal="no_repo")
        self._plan = upd.plan_apply(repo, remote=cfg.remote, branch=cfg.branch, state_path=self.state_path,
                                    deps_command=cfg.deps_command)
        return self._plan

    def apply(self) -> upd.ApplyResult:
        cfg, repo = self.settings(), self.repo()
        if repo is None:
            return upd.ApplyResult("refused", "no_repo")
        plan, self._plan = self._plan, None  # the plan the person approved: no second fetch
        return upd.apply(repo, remote=cfg.remote, branch=cfg.branch, state_path=self.state_path,
                         deps_command=cfg.deps_command, plan=plan)


class _Bridge(QObject):
    """Carries a worker-thread result back to the UI thread (queued automatically across threads)."""

    done = Signal(str, object)


def default_confirm(parent, title: str, body: str) -> bool:
    return QMessageBox.question(parent, title, body) == QMessageBox.StandardButton.Yes


class UpdatePanel(QFrame):
    def __init__(self, controller: UpdateController | None = None, language: str | None = None,
                 confirm: Callable[[object, str, str], bool] = default_confirm, sync: bool = False,
                 lazy: bool = False, parent=None):
        super().__init__(parent)
        self._loaded = False
        self._lazy = lazy  # lazy: read the version and state only when first shown (no git work at window build)
        self.controller = controller or UpdateController()
        self.language = i18n.normalize(language)
        self._confirm = confirm
        self._sync = sync  # tests run the work inline
        self._busy = False
        self._status_key = ""
        self._status_kw: dict = {}
        self._bridge = _Bridge(self)
        self._bridge.done.connect(self._on_done)
        self.setObjectName("updatePanel")

        box = QVBoxLayout(self)
        box.setContentsMargins(4, 8, 4, 8)
        box.setSpacing(8)
        self.title = QLabel()
        self.title.setObjectName("sectionTitle")
        box.addWidget(self.title)
        self.version_label = QLabel()
        self.version_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(self.version_label)
        self.last_label = QLabel()
        self.last_label.setObjectName("muted")
        box.addWidget(self.last_label)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setObjectName("sectionSubtitle")
        box.addWidget(self.status)
        self.changes_title = QLabel()
        self.changes_title.setObjectName("sectionTitle")
        box.addWidget(self.changes_title)
        self.changes = QLabel()
        self.changes.setWordWrap(True)
        self.changes.setTextFormat(Qt.TextFormat.PlainText)
        self.changes.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(self.changes)
        self.check_button = QPushButton()
        self.check_button.clicked.connect(self.check)
        box.addWidget(self.check_button)
        self.apply_button = QPushButton()
        self.apply_button.clicked.connect(self.apply)
        box.addWidget(self.apply_button)
        self.note = QLabel()
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        box.addWidget(self.note)
        self._static_texts()
        if not lazy:
            self.refresh()
        if self.controller.settings().check_on_launch:
            QTimer.singleShot(0, self.check)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override; must never raise
        try:
            if not self._loaded:
                self.refresh()
        except Exception:  # noqa: BLE001
            log.exception("update panel: first refresh failed")
        super().showEvent(event)

    # -- text -------------------------------------------------------------------------------------------

    def _t(self, key: str, **kw) -> str:
        text = i18n.t(key, self.language)
        return text.format(**kw) if kw else text

    def set_language(self, language: str | None) -> None:
        self.language = i18n.normalize(language)
        self._static_texts()
        if self._loaded or not self._lazy:
            self.refresh()

    def _static_texts(self) -> None:
        """Texts and accessible names that need no data (so a lazy panel is never unnamed)."""
        self.title.setText(self._t("updates.title"))
        self.check_button.setText(self._t("updates.check"))
        self.apply_button.setText(self._t("updates.apply"))
        a11y.describe(self.check_button, self._t("updates.check"))
        a11y.describe(self.apply_button, self._t("updates.apply"))
        a11y.describe(self.version_label, self._t("updates.title"))
        a11y.describe(self.status, self._t("updates.name"))
        self.setAccessibleName(self._t("updates.name"))

    def _say(self, key: str, **kw) -> None:
        self._status_key, self._status_kw = key, kw
        self.status.setText(self._t(key, **kw) if key else "")

    def refresh(self) -> None:
        self._loaded = True
        view = self.controller.snapshot()
        self.title.setText(self._t("updates.title"))
        self.version_label.setText(self._t("updates.version", version=view.version))
        self.last_label.setText(self._t("updates.last", when=view.last_checked or self._t("updates.never")))
        self.changes_title.setText(self._t("updates.changes"))
        shown = [f"{c.get('sha', '')}  {c.get('subject', '')}" for c in view.commits[:MAX_SHOWN]]
        if len(view.commits) > MAX_SHOWN:
            shown.append(f"... +{len(view.commits) - MAX_SHOWN}")
        self.changes.setText("\n".join(shown))
        has_changes = bool(shown)
        self.changes_title.setVisible(has_changes)
        self.changes.setVisible(has_changes)
        self.check_button.setText(self._t("updates.checking" if self._busy else "updates.check"))
        self.apply_button.setText(self._t("updates.applying" if self._busy else "updates.apply"))
        self.check_button.setEnabled(not self._busy and view.has_repo)
        self.apply_button.setEnabled(not self._busy and view.has_repo and view.behind > 0)
        parts = [self._t("updates.launch_auto" if view.check_on_launch else "updates.never_auto"),
                 self._t("updates.model_note")]
        self.note.setText(" ".join(parts))
        if not view.has_repo:
            self._say("updates.no_repo")
        elif self._status_key:
            self._say(self._status_key, **self._status_kw)
        elif view.last_checked:
            self._say(self._count_key(view.behind), count=view.behind)
        a11y.describe(self.version_label, self.version_label.text())
        a11y.describe(self.status, self.status.text())
        a11y.describe(self.changes, self._t("updates.changes.name"), self.changes.text())
        a11y.describe(self.check_button, self._t("updates.check"))
        a11y.describe(self.apply_button, self._t("updates.apply"))
        self.setAccessibleName(self._t("updates.name"))

    @staticmethod
    def _count_key(behind: int) -> str:
        return "updates.up_to_date" if behind == 0 else ("updates.new_one" if behind == 1 else "updates.new_many")

    # -- work off the UI thread ----------------------------------------------------------------------------------

    def _run(self, kind: str, fn: Callable[[], object]) -> None:
        self._busy = True
        self.refresh()
        if self._sync:
            self._finish(kind, self._safe(fn))
            return

        def work() -> None:
            try:
                result = self._safe(fn)
                self._bridge.done.emit(kind, result)
            except Exception:  # noqa: BLE001 - never let anything escape a worker thread
                log.exception("update worker failed")

        threading.Thread(target=work, name=f"jarvis-update-{kind}", daemon=True).start()

    @staticmethod
    def _safe(fn: Callable[[], object]) -> object:
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - shown plainly, logged
            log.warning("update action failed: %s: %s", type(exc).__name__, exc)
            return exc

    def _on_done(self, kind: str, result: object) -> None:
        self._finish(kind, result)

    def _finish(self, kind: str, result: object) -> None:
        self._busy = False
        if isinstance(result, Exception):
            self._say("updates.failed", detail=type(result).__name__)
        elif kind == "check":
            self._after_check(result)
        else:
            self._after_apply(result)
        self.refresh()

    def _after_check(self, res) -> None:
        if res.message == "no_repo":
            self._say("updates.no_repo")
        elif res.offline:
            self._say("updates.offline")
        elif not res.ok:
            self._say("updates.failed", detail=res.message)
        else:
            self._say(self._count_key(res.behind), count=res.behind)

    def _after_apply(self, res) -> None:
        if res.message == "no_repo":
            self._say("updates.no_repo")
        elif res.status in ("updated", "up_to_date"):
            self._say("updates.restart" if res.status == "updated" else "updates.up_to_date")
        else:
            self._say("updates.failed", detail=res.message)

    # -- actions ------------------------------------------------------------------------------------------------------

    def check(self) -> None:
        if not self._busy:
            self._run("check", self.controller.check)

    def apply(self) -> None:
        if self._busy:
            return
        plan = self.controller.plan()
        if not plan.ok or not plan.behind:
            if plan.refusal:
                self._say("updates.no_repo" if plan.refusal == "no_repo" else "updates.failed", detail=plan.refusal)
                self.refresh()
            return
        steps = "\n".join(f"- {s}" for s in plan.steps)
        if not self._confirm(self, self._t("updates.confirm_title"), self._t("updates.confirm_body", steps=steps)):
            return
        self._run("apply", self.controller.apply)
