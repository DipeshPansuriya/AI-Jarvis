"""Qt widget for the Voice Showcase (Settings > Voice).

The panel lists the catalog from :mod:`jarvis.voice_showcase`, gives every
entry a Play/Preview button for the fixed Hinglish sample, and plays the clip
through the app's normal audio path (``afplay`` via ``native_common.play_wav``)
on a worker thread so the window never freezes. Only one preview runs at a
time; Stop kills the afplay process and, if synthesis is still running, marks
the result stopped (usage is already booked because the request was sent).

Paid (Sarvam) previews go through an explicit confirmation dialog by default
and are counted in a :class:`~jarvis.voice_showcase.ShowcaseLedger` that
enforces a USD budget and a preview cap. Kokoro previews are local and free.

Tests inject a fake synthesizer/player and pass a ledger with a tmp log, so
the suite never makes a live paid call and never opens audio hardware.
"""

from __future__ import annotations

import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from . import i18n, keychain
from .io import write_wav
from .native_common import play_wav
from .voice_showcase import (
    SHOWCASE_SAMPLE,
    PreviewPlan,
    PreviewTarget,
    ShowcaseEntry,
    ShowcaseLedger,
    ledger_for_config,
    plan_preview,
    synthesize_preview,
    target_for_model,
    showcase_catalog,
    showcase_config,
)


def _language_label(merged: dict) -> str:
    language = str(((merged.get("app") or {}).get("language")) or "en")
    return "Hindi + English" if language == "hi_en" else "English"


class _PreviewWorker(QThread):
    """Synthesize one preview, write it to a temp wav, play it."""

    finished = Signal(object)  # info dict from synthesize_preview
    failed = Signal(str)
    stopped = Signal()
    playing = Signal()

    def __init__(
        self,
        merged: dict,
        target: PreviewTarget,
        ledger: ShowcaseLedger,
        text: str,
        confirmed: bool,
        synthesizer: Callable | None,
        player: Callable | None,
        stop_event: threading.Event,
        proc_holder: list,
        parent=None,
    ):
        super().__init__(parent)
        self._merged = merged
        self._target = target
        self._ledger = ledger
        self._text = text
        self._confirmed = confirmed
        # Defaults must be the real implementations: the window used to build
        # the panel without a synthesizer/player, and every preview died in the
        # worker with "'NoneType' object is not callable" at playback.
        self._synthesizer = synthesizer or synthesize_preview
        self._player = player or play_wav
        self._stop_event = stop_event
        self._proc_holder = proc_holder

    def run(self) -> None:  # noqa: D102 - QThread API
        try:
            clip, info = synthesize_preview(
                self._merged,
                self._target,
                text=self._text,
                confirmed=self._confirmed,
                synthesizer=self._synthesizer,
                ledger=self._ledger,
            )
            if self._stop_event.is_set():
                self.stopped.emit()
                return
            with tempfile.TemporaryDirectory(prefix="jarvis-preview-") as tmp:
                path = Path(tmp) / "preview.wav"
                write_wav(path, clip)
                self.playing.emit()
                code, detail = self._player(str(path), self._proc_holder)
                if self._stop_event.is_set():
                    self.stopped.emit()
                    return
                if code != 0:
                    self.failed.emit(f"playback failed (exit {code}): {detail}")
                    return
            self.finished.emit(info)
        except Exception as exc:  # noqa: BLE001 - reported in the row, never raised
            if self._stop_event.is_set():
                self.stopped.emit()
                return
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class _ShowcaseRow(QWidget):
    """One catalog entry: name, details, cost, Play/Preview button, status."""

    def __init__(
        self,
        entry: ShowcaseEntry,
        *,
        language_text: str,
        on_play: Callable[[str], None],
        cost_text: str,
    ):
        super().__init__()
        self.entry = entry
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(8)

        left = QVBoxLayout()
        left.setSpacing(0)
        name = QLabel(
            entry.target.voice if entry.target.provider == "sarvam" else entry.target.id
        )
        name.setMinimumWidth(140)
        name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        left.addWidget(name)

        if entry.target.provider == "sarvam":
            detail = f"Sarvam · voice {entry.target.voice or '—'}"
        else:
            detail = f"Kokoro · {entry.target.model}"
        detail += f" · {language_text}"
        detail_label = QLabel(detail)
        detail_label.setWordWrap(True)
        left.addWidget(detail_label)

        cost = QLabel(cost_text)
        cost.setMinimumWidth(110)
        cost.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        cost.setObjectName("muted")

        button = QPushButton(
            "Preview" if entry.target.provider == "sarvam" else "Play"
        )
        button.setMinimumWidth(96)
        button.clicked.connect(
            lambda _checked=False, target_id=entry.target.id: on_play(target_id)
        )
        if not entry.available:
            button.setEnabled(False)

        status = QLabel("")
        status.setWordWrap(True)
        status.setMinimumWidth(200)
        status.setObjectName("muted")

        layout.addLayout(left, 1)
        layout.addWidget(cost, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(status, 1)
        self.button = button
        self.status = status
        self.cost = cost

    def set_status(self, text: str) -> None:
        self.status.setText(text or "")
        self.status.setVisible(bool(text or ""))

    def set_busy(self, busy: bool) -> None:
        self.button.setEnabled((not busy) and self.entry.available)
        self.button.setText(
            "…" if busy else ("Preview" if self.entry.target.provider == "sarvam" else "Play")
        )


class VoiceShowcasePanel(QWidget):
    """The showcase list. Owns the ledger, the worker and the stop handle."""

    # (target id, state, localized message)
    state_changed = Signal(str, str, str)

    def __init__(
        self,
        merged: dict,
        *,
        language: str = "en",
        synthesizer: Callable | None = None,
        player: Callable | None = None,
        ledger: ShowcaseLedger | None = None,
        ledger_provider: Callable[[], ShowcaseLedger] | None = None,
        confirm: Callable[[PreviewPlan], bool] | None = None,
        keychain: "keychain.KeychainBackend | None" = None,
        parent=None,
    ):
        super().__init__(parent)
        self._merged = merged
        self._language = language
        self._keychain = keychain
        # Same defaults as the worker: no caller should have to pass a player,
        # or previews crash at playback in the real app.
        self._synthesizer = synthesizer or synthesize_preview
        self._player = player or play_wav
        self._ledger_provider = ledger_provider
        self._ledger_obj = ledger
        self._confirm = confirm
        self._rows: dict[str, _ShowcaseRow] = {}
        self._entries: list[ShowcaseEntry] = []
        self._statuses: dict[str, str] = {}
        self._busy = False
        self._current_id: str | None = None
        self._last_message = ""
        self._stop_event = threading.Event()
        self._proc_holder: list = []
        self._worker: _PreviewWorker | None = None
        self._build()
        self._rebuild()

    # -- construction -------------------------------------------------------

    def _t(self, key: str, **kwargs) -> str:
        template = i18n.t(key, self._language)
        return template.format(**kwargs) if kwargs else template

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        intro = QLabel(self._t("voice.showcase.intro"))
        intro.setWordWrap(True)
        intro.setObjectName("muted")
        layout.addWidget(intro)

        layout.addWidget(QLabel(self._t("voice.showcase.sample", sample=SHOWCASE_SAMPLE)))

        self.budget_label = QLabel("")
        self.budget_label.setWordWrap(True)
        layout.addWidget(self.budget_label)

        controls = QVBoxLayout()
        controls.setSpacing(4)
        self.stop_button = QPushButton(self._t("voice.showcase.stop"))
        self.stop_button.setObjectName("ghost")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        controls.addWidget(self.stop_button)
        layout.addLayout(controls)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setMinimumHeight(180)
        scroll.setMaximumHeight(320)
        self.list_host = QWidget()
        self.list_layout = QVBoxLayout(self.list_host)
        self.list_layout.setContentsMargins(0, 0, 0, 0)
        self.list_layout.setSpacing(0)
        self.list_layout.addStretch(1)
        scroll.setWidget(self.list_host)
        layout.addWidget(scroll, 1)

        self.empty_label = QLabel(self._t("voice.showcase.empty"))
        self.empty_label.setWordWrap(True)
        self.empty_label.setVisible(False)
        layout.addWidget(self.empty_label)

        self.footer_label = QLabel("")
        self.footer_label.setWordWrap(True)
        self.footer_label.setObjectName("muted")
        layout.addWidget(self.footer_label)

    def _ledger(self) -> ShowcaseLedger:
        if self._ledger_obj is None:
            if self._ledger_provider is not None:
                self._ledger_obj = self._ledger_provider()
            else:
                self._ledger_obj = ledger_for_config(self._merged)
        return self._ledger_obj

    # -- catalog -------------------------------------------------------------

    def set_merged(self, merged: dict, language: str | None = None) -> None:
        """Refresh the catalog/labels after a settings reload or save."""
        self._merged = merged
        if language is not None:
            self._language = language
        cfg = showcase_config(merged)
        if self._ledger_obj is not None:
            # Follow budget/cap changes (including a lowered cap) but keep the
            # usage log and the recorded usage.
            self._ledger_obj.configure(
                budget_usd=cfg["budget_usd"], max_previews=cfg["max_previews"]
            )
        if self._busy:
            return  # the running preview keeps its snapshot; rebuild on finish
        self._rebuild()

    def entries(self) -> list[ShowcaseEntry]:
        return list(self._entries)

    def target_for_model(
        self, model_id: str, provider: str | None = None
    ) -> PreviewTarget:
        return target_for_model(self._merged, model_id, provider)

    # -- previewing ----------------------------------------------------------

    def preview(self, entry_id: str, *, confirmed: bool = False) -> bool:
        """Start a preview for a catalog entry. False if busy/unavailable."""
        if self._busy:
            return False
        entry = next((e for e in self._entries if e.target.id == entry_id), None)
        if entry is None:
            return False
        if not entry.available:
            self._reject(entry.target, entry.reason, "unavailable")
            return False
        plan = plan_preview(
            self._merged, entry.target, ledger=self._ledger(), backend=self._keychain
        )
        if not plan.available:
            self._reject(entry.target, plan.reason or plan.budget_reason, "error")
            return False
        if plan.paid and plan.requires_confirmation and not confirmed:
            if not self._ask_confirm(plan):
                self._reject(entry.target, None, "cancelled")
                return False
        self._begin(entry.target, plan, confirmed=True)
        return True

    def preview_model(self, model_id: str, provider: str | None = None) -> bool:
        """Preview the model currently shown in the Settings model row."""
        provider = provider or str(
            ((self._merged.get("voice_selection") or {}).get("provider")) or "kokoro"
        )
        target = self.target_for_model(model_id, provider)
        if self._busy:
            return False
        plan = plan_preview(
            self._merged, target, ledger=self._ledger(), backend=self._keychain
        )
        if not plan.available:
            self._reject(target, plan.reason or plan.budget_reason, "error")
            return False
        if plan.paid and plan.requires_confirmation:
            if not self._ask_confirm(plan):
                self._reject(target, None, "cancelled")
                return False
        self._begin(target, plan, confirmed=True)
        return True

    def _begin(self, target: PreviewTarget, plan, confirmed: bool) -> None:
        self._busy = True
        self._current_id = target.id
        self._last_message = ""
        self._stop_event.clear()
        self._proc_holder.clear()
        self.stop_button.setEnabled(True)
        self.stop_button.setText(self._t("voice.showcase.stop"))
        for row in self._rows.values():
            row.set_busy(True)
        row = self._rows.get(target.id)
        if row is not None:
            row.set_status(self._t("voice.showcase.loading"))
            self._statuses[target.id] = self._t("voice.showcase.loading")
        self.state_changed.emit(target.id, "loading", self._t("voice.showcase.loading"))
        self._worker = _PreviewWorker(
            self._merged,
            target,
            self._ledger(),
            SHOWCASE_SAMPLE,
            confirmed,
            self._synthesizer,
            self._player,
            self._stop_event,
            self._proc_holder,
            parent=self,
        )
        self._worker.finished.connect(
            lambda info, tid=target.id: self._succeeded(tid, info)
        )
        self._worker.failed.connect(
            lambda message, tid=target.id: self._failed(tid, message)
        )
        self._worker.stopped.connect(lambda tid=target.id: self._stopped(tid))
        self._worker.playing.connect(lambda tid=target.id: self._on_playing(tid))
        self._worker.start()

    def _on_playing(self, target_id: str) -> None:
        text = self._t("voice.showcase.playing")
        row = self._rows.get(target_id)
        if row is not None:
            row.set_status(text)
            self._statuses[target_id] = text
        self.state_changed.emit(target_id, "playing", text)

    def _reject(self, target: PreviewTarget, reason: str | None, kind: str) -> None:
        if kind == "cancelled":
            message = self._t("voice.showcase.cancelled")
        elif kind == "unavailable":
            message = self._t("voice.showcase.unavailable", reason=reason or "unavailable")
        else:
            message = self._t("voice.showcase.error", message=reason or "unknown error")
        self._last_message = message
        row = self._rows.get(target.id)
        if row is not None:
            row.set_status(message)
            self._statuses[target.id] = message
        self.state_changed.emit(target.id, kind, message)

    def stop(self) -> None:
        """Stop the active preview: kill playback, abort before playback."""
        if not self._busy:
            return
        self._stop_event.set()
        self.stop_button.setText(self._t("voice.showcase.stopping"))
        for proc in list(self._proc_holder):
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            except Exception:  # noqa: BLE001 - a dead process is the goal
                pass
        self._proc_holder.clear()

    # -- results -------------------------------------------------------------

    def _succeeded(self, target_id: str, info: dict) -> None:
        self._finish(target_id, ok=True, info=info)

    def _failed(self, target_id: str, message: str) -> None:
        self._finish(target_id, ok=False, message=message)

    def _stopped(self, target_id: str) -> None:
        self._finish(target_id, ok=False, stopped=True)

    def _finish(
        self,
        target_id: str,
        *,
        ok: bool,
        info: dict | None = None,
        message: str | None = None,
        stopped: bool = False,
    ) -> None:
        self._busy = False
        self._current_id = None
        self._stop_event.clear()
        self._proc_holder.clear()
        self.stop_button.setEnabled(False)
        self.stop_button.setText(self._t("voice.showcase.stop"))

        if ok and info is not None:
            text = self._t(
                "voice.showcase.done", seconds=f"{float(info.get('seconds', 0.0)):.1f}"
            )
            plan = info.get("plan")
            if plan is not None and plan.paid:
                text += f" · ${float(info.get('cost_usd') or 0.0):.6f}"
            state = "done"
        elif stopped:
            text = self._t("voice.showcase.stopped")
            state = "stopped"
        else:
            text = self._t("voice.showcase.error", message=message or "unknown error")
            state = "error"

        for row in self._rows.values():
            row.set_busy(False)
        row = self._rows.get(target_id)
        if row is not None:
            row.set_status(text)
            self._statuses[target_id] = text
        self.state_changed.emit(target_id, state, text)

    # -- rows ----------------------------------------------------------------

    def _rebuild(self) -> None:
        if not showcase_config(self._merged)["enabled"]:
            self._entries = []
            for row in self._rows.values():
                row.setParent(None)
                row.deleteLater()
            self._rows.clear()
            while self.list_layout.count():
                item = self.list_layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.setParent(None)
                    widget.deleteLater()
            self.empty_label.setText(self._t("voice.showcase.disabled"))
            self.empty_label.setVisible(True)
            self._update_budget_label()
            return
        self._entries = showcase_catalog(self._merged, backend=self._keychain)
        for row in self._rows.values():
            row.setParent(None)
            row.deleteLater()
        self._rows.clear()
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        if not self._entries:
            self.empty_label.setVisible(True)
            self._update_budget_label()
            return
        self.empty_label.setVisible(False)
        language_text = _language_label(self._merged)
        for entry in self._entries:
            row = _ShowcaseRow(
                entry,
                language_text=language_text,
                on_play=self._on_play,
                cost_text=self._cost_text(entry),
            )
            previous = self._statuses.get(entry.target.id, "")
            if previous:
                row.set_status(previous)
            self.list_layout.insertWidget(self.list_layout.count() - 1, row)
            self._rows[entry.target.id] = row
        self._update_budget_label()

    def _on_play(self, target_id: str) -> None:
        if self._busy:
            return
        entry = next((e for e in self._entries if e.target.id == target_id), None)
        if entry is None:
            return
        if not entry.available:
            self._reject(entry.target, entry.reason, "unavailable")
            return
        if not self.preview(target_id):
            return

    def _cost_text(self, entry: ShowcaseEntry) -> str:
        if entry.target.provider == "kokoro":
            return self._t("voice.showcase.free")
        plan = plan_preview(
            self._merged, entry.target, ledger=self._ledger(), backend=self._keychain
        )
        if not plan.available:
            return "—"
        if not plan.priced:
            return self._t("voice.showcase.unpriced")
        return f"~${plan.estimated_cost_usd:.6f}"

    def _update_budget_label(self) -> None:
        summary = self._ledger().summary()
        self.budget_label.setText(
            self._t(
                "voice.showcase.budget",
                used=summary["previews"],
                max=summary["max_previews"],
                used_usd=f"${summary['used_usd']:.4f}",
                budget=f"${summary['budget_usd']:.2f}",
            )
        )
        self.footer_label.setText(
            self._t("voice.showcase.usage_log", path=summary["log_path"])
        )

    def set_ledger(self, ledger: ShowcaseLedger) -> None:
        """Swap the ledger (tests use a tmp log; production keeps one)."""
        self._ledger_obj = ledger
        self._update_budget_label()

    def set_synthesizer(self, synthesizer: Callable | None) -> None:
        self._synthesizer = synthesizer

    def set_player(self, player: Callable | None) -> None:
        self._player = player

    def set_confirm(self, confirm: Callable[[PreviewPlan], bool] | None) -> None:
        self._confirm = confirm

    def _ask_confirm(self, plan: PreviewPlan) -> bool:
        if self._confirm is not None:
            try:
                return bool(self._confirm(plan))
            except Exception:  # noqa: BLE001 - a broken hook must not preview
                return False
        ledger = self._ledger()
        box = QMessageBox(self)
        box.setWindowTitle(self._t("voice.showcase.confirm.title"))
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(
            self._t(
                "voice.showcase.confirm.body",
                cost=f"${plan.estimated_cost_usd:.6f}",
                n=ledger.paid_previews + 1,
                max=ledger.max_previews,
                used_usd=f"${ledger.used_usd:.4f}",
                budget=f"${ledger.budget_usd:.2f}",
            )
        )
        box.setStandardButtons(
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel
        )
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        return box.exec() == QMessageBox.StandardButton.Yes

    # -- state helpers used by the window -----------------------------------

    def current_target_id(self) -> str | None:
        return self._current_id

    def status_text(self, target_id: str) -> str:
        row = self._rows.get(target_id)
        return row.status.text() if row is not None else ""