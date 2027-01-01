"""Settings > "Where is my data going?": one calm screen, plain words.

Row 2387 (Lane W4). The idea (tell the person exactly what leaves the machine) is from the Freefall
cross-check (MIT); the code is ours. It only reads the record kept by `egress.py` (Lane W2):
`summary()` for the hosts and `is_local_only()` for the headline.

* big sentence: "Everything stays on this Mac"  /  "Some things leave this Mac"  /  "Not checked yet"
* below it, only when something left: each place contacted, why, and how many times
* no byte counts, no jargon, no paths; a failed attempt still counts as contacted

`describe()` is pure (testable without Qt); `load_summary()` is the adapter to `egress`; it never raises.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from .. import i18n
from . import a11y

log = logging.getLogger(__name__)

MAX_WHY = 3


@dataclass
class HostRow:
    host: str
    calls: int
    failed: int
    kinds: list[str] = field(default_factory=list)
    purposes: list[str] = field(default_factory=list)


@dataclass
class PrivacyView:
    status: str  # "local" | "remote" | "unknown"
    hosts: list[HostRow] = field(default_factory=list)
    local_calls: int = 0
    error: bool = False  # the record could not be read (not the same as "recording is off")


def read_summary(last: int = 200) -> dict | None:
    """The egress summary; None when recording is off. Raises when the record cannot be read."""
    from .. import egress

    if not getattr(egress.get_log(), "enabled", True):
        return None  # recording is off: nothing can be promised
    data = egress.summary(last=last)
    return data if isinstance(data, dict) else None


def load_summary(last: int = 200) -> dict | None:
    """Like `read_summary` but never raises: an unreadable record is logged and comes back as None."""
    try:
        return read_summary(last)
    except Exception as exc:  # noqa: BLE001 - a privacy view never crashes the window
        log.warning("privacy: egress summary unavailable: %s: %s", type(exc).__name__, exc)
        return None


def _is_local(host: str) -> bool:
    try:
        from .. import egress

        return bool(egress.is_local_host(host))
    except Exception as exc:  # noqa: BLE001 - fall back to the plain list; an unknown host counts as leaving
        log.debug("privacy: egress.is_local_host failed (%s: %s); using the built-in list", type(exc).__name__, exc)
        return host in ("localhost", "127.0.0.1", "::1") or host.startswith("stdio:")


def _count(value: object) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _kinds(value: object) -> list[str]:
    return [str(k) for k in value] if isinstance(value, (list, tuple, set)) else []


def describe(summary: dict | None) -> PrivacyView:
    """Turn an egress summary into what the screen shows. Tolerant of missing keys."""
    if not isinstance(summary, dict):
        return PrivacyView("unknown")
    by_host = summary.get("by_host") if isinstance(summary.get("by_host"), dict) else {}
    last = summary.get("last") if isinstance(summary.get("last"), list) else []
    purposes: dict[str, list[str]] = {}
    for rec in last:
        if isinstance(rec, dict) and rec.get("purpose") and rec.get("host"):
            seen = purposes.setdefault(str(rec["host"]), [])
            if str(rec["purpose"]) not in seen and len(seen) < MAX_WHY:
                seen.append(str(rec["purpose"]))
    rows: list[HostRow] = []
    local_calls = 0
    for host, info in by_host.items():
        info = info if isinstance(info, dict) else {}
        calls = _count(info.get("calls"))
        if _is_local(str(host)):
            local_calls += calls
            continue
        rows.append(HostRow(
            host=str(host), calls=calls, failed=_count(info.get("failed")),
            kinds=_kinds(info.get("kinds")), purposes=purposes.get(str(host), []),
        ))
    rows.sort(key=lambda r: (-r.calls, r.host))
    local_only = summary.get("local_only")
    if local_only is None:
        local_only = not rows
    # trust the row list too: a host we can see is a host that was contacted
    status = "remote" if (rows or not local_only) else "local"
    return PrivacyView(status, rows, local_calls)


class PrivacyPanel(QFrame):
    def __init__(self, provider: Callable[[], dict | None] = read_summary,
                 language: str | None = None, parent=None):
        super().__init__(parent)
        self._provider = provider
        self.language = i18n.normalize(language)
        self.setObjectName("privacyPanel")
        box = QVBoxLayout(self)
        box.setContentsMargins(4, 8, 4, 8)
        box.setSpacing(8)

        self.title = QLabel()
        self.title.setObjectName("sectionTitle")
        box.addWidget(self.title)
        self.headline = QLabel()
        self.headline.setObjectName("privacyHeadline")
        self.headline.setWordWrap(True)
        # The big plain sentence: the display size of the type scale, bold (never colour alone).
        box.addWidget(self.headline)
        self.detail = QLabel()
        self.detail.setObjectName("muted")
        self.detail.setWordWrap(True)
        box.addWidget(self.detail)

        self.hosts_title = QLabel()
        self.hosts_title.setObjectName("sectionTitle")
        box.addWidget(self.hosts_title)
        self.hosts = QLabel()
        self.hosts.setObjectName("privacyHosts")
        self.hosts.setWordWrap(True)
        self.hosts.setTextFormat(Qt.TextFormat.PlainText)
        self.hosts.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(self.hosts)

        foot = QHBoxLayout()
        self.scope = QLabel()
        self.scope.setObjectName("muted")
        self.scope.setWordWrap(True)
        foot.addWidget(self.scope, 1)
        self.refresh_button = QPushButton()
        self.refresh_button.clicked.connect(self.refresh)
        foot.addWidget(self.refresh_button)
        box.addLayout(foot)
        self.refresh()

    # -- text ------------------------------------------------------------------

    def _t(self, key: str, **kw) -> str:
        text = i18n.t(key, self.language)
        return text.format(**kw) if kw else text

    def set_language(self, language: str | None) -> None:
        self.language = i18n.normalize(language)
        self.refresh()

    def _why(self, row: HostRow) -> str:
        things = [self._t(f"privacy.kind.{k}") if i18n.t(f"privacy.kind.{k}", "en") != f"privacy.kind.{k}"
                  else self._t("privacy.kind.other") for k in row.kinds]
        things = list(dict.fromkeys(things))
        if row.purposes:
            things = [f"{things[0]} ({', '.join(row.purposes)})"] + things[1:] if things else list(row.purposes)
        return self._t("privacy.why", why=", ".join(things)) if things else self._t("privacy.why_unknown")

    def _host_lines(self, rows: list[HostRow]) -> str:
        lines = []
        for row in rows:
            times = self._t("privacy.times_one" if row.calls == 1 else "privacy.times_many", count=row.calls)
            failed = f", {self._t('privacy.failed', count=row.failed)}" if row.failed else ""
            lines.append(f"{row.host}  -  {times}{failed}\n{self._why(row)}")
        return "\n\n".join(lines)

    # -- show ------------------------------------------------------------------------

    def refresh(self) -> None:
        try:
            view = describe(self._provider())
        except Exception as exc:  # noqa: BLE001 - never crash the settings page
            log.warning("privacy: could not read the record: %s: %s", type(exc).__name__, exc)
            log.debug("privacy: read failure detail", exc_info=True)
            view = PrivacyView("unknown", error=True)
        self.view = view
        self.title.setText(self._t("privacy.title"))
        key = {"local": "privacy.local_yes", "remote": "privacy.local_no", "unknown": "privacy.unknown"}[view.status]
        self.headline.setText(self._t(key))
        self.detail.setText(self._t("privacy.load_failed" if view.error else key + "_detail"))
        remote = view.status == "remote"
        self.hosts_title.setVisible(remote)
        self.hosts.setVisible(remote)
        self.hosts_title.setText(self._t("privacy.hosts_title"))
        if view.hosts:
            self.hosts.setText(self._host_lines(view.hosts))
        else:  # "some things leave" with no place named: say the list is missing, never "none contacted"
            self.hosts.setText(self._t("privacy.hosts_missing" if remote else "privacy.none"))
        scope = self._t("privacy.scope")
        if view.status != "unknown" and view.local_calls:
            scope += " " + self._t("privacy.local_count", count=view.local_calls)
        self.scope.setText(scope)
        self.refresh_button.setText(self._t("privacy.refresh"))
        a11y.describe(self.headline, self.headline.text(), self.detail.text())
        a11y.describe(self.hosts, self._t("privacy.hosts.name"), self.hosts.text())
        a11y.describe(self.refresh_button, self._t("privacy.refresh"))
        self.setAccessibleName(self._t("privacy.name"))
