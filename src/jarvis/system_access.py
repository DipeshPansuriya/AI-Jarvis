"""System access by command (row 2401, lane K5): one policy function, one audit log, five tiers.

    Tier 0 READ         system info, running apps, top processes, file metadata in approved folders
    Tier 1 REVERSIBLE   open/focus/minimise, volume/mute/brightness, dark mode, Focus status, lock screen
    Tier 2 FILES        list/read/copy/move/rename/mkdir/zip/unzip/trash, ONLY inside approved folders
    Tier 3 COMMANDS     macOS Shortcuts from an allowlist, config command templates (argv + typed placeholders)
    Tier 4 SHELL        one command line, argv only, hard deny list, default OFF behind its own switch

Every action goes through ``authorize(action, cfg) -> Decision(allow|confirm|deny, plain reason)``. A
confirmation exists ONLY as a handler installed by the app (the Settings window or the CLI prompt):
``SystemAccess`` has no ``confirmed`` argument anywhere, so a model cannot approve its own action; with no
handler nothing mutating runs. A kill-switch press while a dialog is open cancels the action.

Mutating actions of tier 2-4: audit "intent" first (refused when the log cannot be written), then the
acting lock (one actor at a time, ``busy: <who>`` otherwise), then the work, then the audit "result".
The audit log is ``~/.jarvis/system-audit.jsonl``: append-only, 0600, rotated, scrubbed with text_redact.

Results use the shared vocabulary (``ControlResult``: verified / unverified / failed / cancelled).
Command output and file text are untrusted data: scrubbed, capped and labelled before the model sees them.
Clicking or typing inside other apps is NOT here (it needs Accessibility and a separate yes).

Config: the ``system_access:`` section of config/jarvis.yaml (docs/SYSTEM-ACCESS.md).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import audit_chain, file_ops, shell_policy, system_info
from . import desktop_control as _dc
from .desktop_control import (
    ACTING_LOCK,
    ActingBusy,
    ActingLock,
    ControlResult,
    DesktopController,
    UndoEntry,
    run_command,
)
from .shell_policy import ExecResult, ExecSpec, PolicyError

log = logging.getLogger(__name__)

ALLOW, CONFIRM, DENY = "allow", "confirm", "deny"
DEFAULT_AUDIT_PATH = "~/.jarvis/system-audit.jsonl"
DEFAULT_CWD = "~/.jarvis/sandbox"
MAX_SHORTCUTS = 100
MAX_AUDIT_STR = 1000
UNTRUSTED_FIELDS = ("output", "text")


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def _flag(section: dict, key: str, default: bool) -> bool:
    value = section.get(key, default)
    return value if isinstance(value, bool) else default


def _clamp(section: dict, key: str, default, low, high, *, integer=True):
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and math.isnan(value)):
        return default
    value = int(value) if integer else float(value)
    return max(low, min(high, value))


def valid_shortcut_name(name) -> bool:
    """A Shortcut name we will ever pass to ``shortcuts run``: plain text, no leading dash, no hidden characters."""
    return (isinstance(name, str) and bool(name) and len(name) <= 80 and not name.startswith("-")
            and name == name.strip() and not shell_policy._has_bad_chars(name))


_PROGRAM_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,39}$")


def _parse_allowed_programs(raw, errors: list[str]) -> tuple:
    """``shell_allowed_programs``: plain program names. Never a shell, wrapper or interpreter (they are dropped with a
    reason); a missing or non-list value is the conservative default."""
    if raw is None:
        return shell_policy.DEFAULT_SHELL_PROGRAMS
    if not isinstance(raw, list):
        errors.append("shell_allowed_programs must be a list of program names; the default list is used")
        return shell_policy.DEFAULT_SHELL_PROGRAMS
    names: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not _PROGRAM_NAME.fullmatch(item.strip()):
            errors.append(f"shell_allowed_programs: {item!r} is not a plain program name")
            continue
        name = item.strip().casefold()
        if name in shell_policy.FORBIDDEN_PROGRAMS or shell_policy._is_interpreter(name):
            errors.append(f"shell_allowed_programs: {name} is never run (shell, wrapper or interpreter); use a command template")
            continue
        if name not in names:
            names.append(name)
    return tuple(names)


def _parse_program_paths(raw, errors: list[str]) -> tuple:
    """``program_paths``: exact absolute paths of programs outside the system folders the person trusts."""
    if raw in (None, []):
        return ()
    if not isinstance(raw, list):
        errors.append("program_paths must be a list of absolute paths")
        return ()
    paths: list[str] = []
    for item in raw:
        if isinstance(item, str) and os.path.isabs(item.strip()) and not shell_policy._has_bad_chars(item):
            path = os.path.normpath(item.strip())
            if path not in paths:
                paths.append(path)
        else:
            errors.append(f"program_paths: {item!r} must be an absolute path")
    return tuple(paths)


@dataclass(frozen=True)
class SystemAccessConfig:
    read: bool = True
    reversible: bool = True
    files: bool = True  # effective only with at least one valid approved folder
    commands: bool = False
    allow_arbitrary_shell: bool = False
    allow_network_commands: bool = False
    folders: tuple = ()
    shortcuts: tuple = ()
    templates: dict = field(default_factory=dict)
    limits: file_ops.Limits = field(default_factory=file_ops.Limits)
    cmd_timeout_s: float = shell_policy.DEFAULT_TIMEOUT_S
    cmd_output_bytes: int = shell_policy.DEFAULT_MAX_OUTPUT
    audit_path: str = DEFAULT_AUDIT_PATH
    audit_max_bytes: int = 1_000_000
    audit_keep: int = 5
    shell_cwd: str = DEFAULT_CWD
    shell_allowed_programs: tuple = shell_policy.DEFAULT_SHELL_PROGRAMS
    program_paths: tuple = ()
    errors: tuple = ()
    home: str | None = None

    @classmethod
    def from_raw(cls, raw, *, home: str | None = None) -> "SystemAccessConfig":
        """Parse the ``system_access`` mapping (or a whole config with that key). Junk falls back to the safe default."""
        if isinstance(raw, dict) and "system_access" in raw:
            raw = raw["system_access"]
        section = raw if isinstance(raw, dict) else {}
        errors: list[str] = []
        folders: list[str] = []
        raw_folders = section.get("folders", [])
        if isinstance(raw_folders, list):
            for item in raw_folders:
                if isinstance(item, str) and item.strip():
                    folders.append(item.strip())
                else:
                    errors.append("folders: every entry must be a folder path")
        elif raw_folders not in (None, ()):
            errors.append("folders must be a list")
        for folder, why in file_ops.folder_problems(folders, home):
            errors.append(f"folder {folder}: {why}")
        shortcuts: list[str] = []
        raw_shortcuts = section.get("shortcuts", [])
        for item in raw_shortcuts[:MAX_SHORTCUTS] if isinstance(raw_shortcuts, list) else []:
            name = unicodedata.normalize("NFC", item) if isinstance(item, str) else None
            if not valid_shortcut_name(name):
                errors.append(f"shortcuts: {item!r} is not a usable shortcut name")
            elif name not in shortcuts:
                shortcuts.append(name)
        allowed_programs = _parse_allowed_programs(section.get("shell_allowed_programs"), errors)
        program_paths = _parse_program_paths(section.get("program_paths"), errors)
        templates, template_errors = shell_policy.parse_templates(section.get("templates"))
        errors.extend(template_errors)
        raw_limits = section.get("limits") if isinstance(section.get("limits"), dict) else {}
        defaults = file_ops.Limits()
        limits = file_ops.Limits(
            max_list=_clamp(raw_limits, "max_list", defaults.max_list, 1, 5000),
            max_read_bytes=_clamp(raw_limits, "max_read_bytes", defaults.max_read_bytes, 1000, 2_000_000),
            max_files=_clamp(raw_limits, "max_files", defaults.max_files, 1, 100_000),
            max_total_bytes=_clamp(raw_limits, "max_total_bytes", defaults.max_total_bytes, 1000, 5_000_000_000),
            max_unzip_bytes=_clamp(raw_limits, "max_unzip_bytes", defaults.max_unzip_bytes, 1000, 5_000_000_000),
            max_ratio=_clamp(raw_limits, "max_ratio", defaults.max_ratio, 2, 10_000),
        )
        audit_path = section.get("audit_path")
        cwd = section.get("shell_cwd")
        return cls(
            read=_flag(section, "read", True),
            reversible=_flag(section, "reversible", True),
            files=_flag(section, "files", True),
            commands=_flag(section, "commands", False),
            allow_arbitrary_shell=_flag(section, "allow_arbitrary_shell", False),
            allow_network_commands=_flag(section, "allow_network_commands", False),
            folders=tuple(folders),
            shortcuts=tuple(shortcuts),
            templates=templates,
            limits=limits,
            cmd_timeout_s=float(_clamp(raw_limits, "cmd_timeout_s", shell_policy.DEFAULT_TIMEOUT_S, 1.0, shell_policy.MAX_TIMEOUT_S, integer=False)),
            cmd_output_bytes=_clamp(raw_limits, "cmd_output_bytes", shell_policy.DEFAULT_MAX_OUTPUT, 200, shell_policy.MAX_OUTPUT_CAP),
            audit_path=audit_path if isinstance(audit_path, str) and audit_path.strip() else DEFAULT_AUDIT_PATH,
            audit_max_bytes=_clamp(raw_limits, "audit_max_bytes", 1_000_000, 10_000, 50_000_000),
            audit_keep=_clamp(raw_limits, "audit_keep", 5, 1, 50),
            shell_cwd=cwd if isinstance(cwd, str) and cwd.strip() else DEFAULT_CWD,
            shell_allowed_programs=allowed_programs,
            program_paths=program_paths,
            errors=tuple(errors),
            home=home,
        )

    def roots(self, home: str | None = None) -> list[str]:
        return file_ops.real_roots(self.folders, home or self.home)

    @property
    def files_enabled(self) -> bool:
        return bool(self.files and self.roots())


def load_config(path: str | os.PathLike | None = None) -> SystemAccessConfig:
    """The effective ``system_access`` config (shipped file + the user override). Never raises."""
    try:
        from .config import JarvisConfig

        cfg_path = Path(path) if path else Path(__file__).resolve().parents[2] / "config" / "jarvis.yaml"
        return SystemAccessConfig.from_raw(JarvisConfig.load(cfg_path).raw)
    except Exception:  # noqa: BLE001 - a broken config means the safe defaults
        return SystemAccessConfig.from_raw(None)


# ---------------------------------------------------------------------------
# the policy function
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Action:
    tier: int
    name: str
    args: dict = field(default_factory=dict)
    text: str = ""  # the exact thing shown in the confirm dialog


@dataclass(frozen=True)
class Decision:
    verdict: str
    reason: str = ""


# name -> (tier, kind). kind: read | auto (reversible, no dialog) | confirm | shortcut | template | shell | files_read
_TABLE: dict[str, tuple[int, str]] = {
    "system_info": (0, "read"), "running_apps": (0, "read"), "top_processes": (0, "read"), "file_metadata": (0, "files_read"),
    "open_app": (1, "auto"), "focus_app": (1, "auto"), "minimise_app": (1, "auto"),
    "volume_get": (1, "read"), "volume_set": (1, "auto"), "volume_step": (1, "auto"), "mute_set": (1, "auto"),
    "brightness_get": (1, "read"), "brightness_set": (1, "auto"),
    "dark_mode_get": (1, "read"), "dark_mode_set": (1, "auto"), "focus_status": (1, "read"),
    "lock_screen": (1, "confirm"), "undo_last": (1, "auto"),
    "fs_list": (2, "files_read"), "fs_read": (2, "files_read"), "fs_metadata": (2, "files_read"),
    "fs_copy": (2, "confirm"), "fs_move": (2, "confirm"), "fs_rename": (2, "confirm"), "fs_mkdir": (2, "confirm"),
    "fs_zip": (2, "confirm"), "fs_unzip": (2, "confirm"), "fs_trash": (2, "confirm"),
    "shortcut_list": (3, "read"), "shortcut_run": (3, "shortcut"), "template_list": (3, "read"), "run_template": (3, "template"),
    "shell_run": (4, "shell"),
}
_OFF = {
    0: "System information is switched off (system_access.read). Turn it on in Settings > System access.",
    1: "Quick controls (apps, volume, dark mode) are switched off (system_access.reversible). Turn them on in Settings > System access.",
    2: "File access is switched off (system_access.files). Turn it on in Settings > System access.",
    3: "Commands are switched off (system_access.commands). Turn them on in Settings > System access.",
    4: "Arbitrary shell is switched off (system_access.allow_arbitrary_shell). It is off on purpose; turn it on only in Settings > System access.",
}
_NO_FOLDER = "No folder is approved yet. Add one in Settings > System access (Documents and Desktop are not approved by default)."


def mutating(name: str, cfg: SystemAccessConfig | None = None, args: dict | None = None) -> bool:
    tier_kind = _TABLE.get(name)
    if tier_kind is None:
        return True
    kind = tier_kind[1]
    if kind in ("read", "files_read"):
        return False
    if kind == "template" and cfg is not None and args:
        tpl = cfg.templates.get(str(args.get("template")))
        return not (tpl and tpl.read_only)
    return True


def _shell_cwd_for_policy(cfg: SystemAccessConfig, home: str | None) -> str:
    """The real folder shell commands run in (created on first use), for resolving relative danger targets."""
    chosen = cfg.shell_cwd
    if chosen.startswith("~"):
        chosen = os.path.join(home or os.path.expanduser("~"), chosen[2:]) if chosen.startswith("~/") else os.path.expanduser(chosen)
    return os.path.realpath(chosen)


def authorize(action: Action, cfg: SystemAccessConfig, *, home: str | None = None) -> Decision:
    """The one place that decides whether an action may run, needs a person's yes, or is refused."""
    entry = _TABLE.get(action.name)
    if entry is None:
        return Decision(DENY, f"I do not know the action {action.name!r}.")
    tier, kind = entry
    if action.tier != tier:
        return Decision(DENY, f"{action.name} belongs to a different tier than requested.")
    args = action.args or {}
    if tier == 0 and not cfg.read:
        return Decision(DENY, _OFF[0])
    if tier == 1 and not cfg.reversible:
        return Decision(DENY, _OFF[1])
    if tier == 2:
        if not cfg.files:
            return Decision(DENY, _OFF[2])
        if not cfg.roots(home):
            return Decision(DENY, _NO_FOLDER)
    if action.name == "file_metadata" and not cfg.roots(home):
        return Decision(DENY, _NO_FOLDER)
    if tier == 3 and not cfg.commands:
        return Decision(DENY, _OFF[3])
    if tier == 4 and not cfg.allow_arbitrary_shell:
        return Decision(DENY, _OFF[4])
    if kind in ("read", "files_read", "auto"):
        return Decision(ALLOW)
    if kind == "confirm":
        return Decision(CONFIRM, "this changes things on your Mac, so it needs your yes")
    if kind == "shortcut":
        name = args.get("name")
        if not isinstance(name, str) or unicodedata.normalize("NFC", name) not in cfg.shortcuts:
            return Decision(DENY, "that Shortcut is not on your allowed list (Settings > System access).")
        return Decision(CONFIRM, "a Shortcut can do anything it was built to do, so it needs your yes")
    if kind == "template":
        tpl = cfg.templates.get(str(args.get("template")))
        if tpl is None:
            return Decision(DENY, "there is no command template with that name (Settings > System access).")
        return Decision(ALLOW, "marked read-only in your config") if tpl.read_only else Decision(CONFIRM, "this command changes things, so it needs your yes")
    if kind == "shell":
        try:
            shell_policy.plan_shell(str(args.get("command", "")), allow_network=cfg.allow_network_commands, home=home,
                                    allowed_programs=cfg.shell_allowed_programs, extra_paths=cfg.program_paths,
                                    cwd=_shell_cwd_for_policy(cfg, home))
        except PolicyError as exc:
            return Decision(DENY, str(exc))
        return Decision(CONFIRM, "running a command needs your yes, with the exact text shown")
    return Decision(DENY, "not allowed")


# ---------------------------------------------------------------------------
# audit log
# ---------------------------------------------------------------------------


def _trim(value, limit=MAX_AUDIT_STR):
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "...[cut]"
    if isinstance(value, dict):
        return {str(k)[:60]: _trim(v, limit) for k, v in list(value.items())[:30]}
    if isinstance(value, (list, tuple)):
        return [_trim(v, limit) for v in list(value)[:30]]
    return value


class AuditLog:
    """Append-only JSON lines, 0600 in a 0700 folder, rotated at ``max_bytes``, secrets scrubbed, hash-chained.

    Every line carries ``prev``/``hash`` (see :mod:`jarvis.audit_chain`); legacy
    lines stay readable and a write after them links to their raw bytes.
    Never raises.
    """

    def __init__(self, path: str | os.PathLike = DEFAULT_AUDIT_PATH, *, max_bytes: int = 1_000_000, keep: int = 5,
                 clock: Callable[[], float] = time.time):
        self.path = os.path.expanduser(str(path))
        self.max_bytes = int(max_bytes)
        self.keep = max(1, int(keep))  # rotated files kept: .1 (newest) .. .N (oldest)
        self._clock = clock
        self._lock = threading.Lock()

    def append(self, record: dict) -> bool:
        from . import text_redact

        try:
            rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(self._clock()))}
            rec.update(record)
            rec = text_redact.redact_value(_trim(rec))
            with self._lock:
                folder = os.path.dirname(self.path) or "."
                if not os.path.isdir(folder):
                    os.makedirs(folder, mode=0o700, exist_ok=True)
                # The link is read before a possible rotation: the first line of
                # the fresh file then points at the last hash of the rotated one.
                prev = audit_chain.last_link(self.path)
                line = (json.dumps(audit_chain.chained(rec, prev), ensure_ascii=False, default=str) + "\n").encode("utf-8")
                try:
                    if os.lstat(self.path).st_size + len(line) > self.max_bytes and not os.path.islink(self.path):
                        self._rotate()
                except FileNotFoundError:
                    pass  # no log yet, so nothing to rotate
                fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
                try:
                    os.fchmod(fd, 0o600)
                    os.write(fd, line)
                finally:
                    os.close(fd)
            return True
        except Exception:  # noqa: BLE001 - the caller decides what a failed write means
            return False

    def _rotate(self) -> None:
        """audit.jsonl -> .1 -> .2 ... -> .keep (the oldest falls off): history survives more than one rotation."""
        oldest = f"{self.path}.{self.keep}"
        if os.path.lexists(oldest) and not os.path.islink(oldest):
            os.unlink(oldest)
        for n in range(self.keep - 1, 0, -1):
            src = f"{self.path}.{n}"
            if os.path.lexists(src) and not os.path.islink(src):
                os.replace(src, f"{self.path}.{n + 1}")
        os.replace(self.path, self.path + ".1")

    def tail(self, n: int = 20) -> list[dict]:
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            return []
        try:
            size = os.fstat(fd).st_size
            os.lseek(fd, max(0, size - 256_000), os.SEEK_SET)
            raw = os.read(fd, 256_000)
        except OSError:
            return []
        finally:
            os.close(fd)
        rows = []
        for line in raw.decode("utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
        return rows[-max(1, int(n)):]


# ---------------------------------------------------------------------------
# the facade
# ---------------------------------------------------------------------------

Confirm = Callable[[str, str], bool]
ExecRunner = Callable[..., ExecResult]
_LABEL = {
    "lock_screen": "lock the screen", "fs_copy": "copy files", "fs_move": "move a file or folder", "fs_rename": "rename a file or folder",
    "fs_mkdir": "make a folder", "fs_zip": "make a zip file", "fs_unzip": "unzip a file", "fs_trash": "move to the Trash",
    "shortcut_run": "run a Shortcut", "run_template": "run a command", "shell_run": "run a shell command", "undo_last": "undo the last action",
}


@dataclass
class Prep:
    text: str
    summary: str
    run: Callable[[], ControlResult]


class SystemAccess:
    def __init__(
        self,
        cfg: SystemAccessConfig | None = None,
        *,
        runner: Callable | None = None,
        exec_runner: ExecRunner | None = None,
        confirm: Confirm | None = None,
        controller: DesktopController | None = None,
        audit: AuditLog | None = None,
        lock: ActingLock | None = None,
        home: str | None = None,
        resolve: Callable[[str], str] | None = None,
        killswitch=None,
        acting_wait_s: float | None = None,
    ):
        self.cfg = cfg or SystemAccessConfig.from_raw(None)
        self.runner = runner or run_command
        self.exec_runner: ExecRunner = exec_runner or (lambda spec, cancelled=None: shell_policy.run_argv(spec, cancelled=cancelled))
        self._confirm = confirm
        self._controller = controller
        self.lock = lock or ACTING_LOCK
        self.home = home
        self.resolve = resolve or (lambda program: shell_policy.resolve_program(program, extra_paths=self.cfg.program_paths))
        self._ks = killswitch
        self._wait = acting_wait_s
        self._audit_override = audit
        self._audit_cache: AuditLog | None = None
        self._tls = threading.local()

    # -- wiring ---------------------------------------------------------------

    def set_confirm(self, handler: Confirm | None) -> None:
        """The ONLY way a yes can reach this class: the app installs its dialog (or the CLI its prompt)."""
        self._confirm = handler

    def set_controller(self, controller: DesktopController | None) -> None:
        """Share the app's controller so its Undo button also undoes our actions."""
        self._controller = controller

    def reload(self, cfg: SystemAccessConfig) -> None:
        self.cfg = cfg
        self._audit_cache = None

    @property
    def controller(self) -> DesktopController:
        if self._controller is None:
            self._controller = DesktopController(runner=self.runner if self.runner is not run_command else None,
                                                 acting_lock=self.lock)
        return self._controller

    @property
    def audit(self) -> AuditLog:
        if self._audit_override is not None:
            return self._audit_override
        if self._audit_cache is None or self._audit_cache.path != os.path.expanduser(self.cfg.audit_path):
            self._audit_cache = AuditLog(self.cfg.audit_path, max_bytes=self.cfg.audit_max_bytes, keep=self.cfg.audit_keep)
        return self._audit_cache

    @property
    def killswitch(self):
        if self._ks is None:
            from .killswitch import get_killswitch

            self._ks = get_killswitch()
        return self._ks

    @contextmanager
    def as_who(self, who: str):
        """Label the audit records of the calls made inside (voice | cli | ui)."""
        before = getattr(self._tls, "who", None)
        self._tls.who = str(who)[:20]
        try:
            yield self
        finally:
            self._tls.who = before

    def _who(self) -> str:
        return getattr(self._tls, "who", None) or "voice"

    def _roots(self) -> list[str]:
        return self.cfg.roots(self.home)

    # -- the common path ---------------------------------------------------------

    def _record(self, phase: str, tier: int, name: str, summary: str, outcome: str = "", detail: str = "") -> bool:
        return self.audit.append({"who": self._who(), "tier": tier, "action": name, "phase": phase,
                                  "args": summary, "outcome": outcome, "detail": detail})

    def _denied(self, tier: int, name: str, summary: str, reason: str) -> ControlResult:
        self._record("denied", tier, name, summary, "failed", reason)
        res = ControlResult(name, False, False, reason)
        res.data = {"denied": True}
        return res

    def _cancelled(self, tier: int, name: str, summary: str, reason: str) -> ControlResult:
        self._record("cancelled", tier, name, summary, "cancelled", reason)
        return ControlResult(name, False, False, reason, cancelled=True)

    def _ask(self, tier: int, name: str, text: str, undo_note: str = "") -> tuple[bool, str]:
        handler = self._confirm
        if handler is None:
            return False, "there is no confirmation screen connected, so nothing was run"
        generation = self.killswitch.generation
        body = f"{text}\n\n{undo_note}".strip()
        try:
            answer = handler(f"Jarvis wants to {_LABEL.get(name, name)}", body)
        except Exception:  # noqa: BLE001 - a broken dialog is a no
            return False, "the confirmation screen failed, so nothing was run"
        if self.killswitch.cancelled_since(generation):
            return False, "stopped by the kill switch while waiting; nothing was run"
        if answer is not True:
            return False, "you did not confirm, so nothing was run"
        return True, ""

    def _perform(self, tier: int, name: str, args: dict, build: Callable[[], Prep] | None = None,
                 run: Callable[[], ControlResult] | None = None, *, summary: str = "") -> ControlResult:
        decision = authorize(Action(tier, name, dict(args)), self.cfg, home=self.home)
        summary = summary or ", ".join(f"{k}={v}" for k, v in list(args.items())[:6])
        if decision.verdict == DENY:
            return self._denied(tier, name, summary, decision.reason)
        prep: Prep | None = None
        if build is not None:
            try:
                prep = build()
            except PolicyError as exc:
                return self._denied(tier, name, summary, str(exc))
            except Exception as exc:  # noqa: BLE001 - e.g. a file vanished while planning: a plain refusal, not a traceback
                log.warning("system access %s could not be prepared: %s", name, type(exc).__name__)
                return self._denied(tier, name, summary, f"{name} could not be prepared ({type(exc).__name__}); nothing was done")
            summary = prep.summary or summary
            run = prep.run
        assert run is not None
        is_mutation = mutating(name, self.cfg, args)
        if decision.verdict == CONFIRM:
            note = "Undo is available." if tier in (1, 2) and name not in ("lock_screen",) else ""
            ok, why = self._ask(tier, name, prep.text if prep else summary, note)
            if not ok:
                return self._cancelled(tier, name, summary, why)
        if not is_mutation:
            res = self._guarded_run(name, run)
            self._record("result", tier, name, summary, res.outcome, res.detail)
            return res
        if tier >= 2 and not self._record("intent", tier, name, summary):
            res = ControlResult(name, False, False, "the audit log cannot be written, so I refuse to change anything")
            return res
        wait = _dc.ACTING_WAIT_S if self._wait is None else self._wait
        try:
            lease = self.lock.acquire(f"system {name}", wait)
        except ActingBusy as busy:
            res = ControlResult(name, False, False, f"busy: {busy.owner} (one action at a time; try again in a moment)")
            res.data = {"busy": True, "owner": busy.owner}
        else:
            try:
                res = self._guarded_run(name, run)
            finally:
                self.lock.release(lease)
        self._record("result", tier, name, summary, res.outcome, res.detail)
        return res

    @staticmethod
    def _guarded_run(name: str, run: Callable[[], ControlResult]) -> ControlResult:
        try:
            return run()
        except PolicyError as exc:
            return ControlResult(name, False, False, str(exc))
        except Exception as exc:  # noqa: BLE001 - a crash is a failed result, never a traceback to the model
            log.warning("system access %s failed: %s", name, type(exc).__name__)
            return ControlResult(name, False, False, f"{name} failed ({type(exc).__name__})")

    def _push_undo(self, name: str, outcome: file_ops.FileOutcome) -> None:
        if outcome.undo is None:
            return
        inner = outcome.undo

        def undo() -> ControlResult:
            if not self._record("intent", 2, f"{name}_undo", outcome.undo_desc):  # an undo changes files too: audit first
                return ControlResult("undo_last", False, False, "the audit log cannot be written, so I refuse to change anything")
            ok, detail = inner()
            self._record("result", 2, f"{name}_undo", outcome.undo_desc, "verified" if ok else "failed", detail)
            return ControlResult("undo_last", ok, ok, detail)

        self.controller.push_undo(UndoEntry(name, outcome.undo_desc, undo, needs_confirm=outcome.undo_confirm))

    # -- tier 0 -------------------------------------------------------------------

    def system_info(self) -> ControlResult:
        return self._perform(0, "system_info", {}, run=lambda: system_info.system_info(self.runner))

    def running_apps(self) -> ControlResult:
        return self._perform(0, "running_apps", {}, run=lambda: system_info.running_apps(self.runner))

    def top_processes(self, by="cpu", limit=5) -> ControlResult:
        return self._perform(0, "top_processes", {"by": by, "limit": limit},
                             run=lambda: system_info.top_processes(self.runner, by=by, limit=limit))

    def file_metadata(self, path: str) -> ControlResult:
        return self._files("file_metadata", 0, "metadata", {"path": path})

    # -- tier 1 -------------------------------------------------------------------

    def _tier1(self, name: str, args: dict, call: Callable[[DesktopController], ControlResult]) -> ControlResult:
        return self._perform(1, name, args, run=lambda: call(self.controller))

    def open_app(self, name: str) -> ControlResult:
        return self._tier1("open_app", {"name": name}, lambda c: c.open_app(name))

    def focus_app(self, app: str, window: str | None = None) -> ControlResult:
        return self._tier1("focus_app", {"app": app}, lambda c: c.focus_window(app, window or None))

    def minimise_app(self, app: str, window: str) -> ControlResult:
        return self._tier1("minimise_app", {"app": app, "window": window}, lambda c: c.minimise_window(app, window))

    def volume_get(self) -> ControlResult:
        return self._tier1("volume_get", {}, lambda c: c.volume_get())

    def volume_set(self, level) -> ControlResult:
        return self._tier1("volume_set", {"level": level}, lambda c: c.volume_set(level))

    def volume_step(self, delta) -> ControlResult:
        return self._tier1("volume_step", {"delta": delta}, lambda c: c.volume_step(delta))

    def mute_set(self, muted) -> ControlResult:
        return self._tier1("mute_set", {"muted": muted}, lambda c: c.mute_set(muted))

    def brightness_get(self) -> ControlResult:
        return self._tier1("brightness_get", {}, lambda c: c.brightness_get())

    def brightness_set(self, level) -> ControlResult:
        return self._tier1("brightness_set", {"level": level}, lambda c: c.brightness_set(level))

    def dark_mode_get(self) -> ControlResult:
        return self._perform(1, "dark_mode_get", {}, run=lambda: system_info.dark_mode_get(self.runner))

    def dark_mode_set(self, on) -> ControlResult:
        def run() -> ControlResult:
            res = system_info.dark_mode_set(self.runner, on)
            before = (res.data or {}).get("before")
            if res.ok and isinstance(before, bool) and before != (res.data or {}).get("after"):
                self.controller.push_undo(UndoEntry(
                    "dark_mode_set", f"set dark mode back to {'on' if before else 'off'}",
                    lambda: system_info.dark_mode_set(self.runner, before)))
                res.reversible, res.undo_note = True, "Undo puts the old dark mode setting back."
            return res

        return self._perform(1, "dark_mode_set", {"on": on}, run=run)

    def focus_status(self) -> ControlResult:
        return self._perform(1, "focus_status", {}, run=lambda: system_info.focus_status(self.home))

    def lock_screen(self) -> ControlResult:
        def build() -> Prep:
            return Prep("Put the display to sleep. If your Mac asks for the password when it wakes, this locks it. "
                        "Anything not saved stays open.", "lock_screen", lambda: system_info.lock_screen(self.runner))

        return self._perform(1, "lock_screen", {}, build=build)

    def undo_last(self) -> ControlResult:
        """Reverse the last reversible action. An undo that itself changes files asks first, like the Undo button."""
        controller = self.controller
        entry = controller.peek_undo()
        if entry is None:
            return ControlResult("undo_last", False, False, "nothing to undo")
        if authorize(Action(1, "undo_last"), self.cfg, home=self.home).verdict == DENY:
            return self._denied(1, "undo_last", entry.description, _OFF[1])
        confirmed = None
        if entry.needs_confirm and not entry.irreversible:
            ok, why = self._ask(2, "undo_last", f"Undo: {entry.description}")
            if not ok:
                return self._cancelled(1, "undo_last", entry.description, why)
            confirmed = True
        res = controller.undo_last(confirmed=confirmed, entry=entry)
        self._record("result", 1, "undo_last", entry.description, res.outcome, res.detail)
        return res

    # -- tier 2 -------------------------------------------------------------------

    def _files(self, name: str, tier: int, op: str, args: dict) -> ControlResult:
        roots = self._roots()
        limits, home = self.cfg.limits, self.home

        def build() -> Prep:
            plan = file_ops.plan(op, roots, limits, home, **args)

            def run() -> ControlResult:
                runner = self.runner if plan.mutating else None
                outcome = file_ops.execute(plan, roots, limits, home, runner=runner)
                res = ControlResult(name, outcome.ok, outcome.verified, outcome.detail, list(outcome.evidence),
                                    confirmed=plan.mutating, data=dict(outcome.data))
                if outcome.undo is not None:
                    self._push_undo(name, outcome)
                    res.reversible, res.undo_note = True, f"Undo will {outcome.undo_desc}."
                elif plan.mutating and outcome.ok:
                    res.reversible, res.undo_note = False, "I could not arm an Undo for this one."
                return res

            return Prep(plan.text, plan.summary, run)

        return self._perform(tier, name, args, build=build)

    def fs_list(self, path: str) -> ControlResult:
        return self._files("fs_list", 2, "list", {"path": path})

    def fs_read(self, path: str) -> ControlResult:
        return self._files("fs_read", 2, "read", {"path": path})

    def fs_metadata(self, path: str) -> ControlResult:
        return self._files("fs_metadata", 2, "metadata", {"path": path})

    def fs_copy(self, src: str, dst: str) -> ControlResult:
        return self._files("fs_copy", 2, "copy", {"src": src, "dst": dst})

    def fs_move(self, src: str, dst: str) -> ControlResult:
        return self._files("fs_move", 2, "move", {"src": src, "dst": dst})

    def fs_rename(self, src: str, new_name: str) -> ControlResult:
        return self._files("fs_rename", 2, "rename", {"src": src, "new_name": new_name})

    def fs_mkdir(self, path: str) -> ControlResult:
        return self._files("fs_mkdir", 2, "mkdir", {"path": path})

    def fs_zip(self, src: str, dst: str) -> ControlResult:
        return self._files("fs_zip", 2, "zip", {"src": src, "dst": dst})

    def fs_unzip(self, src: str, dst: str) -> ControlResult:
        return self._files("fs_unzip", 2, "unzip", {"src": src, "dst": dst})

    def fs_trash(self, path: str) -> ControlResult:
        return self._files("fs_trash", 2, "trash", {"path": path})

    # -- tier 3 / 4 ---------------------------------------------------------------

    def _cwd(self, wanted: str = "") -> str:
        chosen = os.path.expanduser(wanted or self.cfg.shell_cwd)
        if not os.path.isdir(chosen) and (wanted or self.cfg.shell_cwd) == DEFAULT_CWD:
            os.makedirs(chosen, mode=0o700, exist_ok=True)
        return shell_policy.resolve_cwd(chosen, default=chosen)

    def _run_exec(self, name: str, argv: list[str], *, cwd: str, timeout: float, cap: int, verified_if_ok: bool) -> ControlResult:
        spec = ExecSpec(argv=argv, cwd=cwd, env=shell_policy.minimal_env(self.home), timeout_s=timeout, max_output=cap)
        result = self.exec_runner(spec, cancelled=self.lock.cancelled)
        out, cut = shell_policy.clean_output(result.stdout or "", cap)
        err, _ = shell_policy.clean_output(result.stderr or "", min(cap, 2000))
        shown = shell_policy.show_argv(argv)
        data = {"output": out, "stderr": err, "exit": result.returncode, "truncated": bool(cut or result.truncated), "argv": shown}
        if result.ok:
            res = ControlResult(name, True, verified_if_ok, f"ran {shown} (exit 0)" + (", output cut" if data["truncated"] else ""),
                                [f"exit {result.returncode}"], confirmed=True, data=data)
            if not verified_if_ok:
                res.undo_note = "Cannot be undone: I cannot see what the command changed."
                res.reversible = False
            return res
        why = result.error or f"exit {result.returncode}"
        return ControlResult(name, False, False, f"{shown} failed: {why}", confirmed=True, data=data)

    def _plan_shell(self, command: str, cwd: str) -> tuple[list[str], str]:
        return shell_policy.plan_shell(command, allow_network=self.cfg.allow_network_commands, home=self.home,
                                       allowed_programs=self.cfg.shell_allowed_programs, extra_paths=self.cfg.program_paths, cwd=cwd)

    def shell_run(self, command: str) -> ControlResult:
        def build() -> Prep:
            cwd = self._cwd()
            argv, _ = self._plan_shell(command, cwd)
            program = self.resolve(argv[0])
            full = [program] + argv[1:]
            shown = shell_policy.show_argv(full)  # the RESOLVED program: what the person says yes to is what runs

            def run() -> ControlResult:
                again, _ = self._plan_shell(command, cwd)
                if again != argv:
                    raise PolicyError("the command changed after it was shown; nothing was run")
                return self._run_exec("shell_run", full, cwd=cwd, timeout=self.cfg.cmd_timeout_s,
                                      cap=self.cfg.cmd_output_bytes, verified_if_ok=False)

            return Prep(f"{shown}\n\nfolder: {cwd}\ntime limit: {self.cfg.cmd_timeout_s:g}s. Undo: none.", f"shell: {shown}", run)

        return self._perform(4, "shell_run", {"command": command}, build=build)

    def template_list(self) -> ControlResult:
        def run() -> ControlResult:
            rows = [{"name": t.name, "read_only": t.read_only, "params": sorted(t.params), "description": t.description}
                    for t in self.cfg.templates.values()]
            return ControlResult("template_list", True, True, f"{len(rows)} command template(s): " + ", ".join(r["name"] for r in rows),
                                 data={"templates": rows})

        return self._perform(3, "template_list", {}, run=run)

    def run_template(self, name: str, params: dict | None = None) -> ControlResult:
        template = self.cfg.templates.get(str(name))
        roots = self._roots()

        def confine(value: str) -> str:
            return file_ops.resolve_confined(value, roots, home=self.home)

        def build() -> Prep:
            assert template is not None
            argv = shell_policy.bind(template, params, confine=confine)
            program = self.resolve(argv[0])
            cwd = self._cwd(template.cwd)
            full = [program] + argv[1:]
            shown = shell_policy.show_argv(full)

            def run() -> ControlResult:
                if shell_policy.bind(template, params, confine=confine) != argv:
                    raise PolicyError("the command changed after it was shown; nothing was run")
                return self._run_exec("run_template", full, cwd=cwd, timeout=template.timeout_s,
                                      cap=min(template.max_output, self.cfg.cmd_output_bytes * 4),
                                      verified_if_ok=template.read_only)

            return Prep(f"{template.name}: {shown}\n\nfolder: {cwd}\ntime limit: {template.timeout_s:g}s",
                        f"template {template.name}: {shown}", run)

        return self._perform(3, "run_template", {"template": str(name), "params": params if isinstance(params, dict) else {}}, build=build)

    def shortcut_list(self) -> ControlResult:
        def run() -> ControlResult:
            result = self.exec_runner(ExecSpec(argv=[self.resolve("shortcuts"), "list"], cwd=self._cwd(),
                                               env=shell_policy.minimal_env(self.home), timeout_s=15.0, max_output=20_000),
                                      cancelled=self.lock.cancelled)
            if not result.ok:
                return ControlResult("shortcut_list", False, False, "could not list Shortcuts: " + (result.error or f"exit {result.returncode}"))
            installed = {line.strip() for line in (result.stdout or "").splitlines()}
            names = [n for n in self.cfg.shortcuts if n in installed]
            return ControlResult("shortcut_list", True, True, f"{len(names)} allowed Shortcut(s) found: " + ", ".join(names), data={"shortcuts": names})

        return self._perform(3, "shortcut_list", {}, run=run)

    def shortcut_run(self, name: str) -> ControlResult:
        def build() -> Prep:
            # the exact (NFC) name authorize() matched is the one that runs, not the raw text the model sent
            matched = unicodedata.normalize("NFC", name) if isinstance(name, str) else ""
            if matched not in self.cfg.shortcuts:
                raise PolicyError("that Shortcut is not on your allowed list (Settings > System access).")
            program = self.resolve("shortcuts")
            full = [program, "run", matched]
            cwd = self._cwd()

            def run() -> ControlResult:
                return self._run_exec("shortcut_run", full, cwd=cwd, timeout=self.cfg.cmd_timeout_s,
                                      cap=self.cfg.cmd_output_bytes, verified_if_ok=False)

            return Prep(f"{shell_policy.show_argv(full)}\n\nRun the Shortcut: {matched}\nIt can do anything it was built to do. Undo: none.",
                        f"shortcut {matched}", run)

        return self._perform(3, "shortcut_run", {"name": name}, build=build)


# ---------------------------------------------------------------------------
# shared instance + tools (registered through tools.register_plugin_tools)
# ---------------------------------------------------------------------------

_SHARED: SystemAccess | None = None
_SHARED_LOCK = threading.Lock()


def get_shared(app_cfg: dict | None = None) -> SystemAccess:
    """The process-wide instance the voice tools, the UI panel and the CLI share (so one confirm handler, one undo stack)."""
    global _SHARED
    with _SHARED_LOCK:
        if _SHARED is None:
            cfg = SystemAccessConfig.from_raw(app_cfg) if app_cfg is not None else load_config()
            _SHARED = SystemAccess(cfg)
        elif app_cfg is not None:
            _SHARED.reload(SystemAccessConfig.from_raw(app_cfg))
        return _SHARED


def reset_shared() -> None:
    global _SHARED
    with _SHARED_LOCK:
        _SHARED = None


#: results that carry names or text written by someone else (file names, process names, command output)
DATA_ACTIONS = frozenset({"fs_list", "fs_read", "fs_metadata", "file_metadata", "running_apps", "top_processes",
                          "shortcut_list", "shell_run", "run_template", "shortcut_run",
                          "system_info", "focus_status"})  # Wi-Fi names and Focus names are written by someone else


def format_for_model(res: ControlResult) -> str:
    """Plain text for the tool loop: outcome first. Anything that carries names or text from outside (file
    names and text, process names, command output) is wrapped as untrusted data."""
    from .untrusted import mark_untrusted, scan_for_injection

    body = _format_body(res)
    carries_text = any(isinstance((res.data or {}).get(key), str) and (res.data or {}).get(key) for key in UNTRUSTED_FIELDS)
    if res.action in DATA_ACTIONS or carries_text:  # ok or failed: a failing command's output is still someone else's text
        return mark_untrusted(body, scan_for_injection(body))
    return body


def _format_body(res: ControlResult) -> str:
    parts = [res.plain]
    data = res.data or {}
    for key in UNTRUSTED_FIELDS:
        value = data.get(key)
        if isinstance(value, str) and value:
            parts.append(value)
    if res.undo_note:
        parts.append(res.undo_note)
    rest = {k: v for k, v in data.items() if k not in UNTRUSTED_FIELDS and k not in ("stderr", "argv")}
    if rest and res.ok:
        text = json.dumps(rest, ensure_ascii=False, default=str)
        parts.append(text if len(text) <= 1800 else text[:1800] + "...[cut]")
    return "\n".join(parts)


def _spec(name: str, description: str, props: dict, required: list[str], handler: Callable, *, read_only: bool = False):
    from .tool_spec import ToolSpec

    return ToolSpec(name=name, description=description, handler=handler, read_only=read_only,
                    parameters={"type": "object", "properties": props, "required": required})


_S = {"type": "string"}


def register_tools(registry, app_cfg=None) -> None:
    """Plugin provider (``jarvis.system_access:register_tools``): tier 0/1 tools always; tier 2/3/4 only when that tier is on."""
    acc = get_shared(app_cfg if isinstance(app_cfg, dict) else None)
    cfg = acc.cfg

    def out(fn):
        return lambda **kw: format_for_model(fn(**kw))

    add = registry.register
    ro = True
    add(_spec("system_info", "Read-only facts about this Mac: OS, uptime, CPU, memory, disk, battery, network and Wi-Fi name.",
              {}, [], out(lambda: acc.system_info()), read_only=ro))
    add(_spec("system_apps", "List the apps that are open (not helper processes).", {}, [], out(lambda: acc.running_apps()), read_only=ro))
    add(_spec("system_top_processes", "Busiest processes by cpu or mem: names and pids only.",
              {"by": {"type": "string", "enum": ["cpu", "mem"]}, "limit": {"type": "integer"}}, [],
              out(lambda by="cpu", limit=5: acc.top_processes(by, limit)), read_only=ro))
    add(_spec("system_open_app", "Open an app by name and bring it to the front. Undo is available.", {"name": _S}, ["name"],
              out(lambda name: acc.open_app(name))))
    add(_spec("system_focus_app", "Bring an app (optionally one window) to the front.", {"app": _S, "window": _S}, ["app"],
              out(lambda app, window=None: acc.focus_app(app, window))))
    add(_spec("system_minimise_app", "Minimise one window of an app. Undo is available.", {"app": _S, "window": _S}, ["app", "window"],
              out(lambda app, window: acc.minimise_app(app, window))))
    add(_spec("system_volume_set", "Set output volume 0-100. Undo is available.", {"level": {"type": "integer"}}, ["level"],
              out(lambda level: acc.volume_set(level))))
    add(_spec("system_volume_change", "Change volume by a number of points (negative = quieter). Undo is available.",
              {"delta": {"type": "integer"}}, ["delta"], out(lambda delta: acc.volume_step(delta))))
    add(_spec("system_mute", "Mute or unmute the Mac. Undo is available.", {"muted": {"type": "boolean"}}, ["muted"],
              out(lambda muted: acc.mute_set(muted))))
    add(_spec("system_brightness_set", "Set screen brightness 0-100. Undo is available.", {"level": {"type": "number"}}, ["level"],
              out(lambda level: acc.brightness_set(level))))
    add(_spec("system_dark_mode", "Dark mode: mode is on, off, toggle or status. Undo is available.",
              {"mode": {"type": "string", "enum": ["on", "off", "toggle", "status"]}}, ["mode"],
              out(lambda mode: acc.dark_mode_get() if mode == "status" else acc.dark_mode_set({"on": True, "off": False, "toggle": None}.get(mode, "bad")))))
    add(_spec("system_focus_status", "Is a Focus / Do Not Disturb mode on? (read-only)", {}, [], out(lambda: acc.focus_status()), read_only=ro))
    add(_spec("system_lock_screen", "Put the display to sleep (locks the Mac if it asks for the password). Needs the person's yes on screen.",
              {}, [], out(lambda: acc.lock_screen())))
    add(_spec("system_undo", "Undo the last reversible system action. May need the person's yes on screen.", {}, [],
              out(lambda: acc.undo_last())))
    if cfg.read and cfg.roots():  # tier 0: file facts need only an approved folder, not the files switch
        add(_spec("fs_metadata", "Size, kind and dates of a file or folder inside an approved folder.", {"path": _S}, ["path"],
                  out(lambda path: acc.file_metadata(path))))
    if cfg.files_enabled:
        add(_spec("fs_list", "List a folder inside an approved folder.", {"path": _S}, ["path"], out(lambda path: acc.fs_list(path))))
        add(_spec("fs_read", "Read a text file inside an approved folder (untrusted data).", {"path": _S}, ["path"], out(lambda path: acc.fs_read(path))))
        for name, doc, props, req in (
            ("fs_copy", "Copy a file or folder (never overwrites). Needs the person's yes.", {"src": _S, "dst": _S}, ["src", "dst"]),
            ("fs_move", "Move a file or folder (never overwrites). Needs the person's yes.", {"src": _S, "dst": _S}, ["src", "dst"]),
            ("fs_rename", "Rename a file or folder. Needs the person's yes.", {"src": _S, "new_name": _S}, ["src", "new_name"]),
            ("fs_mkdir", "Make a new folder. Needs the person's yes.", {"path": _S}, ["path"]),
            ("fs_zip", "Zip a file or folder into a new .zip. Needs the person's yes.", {"src": _S, "dst": _S}, ["src", "dst"]),
            ("fs_unzip", "Unzip into a new folder. Needs the person's yes.", {"src": _S, "dst": _S}, ["src", "dst"]),
            ("fs_trash", "Move to the Trash (never deletes). Needs the person's yes.", {"path": _S}, ["path"]),
        ):
            method = getattr(acc, name)
            add(_spec(name, doc, props, req, (lambda m: (lambda **kw: format_for_model(m(**kw))))(method)))
    if cfg.commands:
        add(_spec("shortcut_list", "List the allowed macOS Shortcuts that exist.", {}, [], out(lambda: acc.shortcut_list())))
        add(_spec("shortcut_run", "Run an allowed macOS Shortcut. Needs the person's yes.", {"name": _S}, ["name"],
                  out(lambda name: acc.shortcut_run(name))))
        add(_spec("command_templates", "List the command templates the person set up.", {}, [], out(lambda: acc.template_list())))
        add(_spec("command_run", "Run a command template with typed parameters. Needs the person's yes unless marked read-only.",
                  {"name": _S, "params": {"type": "object"}}, ["name"], out(lambda name, params=None: acc.run_template(name, params))))
    if cfg.allow_arbitrary_shell:
        add(_spec("shell_run", "Run ONE command line (no pipes, no sudo). Needs the person's yes with the exact text shown.",
                  {"command": _S}, ["command"], out(lambda command: acc.shell_run(command))))
