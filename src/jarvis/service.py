"""Login-time service for the scheduler: a launchd LaunchAgent plist, generated and previewed, never self-installed.

Row 2399 (lane K3). Without this, scheduled jobs only run while someone keeps ``jarvis schedule daemon`` open in
a terminal. A LaunchAgent starts it when the person logs in and restarts it if it stops.

Safety rules (they are tested):

* ``build_plan`` and ``render_plist`` only compute text. They touch nothing.
* ``install`` and ``uninstall`` refuse unless ``approve=True`` (the CLI flag is ``--yes-i-approve``), and they
  report the exact path and change BEFORE acting. The launchctl calls go through an injected runner, so tests
  use a fake and never reach the real one.
* The plist holds no secret. ``EnvironmentVariables`` carries only PATH, HOME and PYTHONUNBUFFERED. A job that
  needs a key reads it by NAME the same way the app does; ``secret_env_names`` lists those names for the preview.
"""

from __future__ import annotations

import math
import os
import plistlib
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

LABEL = "com.jarvis.scheduler"
DEFAULT_INTERVAL_S = 30
MIN_INTERVAL_S = 1.0  # a tighter loop than once a second only burns CPU; the daemon enforces the same floor
MAX_INTERVAL_S = 3600.0  # a tick less than once an hour is a mistake, not a schedule (catch-up handles lateness)
LOG_DIR = "~/.jarvis/logs"
PATH_VALUE = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"

#: ``runner(args) -> (returncode, text)``: the only place launchctl is ever called.
Runner = Callable[[list[str]], tuple[int, str]]


class ServiceError(RuntimeError):
    """The service cannot be built or changed (missing file, not approved)."""


def sane_interval(value) -> float:
    """The tick interval that may go into a plist: a finite number of seconds, 1 to 3600.

    ``--interval inf`` or ``--interval 1e12`` would otherwise reach the daemon (which would sleep forever or
    crash on ``time.sleep(inf)`` every 30 s under launchd's KeepAlive); a value that is not a number at all
    falls back to the default rather than writing ``nan`` into a plist.
    """
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return float(DEFAULT_INTERVAL_S)
    if not math.isfinite(seconds):
        return float(DEFAULT_INTERVAL_S)
    return min(MAX_INTERVAL_S, max(MIN_INTERVAL_S, seconds))


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_runner(args: list[str]) -> tuple[int, str]:
    """Run ``launchctl`` for real (list args, no shell, short timeout)."""
    try:
        proc = subprocess.run(["launchctl", *args], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, f"launchctl unavailable ({type(exc).__name__})"
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def secret_env_names(raw: dict | None) -> list[str]:
    """Names (never values) of environment variables the config reads secrets from (``*_env`` keys)."""
    names: set[str] = set()

    def walk(node) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(key, str) and key.endswith("_env") and isinstance(value, str) and value:
                    names.add(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(raw or {})
    return sorted(names)


@dataclass(frozen=True)
class ServicePlan:
    label: str
    plist_path: Path
    plist_text: str
    program_arguments: tuple[str, ...]
    out_log: Path
    err_log: Path
    uid: int
    secret_names: tuple[str, ...] = ()
    change: tuple[str, ...] = field(default_factory=tuple)

    @property
    def domain(self) -> str:
        return f"gui/{self.uid}"

    @property
    def target(self) -> str:
        return f"gui/{self.uid}/{self.label}"

    @property
    def install_commands(self) -> list[str]:
        q = shlex.quote  # preview only (the real calls pass an argv list); paths with spaces must read right
        return [
            f"mkdir -p {q(str(self.out_log.parent))}",
            f"launchctl bootstrap {q(self.domain)} {q(str(self.plist_path))}",
            f"launchctl kickstart -k {q(self.target)}",
        ]

    @property
    def uninstall_commands(self) -> list[str]:
        q = shlex.quote
        return [f"launchctl bootout {q(self.target)}", f"rm {q(str(self.plist_path))}"]

    @property
    def status_command(self) -> str:
        return f"launchctl print {shlex.quote(self.target)}"


def build_plan(
    *,
    home: Path | None = None,
    root: Path | None = None,
    python: Path | None = None,
    config: str | Path | None = None,
    interval: float = DEFAULT_INTERVAL_S,
    raw: dict | None = None,
    uid: int | None = None,
) -> ServicePlan:
    """Work out the plist and what installing it changes. Pure: nothing is written or run."""
    home = Path(home) if home is not None else Path.home()
    root = Path(root) if root is not None else project_root()
    if python is None:
        venv = root / ".venv" / "bin" / "python"
        python = venv if venv.exists() else Path(sys.executable)
    config_path = Path(config) if config else root / "config" / "jarvis.yaml"
    if not config_path.is_absolute():
        config_path = root / config_path
    log_dir = Path(LOG_DIR.replace("~", str(home), 1))
    out_log, err_log = log_dir / "scheduler.out.log", log_dir / "scheduler.err.log"
    args = (
        str(python), "-m", "jarvis", "schedule", "daemon", "--config", str(config_path),
        "--interval", f"{sane_interval(interval):g}",
    )
    plist = {
        "Label": LABEL,
        "ProgramArguments": list(args),
        "WorkingDirectory": str(root),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 30,  # never a tight crash loop
        "ProcessType": "Background",
        "StandardOutPath": str(out_log),
        "StandardErrorPath": str(err_log),
        "EnvironmentVariables": {"PATH": PATH_VALUE, "HOME": str(home), "PYTHONUNBUFFERED": "1"},
    }
    text = plistlib.dumps(plist, sort_keys=False).decode("utf-8")
    plist_path = home / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    uid = os.getuid() if uid is None else uid
    change = (
        f"create the file {plist_path}",
        f"create the log folder {log_dir}",
        f"start the scheduler at every login: {' '.join(args)}",
        "restart it automatically if it stops",
    )
    return ServicePlan(LABEL, plist_path, text, args, out_log, err_log, uid, tuple(secret_env_names(raw)), change)


def preview_text(plan: ServicePlan) -> str:
    """What `jarvis service preview` prints: the plist and the exact commands. Nothing is changed."""
    lines = [
        f"Service label : {plan.label}",
        f"Plist file    : {plan.plist_path}",
        f"Logs          : {plan.out_log}  and  {plan.err_log}",
        "",
        "----- plist (no secrets inside) -----",
        plan.plist_text.rstrip(),
        "----- end plist -----",
        "",
        "Installing would run exactly:",
        *[f"  {cmd}" for cmd in plan.install_commands],
        "Removing would run exactly:",
        *[f"  {cmd}" for cmd in plan.uninstall_commands],
        "Check with:",
        f"  {plan.status_command}",
        "",
    ]
    if plan.secret_names:
        lines.append(
            "Secrets: none are written in the plist. Jobs read these by name when they run: "
            + ", ".join(plan.secret_names)
        )
    else:
        lines.append("Secrets: none are written in the plist, and the config names no secret variables.")
    lines.append("This preview changed nothing. To install: jarvis service install --yes-i-approve")
    return "\n".join(lines)


def _check_runnable(plan: ServicePlan) -> None:
    python = Path(plan.program_arguments[0])
    config = Path(plan.program_arguments[plan.program_arguments.index("--config") + 1])
    if not python.exists():
        raise ServiceError(f"python not found at {python}; nothing installed")
    if not config.exists():
        raise ServiceError(f"config not found at {config}; nothing installed")


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".jarvis-svc-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass  # best-effort cleanup; the original error is re-raised
        raise


def install(plan: ServicePlan, runner: Runner, *, approve: bool, say: Callable[[str], None] = print) -> list[str]:
    """Write the plist and load it. Refuses unless ``approve``; says what it will do first. Returns the log."""
    say(f"This will change your Mac: {'; '.join(plan.change)}.")
    say(f"Path: {plan.plist_path}")
    if not approve:
        raise ServiceError("not approved: nothing changed. Run again with --yes-i-approve to install.")
    _check_runnable(plan)
    log: list[str] = []
    plan.out_log.parent.mkdir(parents=True, exist_ok=True)
    if plan.plist_path.exists():  # replacing an older copy: unload it first (failure is fine, it may not be loaded)
        runner(["bootout", plan.target])
    _write_atomic(plan.plist_path, plan.plist_text)
    log.append(f"wrote {plan.plist_path}")
    code, out = runner(["bootstrap", plan.domain, str(plan.plist_path)])
    if code != 0:
        raise ServiceError(f"launchctl bootstrap failed ({code}): {out.strip()[:200]}. The file was written; remove it with `jarvis service uninstall --yes-i-approve`.")
    log.append("loaded into launchd")
    runner(["kickstart", "-k", plan.target])
    log.append("started")
    return log


def uninstall(plan: ServicePlan, runner: Runner, *, approve: bool, say: Callable[[str], None] = print) -> list[str]:
    say(f"This will change your Mac: stop the scheduler service and delete the file {plan.plist_path}.")
    if not approve:
        raise ServiceError("not approved: nothing changed. Run again with --yes-i-approve to remove.")
    log: list[str] = []
    code, _ = runner(["bootout", plan.target])
    log.append("stopped" if code == 0 else "was not running")
    if plan.plist_path.exists():
        plan.plist_path.unlink()
        log.append(f"deleted {plan.plist_path}")
    else:
        log.append("no plist file to delete")
    return log


def status(plan: ServicePlan, runner: Runner) -> dict:
    """Read-only: is the file there and is launchd running it."""
    code, out = runner(["print", plan.target])
    return {
        "label": plan.label,
        "plist": str(plan.plist_path),
        "installed": plan.plist_path.exists(),
        "loaded": code == 0,
        "detail": out.strip().splitlines()[0][:120] if code == 0 and out.strip() else "",
        "logs": [str(plan.out_log), str(plan.err_log)],
    }
