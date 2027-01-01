"""Check for, apply and undo a code update from the configured git remote (row 2400, lane K4).

What it will and will not do (all of it tested against a local temp git pair, no network):

* ``check`` is READ-ONLY: ``git fetch`` of ONE configured remote + branch, then compares. The new commit
  subjects are the changelog. Offline = it says so and shows what it knew last time. It never runs by itself
  unless ``update.check_on_launch: true`` (default false) and then it only does this check.
* ``apply`` refuses with tracked local changes, off the configured branch, or with local commits that are not on
  the remote. Otherwise (row 2417): one fetch, the exact commit list is shown, then ``git merge --ff-only <that
  full sha>`` (no second fetch, no merge commit; refused when the target is not a descendant of HEAD or HEAD moved
  since the plan), the project's own dependency sync ONLY when ``pyproject.toml`` or ``uv.lock`` changed, then a
  quick self-test run with a minimal environment (PATH, HOME, LANG; never your keys) (``jarvis doctor --json``
  must run and print JSON). If any step fails it goes back to the commit it started from and re-syncs the
  dependencies if they differ. The previous commit is kept in ``~/.jarvis/update-state.json`` (mode 0600) so
  ``rollback`` works later too; it must look like a commit id before it is ever used.
* Nothing is pushed, no other remote is touched, no history is rewritten except going back to the commit
  recorded before the update.

The installed app runs a copy of the repo (``Install AI-OS.command``): after an update of the checkout, run the
installer with ``--refresh`` to move it into the copy. ``plan_apply`` says so when it applies.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import version as _version

DEFAULT_STATE = "~/.jarvis/update-state.json"
# The installer's own step, run on the venv the app runs in: locked versions only, nothing removed.
DEFAULT_DEPS_COMMAND = ["bash", "scripts/runtime_deps.sh", sys.executable]
DEPS_FILES = ("pyproject.toml", "uv.lock")
MAX_COMMITS = 50
_SHA = re.compile(r"[0-9a-f]{7,40}")  # fullmatch only; the state file is data, not trusted
_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*")  # fullmatch only: `$` would accept a trailing newline

SelfTest = Callable[[Path], tuple[bool, str]]
DepsRunner = Callable[[list[str], Path], tuple[bool, str]]


@dataclass
class UpdateSettings:
    repo: str = ""
    remote: str = "origin"
    branch: str = "main"
    check_on_launch: bool = False
    deps_command: list[str] = field(default_factory=lambda: list(DEFAULT_DEPS_COMMAND))
    pins: dict = field(default_factory=dict)


def settings(raw: dict | None) -> UpdateSettings:
    from .basics import strict_bool

    sec = (raw or {}).get("update")
    sec = sec if isinstance(sec, dict) else {}
    deps = sec.get("deps_command")
    deps = [str(x) for x in deps] if isinstance(deps, list) and deps else list(DEFAULT_DEPS_COMMAND)
    pins = sec.get("pins") if isinstance(sec.get("pins"), dict) else {}
    return UpdateSettings(
        repo=str(sec.get("repo") or ""), remote=str(sec.get("remote") or "origin"),
        branch=str(sec.get("branch") or "main"), check_on_launch=strict_bool(sec.get("check_on_launch", False)),
        deps_command=deps, pins=dict(pins),
    )


@dataclass
class CheckResult:
    ok: bool = False
    offline: bool = False
    from_cache: bool = False
    behind: int = 0
    ahead: int = 0
    commits: list[dict] = field(default_factory=list)  # newest first: {"sha", "subject"}
    current: str = ""
    latest: str = ""
    latest_full: str = ""
    head_full: str = ""
    checked_at: str = ""
    message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ApplyPlan:
    ok: bool = False
    refusal: str = ""
    steps: list[str] = field(default_factory=list)
    commits: list[dict] = field(default_factory=list)
    deps_change: bool = False
    behind: int = 0
    target: str = ""  # full sha that apply will fast-forward to (what the person is shown)
    base: str = ""  # full sha of HEAD when the plan was made


@dataclass
class ApplyResult:
    status: str = ""  # updated | up_to_date | refused | rolled_back | failed
    message: str = ""
    previous: str = ""
    current: str = ""
    deps_synced: bool = False

    @property
    def ok(self) -> bool:
        return self.status in ("updated", "up_to_date")


# -- state -----------------------------------------------------------------------------------------

def _state_path(state_path) -> Path:
    return Path(state_path).expanduser() if state_path else Path(DEFAULT_STATE).expanduser()


def load_state(state_path=None) -> dict:
    try:
        data = json.loads(_state_path(state_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_state(update: dict, state_path=None) -> None:
    path = _state_path(state_path)
    data = {**load_state(path), **update}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".update-state.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass  # best-effort cleanup; the original error is re-raised
        raise


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# -- git helpers -----------------------------------------------------------------------------------

def resolve_repo(cfg: UpdateSettings | None = None, root: Path | None = None) -> Path | None:
    """The checkout to update: ``update.repo`` if set, else the folder this code runs from if it is a checkout."""
    cfg = cfg or UpdateSettings()
    if cfg.repo:
        path = Path(cfg.repo).expanduser()
        return path if _version.is_checkout(path) else None
    root = Path(root) if root is not None else _version.package_root()
    return root if _version.is_checkout(root) else None


def _git(repo: Path, *args: str, timeout: float = 60.0) -> tuple[int, str]:
    return _version.run_git(repo, *args, timeout=timeout)


def _valid_refs(remote: str, branch: str) -> str:
    if not _REF.fullmatch(remote or "") or not _REF.fullmatch(branch or "") or ".." in remote + branch:
        return "The remote or branch name in the update settings is not valid."
    return ""


def _changed_files(repo: Path, old: str, new: str) -> list[str]:
    _, out = _git(repo, "diff", "--name-only", f"{old}..{new}")
    return [ln for ln in out.splitlines() if ln]


# -- check -----------------------------------------------------------------------------------------

def _remote_ref(remote: str, branch: str) -> str:
    return f"refs/remotes/{remote}/{branch}"


def check(repo, *, remote: str = "origin", branch: str = "main", state_path=None) -> CheckResult:
    """Read-only: fetch the configured remote and say what is new. Never changes your files."""
    repo = Path(repo)
    res = CheckResult(checked_at=_now())
    if not _version.is_checkout(repo):
        res.message = "This copy of Jarvis is not a git checkout, so it cannot check for updates by itself."
        return res
    bad = _valid_refs(remote, branch)
    if bad:
        res.message = bad
        return res
    _, res.current = _git(repo, "rev-parse", "--short=9", "HEAD")
    code, _ = _git(repo, "fetch", "--quiet", remote, f"+refs/heads/{branch}:{_remote_ref(remote, branch)}",
                   timeout=45.0)
    if code != 0:
        res.offline = True
        last = load_state(state_path)
        res.from_cache = bool(last.get("last_checked"))
        if res.from_cache:
            res.behind = int(last.get("behind") or 0)
            res.commits = list(last.get("commits") or [])[:MAX_COMMITS]
            res.checked_at = str(last.get("last_checked"))
        res.message = ("Could not reach the update server (you may be offline). "
                       + (f"Showing what I knew on {res.checked_at}." if res.from_cache else "Nothing is known yet."))
        return res
    ref = f"{remote}/{branch}"
    code, counts = _git(repo, "rev-list", "--left-right", "--count", f"HEAD...{ref}")
    try:
        ahead, behind = (int(x) for x in counts.split())
    except ValueError:
        res.message = "Could not compare with the update server."
        return res
    _, log = _git(repo, "log", f"--max-count={MAX_COMMITS}", "--format=%h%x09%s", f"HEAD..{ref}")
    res.commits = [{"sha": sha, "subject": subject} for sha, _, subject in (ln.partition("\t") for ln in log.splitlines())]
    _, res.latest = _git(repo, "rev-parse", "--short=9", ref)
    _, res.latest_full = _git(repo, "rev-parse", ref)
    _, res.head_full = _git(repo, "rev-parse", "HEAD")
    res.ahead, res.behind, res.ok = ahead, behind, True
    res.message = (f"{behind} new change{'s' if behind != 1 else ''} available." if behind
                   else "You are up to date.")
    try:
        save_state({"last_checked": res.checked_at, "behind": behind, "commits": res.commits, "latest": res.latest,
                    "remote": remote, "branch": branch}, state_path)
    except OSError:
        pass  # the state file is only a record; the result still stands
    return res


# -- apply -----------------------------------------------------------------------------------------

def _refusal(repo: Path, branch: str) -> str:
    _, current = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    if current != branch:
        return f"You are on '{current or 'a detached commit'}', not '{branch}'. Switch to {branch} first; I will not change other branches."
    _, status = _git(repo, "status", "--porcelain", "--untracked-files=no")
    if status:
        return "You have local changes in tracked files. Save or undo them first; I will not touch them."
    return ""


def plan_apply(repo, *, remote: str = "origin", branch: str = "main", state_path=None,
               deps_command: list[str] | None = None) -> ApplyPlan:
    """Fetch, then say exactly what ``apply`` would do. Changes nothing."""
    repo = Path(repo)
    plan = ApplyPlan()
    found = check(repo, remote=remote, branch=branch, state_path=state_path)
    if not found.ok:
        plan.refusal = found.message
        return plan
    refusal = _refusal(repo, branch)
    if refusal:
        plan.refusal = refusal
        return plan
    if found.ahead:
        plan.refusal = (f"You have {found.ahead} local commit{'s' if found.ahead != 1 else ''} that are not on {remote}/{branch}. "
                        "I will not merge or rewrite them.")
        return plan
    plan.behind, plan.commits, plan.ok = found.behind, found.commits, True
    plan.target, plan.base = found.latest_full, found.head_full
    if not found.behind:
        plan.steps = ["Nothing to do: you are up to date."]
        return plan
    files = _changed_files(repo, "HEAD", found.latest_full or f"{remote}/{branch}")
    plan.deps_change = any(f in DEPS_FILES for f in files)
    plan.steps = [
        f"Fast-forward {branch} from {found.current} to {found.latest} ({found.behind} change"
        f"{'s' if found.behind != 1 else ''}, no merge commit).",
    ]
    if plan.deps_change:
        plan.steps.append("Update dependencies (pyproject.toml or uv.lock changed): " + " ".join(deps_command or DEFAULT_DEPS_COMMAND))
    plan.steps.append("Run a quick self-test (jarvis doctor --json must run).")
    plan.steps.append(f"If anything fails, go back to {found.current} automatically.")
    if _version.package_root() != repo:
        plan.steps.append("The app runs from a copy: afterwards run Install AI-OS.command --refresh to use the update.")
    return plan


def _self_test_env(repo: Path) -> dict:
    """The freshly fetched code has not been reviewed: it runs with PATH, HOME and LANG only, never your keys."""
    env = {"PATH": os.environ.get("PATH") or "/usr/bin:/bin", "HOME": os.environ.get("HOME") or str(Path.home()),
           "LANG": os.environ.get("LANG") or "en_US.UTF-8", "PYTHONPATH": str(Path(repo) / "src")}
    return env


def default_self_test(repo: Path) -> tuple[bool, str]:
    """The new code must start and ``jarvis doctor --json`` must print its JSON report."""
    env = _self_test_env(repo)
    try:
        proc = subprocess.run([sys.executable, "-m", "jarvis.cli", "doctor", "--json"], cwd=str(repo), env=env,
                              capture_output=True, text=True, timeout=120, check=False)
        data = json.loads(proc.stdout)
        if isinstance(data, dict) and "checks" in data:
            return True, "doctor ran"
        return False, "doctor printed something unexpected"
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return False, f"doctor could not run: {type(exc).__name__}"


def default_deps_runner(command: list[str], cwd: Path) -> tuple[bool, str]:
    try:
        proc = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True, timeout=900, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"{type(exc).__name__}"
    return proc.returncode == 0, (proc.stderr or proc.stdout or "")[-300:].strip()


def _go_back(repo: Path, previous: str, why: str, state_path, *, deps_runner: DepsRunner | None = None,
             deps_command: list[str] | None = None) -> ApplyResult:
    if not _SHA.fullmatch(previous or ""):
        return ApplyResult("failed", f"{why} The saved undo point is not a commit id, so I changed nothing more.", "", "")
    _, before_head = _git(repo, "rev-parse", "HEAD")
    deps_differ = any(f in DEPS_FILES for f in _changed_files(repo, previous, "HEAD"))
    code, _ = _git(repo, "reset", "--hard", previous)
    _, now = _git(repo, "rev-parse", "HEAD")
    if code != 0:
        return ApplyResult("failed", f"{why} I could not go back automatically; run: git reset --hard {previous}", previous, now)
    try:
        save_state({"last_result": "rolled_back", "last_result_at": _now(), "applied": ""}, state_path)
    except OSError:
        pass  # the state file is only a record; the result still stands
    message = f"{why} I went back to {previous[:9]}; nothing is lost."
    if deps_differ:  # the code is old again but the installed packages may still be the new ones
        command = list(deps_command or DEFAULT_DEPS_COMMAND)
        ok, _detail = (deps_runner or default_deps_runner)(command, repo)
        message += (" The dependencies were set back too." if ok
                    else f" I could not set the dependencies back; run: {' '.join(command)}")
    return ApplyResult("rolled_back", message, previous, now)


def apply(repo, *, remote: str = "origin", branch: str = "main", state_path=None, self_test: SelfTest | None = None,
          deps_runner: DepsRunner | None = None, deps_command: list[str] | None = None,
          plan: ApplyPlan | None = None) -> ApplyResult:
    """Apply ``plan`` (the one the person was shown: no second fetch) or, without one, fetch once and apply that."""
    repo = Path(repo)
    plan = plan or plan_apply(repo, remote=remote, branch=branch, state_path=state_path, deps_command=deps_command)
    if not plan.ok:
        return ApplyResult("refused", plan.refusal)
    if not plan.behind:
        return ApplyResult("up_to_date", "You are up to date.")
    target = plan.target
    if not _SHA.fullmatch(target or ""):
        return ApplyResult("refused", "I do not have an exact version to move to, so I did not update.")
    _, previous = _git(repo, "rev-parse", "HEAD")
    if plan.base and plan.base != previous:
        return ApplyResult("refused", "Your code changed after the update was planned. Run the update again.")
    if _git(repo, "merge-base", "--is-ancestor", previous, target)[0] != 0:
        return ApplyResult("refused", "The new version is not a straight continuation of yours, so I did not update.")
    try:
        save_state({"previous": previous, "applied": "", "last_result": "started", "last_result_at": _now()}, state_path)
    except OSError as exc:
        return ApplyResult("refused", f"Could not save the undo point ({type(exc).__name__}), so I did not update.")
    code, out = _git(repo, "merge", "--ff-only", "--quiet", target, timeout=120.0)
    if code != 0:
        return ApplyResult("failed", "The update could not be applied (nothing was changed).", previous, previous)
    _, applied = _git(repo, "rev-parse", "HEAD")
    if applied != target:
        return _go_back(repo, previous, "The update did not land on the version I showed you.", state_path,
                        deps_runner=deps_runner, deps_command=deps_command)
    changed = _changed_files(repo, previous, applied)
    synced = False
    if any(f in DEPS_FILES for f in changed):
        runner = deps_runner or default_deps_runner
        ok, detail = runner(list(deps_command or DEFAULT_DEPS_COMMAND), repo)
        if not ok:
            return _go_back(repo, previous, f"The dependency update failed ({detail[:120]}).", state_path,
                            deps_runner=deps_runner, deps_command=deps_command)
        synced = True
    ok, detail = (self_test or default_self_test)(repo)
    if not ok:
        return _go_back(repo, previous, f"The self-test failed ({detail[:120]}).", state_path,
                        deps_runner=deps_runner, deps_command=deps_command)
    try:
        save_state({"applied": applied, "last_result": "updated", "last_result_at": _now(), "behind": 0, "commits": []},
                   state_path)
    except OSError:
        pass  # the state file is only a record; the result still stands
    msg = f"Updated to {applied[:9]}."
    if synced:
        msg += " Dependencies were updated too."
    msg += " Restart Jarvis to use it."
    if _version.package_root() != repo:
        msg += " Run Install AI-OS.command --refresh to move it into the app."
    return ApplyResult("updated", msg, previous, applied, synced)


def rollback(repo, *, state_path=None, deps_runner: DepsRunner | None = None,
             deps_command: list[str] | None = None) -> ApplyResult:
    """Undo the last applied update, only if nothing has moved since."""
    repo = Path(repo)
    state = load_state(state_path)
    previous, applied = str(state.get("previous") or ""), str(state.get("applied") or "")
    if not previous or not applied:
        return ApplyResult("refused", "There is no update to undo.")
    if not _SHA.fullmatch(previous) or not _SHA.fullmatch(applied):
        return ApplyResult("refused", "The saved undo point is not a valid commit id, so I will not use it.")
    _, head = _git(repo, "rev-parse", "HEAD")
    if head != applied:
        return ApplyResult("refused", "The code has changed since that update, so I will not roll it back by itself.")
    _, status = _git(repo, "status", "--porcelain", "--untracked-files=no")
    if status:
        return ApplyResult("refused", "You have local changes in tracked files. Save or undo them first.")
    result = _go_back(repo, previous, "Rolled back.", state_path, deps_runner=deps_runner, deps_command=deps_command)
    if result.status == "rolled_back":
        result.message = result.message.replace(f"Rolled back. I went back to {previous[:9]}; nothing is lost.",
                                                f"Rolled back to {previous[:9]}.") + " Restart Jarvis to use it."
    return result
