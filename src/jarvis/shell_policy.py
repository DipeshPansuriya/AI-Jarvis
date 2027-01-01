"""Tier 3 / 4 engine for system access (row 2401, lane K5): command templates, typed placeholders,
the arbitrary-shell deny list, and one bounded runner.

Nothing here decides WHETHER something may run (that is ``system_access.authorize``) and nothing asks a
person (that is the UI/CLI confirm handler). This module only answers: is this exact command safe in
shape, and if it runs, run it with a timeout, an output cap, a minimal env and a kill switch.

House rules (see docs/SYSTEM-ACCESS.md):

* argv only. No shell, no ``sh -c``. A pipe, redirect, ``;``, ``&&``, backtick or ``$(`` is refused with a
  plain reason, because with no shell it could only mean something other than what the person typed.
* a placeholder is a WHOLE argv element, typed (int range, choice, word, path in an approved folder, short
  text). A value that starts with ``-`` is refused for every type that is not an int/choice, so a value can
  never become an option. ``path`` values go through the caller's confiner and must come back absolute.
* tier 4 is an ALLOWLIST of programs (``system_access.shell_allowed_programs``; default: read-mostly tools such
  as ls, cat, grep, find without -exec/-delete, ps without env, git status/log/diff). A program that is not on the
  list never runs; mutating tools go through Tier 3 command templates. Several programs also have an argument
  check (find, sort, ps, top, git, defaults, networksetup, curl ...).
* never sudo/su/doas, never a shell, an exec wrapper (env, arch, taskpolicy, script, xargs, nohup, ...) or an
  interpreter (python, perl, ruby, node, osascript, awk with system ...), even if the config lists it. The hard deny
  list (rm -rf of home/root or a system folder, dd to a device, mkfs, chmod -R 777 /, fork bomb, curl|sh, diskutil
  erase...) holds even after a yes. Danger targets are resolved with realpath against the real working folder.
* a program given by path must live in a system folder (/bin /usr/bin /usr/sbin /sbin /usr/local/bin
  /opt/homebrew/bin) unless its exact path is in ``system_access.program_paths``.
* output is untrusted data: ANSI/control characters removed, secrets scrubbed (text_redact), size capped; a
  command that floods is stopped, not waited for.
* the child runs in its own session, with a minimal env (PATH, HOME, LANG, TMPDIR: no inherited secrets),
  and is registered with the kill switch (``desktop_control.track_command``) so Esc-Esc ends it.
"""

from __future__ import annotations

import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

DEVNULL = subprocess.DEVNULL
SAFE_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"
MAX_SHELL_CHARS = 2000
DEFAULT_TIMEOUT_S = 30.0
MAX_TIMEOUT_S = 300.0
DEFAULT_MAX_OUTPUT = 20_000
MAX_OUTPUT_CAP = 200_000
TEMPLATE_NAME = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
PLACEHOLDER = re.compile(r"^\{([a-z][a-z0-9_]{0,30})\}$")
WORD = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
INT_TEXT = re.compile(r"^-?[0-9]{1,12}$")
PARAM_TYPES = ("int", "choice", "word", "path", "text")
DEFAULT_TEXT_LEN = 200

#: never run, as a template program or as arbitrary shell: privilege, shells, exec wrappers, keychain, power.
FORBIDDEN_PROGRAMS = frozenset({
    "sudo", "su", "doas", "pkexec",
    "sh", "bash", "zsh", "dash", "ksh", "csh", "tcsh", "fish",
    "env", "xargs", "eval", "exec", "nohup", "command", "builtin", "nice", "time", "timeout", "gtimeout",
    "caffeinate", "sandbox-exec",
    "arch", "taskpolicy", "script", "chroot", "setsid", "stdbuf", "watch", "dtrace", "dtruss", "lldb", "gdb", "login",
    "security", "shutdown", "reboot", "halt", "poweroff", "launchctl",
    "jarvis",  # our own CLI: a model must not drive the confirm prompt
})
#: needs ``allow_network_commands`` in arbitrary shell
NETWORK_PROGRAMS = frozenset({
    "curl", "wget", "nc", "ncat", "netcat", "ssh", "scp", "sftp", "rsync", "ftp", "tftp", "telnet", "nmap", "socat",
    "ping", "ping6", "traceroute", "dig", "nslookup", "host", "whois",
    "brew", "pip", "pip3", "npm", "npx", "yarn", "pnpm", "gem", "cargo",
})
GIT_NETWORK_SUBCOMMANDS = frozenset({"clone", "fetch", "pull", "push", "remote", "submodule", "ls-remote"})
SHELL_INTERPRETERS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "csh", "tcsh", "fish", "python", "python3", "perl", "ruby"})
DISK_DANGER_PREFIXES = ("erase", "secureerase", "partition", "repartition", "reformat", "zero", "random",
                        "splitpartition", "mergepartitions", "deletevolume")
SYSTEM_PROGRAM_DIRS = ("/bin", "/usr/bin", "/usr/sbin", "/sbin", "/usr/local/bin", "/opt/homebrew/bin")
#: scripting languages and tools that run code from their arguments: never run in tier 4, even if listed
_INTERPRETER = re.compile(r"^(python[0-9.]*|pythonw[0-9.]*|perl[0-9.]*|ruby[0-9.]*|irb|node|nodejs|deno|bun|php[0-9.]*|lua[0-9.]*|"
                          r"osascript|tclsh[0-9.]*|wish|swift|swiftc|jshell|java|groovy|escript|sed|gsed|ed|ex|vi|vim|nano|less|more|man|"
                          r"tee|xxd|open|kill|killall|pkill|crontab|at|batch)$")
#: the deny-list tests (and nothing else) run with every program allowed; the config parser never produces it
ANY_PROGRAM = frozenset({"*"})
#: the conservative default of ``system_access.shell_allowed_programs``: read-mostly tools only.
#: Mutating tools (rm, mv, cp, touch, mkdir, chmod, tee ...) are reached through Tier 3 command templates.
DEFAULT_SHELL_PROGRAMS = (
    "ls", "cat", "head", "tail", "wc", "grep", "find", "stat", "file", "du", "df", "date", "uptime", "whoami", "pwd", "echo",
    "sort", "uniq", "which", "ps", "top", "lsof", "sw_vers", "system_profiler", "networksetup", "defaults", "git",
    "hostname", "uname", "id", "groups", "basename", "dirname", "realpath", "readlink", "diff", "cmp", "shasum", "md5", "cut",
    "mdls", "mdfind", "vm_stat", "ioreg", "pmset", "diskutil", "sysctl", "ifconfig", "plutil", "who", "w", "cal",
)
#: read-only network diagnostics that become available when ``allow_network_commands`` is on (curl keeps a flag check)
SAFE_NETWORK_PROGRAMS = frozenset({"curl", "ping", "ping6", "traceroute", "dig", "nslookup", "host", "whois"})
TOP_LEVEL_SAFE = ()  # no top-level directory is ever a recursive-delete/chmod target
_PUNCT_ONLY = re.compile(r"^[();<>|&]+$")
_FORK_BOMB = re.compile(r":\s*\(\s*\)\s*\{")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")


class PolicyError(ValueError):
    """A plain-words reason the command or value is refused. Shown to the person and the model."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _has_bad_chars(text: str, *, allow_space: bool = True) -> bool:
    """Control (Cc), format (Cf: zero-width, bidi), line/paragraph separators, NUL."""
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cf", "Zl", "Zp"):
            return True
        if not allow_space and ch.isspace():
            return True
    return False


def minimal_env(home: str | None = None, tmpdir: str | None = None) -> dict[str, str]:
    """The ONLY environment a child ever gets: no tokens, no inherited secrets."""
    return {
        "PATH": SAFE_PATH,
        "HOME": home or os.path.expanduser("~"),
        "LANG": "en_US.UTF-8",
        "LC_ALL": "en_US.UTF-8",
        "TMPDIR": tmpdir or tempfile.gettempdir(),
    }


def show_argv(argv: list[str]) -> str:
    """The exact command as one shell-quoted line (what the confirm dialog and the audit show)."""
    return " ".join(shlex.quote(str(a)) for a in argv)


def _base(program: str) -> str:
    return os.path.basename(str(program)).casefold()


def resolve_program(program: str, *, path: str = SAFE_PATH, extra_paths=()) -> str:
    """Absolute path of the executable. Relative names with a slash are refused; shells/wrappers are refused.

    An absolute program must sit in a system folder (SYSTEM_PROGRAM_DIRS) unless its exact path is in ``extra_paths``
    (the ``system_access.program_paths`` config): a script dropped in /tmp is not a program we run.
    """
    program = str(program or "")
    if not program or _has_bad_chars(program):
        raise PolicyError("the program name is empty or has hidden characters")
    if "/" in program:
        if not os.path.isabs(program):
            raise PolicyError(f"program {program!r} must be a full path or a plain name, not a relative path")
        if not program_path_ok(program, extra_paths):
            raise PolicyError(f"program {program!r} is not in a system folder ({', '.join(SYSTEM_PROGRAM_DIRS)}) "
                              "and not listed in system_access.program_paths")
        found = program if os.access(program, os.X_OK) and os.path.isfile(program) else None
    else:
        found = shutil.which(program, path=path)
    if not found:
        raise PolicyError(f"program {program!r} was not found in {path}")
    real = os.path.realpath(found)
    for name in (_base(found), _base(real)):
        if name in FORBIDDEN_PROGRAMS:
            raise PolicyError(f"{name} is never run from system access (shells, sudo and exec wrappers are refused)")
    return real


def program_path_ok(program: str, extra_paths=()) -> bool:
    """True when an absolute program path is in a system folder or is one of the exact paths the config lists."""
    norm = os.path.normpath(str(program))
    if os.path.dirname(norm) in SYSTEM_PROGRAM_DIRS:
        return True
    listed = {os.path.normpath(str(p)) for p in extra_paths or ()}
    return norm in listed or os.path.realpath(norm) in {os.path.realpath(p) for p in listed}


# ---------------------------------------------------------------------------
# templates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Param:
    name: str
    type: str
    min: int = 0
    max: int = 1_000_000
    choices: tuple[str, ...] = ()
    max_len: int = DEFAULT_TEXT_LEN


@dataclass(frozen=True)
class Template:
    name: str
    argv: tuple[str, ...]
    params: dict = field(default_factory=dict)  # name -> Param
    cwd: str = ""
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_output: int = DEFAULT_MAX_OUTPUT
    read_only: bool = False
    description: str = ""


def _number(value, default, low, high, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and math.isnan(value)):
        return default
    value = int(value) if integer else float(value)
    return max(low, min(high, value))


def _parse_param(name: str, raw) -> Param:
    if not isinstance(raw, dict):
        raise PolicyError(f"param {name}: expected a mapping with a type")
    kind = raw.get("type")
    if kind not in PARAM_TYPES:
        raise PolicyError(f"param {name}: type must be one of {', '.join(PARAM_TYPES)}")
    if kind == "choice":
        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices or not all(isinstance(c, str) and c for c in choices):
            raise PolicyError(f"param {name}: choice needs a non-empty list of strings")
        if any(c.startswith("-") or _has_bad_chars(c) for c in choices):
            raise PolicyError(f"param {name}: a choice may not start with '-' or hold hidden characters")
        return Param(name, kind, choices=tuple(choices))
    if kind == "int":
        low = raw.get("min", 0)
        high = raw.get("max", 1_000_000)
        if isinstance(low, bool) or isinstance(high, bool) or not isinstance(low, int) or not isinstance(high, int) or low > high:
            raise PolicyError(f"param {name}: int needs integer min <= max")
        return Param(name, kind, min=low, max=high)
    if kind == "text":
        return Param(name, kind, max_len=_number(raw.get("max_len"), DEFAULT_TEXT_LEN, 1, 2000, integer=True))
    return Param(name, kind)


def parse_templates(raw) -> tuple[dict[str, Template], list[str]]:
    """Validate the ``system_access.templates`` list. Returns (good templates by name, one error per bad one)."""
    templates: dict[str, Template] = {}
    errors: list[str] = []
    if raw in (None, []):
        return templates, errors
    if not isinstance(raw, list):
        return templates, ["templates must be a list"]
    for index, item in enumerate(raw):
        label = f"template #{index + 1}"
        try:
            template = _parse_template(item, label)
        except PolicyError as exc:
            errors.append(f"{label}: {exc}")
            continue
        if template.name in templates:
            errors.append(f"{label}: duplicate name {template.name!r}")
            continue
        templates[template.name] = template
    return templates, errors


def _parse_template(item, label: str) -> Template:
    if not isinstance(item, dict):
        raise PolicyError("expected a mapping")
    name = item.get("name")
    if not isinstance(name, str) or not TEMPLATE_NAME.fullmatch(name):
        raise PolicyError("name must be lowercase letters, digits and _, starting with a letter")
    argv = item.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
        raise PolicyError("argv must be a non-empty list of strings (no shell line)")
    if any("\x00" in a or _has_bad_chars(a) for a in argv):
        raise PolicyError("argv has control or hidden characters")
    program = argv[0]
    if PLACEHOLDER.fullmatch(program) or "{" in program:
        raise PolicyError("the program itself can never be a placeholder")
    base = _base(program)
    if base in FORBIDDEN_PROGRAMS:
        raise PolicyError(f"{base} is never allowed as a template program")
    raw_params = item.get("params") or {}
    if not isinstance(raw_params, dict):
        raise PolicyError("params must be a mapping")
    params: dict[str, Param] = {}
    for pname, praw in raw_params.items():
        if not isinstance(pname, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", pname):
            raise PolicyError(f"bad param name {pname!r}")
        params[pname] = _parse_param(pname, praw)
    used: set[str] = set()
    for element in argv[1:]:
        match = PLACEHOLDER.fullmatch(element)
        if match:
            if match.group(1) not in params:
                raise PolicyError(f"placeholder {{{match.group(1)}}} has no params entry")
            used.add(match.group(1))
        elif "{" in element or "}" in element:
            raise PolicyError(f"{element!r}: a placeholder must be a whole argument, like \"{{name}}\"")
    unused = set(params) - used
    if unused:
        raise PolicyError(f"param {sorted(unused)[0]} is declared but not used in argv")
    cwd = item.get("cwd", "")
    if not isinstance(cwd, str):
        raise PolicyError("cwd must be text")
    return Template(
        name=name,
        argv=tuple(argv),
        params=params,
        cwd=cwd,
        timeout_s=_number(item.get("timeout_s"), DEFAULT_TIMEOUT_S, 1.0, MAX_TIMEOUT_S),
        max_output=_number(item.get("max_output"), DEFAULT_MAX_OUTPUT, 200, MAX_OUTPUT_CAP, integer=True),
        read_only=item.get("read_only") is True,
        description=str(item.get("description") or "")[:200],
    )


def _bind_one(param: Param, value, confine: Callable[[str], str] | None) -> str:
    if param.type == "int":
        if isinstance(value, bool):
            raise PolicyError(f"{param.name}: not a whole number")
        if isinstance(value, int):
            number = value
        elif isinstance(value, str) and INT_TEXT.fullmatch(value):
            number = int(value)
        else:
            raise PolicyError(f"{param.name}: not a whole number")
        if not param.min <= number <= param.max:
            raise PolicyError(f"{param.name}: must be between {param.min} and {param.max}")
        return str(number)
    if not isinstance(value, str):
        raise PolicyError(f"{param.name}: expected text")
    if param.type == "choice":
        if value not in param.choices:
            raise PolicyError(f"{param.name}: must be one of {', '.join(param.choices)}")
        return value
    if param.type == "word":
        if not WORD.fullmatch(value):
            raise PolicyError(f"{param.name}: only letters, digits, dot, dash, underscore; must start with a letter or digit")
        return value
    if param.type == "text":
        if not value or len(value) > param.max_len:
            raise PolicyError(f"{param.name}: 1 to {param.max_len} characters")
        if _has_bad_chars(value) or value.startswith("-"):
            raise PolicyError(f"{param.name}: may not start with '-' or hold control or hidden characters")
        return value
    # path
    if confine is None:
        raise PolicyError(f"{param.name}: no approved folder is set up to check this path against")
    if not value or _has_bad_chars(value):
        raise PolicyError(f"{param.name}: empty or hidden characters in the path")
    resolved = confine(value)
    if not isinstance(resolved, str) or not os.path.isabs(resolved) or resolved.startswith("-"):
        raise PolicyError(f"{param.name}: the path could not be confirmed inside an approved folder")
    return resolved


def bind(template: Template, params: dict | None, *, confine: Callable[[str], str] | None = None) -> list[str]:
    """Fill the placeholders of ``template`` from ``params``; every value is typed-checked. Raises PolicyError."""
    params = dict(params or {})
    unknown = set(params) - set(template.params)
    if unknown:
        raise PolicyError(f"unknown parameter {sorted(unknown)[0]!r}")
    values: dict[str, str] = {}
    for name, spec_ in template.params.items():
        if name not in params:
            raise PolicyError(f"missing parameter {name!r}")
        values[name] = _bind_one(spec_, params[name], confine)
    out = [template.argv[0]]
    for element in template.argv[1:]:
        match = PLACEHOLDER.fullmatch(element)
        out.append(values[match.group(1)] if match else element)
    return out


# ---------------------------------------------------------------------------
# arbitrary shell: one clean line, shlex argv, hard deny list
# ---------------------------------------------------------------------------


#: system folders: a recursive or single-file delete/chmod/chown/move inside any of these is never run
SYSTEM_SUBTREES = ("/System", "/private", "/usr", "/Library", "/Applications", "/bin", "/sbin", "/etc", "/var", "/opt", "/dev", "/Volumes")
#: user-style temp areas inside the system subtrees (a file inside is fine; the folder itself is not)
TEMP_SUBTREES = ("/private/tmp", "/private/var/tmp", "/private/var/folders", "/var/tmp", "/var/folders", "/tmp")
MUTATORS = ("rm", "rmdir", "chmod", "chown", "chgrp", "chflags", "mv", "unlink", "srm", "shred", "ln")


def _expand(token: str, home: str) -> str:
    if token == "~":
        return home
    if token.startswith("~/"):
        return os.path.join(home, token[2:])
    return os.path.expanduser(token) if token.startswith("~") else token


def _under(path: str, base: str) -> bool:
    return path == base or path.startswith(base.rstrip("/") + "/")


def _danger_kind(token: str, home: str, cwd: str) -> str | None:
    """``"broad"`` (root, a home, a top-level folder, a wildcard on the cwd), ``"system"`` (inside /System, /private,
    /usr, /Library, /Applications ...) or None. Relative targets are resolved against the real ``cwd`` and symlinks
    are followed (realpath), so ``../..`` and a link to /System are caught."""
    token = token.strip()
    if token in (".", "./", "..", "../", "*", "./*", ".*", "./.*") or token.endswith("/*") or token.endswith("/.*"):
        return "broad"
    if "$HOME" in token or "${HOME}" in token:
        return "broad"
    expanded = _expand(token, home)
    if not os.path.isabs(expanded):
        expanded = os.path.join(cwd, expanded)
    norm = os.path.realpath(expanded)
    home_real = os.path.realpath(home)
    parts = [p for p in norm.split("/") if p]
    if norm == "/" or len(parts) <= 1:
        return "broad"  # / or a top-level folder (/Users /etc /usr /System ...)
    if norm == home_real or _under(home_real, norm):
        return "broad"
    if len(parts) == 2 and parts[0] in ("Users", "home"):
        return "broad"  # someone's home
    for temp in TEMP_SUBTREES:
        if norm == temp or norm == os.path.realpath(temp):
            return "broad"  # the temp folder itself
        if _under(norm, temp) or _under(norm, os.path.realpath(temp)):
            return None
    for base in SYSTEM_SUBTREES:
        if _under(norm, base):
            return "system"
    return None


def _is_danger_target(token: str, home: str, cwd: str | None = None) -> bool:
    return _danger_kind(token, home, cwd or os.getcwd()) is not None


def _recursive_flag(args: list[str]) -> bool:
    for arg in args:
        if arg in ("--recursive",):
            return True
        if arg.startswith("-") and not arg.startswith("--") and any(c in arg[1:] for c in "rR"):
            return True
    return False


# ---- per-program argument checks (each raises PolicyError with a plain reason) ----------------------------------

_FIND_ACTIONS = frozenset({"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls"})
_PS_FLAGS = re.compile(r"^-?[aAcfjklmnrsuvwxXLMSTZ]{1,12}$")
_PS_VALUE_FLAGS = frozenset({"-p", "-o", "-U", "-t", "-G", "-g"})
_VALUE = re.compile(r"^[A-Za-z0-9_,=.:/+-]{1,100}$")
_GIT_READ = frozenset({"status", "log", "diff", "show", "rev-parse", "ls-files", "blame", "describe", "shortlog", "ls-tree", "cat-file", "grep"})
_GIT_BAD = ("--ext-diff", "--textconv", "--exec-path", "--open-files-in-pager", "--no-pager-exec")
_CURL_BAD = frozenset({"-o", "-O", "-T", "-K", "-d", "-D", "-c", "-b", "-J", "-F", "-X", "-u", "--output", "--remote-name",
                       "--remote-name-all", "--upload-file", "--config", "--data", "--data-raw", "--data-binary", "--dump-header",
                       "--cookie-jar", "--output-dir", "--form", "--request", "--trace", "--trace-ascii", "--libcurl", "--create-dirs"})
_LSOF_ARG = re.compile(r"^[A-Za-z0-9_.,:@\[\]%+=^~/-]{1,200}$")
_IFCONFIG_ARG = re.compile(r"^(-a|-l|-L|-u|-d|(en|lo|utun|awdl|bridge|llw|ap|gif|stf|anpi|ppp)[0-9]{1,3})$")
_AWK_BAD = ("system", "getline", ">", "|", "close(", "ENVIRON", "@")


def _need(ok: bool, why: str) -> None:
    if not ok:
        raise PolicyError(why)


def _chk_find(args: list[str]) -> None:
    for arg in args:
        _need(arg.casefold() not in _FIND_ACTIONS, f"find {arg} would run or change things; only reading is allowed here")


def _chk_ps(args: list[str]) -> None:
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in _PS_VALUE_FLAGS:
            _need(index + 1 < len(args) and bool(_VALUE.fullmatch(args[index + 1])), f"ps {arg} needs a plain value")
            index += 2
            continue
        _need(bool(_PS_FLAGS.fullmatch(arg)), "ps may not show environment variables (no e/E flag) or use unknown options")
        index += 1


def _chk_top(args: list[str]) -> None:
    seen_l = False
    index = 0
    while index < len(args):
        arg = args[index]
        _need(arg in ("-l", "-n", "-o", "-O", "-s", "-stats", "-i", "-pid", "-U"), f"top: option {arg!r} is not allowed (use `top -l 1`)")
        _need(index + 1 < len(args) and bool(_VALUE.fullmatch(args[index + 1])), f"top {arg} needs a plain value")
        if arg == "-l":
            _need(args[index + 1].isdigit() and 1 <= int(args[index + 1]) <= 10, "top -l must be 1 to 10 samples")
            seen_l = True
        index += 2
    _need(seen_l, "top runs forever on a terminal; use `top -l 1`")


def _chk_lsof(args: list[str]) -> None:
    for arg in args:
        _need(bool(_LSOF_ARG.fullmatch(arg)), f"lsof: argument {arg!r} is not allowed")
        _need(not arg.startswith("-r"), "lsof -r repeats forever and is not allowed")


def _chk_git(args: list[str]) -> None:
    _need(bool(args) and not args[0].startswith("-"), "git: start with a plain subcommand (no -c, -C or --git-dir)")
    _need(args[0] in _GIT_READ, f"git {args[0]} changes things or uses the network; only {', '.join(sorted(_GIT_READ))} are allowed")
    for arg in args[1:]:
        _need(not (arg == "--output" or arg.startswith("--output=") or arg in ("-O",) or arg.startswith(_GIT_BAD)),
              f"git option {arg} can write files or run programs")


def _chk_defaults(args: list[str]) -> None:
    _need(bool(args) and args[0] in ("read", "read-type", "domains", "find"), "defaults: only read, read-type, domains and find are allowed")


def _chk_networksetup(args: list[str]) -> None:
    _need(bool(args) and args[0].casefold().startswith(("-get", "-list")), "networksetup: only the -get... and -list... options are allowed")


def _chk_diskutil(args: list[str]) -> None:
    ok = bool(args) and (args[0] in ("list", "info") or (args[0] == "apfs" and len(args) > 1 and args[1] in ("list",)))
    _need(ok, "diskutil: only list, info and apfs list are allowed")


def _chk_sysctl(args: list[str]) -> None:
    _need(not any(a in ("-w", "-f", "-X") or "=" in a for a in args), "sysctl may only read values")


def _chk_sort(args: list[str]) -> None:
    for arg in args:
        _need(not (arg == "--output" or arg.startswith(("--output=", "--compress-program")) or re.fullmatch(r"-[A-Za-z]*o[A-Za-z]*", arg)),
              "sort -o / --compress-program would write a file or run a program")


def _chk_uniq(args: list[str]) -> None:
    positional = [a for a in args if not a.startswith("-") and not a.isdigit()]
    _need(len(positional) <= 1, "uniq with two files writes the second one; give one file")


def _chk_hostname(args: list[str]) -> None:
    _need(not args, "hostname may only be read (no arguments)")


def _chk_ifconfig(args: list[str]) -> None:
    _need(all(_IFCONFIG_ARG.fullmatch(a) for a in args), "ifconfig: reading only (an interface name, -a or -l)")


def _chk_pmset(args: list[str]) -> None:
    _need(bool(args) and args[0] == "-g" and all(_VALUE.fullmatch(a) for a in args), "pmset: only `pmset -g ...` is allowed")


def _chk_plutil(args: list[str]) -> None:
    _need(bool(args) and args[0] in ("-p", "-lint"), "plutil: only -p and -lint are allowed")


def _chk_file(args: list[str]) -> None:
    _need("-C" not in args and not any(a.startswith("--compile") for a in args), "file -C writes a file")


def _chk_curl(args: list[str]) -> None:
    for arg in args:
        flag = arg.split("=", 1)[0]
        _need(flag not in _CURL_BAD and not (arg.startswith("-") and not arg.startswith("--") and any(c in "oOTKdDcbJFXu" for c in arg[1:])),
              f"curl {arg} writes files, sends data or reads a config; only simple reads are allowed")
        _need(not arg.startswith("-") or arg.startswith("--") or len(arg) <= 8, f"curl option {arg} is not allowed")
        _need(not arg.startswith(("@", "file:", "FILE:")), "curl may not read local files")


def _chk_awk(args: list[str]) -> None:
    _need("-f" not in args and not any(a.startswith("--file") for a in args), "awk -f runs a script file")
    for arg in args:
        _need(not any(bad in arg for bad in _AWK_BAD), "awk programs that run commands, pipe or write files are not run")


_ARG_CHECKS = {
    "find": _chk_find, "ps": _chk_ps, "top": _chk_top, "lsof": _chk_lsof, "git": _chk_git, "defaults": _chk_defaults,
    "networksetup": _chk_networksetup, "diskutil": _chk_diskutil, "sysctl": _chk_sysctl, "sort": _chk_sort, "uniq": _chk_uniq,
    "hostname": _chk_hostname, "ifconfig": _chk_ifconfig, "pmset": _chk_pmset, "plutil": _chk_plutil, "file": _chk_file,
    "curl": _chk_curl, "awk": _chk_awk, "gawk": _chk_awk, "nawk": _chk_awk, "mawk": _chk_awk,
}
#: programs that print the contents of the files named in their arguments
_READERS = frozenset({"cat", "head", "tail", "wc", "sort", "uniq", "file", "stat", "diff", "cmp", "cut", "shasum", "md5", "plutil",
                      "grep", "strings", "od", "hexdump", "mdls"})


def _no_secret_files(first: str, args: list[str], home: str) -> None:
    """A reader never opens a key / password file or anything under ~/.jarvis (its own secrets)."""
    from .file_ops import is_sensitive

    skip_pattern = first == "grep"
    for arg in args:
        if arg.startswith("-"):
            continue
        if skip_pattern:
            skip_pattern = False
            continue
        path = _expand(arg, home)
        if is_sensitive(path) or ".jarvis" in [p for p in path.split("/") if p]:
            raise PolicyError(f"{arg}: that looks like a key or password file; it is never read from system access")


def _is_interpreter(name: str) -> bool:
    return bool(_INTERPRETER.fullmatch(name))


def _check_segment(tokens: list[str], *, allow_network: bool, home: str, cwd: str, allowed, extra_paths) -> None:
    """The deny list and the allowlist for ONE command (the only segment: pipes, ';', '&&', '||' are refused)."""
    if not tokens:
        return
    program = tokens[0]
    first = _base(program)
    if "/" in program:
        if not os.path.isabs(program):
            raise PolicyError(f"program {program!r} must be a full path or a plain name, not a relative path")
        if not program_path_ok(program, extra_paths):
            raise PolicyError(f"program {program!r} is not in a system folder and not listed in system_access.program_paths")
    if first in FORBIDDEN_PROGRAMS:
        if first in ("sudo", "su", "doas", "pkexec"):
            raise PolicyError(f"{first} is never run: no administrator commands from system access")
        raise PolicyError(f"{first} is never run from system access (shells, exec wrappers and system control are refused)")
    if _is_interpreter(first):
        raise PolicyError(f"{first} is never run from a shell line (it can run any code, or edit or kill things); "
                          "set it up as a command template instead")
    if first.startswith(("mkfs", "newfs", "mke2fs", "fdisk")):
        raise PolicyError("formatting or partitioning a disk is never run")
    args = tokens[1:]
    lowered = [a.casefold() for a in args]
    if first == "dd" and any(a.startswith("of=/dev/") and a != "of=/dev/null" for a in lowered):
        raise PolicyError("dd to a device is never run")
    if first == "diskutil" and lowered and (lowered[0].startswith(DISK_DANGER_PREFIXES)
                                           or (len(lowered) > 1 and lowered[0] == "apfs" and lowered[1].startswith(("delete", "erase")))):
        raise PolicyError("erasing or repartitioning a disk is never run")
    if first in MUTATORS:
        targets = [a for a in args if not a.startswith("-")]
        recursive = _recursive_flag(args)
        if first in ("srm", "shred"):
            raise PolicyError(f"{first} (secure delete) is never run")
        for target in targets:
            kind = _danger_kind(target, home, cwd)
            if kind == "system":
                raise PolicyError(f"{first} on {target!r} (a system folder) is never run")
            if kind == "broad" and (recursive or first == "mv"):
                what = "rm -rf" if first == "rm" else f"{first} -R" if first != "mv" else "mv"
                raise PolicyError(f"{what} of the home folder, the root or a top-level folder is never run")
    if allowed is not ANY_PROGRAM and first not in allowed:
        raise PolicyError(f"{first} is not on the list of programs system access may run "
                          "(system_access.shell_allowed_programs). Changing tools go through command templates.")
    check = _ARG_CHECKS.get(first)
    if check is not None:
        check(args)
    if first in _READERS:
        _no_secret_files(first, args, home)
    if not allow_network:
        net = first in NETWORK_PROGRAMS or (first == "git" and lowered and lowered[0] in GIT_NETWORK_SUBCOMMANDS)
        if net:
            raise PolicyError(f"{first} {'(' + lowered[0] + ') ' if first == 'git' else ''}is a network command; "
                              "network commands are off (system_access.allow_network_commands)")


def _segments(tokens: list[str]) -> tuple[list[list[str]], bool]:
    """Split on pipe / ``;`` / ``&&`` / ``||`` / ``&`` tokens. (segments, whether any separator was there)."""
    segments: list[list[str]] = [[]]
    found = False
    skip = False
    for token in tokens:
        if skip:  # the file name after a redirect is not a program
            skip = False
            continue
        if _PUNCT_ONLY.fullmatch(token):
            found = True
            if re.fullmatch(r"[<>]+&?", token):
                skip = True
            else:
                segments.append([])
        else:
            segments[-1].append(token)
    return [s for s in segments if s], found


def plan_shell(text: str, *, allow_network: bool = False, home: str | None = None, allowed_programs=None,
               extra_paths=(), cwd: str | None = None) -> tuple[list[str], str]:
    """Parse one command line into argv and apply the allowlist and the deny list. Returns (argv, exact text shown).

    ``allowed_programs`` is the allowlist (None = DEFAULT_SHELL_PROGRAMS). ``cwd`` is the real folder the command will
    run in (relative danger targets are resolved against it). Raises PolicyError with a plain reason. No shell is
    involved anywhere: the returned argv is what runs, and a line with a pipe, ``;``, ``&&`` or ``||`` is refused,
    but every segment is still checked first so the reason names the real problem.
    """
    home = home or os.path.expanduser("~")
    cwd = os.path.realpath(cwd or os.getcwd())
    if allowed_programs is ANY_PROGRAM:
        allowed = ANY_PROGRAM
    elif allowed_programs is None:
        allowed = frozenset(DEFAULT_SHELL_PROGRAMS)
    else:
        allowed = frozenset(str(a).casefold() for a in allowed_programs)
    if allow_network and allowed is not ANY_PROGRAM:
        allowed = allowed | SAFE_NETWORK_PROGRAMS  # the network switch is what unlocks these read-only diagnostics
    if not isinstance(text, str):
        raise PolicyError("the command must be text")
    if len(text) > MAX_SHELL_CHARS:
        raise PolicyError(f"the command is longer than {MAX_SHELL_CHARS} characters")
    if not text.strip():
        raise PolicyError("the command is empty")
    if "\n" in text or "\r" in text or "\x00" in text or _has_bad_chars(text):
        raise PolicyError("a command must be one clean line (no newline, NUL or hidden characters)")
    if _FORK_BOMB.search(text):
        raise PolicyError("a fork bomb is never run")
    lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        tokens = list(lexer)
    except ValueError as exc:
        raise PolicyError(f"cannot read the command: {exc}") from exc
    if not tokens:
        raise PolicyError("the command is empty")
    for token in tokens:
        if "`" in token or "$(" in token:
            raise PolicyError("command substitution is not supported (there is no shell)")
    first = _base(tokens[0])
    segments, has_separator = _segments(tokens)
    if has_separator:
        pipes = [i for i, t in enumerate(tokens) if "|" in t]
        if pipes and first in ("curl", "wget", "fetch") and any(
            _base(t) in SHELL_INTERPRETERS for t in tokens[pipes[0] + 1:pipes[0] + 3]
        ):
            raise PolicyError("downloading and piping into a shell (curl | sh) is never run")
    for segment in segments:  # a wrapper or deny-listed program in ANY segment is named as such
        _check_segment(segment, allow_network=allow_network, home=home, cwd=cwd, allowed=allowed, extra_paths=extra_paths)
    if has_separator:
        raise PolicyError("no shell here: pipes, redirects, ';', '&&', '||' and background '&' are not supported. "
                          "Run one command at a time.")
    return tokens, show_argv(tokens)


# ---------------------------------------------------------------------------
# the runner
# ---------------------------------------------------------------------------


@dataclass
class ExecSpec:
    argv: list[str]
    cwd: str
    env: dict
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_output: int = DEFAULT_MAX_OUTPUT


@dataclass
class ExecResult:
    argv: list[str]
    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    truncated: bool = False
    cancelled: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not (self.timed_out or self.cancelled or self.error)


def clean_output(raw: bytes | str, cap: int) -> tuple[str, bool]:
    """Untrusted text for the model/UI: no ANSI/control characters, secrets scrubbed, capped. (text, truncated)."""
    from . import text_redact

    text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    text = _ANSI.sub("", text)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cf"))
    try:
        text = text_redact.scrub(text)
    except Exception:  # noqa: BLE001 - a scrubber failure must never show the raw text
        text = "[output hidden: could not be scrubbed]"
    truncated = len(text) > cap
    return (text[:cap] + ("\n[output cut]" if truncated else "")), truncated


def _signal(proc, sig: int, killpg: Callable) -> None:
    pid = getattr(proc, "pid", None)
    if isinstance(pid, int) and pid > 1:
        try:
            killpg(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass  # the process already exited or is not ours
    try:
        (proc.kill if sig == signal.SIGKILL else proc.terminate)()
    except (OSError, ProcessLookupError):
        pass  # the process already exited or is not ours


def _sweep_group(proc, killpg: Callable) -> None:
    """One SIGKILL to the process group after the leader ended (the child runs in its own session, pgid == pid)."""
    pid = getattr(proc, "pid", None)
    if isinstance(pid, int) and pid > 1:
        try:
            killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass  # the process already exited or is not ours


def _stop(proc, killpg: Callable, grace_s: float) -> None:
    _signal(proc, signal.SIGTERM, killpg)
    try:
        proc.wait(max(0.01, grace_s))
    except Exception:  # noqa: BLE001 - still running: escalate
        _signal(proc, signal.SIGKILL, killpg)
        try:
            proc.wait(1.0)
        except Exception:  # noqa: BLE001
            pass


def run_argv(
    spec: ExecSpec,
    *,
    popen: Callable = subprocess.Popen,
    killpg: Callable = os.killpg,
    cancelled: Callable[[], bool] | None = None,
    grace_s: float = 1.0,
) -> ExecResult:
    """Run ``spec.argv`` (no shell) with a timeout, an output cap and the kill switch. Never raises."""
    from . import desktop_control as dc

    argv = list(spec.argv)
    try:
        proc = popen(argv, stdin=DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=spec.cwd,
                     env=dict(spec.env), shell=False, close_fds=True, start_new_session=True)
    except FileNotFoundError as exc:
        return ExecResult(argv, 127, error=f"not found: {exc.filename}")
    except OSError as exc:
        return ExecResult(argv, 126, error=f"{type(exc).__name__}: {exc.strerror or exc}")
    except Exception as exc:  # noqa: BLE001
        return ExecResult(argv, 126, error=type(exc).__name__)
    dc.track_command(proc, killpg=killpg)
    limit = max(200, int(spec.max_output))
    bufs = {"out": bytearray(), "err": bytearray()}
    flood = threading.Event()

    def reader(stream, key: str) -> None:
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    return
                room = limit * 4 + 1 - len(bufs[key])  # bytes; multi-byte text is cut by characters later
                if room > 0:
                    bufs[key].extend(chunk[:room])
                if len(bufs[key]) > limit * 4:
                    flood.set()  # keep draining so the child never blocks on a full pipe until we stop it
        except (OSError, ValueError):
            return

    threads = [threading.Thread(target=reader, args=(proc.stdout, "out"), daemon=True),
               threading.Thread(target=reader, args=(proc.stderr, "err"), daemon=True)]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + float(spec.timeout_s)
    timed_out = was_cancelled = False
    try:
        while True:
            if proc.poll() is not None:
                break
            if flood.is_set():
                _stop(proc, killpg, grace_s)
                break
            if cancelled is not None and cancelled():
                was_cancelled = True
                _stop(proc, killpg, grace_s)
                break
            if time.monotonic() >= deadline:
                timed_out = True
                _stop(proc, killpg, grace_s)
                break
            time.sleep(0.01)
    finally:
        by_kill_switch = dc.untrack_command(proc)
    _sweep_group(proc, killpg)  # the leader is gone (exit, timeout or kill): helpers it left in its group go too
    for thread in threads:
        thread.join(1.0)
    out, out_cut = clean_output(bytes(bufs["out"]), limit)
    err, err_cut = clean_output(bytes(bufs["err"]), limit)
    code = proc.poll()
    result = ExecResult(argv, -1 if code is None else code, out, err, timed_out=timed_out,
                        truncated=bool(out_cut or err_cut or flood.is_set()))
    if by_kill_switch or was_cancelled:
        result.cancelled = True
        result.error = "cancelled by kill switch"
    elif timed_out:
        result.error = f"timed out after {spec.timeout_s:g}s"
    return result


def resolve_cwd(cwd: str | None, *, default: str) -> str:
    """Working directory for a command: the configured one (``~`` expanded) or the default; must be a real dir."""
    chosen = os.path.expanduser(cwd) if cwd else default
    real = os.path.realpath(chosen)
    if not os.path.isdir(real):
        raise PolicyError(f"working folder {chosen!r} does not exist")
    return real
