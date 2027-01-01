"""Tier 2 of system access (row 2401, lane K5): file operations inside folders the person approved.

Two steps for everything: ``plan()`` checks and describes (no change; the text it returns is what the
confirm dialog shows), ``execute()`` re-plans and refuses if anything changed since, then does it.

Rules (the review bar R3/R4):

* a path is trusted only after ``resolve_confined()``: control/format characters and lookalike dots are
  refused, ``~user`` is refused, the PARENT is resolved with realpath (symlinks), and "inside" means an
  ancestor is the SAME directory (``os.path.samestat``) as an approved folder, so case, Unicode
  normalisation and a ``/approved-evil`` prefix cannot fool it. The leaf of a move/rename/trash is never
  followed (a symlink is the link, not its target); a read follows the link and then must still be inside.
* approved folders themselves are validated: inside the home folder (or an external drive), never the
  home itself, never ``~/.ssh``, ``~/Library``, ``~/.jarvis`` and friends. Documents/Desktop are not
  approved unless the person adds them.
* nothing is ever overwritten, hard-deleted or ``rm``-ed. "Delete" is the Finder Trash; every mutation
  yields an undo (move back, restore from Trash, or trash the copy it made).
* secret-looking files (``.env``, ``id_rsa``, ``*.pem``, ``*.key``, keychains) are never read, copied or
  zipped. Symlinks are never copied or zipped. Caps on entries, bytes and zip ratio are checked before the
  first byte is written.
* file text that goes to the model is scrubbed (text_redact) and capped; it is untrusted data.

Honest limit: between our check and the system call a local process with write access to the approved
folder could swap a path (we use O_NOFOLLOW, O_EXCL, a fingerprint re-check after the yes, and lstat before
rename, not openat2).
"""

from __future__ import annotations

import os
import stat
import time
import unicodedata
import zipfile
from dataclasses import dataclass, field
from typing import Callable

from .shell_policy import PolicyError, _has_bad_chars

MAX_PATH_CHARS = 1024
MAX_NAME_BYTES = 255
CHUNK = 1 << 20
HOME_PROTECTED = (".ssh", ".gnupg", ".jarvis", ".aws", ".kube", ".docker", ".config", ".Trash", "Library", ".local")
SENSITIVE_DIR_PARTS = {".ssh", ".aws", ".gnupg", ".kube"}
SENSITIVE_NAMES = {".env", ".netrc", ".npmrc", ".pypirc", ".git-credentials", "id_rsa", "id_dsa", "id_ecdsa",
                   "id_ed25519", "credentials", "known_hosts", "authorized_keys"}
SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".keychain", ".keychain-db", ".kdbx", ".ppk", ".jks", ".asc")
FINDER_DELETE_SCRIPT = (
    'on run argv\n'
    '  tell application "Finder"\n'
    '    set r to delete (POSIX file (item 1 of argv) as alias)\n'
    '    return POSIX path of (r as alias)\n'
    '  end tell\n'
    'end run'
)


@dataclass(frozen=True)
class Limits:
    max_list: int = 200
    max_read_bytes: int = 200_000
    max_files: int = 1000
    max_total_bytes: int = 200_000_000
    max_unzip_bytes: int = 500_000_000
    max_ratio: int = 100


@dataclass(frozen=True)
class FilePlan:
    op: str
    args: dict
    text: str  # exact paths for the confirm dialog
    summary: str  # short, for the audit
    fingerprint: tuple
    mutating: bool
    info: dict = field(default_factory=dict)


@dataclass
class FileOutcome:
    ok: bool
    verified: bool
    detail: str
    evidence: list = field(default_factory=list)
    data: dict = field(default_factory=dict)
    undo: Callable[[], tuple[bool, str]] | None = None
    undo_desc: str = ""
    undo_confirm: bool = False


# ---------------------------------------------------------------------------
# approved folders
# ---------------------------------------------------------------------------


def _real_home(home: str | None) -> str:
    return os.path.realpath(home or os.path.expanduser("~"))


def validate_folder(path: str, home: str | None = None) -> str:
    """The real path of a folder that may be approved, or PolicyError with a plain reason."""
    if not isinstance(path, str) or not path.strip() or _has_bad_chars(path) or len(path) > MAX_PATH_CHARS:
        raise PolicyError("that folder path is empty or has hidden characters")
    home_real = _real_home(home)
    raw = path
    if raw == "~" or raw.startswith("~/"):
        raw = (home or os.path.expanduser("~")) + raw[1:]
    if not os.path.isabs(raw):
        raise PolicyError("a folder must be given as a full path (or start with ~/)")
    real = os.path.realpath(raw)
    if not os.path.isdir(real):
        raise PolicyError(f"{path} is not an existing folder")
    if real == "/":
        raise PolicyError("the whole disk cannot be approved")
    if real == home_real or home_real.startswith(real + "/"):
        raise PolicyError("choose a folder inside your home folder, not the home folder itself or a parent of it")
    if real.startswith(home_real + "/"):
        rel_first = real[len(home_real) + 1:].split("/", 1)[0]
        if rel_first in HOME_PROTECTED:
            raise PolicyError(f"~/{rel_first} holds keys and settings and can never be approved")
        return real
    parts = [p for p in real.split("/") if p]
    if len(parts) >= 2 and parts[0] == "Volumes":
        return real
    raise PolicyError("an approved folder must be inside your home folder or on an external drive")


def real_roots(folders, home: str | None = None) -> list[str]:
    """Real paths of the configured folders that are still valid (bad or missing ones are skipped)."""
    roots: list[str] = []
    for folder in folders or ():
        try:
            real = validate_folder(str(folder), home)
        except PolicyError:
            continue
        if real not in roots:
            roots.append(real)
    return roots


def folder_problems(folders, home: str | None = None) -> list[tuple[str, str]]:
    """(folder, plain reason) for every configured folder that is not usable."""
    out = []
    for folder in folders or ():
        try:
            validate_folder(str(folder), home)
        except PolicyError as exc:
            out.append((str(folder), str(exc)))
    return out


def _root_identity(roots: list[str]) -> dict[str, tuple]:
    ident = {}
    for root in roots:
        try:
            st = os.lstat(root)
        except OSError:
            continue
        ident[root] = (st.st_dev, st.st_ino, stat.S_ISDIR(st.st_mode))
    return ident


def _roots_unchanged(ident: dict[str, tuple]) -> bool:
    """The approved folders are still the same real directories (not swapped for a link)."""
    for root, (dev, ino, isdir) in ident.items():
        try:
            st = os.lstat(root)
        except OSError:
            return False
        if stat.S_ISLNK(st.st_mode) or (st.st_dev, st.st_ino) != (dev, ino) or not isdir:
            return False
    return bool(ident)


# ---------------------------------------------------------------------------
# confinement
# ---------------------------------------------------------------------------


def _clean_path(path, home: str | None) -> str:
    if not isinstance(path, str):
        raise PolicyError("a path must be text")
    if not path.strip():
        raise PolicyError("the path is empty")
    if len(path) > MAX_PATH_CHARS:
        raise PolicyError("the path is too long")
    if _has_bad_chars(path):
        raise PolicyError("the path has control or hidden characters")
    folded = unicodedata.normalize("NFKC", path)
    if folded != path and (folded.count("/") != path.count("/") or (".." in folded.split("/") and ".." not in path.split("/"))):
        raise PolicyError("the path has lookalike characters for '/' or '..'")
    if path == "~" or path.startswith("~/"):
        return (home or os.path.expanduser("~")) + path[1:]
    if path.startswith("~"):
        raise PolicyError("'~user' paths are not supported")
    return path


def _is_under(real: str, root: str) -> bool:
    """True when ``real`` is the approved folder or inside it: an ancestor is the SAME directory (inode)."""
    try:
        root_st = os.stat(root)
    except OSError:
        return False
    cur = real
    for _ in range(128):
        try:
            if os.path.samestat(os.stat(cur), root_st):
                return True
        except OSError:
            pass  # cannot stat this level; keep walking up
        parent = os.path.dirname(cur)
        if parent == cur:
            return False
        cur = parent
    return False


def _inside(real: str, roots: list[str]) -> bool:
    return any(_is_under(real, root) for root in roots)


def is_root(path: str, roots: list[str]) -> bool:
    try:
        st = os.stat(path)
    except OSError:
        return False
    for root in roots:
        try:
            if os.path.samestat(st, os.stat(root)):
                return True
        except OSError:
            continue
    return False


def valid_name(name) -> str:
    if not isinstance(name, str) or not name or name in (".", ".."):
        raise PolicyError("that name is not allowed")
    if "/" in name or "\x00" in name or _has_bad_chars(name):
        raise PolicyError("a name cannot hold '/', control or hidden characters")
    if len(name.encode("utf-8")) > MAX_NAME_BYTES:
        raise PolicyError("that name is too long")
    return name


def is_sensitive(path: str) -> bool:
    parts = [p for p in str(path).split("/") if p]
    if any(p.casefold() in SENSITIVE_DIR_PARTS for p in parts):
        return True
    base = parts[-1].casefold() if parts else ""
    return base in SENSITIVE_NAMES or base.startswith(".env.") or base.endswith(SENSITIVE_SUFFIXES)


def resolve_confined(path, roots: list[str], *, home: str | None = None, mode: str = "existing") -> str:
    """The real path of ``path`` if it is inside an approved folder.

    mode ``existing``: follow symlinks fully; must exist and still be inside.
    mode ``leaf``: the item itself (a link stays a link); the PARENT is resolved and must be inside.
    mode ``new``: like leaf but the item must not exist yet (parent must).
    """
    if not roots:
        raise PolicyError("no approved folder: add one in Settings > System access first")
    text = _clean_path(path, home)
    if not os.path.isabs(text):
        if len(roots) != 1:
            raise PolicyError("give the full path (more than one folder is approved)")
        text = os.path.join(roots[0], text)
    if mode == "existing":
        real = os.path.realpath(text)
        if not os.path.exists(real):
            raise PolicyError(f"not found: {path}")
        if not _inside(real, roots):
            raise PolicyError(f"{path} is not inside an approved folder")
        return real
    stripped = text.rstrip("/") or "/"
    parent, leaf = os.path.split(stripped)
    if leaf in ("", ".", ".."):
        raise PolicyError("that path does not name a file or folder")
    valid_name(leaf)
    parent_real = os.path.realpath(parent)
    if not os.path.isdir(parent_real):
        raise PolicyError(f"the folder {parent} does not exist")
    if not _inside(parent_real, roots):
        raise PolicyError(f"{path} is not inside an approved folder")
    candidate = os.path.join(parent_real, leaf)
    exists = os.path.lexists(candidate)
    if mode == "leaf" and not exists:
        raise PolicyError(f"not found: {path}")
    if mode == "new" and exists:
        raise PolicyError(f"{candidate} already exists (nothing is ever overwritten)")
    return candidate


def _ident(path: str) -> tuple:
    st = os.lstat(path)
    kind = stat.S_IFMT(st.st_mode)
    if kind == stat.S_IFREG:
        return (path, st.st_dev, st.st_ino, kind, st.st_size, st.st_mtime_ns)
    return (path, st.st_dev, st.st_ino, kind)


def _need_regular_or_dir(path: str, what: str) -> os.stat_result:
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise PolicyError(f"{what} is a link; links are never copied, zipped or trashed (they could point outside)")
    if not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
        raise PolicyError(f"{what} is not a regular file or folder")
    return st


def _walk(path: str, limits: Limits, *, skip_names: Callable[[str], bool] = is_sensitive):
    """Files/folders under ``path`` (links and secret names skipped). Returns (items, bytes, skipped_links, skipped_secret).

    items: list of (relative_path, kind 'f'|'d'). Raises PolicyError past the caps, before anything is written.
    """
    items: list[tuple[str, str]] = [("", "d")]
    total = 0
    links = secrets = 0
    stack = [""]
    while stack:
        rel = stack.pop()
        try:
            with os.scandir(os.path.join(path, rel) if rel else path) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            raise PolicyError(f"cannot read a folder inside: {exc.strerror or exc}") from exc
        for entry in entries:
            child = os.path.join(rel, entry.name) if rel else entry.name
            if entry.is_symlink():
                links += 1
                continue
            if skip_names(entry.name):
                secrets += 1
                continue
            if entry.is_dir(follow_symlinks=False):
                items.append((child, "d"))
                stack.append(child)
            elif entry.is_file(follow_symlinks=False):
                total += entry.stat(follow_symlinks=False).st_size
                items.append((child, "f"))
            else:
                continue
            if len(items) > limits.max_files:
                raise PolicyError(f"more than {limits.max_files} items; refusing (limit in system_access.limits.max_files)")
            if total > limits.max_total_bytes:
                raise PolicyError(f"more than {limits.max_total_bytes // 1_000_000} MB; refusing")
    return items, total, links, secrets


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------


def _size_text(n: int) -> str:
    return f"{n / 1_000_000:.1f} MB" if n >= 1_000_000 else f"{max(1, n // 1000) if n else 0} KB"


def plan(op: str, roots: list[str], limits: Limits, home: str | None = None, **args) -> FilePlan:
    handler = _PLAN.get(op)
    if handler is None:
        raise PolicyError(f"unknown file operation {op!r}")
    return handler(roots, limits, home, dict(args))


def _p_list(roots, limits, home, a):
    real = resolve_confined(a.get("path"), roots, home=home)
    if not os.path.isdir(real):
        raise PolicyError(f"{real} is not a folder")
    return FilePlan("list", a, f"List {real}", f"list {real}", ("list", real), False)


def _p_metadata(roots, limits, home, a):
    real = resolve_confined(a.get("path"), roots, home=home, mode="leaf")
    return FilePlan("metadata", a, f"Info about {real}", f"metadata {real}", ("metadata", real), False)


def _p_read(roots, limits, home, a):
    real = resolve_confined(a.get("path"), roots, home=home)
    if is_sensitive(real):
        raise PolicyError("that file looks like a key or password file; it is never read")
    if not stat.S_ISREG(os.stat(real).st_mode):
        raise PolicyError(f"{real} is not a regular file")
    return FilePlan("read", a, f"Read {real}", f"read {real}", ("read", real), False)


def _p_copy(roots, limits, home, a):
    src = resolve_confined(a.get("src"), roots, home=home, mode="leaf")
    st = _need_regular_or_dir(src, src)
    if is_sensitive(src):
        raise PolicyError("that file looks like a key or password file; it is never copied")
    dst = resolve_confined(a.get("dst"), roots, home=home, mode="new")
    if stat.S_ISDIR(st.st_mode):
        if _is_under(os.path.dirname(dst), src):
            raise PolicyError("a folder cannot be copied into itself")
        items, total, links, secrets = _walk(src, limits)
    else:
        items, total, links, secrets = [("", "f")], st.st_size, 0, 0
        if total > limits.max_total_bytes:
            raise PolicyError("that file is larger than the copy limit")
    extra = f" ({len(items)} items, {_size_text(total)}; {links} link(s) and {secrets} secret file(s) skipped)" if stat.S_ISDIR(st.st_mode) else f" ({_size_text(total)})"
    return FilePlan("copy", a, f"Copy\n  from: {src}\n  to:   {dst}{extra}", f"copy {src} -> {dst}",
                    ("copy", _ident(src), dst), True,
                    {"src": src, "dst": dst, "dir": stat.S_ISDIR(st.st_mode), "files": len(items), "bytes": total})


def _refuse_sensitive_source(src: str, what: str) -> None:
    """A key / password file is never read, copied, zipped, moved, renamed or trashed: moving it to a plain name
    (``.env`` -> ``notes.txt``) would be the way round the read ban."""
    if is_sensitive(src):
        raise PolicyError(f"that file looks like a key or password file; it is never {what}")


def _p_move(roots, limits, home, a):
    src = resolve_confined(a.get("src"), roots, home=home, mode="leaf")
    if is_root(src, roots):
        raise PolicyError("an approved folder itself cannot be moved")
    _refuse_sensitive_source(src, "moved")
    dst = resolve_confined(a.get("dst"), roots, home=home, mode="new")
    if os.path.isdir(src) and not os.path.islink(src) and _is_under(os.path.dirname(dst), src):
        raise PolicyError("a folder cannot be moved into itself")
    return FilePlan("move", a, f"Move\n  from: {src}\n  to:   {dst}", f"move {src} -> {dst}",
                    ("move", _ident(src), dst), True, {"src": src, "dst": dst})


def _p_rename(roots, limits, home, a):
    src = resolve_confined(a.get("src"), roots, home=home, mode="leaf")
    if is_root(src, roots):
        raise PolicyError("an approved folder itself cannot be renamed")
    _refuse_sensitive_source(src, "renamed")
    name = valid_name(a.get("new_name"))
    dst = os.path.join(os.path.dirname(src), name)
    if os.path.lexists(dst):
        raise PolicyError(f"{dst} already exists (nothing is ever overwritten)")
    return FilePlan("rename", a, f"Rename\n  {src}\n  to {name}", f"rename {src} -> {name}",
                    ("rename", _ident(src), dst), True, {"src": src, "dst": dst})


def _p_mkdir(roots, limits, home, a):
    dst = resolve_confined(a.get("path"), roots, home=home, mode="new")
    return FilePlan("mkdir", a, f"Make folder {dst}", f"mkdir {dst}", ("mkdir", dst), True, {"dst": dst})


def _p_zip(roots, limits, home, a):
    src = resolve_confined(a.get("src"), roots, home=home, mode="leaf")
    st = _need_regular_or_dir(src, src)
    if is_sensitive(src):
        raise PolicyError("that file looks like a key or password file; it is never zipped")
    dst = resolve_confined(a.get("dst"), roots, home=home, mode="new")
    if not dst.casefold().endswith(".zip"):
        raise PolicyError("the zip file name must end with .zip")
    if stat.S_ISDIR(st.st_mode):
        items, total, links, secrets = _walk(src, limits)
    else:
        items, total, links, secrets = [("", "f")], st.st_size, 0, 0
        if total > limits.max_total_bytes:
            raise PolicyError("that file is larger than the zip limit")
    return FilePlan("zip", a, f"Zip\n  {src}\n  into {dst} ({len(items)} items, {_size_text(total)}; "
                              f"{links} link(s) and {secrets} secret file(s) skipped)",
                    f"zip {src} -> {dst}", ("zip", _ident(src), dst), True,
                    {"src": src, "dst": dst, "dir": stat.S_ISDIR(st.st_mode)})


def _member_key(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold().rstrip("/")


def _check_zip(zpath: str, limits: Limits) -> list[zipfile.ZipInfo]:
    try:
        archive = zipfile.ZipFile(zpath)
    except (zipfile.BadZipFile, OSError) as exc:
        raise PolicyError("that is not a readable zip file") from exc
    with archive:
        infos = archive.infolist()
        if len(infos) > limits.max_files:
            raise PolicyError(f"the zip holds more than {limits.max_files} items; refusing")
        seen: set[str] = set()
        total = 0
        for info in infos:
            name = info.filename
            if not name or name.startswith("/") or "\\" in name or _has_bad_chars(name):
                raise PolicyError(f"unsafe name inside the zip: {name!r}")
            comps = name.rstrip("/").split("/")
            if any(c in ("", ".", "..") for c in comps):
                raise PolicyError(f"unsafe name inside the zip: {name!r}")
            if any(len(c.encode("utf-8")) > MAX_NAME_BYTES for c in comps):
                raise PolicyError("a name inside the zip is too long")
            mode_type = (info.external_attr >> 16) & 0o170000
            if mode_type not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise PolicyError(f"the zip holds a link or special file ({name!r}); refusing")
            key = _member_key(name)
            if key in seen:
                raise PolicyError(f"the zip holds two names that collide on this disk ({name!r})")
            seen.add(key)
            total += info.file_size
            if info.file_size > 1_000_000 and info.file_size / max(1, info.compress_size) > limits.max_ratio:
                raise PolicyError("the zip is a decompression bomb (extreme compression ratio); refusing")
        if total > limits.max_unzip_bytes:
            raise PolicyError(f"the zip would expand to more than {limits.max_unzip_bytes // 1_000_000} MB; refusing")
    return infos


def _p_unzip(roots, limits, home, a):
    src = resolve_confined(a.get("src"), roots, home=home)
    if not os.path.isfile(src):
        raise PolicyError(f"{src} is not a file")
    dst = resolve_confined(a.get("dst"), roots, home=home, mode="new")
    infos = _check_zip(src, limits)
    total = sum(i.file_size for i in infos)
    return FilePlan("unzip", a, f"Unzip\n  {src}\n  into {dst} ({len(infos)} items, {_size_text(total)})",
                    f"unzip {src} -> {dst}", ("unzip", _ident(src), dst), True,
                    {"src": src, "dst": dst, "files": len(infos), "bytes": total})


def _p_trash(roots, limits, home, a):
    src = resolve_confined(a.get("path"), roots, home=home, mode="leaf")
    if is_root(src, roots):
        raise PolicyError("an approved folder itself cannot be moved to the Trash")
    _refuse_sensitive_source(src, "moved to the Trash")
    _need_regular_or_dir(src, src)
    if os.path.isdir(src):
        _walk(src, Limits(max_files=100_000, max_total_bytes=10**12))
    return FilePlan("trash", a, f"Move to the Trash (Finder, you can put it back)\n  {src}", f"trash {src}",
                    ("trash", _ident(src)), True, {"src": src})


_PLAN = {"list": _p_list, "metadata": _p_metadata, "read": _p_read, "copy": _p_copy, "move": _p_move,
         "rename": _p_rename, "mkdir": _p_mkdir, "zip": _p_zip, "unzip": _p_unzip, "trash": _p_trash}


# ---------------------------------------------------------------------------
# executing
# ---------------------------------------------------------------------------


def execute(
    plan_: FilePlan,
    roots: list[str],
    limits: Limits,
    home: str | None = None,
    *,
    runner: Callable | None = None,
) -> FileOutcome:
    """Do a planned operation. Re-plans first: a changed source, destination or folder is refused."""
    fresh = plan(plan_.op, roots, limits, home, **plan_.args)
    if fresh.fingerprint != plan_.fingerprint:
        raise PolicyError("it changed after it was planned; nothing was done. Ask again.")
    identity = _root_identity(roots)
    ctx = _Ctx(roots, limits, home, runner, identity)
    return _EXEC[plan_.op](fresh, ctx)


@dataclass
class _Ctx:
    roots: list
    limits: Limits
    home: str | None
    runner: Callable | None
    identity: dict

    def still_ok(self) -> bool:
        return _roots_unchanged(self.identity)


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def _kind(mode: int) -> str:
    if stat.S_ISLNK(mode):
        return "link"
    if stat.S_ISDIR(mode):
        return "folder"
    if stat.S_ISREG(mode):
        return "file"
    return "other"


def _x_list(p: FilePlan, c: _Ctx) -> FileOutcome:
    real = p.fingerprint[1]
    try:
        with os.scandir(real) as it:
            names = sorted(it, key=lambda e: e.name.casefold())
    except OSError as exc:
        raise PolicyError(f"cannot list: {exc.strerror or exc}") from exc
    entries = []
    for entry in names[: c.limits.max_list]:
        try:
            st = entry.stat(follow_symlinks=False)
        except OSError:
            continue
        entries.append({"name": entry.name, "kind": _kind(st.st_mode), "size": st.st_size if stat.S_ISREG(st.st_mode) else None,
                        "modified": _iso(st.st_mtime)})
    truncated = len(names) > c.limits.max_list
    return FileOutcome(True, True, f"{len(entries)} item(s) in {real}" + (" (list cut)" if truncated else ""),
                       data={"path": real, "entries": entries, "truncated": truncated, "total": len(names)})


def _x_metadata(p: FilePlan, c: _Ctx) -> FileOutcome:
    real = p.fingerprint[1]
    st = os.lstat(real)
    data = {"path": real, "kind": _kind(st.st_mode), "size": st.st_size, "modified": _iso(st.st_mtime),
            "created": _iso(getattr(st, "st_birthtime", st.st_ctime)), "mode": oct(stat.S_IMODE(st.st_mode)),
            "sensitive_name": is_sensitive(real)}
    return FileOutcome(True, True, f"{data['kind']} {real}, {st.st_size} bytes", data=data)


def _x_read(p: FilePlan, c: _Ctx) -> FileOutcome:
    from . import text_redact

    real = p.fingerprint[1]
    try:
        fd = os.open(real, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    except OSError as exc:
        raise PolicyError(f"cannot open: {exc.strerror or exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PolicyError("not a regular file")
        raw = os.read(fd, c.limits.max_read_bytes + 1)
    finally:
        os.close(fd)
    if b"\x00" in raw[:8192]:
        raise PolicyError("that looks like a binary file; it is not read as text")
    truncated = len(raw) > c.limits.max_read_bytes
    text = text_redact.scrub(raw[: c.limits.max_read_bytes].decode("utf-8", errors="replace"))
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cf"))
    return FileOutcome(True, True, f"read {real} ({len(text)} characters)" + (", cut" if truncated else ""),
                       data={"path": real, "text": text, "truncated": truncated})


def _copy_file(src: str, dst: str) -> int:
    sfd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(sfd)
        if not stat.S_ISREG(st.st_mode):
            raise PolicyError(f"{src} changed and is no longer a regular file")
        dfd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        copied = 0
        try:
            while True:
                chunk = os.read(sfd, CHUNK)
                if not chunk:
                    break
                os.write(dfd, chunk)
                copied += len(chunk)
            os.fchmod(dfd, stat.S_IMODE(st.st_mode) & 0o755 or 0o644)
        finally:
            os.close(dfd)
        os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
        return copied
    finally:
        os.close(sfd)


def _trash_item(path: str, c: _Ctx) -> tuple[bool, str, str | None]:
    """Move ``path`` to the Trash through Finder. Returns (ok, detail, trashed path or None when unconfirmed)."""
    if c.runner is None:
        return False, "no way to reach Finder from here; nothing was moved", None
    if not c.still_ok():
        return False, "the approved folder changed; nothing was moved", None
    try:
        res = c.runner(["osascript", "-e", FINDER_DELETE_SCRIPT, path], 30.0)
    except Exception as exc:  # noqa: BLE001
        return False, f"Finder call failed: {type(exc).__name__}", None
    if not res.ok:
        why = (res.stderr or res.error or "unknown error").strip()[:200]
        return False, f"Finder would not move it to the Trash: {why}", None
    if os.path.lexists(path):
        return False, "Finder said done but the item is still there", None
    answer = (res.stdout or "").strip().splitlines()
    trashed = None
    if answer:
        cand = os.path.realpath(answer[-1].strip()) if os.path.isabs(answer[-1].strip()) else None
        if cand and os.path.lexists(cand) and (".Trash" in cand.split("/") or ".Trashes" in cand.split("/")):
            trashed = cand
    return True, "moved to the Trash", trashed


def _restore(trashed: str, original: str, c: _Ctx) -> tuple[bool, str]:
    if not c.still_ok():
        return False, "the approved folder changed since; not restoring"
    if not os.path.lexists(trashed) or not ({".Trash", ".Trashes"} & set(os.path.realpath(os.path.dirname(trashed)).split("/"))):
        return False, "it is no longer in the Trash; use Finder > Put Back"
    try:
        target = resolve_confined(original, c.roots, home=c.home, mode="new")
    except PolicyError as exc:
        return False, f"cannot put it back: {exc}"
    try:
        os.rename(trashed, target)
    except OSError as exc:
        return False, f"could not put it back: {exc.strerror or exc}"
    return os.path.lexists(target), f"put back at {target}" if os.path.lexists(target) else "move back did not show"


def _undo_trash_created(path: str, what: str, c: _Ctx) -> Callable[[], tuple[bool, str]]:
    def undo() -> tuple[bool, str]:
        try:
            real = resolve_confined(path, c.roots, home=c.home, mode="leaf")
        except PolicyError as exc:
            return False, f"cannot remove the {what}: {exc}"
        ok, detail, _trashed = _trash_item(real, c)
        return ok, f"{what} moved to the Trash" if ok else detail

    return undo


def _x_copy(p: FilePlan, c: _Ctx) -> FileOutcome:
    src, dst, is_dir = p.info["src"], p.info["dst"], p.info["dir"]
    skipped_links = 0
    count = nbytes = 0
    if is_dir:
        items, _total, skipped_links, skipped_secret = _walk(src, c.limits)
        os.mkdir(dst, 0o755)
        for rel, kind in items:
            if not rel:
                continue
            target = os.path.join(dst, rel)
            if kind == "d":
                os.mkdir(target, 0o755)
            else:
                nbytes += _copy_file(os.path.join(src, rel), target)
            count += 1
    else:
        nbytes = _copy_file(src, dst)
        count = 1
        skipped_secret = 0
    ok = os.path.exists(dst) and (is_dir or os.path.getsize(dst) == nbytes)
    evidence = [f"{count} item(s), {nbytes} bytes copied"]
    if skipped_links or skipped_secret:
        evidence.append(f"skipped {skipped_links} link(s) and {skipped_secret} secret-looking file(s)")
    return FileOutcome(ok, ok, f"copied to {dst}" if ok else "the copy did not check out", evidence,
                       data={"dst": dst, "items": count, "bytes": nbytes, "skipped_links": skipped_links},
                       undo=_undo_trash_created(dst, "copy", c) if ok else None,
                       undo_desc=f"move the copy {dst} to the Trash", undo_confirm=True)


def _x_move(p: FilePlan, c: _Ctx) -> FileOutcome:
    src, dst = p.info["src"], p.info["dst"]
    if os.path.lexists(dst):
        raise PolicyError(f"{dst} already exists (nothing is ever overwritten)")
    try:
        os.rename(src, dst)
    except OSError as exc:
        why = "different disk (copy it, then trash the original)" if exc.errno == 18 else (exc.strerror or str(exc))
        return FileOutcome(False, False, f"could not move: {why}")
    ok = os.path.lexists(dst) and not os.path.lexists(src)

    def undo() -> tuple[bool, str]:
        if os.path.lexists(src):
            return False, f"{src} exists again; not moving back over it"
        if not c.still_ok() or not os.path.lexists(dst):
            return False, "cannot move it back: the file is not where I left it"
        try:
            os.rename(dst, src)
        except OSError as exc:
            return False, f"could not move back: {exc.strerror or exc}"
        return os.path.lexists(src), f"moved back to {src}"

    return FileOutcome(ok, ok, f"moved to {dst}" if ok else "the move did not check out",
                       [f"{src} -> {dst}"], {"dst": dst}, undo if ok else None, f"move it back to {src}", False)


def _x_rename(p: FilePlan, c: _Ctx) -> FileOutcome:
    out = _x_move(p, c)
    out.detail = out.detail.replace("moved to", "renamed to")
    out.undo_desc = out.undo_desc.replace("move it back", "rename it back")
    return out


def _x_mkdir(p: FilePlan, c: _Ctx) -> FileOutcome:
    dst = p.info["dst"]
    try:
        os.mkdir(dst, 0o755)
    except OSError as exc:
        return FileOutcome(False, False, f"could not make the folder: {exc.strerror or exc}")
    ok = os.path.isdir(dst)
    return FileOutcome(ok, ok, f"made folder {dst}" if ok else "the folder did not appear", [dst], {"dst": dst},
                       _undo_trash_created(dst, "new folder", c) if ok else None,
                       f"move the new folder {dst} to the Trash", True)


def _x_zip(p: FilePlan, c: _Ctx) -> FileOutcome:
    src, dst, is_dir = p.info["src"], p.info["dst"], p.info["dir"]
    items = _walk(src, c.limits)[0] if is_dir else [("", "f")]
    base = os.path.basename(src)
    count = 0
    with zipfile.ZipFile(dst, "x", zipfile.ZIP_DEFLATED) as archive:
        for rel, kind in items:
            full = os.path.join(src, rel) if rel else src
            arc = unicodedata.normalize("NFC", os.path.join(base, rel) if is_dir else base)
            if full == dst:
                continue
            if kind == "d":
                archive.writestr(arc.rstrip("/") + "/", b"")
                continue
            fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    continue
                info = zipfile.ZipInfo(arc, time.localtime(st.st_mtime)[:6])
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = (stat.S_IFREG | (stat.S_IMODE(st.st_mode) & 0o755)) << 16
                with archive.open(info, "w") as out:
                    while True:
                        chunk = os.read(fd, CHUNK)
                        if not chunk:
                            break
                        out.write(chunk)
                count += 1
            finally:
                os.close(fd)
    ok = zipfile.is_zipfile(dst)
    return FileOutcome(ok, ok, f"zipped {count} file(s) into {dst}" if ok else "the zip did not check out",
                       [f"{os.path.getsize(dst)} bytes"], {"dst": dst, "files": count},
                       _undo_trash_created(dst, "zip file", c) if ok else None,
                       f"move the zip {dst} to the Trash", True)


def _x_unzip(p: FilePlan, c: _Ctx) -> FileOutcome:
    src, dst = p.info["src"], p.info["dst"]
    infos = _check_zip(src, c.limits)
    os.mkdir(dst, 0o755)
    written = 0
    try:
        with zipfile.ZipFile(src) as archive:
            for info in infos:
                target = os.path.join(dst, info.filename.rstrip("/"))
                parent = os.path.dirname(target)
                if info.is_dir():
                    os.makedirs(target, exist_ok=True)
                    if not _is_under(os.path.realpath(target), dst):
                        raise PolicyError("a folder in the zip would land outside the destination")
                    continue
                os.makedirs(parent, exist_ok=True)
                if not _is_under(os.path.realpath(parent), dst):
                    raise PolicyError("a file in the zip would land outside the destination")
                fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
                try:
                    with archive.open(info) as member:
                        while True:
                            chunk = member.read(CHUNK)
                            if not chunk:
                                break
                            written += len(chunk)
                            if written > c.limits.max_unzip_bytes:
                                raise PolicyError("the zip expanded past the size limit; stopped")
                            os.write(fd, chunk)
                finally:
                    os.close(fd)
    except (PolicyError, OSError, zipfile.BadZipFile, RuntimeError) as exc:
        ok, _detail, _t = _trash_item(dst, c)
        reason = str(exc) if isinstance(exc, PolicyError) else f"{type(exc).__name__}"
        return FileOutcome(False, False, f"unzip stopped: {reason}" + ("; the partial folder went to the Trash" if ok else ""))
    return FileOutcome(True, os.path.isdir(dst), f"unzipped {len(infos)} item(s) into {dst}", [f"{written} bytes written"],
                       {"dst": dst, "items": len(infos)}, _undo_trash_created(dst, "unzipped folder", c),
                       f"move the unzipped folder {dst} to the Trash", True)


def _x_trash(p: FilePlan, c: _Ctx) -> FileOutcome:
    src = p.info["src"]
    ok, detail, trashed = _trash_item(src, c)
    if not ok:
        return FileOutcome(False, False, detail)
    if trashed is None:
        return FileOutcome(True, False, "moved out of the folder, but I could not confirm where in the Trash it is; "
                                        "look in the Trash (Finder > Put Back)", [src])
    return FileOutcome(True, True, f"{src} is in the Trash", [f"now at {trashed}"], {"trashed": trashed},
                       lambda: _restore(trashed, src, c), f"put {src} back from the Trash", False)


_EXEC = {"list": _x_list, "metadata": _x_metadata, "read": _x_read, "copy": _x_copy, "move": _x_move,
         "rename": _x_rename, "mkdir": _x_mkdir, "zip": _x_zip, "unzip": _x_unzip, "trash": _x_trash}
