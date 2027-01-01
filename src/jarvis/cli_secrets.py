"""`jarvis secrets list|set|delete|check|export-names` (row 2397, lane K1). Same shape as cli_mcp.py.

  jarvis secrets list [--config F] [--json]       every known secret: name, feature, set/missing, source (never values)
  jarvis secrets set NAME [--dotenv]              read the value hidden from the terminal (or one line from stdin),
                                                  store it in the macOS Keychain (default) or the project .env (0600)
  jarvis secrets delete NAME [--only keychain|dotenv] [--yes]
  jarvis secrets check [NAME] [--online]          shape check; --online adds one cheap authenticated call
  jarvis secrets export-names [--json]            the names only, for scripts and docs

A value is never an argument (it would sit in shell history and `ps`), is never printed, and a confirmation
says only "stored". Order of lookup: process env, Keychain (service AI-OS), project .env (see secrets.py).

Wiring in cli.py (one line each, next to cli_mcp)::

    from . import cli_secrets          cli_secrets.register(sub)
    if args.cmd in cli_secrets.COMMANDS: return cli_secrets.run(args)
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys

from . import keychain, secret_check, secrets

COMMANDS = frozenset({"secrets"})
_REFUSED_FLAGS = ("--value", "--password", "--token", "--key", "--secret")


def register(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("secrets", help="API keys and passwords: list, set, delete, check (values are never shown)")
    ssub = parser.add_subparsers(dest="secrets_cmd", required=True)

    def common(p, config=False):
        p.add_argument("--env-file", default=None, help="the project .env to use (default: the AI-Jarvis folder's .env)")
        if config:
            p.add_argument("--config", default="config/jarvis.yaml")
        p.add_argument("--json", action="store_true")

    lst = ssub.add_parser("list", help="every known secret with status and source (never values)")
    common(lst, config=True)

    st = ssub.add_parser("set", help="store one secret (typed hidden, never an argument)")
    st.add_argument("name")
    st.add_argument("--dotenv", action="store_true", help="store in the project .env (0600) instead of the Keychain")
    st.add_argument("--env-file", default=None)
    # Hidden on purpose: a value on the command line is refused with a message that does not echo it.
    st.add_argument("extra", nargs="*", help=argparse.SUPPRESS)
    for flag in _REFUSED_FLAGS:
        st.add_argument(flag, dest="refused", nargs="?", const="", default=None, help=argparse.SUPPRESS)

    de = ssub.add_parser("delete", help="remove a secret from the Keychain and the project .env")
    de.add_argument("name")
    de.add_argument("--only", choices=("keychain", "dotenv"), default=None)
    de.add_argument("--yes", action="store_true", help="do not ask")
    de.add_argument("--env-file", default=None)

    ck = ssub.add_parser("check", help="is it set, and does it look right (add --online for one real call)")
    ck.add_argument("name", nargs="?")
    ck.add_argument("--online", action="store_true", help="make one cheap authenticated call (needs the network)")
    common(ck, config=True)

    ex = ssub.add_parser("export-names", help="the names only")
    ex.add_argument("--config", default="config/jarvis.yaml")
    ex.add_argument("--env-file", default=None)
    ex.add_argument("--json", action="store_true")


def main(argv: list[str], **deps) -> int:
    """Parse ``argv`` (starting with ``secrets``) and run. Used by tests; the CLI goes through register/run."""
    parser = argparse.ArgumentParser(prog="jarvis")
    sub = parser.add_subparsers(dest="cmd", required=True)
    register(sub)
    return run(parser.parse_args(argv), **deps)


def _raw(args) -> dict:
    path = getattr(args, "config", None)
    if not path:
        return {}
    try:
        from .config import JarvisConfig

        return dict(JarvisConfig.load(path).raw)
    except Exception:  # noqa: BLE001 - a broken config must not hide the secrets list
        try:
            import yaml

            with open(path, encoding="utf-8") as handle:
                data = yaml.safe_load(handle)
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            return {}


def _default_reader(prompt: str) -> str:
    if sys.stdin.isatty():
        return getpass.getpass(prompt)
    return sys.stdin.readline().rstrip("\r\n")


def run(args, *, backend=None, env_file=None, environ=None, read_value=None, online_tester=None) -> int:
    store = backend if backend is not None else keychain.default_backend()
    path = env_file if env_file is not None else (getattr(args, "env_file", None) or None)
    environ = os.environ if environ is None else environ
    resolver = {"env": environ, "backend": store, "env_file": path if path is not None else None}
    cmd = args.secrets_cmd

    if cmd == "list":
        return _list(args, resolver)
    if cmd == "set":
        return _set(args, store, path, environ, read_value or _default_reader)
    if cmd == "delete":
        return _delete(args, store, path, environ)
    if cmd == "check":
        return _check(args, resolver, online_tester)
    if cmd == "export-names":
        names = secrets.export_names(_raw(args))
        if args.json:
            print(json.dumps({"names": names}, indent=2))
        else:
            print("\n".join(names))
        return 0
    return 2


def _list(args, resolver) -> int:
    rows = secrets.list_rows(_raw(args), **resolver)
    if args.json:
        print(json.dumps({"secrets": rows}, indent=2))
        return 0
    print(f"{'NAME':<24} {'STATUS':<8} {'SOURCE':<9} FEATURE")
    for r in rows:
        print(f"{r['name']:<24} {r['status']:<8} {r['source']:<9} {r['feature']}")
    print("\nValues are never shown. Set one with: jarvis secrets set NAME")
    return 0


def _set(args, store, path, environ, read_value) -> int:
    name = args.name
    if args.extra or args.refused is not None:
        print("error: a secret value is never given on the command line (it would stay in your shell history). "
              f"Run `jarvis secrets set {name if secrets.valid_name(name) else 'NAME'}` and type it when asked.",
              file=sys.stderr)
        return 2
    if not secrets.valid_name(name):
        print("error: the name must be letters, digits and underscore only (like FAL_KEY)", file=sys.stderr)
        return 2
    value = read_value(f"Value for {name} (hidden, not saved in history): ")
    value = value.strip() if isinstance(value, str) else ""
    if not value:
        print("error: nothing entered; nothing stored", file=sys.stderr)
        return 1
    ok, why = secrets.check_shape(name, value)
    if not ok and ("line break" in why or "empty" in why):
        print(f"error: not stored: {why}", file=sys.stderr)
        return 1
    try:
        if args.dotenv:
            target = secrets.write_dotenv(name, value, path)
            where = f"the project .env ({target.name}, mode 600)"
        else:
            store.add(keychain.KEYCHAIN_SERVICE, name, value)
            where = f"the macOS Keychain (service {keychain.KEYCHAIN_SERVICE})"
    except (secrets.SecretError, keychain.KeychainError) as exc:
        print(f"error: could not store {name}: {secrets.scrub_text(str(exc), value)}", file=sys.stderr)
        return 1
    print(f"stored {name} in {where}")
    if not ok:
        print(f"warning: {why}. Stored anyway; run `jarvis secrets check {name}` after you confirm the value.")
    if str(environ.get(name) or "").strip():
        print(f"note: {name} is also exported in your environment, and the environment wins over what you just stored.")
    if args.dotenv:
        for _kind, message in secrets.dotenv_problems(path):
            print(f"warning: {message}")
    return 0


def _delete(args, store, path, environ) -> int:
    name = args.name
    if not secrets.valid_name(name):
        print("error: the name must be letters, digits and underscore only", file=sys.stderr)
        return 2
    if not args.yes:
        if not sys.stdin.isatty():
            print(f"error: not deleted. Add --yes to delete {name} without a terminal prompt.", file=sys.stderr)
            return 2
        answer = input(f"Delete {name} from the {args.only or 'Keychain and the project .env'}? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("cancelled; nothing deleted")
            return 1
    removed: list[str] = []
    try:
        if args.only in (None, "keychain") and store.contains(keychain.KEYCHAIN_SERVICE, name):
            store.delete(keychain.KEYCHAIN_SERVICE, name)
            removed.append("the macOS Keychain")
        if args.only in (None, "dotenv") and secrets.remove_dotenv(name, path):
            removed.append("the project .env")
    except (secrets.SecretError, keychain.KeychainError) as exc:
        print(f"error: could not delete {name}: {exc}", file=sys.stderr)
        return 1
    print(f"deleted {name} from " + " and ".join(removed) if removed else f"nothing to delete: {name} is not in the Keychain or the project .env")
    if str(environ.get(name) or "").strip():
        print(f"note: {name} is still exported in your environment; unset it in that shell.")
    return 0


def _check(args, resolver, online_tester) -> int:
    raw = _raw(args)
    names = [args.name] if args.name else secrets.export_names(raw)
    if args.name and not secrets.valid_name(args.name):
        print("error: the name must be letters, digits and underscore only", file=sys.stderr)
        return 2
    rows, failed = [], False
    for name in names:
        found, source = secrets.resolve(name, **resolver)
        row = {"name": name, "source": source, "result": "missing", "message": "not set in the environment, Keychain or project .env"}
        if found is not None:
            ok, why = secrets.check_shape(name, found)
            row["result"] = "ok" if ok else "bad-shape"
            row["message"] = "looks right" if ok else why
            if not ok:
                failed = True
            if args.online and ok:
                try:
                    good, note = secret_check.online_check(name, raw, tester=online_tester, **resolver)
                except Exception as exc:  # noqa: BLE001
                    good, note = False, secrets.scrub_text(f"{type(exc).__name__}: {exc}", found)
                row["online"] = {"ok": good, "message": secrets.scrub_text(note, found)}
                failed = failed or not good
        elif args.name:
            failed = True
        rows.append(row)
    if args.json:
        print(json.dumps({"secrets": rows}, indent=2))
    else:
        for r in rows:
            line = f"{r['name']:<24} {r['result']:<9} {r['source']:<9} {r['message']}"
            if "online" in r:
                line += f"  [online: {'ok' if r['online']['ok'] else 'FAILED'}: {r['online']['message']}]"
            print(line)
    return 1 if failed else 0
