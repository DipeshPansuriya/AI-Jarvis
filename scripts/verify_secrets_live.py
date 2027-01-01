#!/usr/bin/env python
"""Live verification of every secret the app knows (P2-02).

    .venv/bin/python scripts/verify_secrets_live.py --i-have-approval
    .venv/bin/python scripts/verify_secrets_live.py --i-have-approval --online
    .venv/bin/python scripts/verify_secrets_live.py --i-have-approval --names TELEGRAM_BOT_TOKEN

The script refuses to run unless --i-have-approval is passed: it reads real
secrets and, with --online, uses them against the real service. It prints
secret NAMES and STATES only - never a value, a length or a prefix. Every key
is addressed by the env NAME the config points at and resolved through
``jarvis.secrets`` (env -> macOS Keychain -> project .env).

Without --online it checks presence and shape locally (no connection).
With --online it makes the cheap authenticated calls that exist: Telegram
``getMe`` and a read-only IMAP login. Sarvam and fal have no free
authenticated call, so they are reported as skipped, never guessed.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from jarvis import secrets as secrets_mod  # noqa: E402
from jarvis.config import JarvisConfig  # noqa: E402

GUARD_FLAG = "--i-have-approval"
DEFAULT_CONFIG = REPO_ROOT / "config" / "jarvis.yaml"
DEFAULT_API_BASE = "https://api.telegram.org"

REFUSAL = (
    "verify-secrets-live: refused - this script reads real secrets and, with --online, sends them "
    "to Telegram/IMAP. Re-run with --i-have-approval only after Dipesh or Mira approved the live "
    "check (P2-02)."
)

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_REFUSED = 2


def _display(name) -> str:
    """A NAME safe to print: control characters replaced, capped at 64 characters."""
    text = "".join(ch if ch.isprintable() else "?" for ch in str(name))
    return text[:64] + ("..." if len(text) > 64 else "")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify the secrets the config names. Prints NAMEs and STATEs only, never a value.",
    )
    parser.add_argument(
        GUARD_FLAG,
        action="store_true",
        help="confirm that a person approved this live check (required)",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="also make the cheap authenticated calls (Telegram getMe, read-only IMAP login)",
    )
    parser.add_argument(
        "--names",
        nargs="+",
        metavar="NAME",
        default=None,
        help="check only these secret NAMEs (default: every name the config references plus the registry)",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help=f"config file (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--no-user-config",
        action="store_true",
        help="do not merge ~/.jarvis/config.yaml over the shipped config",
    )
    return parser


def load_raw(path: str, *, user_config: bool = True):
    """The merged config mapping. Only called after the approval guard."""
    return JarvisConfig.load(path, user_config=user_config).raw


def _imap_sections(raw) -> list[dict]:
    """Every configured IMAP mailbox with a host+username: legacy `email.imap` and enabled `accounts`."""
    email = raw.get("email") if isinstance(raw, Mapping) else None
    if not isinstance(email, Mapping):
        return []
    found: list[dict] = []
    legacy = email.get("imap")
    if isinstance(legacy, Mapping):
        found.append(dict(legacy))
    for item in email.get("accounts") or []:
        if not isinstance(item, Mapping):
            continue
        if str(item.get("backend") or "imap").lower() != "imap":
            continue
        if item.get("enabled", True) is not True:
            continue
        imap = item.get("imap")
        if isinstance(imap, Mapping):
            found.append(dict(imap))
    return [
        imap
        for imap in found
        if str(imap.get("host") or "").strip() and str(imap.get("username") or "").strip()
    ]


def online_targets(raw) -> dict[str, dict]:
    """Secret NAME -> what can be tested live. Holds config sections only, never a value."""
    targets: dict[str, dict] = {}
    channels = raw.get("channels") if isinstance(raw, Mapping) else None
    telegram = channels.get("telegram") if isinstance(channels, Mapping) else None
    telegram = dict(telegram) if isinstance(telegram, Mapping) else {}
    token_env = str(telegram.get("token_env") or "TELEGRAM_BOT_TOKEN")
    if secrets_mod.valid_name(token_env):
        targets[token_env] = {"kind": "telegram", "section": telegram}
    for imap in _imap_sections(raw):
        name = str(imap.get("password_env") or "JARVIS_EMAIL_PASSWORD")
        if secrets_mod.valid_name(name):
            targets.setdefault(name, {"kind": "imap", "imap": imap})
    return targets


def collect_rows(names, resolver=None, shape_names: Mapping | None = None) -> list[dict]:
    """One row per NAME: state/source/shape. The Secret stays in the row for the optional live call.

    ``shape_names`` maps a custom NAME (a user's token_env/password_env) to the registry
    NAME whose shape applies, so a renamed key is still checked as the right kind.
    """
    resolver = resolver or secrets_mod.resolve
    shape_names = shape_names or {}
    rows: list[dict] = []
    for name in names:
        if not secrets_mod.valid_name(name):
            rows.append(
                {
                    "name": _display(name),
                    "state": "invalid-name",
                    "source": "-",
                    "shape": "-",
                    "note": "not a valid NAME (letters, digits, underscore; max 64); it was not read",
                    "secret": None,
                }
            )
            continue
        try:
            secret, source = resolver(name)
        except Exception as exc:  # noqa: BLE001 - a failed lookup must not stop the other rows
            rows.append(
                {
                    "name": name,
                    "state": "error",
                    "source": "-",
                    "shape": "-",
                    "note": f"lookup failed: {type(exc).__name__}",
                    "secret": None,
                }
            )
            continue
        if secret is None:
            rows.append(
                {
                    "name": name,
                    "state": "missing",
                    "source": source or "missing",
                    "shape": "-",
                    "note": "",
                    "secret": None,
                }
            )
            continue
        ok, note = secrets_mod.check_shape(shape_names.get(name, name), secret)
        rows.append(
            {
                "name": name,
                "state": "set",
                "source": source or "?",
                "shape": "ok" if ok else "bad",
                "note": "" if ok else note,
                "secret": secret,
            }
        )
    return rows


def render_rows(rows: list[dict]) -> list[str]:
    """The plain table: NAME, STATE, SOURCE, SHAPE (never a value)."""
    width = max([len("NAME")] + [len(row["name"]) for row in rows])
    lines = [f"{'NAME':<{width}}  {'STATE':<12}  {'SOURCE':<8}  SHAPE"]
    for row in rows:
        lines.append(f"{row['name']:<{width}}  {row['state']:<12}  {row['source']:<8}  {row['shape']}")
        if row["note"]:
            lines.append(f"{'':<{width}}  note: {row['note']}")
    return lines


def _default_telegram_check(name: str, section: Mapping, secret) -> tuple[bool, str]:
    """Telegram getMe: the one free authenticated call that proves the token works."""
    from jarvis.channels.telegram import TelegramChannel

    try:
        channel = TelegramChannel(
            secret.reveal(), api_base=str(section.get("api_base") or DEFAULT_API_BASE)
        )
        channel._call("getMe", {}, 10.0)
    except Exception as exc:  # noqa: BLE001 - report the type, never the URL or the token
        return False, f"telegram getMe failed: {type(exc).__name__}: {exc}"
    return True, "Telegram accepted the token (getMe)"


def _default_imap_check(imap: Mapping, name: str, secret) -> tuple[bool, str]:
    """The read-only IMAP login from settings (connect, LOGIN, SELECT readonly, LOGOUT)."""
    from jarvis import settings

    return settings.test_imap(
        str(imap.get("host") or ""),
        imap.get("port", 993),
        str(imap.get("username") or ""),
        name,
    )


def _run_online(target: Mapping, name: str, secret, telegram_check: Callable, imap_check: Callable) -> tuple[bool, str]:
    try:
        if target.get("kind") == "telegram":
            ok, message = telegram_check(name, target.get("section") or {}, secret)
        else:
            ok, message = imap_check(target.get("imap") or {}, name, secret)
    except Exception as exc:  # noqa: BLE001 - a broken check is a failed check, not a crash
        ok, message = False, f"check raised {type(exc).__name__}"
    return ok, secrets_mod.scrub_text(str(message), secret)


def main(
    argv=None,
    *,
    raw=None,
    resolver: Callable | None = None,
    telegram_check: Callable | None = None,
    imap_check: Callable | None = None,
    out=None,
    err=None,
) -> int:
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    args = build_parser().parse_args(argv)

    if not args.i_have_approval:
        print(REFUSAL, file=err)
        return EXIT_REFUSED

    print("verify-secrets-live: approval flag present", file=out)
    if raw is None:
        try:
            raw = load_raw(args.config, user_config=not args.no_user_config)
        except Exception as exc:  # noqa: BLE001 - a bad config is a clean failure, not a traceback
            message = secrets_mod.scrub_text(f"{type(exc).__name__}: {exc}")
            print(f"cannot load config: {message}", file=err)
            return EXIT_FAIL
    override = "" if args.no_user_config else " (user override merged)"
    print(f"config: {args.config}{override}", file=out)

    names = sorted(set(args.names)) if args.names else secrets_mod.export_names(raw)
    targets = online_targets(raw)
    shape_names = {
        name: ("TELEGRAM_BOT_TOKEN" if target["kind"] == "telegram" else "JARVIS_EMAIL_PASSWORD")
        for name, target in targets.items()
    }
    rows = collect_rows(names, resolver, shape_names)
    print("secrets: NAMEs and STATEs only; a value is never printed", file=out)
    for line in render_rows(rows):
        print(line, file=out)

    online_failed: list[str] = []
    if not args.online:
        print("online: skipped (pass --online after approval; presence and shape only)", file=out)
    else:
        telegram_check = telegram_check or _default_telegram_check
        imap_check = imap_check or _default_imap_check
        print("online: cheap authenticated calls only", file=out)
        checked = 0
        for row in rows:
            if row["state"] != "set":
                continue
            target = targets.get(row["name"])
            if target is None:
                print(f"  {row['name']}: skipped (no cheap authenticated call exists)", file=out)
                continue
            checked += 1
            ok, message = _run_online(target, row["name"], row["secret"], telegram_check, imap_check)
            row["online"] = ok
            print(f"  {row['name']}: {'ok' if ok else 'FAILED'} - {message}", file=out)
            if not ok:
                online_failed.append(row["name"])
        if checked == 0:
            print("  no set secret has a cheap live check", file=out)

    missing = [row["name"] for row in rows if row["state"] == "missing"]
    broken = [
        row["name"]
        for row in rows
        if row["state"] in ("invalid-name", "error") or row["shape"] == "bad"
    ]
    set_count = sum(1 for row in rows if row["state"] == "set")
    summary = f"summary: {set_count} set, {len(missing)} missing, {len(broken)} invalid/error/bad shape"
    if args.online:
        summary += f", {len(online_failed)} online failed"
    print(summary, file=out)
    if missing:
        print("missing: " + ", ".join(missing), file=out)
    if broken:
        print("needs attention: " + ", ".join(broken), file=out)
    if online_failed:
        print("online failed: " + ", ".join(online_failed), file=out)

    return EXIT_OK if not (missing or broken or online_failed) else EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
