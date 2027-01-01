#!/usr/bin/env python
"""Live verification of the Telegram channel token (P2-02).

    .venv/bin/python scripts/verify_telegram_live.py --i-have-approval
    .venv/bin/python scripts/verify_telegram_live.py --i-have-approval --online

The script refuses to run unless --i-have-approval is passed. It reads the
token by the env NAME in ``channels.telegram.token_env`` (default
TELEGRAM_BOT_TOKEN) through ``jarvis.secrets`` (env -> macOS Keychain ->
project .env) and prints the NAME and STATE only - never the token, a length
or a prefix.

Without --online nothing is sent: it reports the channel flag, the token NAME,
its presence/source and shape. With --online it calls the Bot API ``getMe``
through the app's TelegramChannel (no redirects, egress guard, secret scrub)
and reports ok/failed only.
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
DEFAULT_TOKEN_ENV = "TELEGRAM_BOT_TOKEN"
DEFAULT_API_BASE = "https://api.telegram.org"

REFUSAL = (
    "verify-telegram-live: refused - this script reads the real bot token and, with --online, "
    "sends it to Telegram. Re-run with --i-have-approval only after Dipesh or Mira approved the "
    "live check (P2-02)."
)

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_REFUSED = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify the Telegram bot token by env NAME. Prints NAMEs and STATEs only.",
    )
    parser.add_argument(
        GUARD_FLAG,
        action="store_true",
        help="confirm that a person approved this live check (required)",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="call the Bot API getMe through the app channel (no message is sent)",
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


def default_channel(token: str, section: Mapping):
    """The app's own channel: egress guard, no redirects, token hidden in repr."""
    from jarvis.channels.telegram import TelegramChannel

    return TelegramChannel(token, api_base=str(section.get("api_base") or DEFAULT_API_BASE))


def main(
    argv=None,
    *,
    raw=None,
    resolver: Callable | None = None,
    channel_factory: Callable | None = None,
    out=None,
    err=None,
) -> int:
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    args = build_parser().parse_args(argv)

    if not args.i_have_approval:
        print(REFUSAL, file=err)
        return EXIT_REFUSED

    print("verify-telegram-live: approval flag present", file=out)
    if raw is None:
        try:
            raw = load_raw(args.config, user_config=not args.no_user_config)
        except Exception as exc:  # noqa: BLE001 - a bad config is a clean failure, not a traceback
            message = secrets_mod.scrub_text(f"{type(exc).__name__}: {exc}")
            print(f"cannot load config: {message}", file=err)
            return EXIT_FAIL
    override = "" if args.no_user_config else " (user override merged)"
    print(f"config: {args.config}{override}", file=out)

    channels = raw.get("channels") if isinstance(raw, Mapping) else None
    section = channels.get("telegram") if isinstance(channels, Mapping) else None
    section = dict(section) if isinstance(section, Mapping) else {}
    enabled = section.get("enabled", False) is True
    print(f"channel: telegram enabled={'yes' if enabled else 'no'}", file=out)

    token_env = str(section.get("token_env") or DEFAULT_TOKEN_ENV)
    if not secrets_mod.valid_name(token_env):
        print(
            "token env: invalid NAME at channels.telegram.token_env (use an env var NAME such as "
            "TELEGRAM_BOT_TOKEN; the value was not printed)",
            file=out,
        )
        return EXIT_FAIL

    origin = "channels.telegram.token_env" if section.get("token_env") else "default"
    print(f"token env: {token_env} ({origin})", file=out)

    resolver = resolver or secrets_mod.resolve
    try:
        secret, source = resolver(token_env)
    except Exception as exc:  # noqa: BLE001 - never let a lookup crash the report
        print(f"token: error - lookup failed: {type(exc).__name__}", file=out)
        return EXIT_FAIL

    if secret is None:
        print(f"token: missing (no env, Keychain or project .env entry for {token_env})", file=out)
        if enabled:
            print(f"channel is enabled but {token_env} is missing: it will not start", file=out)
        return EXIT_FAIL

    shape_ok, shape_note = secrets_mod.check_shape("TELEGRAM_BOT_TOKEN", secret)
    print(f"token: set ({source}), shape {'ok' if shape_ok else 'bad'}", file=out)
    if not shape_ok:
        print(f"token shape: {shape_note}", file=out)
        return EXIT_FAIL

    if not args.online:
        print("live: skipped (pass --online after approval; nothing was sent)", file=out)
        return EXIT_OK

    channel_factory = channel_factory or default_channel
    try:
        channel = channel_factory(secret.reveal(), section)
        channel._call("getMe", {}, 10.0)
    except Exception as exc:  # noqa: BLE001 - the message is scrubbed before printing
        message = secrets_mod.scrub_text(f"{type(exc).__name__}: {exc}", secret)
        print(f"live: getMe FAILED - {message}", file=out)
        return EXIT_FAIL
    print("live: getMe ok - Telegram accepted the token", file=out)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
