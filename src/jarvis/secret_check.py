"""Optional online check of one stored secret (only when a person asks; never in tests)."""

from __future__ import annotations

from typing import Callable, Mapping

from . import secrets


def online_check(name: str, raw: Mapping | None = None, *, tester: Callable | None = None, **kw) -> tuple[bool, str]:
    """A cheap authenticated call through an existing connection test. Needs the network.

    Email: the read-only IMAP login test. Telegram: ``getMe``. Sarvam and fal have no free
    authenticated call, so they report that honestly instead of spending money.
    """
    secrets._need_name(name)
    raw = raw if isinstance(raw, Mapping) else {}
    if tester is not None:
        return tester(name, raw)
    secret = secrets.get_secret(name, **kw)
    if secret is None:
        return False, f"{name} is not set"
    if name == "TELEGRAM_BOT_TOKEN" or name == str((((raw.get("channels") or {}).get("telegram")) or {}).get("token_env") or ""):
        from .channels.telegram import TelegramChannel

        try:
            TelegramChannel(secret.reveal())._call("getMe", {}, 10.0)
        except Exception as exc:  # noqa: BLE001
            return False, secrets.scrub_text(f"telegram getMe failed: {exc}", secret)
        return True, "Telegram accepted the token (getMe)"
    imap = ((raw.get("email") or {}).get("imap")) or {}
    if name == str(imap.get("password_env") or "JARVIS_EMAIL_PASSWORD") and imap.get("host") and imap.get("username"):
        from . import settings

        ok, message = settings.test_imap(imap["host"], imap.get("port", 993), imap["username"], name)
        return ok, secrets.scrub_text(message, secret)
    return False, "no cheap test exists for this secret (a real call would spend credit); only the shape was checked"
