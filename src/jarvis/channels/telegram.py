"""Telegram channel over the Bot API, standard library only (row 2363).

Long-polls ``getUpdates`` and answers with ``sendMessage``. Default OFF.
The token is read only by variable NAME (``channels.telegram.token_env``,
default ``TELEGRAM_BOT_TOKEN``) from the process env or the gitignored project
``.env``. It sits in the request URL path (that is how the Bot API works), so
this module never logs or raises a URL, and ``repr()`` hides it.

Every call is recorded in ``egress`` (kind ``telegram``, host only: never the token path or the text).
Outbound text is run through the secret scrub (``egress.scrub_outbound``) unless the API host is
loopback. For https the address is validated at connect time and that exact address is dialed
(``egress.PinnedHTTPSHandler``): a name that resolves to a private/loopback/link-local address is
refused unless it is in ``egress.allow_private_hosts`` (a self-hosted Bot API server).

Live behaviour against the real Telegram servers is UNVERIFIED until a real
token exists; tests use a fake server on 127.0.0.1.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from collections.abc import Mapping
from urllib.parse import urlsplit

from .. import egress
from .base import Channel, ChannelError, InboundMessage, load_secret, register_channel_factory

log = logging.getLogger(__name__)

DEFAULT_API_BASE = "https://api.telegram.org"
DEFAULT_TOKEN_ENV = "TELEGRAM_BOT_TOKEN"
MAX_RESPONSE_BYTES = 1_000_000
TELEGRAM_TEXT_LIMIT = 4096
_TOKEN = re.compile(r"^[0-9]{3,}:[A-Za-z0-9_-]{10,}$")
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def _check_base(api_base: str) -> str:
    parts = urlsplit(api_base)
    if parts.scheme == "https" and parts.hostname:
        return api_base.rstrip("/")
    if parts.scheme == "http" and parts.hostname in _LOOPBACK:
        return api_base.rstrip("/")
    raise ChannelError("telegram api_base must be https (plain http is allowed only for localhost)")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """The token is in the URL path: never follow a redirect to another place with it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _make_opener(resolver=None, dialer=None):
    """No redirects, and https goes through the connect-time address check (``egress``)."""
    return urllib.request.build_opener(_NoRedirect, egress.PinnedHTTPSHandler(resolver=resolver, dialer=dialer))


_OPENER = _make_opener()


def _seconds(value, default: int = 25) -> int:
    if isinstance(value, bool) or value is None or isinstance(value, (list, dict, tuple, set)):
        raise ChannelError("telegram poll_timeout_s must be a number of seconds")
    try:
        return int(float(value)) if isinstance(value, (str, float)) else int(value)
    except (TypeError, ValueError, OverflowError):
        raise ChannelError("telegram poll_timeout_s must be a number of seconds") from None


class TelegramChannel(Channel):
    name = "telegram"

    def __init__(self, token: str, *, api_base: str = DEFAULT_API_BASE, poll_timeout_s: int = 25, http_timeout_s: float | None = None,
                 opener=None, resolver=None, dialer=None):
        if not isinstance(token, str) or not _TOKEN.match(token):
            raise ChannelError("telegram token is missing or malformed (expected 123456:ABC...)")
        self._token = token
        self._base = _check_base(api_base)
        self._poll_timeout = max(0, min(50, _seconds(poll_timeout_s)))
        self._http_timeout = float(http_timeout_s) if http_timeout_s else self._poll_timeout + 10.0
        self._offset = 0
        # test seams: a fake ``opener`` or an injected resolver/dialer; the default is the module opener
        self._opener = opener or (_make_opener(resolver, dialer) if (resolver or dialer) else _OPENER)

    def __repr__(self) -> str:
        return "TelegramChannel(token=<hidden>)"

    __str__ = __repr__

    def secret_values(self) -> list[str]:
        return [self._token]

    def _call(self, method: str, payload: dict, timeout: float) -> dict:
        url = f"{self._base}/bot{self._token}/{method}"
        # secrets in the text never leave for a remote host (loopback test servers keep the text)
        data = json.dumps(egress.scrub_payload(self._base, payload)).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        received, ok = 0, False
        try:
            try:
                with self._opener.open(request, timeout=timeout) as response:  # noqa: S310 - scheme checked in _check_base, redirects refused
                    raw = response.read(MAX_RESPONSE_BYTES + 1)
            except urllib.error.HTTPError as exc:
                raise ChannelError(f"telegram {method} failed: HTTP {exc.code}") from None
            except egress.EgressBlocked as exc:
                raise ChannelError(f"telegram {method} refused: {exc}") from None
            except (urllib.error.URLError, OSError) as exc:
                reason = getattr(exc, "reason", None)
                if isinstance(reason, egress.EgressBlocked):
                    raise ChannelError(f"telegram {method} refused: {reason}") from None
                raise ChannelError(f"telegram {method} failed: {type(exc).__name__}") from None
            received = len(raw)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ChannelError(f"telegram {method} failed: response too large")
            try:
                body = json.loads(raw)
            except ValueError:
                raise ChannelError(f"telegram {method} failed: bad response") from None
            if not isinstance(body, dict) or body.get("ok") is not True:
                raise ChannelError(f"telegram {method} failed: not ok")
            ok = True
            return body
        finally:
            egress.record_egress("telegram", self._base, sent=len(data), received=received, purpose=method, ok=ok)

    def poll(self) -> list[InboundMessage]:
        body = self._call(
            "getUpdates",
            {"offset": self._offset, "timeout": self._poll_timeout, "allowed_updates": ["message"]},
            self._http_timeout,
        )
        out: list[InboundMessage] = []
        for update in body.get("result") or []:
            if not isinstance(update, dict) or not isinstance(update.get("update_id"), int):
                continue
            self._offset = max(self._offset, update["update_id"] + 1)  # advance even when skipped
            message = update.get("message")
            if not isinstance(message, dict) or not isinstance(message.get("text"), str):
                continue
            chat = message.get("chat") or {}
            sender = message.get("from") or {}
            if "id" not in chat:
                continue
            out.append(
                InboundMessage(
                    channel=self.name,
                    chat_id=str(chat["id"]),
                    sender_id=str(sender.get("id", "")),
                    text=message["text"],
                    message_id=str(message.get("message_id", "")),
                )
            )
        return out

    def send(self, chat_id: str, text: str) -> None:
        self._call(
            "sendMessage",
            {"chat_id": str(chat_id), "text": str(text)[:TELEGRAM_TEXT_LIMIT], "disable_web_page_preview": True},
            self._http_timeout if self._http_timeout else 20.0,
        )


def build_telegram(section: Mapping | None, env_file=None) -> TelegramChannel | None:
    """Factory: ``None`` unless ``enabled`` is true. Raises ``ChannelError`` naming the missing variable."""
    section = section if isinstance(section, Mapping) else {}
    if section.get("enabled", False) is not True:
        return None
    env_name = str(section.get("token_env") or DEFAULT_TOKEN_ENV)
    token = load_secret(env_name, env_file)
    if not token:
        raise ChannelError(
            f"{env_name} is not set (process environment, macOS Keychain or the project .env); "
            f"run `jarvis secrets set {env_name}`"
        )
    return TelegramChannel(
        token,
        api_base=str(section.get("api_base") or DEFAULT_API_BASE),
        poll_timeout_s=section.get("poll_timeout_s", 25),
    )


register_channel_factory("telegram", build_telegram)
