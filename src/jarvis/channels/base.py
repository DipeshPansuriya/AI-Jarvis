"""Channel interface: reach Jarvis from a phone or chat app (row 2363, crosscheck item 8).

A *channel* is a small transport adapter. It knows how to ``poll`` for inbound
text and ``send`` a reply, nothing else. Everything that makes it safe lives in
``ChannelGateway`` once, so every future channel gets it for free:

* allowlist of chat ids (an EMPTY list rejects everyone; rejected chats get
  no reply at all, so the bot does not confirm it exists),
* inbound size cap, per-chat rate limit (one notice, then silence),
* output scrubbed with ``text_redact.scrub`` (including the channel's own
  secret values) and capped,
* answers come from ``llm_responder``: a read-only view of the tool registry,
  narrowed to a config allowlist. A tool not flagged ``read_only`` can never
  be reached from a channel, whatever the config says.

How to add a channel (Slack, Discord, WhatsApp, Matrix ...) without touching
core code:

1. Create ``channels/<name>.py`` with a ``Channel`` subclass implementing
   ``poll()`` (block up to a few seconds, return a list of ``InboundMessage``,
   ``[]`` on timeout) and ``send(chat_id, text)``. Raise ``ChannelError`` with
   NO secret in the message. Return the secret values from ``secret_values()``
   so replies can never leak them.
2. Add a factory ``build_<name>(section, env_file=None)`` that returns ``None``
   when ``enabled`` is not true, reads its token with ``load_secret(NAME, env_file)``
   (env var NAME in config, value only in the process env or the gitignored
   project ``.env``) and raises ``ChannelError`` naming the missing variable.
3. Call ``register_channel_factory("<name>", build_<name>)`` at import time and
   add the module to ``_BUILTIN_MODULES`` below (or import it from your own
   package before ``build_channels``).
4. Add a ``channels.<name>:`` section to config (default ``enabled: false``,
   ``allowed_chat_ids: []``) and tests against a fake local server.

Only Telegram is implemented. The patterns follow OpenJarvis (Apache-2.0)
channels; this is a fresh, smaller implementation.
"""

from __future__ import annotations

import importlib
import logging
import os
import re
import stat
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .. import secrets
from ..text_redact import scrub
from ..tool_guard import RateLimiter

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")  # always fullmatch: `$` accepts a trailing newline
_BUILTIN_MODULES = ("jarvis.channels.telegram",)

TOO_LONG_NOTICE = "That message is too long (max {n} characters). Please send a shorter one."
SLOW_DOWN_NOTICE = "Slow down a little: too many messages. Try again in a minute."
FAILURE_NOTICE = "Sorry, something went wrong. Please try again."


class ChannelError(RuntimeError):
    """Transport failure. The message must never contain a secret."""


@dataclass(frozen=True)
class InboundMessage:
    channel: str
    chat_id: str
    sender_id: str
    text: str
    message_id: str = ""


class Channel(ABC):
    name = "channel"

    @abstractmethod
    def poll(self) -> list[InboundMessage]:
        """Wait up to a few seconds for new messages; ``[]`` on timeout."""

    @abstractmethod
    def send(self, chat_id: str, text: str) -> None:
        """Send one text reply to ``chat_id``."""

    def secret_values(self) -> list[str]:
        """Secret strings that must never appear in an outgoing reply."""
        return []

    def close(self) -> None:  # pragma: no cover - default no-op
        return None


# ---------------------------------------------------------------- secrets


def load_secret(name: str, env_file: str | Path | None = None) -> str | None:
    """Read secret ``name``: process env, then the macOS Keychain (service AI-OS), then the project ``.env``.

    One resolver for the whole app (``jarvis.secrets``, row 2397). Only the variable NAME is ever
    logged. A ``.env`` readable by other users produces a warning (the value is not shown).
    """
    try:
        found = secrets.get_secret(name, env_file=env_file)
    except secrets.SecretError:
        raise ChannelError("invalid environment variable name") from None
    return found.reveal() if found is not None else None


# ---------------------------------------------------------------- policy + gateway


@dataclass
class ChannelPolicy:
    allowed_chat_ids: frozenset = frozenset()
    #: optional: when non-empty, only these sender ids may drive the bot (a group chat id alone admits every member)
    allowed_sender_ids: frozenset = frozenset()
    per_chat_per_min: int = 6
    max_message_chars: int = 1000
    max_reply_chars: int = 3500
    clock: Callable[[], float] = time.monotonic

    @classmethod
    def from_config(cls, section: Mapping | None, clock: Callable[[], float] = time.monotonic) -> "ChannelPolicy":
        section = section if isinstance(section, Mapping) else {}

        def num(key, default, low):
            value = section.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return default
            return max(low, int(value))

        ids = section.get("allowed_chat_ids") or []
        ids = ids if isinstance(ids, (list, tuple)) else []
        senders = section.get("allowed_sender_ids") or []
        senders = senders if isinstance(senders, (list, tuple)) else []
        return cls(
            allowed_chat_ids=frozenset(str(i) for i in ids),
            allowed_sender_ids=frozenset(str(i) for i in senders),
            per_chat_per_min=num("per_chat_per_min", 6, 1),
            max_message_chars=num("max_message_chars", 1000, 10),
            max_reply_chars=num("max_reply_chars", 3500, 50),
            clock=clock,
        )


class ChannelGateway:
    def __init__(self, channel: Channel, responder: Callable[[InboundMessage], str], policy: ChannelPolicy):
        self.channel = channel
        self.responder = responder
        self.policy = policy
        self._limiters: dict[str, RateLimiter] = {}
        self._warned: set[str] = set()

    def _limiter(self, chat_id: str) -> RateLimiter:
        limiter = self._limiters.get(chat_id)
        if limiter is None:  # only allowlisted chats get here, so this stays small
            limiter = RateLimiter(global_per_window=self.policy.per_chat_per_min, window_s=60.0, clock=self.policy.clock)
            self._limiters[chat_id] = limiter
        return limiter

    def _deliver(self, chat_id: str, text: str) -> None:
        text = scrub(text, self.channel.secret_values())
        cap = self.policy.max_reply_chars
        if len(text) > cap:
            text = text[:cap] + "\n[truncated]"
        try:
            self.channel.send(chat_id, text)
        except ChannelError as exc:
            log.warning("%s send failed: %s", self.channel.name, exc)
        except Exception as exc:  # noqa: BLE001
            log.warning("%s send failed (%s)", self.channel.name, type(exc).__name__)

    def handle(self, message: InboundMessage) -> str | None:
        """Process one message. Returns the reply text, or None if ignored/rejected."""
        chat = str(message.chat_id)
        if chat not in self.policy.allowed_chat_ids:  # empty allowlist = nobody
            log.warning("%s: message from a chat that is not on the allowlist was ignored", self.channel.name)
            return None
        senders = self.policy.allowed_sender_ids
        if senders and str(message.sender_id) not in senders:
            log.warning("%s: message from a sender that is not on the sender allowlist was ignored", self.channel.name)
            return None
        # the limiter runs first so an oversize message cannot be used to make the bot spam notices
        if self._limiter(chat).check("message") is not None:
            if chat not in self._warned:
                self._warned.add(chat)
                self._deliver(chat, SLOW_DOWN_NOTICE)
            return None
        self._warned.discard(chat)
        if len(message.text) > self.policy.max_message_chars:
            self._deliver(chat, TOO_LONG_NOTICE.format(n=self.policy.max_message_chars))
            return None
        try:
            reply = str(self.responder(message) or "")
        except Exception as exc:  # noqa: BLE001 - never echo the error text
            log.warning("%s responder failed (%s)", self.channel.name, type(exc).__name__)
            reply = FAILURE_NOTICE
        if not reply.strip():
            reply = FAILURE_NOTICE
        self._deliver(chat, reply)
        return scrub(reply, self.channel.secret_values())[: self.policy.max_reply_chars]

    def poll_once(self) -> int:
        try:
            messages = self.channel.poll()
        except ChannelError as exc:
            log.warning("%s poll failed: %s", self.channel.name, exc)
            return 0
        for message in messages:
            self.handle(message)
        return len(messages)

    def run(self, stop: threading.Event, idle_sleep_s: float = 1.0) -> None:
        """Poll until ``stop`` is set; sleeps (interruptibly) after an empty or failed poll."""
        failures = 0
        while not stop.is_set():
            try:
                messages = self.channel.poll()
            except ChannelError as exc:
                failures += 1
                log.warning("%s poll failed: %s", self.channel.name, exc)
                stop.wait(min(60.0, idle_sleep_s * (2 ** min(failures, 6))))
                continue
            failures = 0
            for message in messages:
                self.handle(message)
            if not messages:
                stop.wait(idle_sleep_s)


# ---------------------------------------------------------------- responder


def llm_responder(llm, registry, system_prompt: str, allow_tools=None, max_iterations: int = 3, timeout_s: float = 90.0):
    """Answer with the LLM using ONLY read-only tools (``registry.read_only_view(allow_tools)``)."""
    from ..stages.base import ChatMessage
    from ..tools import run_tool_loop

    view = registry.read_only_view(allow=allow_tools if allow_tools is not None else [])

    def respond(message: InboundMessage) -> str:
        messages = [
            ChatMessage(role="system", content=system_prompt or "You are a concise assistant."),
            ChatMessage(role="user", content=message.text),
        ]
        reply, _ = run_tool_loop(llm, view, messages, max_iterations=max_iterations, deadline=time.monotonic() + timeout_s)
        return reply.text

    return respond


# ---------------------------------------------------------------- factory registry

#: name -> factory(section: dict, env_file=None) -> Channel | None
CHANNEL_FACTORIES: dict[str, Callable] = {}


def register_channel_factory(name: str, factory: Callable) -> None:
    CHANNEL_FACTORIES[str(name)] = factory


def build_channels(app_cfg: Mapping | None, env_file: str | Path | None = None) -> list[Channel]:
    """Channels switched on in ``app_cfg['channels']``. Nothing is started; default config builds none."""
    for module in _BUILTIN_MODULES:
        try:
            importlib.import_module(module)
        except ImportError:  # pragma: no cover
            log.warning("channel module %s is unavailable", module)
    if isinstance(app_cfg, Mapping) and "egress" in app_cfg:
        from .. import egress

        egress.configure(dict(app_cfg))  # the allowlist for self-hosted bot servers must be set before a channel connects
    sections = (app_cfg or {}).get("channels") if isinstance(app_cfg, Mapping) else None
    sections = sections if isinstance(sections, Mapping) else {}
    built: list[Channel] = []
    for name, section in sections.items():
        factory = CHANNEL_FACTORIES.get(name)
        if factory is None or not isinstance(section, Mapping):
            continue
        channel = factory(section, env_file=env_file)
        if channel is not None:
            built.append(channel)
    return built
