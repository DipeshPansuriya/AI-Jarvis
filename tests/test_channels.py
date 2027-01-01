"""Row 2363 H1: channel interface + Telegram channel (crosscheck item 8).

Only a fake HTTP server on 127.0.0.1 is used: nothing leaves the machine, no real token.
Live Telegram test: UNVERIFIED until a real TELEGRAM_BOT_TOKEN exists.
"""

import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from jarvis.channels import base, telegram
from jarvis.channels.base import (
    Channel,
    ChannelError,
    ChannelGateway,
    ChannelPolicy,
    InboundMessage,
    build_channels,
    load_secret,
    llm_responder,
    register_channel_factory,
)
from jarvis.stages.base import LlmReply, ToolCall
from jarvis.tools import ToolRegistry, ToolSpec

TOKEN = "123456789:TESTtoken_abcdefghijklmnop"


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class FakeChannel(Channel):
    name = "fake"

    def __init__(self, inbox=None, fail_send=False):
        self.inbox = list(inbox or [])
        self.sent: list[tuple[str, str]] = []
        self.fail_send = fail_send

    def poll(self):
        out, self.inbox = self.inbox, []
        return out

    def send(self, chat_id, text):
        if self.fail_send:
            raise ChannelError("send failed")
        self.sent.append((chat_id, text))

    def secret_values(self):
        return [TOKEN]


def msg(text, chat="42", n=1):
    return InboundMessage(channel="fake", chat_id=chat, sender_id=chat, text=text, message_id=str(n))


def policy(allowed=("42",), **kw):
    kw.setdefault("clock", Clock())
    return ChannelPolicy(allowed_chat_ids=frozenset(allowed), **kw)


# ---------- gateway policy ----------


def test_empty_allowlist_rejects_everyone_and_runs_nothing():
    ch, calls = FakeChannel(), []
    gw = ChannelGateway(ch, lambda m: calls.append(m) or "hi", policy(allowed=()))
    assert gw.handle(msg("hello")) is None
    assert calls == [] and ch.sent == []


def test_non_allowlisted_chat_gets_no_reply_at_all():
    ch, calls = FakeChannel(), []
    gw = ChannelGateway(ch, lambda m: calls.append(m) or "hi", policy(allowed=("42",)))
    assert gw.handle(msg("hello", chat="999")) is None
    assert calls == [] and ch.sent == []  # silence: do not confirm the bot exists


def test_allowlisted_chat_is_answered():
    ch = FakeChannel()
    gw = ChannelGateway(ch, lambda m: f"you said {m.text}", policy())
    assert gw.handle(msg("hello")) == "you said hello"
    assert ch.sent == [("42", "you said hello")]


def test_allowlist_ids_are_compared_as_strings_so_ints_in_yaml_work():
    p = ChannelPolicy.from_config({"allowed_chat_ids": [42, "-1001"]})
    assert p.allowed_chat_ids == frozenset({"42", "-1001"})


def test_message_size_cap_replies_with_notice_and_skips_responder():
    ch, calls = FakeChannel(), []
    gw = ChannelGateway(ch, lambda m: calls.append(m) or "x", policy(max_message_chars=20))
    gw.handle(msg("y" * 21))
    assert calls == [] and len(ch.sent) == 1 and "too long" in ch.sent[0][1]


def test_per_chat_rate_limit_is_per_chat_and_recovers():
    clock = Clock()
    ch, calls = FakeChannel(), []
    gw = ChannelGateway(ch, lambda m: calls.append(m.chat_id) or "ok", policy(allowed=("1", "2"), per_chat_per_min=2, clock=clock))
    for _ in range(5):
        gw.handle(msg("hi", chat="1"))
    assert calls.count("1") == 2
    gw.handle(msg("hi", chat="2"))
    assert calls.count("2") == 1  # another chat is unaffected
    notices = [t for c, t in ch.sent if c == "1" and "slow down" in t.lower()]
    assert len(notices) == 1  # one notice, not a reply per dropped message
    clock.now += 61
    gw.handle(msg("hi", chat="1"))
    assert calls.count("1") == 3


def test_output_is_redacted_capped_and_never_contains_the_channel_secret():
    ch = FakeChannel()
    reply = f"key sk-abcdefghijklmnopqrstuvwx and {TOKEN} " + "z" * 500
    gw = ChannelGateway(ch, lambda m: reply, policy(max_reply_chars=100))
    gw.handle(msg("hi"))
    sent = ch.sent[0][1]
    assert "sk-abcdefghijklmnopqrstuvwx" not in sent and TOKEN not in sent
    assert len(sent) <= 130 and "truncated" in sent


def test_responder_failure_sends_generic_text_only(caplog):
    ch = FakeChannel()

    def boom(m):
        raise RuntimeError("password=hunter2hunter2 inside")

    gw = ChannelGateway(ch, boom, policy())
    gw.handle(msg("hi"))
    assert ch.sent and "hunter2" not in ch.sent[0][1]
    assert "hunter2" not in caplog.text


def test_send_failure_does_not_crash_the_gateway():
    gw = ChannelGateway(FakeChannel(fail_send=True), lambda m: "ok", policy())
    assert gw.handle(msg("hi")) == "ok"  # reply computed; delivery error swallowed and logged


def test_poll_once_counts_and_run_stops_on_event():
    ch = FakeChannel([msg("a"), msg("b", chat="999")])
    gw = ChannelGateway(ch, lambda m: "ok", policy())
    assert gw.poll_once() == 2
    stop = threading.Event()
    stop.set()
    gw.run(stop, idle_sleep_s=0.01)  # returns immediately


def test_poll_error_backs_off_instead_of_raising():
    class Broken(FakeChannel):
        def poll(self):
            raise ChannelError("down")

    gw = ChannelGateway(Broken(), lambda m: "x", policy())
    assert gw.poll_once() == 0


# ---------- registry of channel factories (add Slack etc. without touching core) ----------


def test_new_channel_types_register_without_core_changes():
    register_channel_factory("fakechan", lambda section, env_file=None: FakeChannel() if section.get("enabled") else None)
    try:
        built = build_channels({"channels": {"fakechan": {"enabled": True}, "telegram": {"enabled": False}, "unknown": {"enabled": True}}})
        assert [c.name for c in built] == ["fake"]
    finally:
        base.CHANNEL_FACTORIES.pop("fakechan", None)


def test_build_channels_default_config_builds_nothing(shipped_cfg):
    assert build_channels(shipped_cfg.raw) == []


# ---------- secrets ----------


def test_load_secret_env_first_then_dotenv(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nOTHER=1\nH1_TOKEN_A="from file"\nexport H1_TOKEN_B=\'b-file\'\nH1_TOKEN_C=plain # tail\n')
    os.chmod(env_file, 0o600)
    monkeypatch.delenv("H1_TOKEN_A", raising=False)
    monkeypatch.setenv("H1_TOKEN_B", "from-env")
    monkeypatch.delenv("H1_TOKEN_C", raising=False)
    assert load_secret("H1_TOKEN_A", env_file) == "from file"
    assert load_secret("H1_TOKEN_B", env_file) == "from-env"  # process env wins
    assert load_secret("H1_TOKEN_C", env_file) == "plain"
    assert load_secret("H1_MISSING", env_file) is None
    assert load_secret("H1_TOKEN_A", tmp_path / "no.env") is None


def test_load_secret_rejects_bad_names_and_warns_on_open_permissions(tmp_path, monkeypatch, caplog):
    env_file = tmp_path / ".env"
    env_file.write_text("H1_TOKEN_W=value-w\n")
    os.chmod(env_file, 0o644)
    monkeypatch.delenv("H1_TOKEN_W", raising=False)
    with caplog.at_level(logging.WARNING):
        assert load_secret("H1_TOKEN_W", env_file) == "value-w"
    assert "readable by other" in caplog.text and "value-w" not in caplog.text
    with pytest.raises(ChannelError):
        load_secret("bad name", env_file)


# ---------- read-only responder ----------


class ScriptedLlm:
    name = "scripted"

    def __init__(self):
        self.seen_tools = None

    def complete(self, messages, tools=None):
        if tools is not None and self.seen_tools is None:
            self.seen_tools = sorted(t["function"]["name"] for t in tools)
            return LlmReply(text="", model="m", tool_calls=[ToolCall(id="1", name="current_datetime", arguments={})])
        return LlmReply(text="It is time. Not saved anything.", model="m")


def _registry():
    reg = ToolRegistry()
    reg.register(ToolSpec("current_datetime", "d", {"type": "object", "properties": {}}, lambda: "Monday 09:00", read_only=True))
    reg.register(ToolSpec("recall_memory", "d", {"type": "object", "properties": {}}, lambda: "m", read_only=True))
    reg.register(ToolSpec("file_write", "d", {"type": "object", "properties": {}}, lambda: "w"))
    return reg


def test_llm_responder_exposes_only_allowlisted_read_only_tools():
    llm = ScriptedLlm()
    respond = llm_responder(llm, _registry(), "be brief", allow_tools=["current_datetime", "file_write"])
    out = respond(msg("what time is it"))
    assert llm.seen_tools == ["current_datetime"]  # file_write is not read-only: never admitted; recall not allowed
    assert "time" in out


# ---------- Telegram against a fake local server ----------


class _FakeTelegram(BaseHTTPRequestHandler):
    updates: list = []
    sent: list = []
    requests: list = []
    mode = "ok"

    def log_message(self, *a):
        pass

    def _json(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        cls = type(self)
        cls.requests.append((self.path, body))
        if cls.mode == "500":
            return self._json(500, {"ok": False, "description": f"oops {TOKEN}"})
        if not self.path.startswith(f"/bot{TOKEN}/"):
            return self._json(401, {"ok": False, "description": "Unauthorized"})
        if self.path.endswith("/getUpdates"):
            offset = int(body.get("offset") or 0)
            fresh = [u for u in cls.updates if u["update_id"] >= offset]
            return self._json(200, {"ok": True, "result": fresh})
        if self.path.endswith("/sendMessage"):
            cls.sent.append(body)
            return self._json(200, {"ok": True, "result": {"message_id": 1}})
        return self._json(404, {"ok": False})


@pytest.fixture
def tg_server():
    _FakeTelegram.updates, _FakeTelegram.sent, _FakeTelegram.requests, _FakeTelegram.mode = [], [], [], "ok"
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeTelegram)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def _update(uid, chat=42, text="hello", **extra):
    message = {"message_id": uid, "chat": {"id": chat, "type": "private"}, "from": {"id": chat}, "text": text}
    message.update(extra)
    return {"update_id": uid, "message": message}


def test_telegram_poll_parses_text_messages_and_advances_offset(tg_server):
    ch = telegram.TelegramChannel(TOKEN, api_base=tg_server, poll_timeout_s=0)
    _FakeTelegram.updates = [
        _update(10, text="first"),
        {"update_id": 11, "message": {"message_id": 5, "chat": {"id": 42}, "photo": [{}]}},  # no text: skipped
        {"update_id": 12, "edited_message": {"text": "x"}},  # other update kinds: skipped
        _update(13, chat=-1001, text="group"),
    ]
    got = ch.poll()
    assert [(m.chat_id, m.text) for m in got] == [("42", "first"), ("-1001", "group")]
    assert all(m.channel == "telegram" for m in got)
    assert ch.poll() == []  # offset advanced past 13: nothing redelivered
    assert _FakeTelegram.requests[-1][1]["offset"] == 14


def test_telegram_send_posts_to_the_right_chat(tg_server):
    ch = telegram.TelegramChannel(TOKEN, api_base=tg_server)
    ch.send("42", "hi there")
    path, body = _FakeTelegram.requests[-1]
    assert path == f"/bot{TOKEN}/sendMessage"
    assert body["chat_id"] == "42" and body["text"] == "hi there"


def test_telegram_errors_never_contain_the_token(tg_server):
    _FakeTelegram.mode = "500"
    ch = telegram.TelegramChannel(TOKEN, api_base=tg_server)
    with pytest.raises(ChannelError) as exc:
        ch.send("42", "x")
    assert TOKEN not in str(exc.value) and "500" in str(exc.value)
    assert TOKEN not in repr(ch) and TOKEN not in str(ch)
    dead = telegram.TelegramChannel(TOKEN, api_base="http://127.0.0.1:1", http_timeout_s=2)
    with pytest.raises(ChannelError) as exc:
        dead.poll()
    assert TOKEN not in str(exc.value)


def test_telegram_wrong_token_is_a_clean_error(tg_server):
    ch = telegram.TelegramChannel("999999:OtherTokenValue_abcdefgh", api_base=tg_server)
    with pytest.raises(ChannelError, match="401"):
        ch.poll()


def test_telegram_rejects_malformed_token_and_insecure_base():
    for bad in ("", "abc", "12 34:xx", "1234:short", "1234:has/slash_aaaaaaaa"):
        with pytest.raises(ChannelError):
            telegram.TelegramChannel(bad)
    with pytest.raises(ChannelError):
        telegram.TelegramChannel(TOKEN, api_base="http://example.com")  # plain http off-box
    with pytest.raises(ChannelError):
        telegram.TelegramChannel(TOKEN, api_base="ftp://127.0.0.1")
    telegram.TelegramChannel(TOKEN, api_base="https://api.telegram.org")
    telegram.TelegramChannel(TOKEN, api_base="http://localhost:9")


def test_telegram_factory_is_off_by_default_and_names_missing_var(tmp_path, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    assert telegram.build_telegram({}, env_file=tmp_path / ".env") is None
    assert telegram.build_telegram({"enabled": False}, env_file=tmp_path / ".env") is None
    with pytest.raises(ChannelError) as exc:
        telegram.build_telegram({"enabled": True}, env_file=tmp_path / ".env")
    assert "TELEGRAM_BOT_TOKEN" in str(exc.value)


def test_telegram_factory_reads_token_by_env_name(tmp_path, monkeypatch, tg_server):
    env_file = tmp_path / ".env"
    env_file.write_text(f"TELEGRAM_BOT_TOKEN={TOKEN}\n")
    os.chmod(env_file, 0o600)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    ch = telegram.build_telegram({"enabled": True, "api_base": tg_server, "poll_timeout_s": 0}, env_file=env_file)
    assert ch.secret_values() == [TOKEN]
    assert TOKEN not in repr(ch)


def test_end_to_end_gateway_with_fake_telegram(tg_server):
    ch = telegram.TelegramChannel(TOKEN, api_base=tg_server, poll_timeout_s=0)
    _FakeTelegram.updates = [_update(1, chat=42, text="what time"), _update(2, chat=777, text="intruder")]
    llm = ScriptedLlm()
    gw = ChannelGateway(ch, llm_responder(llm, _registry(), "be brief", allow_tools=["current_datetime"]), policy(allowed=("42",)))
    assert gw.poll_once() == 2
    assert [b["chat_id"] for b in _FakeTelegram.sent] == ["42"]  # intruder got nothing
    assert "time" in _FakeTelegram.sent[0]["text"]
    assert llm.seen_tools == ["current_datetime"]
