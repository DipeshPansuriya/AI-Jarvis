"""Round-2 review F20, F21, F22 (channels). Local fake servers only; nothing leaves the machine."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from jarvis.channels import telegram
from jarvis.channels.base import ChannelError, ChannelGateway, ChannelPolicy, InboundMessage

from tests.test_channels import TOKEN, Clock, FakeChannel, policy


# ---------------- F20: no redirects ----------------


class _Sink(BaseHTTPRequestHandler):
    hits: list = []

    def log_message(self, *a):
        pass

    def _answer(self):
        type(self).hits.append(self.path)
        raw = b'{"ok": true, "result": []}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    do_POST = do_GET = _answer


class _Redirector(BaseHTTPRequestHandler):
    target = ""

    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(302)  # urllib follows 302 on a POST by default
        self.send_header("Location", type(self).target)
        self.send_header("Content-Length", "0")
        self.end_headers()


def _serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_telegram_does_not_follow_redirects():
    _Sink.hits = []
    sink = _serve(_Sink)
    _Redirector.target = f"http://127.0.0.1:{sink.server_port}/bot{TOKEN}/getUpdates"
    redirector = _serve(_Redirector)
    try:
        channel = telegram.TelegramChannel(TOKEN, api_base=f"http://127.0.0.1:{redirector.server_port}", poll_timeout_s=0)
        with pytest.raises(ChannelError) as err:
            channel.poll()
        assert "302" in str(err.value) and TOKEN not in str(err.value)
        assert _Sink.hits == []  # the second server never saw the token URL
    finally:
        for s in (sink, redirector):
            s.shutdown()
            s.server_close()


# ---------------- F22: bad poll_timeout_s ----------------


@pytest.mark.parametrize("bad", ["abc", None, [], float("nan"), float("inf"), {"x": 1}])
def test_bad_poll_timeout_is_a_channel_error_not_a_traceback(bad):
    with pytest.raises(ChannelError):
        telegram.TelegramChannel(TOKEN, poll_timeout_s=bad)


def test_build_telegram_bad_poll_timeout_is_a_channel_error(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    with pytest.raises(ChannelError):
        telegram.build_telegram({"enabled": True, "poll_timeout_s": "soon"})


def test_good_poll_timeout_still_works(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    assert telegram.build_telegram({"enabled": True, "poll_timeout_s": "10"}) is not None


# ---------------- F21: sender allowlist + limiter before notice ----------------


def _msg(text, chat="42", sender="7", n=1):
    return InboundMessage(channel="fake", chat_id=chat, sender_id=sender, text=text, message_id=str(n))


def test_sender_allowlist_blocks_other_group_members():
    ch = FakeChannel()
    seen = []
    gw = ChannelGateway(ch, lambda m: seen.append(m.sender_id) or "ok", policy(allowed_sender_ids=frozenset({"7"})))
    assert gw.handle(_msg("hi", sender="999")) is None
    assert ch.sent == [] and seen == []
    assert gw.handle(_msg("hi", sender="7")) == "ok"


def test_no_sender_allowlist_keeps_old_behaviour():
    gw = ChannelGateway(FakeChannel(), lambda m: "ok", policy())
    assert gw.handle(_msg("hi", sender="anyone")) == "ok"


def test_policy_from_config_reads_sender_ids_as_strings():
    p = ChannelPolicy.from_config({"allowed_chat_ids": [42], "allowed_sender_ids": [7, "8"]})
    assert p.allowed_sender_ids == frozenset({"7", "8"})
    assert ChannelPolicy.from_config({"allowed_chat_ids": [42]}).allowed_sender_ids == frozenset()
    assert ChannelPolicy.from_config({"allowed_sender_ids": "7"}).allowed_sender_ids == frozenset()


def test_too_long_notice_is_rate_limited():
    ch = FakeChannel()
    gw = ChannelGateway(ch, lambda m: "ok", policy(per_chat_per_min=3, max_message_chars=20))
    for i in range(30):
        gw.handle(_msg("x" * 500, n=i))
    assert len(ch.sent) <= 4  # three notices at most, then one slow-down, then silence


def test_normal_flow_unchanged_after_reorder():
    ch = FakeChannel()
    gw = ChannelGateway(ch, lambda m: "ok", policy(max_message_chars=20))
    assert gw.handle(_msg("x" * 50)) is None and "too long" in ch.sent[0][1]
    assert gw.handle(_msg("short")) == "ok"
