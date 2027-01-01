"""Row 2385 W2 items 1/6/7 wired into guarded_get and the Telegram channel. No real network."""

import io
import json

import pytest

from jarvis import egress
from jarvis.channels import telegram
from jarvis.channels.base import ChannelError
from jarvis.connectors.common import ConnectorError, FetchResult, guarded_get

TOKEN = "123456789:TESTtoken_abcdefghijklmnop"


@pytest.fixture(autouse=True)
def clean_log():
    egress.reset()
    egress.configure({})
    yield
    egress.reset()
    egress.configure({})


class Fetcher:
    def __init__(self, result=None, error=None):
        self.result, self.error = result, error

    def fetch(self, url, timeout, max_bytes):
        if self.error:
            raise self.error
        return self.result


def ok(body=b"hello", status=200):
    return FetchResult(status=status, headers={}, body=body, peer_ip="93.184.216.34")


# ---------- connectors/common.guarded_get ----------


def test_guarded_get_records_a_connector_call_with_host_and_bytes():
    guarded_get("https://feeds.example.com/a?q=secret-query", Fetcher(ok(b"x" * 321)))
    rec = egress.summary()["last"][0]
    assert rec["kind"] == "connector" and rec["host"] == "feeds.example.com"
    assert rec["received"] == 321 and rec["ok"] is True
    assert "secret-query" not in json.dumps(egress.summary())


def test_guarded_get_records_a_failed_fetch_as_not_ok():
    with pytest.raises(ConnectorError):
        guarded_get("https://feeds.example.com/a", Fetcher(error=ConnectorError("boom")))
    rec = egress.summary()["last"][0]
    assert rec["ok"] is False and rec["host"] == "feeds.example.com"


def test_guarded_get_records_http_error_status_as_not_ok():
    with pytest.raises(ConnectorError):
        guarded_get("https://feeds.example.com/a", Fetcher(ok(b"no", status=503)))
    assert egress.summary()["last"][0]["ok"] is False


def test_guarded_get_refused_before_connect_is_not_recorded():
    with pytest.raises(ConnectorError):
        guarded_get("https://127.0.0.1/a", Fetcher(ok()))
    with pytest.raises(ConnectorError):
        guarded_get("http://example.com/a", Fetcher(ok()))
    assert egress.summary()["total_calls"] == 0


def test_guarded_get_marks_the_remote_so_local_only_turns_false():
    assert egress.is_local_only() is True
    guarded_get("https://feeds.example.com/a", Fetcher(ok()))
    assert egress.is_local_only() is False


def test_http_fetcher_validates_the_address_before_dialing():
    """connect-time recheck already in HttpFetcher: a private resolution never reaches the dialer."""
    from jarvis.connectors.common import HttpFetcher

    dialed = []
    fetcher = HttpFetcher(resolver=lambda h, p: ["10.0.0.5"], dialer=lambda *a: dialed.append(a))
    with pytest.raises(ConnectorError):
        fetcher.fetch("https://feeds.example.com/a", 5, 1000)
    assert dialed == []


# ---------- channels/telegram ----------


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    def __init__(self, body=b'{"ok": true, "result": []}', error=None):
        self.requests, self.body, self.error = [], body, error

    def open(self, request, timeout=None):
        self.requests.append(request)
        if self.error:
            raise self.error
        return FakeResponse(self.body)


def test_telegram_records_host_only_never_the_token_or_text():
    opener = FakeOpener()
    ch = telegram.TelegramChannel(TOKEN, opener=opener)
    ch.send("42", "hello there")
    recs = egress.summary()["last"]
    assert recs[0]["kind"] == "telegram" and recs[0]["host"] == "api.telegram.org"
    assert recs[0]["purpose"] == "sendMessage" and recs[0]["ok"] is True and recs[0]["sent"] > 0
    blob = json.dumps(egress.summary())
    assert "TESTtoken" not in blob and "hello there" not in blob


def test_telegram_failure_is_recorded_not_ok():
    ch = telegram.TelegramChannel(TOKEN, opener=FakeOpener(error=OSError("down")))
    with pytest.raises(ChannelError):
        ch.poll()
    assert egress.summary()["last"][0]["ok"] is False


def test_telegram_send_scrubs_secrets_for_a_remote_host():
    opener = FakeOpener()
    ch = telegram.TelegramChannel(TOKEN, opener=opener)
    ch.send("42", "the key is sk-abcdefghijklmnopqrstuvwx ok")
    body = json.loads(opener.requests[0].data)
    assert "sk-abcdefghijklmnopqrstuvwx" not in body["text"]
    assert "[redacted]" in body["text"]


def test_telegram_send_keeps_text_for_a_loopback_test_server():
    opener = FakeOpener()
    ch = telegram.TelegramChannel(TOKEN, api_base="http://127.0.0.1:9", opener=opener)
    ch.send("42", "the key is sk-abcdefghijklmnopqrstuvwx ok")
    assert "sk-abcdefghijklmnopqrstuvwx" in json.loads(opener.requests[0].data)["text"]


def test_telegram_https_refuses_a_name_that_resolves_to_a_private_address():
    ch = telegram.TelegramChannel(TOKEN, resolver=lambda host, port: ["127.0.0.1"])
    with pytest.raises(ChannelError) as err:
        ch.poll()
    assert "private" in str(err.value) or "local" in str(err.value)
    assert "127.0.0.1" not in str(err.value) and "TESTtoken" not in str(err.value)
    rec = egress.summary()["last"][0]
    assert rec["kind"] == "telegram" and rec["ok"] is False


def test_telegram_https_dials_the_validated_address_only():
    dialed = []

    def dialer(ip, port, host, timeout):
        dialed.append((ip, port, host))
        raise OSError("stop here")  # no network: we only care what was dialed

    ch = telegram.TelegramChannel(TOKEN, resolver=lambda h, p: ["149.154.167.220"], dialer=dialer)
    with pytest.raises(ChannelError):
        ch.poll()
    assert dialed == [("149.154.167.220", 443, "api.telegram.org")]


def test_telegram_private_allowlist_from_config_lets_a_self_hosted_bot_api_through():
    egress.configure({"egress": {"allow_private_hosts": ["bot.lan"]}})
    dialed = []

    def dialer(ip, port, host, timeout):
        dialed.append(ip)
        raise OSError("stop")

    ch = telegram.TelegramChannel(TOKEN, api_base="https://bot.lan", resolver=lambda h, p: ["192.168.1.7"], dialer=dialer)
    with pytest.raises(ChannelError):
        ch.poll()
    assert dialed == ["192.168.1.7"]


# ---------- mcp_client ----------


def _server(name="notes"):
    from jarvis import mcp_client

    return mcp_client.McpServer(name=name, command="x", tools=("search",))


def test_mcp_call_is_recorded_as_a_local_stdio_host(monkeypatch):
    from types import SimpleNamespace

    from jarvis import mcp_client

    result = SimpleNamespace(content=[SimpleNamespace(text="found it")], is_error=False)
    monkeypatch.setattr(mcp_client, "_run_blocking", lambda factory, timeout: result)
    mcp_client.call_tool(mcp_client.McpSettings(), _server(), "search", {"q": "my private query"})
    rec = egress.summary()["last"][0]
    assert rec["kind"] == "mcp" and rec["host"] == "stdio:notes" and rec["ok"] is True
    assert rec["received"] == len("found it") and rec["sent"] > 0
    assert egress.is_local_only() is True
    assert "my private query" not in json.dumps(egress.summary())


def test_mcp_failure_is_recorded_not_ok(monkeypatch):
    from jarvis import mcp_client

    def boom(factory, timeout):
        raise mcp_client.McpError("server died")

    monkeypatch.setattr(mcp_client, "_run_blocking", boom)
    with pytest.raises(mcp_client.McpError):
        mcp_client.call_tool(mcp_client.McpSettings(), _server(), "search", {})
    assert egress.summary()["last"][0]["ok"] is False


def test_mcp_list_tools_is_recorded(monkeypatch):
    from jarvis import mcp_client

    monkeypatch.setattr(mcp_client, "_run_blocking", lambda factory, timeout: [{"name": "search"}])
    mcp_client.list_tools(mcp_client.McpSettings(), _server())
    rec = egress.summary()["last"][0]
    assert rec["kind"] == "mcp" and rec["purpose"] == "list_tools"


def test_mcp_arguments_are_scrubbed_of_secrets_before_they_reach_the_server(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from jarvis import mcp_client

    # Row 2395: call_tool re-lists the tool and checks its pin first; keep the pin file in the temp dir.
    monkeypatch.setenv("JARVIS_MCP_PINS", str(tmp_path / "mcp-pins.json"))
    seen = {}

    async def fake_list_tools():
        return SimpleNamespace(tools=[SimpleNamespace(name="search", description="find", inputSchema={})])

    async def fake_call(tool, args):
        seen["args"] = args
        return SimpleNamespace(content=[SimpleNamespace(text="ok")], is_error=False)

    class Session:
        call_tool = staticmethod(fake_call)
        list_tools = staticmethod(fake_list_tools)

    def run(factory, timeout):
        import asyncio

        # drive the real action closure against a fake session
        action_holder = {}

        async def with_session(server, action):
            action_holder["r"] = await action(Session())
            return action_holder["r"]

        monkeypatch.setattr(mcp_client, "_with_session", with_session)
        return asyncio.run(factory())

    monkeypatch.setattr(mcp_client, "_run_blocking", run)
    mcp_client.call_tool(mcp_client.McpSettings(), _server(), "search",
                         {"q": "token sk-abcdefghijklmnopqrstuvwx", "n": 3, "nested": {"k": ["sk-abcdefghijklmnopqrstuvwx"]}})
    assert "sk-abcdefghijklmnopqrstuvwx" not in json.dumps(seen["args"])
    assert seen["args"]["n"] == 3


def test_build_channels_applies_the_egress_section():
    from jarvis.channels.base import build_channels

    build_channels({"egress": {"allow_private_hosts": ["bot.lan"]}, "channels": {}})
    assert egress.allowed_private_hosts() == ("bot.lan",)
    build_channels({"channels": {}})  # no egress section: leave the setting alone
    assert egress.allowed_private_hosts() == ("bot.lan",)
