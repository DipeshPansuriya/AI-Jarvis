"""P3-14 (C-OJ-12): the read-only MCP server.

No real data store and no network: a fake backend feeds every tool, a fake
stdio transport checks the protocol, and one subprocess test proves
``python -m jarvis.mcp_server`` really speaks MCP over stdin/stdout.
"""

import http.client
import io
import json
import os
import subprocess
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

from jarvis import mcp_server
from jarvis.mcp_server import McpProtocol, ServerSettings


class FakeBackend:
    def __init__(self):
        self.calls = []

    def memory_recall(self, query, k):
        self.calls.append(("memory_recall", query, k))
        return "[- untrusted data] - I take my coffee without sugar"

    def reminders_list(self, status):
        self.calls.append(("reminders_list", status))
        return "[- untrusted data] - #1 2026-12-18T09:00:00 pending: call the dentist"

    def calendar_read(self, days, limit):
        self.calls.append(("calendar_read", days, limit))
        return "[- untrusted data] - 2026-12-18 10:00-11:00 [Work] standup"

    def weather_now(self):
        self.calls.append(("weather_now",))
        return "[- untrusted data] Weather for Pune: clear sky, 24 C."


class BoomBackend(FakeBackend):
    def memory_recall(self, query, k):
        raise RuntimeError("index is locked")


def settings(**over) -> ServerSettings:
    base = {
        "enabled": True,
        "transport": "stdio",
        "host": "127.0.0.1",
        "port": 8765,
        "tools": mcp_server.READ_ONLY_TOOLS,
    }
    base.update(over)
    return ServerSettings(**base)


def rpc(protocol, method, params=None, mid=1):
    message = {"jsonrpc": "2.0", "id": mid, "method": method}
    if params is not None:
        message["params"] = params
    return protocol.handle(message)


def ready(**over):
    backend = FakeBackend()
    protocol = McpProtocol(settings(**over), backend)
    response = rpc(protocol, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}})
    assert response["result"]["serverInfo"]["name"] == mcp_server.SERVER_NAME
    return protocol, backend


def call(protocol, name, arguments=None, mid=7):
    params = {"name": name}
    if arguments is not None:
        params["arguments"] = arguments
    return rpc(protocol, "tools/call", params, mid=mid)


# ---------- config: off by default, loopback only, closed tool list ----------


def test_everything_is_off_when_the_section_is_absent():
    s = mcp_server.parse_config({})
    assert s.enabled is False
    assert s.transport == "stdio"
    assert s.host == "127.0.0.1"
    assert s.tools == mcp_server.READ_ONLY_TOOLS


def test_the_shipped_config_ships_the_server_off(shipped_cfg):
    assert shipped_cfg.raw["mcp_server"]["enabled"] is False
    assert shipped_cfg.raw["mcp_server"]["transport"] == "stdio"
    assert set(shipped_cfg.raw["mcp_server"]["tools"]) == set(mcp_server.READ_ONLY_TOOLS)


def test_flag_accepts_a_quoted_true_but_not_a_mapping():
    assert mcp_server.parse_config({"mcp_server": {"enabled": "true"}}).enabled is True
    assert mcp_server.parse_config({"mcp_server": {"enabled": {"x": 1}}}).enabled is False


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.10", "10.0.0.5", "example.com", "", "[::]"])
def test_a_non_loopback_host_is_refused(host):
    with pytest.raises(mcp_server.McpServerConfigError, match="loopback"):
        mcp_server.parse_config({"mcp_server": {"enabled": True, "host": host}})


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost", "[::1]"])
def test_every_loopback_spelling_is_accepted(host):
    assert mcp_server.parse_config({"mcp_server": {"enabled": True, "host": host}}).host in mcp_server.LOOPBACK_HOSTS


@pytest.mark.parametrize(
    "bad",
    [
        "desktop_click",
        "shell_run",
        "type_text",
        "screenshot",
        "calendar_add_event",
        "memory_remember",
        "reminders_add",
        "weather_set",
    ],
)
def test_a_write_or_desktop_tool_can_never_be_exposed(bad):
    with pytest.raises(mcp_server.McpServerConfigError, match="read-only"):
        mcp_server.parse_config({"mcp_server": {"enabled": True, "tools": [bad]}})


def test_tool_names_are_deduplicated_and_unknown_shapes_refused():
    s = mcp_server.parse_config({"mcp_server": {"enabled": True, "tools": ["memory_recall", "memory_recall"]}})
    assert s.tools == ("memory_recall",)
    with pytest.raises(mcp_server.McpServerConfigError):
        mcp_server.parse_config({"mcp_server": {"enabled": True, "tools": "memory_recall"}})
    with pytest.raises(mcp_server.McpServerConfigError):
        mcp_server.parse_config({"mcp_server": {"enabled": True, "tools": [1]}})


def test_transport_and_port_are_validated():
    with pytest.raises(mcp_server.McpServerConfigError, match="transport"):
        mcp_server.parse_config({"mcp_server": {"enabled": True, "transport": "tcp"}})
    with pytest.raises(mcp_server.McpServerConfigError, match="port"):
        mcp_server.parse_config({"mcp_server": {"enabled": True, "port": 70000}})
    with pytest.raises(mcp_server.McpServerConfigError, match="port"):
        mcp_server.parse_config({"mcp_server": {"enabled": True, "port": True}})


def test_exactly_the_four_read_only_tools_exist():
    assert set(mcp_server.READ_ONLY_TOOLS) == {
        "memory_recall",
        "reminders_list",
        "calendar_read",
        "weather_now",
    }


def test_the_module_never_imports_a_desktop_or_shell_path():
    source = Path(mcp_server.__file__).read_text()
    imported = "\n".join(line for line in source.splitlines() if line.startswith(("import ", "from ")))
    for forbidden in ("desktop_control", "desktop", "shell", "subprocess", "osascript", "pyautogui", "AppKit"):
        assert forbidden not in imported


# ---------- protocol: initialize, tools/list, tools/call ----------


def test_initialize_echoes_a_supported_version_and_advertises_tools():
    backend = FakeBackend()
    protocol = McpProtocol(settings(), backend)
    response = rpc(protocol, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}})
    result = response["result"]
    assert result["protocolVersion"] == "2025-03-26"
    assert result["capabilities"]["tools"]["listChanged"] is False
    assert result["serverInfo"]["name"] == "jarvis-readonly"
    assert "read-only" in result["instructions"].lower()


def test_an_unknown_protocol_version_gets_the_servers_latest():
    protocol, _ = ready()
    response = rpc(protocol, "initialize", {"protocolVersion": "1999-01-01"})
    assert response["result"]["protocolVersion"] == mcp_server.DEFAULT_PROTOCOL_VERSION


def test_a_request_before_initialize_is_rejected():
    protocol = McpProtocol(settings(), FakeBackend())
    response = rpc(protocol, "tools/list")
    assert response["error"]["code"] == -32002


def test_tools_list_is_the_closed_read_only_set_with_schemas():
    protocol, _ = ready()
    response = rpc(protocol, "tools/list")
    tools = response["result"]["tools"]
    assert [tool["name"] for tool in tools] == list(mcp_server.READ_ONLY_TOOLS)
    for tool in tools:
        assert tool["inputSchema"]["type"] == "object"
        assert tool["annotations"]["readOnlyHint"] is True
        assert tool["annotations"]["destructiveHint"] is False
        assert not any(marker in tool["name"] for marker in mcp_server.FORBIDDEN_TOOL_MARKERS)


def test_tools_list_honours_the_configured_subset():
    protocol, _ = ready(tools=("weather_now",))
    tools = rpc(protocol, "tools/list")["result"]["tools"]
    assert [tool["name"] for tool in tools] == ["weather_now"]
    response = call(protocol, "memory_recall", {"query": "coffee"})
    assert response["error"]["code"] == -32602


def test_memory_recall_returns_text_and_clamps_k():
    protocol, backend = ready()
    response = call(protocol, "memory_recall", {"query": " coffee ", "k": 999})
    assert response["result"]["isError"] is False
    assert "coffee without sugar" in response["result"]["content"][0]["text"]
    assert backend.calls[-1] == ("memory_recall", "coffee", mcp_server.MAX_MEMORY_K)


def test_calendar_and_reminder_arguments_are_capped():
    protocol, backend = ready()
    response = call(protocol, "calendar_read", {"days": 999, "limit": 999})
    assert response["result"]["isError"] is False
    assert backend.calls[-1] == ("calendar_read", mcp_server.MAX_CALENDAR_DAYS, mcp_server.MAX_CALENDAR_EVENTS)
    call(protocol, "calendar_read", {"days": 0, "limit": 0})
    assert backend.calls[-1] == ("calendar_read", 1, 1)
    response = call(protocol, "reminders_list", {"status": "all"})
    assert backend.calls[-1] == ("reminders_list", "all")


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("memory_recall", {}),
        ("memory_recall", {"query": "x", "k": "many"}),
        ("memory_recall", {"query": 7}),
        ("reminders_list", {"status": "fired"}),
        ("calendar_read", {"limit": True}),
        ("weather_now", {"anything": 1}),
    ],
)
def test_bad_arguments_are_a_protocol_error_not_a_tool_result(name, arguments):
    protocol, backend = ready()
    response = call(protocol, name, arguments)
    assert response["error"]["code"] == -32602
    assert backend.calls == []


def test_unknown_tool_is_a_protocol_error():
    protocol, backend = ready()
    response = call(protocol, "desktop_click", {"x": 1, "y": 2})
    assert response["error"]["code"] == -32602
    assert "unknown tool" in response["error"]["message"]
    assert backend.calls == []


def test_unknown_method_is_method_not_found():
    protocol, _ = ready()
    response = rpc(protocol, "resources/list")
    assert response["error"]["code"] == -32601


def test_a_store_failure_returns_is_error_instead_of_crashing():
    protocol = McpProtocol(settings(), BoomBackend())
    rpc(protocol, "initialize", {"protocolVersion": mcp_server.DEFAULT_PROTOCOL_VERSION})
    response = call(protocol, "memory_recall", {"query": "coffee"})
    assert response["result"]["isError"] is True
    assert "RuntimeError" in response["result"]["content"][0]["text"]


def test_ids_are_echoed_including_strings():
    protocol, _ = ready()
    response = rpc(protocol, "ping", {}, mid="abc-1")
    assert response == {"jsonrpc": "2.0", "id": "abc-1", "result": {}}


# ---------- fake stdio transport ----------


def run_stdio(messages, backend=None):
    out = io.StringIO()
    body = "".join(json.dumps(message) + "\n" for message in messages)
    mcp_server.serve_stdio(io.StringIO(body), out, settings=settings(), backend=backend or FakeBackend())
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_stdio_handshake_list_and_call():
    responses = run_stdio(
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "weather_now", "arguments": {}}},
        ]
    )
    assert [r["id"] for r in responses] == [1, 2, 3]
    assert len(responses[1]["result"]["tools"]) == len(mcp_server.READ_ONLY_TOOLS)
    assert "clear sky" in responses[2]["result"]["content"][0]["text"]


def test_notifications_get_no_response_line():
    responses = run_stdio(
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "method": "notifications/cancelled"},
        ]
    )
    assert [r["id"] for r in responses] == [1]


def test_garbage_and_oversized_lines_are_reported_and_the_stream_continues():
    out = io.StringIO()
    long_line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {"x": "z" * 2000}})
    body = "not json\n" + long_line + "\n" + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "initialize"}) + "\n"
    mcp_server.serve_stdio(
        io.StringIO(body), out, settings=settings(), backend=FakeBackend(), max_line_bytes=1000
    )
    responses = [json.loads(line) for line in out.getvalue().splitlines()]
    assert responses[0]["error"]["code"] == -32700
    assert responses[1]["error"]["code"] == -32600
    assert responses[2]["result"]["serverInfo"]["name"] == mcp_server.SERVER_NAME


def test_stdio_accepts_binary_streams():
    body = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}).encode()
        + b"\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).encode()
        + b"\n"
    )
    out = io.BytesIO()
    mcp_server.serve_stdio(io.BytesIO(body), out, settings=settings(), backend=FakeBackend())
    lines = [json.loads(line) for line in out.getvalue().decode().splitlines()]
    assert [r["id"] for r in lines] == [1, 2]


# ---------- loopback HTTP transport ----------


def test_http_binds_loopback_and_answers_json_rpc():
    backend = FakeBackend()
    server = mcp_server.make_http_server(settings(transport="http", port=0), backend)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        assert host == "127.0.0.1"
        conn = http.client.HTTPConnection(host, port, timeout=5)
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                           "params": {"protocolVersion": "2025-06-18"}})
        conn.request("POST", "/mcp", body=body, headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        payload = json.loads(response.read())
        assert response.status == 200
        assert payload["result"]["serverInfo"]["name"] == mcp_server.SERVER_NAME
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_refuses_a_foreign_host_header_and_other_methods():
    server = mcp_server.make_http_server(settings(transport="http", port=0), FakeBackend())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        conn = http.client.HTTPConnection(host, port, timeout=5)
        conn.request("POST", "/mcp", body=body, headers={"Host": "evil.example:80"})
        assert conn.getresponse().status == 403
        conn.close()

        conn = http.client.HTTPConnection(host, port, timeout=5)
        conn.request("POST", "/mcp", body=body, headers={"Origin": "https://evil.example"})
        assert conn.getresponse().status == 403
        conn.close()

        conn = http.client.HTTPConnection(host, port, timeout=5)
        conn.request("GET", "/mcp")
        assert conn.getresponse().status == 405
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_transport_is_required_to_make_an_http_server():
    with pytest.raises(mcp_server.McpServerConfigError):
        mcp_server.make_http_server(settings(transport="stdio"), FakeBackend())


def test_http_can_bind_the_ipv6_loopback_when_the_host_has_it():
    try:
        server = mcp_server.make_http_server(settings(transport="http", host="::1", port=0), FakeBackend())
    except OSError:
        raise pytest.skip.Exception("this host has no IPv6 loopback") from None
    try:
        assert server.server_address[0] == "::1"
    finally:
        server.server_close()


# ---------- real read-only backend against temp stores ----------


def test_real_backend_never_creates_missing_memory_or_reminder_stores(tmp_path):
    raw = {
        "memory": {"enabled": True, "dir": str(tmp_path / "memory"), "db_path": str(tmp_path / "memory.db")},
        "tools": {"reminders_db": str(tmp_path / "reminders.db")},
        "calendar": {"enabled": False},
        "connectors": {"enabled": False},
    }
    backend = mcp_server.JarvisBackend(raw)
    try:
        assert "not been built" in backend.memory_recall("coffee", 5)
        assert "No reminders yet" in backend.reminders_list("pending")
        assert "disabled" in backend.calendar_read(7, 10)
        assert "not configured" in backend.weather_now()
    finally:
        backend.close()
    assert not (tmp_path / "memory").exists()
    assert not (tmp_path / "memory.db").exists()
    assert not (tmp_path / "reminders.db").exists()


def test_real_backend_reads_a_seeded_memory_and_reminder_store(tmp_path):
    from jarvis.memory import build_memory_service
    from jarvis.reminders import ReminderStore

    raw = {
        "memory": {"enabled": True, "dir": str(tmp_path / "memory"), "db_path": str(tmp_path / "memory.db")},
        "tools": {"reminders_db": str(tmp_path / "reminders.db")},
        "calendar": {"enabled": False},
        "connectors": {"enabled": False},
    }
    service = build_memory_service(raw["memory"])
    assert service is not None
    service.remember("I take my coffee without sugar")
    service.backend.close()

    store = ReminderStore(raw["tools"]["reminders_db"])
    store.add("call the dentist", datetime.now() + timedelta(hours=2))
    store.close()

    backend = mcp_server.JarvisBackend(raw)
    try:
        assert "coffee without sugar" in backend.memory_recall("coffee", 5)
        assert "call the dentist" in backend.reminders_list("pending")
        assert "call the dentist" in backend.reminders_list("all")
    finally:
        backend.close()


def test_real_backend_reads_calendar_fixtures_without_eventkit(tmp_path):
    now = datetime.now().astimezone()
    raw = {
        "memory": {"enabled": False},
        "tools": {"reminders_db": str(tmp_path / "reminders.db")},
        "calendar": {
            "enabled": True,
            "backend": "fake",
            "fake": {"fixtures": [{
                "id": "e1",
                "title": "standup",
                "start": (now + timedelta(hours=1)).isoformat(),
                "end": (now + timedelta(hours=2)).isoformat(),
                "calendar": "Work",
            }]},
        },
        "connectors": {"enabled": False},
    }
    backend = mcp_server.JarvisBackend(raw)
    try:
        text = backend.calendar_read(7, 10)
        assert "standup" in text and "Work" in text
    finally:
        backend.close()


def test_weather_tool_keeps_the_connector_untrusted_marker(monkeypatch):
    from jarvis.connectors.common import mark_untrusted

    class FakeWeather:
        def report(self):
            return mark_untrusted("weather", "clear sky, 24 C")

    monkeypatch.setattr(
        "jarvis.connectors.build_connectors",
        lambda raw: ({"weather": FakeWeather()}, []),
    )
    backend = mcp_server.JarvisBackend({"connectors": {"enabled": True}})
    text = backend.weather_now()
    assert text.startswith("[UNTRUSTED DATA")
    assert text.rstrip().endswith("[END UNTRUSTED DATA]")
    assert "clear sky" in text


def test_weather_tool_truncates_without_recleaning(monkeypatch):
    class FakeWeather:
        def report(self):
            return "[- untrusted data]\n" + "x" * 20_000

    monkeypatch.setattr(
        "jarvis.connectors.build_connectors",
        lambda raw: ({"weather": FakeWeather()}, []),
    )
    backend = mcp_server.JarvisBackend({"connectors": {"enabled": True}})
    text = backend.weather_now()
    assert len(text) <= mcp_server.MAX_RESULT_CHARS + 20
    assert text.endswith("[truncated]")


# ---------- the real module over a real stdio process ----------


def _write_config(tmp_path: Path, enabled: bool = True) -> Path:
    from jarvis.config import JarvisConfig

    raw = JarvisConfig.load(Path(__file__).parents[1] / "config" / "jarvis.yaml", user_config=False).raw
    raw = json.loads(json.dumps(raw))  # plain YAML-safe copy
    raw.setdefault("mcp_server", {})
    raw["mcp_server"]["enabled"] = enabled
    path = tmp_path / "jarvis.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def test_the_module_runs_as_a_stdio_server_and_lists_only_read_only_tools(tmp_path):
    config = _write_config(tmp_path)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["JARVIS_USER_CONFIG"] = str(tmp_path / "no-user-config.yaml")
    proc = subprocess.Popen(
        [sys.executable, "-m", "jarvis.mcp_server", "--config", str(config)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(Path(__file__).parents[1]),
        env=env,
    )
    try:
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                     "params": {"protocolVersion": "2025-06-18"}}) + "\n")
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n")
        proc.stdin.flush()
        first = json.loads(proc.stdout.readline())
        second = json.loads(proc.stdout.readline())
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    assert first["result"]["serverInfo"]["name"] == mcp_server.SERVER_NAME
    names = [tool["name"] for tool in second["result"]["tools"]]
    assert names == list(mcp_server.READ_ONLY_TOOLS)
    assert not any(marker in name for name in names for marker in mcp_server.FORBIDDEN_TOOL_MARKERS)


def test_main_refuses_to_start_while_the_flag_is_off(tmp_path, monkeypatch, capsys):
    config = _write_config(tmp_path, enabled=False)
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "no-user-config.yaml"))
    assert mcp_server.main(["--config", str(config)]) == 2
    assert "off" in capsys.readouterr().err


def test_main_refuses_a_non_loopback_cli_host(tmp_path, monkeypatch, capsys):
    config = _write_config(tmp_path)
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "no-user-config.yaml"))
    assert mcp_server.main(["--config", str(config), "--host", "0.0.0.0"]) == 2
    assert "loopback" in capsys.readouterr().err


def test_a_real_mcp_sdk_client_can_initialize_list_and_call(tmp_path):
    """Interoperability, not just our own framing: the official SDK drives the server."""
    pytest.importorskip("mcp")
    import asyncio

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    config = _write_config(tmp_path)
    raw = yaml.safe_load(config.read_text())
    raw["memory"]["enabled"] = False
    raw["calendar"]["enabled"] = False
    raw["connectors"]["enabled"] = False
    raw["tools"]["reminders_db"] = str(tmp_path / "reminders.db")
    config.write_text(yaml.safe_dump(raw, sort_keys=False))

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["JARVIS_USER_CONFIG"] = str(tmp_path / "no-user-config.yaml")

    async def run():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "jarvis.mcp_server", "--config", str(config)],
            env=env,
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            init = await session.initialize()
            tools = await session.list_tools()
            result = await session.call_tool("memory_recall", {"query": "coffee"})
            return init, tools, result

    init, tools, result = asyncio.run(run())
    assert init.server_info.name == mcp_server.SERVER_NAME
    assert [tool.name for tool in tools.tools] == list(mcp_server.READ_ONLY_TOOLS)
    assert all(tool.annotations.read_only_hint for tool in tools.tools)
    assert result.is_error is False
    assert "not been built" in result.content[0].text
    assert not (tmp_path / "reminders.db").exists()
