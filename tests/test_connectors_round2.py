"""Round-2 review F10 (Notes timeout), F24 (deadline, IP pin, port), F27 (read_only). No network, no osascript."""

import subprocess
from types import SimpleNamespace

import pytest

from jarvis import connectors
from jarvis.connectors import common
from jarvis.connectors.apple_notes import NotesConnector
from jarvis.connectors.common import ConnectorError, FetchResult, HttpFetcher, guarded_get
from jarvis.tools import ToolRegistry


class FakeRun:
    def __init__(self, code=0, out="", err="", exc=None):
        self.code, self.out, self.err, self.exc = code, out, err, exc
        self.calls = []

    def __call__(self, argv, **kw):
        self.calls.append((argv, kw))
        if self.exc:
            raise self.exc
        return SimpleNamespace(returncode=self.code, stdout=self.out, stderr=self.err)


# ---------------- F10 ----------------


def test_notes_timeout_is_not_reported_as_missing_permission():
    run = FakeRun(exc=subprocess.TimeoutExpired("osascript", 45))
    notes = NotesConnector(runner=run)
    with pytest.raises(ConnectorError) as err:
        notes.search("x")
    text = str(err.value).lower()
    assert "did not answer" in text and "permission is missing" not in text
    assert notes.gate.allowed()  # the 10 minute permission lock was NOT taken


def test_notes_timeout_backs_off_briefly_then_retries():
    now = [100.0]
    run = FakeRun(exc=subprocess.TimeoutExpired("osascript", 45))
    notes = NotesConnector(runner=run, clock=lambda: now[0])
    with pytest.raises(ConnectorError):
        notes.search("x")
    with pytest.raises(ConnectorError):
        notes.search("x")  # inside the short back-off: no second osascript run
    assert len(run.calls) == 1
    now[0] += 120
    with pytest.raises(ConnectorError):
        notes.search("x")
    assert len(run.calls) == 2


def test_notes_real_permission_error_still_locks():
    run = FakeRun(code=1, err="Not authorized to send Apple events to Notes. (-1743)")
    notes = NotesConnector(runner=run)
    assert "Automation" in notes.search("x")
    assert not notes.gate.allowed()


def test_notes_timeout_default_is_longer_and_script_gets_a_budget():
    run = FakeRun(out="")
    notes = NotesConnector(runner=run)
    notes.search("")
    argv, kw = run.calls[0]
    assert kw["timeout"] >= 40
    budget = int(argv[-1])
    assert 5 <= budget < kw["timeout"]  # the script stops itself before the process timeout
    assert "current date" in argv[2]
    for verb in ("delete", "make new", "set body", "set name", "move "):
        assert verb not in argv[2].lower()


def test_notes_partial_scan_is_reported():
    run = FakeRun(out="A\x1fbody\x1e\x1d")
    out = NotesConnector(runner=run).search("")
    assert "stopped early" in out and "A" in out


def test_music_timeout_keeps_permission_semantics():
    from jarvis.connectors.apple_music import MusicConnector

    m = MusicConnector(runner=FakeRun(exc=subprocess.TimeoutExpired("osascript", 10)))
    assert "Automation" in m.now_playing()


# ---------------- F24: total deadline ----------------


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_guarded_get_total_deadline_across_redirects(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(common.time, "monotonic", clock)

    class Slow:
        def fetch(self, url, timeout, max_bytes):
            clock.t += 8.0
            return FetchResult(302, {"location": "https://a.example.com/next"}, b"", "93.184.216.34")

    with pytest.raises(ConnectorError, match="time"):
        guarded_get("https://a.example.com/", Slow(), total_timeout_s=20, max_redirects=10)


def test_guarded_get_passes_remaining_time_to_fetcher(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(common.time, "monotonic", clock)
    seen = []

    class Rec:
        def fetch(self, url, timeout, max_bytes):
            seen.append(timeout)
            clock.t += 6.0
            if len(seen) == 1:
                return FetchResult(302, {"location": "https://a.example.com/2"}, b"", "93.184.216.34")
            return FetchResult(200, {}, b"ok", "93.184.216.34")

    assert guarded_get("https://a.example.com/", Rec(), timeout=10, total_timeout_s=12) == b"ok"
    assert seen[0] == 10 and seen[1] <= 6.01


def _fake_conn_module(monkeypatch, clock, drip=1.0):
    class Sock:
        def getpeername(self):
            return ("93.184.216.34", 443)

        def settimeout(self, t):
            pass

    class Resp:
        status = 200

        def getheaders(self):
            return []

        def read(self, n=-1):
            clock.t += drip
            return b"x"

    class Conn:
        def __init__(self, host, port=None, timeout=None, **kw):
            self.sock = Sock()

        def request(self, *a, **k):
            pass

        def getresponse(self):
            return Resp()

        def close(self):
            pass

    monkeypatch.setattr(common.http.client, "HTTPSConnection", Conn)


def test_slow_drip_body_hits_the_wall_clock_cap(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(common.time, "monotonic", clock)
    _fake_conn_module(monkeypatch, clock, drip=3.0)
    with pytest.raises(ConnectorError, match="time"):
        HttpFetcher(pin_ip=False).fetch("https://a.example.com/", 10, 1_000_000)
    assert clock.t < 30  # stopped after a few drips, not after a million bytes


# ---------------- F24: port restriction ----------------


class _Ok:
    def fetch(self, url, timeout, max_bytes):
        return FetchResult(200, {}, b"x", "93.184.216.34")


def test_non_443_port_refused_by_default():
    with pytest.raises(ConnectorError, match="port"):
        guarded_get("https://good.example.com:8443/a", _Ok(), allowed_domains=["example.com"])
    with pytest.raises(ConnectorError, match="port"):
        guarded_get("https://good.example.com:22/a", _Ok())


def test_explicit_443_and_default_port_ok():
    assert guarded_get("https://good.example.com:443/a", _Ok(), allowed_domains=["example.com"]) == b"x"
    assert guarded_get("https://good.example.com/a", _Ok(), allowed_domains=["example.com"]) == b"x"


def test_allowlist_entry_with_port_opens_that_port_only():
    allow = ["feeds.example.com:8443"]
    assert guarded_get("https://feeds.example.com:8443/a", _Ok(), allowed_domains=allow) == b"x"
    with pytest.raises(ConnectorError, match="port"):
        guarded_get("https://feeds.example.com:9000/a", _Ok(), allowed_domains=allow)
    assert guarded_get("https://feeds.example.com/a", _Ok(), allowed_domains=allow) == b"x"  # 443 stays allowed


def test_bad_port_is_a_connector_error():
    with pytest.raises(ConnectorError):
        guarded_get("https://good.example.com:99999/a", _Ok())


def test_redirect_to_other_port_is_refused():
    class Redir:
        def fetch(self, url, timeout, max_bytes):
            return FetchResult(302, {"location": "https://a.example.com:8080/x"}, b"", "93.184.216.34")

    with pytest.raises(ConnectorError, match="port"):
        guarded_get("https://a.example.com/", Redir())


# ---------------- F24: IP pin ----------------


def _pin_env(monkeypatch, addrs):
    dialed = []

    class Sock:
        def getpeername(self):
            return (dialed[-1][0], 443)

        def settimeout(self, t):
            pass

    class Resp:
        status = 200

        def getheaders(self):
            return []

        def read(self, n=-1):
            return b""

    class Conn:
        instances = []

        def __init__(self, host, port=None, timeout=None, **kw):
            self.host, self.sock = host, None
            self.requested = False
            Conn.instances.append(self)

        def request(self, *a, **k):
            self.requested = True

        def getresponse(self):
            return Resp()

        def close(self):
            pass

    monkeypatch.setattr(common.http.client, "HTTPSConnection", Conn)

    def dial(ip, port, host, timeout):
        dialed.append((ip, port, host))
        return Sock()

    fetcher = HttpFetcher(resolver=lambda host, port: list(addrs), dialer=dial)
    return fetcher, dialed, Conn


def test_blocked_resolution_refused_before_any_request_is_sent(monkeypatch):
    fetcher, dialed, Conn = _pin_env(monkeypatch, ["127.0.0.1"])
    with pytest.raises(ConnectorError, match="private|local|SSRF"):
        fetcher.fetch("https://a.example.com/", 5, 1000)
    assert dialed == [] and not any(c.requested for c in Conn.instances)


def test_mixed_resolution_with_one_private_address_refused(monkeypatch):
    fetcher, dialed, Conn = _pin_env(monkeypatch, ["93.184.216.34", "10.0.0.5"])
    with pytest.raises(ConnectorError):
        fetcher.fetch("https://a.example.com/", 5, 1000)
    assert dialed == []


def test_connection_is_pinned_to_the_validated_ip_with_hostname_for_tls(monkeypatch):
    fetcher, dialed, Conn = _pin_env(monkeypatch, ["93.184.216.34"])
    res = fetcher.fetch("https://a.example.com/p", 5, 1000)
    assert dialed == [("93.184.216.34", 443, "a.example.com")]  # connect to the ip, TLS name = hostname
    assert Conn.instances[0].requested and res.status == 200 and res.peer_ip == "93.184.216.34"


def test_unresolvable_host_is_a_connector_error(monkeypatch):
    fetcher, dialed, Conn = _pin_env(monkeypatch, [])
    with pytest.raises(ConnectorError):
        fetcher.fetch("https://nope.example.com/", 5, 1000)


# ---------------- F27: read-only flag ----------------


def test_every_connector_tool_is_read_only_and_visible_to_channels():
    reg = ToolRegistry()
    cfg = {"connectors": {
        "enabled": True,
        "weather": {"enabled": True, "latitude": 1, "longitude": 2},
        "news": {"enabled": True, "feeds": ["https://a.example.com/rss"], "allowed_domains": ["example.com"]},
        "apple_notes": {"enabled": True},
        "apple_music": {"enabled": True},
        "obsidian": {"enabled": True, "vault_path": "/tmp"},
    }}
    names = connectors.register_tools(reg, cfg)
    assert names and all(reg._specs[n].read_only for n in names)
    view = reg.read_only_view(allow=names)
    assert sorted(view.names()) == sorted(names)  # a channel `tools:` entry now works
