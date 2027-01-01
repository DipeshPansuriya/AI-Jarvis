"""DNS rebinding: after the browser connects, the connected peer IP is checked
against the same block list as the URL host (a name can resolve public at check
time and private at connect time)."""

import pytest

from jarvis import browser_guard
from jarvis.browser import FakeBrowserBackend, Page, RealBrowserBackend
from jarvis.browser_guard import BrowserBlocked, BrowserSession, peer_ip_blocked


@pytest.fixture(autouse=True)
def public_dns(monkeypatch):
    monkeypatch.setattr(browser_guard, "_resolve_host", lambda host: ["93.184.216.34"])


@pytest.mark.parametrize(
    "ip,blocked",
    [
        ("127.0.0.1", True), ("10.0.0.5", True), ("169.254.169.254", True),
        ("[::1]", True), ("::ffff:192.168.1.1", True), ("fe80::1%en0", True),
        ("93.184.216.34", False), ("[2606:2800:220:1::1]", False), ("", False),
    ],
)
def test_peer_ip_blocked(ip, blocked):
    assert peer_ip_blocked(ip) is blocked


def test_peer_ip_unparsable_is_blocked():
    assert peer_ip_blocked("not-an-ip") is True


class _RebindBackend(FakeBrowserBackend):
    """Looks public by name, but the connection landed on a private address."""

    def open(self, url):
        return Page(url=url, title="t", text="secret internal page", backend="rebind", peer_ips=("10.0.0.5",))


def _session(backend, tmp_path):
    from jarvis.browser_guard import AuditLog, DomainPolicy

    return BrowserSession(backend, DomainPolicy(), audit=AuditLog(tmp_path / "audit.jsonl"))


def test_session_refuses_page_whose_connected_peer_is_private(tmp_path):
    session = _session(_RebindBackend(), tmp_path)
    with pytest.raises(BrowserBlocked, match="connected address"):
        session.open("https://rebind.example.org/")
    assert session.current is None


def test_session_allows_public_peer_and_missing_peer(tmp_path):
    class Ok(FakeBrowserBackend):
        def open(self, url):
            return Page(url=url, text="hello world content", peer_ips=("93.184.216.34",))

    class NoInfo(FakeBrowserBackend):
        def open(self, url):
            return Page(url=url, text="hello world content")

    got = _session(Ok(), tmp_path).open("https://example.com/")
    assert got.text
    got = _session(NoInfo(), tmp_path).open("https://example.com/")
    assert got.text


def test_real_backend_reads_peer_ip_from_cdp_response_events(tmp_path):
    from tests.test_browser import FakeBrowserUseModule, FakeHelpers
    from jarvis.browser import _HarnessDriver

    class Helpers(FakeHelpers):
        def drain_events(self):
            return [
                {"method": "Network.responseReceived",
                 "params": {"type": "Image", "response": {"remoteIPAddress": "9.9.9.9"}}},
                {"method": "Network.responseReceived",
                 "params": {"type": "Document", "response": {"remoteIPAddress": "127.0.0.1"}}},
                {"method": "Network.responseReceived",
                 "params": {"type": "Document", "response": {"remoteIPAddress": "[::1]"}}},
            ]

    driver = _HarnessDriver(
        profile_dir=str(tmp_path / "p"),
        modules={"browser_use": FakeBrowserUseModule, "helpers": Helpers()},
    )
    page = RealBrowserBackend({"profile_dir": str(tmp_path / "p")}, driver=driver).open("https://example.com")
    assert page.peer_ips == ("127.0.0.1", "[::1]")
