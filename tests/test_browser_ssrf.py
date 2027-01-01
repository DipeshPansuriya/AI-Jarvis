"""N1: SSRF guard handles IPv4 shorthand/mixed forms and resolves hostnames."""

import pytest

from jarvis import browser_guard
from jarvis.browser_guard import BrowserBlocked, DomainPolicy


@pytest.fixture(autouse=True)
def fake_dns(monkeypatch):
    table = {
        "127.0.0.1.nip.io": ["127.0.0.1"],
        "rebind.example.org": ["93.184.216.34", "10.0.0.5"],
        "v6.example.org": ["fd00::1"],
        "mapped.example.org": ["::ffff:127.0.0.1"],
        "public.example.org": ["93.184.216.34"],
    }

    def resolve(host):
        if host in table:
            return table[host]
        raise OSError("no such host")

    monkeypatch.setattr(browser_guard, "_resolve_host", resolve)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.1/",
        "http://10.1/",
        "http://0x7f.0.0.1/",
        "http://0177.0.0.1/",
        "http://0177.1/",
        "http://100.100.100.200/",
        "http://0/",
        "http://0.0.0.0/",
        "http://[::ffff:127.0.0.1]/",
        "http://[fd00::1]/",
        "http://[fe80::1]/",
        "http://127.0.0.1.nip.io/",
        "http://rebind.example.org/",
        "http://v6.example.org/",
        "http://mapped.example.org/",
        "http://192.168.0.1:8080/",
        "http://224.0.0.1/",
    ],
)
def test_hostile_hosts_blocked(url):
    with pytest.raises(BrowserBlocked):
        DomainPolicy().check(url)


def test_public_host_allowed():
    DomainPolicy().check("https://public.example.org/")
    DomainPolicy().check("https://93.184.216.34/")


def test_unresolvable_public_name_is_not_blocked_by_dns_failure():
    # The browser cannot reach it either; other policy layers still apply.
    DomainPolicy().check("https://nonexistent.example.net/")


def test_private_block_disabled_skips_resolution():
    assert DomainPolicy(block_private_hosts=False).is_allowed("http://127.1/")
