"""Outbound TLS dials ask for TLS 1.2 or newer themselves, not only by library default."""

import socket
import ssl

import pytest

from jarvis import egress
from jarvis.connectors import common


@pytest.mark.parametrize("dial", [egress._dial_tls, common._dial], ids=["egress", "connectors"])
def test_dial_sets_tls_1_2_as_the_minimum(dial, monkeypatch):
    class Context:
        minimum_version = None

        def wrap_socket(self, raw, server_hostname):
            return self.minimum_version

    monkeypatch.setattr(ssl, "create_default_context", Context)
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: object())
    assert dial("192.0.2.1", 443, "example.com", 1) == ssl.TLSVersion.TLSv1_2
