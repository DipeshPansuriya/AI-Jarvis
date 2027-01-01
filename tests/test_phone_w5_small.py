"""Row 2388 Lane W5: N-04 Expect, N-05 odd HTTP versions, N-07 cert pair read (127.0.0.1 only, no audio)."""

import ssl
from pathlib import Path

import pytest
from test_phone_laneP import status_of, tls
from test_phone_server import env  # noqa: F401  (shared fixture)

SRC = Path(__file__).resolve().parents[1] / "src" / "jarvis"


def test_expect_100_continue_is_not_answered_with_100(env):
    sock = tls(env)
    try:
        sock.sendall(
            b"PUT /phone/api/chat HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nExpect: 100-continue\r\nContent-Length: 5\r\n\r\n" % env.port
        )
        reply = b""
        sock.settimeout(3)
        try:
            while chunk := sock.recv(65536):
                reply += chunk
        except (OSError, ssl.SSLError):
            pass  # the server may drop the connection; the reply so far is checked
        assert b"100 Continue" not in reply and status_of(reply) == 417
    finally:
        sock.close()


@pytest.mark.parametrize("version", ["HTTP/9.9", "HTTP/0.9", "HTTP/2.0", "HTTP/1.1x"])
def test_odd_http_versions_get_a_real_status_line_and_security_headers(env, version):
    sock = tls(env)
    try:
        sock.sendall(f"GET /phone/api/status {version}\r\nHost: 127.0.0.1:{env.port}\r\n\r\n".encode())
        reply = b""
        sock.settimeout(3)
        try:
            while chunk := sock.recv(65536):
                reply += chunk
        except (OSError, ssl.SSLError):
            pass  # the server may drop the connection; the reply so far is checked
        assert reply.startswith(b"HTTP/1."), reply[:60]
        assert b"x-content-type-options" in reply.lower()
    finally:
        sock.close()


def test_refresh_tls_survives_a_half_replaced_cert_pair(env, monkeypatch):
    """N-07: a key/cert mismatch while the CLI replaces the pair keeps the old context, nothing half-applied."""
    from jarvis import tls_util

    old = env.service.fingerprint
    monkeypatch.setattr(tls_util, "fingerprint_of", lambda path: "f" * 64)  # the file on disk looks new...

    class Torn:
        def load_cert_chain(self, *args, **kwargs):
            raise ssl.SSLError("key values mismatch")  # ...but the key is still the old one

    real_ctx = env.httpd._tls_ctx
    env.httpd._tls_ctx = Torn()
    try:
        env.httpd.refresh_tls()  # must not raise
        assert env.service.fingerprint == old
    finally:
        env.httpd._tls_ctx = real_ctx
    status, _, _ = env.request("GET", "/phone")
    assert status == 200  # the running server still answers


def test_refresh_tls_reads_the_pair_under_the_shared_lock():
    text = (SRC / "webui.py").read_text()
    assert "tls_util.shared_lock" in text
    assert "def shared_lock" in (SRC / "tls_util.py").read_text()
