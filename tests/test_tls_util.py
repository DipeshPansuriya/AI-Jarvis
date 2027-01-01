"""Row 2368 H4: self-signed TLS material for the phone dashboard (system openssl, no new package)."""

import hashlib
import os
import ssl
import stat

import pytest

from jarvis import tls_util


def _mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_ensure_cert_creates_private_material(tmp_path):
    mat = tls_util.ensure_cert(tmp_path / "tls")
    assert _mode(tmp_path / "tls") == 0o700
    assert _mode(mat.key_path) == 0o600
    assert mat.cert_path.is_file() and mat.key_path.is_file()
    der = ssl.PEM_cert_to_DER_cert(mat.cert_path.read_text())
    assert mat.fingerprint == hashlib.sha256(der).hexdigest()
    assert len(mat.fingerprint) == 64
    # a server context can load it
    ctx = tls_util.server_context(mat)
    assert ctx.minimum_version >= ssl.TLSVersion.TLSv1_2


def test_ensure_cert_is_generated_once(tmp_path):
    first = tls_util.ensure_cert(tmp_path / "tls")
    second = tls_util.ensure_cert(tmp_path / "tls")
    assert first.fingerprint == second.fingerprint


def test_ensure_cert_regenerates_when_hosts_change(tmp_path):
    first = tls_util.ensure_cert(tmp_path / "tls")
    second = tls_util.ensure_cert(tmp_path / "tls", hosts=("127.0.0.1", "localhost", "192.168.1.20"))
    assert first.fingerprint != second.fingerprint
    assert _mode(second.key_path) == 0o600


@pytest.mark.parametrize("bad", ["a b", "x;rm -rf /", "-evil", "host\nname", "", "a" * 300, "DNS:evil,IP:1.1.1.1"])
def test_bad_host_names_are_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        tls_util.ensure_cert(tmp_path / "tls", hosts=("127.0.0.1", bad))


def test_openssl_uses_argv_list_without_shell(tmp_path, monkeypatch):
    calls = []
    real = tls_util.subprocess.run

    def spy(cmd, *a, **kw):
        calls.append((cmd, kw))
        return real(cmd, *a, **kw)

    monkeypatch.setattr(tls_util.subprocess, "run", spy)
    tls_util.ensure_cert(tmp_path / "tls")
    cmd, kw = calls[0]
    assert isinstance(cmd, list) and cmd[0] == "/usr/bin/openssl"
    assert not kw.get("shell")


def test_missing_openssl_is_a_clean_error(tmp_path, monkeypatch):
    monkeypatch.setattr(tls_util, "OPENSSL", str(tmp_path / "nope"))
    with pytest.raises(tls_util.TlsError):
        tls_util.ensure_cert(tmp_path / "tls")
