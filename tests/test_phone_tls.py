"""Row 2378 P-10: the phone certificate is a leaf (CA:FALSE) with the right usage, real expiry is read from the cert."""

import json
import ssl
import subprocess
import threading
import time

from jarvis import tls_util


def _text(cert_path) -> str:
    return subprocess.run(
        [tls_util.OPENSSL, "x509", "-noout", "-text", "-in", str(cert_path)], capture_output=True, text=True, check=True
    ).stdout


def test_cert_is_a_leaf_for_server_auth_with_the_advertised_san(tmp_path):
    mat = tls_util.ensure_cert(tmp_path / "tls", hosts=("127.0.0.1", "localhost", "192.168.1.20"))
    text = _text(mat.cert_path)
    assert "CA:FALSE" in text and "CA:TRUE" not in text
    assert "Digital Signature" in text and "Key Cert Sign" not in text and "CRL Sign" not in text
    assert "TLS Web Server Authentication" in text and "Client Authentication" not in text
    assert "IP Address:192.168.1.20" in text and "IP Address:127.0.0.1" in text and "DNS:localhost" in text
    assert "ecdsa" in text.lower() or "id-ecPublicKey" in text


def test_extensions_are_marked_critical(tmp_path):
    text = _text(tls_util.ensure_cert(tmp_path / "tls").cert_path)
    assert "X509v3 Basic Constraints: critical" in text and "X509v3 Key Usage: critical" in text


def test_lifetime_is_under_the_398_day_phone_limit_and_read_from_the_cert(tmp_path):
    mat = tls_util.ensure_cert(tmp_path / "tls")
    left = tls_util.cert_not_after(mat.cert_path) - time.time()
    assert 300 * 86400 < left <= 398 * 86400
    assert tls_util.CERT_DAYS <= 398


def test_a_legacy_cert_without_the_new_extensions_is_renewed(tmp_path):
    first = tls_util.ensure_cert(tmp_path / "tls")
    meta = tmp_path / "tls" / "meta.json"
    data = json.loads(meta.read_text())
    data.pop("profile", None)  # what a certificate made before this fix looks like
    meta.write_text(json.dumps(data))
    second = tls_util.ensure_cert(tmp_path / "tls")
    assert second.fingerprint != first.fingerprint
    assert "CA:FALSE" in _text(second.cert_path)
    assert json.loads(meta.read_text())["profile"] == tls_util.PROFILE


def test_expiry_comes_from_the_certificate_not_from_meta_json(tmp_path, monkeypatch):
    monkeypatch.setattr(tls_util, "CERT_DAYS", 5)
    short = tls_util.ensure_cert(tmp_path / "tls")
    monkeypatch.undo()
    meta = tmp_path / "tls" / "meta.json"
    data = json.loads(meta.read_text())
    data["not_after"] = time.time() + 999 * 86400  # a lying meta file
    meta.write_text(json.dumps(data))
    renewed = tls_util.ensure_cert(tmp_path / "tls")
    assert renewed.fingerprint != short.fingerprint
    assert tls_util.cert_not_after(renewed.cert_path) - time.time() > 300 * 86400


def test_days_left_helper_reports_the_real_remaining_time(tmp_path):
    mat = tls_util.ensure_cert(tmp_path / "tls")
    assert 300 < tls_util.cert_days_left(mat.cert_path) <= 365
    assert tls_util.cert_days_left(tmp_path / "missing.pem") == 0.0


def test_concurrent_generation_leaves_a_matching_key_and_cert(tmp_path):
    errors = []

    def go():
        try:
            tls_util.ensure_cert(tmp_path / "tls")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=go) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors
    final = tls_util.ensure_cert(tmp_path / "tls")
    ctx = tls_util.server_context(final)  # raises if the key does not belong to the cert
    assert isinstance(ctx, ssl.SSLContext)
    assert not list((tmp_path / "tls").glob("*.tmp"))
