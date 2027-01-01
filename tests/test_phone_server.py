"""Row 2368 H4: the phone HTTPS server over a real local TLS client (127.0.0.1 only, no audio, no LAN)."""

import http.client
import json
import os
import socket
import ssl
import threading
import time
from pathlib import Path

import pytest

from jarvis import phone, webui
from jarvis.conversations import ConversationStore
from jarvis.webui import JarvisApp

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config" / "jarvis.yaml"
SECRET_MESSAGE = "my-private-message-zebra-42"


class PhoneEnv:
    def __init__(self, httpd, store, app, ctx, tmp_path):
        self.httpd, self.store, self.app, self.ctx, self.tmp_path = httpd, store, app, ctx, tmp_path
        self.port = httpd.server_address[1]
        self.service = httpd.phone
        self.chat_calls: list = []

    def request(self, method, path, body=None, headers=None, token=None):
        headers = dict(headers or {})
        if token:
            headers["Authorization"] = "Bearer " + token
        payload = None
        if body is not None:
            if isinstance(body, (dict, list)):
                payload = json.dumps(body).encode()
                headers.setdefault("Content-Type", "application/json")
            else:
                payload = body
        conn = http.client.HTTPSConnection("127.0.0.1", self.port, context=self.ctx, timeout=10)
        try:
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            try:
                data = json.loads(raw)
            except ValueError:
                data = raw
            return resp.status, dict(resp.getheaders()), data
        finally:
            conn.close()

    def flow(self, cid, code):
        """hello -> person confirms the short fingerprint -> complete, as the phone page does. -> (status, body)."""
        nonce = "n" * 16
        status, _, hello = self.request("POST", "/phone/api/pair/hello", {"cid": cid, "nonce": nonce})
        assert status == 200
        assert hello["proof"] == phone.expected_proof(code, nonce, self.service.fingerprint)
        shown = phone.short_fingerprint(self.service.fingerprint)  # what the person read on the Mac and the phone
        status, _, ok = self.request("POST", "/phone/api/pair/confirm", {"cid": cid, "code": code, "fp": shown})
        assert status == 200 and ok["ok"] is True, ok
        status, _, done = self.request("POST", "/phone/api/pair/complete", {"cid": cid, "code": code})
        return status, done

    def pair(self, name="Test phone"):
        cid, code = self.store.create_code(name)
        status, done = self.flow(cid, code)
        assert status == 200, done
        return done["token"]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv(phone.PHONE_DIR_ENV, str(tmp_path / "phone"))
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "none.yaml"))
    monkeypatch.setenv("JARVIS_CONVERSATIONS_DB", str(tmp_path / "conv.db"))
    app = JarvisApp(CONFIG_PATH)
    app._audio_dir = tmp_path / "audio"
    app._audio_dir.mkdir()
    cfg = phone.PhoneConfig(enabled=True, port=0, rate_per_min=60)
    store = phone.PhoneStore(tmp_path / "phone")
    httpd = webui.create_phone_server(app, cfg, store)
    ctx = ssl.create_default_context(cafile=str(tmp_path / "phone" / "tls" / "cert.pem"))
    e = PhoneEnv(httpd, store, app, ctx, tmp_path)

    def fake_chat(message, history=None, profile=None):
        e.chat_calls.append({"message": message, "history": history, "profile": profile})
        return {"ok": True, "data": {"reply": "hi there", "elapsed_ms": 5}}

    monkeypatch.setattr(app, "chat", fake_chat)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    yield e
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


# ---- binding + TLS ------------------------------------------------------------------------------


def test_binds_loopback_only(env):
    assert env.httpd.server_address[0] == "127.0.0.1"


def test_refuses_non_loopback_bind_without_allow_lan(tmp_path, monkeypatch):
    monkeypatch.setenv(phone.PHONE_DIR_ENV, str(tmp_path / "phone"))
    app = JarvisApp(CONFIG_PATH)
    cfg = phone.PhoneConfig(enabled=True, allow_lan=False, bind_host="0.0.0.0", port=0)
    with pytest.raises(ValueError):
        webui.create_phone_server(app, cfg, phone.PhoneStore(tmp_path / "phone"))


def test_plain_http_to_the_tls_port_gets_nothing(env):
    conn = http.client.HTTPConnection("127.0.0.1", env.port, timeout=5)
    with pytest.raises((http.client.HTTPException, OSError)):
        conn.request("GET", "/phone")
        conn.getresponse().read()


def test_served_cert_matches_fingerprint(env):
    import hashlib

    with socket.create_connection(("127.0.0.1", env.port), timeout=5) as raw:
        with env.ctx.wrap_socket(raw, server_hostname="127.0.0.1") as tls:
            der = tls.getpeercert(binary_form=True)
            assert tls.version() in ("TLSv1.2", "TLSv1.3")
    assert hashlib.sha256(der).hexdigest() == env.service.fingerprint


# ---- page ---------------------------------------------------------------------------------------


def test_page_is_served_without_secrets_or_external_assets(env):
    status, headers, body = env.request("GET", "/phone")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    html = body.decode()
    assert 'type="text"' in html or "<textarea" in html or "<input" in html
    assert 'id="mic"' in html and 'aria-label' in html and 'lang="en"' in html
    assert "csrf" not in html.lower() and "jarvis-token" not in html
    assert "src=\"http" not in html and "href=\"http" not in html and "//cdn" not in html
    assert "nonce-" in headers["Content-Security-Policy"] and "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    nonce = headers["Content-Security-Policy"].split("'nonce-")[1].split("'")[0]
    assert f'nonce="{nonce}"' in html
    # HEAD works, no body
    status, _, _ = env.request("HEAD", "/phone")
    assert status == 200


# ---- pairing ------------------------------------------------------------------------------------


def test_pair_then_use_status(env):
    token = env.pair("My iPhone")
    status, _, data = env.request("GET", "/phone/api/status", token=token)
    assert status == 200 and data["ok"] is True
    assert data["data"]["device"]["name"] == "My iPhone"
    # status must not leak config path, base urls, or bind info
    text = json.dumps(data)
    assert "base_url" not in text and "config" not in data["data"] and "bind" not in data["data"]


def test_wrong_code_expired_code_and_reused_code_are_refused(env):
    cid, code = env.store.create_code("p")
    status, _, data = env.request("POST", "/phone/api/pair/complete", {"cid": cid, "code": "wrong-code-wrong-code-1"})
    assert status == 403 and data["ok"] is False
    old_cid, old_code = env.store.create_code("p", ttl_s=120, now=time.time() - 1000)
    status, _, _ = env.request("POST", "/phone/api/pair/complete", {"cid": old_cid, "code": old_code})
    assert status == 403
    status, done = env.flow(cid, code)
    assert status == 200
    status, _, _ = env.request("POST", "/phone/api/pair/complete", {"cid": cid, "code": code})
    assert status == 403  # reused


def test_hello_for_unknown_or_spent_code_gives_no_proof(env):
    status, _, data = env.request("POST", "/phone/api/pair/hello", {"cid": "0" * 16, "nonce": "n" * 16})
    assert status == 403 and "proof" not in data


def test_lockout_is_per_address_and_only_for_wrong_codes_on_a_live_code(env):
    """P-03: guessing at a LIVE code id locks that address; junk ids never lock anyone."""
    cid, code = env.store.create_code("p")
    other_cid, _ = env.store.create_code("q")
    for _ in range(5):  # junk code ids: throttled at most, never a lock
        status, _, _ = env.request("POST", "/phone/api/pair/complete", {"cid": "f" * 16, "code": "x" * 22})
        assert status == 403
    status, _, done = env.request("POST", "/phone/api/pair/complete", {"cid": cid, "code": code})
    assert status == 409 and "confirm" in done["error"]  # not locked: reached the confirm gate
    for _ in range(5):  # real guessing against a live code id
        status, _, _ = env.request("POST", "/phone/api/pair/complete", {"cid": other_cid, "code": "x" * 22})
        assert status == 403
    status, _, _ = env.request("POST", "/phone/api/pair/complete", {"cid": cid, "code": code})
    assert status == 429  # this address is locked now
    status, _, _ = env.request("POST", "/phone/api/pair/hello", {"cid": cid, "nonce": "n" * 16})
    assert status == 429


def test_blind_flood_is_throttled_but_the_real_pairing_still_works(env):
    """P-03 repro: 20+ bad requests used to lock pairing for everybody for 15 minutes."""
    env.service.gate = phone.FailureGate(blind_per_addr=10, blind_global=1000)
    codes = [env.request("POST", "/phone/api/pair/hello", {"cid": "e" * 16, "nonce": "n" * 16})[0] for _ in range(14)]
    assert codes[:10] == [403] * 10 and set(codes[10:]) == {429}
    token = env.pair("real phone")  # live code id: not throttled, not locked
    assert env.request("GET", "/phone/api/status", token=token)[0] == 200
    assert env.service.gate.locked("127.0.0.1") is False


def test_a_pairing_flood_from_many_addresses_never_locks_a_fresh_one(env):
    env.service.gate = phone.FailureGate(blind_per_addr=2, blind_global=1000)
    for i in range(60):
        env.service.gate.fail(f"10.9.{i}.1")
        env.service.gate.allow_blind(f"10.8.{i}.1")
    assert env.pair("still works")


@pytest.mark.parametrize(
    "body",
    [{}, {"cid": 5, "code": "x"}, {"cid": "a" * 16}, {"cid": "a" * 16, "code": ["x"]}, {"cid": "../../etc", "code": "x"}],
)
def test_pair_complete_validates_input(env, body):
    status, _, _ = env.request("POST", "/phone/api/pair/complete", body)
    assert status in (400, 403)


def test_hello_validates_nonce(env):
    cid, _ = env.store.create_code("p")
    for nonce in ("", "short", "x" * 500, "bad nonce with spaces!", 7):
        status, _, _ = env.request("POST", "/phone/api/pair/hello", {"cid": cid, "nonce": nonce})
        assert status in (400, 403)


# ---- tokens -------------------------------------------------------------------------------------


def test_missing_bad_and_misplaced_tokens_are_401(env):
    token = env.pair()
    for headers in ({}, {"Authorization": "Bearer nope"}, {"Authorization": "Basic abc"}, {"Authorization": token}):
        status, _, _ = env.request("GET", "/phone/api/status", headers=headers)
        assert status == 401
    status, _, _ = env.request("GET", "/phone/api/status?token=" + token)
    assert status == 401
    status, _, _ = env.request("GET", "/phone/api/status", headers={"Cookie": "token=" + token})
    assert status == 401
    status, _, _ = env.request("POST", "/phone/api/chat", {"message": "hi", "token": token})
    assert status == 401


def test_revoked_token_stops_working_immediately(env):
    token = env.pair("a")
    other = env.pair("b")
    assert env.request("GET", "/phone/api/status", token=token)[0] == 200
    assert env.store.revoke("a") == 1
    assert env.request("GET", "/phone/api/status", token=token)[0] == 401
    assert env.request("GET", "/phone/api/status", token=other)[0] == 200
    env.store.revoke_all()
    assert env.request("GET", "/phone/api/status", token=other)[0] == 401


def test_logout_revokes_own_token(env):
    token = env.pair()
    status, _, _ = env.request("POST", "/phone/api/logout", {}, token=token)
    assert status == 200
    assert env.request("GET", "/phone/api/status", token=token)[0] == 401


def test_per_device_rate_limit(env):
    env.service.rate = phone.RateWindow(limit=3, window_s=60)
    token = env.pair()
    codes = [env.request("GET", "/phone/api/status", token=token)[0] for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]


# ---- allowlist ----------------------------------------------------------------------------------


ADMIN_PATHS = [
    "/", "/index.html", "/api/status", "/api/overview", "/api/memory?q=x", "/api/reminders", "/api/calendar", "/api/media",
    "/api/browser", "/api/config", "/api/platform/skills", "/api/platform/presets", "/api/platform/schedules",
    "/api/voice/audio/" + "0" * 32 + ".wav", "/shots/a.png", "/favicon.ico",
    "/phone/api/config", "/phone/api/memory", "/phone/api/files", "/phone/api/tools", "/phone/api/desktop",
    "/phone/api/reminders", "/phone/api/overview", "/phone/api", "/phone/api/", "/phoneX", "/phone/../api/config",
    "/phone/api/status/../config", "//api/config", "/phone/%2e%2e/api/config", "/phone/api/chat/", "/phone/static/x",
]


@pytest.mark.parametrize("path", ADMIN_PATHS)
def test_admin_and_unknown_get_paths_are_404_even_with_a_valid_token(env, path):
    token = env.pair()
    status, _, _ = env.request("GET", path, token=token)
    assert status == 404


@pytest.mark.parametrize(
    "path",
    ["/api/chat", "/api/voice", "/api/platform/presets/x/install", "/api/platform/schedules/1/run", "/phone/api/config",
     "/phone/api/memory", "/phone/api/remember", "/phone/api/tools/run", "/phone/api/control", "/phone/api/files/write",
     "/phone/api/platform/presets/x/install", "/phone/api/schedules/1/run"],
)
def test_admin_and_unknown_post_paths_are_404(env, path):
    token = env.pair()
    status, _, _ = env.request("POST", path, {"message": "x"}, token=token)
    assert status == 404


@pytest.mark.parametrize("method", ["PUT", "DELETE", "PATCH", "OPTIONS", "TRACE", "CONNECT"])
def test_other_methods_are_refused(env, method):
    token = env.pair()
    status, _, _ = env.request(method, "/phone/api/chat", {"message": "x"}, token=token)
    assert status in (405, 501, 400)


def test_wrong_method_on_a_known_route_is_405(env):
    token = env.pair()
    assert env.request("POST", "/phone/api/status", {}, token=token)[0] == 405
    assert env.request("GET", "/phone/api/chat", token=token)[0] == 405
    assert env.request("GET", "/phone/api/pair/complete")[0] == 405


def test_no_mutation_by_phone_routes(env):
    """Chat and voice never get the profile/tool knobs of the admin API."""
    token = env.pair()
    status, _, data = env.request(
        "POST", "/phone/api/chat",
        {"message": "hello", "profile": "evil", "tools": ["file_write"], "confirmed": True, "path": "/etc/x"}, token=token,
    )
    assert status == 200 and data["data"]["reply"] == "hi there"
    call = env.chat_calls[-1]
    assert call["message"] == "hello" and call["profile"] is None


def test_chat_error_hides_endpoint_hint(env, monkeypatch):
    monkeypatch.setattr(env.app, "chat", lambda *a, **k: {"ok": False, "error": "down", "hint": "http://secret-host:1/v1"})
    token = env.pair()
    status, _, data = env.request("POST", "/phone/api/chat", {"message": "x"}, token=token)
    assert status == 502 and "hint" not in data and "secret-host" not in json.dumps(data)


def test_chat_validation(env):
    token = env.pair()
    assert env.request("POST", "/phone/api/chat", {"message": 5}, token=token)[0] == 400
    assert env.request("POST", "/phone/api/chat", b"not json", headers={"Content-Type": "application/json"}, token=token)[0] == 400
    assert env.request("POST", "/phone/api/chat", b"[1]", headers={"Content-Type": "application/json"}, token=token)[0] == 400
    assert env.request("POST", "/phone/api/chat", b"[" * 30000, headers={"Content-Type": "application/json"}, token=token)[0] == 400
    assert env.request("POST", "/phone/api/chat", b'{"message":"x"}', headers={"Content-Type": "text/plain"}, token=token)[0] == 415


def test_conversations_list(env):
    store = ConversationStore(os.environ["JARVIS_CONVERSATIONS_DB"])
    cid = store.create("Trip plan")
    store.append(cid, "user", "hello")
    token = env.pair()
    status, _, data = env.request("GET", "/phone/api/conversations", token=token)
    assert status == 200
    assert [c["title"] for c in data["data"]["conversations"]] == ["Trip plan"]
    assert env.request("GET", "/phone/api/conversations")[0] == 401
    status, _, _ = env.request("GET", "/phone/api/conversations?limit=abc", token=token)
    assert status == 200


def test_voice_route_reuses_the_voice_path_and_rewrites_the_audio_url(env, monkeypatch):
    seen = {}

    def fake_voice(audio, mime="", history=None):
        seen["len"], seen["mime"] = len(audio), mime
        return {"ok": True, "data": {"transcript": "t", "reply": "r", "audio_url": "/api/voice/audio/" + "a" * 32 + ".wav"}}

    monkeypatch.setattr(env.app, "voice", fake_voice)
    token = env.pair()
    status, _, data = env.request("POST", "/phone/api/voice", b"RIFFxxxx", headers={"Content-Type": "audio/webm"}, token=token)
    assert status == 200 and seen == {"len": 8, "mime": "audio/webm"}
    assert data["data"]["audio_url"] == "/phone/api/voice/audio/" + "a" * 32 + ".wav"
    assert env.request("POST", "/phone/api/voice", b"RIFFxxxx", headers={"Content-Type": "audio/webm"})[0] == 401
    assert env.request("POST", "/phone/api/voice", b"x", headers={"Content-Type": "text/plain"}, token=token)[0] == 415


def test_voice_error_status_is_passed_through(env, monkeypatch):
    monkeypatch.setattr(env.app, "voice", lambda *a, **k: {"ok": False, "error": "no speech", "status": 422})
    token = env.pair()
    status, _, data = env.request("POST", "/phone/api/voice", b"abcd", headers={"Content-Type": "audio/webm"}, token=token)
    assert status == 422 and data["ok"] is False and "status" not in data


def test_voice_audio_download_and_traversal(env):
    name = "b" * 32 + ".wav"
    (env.app._audio_dir / name).write_bytes(b"RIFFfake")
    token = env.pair()
    status, headers, body = env.request("GET", "/phone/api/voice/audio/" + name, token=token)
    assert status == 200 and headers["Content-Type"] == "audio/wav" and body == b"RIFFfake"
    assert env.request("GET", "/phone/api/voice/audio/" + name)[0] == 401
    for bad in ("../x.wav", "..%2f..%2fetc%2fpasswd", "%2e%2e%2f" + name, "x.wav", name + "/../" + name):
        assert env.request("GET", "/phone/api/voice/audio/" + bad, token=token)[0] == 404


# ---- Host / Origin ------------------------------------------------------------------------------


def test_host_header_must_match_the_paired_host_and_port(env):
    token = env.pair()
    good = f"127.0.0.1:{env.port}"
    assert env.request("GET", "/phone/api/status", headers={"Host": good}, token=token)[0] == 200
    assert env.request("GET", "/phone/api/status", headers={"Host": f"localhost:{env.port}"}, token=token)[0] == 200
    for bad in ("evil.com", f"evil.com:{env.port}", "127.0.0.1", "127.0.0.1:1", f"127.0.0.1.evil.com:{env.port}",
                f"127.0.0.1:{env.port}.evil.com", "", f"[::1]:{env.port}", f"192.168.1.5:{env.port}"):
        for method, path, body in (("GET", "/phone", None), ("GET", "/phone/api/status", None),
                                   ("POST", "/phone/api/chat", {"message": "x"}),
                                   ("POST", "/phone/api/pair/hello", {"cid": "0" * 16, "nonce": "n" * 16})):
            status, _, _ = env.request(method, path, body, headers={"Host": bad}, token=token)
            assert status == 403, (bad, method, path)


def test_host_header_with_a_trailing_space_is_refused(env):
    """P1-17 (J-30): the exact Host match must not be defeated by padding."""
    token = env.pair()
    good = f"127.0.0.1:{env.port}"
    for bad in (good + " ", good + "   "):
        for method, path, body in (("GET", "/phone", None), ("GET", "/phone/api/status", None),
                                   ("POST", "/phone/api/chat", {"message": "x"}),
                                   ("POST", "/phone/api/pair/hello", {"cid": "0" * 16, "nonce": "n" * 16})):
            status, _, data = env.request(method, path, body, headers={"Host": bad}, token=token)
            assert status == 403, (bad, method, path, status, data)


def test_origin_must_be_our_https_origin_when_present(env):
    token = env.pair()
    me = f"https://127.0.0.1:{env.port}"
    assert env.request("POST", "/phone/api/chat", {"message": "x"}, headers={"Origin": me}, token=token)[0] == 200
    for bad in ("null", "https://evil.com", f"http://127.0.0.1:{env.port}", "https://127.0.0.1", f"https://127.0.0.1:{env.port}@evil.com",
                f"https://evil.com:{env.port}", "*"):
        assert env.request("POST", "/phone/api/chat", {"message": "x"}, headers={"Origin": bad}, token=token)[0] == 403, bad
        assert env.request("GET", "/phone/api/status", headers={"Origin": bad}, token=token)[0] == 403, bad


# ---- sizes --------------------------------------------------------------------------------------


def test_oversize_bodies_are_413_without_reading_them(env):
    token = env.pair()
    big = json.dumps({"message": "a" * (env.service.cfg.max_chat_bytes + 10)}).encode()
    assert env.request("POST", "/phone/api/chat", big, headers={"Content-Type": "application/json"}, token=token)[0] == 413
    huge = b"{" + b" " * (phone.MAX_PAIR_BODY + 10) + b"}"
    assert env.request("POST", "/phone/api/pair/hello", huge, headers={"Content-Type": "application/json"})[0] == 413
    limit = env.app.voice_cfg()["max_upload_bytes"]
    # lie about the length so the test does not send 10 MB: the server must refuse on the header alone
    conn = http.client.HTTPSConnection("127.0.0.1", env.port, context=env.ctx, timeout=10)
    conn.putrequest("POST", "/phone/api/voice")
    conn.putheader("Authorization", "Bearer " + token)
    conn.putheader("Content-Type", "audio/webm")
    conn.putheader("Content-Length", str(limit + 1))
    conn.endheaders()
    resp = conn.getresponse()
    assert resp.status == 413
    conn.close()


def test_missing_or_bad_content_length_is_400(env):
    token = env.pair()
    for length in ("-5", "abc"):
        conn = http.client.HTTPSConnection("127.0.0.1", env.port, context=env.ctx, timeout=10)
        conn.putrequest("POST", "/phone/api/chat")
        conn.putheader("Authorization", "Bearer " + token)
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", length)
        conn.endheaders()
        assert conn.getresponse().status == 400
        conn.close()
    conn = http.client.HTTPSConnection("127.0.0.1", env.port, context=env.ctx, timeout=10)
    conn.putrequest("POST", "/phone/api/chat")
    conn.putheader("Authorization", "Bearer " + token)
    conn.putheader("Content-Type", "application/json")
    conn.endheaders()
    assert conn.getresponse().status == 400
    conn.close()


# ---- audit --------------------------------------------------------------------------------------


def test_audit_has_events_but_no_message_text_tokens_or_codes(env):
    cid, code = env.store.create_code("Audit phone")
    _, done = env.flow(cid, code)
    token = done["token"]
    env.request("POST", "/phone/api/chat", {"message": SECRET_MESSAGE}, token=token)
    env.request("GET", "/phone/api/conversations?q=" + SECRET_MESSAGE, token=token)
    env.request("GET", "/phone/api/status", headers={"Host": "evil.com"})
    text = (env.tmp_path / "phone" / "audit.jsonl").read_text()
    rows = [json.loads(l) for l in text.splitlines()]
    events = [r["event"] for r in rows]
    assert "paired" in events and "request" in events
    assert any(r["path"] == "/phone/api/chat" and r["status"] == 200 for r in rows)
    assert SECRET_MESSAGE not in text and code not in text and token.split(".", 1)[1] not in text
    assert oct(os.stat(env.tmp_path / "phone" / "audit.jsonl").st_mode & 0o777) == "0o600"


# ---- admin dashboard guards untouched / pairing payload / start hook ----------------------------


def test_pairing_payload_has_fragment_secrets_and_a_working_code(env):
    cfg = phone.PhoneConfig(enabled=True, port=env.port)
    p = phone.pairing_payload(cfg, env.store, name="Qr phone", port=env.port)
    assert p["url"].startswith(f"https://127.0.0.1:{env.port}/phone#cid=")
    assert "fp=" + env.service.fingerprint in p["url"] and p["fingerprint"] == env.service.fingerprint
    assert p["ttl_s"] == 120 and 0 < p["expires_at"] - time.time() <= 120
    assert p["fingerprint_short"] == phone.short_fingerprint(env.service.fingerprint)
    status, done = env.flow(p["cid"], p["code"])
    assert status == 200
    status, _, data = env.request("GET", "/phone/api/status", token=done["token"])
    assert data["data"]["device"]["name"] == "Qr phone"


def test_qr_text_when_package_present():
    pytest.importorskip("qrcode")
    art = phone.qr_text("https://127.0.0.1:1/phone#x=1")
    assert art and "\n" in art


def test_start_phone_server_is_off_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv(phone.PHONE_DIR_ENV, str(tmp_path / "phone"))
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "none.yaml"))
    app = JarvisApp(CONFIG_PATH)
    assert webui.start_phone_server(app) is None
    assert not (tmp_path / "phone").exists() or not (tmp_path / "phone" / "tls").exists()


def test_start_phone_server_when_enabled_binds_loopback(tmp_path, monkeypatch):
    user = tmp_path / "user.yaml"
    user.write_text("phone:\n  enabled: true\n  port: 0\n")
    monkeypatch.setenv(phone.PHONE_DIR_ENV, str(tmp_path / "phone"))
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(user))
    app = JarvisApp(CONFIG_PATH)
    httpd = webui.start_phone_server(app)
    try:
        assert httpd is not None and httpd.server_address[0] == "127.0.0.1"
        ctx = ssl.create_default_context(cafile=str(tmp_path / "phone" / "tls" / "cert.pem"))
        conn = http.client.HTTPSConnection("127.0.0.1", httpd.server_address[1], context=ctx, timeout=10)
        conn.request("GET", "/phone")
        assert conn.getresponse().status == 200
        conn.close()
    finally:
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()


def test_enabled_but_lan_without_review_still_binds_loopback(tmp_path, monkeypatch):
    user = tmp_path / "user.yaml"
    user.write_text("phone:\n  enabled: true\n  port: 0\n  allow_lan: true\n")  # no advertise_host
    monkeypatch.setenv(phone.PHONE_DIR_ENV, str(tmp_path / "phone"))
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(user))
    httpd = webui.start_phone_server(JarvisApp(CONFIG_PATH))
    try:
        assert httpd is not None and httpd.server_address[0] == "127.0.0.1"
    finally:
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
