"""Row 2378 Lane P: fixes for the phone security review (P-01..P-13), reviewer repros as tests.

Everything runs against 127.0.0.1 with a real local TLS client: no LAN bind, no outward network, no audio.
"""

import hashlib
import json
import select
import socket
import ssl
import threading
import time
from pathlib import Path

import pytest
from test_phone_server import PhoneEnv, env  # noqa: F401  (shared fixture)

from jarvis import phone, webui

HTML = (Path(__file__).resolve().parents[1] / "src" / "jarvis" / "static" / "phone.html").read_text()


def tls(env_, timeout=5.0):
    raw_sock = socket.create_connection(("127.0.0.1", env_.port), timeout=timeout)
    return env_.ctx.wrap_socket(raw_sock, server_hostname="127.0.0.1")


def exchange(env_, data: bytes, timeout=5.0) -> bytes:
    """Send raw bytes, read until the server closes or goes quiet."""
    sock = tls(env_, timeout)
    try:
        sock.sendall(data)
        out = b""
        while True:
            try:
                chunk = sock.recv(65536)
            except (socket.timeout, ssl.SSLError, OSError):
                break
            if not chunk:
                break
            out += chunk
        return out
    finally:
        sock.close()


def status_of(reply: bytes) -> int:
    return int(reply.split(b" ", 2)[1]) if reply.startswith(b"HTTP/") else 0


def read_response(sock) -> bytes:
    """One full HTTP response (headers + Content-Length body) from a keep-alive socket."""
    sock.settimeout(5)
    data = b""
    while b"\r\n\r\n" not in data:
        data += sock.recv(65536)
    head, _, body = data.partition(b"\r\n\r\n")
    length = int([h.split(b":")[1] for h in head.split(b"\r\n") if h.lower().startswith(b"content-length")][0])
    while len(body) < length:
        body += sock.recv(65536)
    return head + b"\r\n\r\n" + body


def is_open(sock) -> bool:
    """True when the server has not closed this socket (nothing to read, no EOF)."""
    sock.settimeout(0.15)
    try:
        data = sock.recv(1)
    except socket.timeout:
        return True
    except (ssl.SSLError, OSError):
        return False
    return bool(data)


# ---- P-01: confirm step is mandatory and enforced by the server ------------------------------------


def test_complete_is_refused_until_the_fingerprint_is_confirmed(env):
    cid, code = env.store.create_code("p")
    status, _, hello = env.request("POST", "/phone/api/pair/hello", {"cid": cid, "nonce": "n" * 16})
    assert status == 200
    status, _, data = env.request("POST", "/phone/api/pair/complete", {"cid": cid, "code": code})
    assert status == 409 and "token" not in data and "confirm" in data["error"]
    assert env.store.list_devices() == []  # nothing was issued


def test_confirm_without_hello_and_with_a_wrong_fingerprint_do_not_unlock_complete(env):
    cid, code = env.store.create_code("p")
    shown = phone.short_fingerprint(env.service.fingerprint)
    assert env.request("POST", "/phone/api/pair/confirm", {"cid": cid, "code": code, "fp": shown})[0] == 409  # no hello
    env.request("POST", "/phone/api/pair/hello", {"cid": cid, "nonce": "n" * 16})
    status, _, data = env.request("POST", "/phone/api/pair/confirm", {"cid": cid, "code": code, "fp": "0000 1111 2222 3333 4444 5555"})
    assert status == 403 and "does not match" in data["error"]
    assert env.request("POST", "/phone/api/pair/confirm", {"cid": cid, "code": "wrong" * 5, "fp": shown})[0] == 403
    assert env.request("POST", "/phone/api/pair/complete", {"cid": cid, "code": code})[0] == 409
    status, _, _ = env.request("POST", "/phone/api/pair/confirm", {"cid": cid, "code": code, "fp": shown})
    assert status == 200
    status, _, data = env.request("POST", "/phone/api/pair/complete", {"cid": cid, "code": code})
    assert status == 200 and data["token"]


def test_confirm_response_never_carries_a_token_and_validates_input(env):
    cid, code = env.store.create_code("p")
    env.request("POST", "/phone/api/pair/hello", {"cid": cid, "nonce": "n" * 16})
    shown = phone.short_fingerprint(env.service.fingerprint)
    status, _, data = env.request("POST", "/phone/api/pair/confirm", {"cid": cid, "code": code, "fp": shown})
    assert status == 200 and set(data) == {"ok"}
    for body in ({}, {"cid": cid}, {"cid": cid, "code": code}, {"cid": 5, "code": "x", "fp": "y"}, {"cid": cid, "code": code, "fp": "a" * 100}):
        assert env.request("POST", "/phone/api/pair/confirm", body)[0] in (400, 403)
    assert env.request("GET", "/phone/api/pair/confirm")[0] == 405


def test_page_blocks_on_they_match_and_only_then_calls_complete():
    assert 'id="match"' in HTML and "They match" in HTML
    assert 'id="differ"' in HTML
    confirm_at, complete_at = HTML.index('"/phone/api/pair/confirm"'), HTML.index('"/phone/api/pair/complete"')
    match_click = HTML.index('$("match").addEventListener("click"')
    assert match_click < confirm_at < complete_at  # the confirm call lives behind the tap; complete only after it
    hello_at = HTML.index('"/phone/api/pair/hello"')
    assert hello_at < match_click  # the tap handler is not wired before the server answered hello
    assert HTML.count('"/phone/api/pair/complete"') == 1 and HTML.count('"/phone/api/pair/confirm"') == 1
    # the displayed value is computed in the page from the QR fingerprint (6 groups of 4 hex)
    assert "slice(0, 24)" in HTML and "{4}" in HTML


def test_pair_url_and_payload_carry_the_short_fingerprint(env):
    cfg = phone.PhoneConfig(enabled=True, port=env.port)
    payload = phone.pairing_payload(cfg, env.store, port=env.port)
    short = payload["fingerprint_short"]
    assert len(short.split(" ")) == 6 and all(len(g) == 4 for g in short.split(" "))
    assert hashlib.sha256(b"").hexdigest() != payload["fingerprint"]
    assert payload["fingerprint"].startswith(short.replace(" ", ""))


# ---- P-02: slow connections ---------------------------------------------------------------------------


def test_trickling_request_line_is_cut_at_the_total_deadline(env):
    env.httpd.IDLE_S = 1.0
    sock = tls(env)
    try:
        started = time.monotonic()
        closed_at = None
        for byte in b"GET /phone/api/status HTTP/1.1\r\nHost: x":
            try:
                sock.sendall(bytes([byte]))
            except OSError:
                closed_at = time.monotonic() - started
                break
            time.sleep(0.2)  # one byte per 200 ms never trips a per-read timeout
            if not is_open(sock):
                closed_at = time.monotonic() - started
                break
        assert closed_at is not None and closed_at < 4.0, closed_at
    finally:
        sock.close()


def test_silent_tls_client_is_dropped_at_the_handshake_deadline(env):
    env.httpd.HANDSHAKE_S = 0.8
    raw_sock = socket.create_connection(("127.0.0.1", env.port), timeout=5)  # TCP only, no ClientHello
    try:
        raw_sock.settimeout(4)
        started = time.monotonic()
        assert raw_sock.recv(1) == b""
        assert time.monotonic() - started < 3.5
    finally:
        raw_sock.close()


def test_slow_body_is_cut_at_the_body_deadline(env):
    token = env.pair()
    env.httpd.BODY_BASE_S, env.httpd.BODY_MAX_S = 0.6, 1.0
    sock = tls(env)
    try:
        head = (
            f"POST /phone/api/chat HTTP/1.1\r\nHost: 127.0.0.1:{env.port}\r\nAuthorization: Bearer {token}\r\n"
            "Content-Type: application/json\r\nContent-Length: 200\r\n\r\n"
        )
        sock.sendall(head.encode())
        started = time.monotonic()
        closed = False
        for _ in range(30):
            try:
                sock.sendall(b" ")
            except OSError:
                closed = True
                break
            time.sleep(0.2)
            if not is_open(sock):
                closed = True
                break
        assert closed and time.monotonic() - started < 4.0
    finally:
        sock.close()


def test_slow_handler_work_is_not_killed_by_the_read_deadlines(env, monkeypatch):
    env.httpd.IDLE_S, env.httpd.BODY_BASE_S = 0.5, 0.5
    token = env.pair()

    def slow_chat(message, history=None, profile=None):
        time.sleep(1.6)
        return {"ok": True, "data": {"reply": "late but fine"}}

    monkeypatch.setattr(env.app, "chat", slow_chat)
    status, _, data = env.request("POST", "/phone/api/chat", {"message": "x"}, token=token)
    assert status == 200 and data["data"]["reply"] == "late but fine"


def test_one_address_cannot_hold_more_than_a_few_unauthenticated_sockets(env):
    """P-02 repro: 32 slow sockets locked the real phone out. Now one address keeps at most MAX_PER_ADDR."""
    token = env.pair()
    slow = []
    try:
        for _ in range(40):
            sock = tls(env)
            sock.sendall(b"GET /phone/api/st")  # a partial request line, then silence
            slow.append(sock)
        time.sleep(0.4)
        alive = sum(1 for s in slow if is_open(s))
        assert alive <= env.httpd.MAX_PER_ADDR, alive
        status, _, _ = env.request("GET", "/phone/api/status", token=token)
        assert status == 200  # the paired phone still gets in
    finally:
        for s in slow:
            s.close()


def test_paired_phone_survives_an_unauthenticated_flood_over_the_global_cap(env):
    env.httpd.MAX_PER_ADDR, env.httpd.MAX_UNAUTH = 100, 4
    token = env.pair()
    # a paired phone's keep-alive connection, authenticated by one request
    mine = tls(env)
    request = f"GET /phone/api/status HTTP/1.1\r\nHost: 127.0.0.1:{env.port}\r\nAuthorization: Bearer {token}\r\n\r\n".encode()
    mine.sendall(request)
    assert read_response(mine).startswith(b"HTTP/1.1 200")
    flood = []
    try:
        for _ in range(30):
            sock = tls(env)
            sock.sendall(b"GET /x")
            flood.append(sock)
        time.sleep(0.4)
        assert sum(1 for s in flood if is_open(s)) <= env.httpd.MAX_UNAUTH
        mine.sendall(request)  # the authenticated socket was never evicted
        assert read_response(mine).startswith(b"HTTP/1.1 200")
        assert env.request("GET", "/phone/api/status", token=token)[0] == 200  # and a new one gets in too
    finally:
        mine.close()
        for s in flood:
            s.close()


# ---- P-05 / P-12 / P-13 -------------------------------------------------------------------------------


def test_conversations_list_has_titles_only(env):
    import os

    from jarvis.conversations import ConversationStore

    store = ConversationStore(os.environ["JARVIS_CONVERSATIONS_DB"])
    cid = store.create("Trip plan")
    store.append(cid, "user", "my-private-message-zebra-42 and more")
    token = env.pair()
    status, _, data = env.request("GET", "/phone/api/conversations", token=token)
    assert status == 200
    rows = data["data"]["conversations"]
    assert [set(r) for r in rows] == [{"id", "title", "updated_at"}]
    assert "zebra" not in json.dumps(data) and "preview" not in json.dumps(data) and "message_count" not in json.dumps(data)


def test_chat_error_text_is_generic_and_the_detail_stays_local(env, monkeypatch, capsys):
    monkeypatch.setattr(env.app, "chat", lambda *a, **k: {"ok": False, "error": "ConnectError: http://10.9.9.9:8080/v1 refused", "hint": ""})
    token = env.pair()
    status, _, data = env.request("POST", "/phone/api/chat", {"message": "x"}, token=token)
    assert status == 400 and "10.9.9.9" not in json.dumps(data) and "ConnectError" not in json.dumps(data)
    assert "10.9.9.9" in capsys.readouterr().err  # kept in the local log
    monkeypatch.setattr(env.app, "chat", lambda *a, **k: {"ok": False, "error": "message is required"})
    status, _, data = env.request("POST", "/phone/api/chat", {"message": ""}, token=token)
    assert status == 400 and data["error"] == "message is required"


def test_voice_errors_and_tts_detail_are_generic(env, monkeypatch):
    token = env.pair()
    monkeypatch.setattr(
        env.app, "voice", lambda *a, **k: {"ok": False, "error": "cannot run ffmpeg: [Errno 2] /opt/secret/bin/ffmpeg", "status": 503}
    )
    status, _, data = env.request("POST", "/phone/api/voice", b"abcd", headers={"Content-Type": "audio/webm"}, token=token)
    assert status == 503 and "ffmpeg" not in json.dumps(data) and "/opt/" not in json.dumps(data)
    monkeypatch.setattr(
        env.app, "voice",
        lambda *a, **k: {"ok": True, "data": {"transcript": "t", "reply": "r", "tts_error": "/Users/x/piper missing", "audio_url": None}},
    )
    status, _, data = env.request("POST", "/phone/api/voice", b"abcd", headers={"Content-Type": "audio/webm"}, token=token)
    assert status == 200 and data["data"]["tts_error"] == "speech unavailable" and "/Users" not in json.dumps(data)
    monkeypatch.setattr(env.app, "voice", lambda *a, **k: {"ok": False, "error": "could not decode the uploaded audio: ffmpeg said /tmp/x", "status": 400})
    status, _, data = env.request("POST", "/phone/api/voice", b"abcd", headers={"Content-Type": "audio/webm"}, token=token)
    assert status == 400 and data["error"] == "could not decode the uploaded audio"


def test_one_phone_cannot_run_more_than_two_chats_at_once(env, monkeypatch):
    release = threading.Event()
    entered = threading.Semaphore(0)

    def blocking_chat(message, history=None, profile=None):
        entered.release()
        release.wait(10)
        return {"ok": True, "data": {"reply": "ok"}}

    monkeypatch.setattr(env.app, "chat", blocking_chat)
    token = env.pair()
    results = []

    def call():
        results.append(env.request("POST", "/phone/api/chat", {"message": "x"}, token=token)[0])

    threads = [threading.Thread(target=call) for _ in range(2)]
    for t in threads:
        t.start()
    assert entered.acquire(timeout=5) and entered.acquire(timeout=5)
    assert env.request("POST", "/phone/api/chat", {"message": "x"}, token=token)[0] == 429
    other = env.pair("other phone")  # another phone is not affected
    release.set()
    for t in threads:
        t.join(timeout=10)
    assert sorted(results) == [200, 200]
    assert env.request("POST", "/phone/api/chat", {"message": "x"}, token=other)[0] == 200
    assert env.request("POST", "/phone/api/chat", {"message": "x"}, token=token)[0] == 200  # slots were released


def test_audio_is_only_fetched_from_the_phone_audio_route():
    assert 'url.indexOf("/phone/api/voice/audio/") !== 0' in HTML or 'url.indexOf("/phone/api/voice/audio/") === 0' in HTML


# ---- P-08: no control characters in logs ------------------------------------------------------------------


def test_escape_sequences_in_the_path_never_reach_the_log(env, capsys):
    nasty = b"GET /x\x1b[31mRED\x1b]0;pwn\x07 HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n\r\n" % env.port
    exchange(env, nasty)
    exchange(env, b"GE\x1b[2JT / HTTP/1.1\r\n\r\n")  # a malformed request line goes through send_error
    exchange(env, b"BAD\x1b]0;x\x07 /x HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n\r\n" % env.port)
    time.sleep(0.2)
    err = capsys.readouterr().err
    assert "[phone]" in err
    assert "\x1b" not in err and "\x07" not in err


def test_error_replies_are_json_with_security_headers_not_stdlib_html(env):
    reply = exchange(env, b"GET /\x00x HTTP/9.9\r\n\r\n")
    assert b"<html" not in reply.lower() and b"<body" not in reply.lower()
    head = exchange(env, b"BREW /phone HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n\r\n" % env.port).lower()
    assert b"405" in head.split(b"\r\n", 1)[0] and b"content-type: application/json" in head
    assert b"x-content-type-options: nosniff" in head and b"content-security-policy" in head and b"jarvisphone " not in head


# ---- P-09: no inherited do_* ---------------------------------------------------------------------------------


def test_phone_handler_defines_every_do_method_itself():
    names = [m for m in dir(webui._PhoneHandler) if m.startswith("do_")]
    assert names, "expected the phone handler to define its methods"
    for name in names:
        assert name in vars(webui._PhoneHandler), f"{name} is inherited from the admin handler"
    assert {n[3:] for n in names} <= webui._PHONE_METHODS | {"PUT", "DELETE", "PATCH", "OPTIONS"}


@pytest.mark.parametrize("method", ["PUT", "DELETE", "PATCH", "OPTIONS", "TRACE", "CONNECT", "PROPFIND", "get", "BREW"])
def test_every_other_method_is_405_json_even_with_a_valid_token(env, method):
    token = env.pair()
    reply = exchange(
        env,
        f"{method} /phone/api/status HTTP/1.1\r\nHost: 127.0.0.1:{env.port}\r\nAuthorization: Bearer {token}\r\n\r\n".encode(),
    )
    assert status_of(reply) == 405, reply[:120]
    assert b"application/json" in reply and b"<html" not in reply.lower()
    wrong_host = exchange(env, f"{method} /phone/api/status HTTP/1.1\r\nHost: evil.com\r\n\r\n".encode())
    assert status_of(wrong_host) == 403


def test_a_do_method_added_to_the_admin_handler_later_is_not_reachable(env, monkeypatch):
    monkeypatch.setattr(webui._Handler, "do_TRACE", lambda self: self._json({"ok": True, "leak": "admin"}), raising=False)
    token = env.pair()
    reply = exchange(
        env, f"TRACE /api/config HTTP/1.1\r\nHost: 127.0.0.1:{env.port}\r\nAuthorization: Bearer {token}\r\n\r\n".encode()
    )
    assert status_of(reply) == 405 and b"leak" not in reply


# ---- the reviewer's path / Host / Origin / smuggling probes ---------------------------------------------------------


def test_request_smuggling_probes_are_refused(env):
    token = env.pair()
    base = f"Host: 127.0.0.1:{env.port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\n"
    cases = {
        "cl+te": f"POST /phone/api/chat HTTP/1.1\r\n{base}Content-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\nGET /api/config HTTP/1.1\r\n\r\n",
        "dup-cl": f"POST /phone/api/chat HTTP/1.1\r\n{base}Content-Length: 2\r\nContent-Length: 40\r\n\r\n{{}}",
        "neg-cl": f"POST /phone/api/chat HTTP/1.1\r\n{base}Content-Length: -1\r\n\r\n",
        "te-only": f"POST /phone/api/chat HTTP/1.1\r\n{base}Transfer-Encoding: chunked\r\n\r\n2\r\n{{}}\r\n0\r\n\r\n",
    }
    for name, raw in cases.items():
        reply = exchange(env, raw.encode())
        assert status_of(reply) in (400, 411, 501, 0), (name, reply[:100])
        assert reply.count(b"HTTP/1.1") <= 1 and b"/api/config" not in reply, name  # nothing was smuggled and answered


def test_pipelined_requests_get_two_right_answers(env):
    token = env.pair()
    one = f"GET /phone/api/status HTTP/1.1\r\nHost: 127.0.0.1:{env.port}\r\nAuthorization: Bearer {token}\r\n\r\n"
    two = f"GET /nope HTTP/1.1\r\nHost: 127.0.0.1:{env.port}\r\nConnection: close\r\n\r\n"
    reply = exchange(env, (one + two).encode())
    import re

    assert re.findall(rb"HTTP/1\.1 (\d+) ", reply) == [b"200", b"404"]


def test_oversize_headers_uri_and_odd_request_lines(env):
    host = f"Host: 127.0.0.1:{env.port}\r\n"
    assert status_of(exchange(env, f"GET /phone HTTP/1.1\r\n{host}X: {'a' * 70000}\r\n\r\n".encode())) == 431
    many = "".join(f"X-{i}: v\r\n" for i in range(150))
    assert status_of(exchange(env, f"GET /phone HTTP/1.1\r\n{host}{many}\r\n".encode())) == 431
    assert status_of(exchange(env, f"GET /{'a' * 70000} HTTP/1.1\r\n{host}\r\n".encode())) in (0, 414)
    assert status_of(exchange(env, b"GET http://evil.com/phone HTTP/1.1\r\nHost: evil.com\r\n\r\n")) in (403, 404)
    assert status_of(exchange(env, b"GET /phone HTTP/1.0\r\n\r\n")) == 403
    assert status_of(exchange(env, f"GET /phone HTTP/1.1\r\n{host}Host: evil.com\r\n\r\n".encode())) == 403


@pytest.mark.parametrize(
    "path",
    ["//phone", "/phone%2f", "/PHONE", "/phone;x", "/phone#x", "/phone/api/status%00", "/phone/api/%73tatus", "/phone/api/status/",
     "/phone/./api/status", "/phone/api/voice/audio/%252e%252e%252f" + "a" * 32, "/static/phone.html", "/admin"],
)
def test_path_probes_never_reach_anything_but_the_allowlist(env, path):
    token = env.pair()
    status, _, data = env.request("GET", path, token=token)
    if status == 200:  # `//phone` may be normalised by the client; anything that answers 200 must be the page only
        assert path.startswith("//phone") and isinstance(data, bytes) and b"Jarvis" in data
    else:
        assert status in (401, 404, 405)


@pytest.mark.parametrize("origin", ["null", "https://evil.com", "http://127.0.0.1", "https://127.0.0.1:1"])
def test_cross_origin_and_spoofed_host_cannot_pair_or_chat(env, origin):
    token = env.pair()
    assert env.request("POST", "/phone/api/chat", {"message": "x"}, headers={"Origin": origin}, token=token)[0] == 403
    cid, code = env.store.create_code("p")
    assert env.request("POST", "/phone/api/pair/confirm", {"cid": cid, "code": code, "fp": "x"}, headers={"Origin": origin})[0] == 403
    assert env.request("POST", "/phone/api/pair/complete", {"cid": cid, "code": code}, headers={"Host": "evil.com"})[0] == 403
    assert env.request("POST", "/phone/api/pair/confirm", {"cid": cid, "code": code, "fp": "x"}, headers={"Host": "evil.com"})[0] == 403


# ---- P-04 at server build time -----------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["0.0.0.0", "::", "*", ""])
def test_server_never_builds_on_a_wildcard_even_with_allow_lan(tmp_path, monkeypatch, bad):
    monkeypatch.setenv(phone.PHONE_DIR_ENV, str(tmp_path / "phone"))
    from test_phone_server import CONFIG_PATH

    app = webui.JarvisApp(CONFIG_PATH)
    cfg = phone.PhoneConfig(enabled=True, allow_lan=True, bind_host=bad, host="192.168.1.5", port=0)
    with pytest.raises(ValueError):
        webui.create_phone_server(app, cfg, phone.PhoneStore(tmp_path / "phone"))


# ---- P-10: running server follows a rotated certificate ----------------------------------------------------------------


def test_server_reloads_a_regenerated_certificate_and_uses_its_fingerprint(env):
    old = env.service.fingerprint
    (env.tmp_path / "phone" / "tls" / "meta.json").unlink()  # force a new key + cert
    env.httpd.refresh_tls(renew=True)
    new = env.service.fingerprint
    assert new != old
    ctx = ssl.create_default_context(cafile=str(env.tmp_path / "phone" / "tls" / "cert.pem"))
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    with socket.create_connection(("127.0.0.1", env.port), timeout=5) as raw_sock:
        with ctx.wrap_socket(raw_sock, server_hostname="127.0.0.1") as conn:
            assert hashlib.sha256(conn.getpeercert(binary_form=True)).hexdigest() == new
    # the hello answer follows the live certificate, so the confirm step compares against the right value
    cid, code = env.store.create_code("p")
    ctx_new = env.ctx
    env.ctx = ctx
    try:
        status, _, hello = env.request("POST", "/phone/api/pair/hello", {"cid": cid, "nonce": "n" * 16})
    finally:
        env.ctx = ctx_new
    assert status == 200 and hello["fingerprint"] == new


# ---- docs stay honest ---------------------------------------------------------------------------------------------


def test_docs_state_the_relay_limit_and_that_lan_stays_off():
    doc = (Path(__file__).resolve().parents[1] / "docs" / "phone.md").read_text()
    low = doc.lower()
    assert "determined" in low and "relay" in low and "same wi-fi" in low
    assert "allow_lan: false" in doc and "off by default" in low
    assert "titles only" in low and "preview" in low  # route table matches the code (P-05)
    assert "does not inherit" in low  # P-09 claim is true now and tested above
    assert "not a mitm defence" in low


def test_shipped_config_keeps_lan_off_and_has_idle_expiry():
    from test_phone_server import CONFIG_PATH

    from jarvis.config import JarvisConfig

    cfg = phone.PhoneConfig.from_raw(JarvisConfig.load(CONFIG_PATH, user_config=False).raw)
    assert cfg.enabled is False and cfg.allow_lan is False and cfg.session_idle_days == 7 and cfg.session_ttl_days == 30
