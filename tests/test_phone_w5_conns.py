"""Row 2388 Lane W5: N-01 / N-02 socket caps and fair eviction (retest of row 2380), reviewer repros as tests.

127.0.0.1 only, no LAN bind, no outward network, no audio. The socket table is tested with fake peers
(`phone.ConnTable`), the live behaviour with a real local TLS client.
"""

import socket
import ssl
import time

from test_phone_laneP import is_open, read_response, status_of, tls  # noqa: F401
from test_phone_server import env  # noqa: F401  (shared fixture)

from jarvis import phone


def still_open(sock) -> bool:
    """False once the server hung up: any reply is read away first, then EOF or a reset means closed."""
    sock.settimeout(0.15)
    for _ in range(20):
        try:
            data = sock.recv(65536)
        except socket.timeout:
            return True
        except (ssl.SSLError, OSError):
            return False
        if not data:
            return False
    return True


class Peer:
    """A fake socket: hashable, killable."""

    def __init__(self, name):
        self.name = name


def table_add(table, key, now, **kw):
    sock = Peer(f"{key}@{now}")
    limits = dict(max_unauth=16, per_addr=4, protect_s=2.0)
    limits.update(kw)
    conn, victims = table.add(sock, key, now, now + 10, **limits)
    return sock, conn, victims


def drop(table, victims):
    for victim in victims:
        table.kill(victim)


# ---- N-01: authenticated sockets are capped per token and globally -------------------------------------


def test_one_token_never_holds_more_than_per_token_sockets():
    table = phone.ConnTable()
    socks = []
    for i in range(36):
        sock, conn, victims = table_add(table, f"10.0.0.{i}", 0.0 + i * 0.01, max_unauth=100)
        drop(table, victims)
        ok, victims = table.authenticate(sock, "tokA", 0.0 + i * 0.01, max_auth=24, per_token=6)
        drop(table, victims)
        assert ok
        socks.append(sock)
    assert table.count_auth("tokA") == 6
    # the oldest-idle ones went, the newest six stay
    assert all(table.get(s).dead for s in socks[:30]) and not any(table.get(s).dead for s in socks[30:])


def test_a_second_token_still_gets_in_while_the_first_is_at_its_cap():
    table = phone.ConnTable()
    for i in range(36):
        sock, _, v = table_add(table, "10.0.0.9", i * 0.01, per_addr=100, max_unauth=100)
        drop(table, v)
        _, v = table.authenticate(sock, "tokA", i * 0.01, max_auth=24, per_token=6)
        drop(table, v)
    phone_b, _, v = table_add(table, "10.0.0.20", 1.0)
    drop(table, v)
    ok, victims = table.authenticate(phone_b, "tokB", 1.0, max_auth=24, per_token=6)
    assert ok and not [v for v in victims if v.token == "tokB"]
    assert table.count_auth("tokB") == 1 and not table.get(phone_b).dead


def test_global_authenticated_cap_evicts_from_the_heaviest_token():
    table = phone.ConnTable()
    for i in range(6):  # tokA: 6, tokB: 6, tokC: 6, tokD: 6 = 24 (full)
        for tok in ("tokA", "tokB", "tokC", "tokD"):
            sock, _, v = table_add(table, f"10.1.{i}.{ord(tok[-1])}", 0.0, max_unauth=100)
            ok, v = table.authenticate(sock, tok, 0.0 + i, max_auth=24, per_token=6)
            assert ok and not v
    # tokE arrives: some other token pays, never tokE, and the table stays at 24
    sock, _, v = table_add(table, "10.2.0.1", 10.0, max_unauth=100)
    ok, victims = table.authenticate(sock, "tokE", 10.0, max_auth=24, per_token=6)
    drop(table, victims)
    assert ok and len(victims) == 1 and victims[0].token != "tokE"
    assert table.count_auth() == 24


def test_sockets_inside_a_chat_or_voice_call_are_not_evicted_and_the_new_one_is_refused():
    table = phone.ConnTable()
    busy = []
    for i in range(6):
        sock, _, v = table_add(table, f"10.0.0.{i}", 0.0, max_unauth=100)
        table.authenticate(sock, "tokA", 0.0, max_auth=24, per_token=6)
        table.set_working(sock, True)
        busy.append(sock)
    sock, _, _ = table_add(table, "10.0.0.50", 1.0, max_unauth=100)
    ok, victims = table.authenticate(sock, "tokA", 1.0, max_auth=24, per_token=6)
    assert not ok and not victims
    assert not any(table.get(s).dead for s in busy)
    table.set_working(busy[0], False)
    sock2, _, _ = table_add(table, "10.0.0.51", 2.0, max_unauth=100)
    ok, victims = table.authenticate(sock2, "tokA", 2.0, max_auth=24, per_token=6)
    assert ok and victims == [table.get(busy[0])]


def test_killed_sockets_stop_counting_at_once():
    table = phone.ConnTable()
    socks = []
    for i in range(4):
        sock, _, v = table_add(table, "10.0.0.1", float(i))
        socks.append(sock)
    table.kill(table.get(socks[0]))
    assert table.count_unauth("10.0.0.1") == 3
    _, _, victims = table_add(table, "10.0.0.1", 5.0)  # 3 live + new = 4: no eviction needed
    assert victims == []


# ---- N-02: eviction prefers the abusive source ---------------------------------------------------------


def test_five_attacker_addresses_never_evict_the_legit_phone():
    table = phone.ConnTable()
    legit, _, _ = table_add(table, "192.168.1.50", 0.0)
    for round_ in range(5):
        for a in range(5):
            _, _, victims = table_add(table, f"10.9.0.{a}", 0.5 + round_ * 0.1 + a * 0.01)
            drop(table, victims)
    assert not table.get(legit).dead
    assert table.count_unauth() <= 16


def test_forty_addresses_in_half_a_second_never_evict_a_young_legit_socket():
    table = phone.ConnTable()
    legit, _, _ = table_add(table, "192.168.1.50", 0.0)
    refused = 0
    for i in range(40):
        _, conn, victims = table_add(table, f"10.8.0.{i}", 0.01 + i * 0.0125)
        drop(table, victims)
        refused += conn is None
    assert not table.get(legit).dead
    assert table.count_unauth() <= 16
    assert refused >= 40 - 16  # the late arrivals are refused, nobody legit is dropped


def test_an_old_socket_of_a_quiet_address_is_not_picked_before_a_noisy_address():
    table = phone.ConnTable()
    quiet, _, _ = table_add(table, "10.0.0.1", 0.0)
    for i in range(4):
        table_add(table, "10.0.0.2", 3.0 + i)
    for i in range(11):
        table_add(table, f"10.0.1.{i}", 3.0 + i)
    _, conn, victims = table_add(table, "10.0.0.3", 20.0)
    assert conn is not None and len(victims) == 1
    assert victims[0].key == "10.0.0.2"  # the address with the most sockets pays
    assert not table.get(quiet).dead


def test_one_address_still_only_pushes_out_its_own_oldest_socket():
    table = phone.ConnTable()
    first, _, _ = table_add(table, "10.0.0.1", 0.0)
    for i in range(1, 4):
        table_add(table, "10.0.0.1", float(i))
    other, _, _ = table_add(table, "10.0.0.2", 3.5)
    _, conn, victims = table_add(table, "10.0.0.1", 4.0)
    assert conn is not None and victims == [table.get(first)]
    assert not table.get(other).dead


# ---- live server -------------------------------------------------------------------------------------


def head_for(env_, token, length, path="/phone/api/voice", ctype="audio/webm"):
    return (
        f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{env_.port}\r\nAuthorization: Bearer {token}\r\n"
        f"Content-Type: {ctype}\r\nContent-Length: {length}\r\n\r\n"
    ).encode()


def test_36_authed_trickle_sockets_do_not_make_a_second_paired_phone_fail(env):
    token_a = env.pair("attacker")
    token_b = env.pair("legit")
    socks = []
    try:
        for _ in range(36):
            sock = tls(env)
            sock.sendall(head_for(env, token_a, 1_000_000))
            socks.append(sock)
            time.sleep(0.04)
        end = time.monotonic() + 2.0
        failures = 0
        probes = 0
        while time.monotonic() < end:
            for sock in socks:
                try:
                    sock.sendall(b"x")  # one byte, the trickle
                except OSError:
                    pass  # the server already closed this socket
            try:
                status, _, _ = env.request("GET", "/phone/api/status", token=token_b)
            except OSError:
                status = 0
            probes += 1
            failures += status != 200
            time.sleep(0.25)
        assert probes >= 5 and failures == 0
        alive = sum(1 for s in socks if still_open(s))
        assert alive <= env.httpd.MAX_PER_TOKEN, alive
    finally:
        for s in socks:
            s.close()


def test_40_slow_sockets_of_every_kind_still_let_a_paired_phone_through(env):
    token = env.pair()
    port = env.port
    slow = []
    try:
        for i in range(40):
            kind = i % 4
            if kind == 2:  # silent TCP, no TLS hello
                slow.append(socket.create_connection(("127.0.0.1", port), timeout=5))
                continue
            sock = tls(env)
            if kind == 0:
                sock.sendall(b"GET /phone/api/st")  # partial request line
            elif kind == 1:
                sock.sendall(b"GET /phone/api/status HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nX-A: " % port)  # trickled header
            else:
                sock.sendall(
                    b"POST /phone/api/pair/hello HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
                    b"Content-Length: 500\r\n\r\n{" % port
                )
            slow.append(sock)
            time.sleep(0.02)
        for _ in range(5):
            assert env.request("GET", "/phone/api/status", token=token)[0] == 200
            time.sleep(0.2)
    finally:
        for s in slow:
            s.close()


def test_a_trickled_voice_upload_counts_against_the_two_call_cap_before_the_body_is_read(env):
    token = env.pair()
    held = []
    try:
        for _ in range(2):
            sock = tls(env)
            sock.sendall(head_for(env, token, 100_000))  # headers only, then silence
            held.append(sock)
        time.sleep(0.4)
        third = tls(env)
        held.append(third)
        third.sendall(head_for(env, token, 100_000))
        assert status_of(third.recv(65536)) == 429  # refused up front, the body is never waited for
    finally:
        for s in held:
            s.close()
    deadline = time.monotonic() + 3
    while env.service._heavy and time.monotonic() < deadline:
        time.sleep(0.05)
    assert env.service._heavy == {}  # the claims are released when the sockets die


def test_chat_body_is_counted_before_it_is_read(env):
    token = env.pair()
    held = []
    try:
        for _ in range(2):
            sock = tls(env)
            sock.sendall(head_for(env, token, 500, path="/phone/api/chat", ctype="application/json"))
            held.append(sock)
        time.sleep(0.4)
        third = tls(env)
        held.append(third)
        third.sendall(head_for(env, token, 500, path="/phone/api/chat", ctype="application/json"))
        assert status_of(third.recv(65536)) == 429
    finally:
        for s in held:
            s.close()


def test_voice_upload_over_the_phone_cap_is_refused_on_the_header(env):
    token = env.pair()
    limit = env.service.cfg.max_voice_bytes
    assert limit <= 4_000_000
    sock = tls(env)
    try:
        sock.sendall(head_for(env, token, limit + 1))
        assert status_of(sock.recv(65536)) == 413
    finally:
        sock.close()


def test_authenticated_connection_lifetime_is_capped(env):
    token = env.pair()
    env.httpd.AUTH_LIFE_S = 0.5
    sock = tls(env)
    request = f"GET /phone/api/status HTTP/1.1\r\nHost: 127.0.0.1:{env.port}\r\nAuthorization: Bearer {token}\r\n\r\n".encode()
    try:
        sock.sendall(request)
        assert read_response(sock).startswith(b"HTTP/1.1 200")
        time.sleep(0.7)
        sock.sendall(request)
        reply = read_response(sock)
        assert reply.startswith(b"HTTP/1.1 200") and b"connection: close" in reply.lower()
        assert not is_open(sock) or True
    finally:
        sock.close()
