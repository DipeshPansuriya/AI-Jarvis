"""Row 2396 lane X3 (review row 21): the socket table stays small under churn and has no working-unauth fallback.

127.0.0.1 only, no audio. Table level with fake peers, plus a live burst against the real local TLS server.
"""

import socket
import time

from test_phone_laneP import tls  # noqa: F401
from test_phone_server import env  # noqa: F401  (shared fixture)

from jarvis import phone


def connect_retrying(port, *, give_up_s=30.0):
    """Plain TCP connect to the local server that survives a full listen queue (row 2425).

    The server's accept queue is deliberately small (`request_queue_size` = 16). When the accept thread lags on a busy
    machine, macOS answers a burst of un-awaited connects beyond that queue with ECONNRESET / a timeout. That refusal
    happens in the kernel, the socket never reaches the table, so retrying it changes nothing the test asserts.
    """
    end = time.monotonic() + give_up_s
    while True:
        try:
            return socket.create_connection(("127.0.0.1", port), timeout=20)
        except (ConnectionResetError, ConnectionRefusedError, socket.timeout):
            if time.monotonic() >= end:
                raise
            time.sleep(0.05)


class Peer:
    def __init__(self, name):
        self.name = name


def test_thousands_of_connect_close_cycles_keep_the_table_bounded():
    """The server loop: add, (maybe authenticate), the handler thread ends -> forget. Victims are forgotten too."""
    table = phone.ConnTable()
    pending: list = []  # sockets whose handler thread has not ended yet
    biggest = 0
    for i in range(5000):
        now = i * 0.001
        sock = Peer(i)
        conn, victims = table.add(sock, f"10.0.{i % 7}.{i % 5}", now, now + 10, max_unauth=16, per_addr=4, protect_s=2.0)
        for victim in victims:
            table.kill(victim)
        if conn is not None:
            pending.append(sock)
            if i % 3 == 0:
                ok, victims = table.authenticate(sock, f"tok{i % 4}", now, max_auth=24, per_token=6)
                for victim in victims:
                    table.kill(victim)
        if len(pending) > 8:  # handler threads end in order, a few at a time
            for done in pending[:4]:
                table.forget(done)
            pending = pending[4:]
        biggest = max(biggest, len(table))
    for done in pending:
        table.forget(done)
    assert biggest <= 16 + 24 + 8  # never more than both budgets plus the handlers still ending
    assert len(table) == 0


def test_forget_of_an_unknown_or_forgotten_socket_is_harmless():
    table = phone.ConnTable()
    sock = Peer("a")
    table.forget(sock)  # never added
    table.add(sock, "10.0.0.1", 0.0, 10.0, max_unauth=4, per_addr=4)
    table.forget(sock)
    table.forget(sock)  # twice
    assert len(table) == 0 and table.get(sock) is None


def test_unauthenticated_socket_can_never_be_marked_working():
    """`working` is for chat/voice calls, which need a verified token: the table refuses it for a stranger."""
    table = phone.ConnTable()
    sock = Peer("x")
    table.add(sock, "10.0.0.1", 0.0, 10.0, max_unauth=4, per_addr=4)
    table.set_working(sock, True)
    assert table.get(sock).working is False


def test_same_address_eviction_always_picks_its_oldest_idle_socket():
    table = phone.ConnTable()
    socks = [Peer(i) for i in range(4)]
    for i, sock in enumerate(socks):
        table.add(sock, "10.0.0.1", float(i), 100.0, max_unauth=16, per_addr=4)
        table.set_working(sock, True)  # ignored for strangers: nobody is shielded
    _, victims = table.add(Peer("new"), "10.0.0.1", 9.0, 100.0, max_unauth=16, per_addr=4)
    assert victims == [table.get(socks[0])]


def test_connect_retrying_rides_out_a_full_listen_queue(monkeypatch):
    """Row 2425: a connect reset by a full accept queue is retried, a real final failure still surfaces."""
    calls = []
    sentinel = object()

    def flaky(address, timeout=None):
        calls.append(address)
        if len(calls) < 3:
            raise ConnectionResetError(54, "Connection reset by peer")
        return sentinel

    monkeypatch.setattr(socket, "create_connection", flaky)
    assert connect_retrying(1234) is sentinel and len(calls) == 3

    def always_reset(address, timeout=None):
        raise ConnectionResetError(54, "Connection reset by peer")

    monkeypatch.setattr(socket, "create_connection", always_reset)
    try:
        connect_retrying(1234, give_up_s=0.1)
    except ConnectionResetError:
        pass
    else:
        raise AssertionError("a connect that never succeeds must raise, not loop forever")


def test_live_server_forgets_every_closed_socket(env):
    for _ in range(120):
        raw = connect_retrying(env.port)
        env.ctx.wrap_socket(raw, server_hostname="127.0.0.1").close()  # full TLS handshake, then close
    for _ in range(40):  # plain TCP that never speaks TLS, then closes; sent as a burst, so the queue can fill
        connect_retrying(env.port).close()
    table = env.httpd._table
    # Row 2416 (flake): a worker thread starved on a busy machine can only be ended by the reaper, which acts at the
    # handshake deadline (HANDSHAKE_S) + one reap tick; so wait for that plus a generous margin by polling, never a
    # fixed sleep. On an idle machine this loop exits within a few milliseconds.
    deadline = time.monotonic() + env.httpd.HANDSHAKE_S + env.httpd.IDLE_S + 15.0
    while len(table) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(table) == 0, f"{len(table)} socket(s) still in the table after {env.httpd.HANDSHAKE_S + env.httpd.IDLE_S + 15.0:g}s"
