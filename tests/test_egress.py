"""Row 2385 W2 item 1/6/7: outward-call record, connect-time address check, outbound scrub.

No real network: resolvers and sockets are fakes.
"""

import json
import os
import stat
import threading

import pytest

from jarvis import egress
from jarvis.egress import EgressBlocked, EgressLog


def make_log(**kw) -> EgressLog:
    return EgressLog(clock=kw.pop("clock", lambda: 1_700_000_000.0), **kw)


# ---------- recording and summary ----------


def test_record_keeps_kind_host_bytes_purpose_ok():
    log = make_log()
    log.record("llm", "https://api.example.com:443/v1/chat?key=sk-abcdefghijklmnop", sent=120, received=900,
               purpose="chat", ok=True)
    rec = log.summary()["last"][0]
    assert rec["kind"] == "llm" and rec["host"] == "api.example.com"
    assert rec["sent"] == 120 and rec["received"] == 900 and rec["ok"] is True
    assert rec["purpose"] == "chat"
    assert "ts" in rec
    assert "sk-abcdefghijklmnop" not in json.dumps(log.summary())  # query string never kept


def test_host_only_no_userinfo_no_path_no_port():
    assert egress.host_of("https://user:pw@Api.Example.COM:8443/a/b?c=d") == "api.example.com"
    assert egress.host_of("api.telegram.org") == "api.telegram.org"
    assert egress.host_of("[::1]:8080") == "::1"
    assert egress.host_of("") == "unknown"
    assert egress.host_of("stdio:notes") == "stdio:notes"


def test_unknown_kind_is_kept_as_other():
    log = make_log()
    log.record("weird kind!", "example.com")
    assert log.summary()["last"][0]["kind"] == "other"


def test_purpose_is_scrubbed_capped_single_line():
    log = make_log()
    log.record("web", "example.com", purpose="fetch\nsk-abcdefghijklmnopqrstuv " + "x" * 500)
    purpose = log.summary()["last"][0]["purpose"]
    assert "\n" not in purpose and "sk-abcdefghijklmnopqrstuv" not in purpose and len(purpose) <= 80


def test_summary_groups_by_kind_and_host_and_limits_last():
    log = make_log()
    for _ in range(5):
        log.record("connector", "feeds.example.com", sent=10, received=100)
    log.record("llm", "api.example.com", sent=50, received=20, ok=False)
    log.record("llm", "localhost", sent=5, received=5)
    s = log.summary(last=3)
    assert s["total_calls"] == 7
    assert s["by_kind"]["connector"] == {"calls": 5, "sent": 50, "received": 500, "failed": 0}
    assert s["by_kind"]["llm"]["calls"] == 2 and s["by_kind"]["llm"]["failed"] == 1
    assert s["by_host"]["feeds.example.com"]["calls"] == 5
    assert s["by_host"]["feeds.example.com"]["kinds"] == ["connector"]
    assert len(s["last"]) == 3
    assert s["last"][-1]["host"] == "localhost"  # newest last


def test_ring_buffer_is_capped_but_totals_are_not():
    log = make_log(cap=10)
    for i in range(25):
        log.record("web", f"h{i % 3}.example.com")
    s = log.summary(last=100)
    assert len(s["last"]) == 10
    assert s["total_calls"] == 25


def test_host_table_is_capped_against_a_hostile_flood():
    log = make_log()
    for i in range(1000):
        log.record("web", f"h{i}.example.com")
    assert len(log.summary()["by_host"]) <= egress.MAX_HOSTS + 1  # + one "(other hosts)" bucket
    assert log.summary()["total_calls"] == 1000


def test_negative_or_bad_byte_counts_become_zero():
    log = make_log()
    log.record("web", "example.com", sent=-5, received="lots")
    rec = log.summary()["last"][0]
    assert rec["sent"] == 0 and rec["received"] == 0


# ---------- local only ----------


def test_is_local_only_true_when_nothing_or_only_loopback():
    log = make_log()
    assert log.is_local_only() is True
    log.record("llm", "http://127.0.0.1:8080/v1")
    log.record("tts", "http://localhost:9000")
    log.record("mcp", "stdio:notes")
    log.record("stt", "http://[::1]:1234")
    assert log.is_local_only() is True


def test_is_local_only_false_after_any_remote_even_a_failed_one():
    log = make_log()
    log.record("llm", "http://127.0.0.1:8080")
    log.record("web", "example.com", ok=False)
    assert log.is_local_only() is False


def test_lan_address_is_not_local_only():
    log = make_log()
    log.record("llm", "http://192.168.1.20:11434")
    assert log.is_local_only() is False


@pytest.mark.parametrize("host,expected", [
    ("localhost", True), ("LOCALHOST", True), ("127.0.0.1", True), ("127.5.5.5", True), ("::1", True),
    ("foo.localhost", False), ("stdio:x", True),
    ("example.com", False), ("192.168.0.2", False), ("0.0.0.0", False), ("10.0.0.1", False),
    ("127.0.0.1.evil.com", False), ("", False),
])
def test_is_local_host(host, expected):
    assert egress.is_local_host(host) is expected


# ---------- persistence ----------


def test_persist_writes_0600_jsonl_without_content(tmp_path):
    path = tmp_path / "egress.jsonl"
    log = make_log(persist_path=str(path))
    log.record("telegram", "https://api.telegram.org/bot123456789:SECRETSECRETSECRET/sendMessage", sent=42)
    log.record("web", "example.com", received=7)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["host"] == "api.telegram.org"
    assert "SECRETSECRET" not in path.read_text()


def test_persist_failure_never_breaks_recording(tmp_path):
    log = make_log(persist_path=str(tmp_path / "no" / "such" / "dir" / "\0bad"))
    log.record("web", "example.com")
    assert log.summary()["total_calls"] == 1


def test_persist_file_is_trimmed_when_it_grows_too_large(tmp_path, monkeypatch):
    path = tmp_path / "e.jsonl"
    monkeypatch.setattr(egress, "MAX_FILE_BYTES", 2000)
    log = make_log(persist_path=str(path), cap=20)
    for i in range(200):
        log.record("web", f"h{i}.example.com")
    assert path.stat().st_size < 4000
    assert json.loads(path.read_text().splitlines()[-1])["host"] == "h199.example.com"


def test_thread_safe_counting():
    log = make_log()

    def work():
        for _ in range(500):
            log.record("web", "example.com", sent=1)

    threads = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    s = log.summary()
    assert s["total_calls"] == 4000 and s["by_kind"]["web"]["sent"] == 4000


def test_module_record_never_raises_and_clear_resets():
    egress.reset()
    egress.record_egress("web", None, sent=object())  # junk in, no exception
    assert egress.summary()["total_calls"] == 1
    egress.reset()
    assert egress.summary()["total_calls"] == 0 and egress.is_local_only() is True


def test_disabled_log_records_nothing():
    log = make_log(enabled=False)
    log.record("web", "example.com")
    assert log.summary()["total_calls"] == 0


# ---------- configure ----------


def test_configure_reads_egress_section(tmp_path):
    egress.configure({"egress": {"enabled": True, "persist": True, "persist_path": str(tmp_path / "x.jsonl"),
                                 "cap": 50, "allow_private_hosts": ["nas.lan", "192.168.1.5"]}})
    try:
        assert egress.allowed_private_hosts() == ("nas.lan", "192.168.1.5")
        egress.record_egress("web", "example.com")
        assert (tmp_path / "x.jsonl").exists()
    finally:
        egress.configure({})
        egress.reset()


def test_configure_bad_values_fall_back_without_raising():
    egress.configure({"egress": {"enabled": "yes", "cap": "lots", "allow_private_hosts": "nas.lan"}})
    try:
        assert egress.allowed_private_hosts() == ()
        egress.record_egress("web", "example.com")
        assert egress.summary()["total_calls"] == 1
    finally:
        egress.configure({})
        egress.reset()


# ---------- connect-time address check ----------


def resolver(*ips):
    return lambda host, port: list(ips)


def test_check_connect_accepts_global_address_and_returns_it():
    assert egress.check_connect_host("api.telegram.org", 443, resolver=resolver("149.154.167.220")) == "149.154.167.220"


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.1.2.3", "192.168.1.1", "169.254.169.254", "::1", "fe80::1",
                                "100.64.0.1", "::ffff:127.0.0.1", "0.0.0.0"])
def test_check_connect_refuses_private_loopback_linklocal(ip):
    with pytest.raises(EgressBlocked) as err:
        egress.check_connect_host("api.example.com", 443, resolver=resolver(ip))
    assert ip not in str(err.value)  # the message never shows the resolved address


def test_check_connect_refuses_when_any_address_is_private():
    with pytest.raises(EgressBlocked):
        egress.check_connect_host("rebind.example.com", 443, resolver=resolver("93.184.216.34", "127.0.0.1"))


def test_check_connect_refuses_unresolvable():
    with pytest.raises(EgressBlocked):
        egress.check_connect_host("nope.example.com", 443, resolver=resolver())


def test_allowlist_permits_a_private_host_by_name_or_literal():
    got = egress.check_connect_host("nas.lan", 443, resolver=resolver("192.168.1.5"), allow=("nas.lan",))
    assert got == "192.168.1.5"
    got = egress.check_connect_host("192.168.1.5", 443, resolver=resolver("192.168.1.5"), allow=("192.168.1.5",))
    assert got == "192.168.1.5"
    with pytest.raises(EgressBlocked):  # allowlisting one name does not open another
        egress.check_connect_host("other.lan", 443, resolver=resolver("192.168.1.5"), allow=("nas.lan",))


def test_check_connect_uses_the_config_allowlist_by_default():
    egress.configure({"egress": {"allow_private_hosts": ["nas.lan"]}})
    try:
        assert egress.check_connect_host("nas.lan", 443, resolver=resolver("10.0.0.9")) == "10.0.0.9"
    finally:
        egress.configure({})


def test_pinned_connection_dials_the_validated_ip_not_a_second_lookup():
    dialed = []

    class FakeSock:
        def settimeout(self, _t):
            pass

    def dialer(ip, port, host, timeout, tls=True):
        dialed.append((ip, port, host))
        return FakeSock()

    conn = egress.PinnedHTTPSConnection("api.telegram.org", 443, timeout=5, resolver=resolver("149.154.167.220"),
                                        dialer=dialer)
    conn.connect()
    assert dialed == [("149.154.167.220", 443, "api.telegram.org")]


def test_pinned_connection_refuses_before_any_dial():
    called = []
    conn = egress.PinnedHTTPSConnection("evil.example.com", 443, timeout=5, resolver=resolver("127.0.0.1"),
                                        dialer=lambda *a, **k: called.append(a))
    with pytest.raises(EgressBlocked):
        conn.connect()
    assert called == []


# ---------- outbound scrub ----------

SECRET = "sk-abcdefghijklmnopqrstuvwx"


def test_scrub_outbound_masks_secrets_for_remote_hosts_only():
    text = f"my key is {SECRET} ok"
    assert SECRET not in egress.scrub_outbound("https://api.example.com/v1", text)
    assert egress.scrub_outbound("http://127.0.0.1:8080/v1", text) == text
    assert egress.scrub_outbound("localhost", text) == text


def test_scrub_payload_walks_nested_structures_and_keeps_shape():
    payload = {"model": "m", "messages": [{"role": "user", "content": f"token {SECRET}"}], "n": 3, "t": (1, "a")}
    out = egress.scrub_payload("https://api.example.com", payload)
    assert SECRET not in json.dumps(out)
    assert out["model"] == "m" and out["n"] == 3 and out["messages"][0]["role"] == "user"
    assert payload["messages"][0]["content"].endswith(SECRET)  # input untouched
    same = egress.scrub_payload("http://localhost:11434", payload)
    assert same == payload


def test_scrub_outbound_non_string_passes_through():
    assert egress.scrub_outbound("example.com", None) is None
    assert egress.scrub_outbound("example.com", 5) == 5


# ---------- lane X1 (row 2394): review rows 2, 17, 18 ----------


def test_localhost_subdomains_are_not_local():
    for name in ("evil.localhost", "localhost.evil.com", "a.b.localhost", "http://x.localhost:8080/v1"):
        assert not egress.is_local_host(name), name
    secret_text = f"key {SECRET}"
    assert SECRET not in egress.scrub_outbound("evil.localhost", secret_text)
    assert SECRET not in json.dumps(egress.scrub_payload("http://evil.localhost/x", {"a": secret_text}))
    for name in ("localhost", "LOCALHOST", "127.0.0.1", "127.9.9.9", "::1", "[::1]:80"):
        assert egress.is_local_host(name), name


def test_scrub_payload_survives_a_5000_deep_payload():
    deep = leaf = {}
    for _ in range(5000):
        nxt = {"k": [f"token {SECRET}"]}
        leaf["next"] = nxt
        leaf = nxt
    out = egress.scrub_payload("https://api.example.com", deep)  # must not raise RecursionError
    assert SECRET not in repr(out)


def test_scrub_payload_survives_cycles():
    a: dict = {"text": f"key {SECRET}"}
    a["self"] = a
    lst: list = [f"key {SECRET}"]
    lst.append(lst)
    for payload in (a, lst, {"x": a}):
        out = egress.scrub_payload("https://api.example.com", payload)
        assert SECRET not in repr(out)


def test_scrub_payload_failure_redacts_everything(monkeypatch):
    def boom(host, item, *, always=False):
        raise RuntimeError("scrubber broke")

    monkeypatch.setattr(egress, "scrub_outbound", boom)
    assert egress.scrub_payload("https://api.example.com", {"a": f"key {SECRET}"}) == "[redacted]"


def test_persist_is_one_line_per_record_under_threads(tmp_path):
    path = tmp_path / "e.jsonl"
    log = make_log(persist_path=str(path))
    threads = [threading.Thread(target=lambda: [log.record("llm", "api.example.com", sent=1) for _ in range(50)])
               for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = path.read_text().splitlines()
    assert len(lines) == 400 and all(json.loads(line)["host"] == "api.example.com" for line in lines)


def test_persist_never_follows_a_symlink(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    path = tmp_path / "e.jsonl"
    path.symlink_to(victim)
    log = make_log(persist_path=str(path))
    log.record("llm", "api.example.com")
    assert victim.read_text() == "keep me"
    assert log.summary()["total_calls"] == 1  # memory record still kept


def test_trim_uses_a_private_unique_temp_and_ignores_a_planted_link(tmp_path, monkeypatch):
    monkeypatch.setattr(egress, "MAX_FILE_BYTES", 600)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    path = tmp_path / "e.jsonl"
    (tmp_path / "e.jsonl.tmp").symlink_to(victim)  # the old fixed temp name
    log = make_log(persist_path=str(path), cap=10)
    for _ in range(40):
        log.record("llm", "api.example.com", sent=1)
    assert victim.read_text() == "keep me"
    assert path.stat().st_size < 3000 and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".egress-trim")]
