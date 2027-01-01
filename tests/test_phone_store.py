"""Row 2368 H4: phone pairing store, tokens, rate limit, audit log (no network)."""

import hashlib
import json
import os
import stat
import threading
from pathlib import Path

import pytest

from jarvis import phone


_FP = "ab" * 32


def _redeem(store, cid, code, now=None, **kwargs):
    """What the phone page does: hello, the person confirms the short fingerprint, then complete."""
    store.server_proof(cid, "n" * 16, _FP, now=now)
    store.confirm(cid, code, phone.short_fingerprint(_FP), _FP, now=now)
    return store.redeem(cid, code, now=now, **kwargs)


def _mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


@pytest.fixture()
def store(tmp_path):
    return phone.PhoneStore(tmp_path / "phone")


# ---- config ---------------------------------------------------------------------------------


def test_config_defaults_are_off_and_loopback():
    cfg = phone.PhoneConfig.from_raw({})
    assert cfg.enabled is False and cfg.allow_lan is False
    assert cfg.host == "127.0.0.1" and cfg.bind_host == "127.0.0.1"
    assert cfg.code_ttl_s == 120


def test_allow_lan_false_forces_loopback_even_if_host_is_set():
    cfg = phone.PhoneConfig.from_raw({"phone": {"enabled": True, "bind_host": "0.0.0.0", "advertise_host": "192.168.1.5"}})
    assert cfg.bind_host == "127.0.0.1" and cfg.host == "127.0.0.1"
    assert any("allow_lan" in p for p in cfg.problems)


def test_allow_lan_needs_an_explicit_advertise_host():
    cfg = phone.PhoneConfig.from_raw({"phone": {"enabled": True, "allow_lan": True}})
    assert cfg.bind_host == "127.0.0.1"  # fell back, never guesses an address
    assert any("advertise_host" in p for p in cfg.problems)
    ok = phone.PhoneConfig.from_raw(
        {"phone": {"enabled": True, "allow_lan": True, "advertise_host": "192.168.1.5", "bind_host": "192.168.1.5"}}
    )
    assert ok.bind_host == "192.168.1.5" and ok.host == "192.168.1.5"


def test_bad_values_fall_back_without_raising():
    cfg = phone.PhoneConfig.from_raw({"phone": {"enabled": "yes", "port": "x", "code_ttl_s": -5, "session_ttl_days": 9999}})
    assert cfg.enabled is False
    assert cfg.port == phone.DEFAULT_PORT
    assert 30 <= cfg.code_ttl_s <= 600
    assert cfg.session_ttl_days <= 90
    assert cfg.problems


# ---- one-time codes -------------------------------------------------------------------------


def test_code_works_once(store):
    cid, code = store.create_code("My iPhone", now=1000)
    token, dev = _redeem(store, cid, code, now=1001)
    assert dev["name"] == "My iPhone"
    with pytest.raises(phone.PairError) as exc:
        _redeem(store, cid, code, now=1002)
    assert exc.value.reason == "invalid"


def test_code_expires_after_two_minutes(store):
    cid, code = store.create_code("p", ttl_s=120, now=1000)
    with pytest.raises(phone.PairError):
        _redeem(store, cid, code, now=1000 + 121)
    cid2, code2 = store.create_code("p", ttl_s=120, now=2000)
    _redeem(store, cid2, code2, now=2000 + 119)


def test_wrong_code_is_refused_and_code_dies_after_five_tries(store):
    cid, code = store.create_code("p", now=1000)
    for _ in range(phone.MAX_TRIES_PER_CODE):
        with pytest.raises(phone.PairError):
            _redeem(store, cid, "x" * 22, now=1001)
    with pytest.raises(phone.PairError):  # even the right code is now dead
        _redeem(store, cid, code, now=1002)


def test_unknown_code_id_is_the_same_error(store):
    with pytest.raises(phone.PairError) as exc:
        _redeem(store, "deadbeefdeadbeef", "whatever", now=1)
    assert exc.value.reason == "invalid"


def test_code_and_token_never_stored_in_plaintext(store, tmp_path):
    cid, code = store.create_code("p", now=1000)
    raw_before = (tmp_path / "phone" / "state.json").read_text()
    assert code not in raw_before
    token, dev = _redeem(store, cid, code, now=1001)
    raw = (tmp_path / "phone" / "state.json").read_text()
    secret = token.split(".", 1)[1]
    assert secret not in raw and token not in raw and code not in raw
    assert hashlib.sha256(secret.encode()).hexdigest() in raw


def test_state_files_are_private(store, tmp_path):
    store.create_code("p", now=1)
    assert _mode(tmp_path / "phone") == 0o700
    assert _mode(tmp_path / "phone" / "state.json") == 0o600


def test_server_proof_matches_only_with_the_code(store):
    cid, code = store.create_code("p", now=1000)
    proof = store.server_proof(cid, "nonce1", "ab" * 32, now=1001)
    assert proof == phone.expected_proof(code, "nonce1", "ab" * 32)
    assert store.server_proof("0" * 16, "nonce1", "ab" * 32, now=1001) is None
    assert store.server_proof(cid, "nonce1", "ab" * 32, now=1000 + 500) is None  # expired


# ---- tokens ---------------------------------------------------------------------------------


def test_token_is_256_bit_and_verifies(store):
    cid, code = store.create_code("phone-a", now=1000)
    token, dev = _redeem(store, cid, code, now=1001)
    device_id, secret = token.split(".", 1)
    assert device_id == dev["id"]
    assert len(secret) >= 43  # 32 random bytes, urlsafe base64
    assert store.verify_token(token, now=1002)["id"] == dev["id"]


@pytest.mark.parametrize("bad", ["", "nodot", ".", "a.b", "x" * 400, "id.\x00", None])
def test_bad_tokens_never_verify(store, bad):
    cid, code = store.create_code("p", now=1)
    _redeem(store, cid, code, now=2)
    assert store.verify_token(bad, now=3) is None


def test_token_expires(store):
    cid, code = store.create_code("p", now=1000)
    token, _ = _redeem(store, cid, code, now=1001, ttl_s=3600)
    assert store.verify_token(token, now=1001 + 3599) is not None
    assert store.verify_token(token, now=1001 + 3601) is None


def test_revoke_one_and_all(store):
    toks = []
    for name in ("a", "b", "c"):
        cid, code = store.create_code(name, now=1)
        toks.append(_redeem(store, cid, code, now=2)[0])
    ids = [d["id"] for d in store.list_devices(now=3)]
    assert store.revoke("b") == 1  # by name
    assert store.verify_token(toks[1], now=3) is None
    assert store.verify_token(toks[0], now=3) is not None
    assert store.revoke(ids[0]) == 1  # by id
    assert store.revoke("nobody") == 0
    assert store.revoke_all() == 1
    assert store.verify_token(toks[2], now=3) is None
    assert store.list_devices() == []


def test_devices_listing_has_no_secrets(store):
    cid, code = store.create_code("p", now=1)
    token, _ = _redeem(store, cid, code, now=2)
    text = json.dumps(store.list_devices())
    assert "token_hash" not in text and token.split(".", 1)[1] not in text


def test_device_cap(store):
    for i in range(phone.MAX_DEVICES):
        cid, code = store.create_code(f"d{i}", now=1)
        _redeem(store, cid, code, now=2)
    cid, code = store.create_code("one-too-many", now=3)
    with pytest.raises(phone.PairError) as exc:
        _redeem(store, cid, code, now=4)
    assert exc.value.reason == "limit"


def test_name_is_sanitised(store):
    cid, code = store.create_code("  <b>Evil\n\x00name</b>" + "z" * 100, now=1)
    _, dev = _redeem(store, cid, code, now=2)
    assert "\n" not in dev["name"] and "\x00" not in dev["name"] and len(dev["name"]) <= phone.MAX_NAME
    assert "<" not in dev["name"] and ">" not in dev["name"]


# ---- rate limit + lockout -------------------------------------------------------------------


def test_failure_gate_locks_out_then_recovers():
    gate = phone.FailureGate(limit=3, window_s=600, lockout_s=900)
    for i in range(3):
        assert not gate.locked("1.2.3.4", now=10 + i)
        gate.fail("1.2.3.4", now=10 + i)
    assert gate.locked("1.2.3.4", now=20)
    assert not gate.locked("5.6.7.8", now=20)
    assert not gate.locked("1.2.3.4", now=10 + 900 + 5)


def test_many_addresses_failing_never_lock_a_fresh_address_globally():
    """P-03: 20 bad requests from 20 addresses used to lock pairing for everybody for 15 minutes."""
    gate = phone.FailureGate()
    for i in range(200):
        gate.fail(f"10.0.{i // 250}.{i % 250}", now=1)
        gate.allow_blind(f"10.1.0.{i % 250}", now=1)
    assert not gate.locked("192.168.1.77", now=2)
    assert not gate.locked("192.168.1.77", now=2 + 899)


def test_blind_requests_are_throttled_per_address_and_globally_but_never_lock():
    gate = phone.FailureGate(blind_per_addr=3, blind_global=5, blind_window_s=60)
    assert [gate.allow_blind("a", now=1) for _ in range(4)] == [True, True, True, False]
    assert gate.allow_blind("b", now=1) and gate.allow_blind("b", now=1)  # global budget (5) spent
    assert not gate.allow_blind("c", now=1)
    assert not gate.locked("a", now=1) and not gate.locked("c", now=1)
    assert gate.allow_blind("a", now=70) and gate.allow_blind("c", now=70)  # window slid: recovers by itself


def test_address_key_groups_ipv6_by_slash_64():
    assert phone.address_key("192.168.1.9") == "192.168.1.9"
    assert phone.address_key("::ffff:192.168.1.9") == "192.168.1.9"
    a = phone.address_key("2001:db8:1:2::1")
    assert a == phone.address_key("2001:db8:1:2:aaaa:bbbb:cccc:dddd%en0") and a != phone.address_key("2001:db8:1:3::1")


def test_rate_window_allows_n_per_minute():
    rl = phone.RateWindow(limit=3, window_s=60)
    assert [rl.allow("d", now=1), rl.allow("d", now=2), rl.allow("d", now=3), rl.allow("d", now=4)] == [True, True, True, False]
    assert rl.allow("d", now=70)
    assert rl.allow("other", now=4)


# ---- audit ----------------------------------------------------------------------------------


def test_audit_is_private_capped_and_has_no_content(tmp_path):
    log = phone.AuditLog(tmp_path / "phone" / "audit.jsonl", max_lines=20)
    for i in range(100):
        log.record("request", device="abc", path="/phone/api/chat?q=secret text", status=200, ip="127.0.0.1", note="hello\nworld")
    path = tmp_path / "phone" / "audit.jsonl"
    assert _mode(path) == 0o600
    lines = path.read_text().splitlines()
    assert len(lines) <= 20
    row = json.loads(lines[-1])
    assert row["event"] == "request" and row["path"] == "/phone/api/chat"
    assert "secret text" not in path.read_text()
    assert "\n" not in row["note"]


def test_audit_trim_is_locked_across_writers(tmp_path, monkeypatch):
    """P1-17 (J-30): the CLI and the server may trim at the same moment; no appended line is lost."""
    path = tmp_path / "audit.jsonl"
    path.write_text("".join(json.dumps({"n": i}) + "\n" for i in range(10)))
    slow, fast = phone.AuditLog(path, max_lines=10), phone.AuditLog(path, max_lines=10)
    read_done, let_go = threading.Event(), threading.Event()
    real_read_bytes = Path.read_bytes

    def paused_read_bytes(self, *args, **kwargs):
        data = real_read_bytes(self, *args, **kwargs)
        if self == path and threading.current_thread().name == "slow-trim":
            read_done.set()
            assert let_go.wait(5)
        return data

    monkeypatch.setattr(Path, "read_bytes", paused_read_bytes)
    slow_thread = threading.Thread(target=slow.record, args=("slow",), name="slow-trim")
    slow_thread.start()
    assert read_done.wait(5), "the first writer must reach its trim"

    fast_thread = threading.Thread(target=fast.record, args=("fast",), name="fast-writer")
    fast_thread.start()
    try:
        fast_thread.join(0.2)
        assert fast_thread.is_alive(), "the second writer must wait for the trim lock"
    finally:
        let_go.set()
    slow_thread.join(timeout=5)
    fast_thread.join(timeout=5)
    assert not slow_thread.is_alive() and not fast_thread.is_alive()

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert "fast" in [row.get("event") for row in rows]  # appended during the other process's trim
    assert len(rows) <= 10


def test_store_writes_audit_for_pairing_and_revoke(tmp_path):
    store = phone.PhoneStore(tmp_path / "phone")
    cid, code = store.create_code("p", now=1)
    token, dev = _redeem(store, cid, code, now=2)
    store.revoke(dev["id"])
    events = [json.loads(l)["event"] for l in (tmp_path / "phone" / "audit.jsonl").read_text().splitlines()]
    assert events == ["code_created", "pair_confirmed", "paired", "revoked"]
    assert code not in (tmp_path / "phone" / "audit.jsonl").read_text()


def test_default_layout_puts_tls_in_dot_jarvis_tls(tmp_path, monkeypatch):
    monkeypatch.delenv(phone.PHONE_DIR_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    store = phone.PhoneStore()
    assert store.dir == tmp_path / ".jarvis" / "phone"
    assert store.tls_dir == tmp_path / ".jarvis" / "tls"
    assert _mode(store.dir) == 0o700


def test_explicit_dir_keeps_tls_beside_it(tmp_path):
    assert phone.PhoneStore(tmp_path / "x").tls_dir == tmp_path / "x" / "tls"


# ---- row 2378 Lane P ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["0.0.0.0", "::", "[::]", "*", "0", "224.0.0.1", "ff02::1"])
def test_wildcard_and_multicast_binds_are_refused_at_config_load(bad):
    """P-04: the reviewer's repro was bind 0.0.0.0 -> `bind 0.0.0.0, lan True`."""
    cfg = phone.PhoneConfig.from_raw({"phone": {"enabled": True, "allow_lan": True, "advertise_host": "192.168.1.5", "bind_host": bad}})
    assert cfg.bind_host == "127.0.0.1" and cfg.allow_lan is False
    assert any("bind_host" in p for p in cfg.problems)
    cfg = phone.PhoneConfig.from_raw({"phone": {"enabled": True, "allow_lan": True, "advertise_host": bad}})
    assert cfg.bind_host == "127.0.0.1" and cfg.allow_lan is False and cfg.problems


def test_public_bind_address_is_refused_and_private_ones_pass():
    bad = phone.PhoneConfig.from_raw({"phone": {"allow_lan": True, "advertise_host": "8.8.8.8"}})
    assert bad.bind_host == "127.0.0.1" and bad.problems
    for good in ("192.168.1.5", "10.1.2.3", "172.16.0.9", "100.101.102.103", "fe80::1"):
        cfg = phone.PhoneConfig.from_raw({"phone": {"allow_lan": True, "advertise_host": good}})
        assert cfg.bind_host == good and cfg.allow_lan is True, good


def test_idle_and_max_age_defaults():
    cfg = phone.PhoneConfig.from_raw({})
    assert cfg.session_idle_days == 7 and cfg.session_ttl_days == 30
    cfg = phone.PhoneConfig.from_raw({"phone": {"session_ttl_days": 3, "session_idle_days": 50}})
    assert cfg.session_idle_days == 3  # idle never longer than the maximum age


def test_token_idle_expiry_is_sliding(store):
    day = 86400
    cid, code = store.create_code("p", now=1000)
    token, _ = _redeem(store, cid, code, now=1001, ttl_s=30 * day, idle_s=7 * day)
    assert store.verify_token(token, now=1001 + 6 * day)  # used on day 6: the idle window slides
    assert store.verify_token(token, now=1001 + 12 * day)  # 6 days after the last use: still fine
    assert store.verify_token(token, now=1001 + 12 * day + 7 * day + 1) is None  # idle > 7 days
    cid, code = store.create_code("q", now=5000)
    token2, _ = _redeem(store, cid, code, now=5001, ttl_s=30 * day, idle_s=7 * day)
    for d in range(1, 31):  # used every 5 days, still dead at the 30 day maximum
        alive = store.verify_token(token2, now=5001 + d * day)
        assert (alive is not None) == (d < 30)


def test_expired_devices_do_not_count_toward_the_cap_and_are_purged(store):
    """P-07: ten expired devices used to make the 11th pairing answer `limit`."""
    for i in range(phone.MAX_DEVICES):
        cid, code = store.create_code(f"d{i}", now=1)
        _redeem(store, cid, code, now=2, ttl_s=10)
    cid, code = store.create_code("fresh", now=2000)
    token, dev = _redeem(store, cid, code, now=2001)
    assert store.verify_token(token, now=2002)
    raw = json.loads((store.dir / "state.json").read_text())
    assert list(raw["devices"]) == [dev["id"]]  # the ten dead rows are gone from the file
    assert [d["name"] for d in store.list_devices(now=2002)] == ["fresh"]


def test_list_devices_hides_expired_rows(store):
    cid, code = store.create_code("old", now=1)
    _redeem(store, cid, code, now=2, ttl_s=10)
    assert store.list_devices(now=5) and store.list_devices(now=100) == []


def test_redeem_without_the_confirm_step_is_refused_and_cannot_be_skipped(store):
    """P-01: the token is only issued after hello AND the manual fingerprint confirmation."""
    cid, code = store.create_code("p", now=1000)
    with pytest.raises(phone.PairError) as exc:
        store.redeem(cid, code, now=1001)
    assert exc.value.reason == "unconfirmed"
    store.server_proof(cid, "n" * 16, _FP, now=1001)  # hello alone is not enough
    with pytest.raises(phone.PairError) as exc:
        store.redeem(cid, code, now=1002)
    assert exc.value.reason == "unconfirmed"
    assert "skip" not in " ".join(store.redeem.__code__.co_varnames)
    store.confirm(cid, code, phone.short_fingerprint(_FP), _FP, now=1003)
    token, _ = store.redeem(cid, code, now=1004)
    assert store.verify_token(token, now=1005)


def test_confirm_needs_hello_first_and_the_right_code(store):
    cid, code = store.create_code("p", now=1000)
    with pytest.raises(phone.PairError) as exc:
        store.confirm(cid, code, phone.short_fingerprint(_FP), _FP, now=1001)
    assert exc.value.reason == "order"
    store.server_proof(cid, "n" * 16, _FP, now=1001)
    with pytest.raises(phone.PairError) as exc:
        store.confirm(cid, "wrong" * 5, phone.short_fingerprint(_FP), _FP, now=1002)
    assert exc.value.reason == "invalid"


def test_confirm_refuses_a_fingerprint_that_is_not_the_servers(store):
    cid, code = store.create_code("p", now=1000)
    store.server_proof(cid, "n" * 16, _FP, now=1001)
    for shown in ("", "0000 0000 0000 0000 0000 0000", phone.short_fingerprint("cd" * 32), phone.short_fingerprint(_FP)[:-5], None):
        with pytest.raises(phone.PairError) as exc:
            store.confirm(cid, code, shown, _FP, now=1002)
        assert exc.value.reason in ("mismatch", "invalid")
    with pytest.raises(phone.PairError):  # 5 wrong tries killed the code
        store.confirm(cid, code, phone.short_fingerprint(_FP), _FP, now=1003)


def test_confirm_accepts_the_value_with_any_grouping_or_case(store):
    cid, code = store.create_code("p", now=1000)
    store.server_proof(cid, "n" * 16, _FP, now=1001)
    store.confirm(cid, code, phone.short_fingerprint(_FP).upper().replace(" ", "-"), _FP, now=1002)


def test_short_fingerprint_is_six_groups_of_four_hex():
    fp = "0123456789abcdef" * 4
    assert phone.short_fingerprint(fp) == "0123 4567 89ab cdef 0123 4567"
    assert phone.short_fingerprint("zz") == ""


def test_confirm_expired_code_is_refused(store):
    cid, code = store.create_code("p", ttl_s=120, now=1000)
    store.server_proof(cid, "n" * 16, _FP, now=1001)
    with pytest.raises(phone.PairError) as exc:
        store.confirm(cid, code, phone.short_fingerprint(_FP), _FP, now=1000 + 500)
    assert exc.value.reason == "expired"


def test_code_live_only_for_usable_codes(store):
    cid, code = store.create_code("p", now=1000)
    assert store.code_live(cid, now=1001) and not store.code_live("0" * 16, now=1001)
    assert not store.code_live(None) and not store.code_live("../x") and not store.code_live(cid, now=2000)
    _redeem(store, cid, code, now=1002)
    assert not store.code_live(cid, now=1003)  # spent


def test_audit_and_logs_strip_escape_and_control_characters(tmp_path):
    """P-08: ESC / BEL / C1 / bidi marks never reach a log line."""
    nasty = "x\x1b[31mRED\x1b]0;pwn\x07\x85\u202eevil\r\n"
    assert phone.clean_log(nasty) == "x [31mRED ]0;pwn evil"
    log = phone.AuditLog(tmp_path / "a.jsonl")
    log.record("req\x1b", device=nasty, path="/x" + nasty, ip=nasty, note=nasty)
    raw = (tmp_path / "a.jsonl").read_bytes()
    assert b"\x1b" not in raw and b"\x07" not in raw and "\u202e".encode() not in raw and "\x85".encode() not in raw
    assert len(raw.splitlines()) == 1
    assert "\x1b" not in phone.sanitize_name("a\x1b[0mb\x9bc")
