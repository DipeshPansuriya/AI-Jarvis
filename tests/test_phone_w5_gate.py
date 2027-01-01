"""Row 2388 Lane W5: N-03 the failure and blind-throttle tables are bounded (LRU, hard max, entries expire)."""

from jarvis import phone


def test_blind_table_is_bounded_and_rejects_do_not_create_keys():
    gate = phone.FailureGate(blind_per_addr=2, blind_global=10_000, blind_window_s=60)
    for i in range(5000):
        gate.allow_blind(f"10.{i // 250}.{i % 250}.1", now=1.0)
    assert len(gate._blind) <= gate.MAX_KEYS
    for _ in range(5):  # a rejected key is never stored
        gate.allow_blind("9.9.9.9", now=1.0)
        gate.allow_blind("9.9.9.9", now=1.0)
    size = len(gate._blind)
    tiny = phone.FailureGate(blind_per_addr=1, blind_global=1, blind_window_s=60)
    assert tiny.allow_blind("a", now=1.0)
    assert not tiny.allow_blind("b", now=1.0)  # global budget spent: "b" is rejected...
    assert "b" not in tiny._blind  # ...and never gets a key
    assert size <= gate.MAX_KEYS


def test_blind_entries_expire_even_when_only_rejects_arrive():
    gate = phone.FailureGate(blind_per_addr=1, blind_global=2, blind_window_s=60)
    assert gate.allow_blind("a", now=0.0) and gate.allow_blind("b", now=0.0)
    assert not gate.allow_blind("c", now=1.0)  # reject path
    assert not gate.allow_blind("c", now=100.0 - 98)  # still inside the window
    assert gate.allow_blind("c", now=100.0)  # a and b expired, c admitted
    assert set(gate._blind) == {"c"}


def test_fail_and_lock_tables_are_bounded():
    gate = phone.FailureGate()
    for i in range(5000):
        gate.fail(f"10.{i // 250}.{i % 250}.1", now=1.0)
    assert len(gate._fails) <= gate.MAX_KEYS
    for i in range(5000):
        for _ in range(5):
            gate.fail(f"11.{i // 250}.{i % 250}.1", now=1.0)
    assert len(gate._until) <= gate.MAX_KEYS
    assert len(gate._fails) <= gate.MAX_KEYS
    assert gate.locked("11.19.249.1", now=2.0)  # the newest lock is still there
    gate.fail("x", now=5000.0)  # long after: expired locks leave the table
    assert len(gate._until) <= 1
