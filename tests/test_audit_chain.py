"""P3-03 (C-OJ-10): hash-chained audit lines and ``jarvis audit verify``.

Every new audit line carries the hash of the previous line and its own hash,
so an edited/removed/reordered line is detected at the first broken link.
Older logs without chain fields stay readable and verify as legacy.
"""

from __future__ import annotations

import argparse
import json

from jarvis import audit_chain, cli_audit, system_access as sa, teams


LEAD = {
    "id": "lead",
    "name": "Ops lead",
    "prompt": "You coordinate the ops crew.",
    "role": "lead",
    "actions": ["system_status"],
}


def parse(argv):
    parser = argparse.ArgumentParser(prog="jarvis")
    sub = parser.add_subparsers(dest="cmd", required=True)
    cli_audit.register(sub)
    return parser.parse_args(argv)


def rows_of(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_rows(path, rows):
    path.write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- the chain


def test_system_audit_lines_link_to_the_previous_hash(tmp_path):
    path = tmp_path / "system-audit.jsonl"
    log = sa.AuditLog(path)
    for n in range(3):
        got = log.append({"action": "x", "n": n})
        assert got

    rows = rows_of(path)
    assert len(rows) == 3
    assert rows[0]["prev"] == audit_chain.GENESIS
    for before, after in zip(rows, rows[1:]):
        assert after["prev"] == before["hash"]
    for row in rows:
        assert row["hash"] == audit_chain.entry_hash(row)

    report = audit_chain.verify_path(path)
    assert report.ok and report.problem is None
    assert (report.lines, report.chained, report.legacy) == (3, 3, 0)


def test_edited_line_is_reported_as_the_first_broken_line(tmp_path, capsys):
    path = tmp_path / "system-audit.jsonl"
    log = sa.AuditLog(path)
    for n in range(4):
        got = log.append({"action": "fs_copy", "n": n, "phase": "result"})
        assert got

    rows = rows_of(path)
    rows[1]["phase"] = "tampered"
    rows[3]["phase"] = "tampered"
    write_rows(path, rows)

    report = audit_chain.verify_path(path)
    assert not report.ok
    assert report.problem is not None and report.problem.line == 2
    assert "hash mismatch" in report.problem.reason

    assert cli_audit.run(parse(["audit", "verify", str(path)])) == 1
    out = capsys.readouterr().out
    assert f"{path}:2" in out and "hash mismatch" in out


def test_removed_line_is_detected_at_the_next_link(tmp_path):
    path = tmp_path / "system-audit.jsonl"
    log = sa.AuditLog(path)
    for n in range(3):
        got = log.append({"action": "x", "n": n})
        assert got

    rows = rows_of(path)
    del rows[1]
    write_rows(path, rows)

    report = audit_chain.verify_path(path)
    assert not report.ok
    assert report.problem is not None and report.problem.line == 2
    assert "previous-hash mismatch" in report.problem.reason


def test_stripping_chain_fields_after_the_chain_started_is_detected(tmp_path):
    path = tmp_path / "system-audit.jsonl"
    log = sa.AuditLog(path)
    for n in range(3):
        got = log.append({"action": "x", "n": n})
        assert got

    rows = rows_of(path)
    del rows[-1]["hash"]
    del rows[-1]["prev"]
    write_rows(path, rows)

    report = audit_chain.verify_path(path)
    assert not report.ok
    assert report.problem is not None and report.problem.line == 3
    assert "chain fields missing" in report.problem.reason


def test_corrupted_hash_field_is_not_quietly_treated_as_legacy(tmp_path):
    path = tmp_path / "system-audit.jsonl"
    log = sa.AuditLog(path)
    for n in range(2):
        got = log.append({"action": "x", "n": n})
        assert got

    rows = rows_of(path)
    rows[0]["hash"] = "not-a-sha256"
    write_rows(path, rows)

    report = audit_chain.verify_path(path)
    assert not report.ok
    assert report.problem is not None and report.problem.line == 1
    assert "broken chain fields" in report.problem.reason


# ---------------------------------------------------------------- legacy logs


def test_legacy_log_still_reads_and_verifies_as_legacy(tmp_path):
    path = tmp_path / "old-audit.jsonl"
    path.write_text(
        '{"ts": "2026-01-01T00:00:00+0000", "event": "team.created", "outcome": "applied"}\n'
        '{"ts": "2026-01-01T00:00:01+0000", "event": "task.denied", "outcome": "denied"}\n',
        encoding="utf-8",
    )

    # The old reader is unchanged: both lines come back.
    assert [row["event"] for row in sa.AuditLog(path).tail(10)] == ["team.created", "task.denied"]

    report = audit_chain.verify_path(path)
    assert report.ok and report.problem is None
    assert (report.lines, report.chained, report.legacy) == (2, 0, 2)
    assert cli_audit.run(parse(["audit", "verify", str(path)])) == 0


def test_appending_after_a_legacy_line_links_to_its_bytes(tmp_path):
    path = tmp_path / "old-audit.jsonl"
    legacy = b'{"ts": "2026-01-01T00:00:00+0000", "event": "team.created"}\n'
    path.write_bytes(legacy)

    log = sa.AuditLog(path)
    got = log.append({"event": "team.updated"})
    assert got

    rows = rows_of(path)
    assert len(rows) == 2
    assert "prev" not in rows[0]  # the legacy line is never rewritten
    assert rows[1]["prev"] == audit_chain.raw_line_hash(legacy.splitlines()[-1])
    report = audit_chain.verify_path(path)
    assert report.ok and (report.lines, report.chained, report.legacy) == (2, 1, 1)


# ---------------------------------------------------------------- rotation


def test_rotation_keeps_one_chain_across_files(tmp_path):
    path = tmp_path / "system-audit.jsonl"
    log = sa.AuditLog(path, max_bytes=1200, keep=50)
    for n in range(30):
        got = log.append({"action": "fill", "n": n, "detail": "y" * 40})
        assert got
    rotated = tmp_path / "system-audit.jsonl.1"
    assert rotated.exists()

    report = audit_chain.verify_path(path)
    assert report.ok and report.problem is None
    assert report.lines == 30 and report.chained == 30

    # The live file's first line continues the rotated file's chain.
    assert rows_of(path)[0]["prev"] == rows_of(rotated)[-1]["hash"]


def test_append_after_a_rotation_crash_heals_the_chain(tmp_path):
    path = tmp_path / "system-audit.jsonl"
    log = sa.AuditLog(path)
    for n in range(2):
        got = log.append({"action": "x", "n": n})
        assert got
    # Simulate a crash after the rename and before the first write in the new file.
    last = rows_of(path)[-1]
    path.replace(tmp_path / "system-audit.jsonl.1")

    got = log.append({"action": "after-crash"})
    assert got
    rows = rows_of(path)
    assert rows[0]["prev"] == last["hash"]
    assert audit_chain.verify_path(path).ok


def test_tamper_in_a_rotated_file_is_found(tmp_path):
    path = tmp_path / "system-audit.jsonl"
    log = sa.AuditLog(path, max_bytes=1200, keep=50)
    for n in range(10):
        got = log.append({"action": "fill", "n": n, "detail": "y" * 40})
        assert got
    rotated = tmp_path / "system-audit.jsonl.1"
    assert rotated.exists()

    rows = rows_of(rotated)
    rows[0]["detail"] = "changed"
    write_rows(rotated, rows)

    report = audit_chain.verify_path(path)
    assert not report.ok
    assert report.problem is not None and report.problem.path == str(rotated)
    assert "hash mismatch" in report.problem.reason


# ---------------------------------------------------------------- teams audit


def test_teams_audit_is_chained_readable_and_tamper_detected(tmp_path):
    store = teams.TeamsStore(
        config_path=tmp_path / "teams.yaml",
        audit_path=tmp_path / "teams-audit.jsonl",
        execution_config_path=tmp_path / "config.yaml",
    )
    store.create_team(name="Ops", actions=["system_status"], members=[LEAD])

    rows = rows_of(store.audit_path)
    assert [row["event"] for row in store.read_audit()] == ["team.created"]
    assert rows[0]["prev"] == audit_chain.GENESIS
    assert rows[0]["hash"] == audit_chain.entry_hash(rows[0])
    assert audit_chain.verify_path(store.audit_path).ok

    rows[0]["detail"] = "tampered"
    write_rows(store.audit_path, rows)
    report = audit_chain.verify_path(store.audit_path)
    assert not report.ok and report.problem is not None and report.problem.line == 1
    assert "hash mismatch" in report.problem.reason


def test_teams_audit_appends_to_a_legacy_file_with_a_link(tmp_path):
    store = teams.TeamsStore(
        config_path=tmp_path / "teams.yaml",
        audit_path=tmp_path / "teams-audit.jsonl",
        execution_config_path=tmp_path / "config.yaml",
    )
    legacy = b'{"event": "team.created", "outcome": "applied"}\n'
    store.audit_path.write_bytes(legacy)

    store.create_team(name="Ops", actions=["system_status"], members=[LEAD])

    rows = rows_of(store.audit_path)
    assert len(rows) == 2 and "prev" not in rows[0]
    assert rows[1]["prev"] == audit_chain.raw_line_hash(legacy.splitlines()[-1])
    report = audit_chain.verify_path(store.audit_path)
    assert report.ok and (report.chained, report.legacy) == (1, 1)
    assert [row["event"] for row in store.read_audit()] == ["team.created", "team.created"]


# ---------------------------------------------------------------- cli


def test_verify_reports_a_missing_explicit_path(tmp_path, capsys):
    assert cli_audit.run(parse(["audit", "verify", str(tmp_path / "nope.jsonl")])) == 2
    assert "no such audit log" in capsys.readouterr().err


def test_default_verify_uses_the_temp_home_and_tolerates_missing_logs(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("JARVIS_TEAMS_AUDIT", raising=False)

    assert cli_audit.run(parse(["audit", "verify"])) == 0
    out = capsys.readouterr().out
    assert str(home / ".jarvis" / "system-audit.jsonl") in out
    assert str(home / ".jarvis" / "teams-audit.jsonl") in out


def test_cli_main_dispatches_audit_verify(tmp_path, capsys):
    from jarvis import cli

    path = tmp_path / "system-audit.jsonl"
    log = sa.AuditLog(path)
    got = log.append({"action": "x"})
    assert got

    assert cli.main(["audit", "verify", str(path)]) == 0
    assert "ok" in capsys.readouterr().out

    rows = rows_of(path)
    rows[0]["action"] = "changed"
    write_rows(path, rows)
    assert cli.main(["audit", "verify", str(path)]) == 1
    assert "BROKEN" in capsys.readouterr().out


def test_verify_json_output_names_the_broken_line(tmp_path, capsys):
    path = tmp_path / "system-audit.jsonl"
    log = sa.AuditLog(path)
    for n in range(2):
        got = log.append({"action": "x", "n": n})
        assert got
    rows = rows_of(path)
    rows[0]["n"] = 99
    write_rows(path, rows)

    assert cli_audit.run(parse(["audit", "verify", str(path), "--json"])) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["files"][0]["problem"]["line"] == 1
    assert "hash mismatch" in payload["files"][0]["problem"]["reason"]
