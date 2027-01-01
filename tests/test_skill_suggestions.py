"""Skill suggestions from repeated tool sequences (P3-14, C-OJ-08).

Proposals only: nothing here may install or enable a skill, and a suggestion
must never carry a value from a turn (names only).
"""

import json
import stat
from datetime import datetime, timezone

import pytest

from jarvis import skill_suggestions as ss
from jarvis.trace import TraceRecorder

FIXED = datetime(2026, 3, 1, 9, 0, tzinfo=timezone.utc)


def clock():
    return FIXED


def raw_cfg(tmp_path, *, enabled=True, min_repeats=3, max_steps=8):
    return {
        "learning_loop": {
            "skill_suggestions": {
                "enabled": enabled,
                "min_repeats": min_repeats,
                "max_steps": max_steps,
                "db": str(tmp_path / "suggestions.db"),
            }
        }
    }


def card(name, ok=True, result=None):
    return {"name": name, "args_summary": f"a={name}", "result_summary": result or f"{name} ok",
            "ok": ok, "duration_ms": 1.0}


def service(tmp_path, **kwargs):
    return ss.SkillSuggestionService(ss.SuggestionStore(tmp_path / "s.db"), clock=clock, **kwargs)


# -- sequence rules ------------------------------------------------------------------------------------


def test_sequence_needs_two_ok_cards_and_short_identifier_names():
    assert ss.sequence_of([card("file_read"), card("file_write")]) == ("file_read", "file_write")
    assert ss.sequence_of([card("file_read")]) == ()  # one tool is not a habit
    assert ss.sequence_of([card("file_read"), card("file_write", ok=False)]) == ()  # a failed turn is ignored
    assert ss.sequence_of([card("no spaces here"), card("file_write")]) == ()
    assert ss.sequence_of([card(f"t{i}") for i in range(9)], max_steps=8) == ()


def test_three_sightings_write_exactly_one_proposal(tmp_path):
    svc = service(tmp_path)
    turn = [card("list_reminders"), card("current_datetime"), card("add_reminder")]
    assert svc.observe(turn).action == "counted"
    assert svc.observe(turn).action == "counted"
    third = svc.observe(turn)
    assert third.action == "proposed" and third.count == 3
    assert len(svc.proposals()) == 1
    # A fourth sighting updates the count but never creates a second proposal.
    assert svc.observe(turn).action == "counted"
    assert len(svc.proposals()) == 1


def test_proposal_is_a_reviewable_draft_and_installs_nothing(tmp_path):
    svc = service(tmp_path)
    turn = [card("file_list"), card("file_read")]
    for _ in range(3):
        observation = svc.observe(turn)
    body = observation.proposal.body
    assert body.startswith("---")
    assert "name: seq-file-list-file-read" in body
    assert "`file_list`" in body and "`file_read`" in body
    assert "PROPOSAL only" in body and "never installs" in body.lower()
    # The only file written is the suggestion store; no skills directory is touched.
    files = {p.name for p in tmp_path.rglob("*") if p.is_file()}
    assert files == {"s.db"}
    assert stat.S_IMODE((tmp_path / "s.db").stat().st_mode) == 0o600


def test_dismissed_sequence_is_never_proposed_again(tmp_path):
    svc = service(tmp_path)
    turn = [card("file_list"), card("file_read")]
    for _ in range(3):
        observation = svc.observe(turn)
    svc.dismiss(observation.proposal.id)
    assert svc.proposals("proposed") == []
    for _ in range(5):
        assert svc.observe(turn).action == "counted"
    assert svc.proposals("proposed") == []


def test_min_repeats_is_honoured(tmp_path):
    svc = service(tmp_path, min_repeats=5)
    turn = [card("file_list"), card("file_read")]
    for _ in range(4):
        assert svc.observe(turn).proposal is None
    assert svc.observe(turn).proposal is not None


def test_proposal_body_never_carries_argument_values(tmp_path):
    """The cards are scrubbed summaries; the draft must still be names only."""
    svc = service(tmp_path)
    turn = [card("file_read", result="password is hunter2"), card("file_write")]
    for _ in range(3):
        observation = svc.observe(turn)
    assert "hunter2" not in observation.proposal.body
    assert "password" not in observation.proposal.body.lower()


def test_store_is_bounded_by_max_proposals(tmp_path):
    store = ss.SuggestionStore(tmp_path / "b.db", max_proposals=2)
    for i in range(5):
        names = (f"tool_{i}", "shared")
        store.bump(names, now=FIXED)
        store.add(names, 3, name=f"n{i}", body="draft", now=FIXED)
    assert len(store.proposals("proposed")) == 2


# -- flags and wiring ----------------------------------------------------------------------------------


def test_flag_off_returns_no_service_and_no_observer(tmp_path):
    raw = raw_cfg(tmp_path, enabled=False)
    assert ss.service_from_config(raw) is None
    assert ss.build_observer(raw) is None


def test_flag_on_builds_an_observer(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_SUGGESTIONS_DB", str(tmp_path / "observed.db"))
    raw = raw_cfg(tmp_path)
    observer = ss.build_observer(raw, clock=clock)
    assert callable(observer)
    turn = [card("file_list"), card("file_read")]
    for _ in range(3):
        observer(turn)
    proposals = ss.service_from_config(raw)
    assert proposals is not None
    assert len(proposals.proposals()) == 1
    assert proposals.proposals()[0].tools == ("file_list", "file_read")


def test_trace_recorder_feeds_the_observer_once_per_drained_turn(tmp_path):
    seen = []
    rec = TraceRecorder(observer=seen.append)
    rec.record("a", {}, "ok", 1.0)
    rec.record("b", {}, "ok", 1.0)
    assert seen == []  # nothing until the turn is drained
    cards = rec.drain()
    assert len(cards) == 2
    assert len(seen) == 1 and [c["name"] for c in seen[0]] == ["a", "b"]
    assert rec.drain() == []  # an empty turn is not observed


def test_a_broken_observer_never_breaks_a_turn():
    def boom(_cards):
        raise RuntimeError("observer exploded")

    rec = TraceRecorder(observer=boom)
    rec.record("a", {}, "ok", 1.0)
    assert len(rec.drain()) == 1  # the cards still come back


def test_store_rows_are_json_serialisable(tmp_path):
    svc = service(tmp_path)
    turn = [card("file_list"), card("file_read")]
    for _ in range(3):
        observation = svc.observe(turn)
    json.dumps(observation.proposal.to_dict())
    json.dumps([p.to_dict() for p in svc.proposals()])
