"""What I heard: the transcript history, the opt-in misheard log, and `jarvis heard` (row 2426).

No audio, no network, no real ~/.jarvis: every store takes a temp directory.
"""

import json
import os
import stat
from pathlib import Path

import pytest

from jarvis import agent_eval, heard


def _store(tmp_path, **kw):
    return heard.HeardStore(tmp_path / "heard", **kw)


def test_record_and_last_are_newest_first(tmp_path):
    store = _store(tmp_path)
    store.record("hello there", language="en", confidence=0.91, engine="faster_whisper", duration_s=1.5)
    store.record("kal ka mausam", language="hi", engine="sarvam")
    rows = store.last(20)
    assert [r.text for r in rows] == ["kal ka mausam", "hello there"]
    assert rows[0].engine == "sarvam" and rows[0].language == "hi" and rows[0].confidence is None
    assert rows[1].confidence == pytest.approx(0.91)
    assert rows[0].ts and rows[0].id and rows[0].id != rows[1].id


def test_last_n_limits_and_bad_n_is_safe(tmp_path):
    store = _store(tmp_path)
    for i in range(7):
        store.record(f"line {i}")
    assert [r.text for r in store.last(3)] == ["line 6", "line 5", "line 4"]
    assert store.last(0) == []
    assert len(store.last(-5)) == 0
    assert len(store.last(10_000)) == 7


def test_history_is_capped_and_oldest_goes_first(tmp_path):
    store = _store(tmp_path, max_entries=5)
    for i in range(12):
        store.record(f"line {i}")
    rows = store.last(100)
    assert [r.text for r in rows] == [f"line {i}" for i in range(11, 6, -1)]
    lines = (tmp_path / "heard" / heard.HISTORY_FILE).read_text().splitlines()
    assert len(lines) == 5


def test_files_are_private_and_json_lines(tmp_path):
    store = _store(tmp_path)
    store.record("private words", language="en")
    path = tmp_path / "heard" / heard.HISTORY_FILE
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(path.parent).st_mode) == 0o700
    row = json.loads(path.read_text().splitlines()[0])
    assert row["text"] == "private words" and "ts" in row


def test_secret_shaped_text_is_masked_before_it_is_written(tmp_path):
    store = _store(tmp_path)
    store.record("my key is sk-abcdefghijklmnopqrstuvwxyz0123456789 ok")
    raw = (tmp_path / "heard" / heard.HISTORY_FILE).read_text()
    assert "sk-abcdefghijklmnopqrstuvwxyz0123456789" not in raw


def test_disabled_history_writes_nothing(tmp_path):
    store = _store(tmp_path, enabled=False)
    assert store.record("anything") is None
    assert store.last(5) == []
    assert not (tmp_path / "heard").exists()


def test_empty_text_is_not_recorded(tmp_path):
    store = _store(tmp_path)
    assert store.record("   ") is None
    assert store.last(5) == []


def test_corrupt_lines_are_skipped_not_fatal(tmp_path):
    store = _store(tmp_path)
    store.record("good one")
    path = tmp_path / "heard" / heard.HISTORY_FILE
    with path.open("a") as fh:
        fh.write("{not json\n\n[1,2]\n")
    store.record("good two")
    assert [r.text for r in store.last(10)] == ["good two", "good one"]


def test_clear_removes_history_and_corrections(tmp_path):
    store = _store(tmp_path)
    store.record("a")
    log = heard.MisheardLog(tmp_path / "heard", enabled=True)
    log.add(store.last(1)[0], "b")
    store.clear()
    assert store.last(5) == []
    assert log.list() == []


def test_data_dir_follows_env_then_home(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_HEARD_DIR", str(tmp_path / "x"))
    assert heard.data_dir() == tmp_path / "x"
    monkeypatch.delenv("JARVIS_HEARD_DIR")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert heard.data_dir() == tmp_path / ".jarvis" / "heard"


# -- format --------------------------------------------------------------------


def test_format_lines_show_time_engine_language_and_confidence(tmp_path):
    store = _store(tmp_path)
    store.record("hello", language="en", confidence=0.5, engine="faster_whisper")
    store.record("namaste", language=None, engine="sarvam")
    lines = heard.format_entries(store.last(5))
    assert "namaste" in lines[0] and "sarvam" in lines[0] and "lang ?" in lines[0] and "conf -" in lines[0]
    assert "hello" in lines[1] and "faster_whisper" in lines[1] and "lang en" in lines[1] and "conf 0.50" in lines[1]


def test_format_empty_says_so_plainly():
    assert heard.format_entries([]) == ["Nothing heard yet."]


# -- misheard log --------------------------------------------------------------


def test_misheard_is_off_by_default_and_writes_nothing(tmp_path):
    store = _store(tmp_path)
    entry = store.record("recall the weather")
    log = heard.MisheardLog(tmp_path / "heard")
    assert log.enabled is False
    assert log.add(entry, "tell me the weather") is None
    assert log.list() == []
    assert not (tmp_path / "heard" / heard.MISHEARD_FILE).exists()


def test_misheard_add_stores_heard_and_correction_locally(tmp_path):
    store = _store(tmp_path)
    entry = store.record("recall the weather", language="en", confidence=0.4, engine="faster_whisper")
    log = heard.MisheardLog(tmp_path / "heard", enabled=True)
    row = log.add(entry, "tell me the weather")
    assert row["heard"] == "recall the weather" and row["correction"] == "tell me the weather"
    assert row["engine"] == "faster_whisper" and row["entry_id"] == entry.id and "audio" not in row
    path = tmp_path / "heard" / heard.MISHEARD_FILE
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert log.list()[0]["correction"] == "tell me the weather"
    assert log.count() == 1


def test_misheard_rejects_an_empty_correction(tmp_path):
    entry = _store(tmp_path).record("x one")
    log = heard.MisheardLog(tmp_path / "heard", enabled=True)
    assert log.add(entry, "   ") is None
    assert log.count() == 0


def test_misheard_marking_the_same_transcript_again_replaces_it(tmp_path):
    entry = _store(tmp_path).record("recall the weather")
    log = heard.MisheardLog(tmp_path / "heard", enabled=True)
    log.add(entry, "tell me the weather")
    log.add(entry, "tell me today's weather")
    rows = log.list()
    assert len(rows) == 1 and rows[0]["correction"] == "tell me today's weather"


def test_misheard_audio_is_saved_only_with_its_own_flag(tmp_path):
    entry = _store(tmp_path).record("recall the weather")
    wav = b"RIFF....WAVEfake"
    off = heard.MisheardLog(tmp_path / "heard", enabled=True, save_audio=False)
    assert "audio" not in off.add(entry, "tell me the weather", audio_wav=wav)
    assert not (tmp_path / "heard" / heard.AUDIO_DIR).exists()
    on = heard.MisheardLog(tmp_path / "heard2", enabled=True, save_audio=True)
    row = on.add(entry, "tell me the weather", audio_wav=wav)
    audio = Path(tmp_path / "heard2" / row["audio"])
    assert audio.read_bytes() == wav and stat.S_IMODE(os.stat(audio).st_mode) == 0o600
    on.add(entry, "tell me the weather", audio_wav=None)  # no clip kept: still fine


def test_misheard_never_uses_the_network(tmp_path, monkeypatch):
    import socket

    def refuse(*a, **k):
        raise AssertionError("misheard log must not open a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    entry = _store(tmp_path).record("a b c")
    heard.MisheardLog(tmp_path / "heard", enabled=True).add(entry, "d e f")


def test_flags_come_from_config_with_safe_defaults():
    assert heard.settings_from({}) == heard.HeardSettings(history=True, max_entries=200, misheard_log=False, save_audio=False)
    cfg = {"heard": {"history": False, "max_entries": "50", "misheard_log": True, "save_audio": True}}
    got = heard.settings_from(cfg)
    assert got == heard.HeardSettings(history=False, max_entries=50, misheard_log=True, save_audio=True)
    assert heard.settings_from({"heard": {"max_entries": "junk"}}).max_entries == 200
    assert heard.settings_from({"heard": "nope"}).misheard_log is False


# -- personal eval wiring ------------------------------------------------------


def test_misheard_rows_become_personal_checks(tmp_path):
    entry = _store(tmp_path).record("recall the weather")
    log = heard.MisheardLog(tmp_path / "heard", enabled=True)
    log.add(entry, "tell me the weather")
    tasks = agent_eval.load_misheard_tasks(log)
    assert len(tasks) == 1
    task = tasks[0]
    assert task.prompt == "tell me the weather" and task.match == "personal"
    assert task.id.startswith(agent_eval.PERSONAL_PREFIX) and "heard" in task.tags
    assert agent_eval._is_personal(task.id)


def test_run_personal_includes_misheard_checks_when_given(tmp_path):
    from jarvis.feedback import FeedbackStore

    entry = _store(tmp_path).record("recall the weather")
    log = heard.MisheardLog(tmp_path / "heard", enabled=True)
    log.add(entry, "tell me the weather")
    run = agent_eval.run_personal(
        FeedbackStore(tmp_path / "fb.db"), [], agent_eval.FakeAgent("sunny"),
        history_path=None, misheard=log,
    )
    assert run.personal_total == 1 and run.personal_passed == 1
    plain = agent_eval.run_personal(FeedbackStore(tmp_path / "fb2.db"), [], agent_eval.FakeAgent("sunny"), history_path=None)
    assert plain.personal_total == 0


# -- CLI -----------------------------------------------------------------------


def test_cli_heard_prints_the_same_list(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    monkeypatch.setenv("JARVIS_HEARD_DIR", str(tmp_path / "h"))
    store = heard.HeardStore()
    for i in range(30):
        store.record(f"said {i}", language="en", engine="faster_whisper")
    assert cli.main(["heard", "--last", "20"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 20 and "said 29" in out[0] and "said 10" in out[-1]
    assert out == heard.format_entries(store.last(20))


def test_cli_heard_json_and_empty(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    monkeypatch.setenv("JARVIS_HEARD_DIR", str(tmp_path / "h"))
    assert cli.main(["heard"]) == 0
    assert "Nothing heard yet." in capsys.readouterr().out
    heard.HeardStore().record("one two", language="hi", engine="sarvam")
    assert cli.main(["heard", "--last", "5", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data[0]["text"] == "one two" and data[0]["engine"] == "sarvam"


def test_cli_heard_rejects_a_bad_count(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    monkeypatch.setenv("JARVIS_HEARD_DIR", str(tmp_path / "h"))
    assert cli.main(["heard", "--last", "0"]) == 2
    assert "at least 1" in capsys.readouterr().err
