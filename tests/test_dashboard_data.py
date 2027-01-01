"""Shared collectors (dashboard_data): shape, error handling, redaction.

Headless: nothing here touches a display, a port, a model or the network.
"""

from pathlib import Path

import yaml

from jarvis import dashboard_data as dd
from jarvis import redaction

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "config" / "jarvis.yaml"


def test_status_describes_the_effective_config(tmp_path, monkeypatch):
    # Isolate from any developer user config: the shipped config is the base.
    user_cfg = tmp_path / "user.yaml"
    user_cfg.write_text("")
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(user_cfg))
    app = dd.DashboardData(BASE)
    status = app.status()
    assert status["version"]
    assert status["llm"]["profile"] == "splash"
    assert status["stages"]["stt"] == "faster_whisper"
    assert status["wake_word"] is True
    assert set(status["features"]) >= {"memory", "tools", "calendar", "media", "browser"}


def test_every_collector_returns_a_dict_and_never_raises():
    app = dd.DashboardData(BASE)
    for name in ("status", "memory", "reminders", "calendar", "media", "browser"):
        payload = getattr(app, name)()
        assert isinstance(payload, dict), name
    overview = app.overview()
    assert set(overview) >= {"status", "memory", "reminders", "calendar", "media", "browser"}


def test_missing_databases_are_reported_not_raised(tmp_path):
    raw = yaml.safe_load(BASE.read_text())
    raw["memory"]["db_path"] = str(tmp_path / "missing-memory.db")
    raw["tools"]["reminders_db"] = str(tmp_path / "missing-reminders.db")
    path = tmp_path / "jarvis.yaml"
    path.write_text(yaml.safe_dump(raw))
    app = dd.DashboardData(path)
    memory = app.memory()
    reminders = app.reminders()
    assert memory["error"] and "not found" in memory["error"]
    assert reminders["error"] and "not found" in reminders["error"]


def test_memory_search_reads_chunks(tmp_path):
    import sqlite3

    db = tmp_path / "memory.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE VIRTUAL TABLE memory_fts USING fts5(content, source UNINDEXED, meta UNINDEXED)"
    )
    conn.execute("INSERT INTO memory_fts (content, source, meta) VALUES (?, ?, ?)",
                 ("Dipesh prefers espresso in the morning", "USER.md", '{"source": "USER.md"}'))
    conn.commit()
    conn.close()

    raw = yaml.safe_load(BASE.read_text())
    raw["memory"]["db_path"] = str(db)
    path = tmp_path / "jarvis.yaml"
    path.write_text(yaml.safe_dump(raw))
    app = dd.DashboardData(path)

    listed = app.memory(k=5)
    assert listed["chunks"] == 1
    assert listed["hits"][0]["source"] == "USER.md"
    found = app.memory(query="espresso", k=5)
    assert found["hits"] and "espresso" in found["hits"][0]["text"]


def test_config_view_redacts_secret_values(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_TEST_SECRET", "super-secret-value")
    raw = yaml.safe_load(BASE.read_text())
    raw["email"]["imap"]["password_env"] = "JARVIS_TEST_SECRET"
    path = tmp_path / "jarvis.yaml"
    path.write_text(yaml.safe_dump(raw))
    view = dd.DashboardData(path).config_view()
    assert "super-secret-value" not in view["text"]
    assert view["redactions"] == 0  # *_env keeps the NAME, not a value


def test_redaction_helpers_are_shared_with_webui():
    from jarvis import webui

    assert dd.redact_text is redaction.redact_text
    assert webui.secret_env_values is dd.secret_env_values
    assert webui.JarvisApp.__mro__[1] is dd.DashboardData


def test_env_name_pattern_rejects_a_trailing_newline():
    """J-46: `$` also matches before a trailing newline; the NAME must be exact."""
    assert dd._ENV_NAME_RE.fullmatch("FAL_KEY")
    assert dd._ENV_NAME_RE.fullmatch("FAL_KEY\n") is None


def test_a_name_with_a_trailing_newline_is_normalized_before_redaction():
    out, count = dd.redact_text("media:\n  api_key_env: FAL_KEY\n")
    assert "api_key_env: FAL_KEY" in out and count == 0
    assert redaction.needs_redaction("api_key_env", "FAL_KEY\n") is False  # trimmed, then a valid NAME
    assert redaction.needs_redaction("api_key_env", "hunter2\n") is True  # still not a NAME


def test_strip_comments_keeps_quoted_hashes_and_block_scalars():
    text = (
        "# header note\n"
        "app:\n"
        '  name: "Jarvis # 1"  # trailing note\n'
        "  prompt: |\n"
        "    line # not a comment\n"
        "  theme: dark   # pick one\n"
    )
    out = dd.strip_comments(text)
    assert "# header note" not in out and "trailing note" not in out and "pick one" not in out
    assert '"Jarvis # 1"' in out
    assert "line # not a comment" in out
    assert "theme: dark" in out
