"""Row 2599: `jarvis memory reindex` / `stats` / `export` (cli.py, memory only)."""

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
import yaml  # noqa: E402

from jarvis.cli import main  # noqa: E402
from jarvis.config import JarvisConfig  # noqa: E402
from jarvis.conversations import ConversationStore  # noqa: E402
from jarvis.memory import build_memory_service  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _write_config(tmp_path: Path) -> Path:
    """The shipped config with every memory path pointed into the temp dir."""
    raw = yaml.safe_load((ROOT / "config" / "jarvis.yaml").read_text(encoding="utf-8"))
    raw["memory"].update(
        {
            "enabled": True,
            "dir": str(tmp_path / "memory"),
            "db_path": str(tmp_path / "memory.db"),
            "facts_db": str(tmp_path / "facts.db"),
            "conversations_db": str(tmp_path / "conversations.db"),
            "auto_facts": "auto",
        }
    )
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return cfg


def _add_turns(db: Path, pairs: list[tuple[str, str]]) -> None:
    store = ConversationStore(db)
    cid = store.create("cli test")
    for user_text, reply_text in pairs:
        store.append(cid, "user", user_text)
        store.append(cid, "assistant", reply_text)


def test_cli_memory_reindex_is_idempotent(tmp_path, capsys):
    cfg = _write_config(tmp_path)
    _add_turns(tmp_path / "conversations.db", [("I live in Lisbon", "Nice"), ("I have a cat", "Cute")])

    assert main(["memory", "reindex", "--config", str(cfg)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["indexed"] == 2, first
    assert first["turns_total"] == 2, first

    assert main(["memory", "reindex", "--config", str(cfg)]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["indexed"] == 0, second
    assert second["skipped"] == 2, second

    # the turns are searchable with their date and source
    from jarvis.memory import build_memory_service

    service = build_memory_service(JarvisConfig.load(cfg, user_config=False).memory_cfg())
    assert service is not None
    hits = service.recall_for_turn("Lisbon")
    assert any("Lisbon" in item["text"] for item in hits)
    assert any(item.get("source", "").startswith("conversations:") for item in hits)


def test_cli_memory_stats_counts_facts_and_turns(tmp_path, capsys):
    cfg = _write_config(tmp_path)
    _add_turns(tmp_path / "conversations.db", [("A fact about teapots", "Sure")])
    from jarvis.memory import build_memory_service

    service = build_memory_service(JarvisConfig.load(cfg, user_config=False).memory_cfg())
    assert service is not None
    service.remember_fact("Teapots are best in the morning")
    service.backfill(tmp_path / "conversations.db")

    assert main(["memory", "stats", "--config", str(cfg)]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["facts"] == 1, stats
    assert stats["turns_indexed"] == 1, stats
    assert stats["chunks"] >= 2, stats  # the fact plus the turn


def test_cli_memory_export_writes_a_notes_file(tmp_path, capsys):
    cfg = _write_config(tmp_path)
    service = build_memory_service(JarvisConfig.load(cfg, user_config=False).memory_cfg())
    assert service is not None
    service.remember_fact("Teapots are best in the morning")

    assert main(["memory", "export", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "exported:" in out
    notes = tmp_path / "memory" / "notes"
    assert any(notes.glob("facts-*.md")), list(notes.glob("*"))
    assert "Teapots" in "".join(path.read_text() for path in notes.glob("facts-*.md"))


def test_cli_memory_requires_a_subcommand(tmp_path):
    cfg = _write_config(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["memory", "--config", str(cfg)])
    assert exc.value.code == 2