"""Row 2405 (lane Z1): shipped config has the K4 `update:` and `freshness:` sections, conservative and off."""

from pathlib import Path

import yaml

from jarvis import freshness, learning, update

CONFIG = Path(__file__).resolve().parents[1] / "config" / "jarvis.yaml"


def _raw() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_update_section_is_conservative():
    raw = _raw()
    cfg = update.settings(raw)
    assert "update" in raw
    assert cfg.repo == "" and cfg.remote == "origin" and cfg.branch == "main"
    assert cfg.check_on_launch is False  # nothing runs by itself
    assert isinstance(raw["update"].get("pins"), dict)


def test_freshness_section_default_30():
    assert _raw()["freshness"]["max_age_minutes"] == 30
    assert freshness.max_age_from(_raw()) == 30.0


def test_auto_facts_ships_on_and_the_comment_names_three_modes():
    # Row 2599 deliberately flipped the shipped default to auto; the comment
    # still documents all three modes (off | review | auto).
    raw = _raw()
    assert learning.parse_mode(raw["memory"]["auto_facts"]) == "auto"
    line = next(ln for ln in CONFIG.read_text(encoding="utf-8").splitlines() if "auto_facts:" in ln)
    assert "off" in line and "review" in line and "auto" in line


def test_shipped_config_still_loads():
    from jarvis.config import JarvisConfig

    cfg = JarvisConfig.load(CONFIG, user_config=False)
    assert cfg.raw["update"]["check_on_launch"] is False
