"""Row 2388 Lane W5: config and docs keep LAN off and say what still blocks it."""

from pathlib import Path

from jarvis import phone

SRC = Path(__file__).resolve().parents[1] / "src" / "jarvis"


def test_lan_stays_off_and_the_review_note_stays():
    cfg = (SRC.parents[1] / "config" / "jarvis.yaml").read_text()
    assert "allow_lan: false" in cfg and "security review pending" in cfg
    assert phone.PhoneConfig().allow_lan is False


def test_docs_name_what_still_blocks_lan_mode():
    doc = (SRC.parents[1] / "docs" / "phone.md").read_text().lower()
    for needle in ("still blocks", "browser-verifiable certificate", "ios safari", "android chrome", "5 wrong"):
        assert needle in doc, needle
