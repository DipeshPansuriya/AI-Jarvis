"""Row 2405 (lane Z1): the Keys panel strings live in i18n.py (en + hi_en), not in the panel module."""

import re
import subprocess
import sys
from pathlib import Path

from jarvis import i18n

SRC = Path(__file__).resolve().parents[1] / "src" / "jarvis"


def test_keys_strings_exist_without_importing_the_panel():
    code = ("import jarvis.i18n as i; assert 'keys.title' in i.STRINGS['en'] and 'keys.title' in i.STRINGS['hi_en']; "
            "import sys; assert 'jarvis.ui.keys_panel' not in sys.modules")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_keys_strings_have_parity_and_same_placeholders():
    en = {k: v for k, v in i18n.STRINGS["en"].items() if k.startswith("keys.")}
    hi = {k: v for k, v in i18n.STRINGS["hi_en"].items() if k.startswith("keys.")}
    assert len(en) >= 38 and set(en) == set(hi)
    for key in en:
        assert set(re.findall(r"\{(\w+)\}", en[key])) == set(re.findall(r"\{(\w+)\}", hi[key])), key
        assert hi[key].strip() and en[key].strip()


def test_keys_panel_module_no_longer_carries_its_own_strings():
    text = (SRC / "ui" / "keys_panel.py").read_text(encoding="utf-8")
    assert "STRINGS[" not in text and "_EN: dict" not in text and "_HI: dict" not in text
