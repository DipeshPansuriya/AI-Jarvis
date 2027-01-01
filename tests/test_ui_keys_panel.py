"""Settings 'Keys' panel (row 2397, lane K1): status table, Set/Replace/Remove/Test, value never shown again.

Fake Keychain + temp .env + injected tester; nothing real is read or written and no network.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QAbstractItemView, QLabel, QLineEdit, QPushButton, QTableWidget  # noqa: E402

from jarvis import i18n, secrets  # noqa: E402
from jarvis.ui.keys_panel import KeysPanel  # noqa: E402
from fakes import FakeKeychain  # noqa: E402
from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401

VALUE = "zz-panel-fake-value-0123456789"
TOKEN = "123456789:AAH-abcdefghijklmnopqrstuvwxyz0123"


@pytest.fixture()
def panel(qapp, tmp_path):
    kc = FakeKeychain()
    calls = []

    def tester(name, raw):
        calls.append(name)
        return True, "fake connection ok"

    p = KeysPanel(raw_provider=lambda: {}, language="en", backend=kc, env_file=tmp_path / ".env",
                  environ={}, online_tester=tester, confirm=lambda text: True, run_async=False)
    p.kc, p.calls = kc, calls
    pump(qapp)
    return p


def row_of(panel, name):
    table = panel.table
    for r in range(table.rowCount()):
        if table.item(r, 0).text() == name:
            return r
    raise AssertionError(name)


def select(panel, name):
    panel.table.selectRow(row_of(panel, name))


def every_text(widget):
    texts = []
    for label in widget.findChildren(QLabel):
        texts.append(label.text())
    for button in widget.findChildren(QPushButton):
        texts += [button.text(), button.toolTip(), button.accessibleName()]
    for entry in widget.findChildren(QLineEdit):
        texts += [entry.text(), entry.placeholderText(), entry.accessibleName()]
    table = widget.findChild(QTableWidget)
    for r in range(table.rowCount()):
        for c in range(table.columnCount()):
            item = table.item(r, c)
            texts.append(item.text() if item else "")
            texts.append(item.toolTip() if item else "")
    return " | ".join(texts)


def test_table_lists_known_secrets_with_status_and_source(panel):
    panel.kc.add("AI-OS", "FAL_KEY", VALUE)
    panel.refresh()
    names = [panel.table.item(r, 0).text() for r in range(panel.table.rowCount())]
    assert {"SARVAM_API_KEY", "FAL_KEY", "JARVIS_EMAIL_PASSWORD", "TELEGRAM_BOT_TOKEN"} <= set(names)
    r = row_of(panel, "FAL_KEY")
    assert panel.table.item(r, 2).text() == "Set" and panel.table.item(r, 3).text() == "Keychain"
    r = row_of(panel, "TELEGRAM_BOT_TOKEN")
    assert panel.table.item(r, 2).text() == "Not set"  # words, not colour alone
    assert VALUE not in every_text(panel)


def test_set_stores_clears_the_field_and_never_shows_the_value(panel):
    select(panel, "FAL_KEY")
    assert panel.entry.echoMode() == QLineEdit.EchoMode.Password
    panel.entry.setText(VALUE)
    panel.set_button.click()
    assert panel.kc.items[("AI-OS", "FAL_KEY")] == VALUE
    assert panel.entry.text() == ""
    texts = every_text(panel)
    assert VALUE not in texts and VALUE[:6] not in texts and "Saved FAL_KEY" in texts
    assert panel.table.item(row_of(panel, "FAL_KEY"), 2).text() == "Set"


def test_button_says_replace_when_a_key_exists(panel):
    select(panel, "FAL_KEY")
    assert panel.set_button.text() == "Set key" and not panel.remove_button.isEnabled()
    panel.kc.add("AI-OS", "FAL_KEY", VALUE)
    panel.refresh()
    select(panel, "FAL_KEY")
    assert panel.set_button.text() == "Replace key" and panel.remove_button.isEnabled()


def test_set_without_selection_or_value_says_why_and_stores_nothing(panel):
    panel.entry.setText(VALUE)
    panel.set_button.click()
    assert "Pick a key" in panel.message.text() and panel.kc.items == {}
    select(panel, "FAL_KEY")
    panel.entry.setText("")
    panel.set_button.click()
    assert "Type the key first" in panel.message.text() and panel.kc.items == {}
    assert VALUE not in every_text(panel)


def test_odd_shape_is_saved_with_a_plain_warning(panel):
    select(panel, "TELEGRAM_BOT_TOKEN")
    panel.entry.setText("wrong-looking-value-zz")
    panel.set_button.click()
    assert ("AI-OS", "TELEGRAM_BOT_TOKEN") in panel.kc.items
    assert "does not look like" in panel.message.text() and "wrong-looking-value-zz" not in every_text(panel)


def test_keychain_failure_is_shown_without_the_value(panel):
    from jarvis import keychain

    class Broken(FakeKeychain):
        def add(self, service, account, password):
            raise keychain.KeychainError(f"locked {password}")

    panel._backend = Broken()
    select(panel, "FAL_KEY")
    panel.entry.setText(VALUE)
    panel.set_button.click()
    assert "Could not save FAL_KEY" in panel.message.text() and VALUE not in every_text(panel)
    assert panel.entry.text() == ""  # cleared even on failure: never left sitting in the field


def test_remove_asks_first_and_reports_what_is_left(panel, tmp_path):
    panel.kc.add("AI-OS", "FAL_KEY", VALUE)
    panel.refresh()
    select(panel, "FAL_KEY")
    asked = []
    panel._confirm = lambda text: asked.append(text) or False
    panel.remove_button.click()
    assert asked and "FAL_KEY" in asked[0] and ("AI-OS", "FAL_KEY") in panel.kc.items
    panel._confirm = lambda text: True
    panel.remove_button.click()
    assert ("AI-OS", "FAL_KEY") not in panel.kc.items
    assert "Removed FAL_KEY" in panel.message.text()
    assert panel.table.item(row_of(panel, "FAL_KEY"), 2).text() == "Not set"


def test_remove_says_when_the_environment_still_has_it(panel):
    panel._environ["FAL_KEY"] = "exported-value-1234"
    panel.kc.add("AI-OS", "FAL_KEY", VALUE)
    panel.refresh()
    select(panel, "FAL_KEY")
    panel.remove_button.click()
    assert "still set in the environment" in panel.message.text()
    assert "exported-value-1234" not in every_text(panel)


def test_test_button_is_off_until_online_is_allowed(panel):
    panel.kc.add("AI-OS", "TELEGRAM_BOT_TOKEN", TOKEN)
    panel.refresh()
    select(panel, "TELEGRAM_BOT_TOKEN")
    assert panel.allow_online.isChecked() is False and not panel.test_button.isEnabled()
    panel.test_button.click()  # disabled: no effect
    assert panel.calls == []
    panel.allow_online.setChecked(True)
    assert panel.test_button.isEnabled()
    panel.test_button.click()
    assert panel.calls == ["TELEGRAM_BOT_TOKEN"]
    assert "fake connection ok" in panel.message.text() and TOKEN not in every_text(panel)


def test_test_button_needs_a_set_key(panel):
    panel.allow_online.setChecked(True)
    select(panel, "TELEGRAM_BOT_TOKEN")
    assert not panel.test_button.isEnabled()


def test_failed_test_message_is_scrubbed(panel):
    panel.kc.add("AI-OS", "TELEGRAM_BOT_TOKEN", TOKEN)
    panel._online_tester = lambda name, raw: (False, f"HTTP 401 for {TOKEN}")
    panel.refresh()
    select(panel, "TELEGRAM_BOT_TOKEN")
    panel.allow_online.setChecked(True)
    panel.test_button.click()
    assert "failed" in panel.message.text() and TOKEN not in every_text(panel)


def test_accessible_names_and_tab_order(panel):
    for widget in (panel.table, panel.entry, panel.set_button, panel.remove_button, panel.test_button, panel.allow_online):
        assert widget.accessibleName().strip(), widget
        assert widget.focusPolicy() != 0
    assert panel.table.selectionBehavior() == QAbstractItemView.SelectionBehavior.SelectRows
    assert panel.accessibleName()


def test_hindi_english_strings_exist_for_every_key():
    en = {k: v for k, v in i18n.STRINGS["en"].items() if k.startswith("keys.")}
    hi = {k: v for k, v in i18n.STRINGS["hi_en"].items() if k.startswith("keys.")}
    assert en and set(en) == set(hi)
    assert all("(" in v for k, v in hi.items() if k != "keys.test_ok")  # Hindi first, English in brackets


def test_switching_language_relabels_but_keeps_state(panel):
    panel.kc.add("AI-OS", "FAL_KEY", VALUE)
    panel.refresh()
    select(panel, "FAL_KEY")
    panel.set_language("hi_en")
    assert panel.set_button.text() == "Replace key"  # UX 14
    assert panel.table.item(row_of(panel, "FAL_KEY"), 2).text() == "Set"
    assert VALUE not in every_text(panel)


def test_the_settings_page_has_the_keys_panel(win):
    assert isinstance(win.keys_panel, KeysPanel)
    assert win.keys_panel.table.rowCount() >= 4
