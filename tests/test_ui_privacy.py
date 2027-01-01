"""'Where is my data going?' panel (row 2387, W4). Reads W2's egress record; fakes only where noted."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from jarvis import egress, i18n  # noqa: E402
from jarvis.ui import privacy_panel  # noqa: E402
from jarvis.ui.privacy_panel import PrivacyPanel, describe  # noqa: E402
from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401

LOCAL = {"local_only": True, "total_calls": 3,
         "by_kind": {"llm": {"calls": 3}},
         "by_host": {"127.0.0.1": {"calls": 2, "sent": 5, "received": 5, "failed": 0, "kinds": ["llm"]},
                     "stdio:files": {"calls": 1, "sent": 0, "received": 0, "failed": 0, "kinds": ["mcp"]}},
         "last": []}
REMOTE = {"local_only": False, "total_calls": 6,
          "by_kind": {},
          "by_host": {"api.example.com": {"calls": 3, "sent": 9, "received": 9, "failed": 1, "kinds": ["llm", "stt"]},
                      "www.wikipedia.org": {"calls": 1, "sent": 1, "received": 1, "failed": 0, "kinds": ["web"]},
                      "127.0.0.1": {"calls": 2, "sent": 1, "received": 1, "failed": 0, "kinds": ["llm"]}},
          "last": [{"host": "api.example.com", "purpose": "chat", "kind": "llm", "ok": True}]}


def test_describe_local():
    view = describe(LOCAL)
    assert view.status == "local" and view.hosts == [] and view.local_calls == 3


def test_describe_remote_lists_hosts_busiest_first_and_not_local_ones():
    view = describe(REMOTE)
    assert view.status == "remote"
    assert [h.host for h in view.hosts] == ["api.example.com", "www.wikipedia.org"]
    assert view.hosts[0].failed == 1 and view.hosts[0].purposes == ["chat"]


@pytest.mark.parametrize("bad", [None, "x", 3, []])
def test_describe_unreadable_is_unknown_never_a_promise(bad):
    assert describe(bad).status == "unknown"


def test_a_visible_remote_host_beats_a_wrong_local_flag():
    lying = dict(REMOTE, local_only=True)
    assert describe(lying).status == "remote"


def test_panel_says_everything_stays_when_local(qapp):
    panel = PrivacyPanel(provider=lambda: LOCAL)
    assert panel.headline.text() == "Everything stays on this Mac"
    assert panel.hosts.isHidden() and panel.hosts_title.isHidden()
    assert "Calls that stayed on this Mac: 3" in panel.scope.text()


def test_panel_lists_hosts_and_why_in_plain_words(qapp):
    panel = PrivacyPanel(provider=lambda: REMOTE)
    assert panel.headline.text() == "Some things leave this Mac"
    text = panel.hosts.text()
    assert not panel.hosts.isHidden()
    assert "api.example.com" in text and "3 times" in text and "1 did not go through" in text
    assert "asked an AI model (chat)" in text and "turned speech into text" in text
    assert "www.wikipedia.org" in text and "1 time" in text and "opened a web page" in text
    assert "127.0.0.1" not in text  # this Mac is not "somewhere data goes"
    for jargon in ("bytes", "egress", "DNS", "TLS", "kind"):
        assert jargon not in panel.headline.text() + panel.detail.text() + text


def test_panel_unknown_does_not_promise(qapp):
    panel = PrivacyPanel(provider=lambda: None)
    assert panel.headline.text() == "Not checked yet"
    assert "stays on this Mac" not in panel.headline.text() + panel.detail.text()


def test_provider_error_is_unknown(qapp):
    def boom():
        raise RuntimeError("x")

    assert PrivacyPanel(provider=boom).headline.text() == "Not checked yet"


def test_check_again_reads_the_record_again(qapp):
    box = {"v": LOCAL}
    panel = PrivacyPanel(provider=lambda: box["v"])
    assert panel.headline.text() == "Everything stays on this Mac"
    box["v"] = REMOTE
    panel.refresh_button.click()
    assert panel.headline.text() == "Some things leave this Mac"


def test_panel_is_named_for_a_screen_reader(qapp):
    panel = PrivacyPanel(provider=lambda: REMOTE)
    assert panel.accessibleName() == "Where my data is going"
    assert panel.headline.accessibleName() == "Some things leave this Mac"
    assert panel.refresh_button.accessibleName() == "Check again"


@pytest.mark.parametrize("lang", ["en", "hi_en"])
def test_panel_follows_the_language(qapp, lang):
    panel = PrivacyPanel(provider=lambda: LOCAL, language=lang)
    assert panel.headline.text() == i18n.t("privacy.local_yes", lang)
    panel.set_language("hi_en" if lang == "en" else "en")
    assert panel.headline.text() == i18n.t("privacy.local_yes", lang)  # UX 14: same in both modes


def test_adapter_reads_the_real_egress_record(qapp):
    egress.reset()
    try:
        assert PrivacyPanel().headline.text() == "Everything stays on this Mac"
        egress.record_egress("llm", "https://api.example.com/v1/chat", sent=1, received=1, purpose="chat")
        panel = PrivacyPanel()
        assert panel.headline.text() == "Some things leave this Mac"
        assert "api.example.com" in panel.hosts.text()
    finally:
        egress.reset()


def test_settings_page_has_the_panel_and_help_menu_jumps_to_it(qapp, win):
    win.show_panel("settings")
    assert isinstance(win.privacy_panel, PrivacyPanel)
    win.show_privacy()
    assert win._current_key() == "settings"
