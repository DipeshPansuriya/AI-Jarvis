"""Row 2396 lane X3 (review row 26): the privacy panel logs read errors and says plainly it could not load."""

import logging
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from jarvis import egress, i18n  # noqa: E402
from jarvis.ui import privacy_panel  # noqa: E402
from jarvis.ui.privacy_panel import PrivacyPanel, describe, load_summary  # noqa: E402
from test_desktop_qt import qapp  # noqa: E402,F401

LOCAL = {"local_only": True, "by_host": {"127.0.0.1": {"calls": 2, "kinds": ["llm"]}}, "last": []}


def boom():
    raise RuntimeError("secret-looking-detail-ok")


@pytest.mark.parametrize("lang", ["en", "hi_en"])
def test_provider_error_says_could_not_load_and_logs(qapp, caplog, lang):
    with caplog.at_level(logging.DEBUG, logger="jarvis.ui.privacy_panel"):
        panel = PrivacyPanel(provider=boom, language=lang)
    assert panel.headline.text() == i18n.t("privacy.unknown", lang)  # still never a promise
    assert i18n.t("privacy.load_failed", lang) in panel.detail.text()
    assert panel.view.error is True
    assert any("RuntimeError" in r.getMessage() for r in caplog.records)
    assert i18n.t("privacy.load_failed", "en") != i18n.t("privacy.unknown_detail", "en")


def test_the_adapter_error_reaches_the_panel_but_load_summary_never_raises(qapp, monkeypatch, caplog):
    def bad_summary(last=200):
        raise OSError("record unreadable")

    monkeypatch.setattr(egress, "summary", bad_summary)
    with caplog.at_level(logging.DEBUG, logger="jarvis.ui.privacy_panel"):
        assert load_summary() is None  # old contract: never raises
        panel = PrivacyPanel()
    assert i18n.t("privacy.load_failed", "en") in panel.detail.text()
    assert any("OSError" in r.getMessage() for r in caplog.records)


def test_recording_off_is_unknown_without_a_load_error(qapp):
    panel = PrivacyPanel(provider=lambda: None)
    assert panel.view.error is False
    assert i18n.t("privacy.load_failed", "en") not in panel.detail.text()


def test_the_load_error_goes_away_after_a_good_read(qapp):
    box = {"v": None}

    def provider():
        if box["v"] is None:
            raise RuntimeError("x")
        return box["v"]

    panel = PrivacyPanel(provider=provider)
    assert panel.view.error
    box["v"] = LOCAL
    panel.refresh_button.click()
    assert not panel.view.error and panel.headline.text() == "Everything stays on this Mac"
    assert i18n.t("privacy.load_failed", "en") not in panel.detail.text()


def test_the_local_host_fallback_logs_and_stays_safe(monkeypatch, caplog):
    def bad(host):
        raise RuntimeError("no egress")

    monkeypatch.setattr(egress, "is_local_host", bad)
    with caplog.at_level(logging.DEBUG, logger="jarvis.ui.privacy_panel"):
        assert privacy_panel._is_local("127.0.0.1") is True
        assert privacy_panel._is_local("api.example.com") is False  # unknown host counts as leaving
    assert any("RuntimeError" in r.getMessage() for r in caplog.records)


def test_bad_numbers_in_the_record_do_not_hide_the_whole_screen(qapp):
    summary = {"local_only": False, "by_host": {
        "api.example.com": {"calls": "many", "failed": None, "kinds": ["llm"]},
        "www.example.org": {"calls": 2, "failed": "x", "kinds": "web"},
    }, "last": []}
    view = describe(summary)
    assert [r.host for r in view.hosts] == ["www.example.org", "api.example.com"] and view.status == "remote"
    panel = PrivacyPanel(provider=lambda: summary)
    assert panel.view.error is False and "api.example.com" in panel.hosts.text()


def test_remote_flag_with_no_listed_place_does_not_say_none_were_contacted(qapp):
    panel = PrivacyPanel(provider=lambda: {"local_only": False, "by_host": {}, "last": []})
    assert panel.headline.text() == "Some things leave this Mac"
    assert panel.hosts.text() != i18n.t("privacy.none", "en")


def test_every_new_privacy_key_exists_in_both_languages():
    en, hi = i18n.STRINGS["en"], i18n.STRINGS["hi_en"]
    for key in ("privacy.load_failed", "privacy.hosts_missing"):
        assert en[key].strip() and hi[key].strip() and en[key] != hi[key]
