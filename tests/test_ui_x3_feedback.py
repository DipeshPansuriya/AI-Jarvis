"""Row 2396 lane X3 (review row 24): the thumbs show a state only after the store saved it; names are clean."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from jarvis import i18n  # noqa: E402
from jarvis.feedback import FeedbackStore  # noqa: E402
from jarvis.ui.feedback_bar import FeedbackBar, FeedbackBinding  # noqa: E402
from test_desktop_qt import qapp  # noqa: E402,F401

FAILED = i18n.t("feedback.failed", "en")


class Flaky:
    """A store that works until `broken` is set; then every call raises."""

    def __init__(self, tmp_path):
        self.real = FeedbackStore(tmp_path / "fb.sqlite3")
        self.broken = False

    def __getattr__(self, name):
        real = object.__getattribute__(self, "real")
        target = getattr(real, name)

        def call(*a, **k):
            if object.__getattribute__(self, "broken"):
                raise OSError("disk full")
            return target(*a, **k)

        return call


def make(qapp, tmp_path, lang="en"):
    store = Flaky(tmp_path)
    bar = FeedbackBar(language=lang)
    bar.binding = FeedbackBinding(bar, lambda: store, prompt="q", reply="a", conversation_id=1, message_id=1)
    return bar, store


def test_failed_first_rating_shows_nothing_rated_and_a_calm_message(qapp, tmp_path):
    bar, store = make(qapp, tmp_path)
    store.broken = True
    bar.up.click()
    assert bar.rating is None and not bar.up.isChecked() and not bar.up.text().startswith("✓")
    assert bar.more.isHidden()
    assert bar.status.text() == FAILED


def test_failed_change_keeps_the_previous_rating(qapp, tmp_path):
    bar, store = make(qapp, tmp_path)
    bar.up.click()
    assert bar.rating == "up" and bar.up.text().startswith("✓ ")
    store.broken = True
    bar.down.click()
    assert bar.rating == "up" and bar.up.isChecked() and not bar.down.isChecked()
    assert bar.up.text().startswith("✓ ") and not bar.down.text().startswith("✓")
    assert bar.status.text() == FAILED


def test_failed_take_back_keeps_the_rating(qapp, tmp_path):
    bar, store = make(qapp, tmp_path)
    bar.up.click()
    store.broken = True
    bar.up.click()
    assert bar.rating == "up" and bar.up.isChecked() and not bar.more.isHidden()
    assert bar.status.text() == FAILED


def test_failed_check_toggle_keeps_the_previous_state(qapp, tmp_path):
    bar, store = make(qapp, tmp_path)
    bar.down.click()
    store.broken = True
    bar.check.click()
    assert not bar.check.isChecked() and bar.expected.isHidden()
    assert bar.status.text() == FAILED
    store.broken = False
    bar.check.click()
    assert bar.check.isChecked() and not bar.expected.isHidden()
    assert bar.status.text() == i18n.t("feedback.added", "en")
    store.broken = True
    bar.check.click()
    assert bar.check.isChecked()  # still on: the removal did not save


def test_working_store_shows_each_state_after_saving(qapp, tmp_path):
    bar, store = make(qapp, tmp_path)
    bar.down.click()
    assert bar.rating == "down" and store.list()[0].rating == "down"
    bar.up.click()
    assert bar.rating == "up" and store.list()[0].rating == "up"
    bar.up.click()
    assert bar.rating is None and store.count() == 0 and bar.more.isHidden()


def test_a_bar_without_a_binding_still_toggles_itself(qapp):
    bar = FeedbackBar(language="en")
    got = []
    bar.rated.connect(got.append)
    bar.up.click()
    assert bar.rating == "up" and got == ["up"]
    bar.check.click()
    assert bar.check.isChecked()


@pytest.mark.parametrize("lang", ["en", "hi_en"])
def test_the_tick_glyph_is_never_in_an_accessible_name(qapp, tmp_path, lang):
    bar, store = make(qapp, tmp_path, lang)
    for step in (None, "up", "down"):
        if step:
            getattr(bar, step).click()
            bar.check.click()
        for button in (bar.up, bar.down, bar.check):
            assert "✓" not in button.accessibleName() + button.accessibleDescription()
        assert bar.up.accessibleName() == i18n.t("feedback.up.name", lang)
        assert bar.check.accessibleName() == i18n.t("feedback.add_check", lang)


def test_checked_state_is_announced_once_by_qt_not_twice(qapp, monkeypatch):
    """Qt itself announces a checkable button's state change; the bar must add no event of its own."""
    from PySide6.QtGui import QAccessible

    sent = []
    monkeypatch.setattr(QAccessible, "updateAccessibility", staticmethod(lambda event: sent.append(event)))
    bar = FeedbackBar(language="en")
    bar.up.click()
    bar.check.click()
    bar.check.click()
    assert sent == [] and not hasattr(FeedbackBar, "_announce")
