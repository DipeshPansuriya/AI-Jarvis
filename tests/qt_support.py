"""Shared Qt test helpers (offscreen runs)."""

from __future__ import annotations


def corner_lightness(widget) -> float:
    """Mean 0..255 brightness of a few backdrop samples along the page edge.

    HUD pages paint their canvas at the page edge, so this distinguishes a
    light paint from a dark one without depending on the page's content. The
    samples sit in the 4 px left margin (every HUD page lays its cards out
    inside it) rather than inside the top-left corner: the brand that greets
    there is text, and a backdrop probe must not average glyph pixels in.
    """
    image = widget.grab().toImage()
    assert not image.isNull() and image.width() > 8 and image.height() > 8
    total = 0.0
    for x, y in ((2, 2), (2, image.height() // 2 + 3), (2, image.height() - 4)):
        colour = image.pixelColor(
            min(x, image.width() - 1), min(y, image.height() - 1)
        )
        total += (colour.red() + colour.green() + colour.blue()) / 3.0
    return total / 3.0


def dispose_window(app, window) -> None:
    """Close AND free a top-level window.

    `close()` alone leaves the widget tree alive. Every test then adds ~200
    live widgets to the app-wide stylesheet, so a later theme switch re-polishes
    all of them and one test takes over a minute (the 'stall'). Freeing the
    window keeps the cost flat. Safe to call twice.

    Also run the window's own teardown first and flush DeferredDelete on the
    GUI thread: a closed-but-not-deleted DesktopWindow survives on a reference
    cycle, and Python's GC can then finalize the C++ widget from a background
    thread. Qt is not thread-safe, and the next app.setStyleSheet() walking a
    widget tree destroyed that way segfaults.
    """
    from PySide6.QtCore import QEvent

    shutdown = getattr(window, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown()  # idempotent: stops the pipeline poller, timers, workers
        except Exception:  # noqa: BLE001 - teardown must never raise in a test
            pass
    # Stop every worker thread BEFORE the window is freed: a QThread destroyed
    # while it runs aborts the process (that is what filled DiagnosticReports).
    for worker in list(getattr(window, "_threads", ())):
        try:
            worker.quit()
            worker.wait(5000)
        except RuntimeError:  # already deleted
            pass
    app.processEvents()
    try:
        window.close()
    except RuntimeError:  # already deleted
        return
    window.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
