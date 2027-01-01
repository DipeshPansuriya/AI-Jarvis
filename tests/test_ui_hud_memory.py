"""The HUD memory console page (row 2494, F-03).

Headless (offscreen) checks for ``ui.hud_memory``:

* stats render from a temp SQLite store (memory_fts + facts + messages);
* the store path comes from the window's config (all three shapes the desktop
  window / hosts expose) before the home default, and a chunks-only store
  still renders nodes / edges / chunks instead of dashes;
* the page reads once when built (no show event needed), retries once on the
  first show when there was nothing to open, and never re-reads on a repaint;
* a read that fails halfway paints its reason instead of a blank console;
* the painted graph puts every node on screen (rendered to a QImage) and caps
  itself at 200 nodes without hiding a node family;
* clicking a node selects it (details: label, kind, weight, capped neighbours),
  empty space clears, hover carries a pointing cursor, and the arrow keys plus
  Enter give the graph a keyboard path (row 2512);
* the ask box returns labelled rows through ``memory_graph.ask``;
* a missing database is a plain hint that creates nothing, and an empty store
  is a blank graph, not a crash;
* the page follows hi_en and switches live;
* the connection is read-only, the file is untouched, and no socket is used;
* no colour literal and no unnamed control.

Every fixture lives under ``tmp_path`` with HOME pointed there, so no test
reads or writes the developer's ``~/.jarvis``.
"""

import hashlib
import json
import math
import os
import re
import socket
import sqlite3
import statistics

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_NO_QSETTINGS", "1")

import pytest

pytest.importorskip("PySide6")

from pathlib import Path  # noqa: E402

import home_guard  # noqa: E402
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QWidget  # noqa: E402

from jarvis import i18n, memory_graph  # noqa: E402
from jarvis.ui import a11y, design, hud, hud_memory  # noqa: E402
from qt_support import corner_lightness  # noqa: E402
from test_desktop_qt import qapp, pump  # noqa: E402,F401

HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")

CHUNKS = [
    ("Kubernetes cluster runs on the homelab server", "MEMORY.md"),
    ("Kubernetes backups run nightly to the NAS", "MEMORY.md"),
    ("The router lives in the study cupboard", "USER.md"),
    ("Kotlin coroutines power the Android client", "NOTES.md"),
]

# (text, subject, predicate, object, confidence, created_at)
FACTS = [
    ("Arjun leads the HUD project", "Arjun", "leads", "HUD project", 0.9, "2026-12-18T10:00:00"),
    ("Arjun works at Nous Research", "Arjun", "works at", "Nous Research", 0.8,
     "2026-12-19T09:30:00"),
]

CONVERSATIONS = [(1, "Memory graph design", "2026-12-19T08:00:00", "2026-12-19T09:45:00")]

MESSAGES = [
    (1, 1, "user", "build the memory graph console", "2026-12-19T08:01:00"),
    (2, 1, "assistant", "the graph reads memory_fts read-only", "2026-12-19T08:02:00"),
]


def make_db(
    path: Path,
    *,
    with_memory: bool = True,
    with_facts: bool = True,
    with_sessions: bool = True,
    chunk_count: int | None = None,
    fact_count: int | None = None,
    message_count: int | None = None,
) -> Path:
    """A small store shaped like the real one (see tests/test_memory_graph.py)."""
    conn = sqlite3.connect(str(path))
    try:
        if with_memory:
            conn.execute(
                "CREATE VIRTUAL TABLE memory_fts USING fts5("
                "content, source UNINDEXED, meta UNINDEXED)"
            )
            chunks = (
                CHUNKS
                if chunk_count is None
                else [
                    (f"Chunk {i} covers topic{i % 5} of the homelab build", "MEMORY.md")
                    for i in range(1, chunk_count + 1)
                ]
            )
            for content, source in chunks:
                conn.execute(
                    "INSERT INTO memory_fts(content, source, meta) VALUES (?, ?, ?)",
                    (content, source, json.dumps({"source": source})),
                )
        if with_facts:
            conn.execute(
                "CREATE TABLE facts (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL,"
                " created_at TEXT NOT NULL, confidence REAL NOT NULL DEFAULT 0.8,"
                " subject TEXT NOT NULL DEFAULT '', predicate TEXT NOT NULL DEFAULT '',"
                " object TEXT NOT NULL DEFAULT '')"
            )
            if fact_count is None:
                for text, subject, predicate, obj, confidence, created_at in FACTS:
                    conn.execute(
                        "INSERT INTO facts(text, created_at, confidence, subject, predicate, object)"
                        " VALUES (?, ?, ?, ?, ?, ?)",
                        (text, created_at, confidence, subject, predicate, obj),
                    )
            else:
                for i in range(1, fact_count + 1):
                    conn.execute(
                        "INSERT INTO facts(text, created_at, confidence, subject, predicate, object)"
                        " VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            f"Fact {i} about the build",
                            f"2026-12-01T00:{i % 60:02d}:00",
                            0.5,
                            f"Entity {i}",
                            f"relation{i % 3}",
                            f"Object {i}",
                        ),
                    )
        if with_sessions:
            conn.execute(
                "CREATE TABLE conversations (id INTEGER PRIMARY KEY AUTOINCREMENT,"
                " title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT,"
                " conversation_id INTEGER NOT NULL, role TEXT NOT NULL,"
                " text TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            if message_count is None:
                for conversation in CONVERSATIONS:
                    conn.execute(
                        "INSERT INTO conversations(id, title, created_at, updated_at)"
                        " VALUES (?, ?, ?, ?)",
                        conversation,
                    )
                for message in MESSAGES:
                    conn.execute(
                        "INSERT INTO messages(id, conversation_id, role, text, created_at)"
                        " VALUES (?, ?, ?, ?, ?)",
                        message,
                    )
            else:
                conn.execute(
                    "INSERT INTO conversations(id, title, created_at, updated_at)"
                    " VALUES (1, ?, ?, ?)",
                    ("Long session", "2026-12-19T08:00:00", "2026-12-19T09:45:00"),
                )
                for i in range(1, message_count + 1):
                    conn.execute(
                        "INSERT INTO messages(conversation_id, role, text, created_at)"
                        " VALUES (1, 'user', ?, ?)",
                        (f"Message {i} about the homelab build", f"2026-12-19T08:{i % 60:02d}:00"),
                    )
        conn.commit()
    finally:
        conn.close()
    return path


@pytest.fixture()
def db(tmp_path, monkeypatch) -> Path:
    """A fixture database with a temp HOME, so no real jarvis data is read."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    return make_db(tmp_path / "memory.db")


def make_page(db_path=None, language=None):
    page = hud_memory.build_console(QWidget(), db_path=db_path, language=language)
    page.resize(1100, 720)
    return page


@pytest.fixture(autouse=True)
def _drain_deferred_deletes(qapp):
    """Let each test's ``deleteLater`` pages die before the next test runs.

    Without this, a run that also loads ``tests/test_ui_theme_design.py``
    accumulates pending top-level widgets and its ``app.allWidgets()``
    repolish can walk a half-deleted one (segfault). Draining at teardown,
    after the test frame (and its local page references) is gone, keeps the
    session clean; it is the same drain ``tests/qt_support.py`` uses.
    """
    yield
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def expected_graph(path: Path) -> memory_graph.MemoryGraph:
    conn = memory_graph.open_readonly(path)
    try:
        return memory_graph.build_graph(conn)
    finally:
        conn.close()


def node_with_neighbours(view) -> memory_graph.GraphNode:
    for node in view.nodes():
        if any(edge.src == node.id or edge.dst == node.id for edge in view.edges()):
            return node
    raise AssertionError("fixture graph has no edge to select")


def neighbours_in(
    graph: memory_graph.MemoryGraph, node_id: str, cap: int = 12
) -> list[tuple[str, str]]:
    """An independent neighbour walk, used to check the page's rows."""
    nodes = {node.id: node for node in graph.nodes}
    rows: list[tuple[str, str]] = []
    for edge in graph.edges:
        if edge.src == node_id:
            other = edge.dst
        elif edge.dst == node_id:
            other = edge.src
        else:
            continue
        if other not in nodes:
            continue
        row = (edge.kind, nodes[other].label)
        if row not in rows:
            rows.append(row)
        if len(rows) == cap:
            break
    return rows


def click_node(view, node_id: str) -> None:
    centre = view.node_centres()[node_id]
    QTest.mouseClick(
        view,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        QPoint(round(centre.x()), round(centre.y())),
    )


def empty_point(view) -> QPoint:
    """A point in the view at least 40 px from every painted node centre."""
    centres = list(view.node_centres().values())
    for x in range(12, view.width() - 12, 16):
        for y in range(12, view.height() - 12, 16):
            if all(math.hypot(x - centre.x(), y - centre.y()) > 40.0 for centre in centres):
                return QPoint(x, y)
    raise AssertionError("no empty point in the graph view")


# -- stats -------------------------------------------------------------------


def test_stats_render_from_the_store(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    assert page.state() == "ok"
    graph = expected_graph(db)
    cells = {key: stat.value_text() for key, stat in page.stat_cells.items()}
    assert cells["nodes"] == f"{len(graph.nodes):,}"
    assert cells["edges"] == f"{len(graph.edges):,}"
    assert cells["chunks"] == "4"
    assert cells["facts"] == "2"
    assert cells["conversations"] == "1"
    assert cells["last_updated"] == "2026-12-19 09:45"
    assert cells["recall_median"].endswith(" ms") and cells["recall_median"] != hud.DASH
    assert cells["recall_p95"].endswith(" ms") and cells["recall_p95"] != hud.DASH
    assert float(cells["recall_p95"].split()[0]) >= float(cells["recall_median"].split()[0])
    assert page.updated.text() == i18n.t("hud.memory.updated", "en")
    page.refresh_button.click()
    pump(qapp)
    assert page.state() == "ok" and page.connection() is not None
    page.hide()
    page.deleteLater()


def test_recall_samples_are_four_fixed_queries_with_timings(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    samples = page.recall_samples()
    assert len(samples) == 4
    assert tuple(query for query, _ in samples) == hud_memory.RECALL_QUERIES
    assert all(value is not None and value >= 0.0 for _, value in samples)
    medians = [value for _, value in samples]
    shown = page.stat_cells["recall_median"].value_text()
    assert shown.endswith(" ms") and shown != hud.DASH
    # A warm FTS5 probe is well under a millisecond: the cell must keep enough
    # digits to prove it measured something (0.0 ms read as "nothing ran").
    assert float(shown.split()[0]) == pytest.approx(statistics.median(medians), abs=1e-3)
    for row, (query, value) in zip(page.recall_rows, samples):
        assert row.text() == i18n.t("hud.memory.recall.row", "en").format(
            query=query, ms=hud_memory._ms_text(value)
        )
        assert float(row.text().split()[-2]) == pytest.approx(value, abs=1e-3)
    page.hide()
    page.deleteLater()


# -- store path, first read, chunks-only stores ------------------------------


class _MemoryCfg:
    """The slice of ``JarvisConfig`` the console reads (``memory_cfg``)."""

    def __init__(self, db_path):
        self.db_path = db_path

    def memory_cfg(self):
        return {"enabled": True, "dir": "~/.jarvis/memory", "db_path": str(self.db_path)}


class _CfgAttrWindow:
    """``window.cfg.memory_cfg()`` - the shape the HUD page documents."""

    language = "en"

    def __init__(self, db_path):
        self.cfg = _MemoryCfg(db_path)


class _CfgFactoryWindow:
    """``window.cfg()`` - a host that hands the config out through a call."""

    language = "en"

    def __init__(self, db_path):
        self._cfg = _MemoryCfg(db_path)

    def cfg(self):
        return self._cfg


class _DataCfgWindow:
    """``window.data.cfg()`` - the real desktop window's shape."""

    language = "en"

    def __init__(self, db_path):
        cfg = _MemoryCfg(db_path)

        class _Data:
            def cfg(self):
                return cfg

        self.data = _Data()

    def cfg(self):  # misbehaving host hook: the page must skip it and try data.cfg()
        raise AssertionError("window.cfg is not the config here")


@pytest.mark.parametrize("window_cls", [_CfgAttrWindow, _CfgFactoryWindow, _DataCfgWindow])
def test_the_store_path_comes_from_the_window_config(qapp, db, window_cls):
    """Settings can move memory.db_path; the console must read that same file."""
    page = hud_memory.build_console(window_cls(db))
    page.resize(1100, 720)
    assert page.db_path == db
    assert page.state() == "ok" and page.connection() is not None
    assert page.stat_cells["chunks"].value_text() == "4"
    assert page.stat_cells["nodes"].value_text() != hud.DASH
    assert page.graph_view.node_count() == len(expected_graph(db).nodes)
    page.deleteLater()


def test_an_explicit_path_beats_the_config(qapp, tmp_path, monkeypatch, db):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    other = make_db(
        tmp_path / "other.db", with_facts=False, with_sessions=False, chunk_count=9
    )
    page = hud_memory.build_console(_CfgAttrWindow(db), db_path=other)
    assert page.db_path == other
    assert page.state() == "ok"
    assert page.stat_cells["chunks"].value_text() == "9"
    page.deleteLater()


def test_a_relative_config_path_is_expanded_against_home(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert hud_memory.resolve_db_path(_CfgAttrWindow("~/store/memory.db")) == (
        tmp_path / "store" / "memory.db"
    )
    assert hud_memory.resolve_db_path(_CfgAttrWindow("~/store/memory.db"), "given.db") == Path(
        "given.db"
    ).expanduser()
    assert hud_memory.resolve_db_path(QWidget()) == tmp_path / ".jarvis" / "memory.db"


def test_a_config_without_a_usable_path_falls_back_to_the_home_default(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))

    class _Broken:
        def memory_cfg(self):
            raise RuntimeError("config file is not readable")

    class _Blank:
        def memory_cfg(self):
            return {"enabled": True, "db_path": "   "}

    for window in (type("W", (), {"cfg": _Broken()})(), type("W", (), {"cfg": _Blank()})()):
        assert hud_memory.resolve_db_path(window) == tmp_path / ".jarvis" / "memory.db"


def test_a_missing_configured_store_is_one_hint_with_that_path(
    qapp, tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    missing = tmp_path / "elsewhere" / "memory.db"
    page = hud_memory.build_console(_CfgAttrWindow(missing))
    page.resize(1100, 720)
    page.show()
    pump(qapp)
    assert page.db_path == missing
    assert page.state() == "missing"
    assert not missing.exists() and not missing.parent.exists()
    assert page.hint.isVisible() and str(missing) in page.hint.text()
    assert page.graph_view.message_text() == page.hint.text()
    assert page.stats_empty.isVisibleTo(page)
    assert all(stat.value_text() == "" for stat in page.stat_cells.values())
    assert page.updated.text() == i18n.t("hud.memory.status_missing", "en")
    page.hide()
    page.deleteLater()


def test_chunks_only_store_renders_real_stats_not_dashes(qapp, tmp_path, monkeypatch):
    """The shipped install is memory_fts only: no facts, no conversations."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    path = make_db(tmp_path / "chunks.db", with_facts=False, with_sessions=False)
    page = hud_memory.build_console(QWidget(), db_path=path)
    page.resize(1100, 720)
    page.show()
    pump(qapp)
    graph = expected_graph(path)
    cells = {key: stat.value_text() for key, stat in page.stat_cells.items()}
    assert page.state() == "ok"
    assert cells["nodes"] == f"{len(graph.nodes):,}" and cells["nodes"] != hud.DASH
    assert cells["edges"] == f"{len(graph.edges):,}" and cells["edges"] != hud.DASH
    assert cells["chunks"] == "4" and cells["chunks"] != hud.DASH
    assert cells["facts"] == "0" and cells["conversations"] == "0"
    assert cells["last_updated"] == hud.DASH  # chunks carry no timestamp
    assert cells["recall_median"].endswith(" ms") and cells["recall_median"] != hud.DASH
    assert page.graph_view.node_count() == len(graph.nodes) > 0
    # Four probes ran and produced timings; none of them is a dash row.
    assert all(value is not None for _, value in page.recall_samples())
    assert all("no sample" not in row.text() for row in page.recall_rows)
    # The ask box answers from the same chunks-only store.
    page.ask_input.setText("kubernetes")
    page.ask_button.click()
    conn = memory_graph.open_readonly(path)
    try:
        expected = [hit.id for hit in memory_graph.ask(conn, "kubernetes", 5)]
    finally:
        conn.close()
    assert [hit.id for hit in page.last_hits()] == expected
    assert len(page.ask_rows) == 2
    page.hide()
    page.deleteLater()


def test_initial_refresh_runs_without_a_show_event(qapp, db):
    """A page built offscreen (stacked window, tests) is already populated."""
    page = hud_memory.build_console(QWidget(), db_path=db)
    graph = expected_graph(db)
    assert page.refresh_count() == 1
    assert page.state() == "ok" and page.connection() is not None
    assert page.graph_view.node_count() == len(graph.nodes)
    assert page.stat_cells["nodes"].value_text() == f"{len(graph.nodes):,}"
    assert page.stat_cells["chunks"].value_text() == "4"
    assert not page.hint.isVisible()
    page.deleteLater()


def test_showing_the_page_does_not_read_twice(qapp, db):
    page = hud_memory.build_console(QWidget(), db_path=db)
    page.resize(1100, 720)
    assert page.refresh_count() == 1
    page.show()
    pump(qapp)
    assert page.refresh_count() == 1  # the constructor read already filled it
    page.hide()
    page.show()
    pump(qapp)
    assert page.refresh_count() == 1  # a later show is a repaint, not a re-read
    page.refresh_button.click()
    pump(qapp)
    assert page.refresh_count() == 2  # only the button re-reads
    page.hide()
    page.deleteLater()


def test_first_show_retries_when_the_store_appeared_after_construction(
    qapp, tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    path = tmp_path / "late" / "memory.db"
    path.parent.mkdir()
    page = hud_memory.build_console(QWidget(), db_path=path)
    page.resize(1100, 720)
    assert page.state() == "missing" and page.refresh_count() == 1
    make_db(path)  # the indexer wrote the store after the panel was built
    page.show()
    pump(qapp)
    assert page.refresh_count() == 2
    assert page.state() == "ok"
    assert page.stat_cells["chunks"].value_text() == "4"
    page.hide()
    page.show()
    pump(qapp)
    assert page.refresh_count() == 2  # the retry happens once, not on every show
    page.hide()
    page.deleteLater()


def test_a_failed_read_renders_the_reason_never_a_blank_page(qapp, db, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("memory_fts is corrupt")

    monkeypatch.setattr(hud_memory.memory_graph, "build_graph", boom)
    page = hud_memory.build_console(QWidget(), db_path=db)
    page.resize(1100, 720)
    page.show()
    pump(qapp)
    assert page.state() == "unreadable"
    assert "memory_fts is corrupt" in page.hint.text()
    assert page.hint.isVisible()
    assert page.updated.text() == i18n.t("hud.memory.status_unreadable", "en")
    assert page.stats_empty.isVisibleTo(page)
    assert all(stat.value_text() == "" for stat in page.stat_cells.values())
    assert page.graph_view.node_count() == 0
    assert "memory_fts is corrupt" in page.graph_view.message_text()
    page.hide()
    page.deleteLater()


def test_sub_millisecond_recall_keeps_its_digits():
    """0.032 ms must not print as "0.0 ms" - that reads as "nothing measured"."""
    assert hud_memory._millis(0.032) == "0.032 ms"
    assert hud_memory._millis(0.9) == "0.900 ms"
    assert hud_memory._millis(2.5) == "2.50 ms"
    assert hud_memory._millis(12.34) == "12.3 ms"
    assert hud_memory._millis(0.0) == hud.DASH
    assert hud_memory._millis(None) == hud.DASH
    assert hud_memory._ms_text(None) == hud.DASH


# -- the real store (read-only smoke) ----------------------------------------

REAL_MEMORY_DB = home_guard.REAL_HOME / ".jarvis" / "memory.db"
# Opt-in only: a normal test run must never read the developer's real store.
REAL_STORE_ENABLED = os.environ.get("JARVIS_REAL_STORE") == "1"


@pytest.mark.real_store
@pytest.mark.skipif(
    not REAL_STORE_ENABLED or not REAL_MEMORY_DB.exists(),
    reason="developer real-store smoke is opt-in: set JARVIS_REAL_STORE=1",
)
def test_real_store_smoke_shows_details(qapp):
    """The developer's store: 14 chunks, no facts - the page must not be blank."""
    before = REAL_MEMORY_DB.stat().st_mtime_ns
    conn = memory_graph.open_readonly(REAL_MEMORY_DB)
    try:
        graph = memory_graph.build_graph(conn)
        chunks = memory_graph.count_rows(conn, "memory_fts")
    finally:
        conn.close()
    page = hud_memory.build_console(QWidget(), db_path=REAL_MEMORY_DB)
    page.resize(1100, 720)
    page.show()
    pump(qapp)
    cells = {key: stat.value_text() for key, stat in page.stat_cells.items()}
    assert page.state() == "ok"
    assert chunks > 0
    assert cells["chunks"] == f"{chunks:,}"
    # facts are graph nodes too (row 2599), so the real store can be one higher
    assert int(cells["nodes"].replace(",", "")) >= len(graph.nodes)
    assert cells["edges"] == f"{len(graph.edges):,}"
    assert cells["nodes"] != hud.DASH and cells["chunks"] != hud.DASH
    assert page.graph_view.node_count() == len(page._full_graph.nodes) > 0
    assert page.graph_view.node_count() >= len(hud_memory.cap_graph(graph).nodes)
    assert page.graph_view.edge_count() > 0
    assert any(value is not None for _, value in page.recall_samples())
    assert not page.hint.isVisible()
    assert REAL_MEMORY_DB.stat().st_mtime_ns == before  # read-only, no write
    # The ask box reads chunks-only stores: query a term the store holds.
    conn = memory_graph.open_readonly(REAL_MEMORY_DB)
    try:
        expected: list = []
        asked = ""
        for node in graph.nodes:
            for token in re.findall(r"[A-Za-z]{5,}", node.label):
                expected = memory_graph.ask(conn, token, hud_memory.ASK_K)
                if expected:
                    asked = token
                    break
            if expected:
                break
    finally:
        conn.close()
    if asked:
        assert [hit.id for hit in page.ask(asked)] == [hit.id for hit in expected]
        assert page.ask_rows
    else:  # an unreadable-in-practice store: still one translated line, no raise
        assert page.ask("memory") == []
    page.hide()
    page.deleteLater()


# -- painting ----------------------------------------------------------------


def test_graph_paints_every_node_offscreen(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    view = page.graph_view
    graph = expected_graph(db)
    image = view.grab().toImage()
    assert not image.isNull() and image.width() > 0 and image.height() > 0
    centres = view.node_centres()
    assert view.node_count() == len(graph.nodes)
    assert set(centres) == {node.id for node in graph.nodes}
    painted = {}
    for node in graph.nodes:
        centre = centres[node.id]
        pixel = image.pixelColor(round(centre.x()), round(centre.y()))
        role = hud_memory.KIND_ROLES[node.kind]
        assert pixel.rgb() == hud.hud_colour(role).rgb(), (node.id, pixel.name())
        painted[node.kind] = painted.get(node.kind, 0) + 1
    assert painted == {
        memory_graph.KIND_CHUNK: 4,
        memory_graph.KIND_FACT: 2,
        memory_graph.KIND_ENTITY: 3,
        memory_graph.KIND_SESSION: 3,
    }
    assert not page._paint_errors and not view._paint_errors
    page.hide()
    page.deleteLater()


def test_graph_node_cap_keeps_every_family(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    path = make_db(tmp_path / "big.db", chunk_count=260, fact_count=60, message_count=40)
    page = make_page(path)
    page.show()
    pump(qapp)
    view = page.graph_view
    assert page.state() == "ok"
    assert view.node_count() == hud_memory.GRAPH_NODE_CAP == 200
    assert {node.kind for node in view.nodes()} == set(hud_memory.KIND_ROLES)
    assert page.capped_label.isVisible()
    assert "200" in page.capped_label.text()
    assert not view.grab().toImage().isNull()
    assert not view._paint_errors and not page._paint_errors
    page.hide()
    page.deleteLater()


def test_hover_highlights_a_node(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    view = page.graph_view
    view.grab()  # populate centres
    centre = next(iter(view.node_centres().values()))
    assert view.hover_at(centre.x(), centre.y()) is not None
    assert view.hover_at(-50.0, -50.0) is None
    assert not view.grab().toImage().isNull()
    page.hide()
    page.deleteLater()


# -- selection, details and keyboard (row 2512) ------------------------------


def test_clicking_a_node_selects_it_and_shows_details(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    view = page.graph_view
    node = node_with_neighbours(view)
    click_node(view, node.id)
    assert view.selected_id() == node.id
    assert page.selected_id() == node.id
    assert page.selected_node() == node
    assert page.details_label.isVisible() and not page.details_label.isHidden()
    assert page.details_hint.isHidden()
    assert page.details_label.text() == node.label
    kind_text = i18n.t(f"hud.memory.kind.{node.kind}", "en")
    assert page.details_kind.text() == i18n.t("hud.memory.details.kind", "en").format(
        kind=kind_text
    )
    assert page.details_weight.text() == i18n.t("hud.memory.details.weight", "en").format(
        weight=f"{node.weight:g}"
    )
    expected = neighbours_in(page._full_graph, node.id)
    assert expected and page.details_neighbours == expected
    assert page.details_neighbours_header.text() == i18n.t(
        "hud.memory.details.neighbours", "en"
    ).format(count=len(expected))
    rows = page.details_neighbours_label.text().splitlines()
    assert len(rows) == len(expected)
    for (edge_kind, label), row in zip(expected, rows):
        assert edge_kind in row and label in row
    assert page.details_ask_button.isEnabled()
    assert page.details_clear_button.isEnabled()
    assert not view.grab().toImage().isNull()
    assert not view._paint_errors and not page._paint_errors
    page.hide()
    page.deleteLater()


def test_empty_click_and_clear_restore_the_default_panel(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    view = page.graph_view
    node = node_with_neighbours(view)
    click_node(view, node.id)
    pump(qapp)
    assert page.selected_id() == node.id
    assert page.details_label.text() == node.label

    QTest.mouseClick(
        view,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        empty_point(view),
    )
    assert view.selected_id() is None
    assert page.selected_id() is None
    assert page.selected_node() is None
    assert page.details_label.isHidden()
    assert page.details_label.text() == ""
    assert page.details_hint.isVisible()
    assert page.details_neighbours == []
    assert not page.details_clear_button.isEnabled()
    assert not page.details_ask_button.isEnabled()
    assert page.details_panel.accessibleDescription() == ""

    # The panel's Clear button is the same transition without a pointer.
    assert page.select_node(node.id)
    pump(qapp)
    assert page.details_label.text() == node.label
    page.details_clear_button.click()
    assert page.selected_id() is None
    assert page.details_hint.isVisible()
    assert page.details_label.isHidden()
    page.hide()
    page.deleteLater()


def test_refresh_clears_a_stale_selection(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    page.select_node(node_with_neighbours(page.graph_view).id)
    assert page.selected_id() is not None
    page.refresh()
    pump(qapp)
    assert page.selected_id() is None
    assert page.details_hint.isVisible()
    page.hide()
    page.deleteLater()


def _hover(view, qapp, pos) -> None:
    """Deliver a mouse-move to the view directly (QTest.mouseMove needs a screen)."""
    event = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(pos),
        QPointF(view.mapToGlobal(pos)),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    qapp.sendEvent(view, event)


def test_hover_switches_to_the_pointing_hand_cursor(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    view = page.graph_view
    node = view.nodes()[0]
    centre = view.node_centres()[node.id]
    _hover(view, qapp, QPoint(round(centre.x()), round(centre.y())))
    pump(qapp)
    assert view.hovered_id() == node.id
    assert view.cursor().shape() == Qt.CursorShape.PointingHandCursor
    _hover(view, qapp, empty_point(view))
    pump(qapp)
    assert view.hovered_id() is None
    assert view.cursor().shape() == Qt.CursorShape.ArrowCursor
    _hover(view, qapp, QPoint(round(centre.x()), round(centre.y())))
    pump(qapp)
    assert view.cursor().shape() == Qt.CursorShape.PointingHandCursor
    qapp.sendEvent(view, QEvent(QEvent.Type.Leave))
    assert view.hovered_id() is None
    assert view.cursor().shape() == Qt.CursorShape.ArrowCursor
    page.hide()
    page.deleteLater()


def test_ask_about_this_prefills_the_ask_box(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    node = node_with_neighbours(page.graph_view)
    page.ask_input.setText("something else")
    assert page.ask_about_selected() is False  # nothing selected yet
    page.select_node(node.id)
    pump(qapp)
    assert page.details_ask_button.isEnabled()
    page.details_ask_button.click()
    assert page.ask_input.text() == node.label
    assert page.last_hits() == ()  # a prefill must not run a query
    page.hide()
    page.deleteLater()


def test_keyboard_arrows_cycle_and_enter_selects(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    view = page.graph_view
    nodes = view.nodes()
    assert len(nodes) > 2
    assert view.focusPolicy() == Qt.FocusPolicy.StrongFocus
    # Tab from the search field lands on the graph (the page's tab chain).
    page.search_bar.edit.setFocus()
    pump(qapp)
    QTest.keyClick(page.search_bar.edit, Qt.Key.Key_Tab)
    pump(qapp)
    assert view.hasFocus()
    assert page.focusWidget() is view

    QTest.keyClick(view, Qt.Key.Key_Right)
    assert view.keyboard_index() == 0
    QTest.keyClick(view, Qt.Key.Key_Down)
    assert view.keyboard_index() == 1
    QTest.keyClick(view, Qt.Key.Key_Return)
    assert view.selected_id() == nodes[1].id
    assert page.details_label.text() == nodes[1].label

    # Arrows move the keyboard cursor; the selection only moves on Enter.
    QTest.keyClick(view, Qt.Key.Key_Left)
    assert view.keyboard_index() == 0
    assert view.selected_id() == nodes[1].id
    QTest.keyClick(view, Qt.Key.Key_Return)
    assert view.selected_id() == nodes[0].id

    QTest.keyClick(view, Qt.Key.Key_Left)  # wraps backwards from the first
    assert view.keyboard_index() == len(nodes) - 1
    QTest.keyClick(view, Qt.Key.Key_End)
    assert view.keyboard_index() == len(nodes) - 1
    QTest.keyClick(view, Qt.Key.Key_Home)
    assert view.keyboard_index() == 0
    QTest.keyClick(view, Qt.Key.Key_Up)  # wraps backwards again
    assert view.keyboard_index() == len(nodes) - 1
    assert not view.grab().toImage().isNull()
    assert not view._paint_errors and not page._paint_errors
    page.hide()
    page.deleteLater()


def test_keyboard_on_an_empty_graph_is_a_noop(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    page = make_page(tmp_path / "missing.db")
    view = page.graph_view
    assert view.node_count() == 0
    for key in (Qt.Key.Key_Right, Qt.Key.Key_Left, Qt.Key.Key_Return, Qt.Key.Key_Home):
        QTest.keyClick(view, key)
    assert view.keyboard_index() is None
    assert view.selected_id() is None
    assert not view.grab().toImage().isNull()
    page.deleteLater()


def test_selection_is_reported_through_signal_and_callback(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    view = page.graph_view
    seen_signal: list[object] = []
    seen_callback: list[object] = []
    view.selectionChanged.connect(seen_signal.append)
    view.set_selection_callback(seen_callback.append)
    node = view.nodes()[0]

    assert view.select_node(node.id) is True
    assert seen_signal == [node.id] == seen_callback
    assert view.select_node(node.id) is True  # already selected: no new event
    assert seen_signal == [node.id]
    assert view.select_node("missing") is False
    assert view.selected_id() == node.id

    assert view.clear_selection() is True
    assert seen_signal[-1] is None and seen_callback[-1] is None
    assert view.clear_selection() is False

    def boom(_node_id):
        raise RuntimeError("host callback bug")

    view.set_selection_callback(boom)
    assert view.select_node(node.id) is True
    assert view.selected_id() == node.id  # a broken host hook cannot break input
    page.hide()
    page.deleteLater()


def test_details_neighbours_are_capped_at_twelve(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    page = make_page(tmp_path / "missing.db")
    nodes = [memory_graph.GraphNode("hub", memory_graph.KIND_ENTITY, "Hub", 9.0)]
    nodes += [
        memory_graph.GraphNode(f"chunk:{i}", memory_graph.KIND_CHUNK, f"Chunk {i}", 1.0)
        for i in range(15)
    ]
    edges = [
        memory_graph.GraphEdge("hub", f"chunk:{i}", "shares_term", 1.0) for i in range(15)
    ]
    graph = memory_graph.MemoryGraph(nodes=nodes, edges=edges)
    page._full_graph = graph
    page.graph_view.set_graph(graph)
    assert page.select_node("hub") is True
    assert hud_memory.DETAIL_NEIGHBOUR_CAP == 12
    assert len(page.details_neighbours) == 12
    assert page.details_neighbours == [("shares_term", f"Chunk {i}") for i in range(12)]
    assert "12" in page.details_neighbours_header.text()
    assert "Chunk 12" not in page.details_neighbours_label.text()
    page.deleteLater()


def test_selecting_nodes_never_writes_the_database(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    view = page.graph_view
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    for node in list(view.nodes())[:3]:
        click_node(view, node.id)
        page.ask_about_selected()
    page.clear_selection()
    page.details_clear_button.click()
    after = hashlib.sha256(db.read_bytes()).hexdigest()
    assert before == after
    conn = page.connection()
    assert conn is not None
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("INSERT INTO facts(text, created_at) VALUES ('x', 'now')")
    assert page.state() == "ok"
    page.hide()
    page.deleteLater()


# -- ask ---------------------------------------------------------------------


def test_ask_returns_labelled_rows(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    conn = memory_graph.open_readonly(db)
    try:
        expected = memory_graph.ask(conn, "kubernetes", 5)
    finally:
        conn.close()
    assert len(expected) == 2
    page.ask_input.setText("kubernetes")
    page.ask_button.click()
    hits = page.last_hits()
    assert [hit.id for hit in hits] == [hit.id for hit in expected]
    assert len(page.ask_rows) == 2
    first = page.ask_rows[0].text().splitlines()[0]
    assert first.startswith("MEMORY.md#")
    assert " · chunk · " in first
    assert page.ask_rows[0].textFormat().name == "PlainText"
    assert page.ask_status.text() == i18n.t("hud.memory.ask.count", "en").format(
        count=2, query="kubernetes"
    )
    # A blank question and a miss each render one line, never a widget error.
    page.ask_input.setText("   ")
    page.ask_button.click()
    assert page.ask_status.text() == i18n.t("hud.memory.ask.needs_query", "en")
    assert page.ask_rows == []
    page.ask_input.setText("zzzznotthere")
    page.ask_button.click()
    assert page.ask_status.text() == i18n.t("hud.memory.ask.empty", "en")
    assert page.last_hits() == ()
    page.hide()
    page.deleteLater()


def test_ask_without_a_database_is_a_plain_hint(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    missing = tmp_path / "nowhere" / "memory.db"
    page = make_page(missing)
    page.show()
    pump(qapp)
    assert page.state() == "missing"
    assert not missing.exists() and not missing.parent.exists()
    assert page.graph_view.node_count() == 0
    assert page.graph_view.message_text().startswith(
        i18n.t("hud.memory.empty_title", "en")
    )
    assert page.hint.isVisible() and page.hint.text() == page.graph_view.message_text()
    assert str(missing) in page.hint.text()
    assert page.stats_empty.isVisibleTo(page)
    assert all(stat.value_text() == "" for stat in page.stat_cells.values())
    assert page.updated.text() == i18n.t("hud.memory.status_missing", "en")
    page.ask_input.setText("anything")
    page.ask_button.click()
    assert page.ask_status.text() == i18n.t("hud.memory.ask.no_db", "en")
    assert page.recall_samples() == tuple((query, None) for query in hud_memory.RECALL_QUERIES)
    page.hide()
    page.deleteLater()


def test_default_path_is_home_memory_db_and_is_never_created(qapp, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    page = hud_memory.build_console(QWidget())
    page.resize(900, 600)
    page.show()
    pump(qapp)
    expected = home / ".jarvis" / "memory.db"
    assert page.db_path == expected
    assert page.state() == "missing"
    assert not expected.exists() and not expected.parent.exists()
    page.hide()
    page.deleteLater()


def test_empty_store_is_a_blank_graph_not_a_crash(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    empty = tmp_path / "empty.db"
    sqlite3.connect(str(empty)).close()
    page = make_page(empty)
    page.show()
    pump(qapp)
    assert page.state() == "ok"
    assert page.graph_view.node_count() == 0
    assert page.graph_view.message_text() == i18n.t("hud.memory.empty_graph", "en")
    assert page.stats_empty.isVisibleTo(page)
    assert page.stat_cells["nodes"].value_text() == ""
    assert page.stat_cells["edges"].value_text() == ""
    assert page.stat_cells["chunks"].value_text() == ""
    assert page.stat_cells["recall_median"].value_text() == ""
    assert page.stat_cells["last_updated"].value_text() == ""
    assert not page.graph_view.grab().toImage().isNull()
    assert not page.graph_view._paint_errors
    page.hide()
    page.deleteLater()


# -- i18n --------------------------------------------------------------------


def test_hi_en_uses_the_catalog_and_switches_live(qapp, db):
    page = make_page(db, language="hi_en")
    page.show()
    pump(qapp)
    hi = lambda key, **kw: i18n.t(key, "hi_en").format(name=page.agent_name, **kw)  # noqa: E731
    assert page.language == "hi_en"
    assert page.title_label.text() == hi("hud.memory.title")
    assert "मेमोरी" not in page.title_label.text()  # UX 14
    assert page.ask_input.placeholderText() == hi("hud.memory.ask.placeholder")
    assert page.ask_button.text() == hi("hud.memory.ask.button")
    assert page.refresh_button.text() == hi("hud.memory.refresh")
    assert page.stat_cells["nodes"].caption_text() == hi("hud.memory.stat.nodes")
    assert page.updated.text() == hi("hud.memory.updated")
    page.ask_input.setText("kubernetes")
    page.ask_button.click()
    assert page.ask_status.text() == i18n.t("hud.memory.ask.count", "hi_en").format(
        count=2, query="kubernetes"
    )
    page.set_language("en")
    assert page.title_label.text() == i18n.t("hud.memory.title", "en")
    assert page.ask_status.text() == i18n.t("hud.memory.ask.count", "en").format(
        count=2, query="kubernetes"
    )
    page.hide()
    page.deleteLater()


def test_every_console_string_exists_in_both_languages():
    en = {key: value for key, value in i18n.STRINGS["en"].items()
          if key.startswith("hud.memory.")}
    hi = {key: value for key, value in i18n.STRINGS["hi_en"].items()
          if key.startswith("hud.memory.")}
    assert en and set(en) == set(hi)
    assert all(hi[key].strip() and en[key].strip() for key in en)
    # The recall row is "{query} — {ms} ms" in both languages on purpose; every
    # label with words must actually be translated.
    differing = [key for key in en if key != "hud.memory.recall.row"]
    assert all(hi[key] != en[key] for key in differing)


# -- search (row 2505) -------------------------------------------------------


def test_search_filters_the_graph_and_lists_matching_nodes(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    full = page.graph_view.node_count()
    before = page.refresh_count()
    page.search_bar.set_text("kubernetes", notify=True)
    pump(qapp)

    labels = [node.label for node in page.graph_view.nodes()]
    assert len(labels) == 2 and all("kubernetes" in label.lower() for label in labels)
    assert page.graph_view.node_count() < full
    assert page.search_query() == "kubernetes"
    assert len(page.search_rows) == 2
    assert any("Kubernetes backups" in row.text() for row in page.search_rows)
    assert not page.search_results_scroll.isHidden()
    assert page.search_status.text() == i18n.t("hud.memory.ask.count", "en").format(
        count=2, query="kubernetes"
    )
    assert page.refresh_count() == before  # filtering never re-reads the store
    page.hide()
    page.deleteLater()


def test_search_no_match_and_clear_restores_the_full_graph(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    full = page.graph_view.node_count()
    before = page.refresh_count()

    page.search_bar.set_text("zzzznotthere", notify=True)
    pump(qapp)
    assert page.graph_view.node_count() == 0
    assert page.graph_view.message_text() == i18n.t("hud.memory.ask.empty", "en")
    assert not page.search_status.isHidden()
    assert page.search_status.text() == i18n.t("hud.memory.ask.empty", "en")
    assert page.search_rows == []

    page.search_bar.clear()
    pump(qapp)
    assert page.search_query() == ""
    assert page.graph_view.node_count() == full
    assert page.search_status.isHidden()
    assert page.search_results_scroll.isHidden()
    assert page.search_rows == []
    assert page.refresh_count() == before
    page.hide()
    page.deleteLater()


def test_ask_still_works_while_the_graph_is_filtered(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    page.search_bar.set_text("study cupboard", notify=True)
    pump(qapp)
    assert [node.label for node in page.graph_view.nodes()] == [
        "The router lives in the study cupboard"
    ]

    conn = memory_graph.open_readonly(db)
    try:
        expected = [hit.id for hit in memory_graph.ask(conn, "kubernetes", 5)]
    finally:
        conn.close()
    hits = page.ask("kubernetes")
    assert [hit.id for hit in hits] == expected
    assert len(page.ask_rows) == 2
    assert page.search_query() == "study cupboard"  # asking does not clear the filter

    page.search_bar.clear()
    pump(qapp)
    assert page.graph_view.node_count() == len(expected_graph(db).nodes)
    page.hide()
    page.deleteLater()


def test_memory_search_bar_is_accessible(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    assert a11y.apply_names(page) == []
    assert page.search_bar.edit.accessibleName()
    assert page.search_bar.edit.placeholderText() == i18n.t(
        "memory.search_placeholder", "en"
    )
    assert "Clear" in page.search_bar.clear_button.accessibleName()
    page.hide()
    page.deleteLater()


# -- read-only, no network, caps, a11y --------------------------------------


def test_connection_is_read_only_and_the_file_is_untouched(qapp, db):
    before = {path.name: path.stat().st_mtime_ns for path in db.parent.iterdir()}
    page = make_page(db)
    page.show()
    pump(qapp)
    conn = page.connection()
    assert conn is not None
    with pytest.raises(sqlite3.OperationalError):
        conn.execute(
            "INSERT INTO facts(text, created_at) VALUES ('sneaky', '2026-12-19T00:00:00')"
        )
    conn.rollback()
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("CREATE TABLE sneak (id INTEGER)")
    page.refresh()
    page.ask_input.setText("kubernetes")
    page.ask()
    after = {path.name: path.stat().st_mtime_ns for path in db.parent.iterdir()}
    assert after == before
    page.close_db()
    assert page.connection() is None
    page.close_db()  # idempotent
    page.hide()
    page.deleteLater()


def test_the_connection_closes_when_the_page_is_destroyed(qapp, db):
    page = make_page(db)
    page.show()
    pump(qapp)
    assert page.connection() is not None
    page.deleteLater()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    pump(qapp)
    assert page.connection() is None


def test_the_page_never_touches_the_network(qapp, db, monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("the memory console opened a network connection")

    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    page = make_page(db)
    page.show()
    pump(qapp)
    page.ask_input.setText("kubernetes")
    page.ask_button.click()
    assert len(page.last_hits()) == 2
    page.hide()
    page.deleteLater()


def test_caps_are_the_specified_ones():
    assert hud_memory.GRAPH_NODE_CAP == 200
    assert hud_memory.ASK_K == 5
    assert len(hud_memory.RECALL_QUERIES) == 4
    assert len(set(hud_memory.RECALL_QUERIES)) == 4
    assert hud_memory.EDGE_DRAW_CAP <= 1000


def test_no_colour_literal_and_no_unnamed_control(qapp, db):
    source = Path(hud_memory.__file__).read_text()
    assert HEX.findall(source) == []
    page = make_page(db)
    page.show()
    pump(qapp)
    assert a11y.apply_names(page) == []
    assert page.ask_input.accessibleName() == i18n.t("hud.memory.a11y.ask", "en")
    assert page.refresh_button.accessibleName() == i18n.t("hud.memory.a11y.refresh", "en")
    assert page.graph_view.accessibleName().startswith(
        i18n.t("hud.memory.graph.a11y", "en").split(":")[0]
    )
    page.hide()
    page.deleteLater()


def test_page_paints_in_both_themes(qapp, db):
    previous = design.active_theme()
    try:
        page = make_page(db)
        page.show()
        pump(qapp)
        for mode in ("dark", "light"):
            design.set_active(mode)
            page.apply_theme(mode)
            image = page.grab().toImage()
            assert not image.isNull() and image.width() > 0
            assert not page._paint_errors and not page.graph_view._paint_errors
        page.hide()
        page.deleteLater()
    finally:
        design.set_active(previous)


class _Host(QWidget):
    """A window stub with the resolved theme name ``desktop_qt`` keeps."""

    def __init__(self, theme: str):
        super().__init__()
        self._theme_name = theme


def test_page_paints_and_styles_from_its_own_theme(qapp, db):
    previous = design.active_theme()
    try:
        design.set_active("dark")
        page = make_page(db)
        page.show()
        pump(qapp)
        page.apply_theme("dark")
        dark = corner_lightness(page)
        assert design.HUD["cyan"] in page.styleSheet()
        assert design.HUD["cyan"] in page.search_bar.styleSheet()
        assert design.HUD_LIGHT["cyan"] not in page.styleSheet()
        page.apply_theme("light")
        light = corner_lightness(page)
        assert dark < 60.0, dark
        assert light > 180.0, light
        assert light - dark > 100.0, (dark, light)
        assert design.HUD_LIGHT["cyan"] in page.styleSheet()
        assert design.HUD_LIGHT["cyan"] in page.search_bar.styleSheet()
        assert design.HUD["cyan"] not in page.styleSheet()
        assert not page._paint_errors and not page.graph_view._paint_errors
        page.hide()
        page.deleteLater()
    finally:
        design.set_active(previous)


def test_show_follows_the_window_theme_switch(qapp, tmp_path):
    previous = design.active_theme()
    host = _Host("dark")
    try:
        design.set_active("dark")
        page = hud_memory.build_console(host, db_path=tmp_path / "missing.db")
        page.resize(1100, 720)
        page.show()
        pump(qapp)
        assert design.HUD["cyan"] in page.styleSheet()
        assert corner_lightness(page) < 60.0
        host._theme_name = "light"
        page.hide()
        page.show()
        pump(qapp)
        assert design.HUD_LIGHT["cyan"] in page.styleSheet()
        assert design.HUD["cyan"] not in page.styleSheet()
        assert corner_lightness(page) > 180.0
        page.hide()
        page.deleteLater()
    finally:
        design.set_active(previous)
