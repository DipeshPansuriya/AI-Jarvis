"""Memory graph tests (row 2488, F-03).

The graph is read-only by construction: every fixture is opened through
``open_readonly`` and one test asserts that such a connection refuses INSERT
and DDL. Datasets are built per test inside a temp HOME, so no test sees
another's rows and nothing touches the developer's ``~/.jarvis``.
"""

import json
import sqlite3
from collections import Counter
from pathlib import Path

import pytest

from jarvis.memory import search_memory_fts
from jarvis.memory_graph import (
    EDGE_CAP,
    KIND_CHUNK,
    KIND_ENTITY,
    KIND_FACT,
    KIND_SESSION,
    LABEL_MAX,
    GraphNode,
    ask,
    build_graph,
    graph_stats,
    layout,
    open_readonly,
    recall_probe,
)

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
    tmp_path: Path,
    *,
    triple: bool = True,
    with_memory: bool = True,
    with_facts: bool = True,
    with_sessions: bool = True,
    chunk_count: int | None = None,
    fact_count: int | None = None,
    message_count: int | None = None,
) -> Path:
    """Build a fixture database; every store can be omitted or resized."""
    path = tmp_path / "memory.db"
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
            triple_cols = (
                ", subject TEXT NOT NULL DEFAULT '', predicate TEXT NOT NULL DEFAULT '',"
                " object TEXT NOT NULL DEFAULT ''"
                if triple
                else ""
            )
            conn.execute(
                "CREATE TABLE facts (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL,"
                " created_at TEXT NOT NULL, confidence REAL NOT NULL DEFAULT 0.8"
                + triple_cols
                + ")"
            )
            if fact_count is None:
                for text, subject, predicate, obj, confidence, created_at in FACTS:
                    if triple:
                        conn.execute(
                            "INSERT INTO facts(text, created_at, confidence,"
                            " subject, predicate, object)"
                            " VALUES (?, ?, ?, ?, ?, ?)",
                            (text, created_at, confidence, subject, predicate, obj),
                        )
                    else:
                        conn.execute(
                            "INSERT INTO facts(text, created_at, confidence) VALUES (?, ?, ?)",
                            (text, created_at, confidence),
                        )
            else:
                for i in range(1, fact_count + 1):
                    created_at = f"2026-12-01T00:{i % 60:02d}:00"
                    if triple:
                        conn.execute(
                            "INSERT INTO facts(text, created_at, confidence,"
                            " subject, predicate, object)"
                            " VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                f"Fact {i} about the build",
                                created_at,
                                0.5,
                                f"Entity {i}",
                                f"relation{i % 3}",
                                f"Object {i}",
                            ),
                        )
                    else:
                        conn.execute(
                            "INSERT INTO facts(text, created_at, confidence) VALUES (?, ?, ?)",
                            (f"Fact {i} about the build", created_at, 0.5),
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
    return make_db(tmp_path)


@pytest.fixture()
def conn(db):
    connection = open_readonly(db)
    try:
        yield connection
    finally:
        connection.close()


# ---------------------------------------------------------------------------
# read-only connection
# ---------------------------------------------------------------------------


def test_open_readonly_reads_and_refuses_writes(db):
    conn = open_readonly(db)
    try:
        assert conn.execute("SELECT count(*) FROM memory_fts").fetchone()[0] == 4
        with pytest.raises(sqlite3.OperationalError):
            conn.execute(
                "INSERT INTO facts(text, created_at) VALUES ('sneaky', '2026-12-19T00:00:00')"
            )
        conn.rollback()
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE sneak (id INTEGER)")
    finally:
        conn.close()


def test_open_readonly_does_not_create_a_missing_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    missing = tmp_path / "nope.db"
    with pytest.raises(sqlite3.Error):
        open_readonly(missing)
    assert not missing.exists()


# ---------------------------------------------------------------------------
# build_graph
# ---------------------------------------------------------------------------


def test_build_graph_nodes_edges_and_weights(conn):
    graph = build_graph(conn)
    kinds = Counter(node.kind for node in graph.nodes)
    assert kinds == {
        KIND_CHUNK: 4,
        KIND_FACT: 2,
        KIND_ENTITY: 3,
        KIND_SESSION: 3,
    }
    ids = {node.id for node in graph.nodes}
    assert {"chunk:1", "chunk:4", "fact:1", "fact:2"} <= ids
    assert {"entity:arjun", "entity:hud project", "entity:nous research"} <= ids
    assert {"session:1", "session:msg:1", "session:msg:2"} <= ids

    edge_kinds = Counter(edge.kind for edge in graph.edges)
    assert edge_kinds == {
        "shares_term": 1,
        "subject": 2,
        "object": 2,
        "rel:leads": 1,
        "rel:works at": 1,
        "in_conversation": 2,
    }

    edges = {(edge.src, edge.dst, edge.kind): edge for edge in graph.edges}
    assert ("chunk:1", "chunk:2", "shares_term") in edges
    assert edges[("entity:arjun", "entity:hud project", "rel:leads")].weight == pytest.approx(0.9)
    by_id = {node.id: node for node in graph.nodes}
    assert by_id["fact:1"].weight == pytest.approx(0.9)
    assert by_id["fact:2"].weight == pytest.approx(0.8)
    # entity:arjun touches two subjects and two relations
    assert by_id["entity:arjun"].weight == pytest.approx(5.0)
    assert by_id["session:1"].weight == pytest.approx(3.0)
    assert by_id["chunk:1"].weight == pytest.approx(1.0)

    for edge in graph.edges:
        assert edge.src in ids and edge.dst in ids
        assert edge.src != edge.dst


def test_build_graph_is_deterministic(conn):
    first = build_graph(conn)
    second = build_graph(conn)
    assert first == second
    assert [node.id for node in first.nodes] == [node.id for node in second.nodes]
    assert [edge.kind for edge in first.edges] == [edge.kind for edge in second.edges]


def test_build_graph_dedupes_nodes_and_edges(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    path = make_db(tmp_path)
    writer = sqlite3.connect(str(path))
    try:
        # Same text as chunk 1: the pair shares five terms, so one edge of weight 5.
        writer.execute(
            "INSERT INTO memory_fts(content, source, meta) VALUES (?, ?, ?)",
            (CHUNKS[0][0], "MEMORY.md", json.dumps({"source": "MEMORY.md"})),
        )
        writer.commit()
    finally:
        writer.close()
    graph = build_graph(open_readonly(path))
    node_ids = [node.id for node in graph.nodes]
    assert len(node_ids) == len(set(node_ids))
    edge_keys = [(edge.src, edge.dst, edge.kind) for edge in graph.edges]
    assert len(edge_keys) == len(set(edge_keys))
    pair = [edge for edge in graph.edges if {edge.src, edge.dst} == {"chunk:1", "chunk:5"}]
    assert len(pair) == 1
    assert pair[0].kind == "shares_term"
    assert pair[0].weight == pytest.approx(5.0)
    # Two facts name the same subject: one shared entity node, not two.
    assert node_ids.count("entity:arjun") == 1


def test_build_graph_caps_each_source_family(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    path = make_db(
        tmp_path, chunk_count=12, fact_count=12, message_count=12, triple=True
    )
    conn = open_readonly(path)
    try:
        graph = build_graph(conn, limit=3)
    finally:
        conn.close()
    kinds = Counter(node.kind for node in graph.nodes)
    assert kinds[KIND_CHUNK] == 3
    assert kinds[KIND_FACT] == 3
    assert kinds[KIND_SESSION] == 4  # one conversation + three messages
    assert kinds[KIND_ENTITY] == 6  # two per fact, bounded by 2 * limit
    assert len(graph.edges) <= EDGE_CAP
    ids = {node.id for node in graph.nodes}
    assert {"chunk:10", "chunk:11", "chunk:12"} <= ids
    assert "chunk:9" not in ids
    assert {"fact:10", "fact:11", "fact:12"} <= ids
    assert "fact:9" not in ids
    assert len([node for node in graph.nodes if node.id.startswith("session:msg:")]) == 3
    for edge in graph.edges:
        assert edge.src in ids and edge.dst in ids


def test_build_graph_limit_zero_is_empty(conn):
    graph = build_graph(conn, limit=0)
    assert graph.nodes == []
    assert graph.edges == []


def test_edge_cap_bounds_the_drawn_graph(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    path = make_db(tmp_path, chunk_count=3, with_facts=False, with_sessions=False)
    monkeypatch.setattr("jarvis.memory_graph.EDGE_CAP", 2)
    graph = build_graph(open_readonly(path))
    assert len(graph.edges) == 2


def test_labels_are_single_line_and_bounded(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    path = make_db(tmp_path)
    writer = sqlite3.connect(str(path))
    try:
        writer.execute(
            "INSERT INTO memory_fts(content, source, meta) VALUES (?, ?, ?)",
            ("first line\nsecond line " + "x" * 200, "MEMORY.md", "{}"),
        )
        writer.commit()
    finally:
        writer.close()
    graph = build_graph(open_readonly(path))
    for node in graph.nodes:
        assert "\n" not in node.label
        assert len(node.label) <= LABEL_MAX
    long_node = next(node for node in graph.nodes if node.id == "chunk:5")
    assert long_node.label.endswith("...")


def test_facts_without_triple_columns_still_become_nodes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    path = make_db(tmp_path, triple=False, with_memory=False, with_sessions=False)
    graph = build_graph(open_readonly(path))
    assert Counter(node.kind for node in graph.nodes) == {KIND_FACT: 2}
    assert graph.edges == []
    assert not any(node.kind == KIND_ENTITY for node in graph.nodes)


def test_missing_tables_are_tolerated(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    # Memory only: no facts, no conversations.
    path = make_db(tmp_path, with_facts=False, with_sessions=False)
    conn = open_readonly(path)
    try:
        graph = build_graph(conn)
        assert Counter(node.kind for node in graph.nodes) == {KIND_CHUNK: 4}
        stats = graph_stats(conn, graph)
        assert stats.facts == 0
        assert stats.conversations == 0
        assert stats.last_updated is None
        assert ask(conn, "kubernetes")  # still answers from memory_fts
    finally:
        conn.close()


def test_tables_in_attached_databases_are_included(tmp_path, monkeypatch):
    """The UI may ATTACH facts.db to the memory connection; the graph sees it."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    memory_dir = tmp_path / "memory_store"
    memory_dir.mkdir()
    memory_path = make_db(memory_dir, with_facts=False, with_sessions=False)
    facts_dir = tmp_path / "facts_store"
    facts_dir.mkdir()
    facts_path = make_db(facts_dir, with_memory=False, with_sessions=False)
    conn = open_readonly(memory_path)
    try:
        conn.execute("ATTACH DATABASE ? AS facts_store", (f"file:{facts_path}?mode=ro",))
        graph = build_graph(conn)
        kinds = Counter(node.kind for node in graph.nodes)
        assert kinds[KIND_CHUNK] == 4
        assert kinds[KIND_FACT] == 2
        assert kinds[KIND_ENTITY] == 3
        stats = graph_stats(conn, graph)
        assert stats.chunks == 4
        assert stats.facts == 2
    finally:
        conn.close()


def test_empty_database_builds_nothing(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    path = make_db(tmp_path, with_memory=False, with_facts=False, with_sessions=False)
    conn = open_readonly(path)
    try:
        graph = build_graph(conn)
        assert graph.nodes == [] and graph.edges == []
        stats = graph_stats(conn, graph)
        assert (stats.nodes, stats.edges, stats.chunks, stats.facts) == (0, 0, 0, 0)
        assert stats.conversations == 0
        assert stats.last_updated is None
        assert layout(graph.nodes) == {}
        assert ask(conn, "anything") == []
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# stats + recall probe
# ---------------------------------------------------------------------------


def test_graph_stats_counts_and_freshness(conn):
    graph = build_graph(conn)
    stats = graph_stats(conn, graph, ["kubernetes", "router"])
    assert stats.nodes == len(graph.nodes)
    assert stats.edges == len(graph.edges)
    assert stats.chunks == 4
    assert stats.facts == 2
    assert stats.conversations == 1
    assert stats.last_updated == "2026-12-19T09:45:00"
    assert isinstance(stats.recall_ms_median, float)
    assert isinstance(stats.recall_ms_p95, float)
    assert stats.recall_ms_median >= 0.0
    assert stats.recall_ms_median <= stats.recall_ms_p95


def test_graph_stats_builds_a_graph_when_none_is_passed(conn):
    stats = graph_stats(conn, None, [])
    assert stats.nodes == 12
    assert stats.edges == 9
    assert stats.recall_ms_median == 0.0
    assert stats.recall_ms_p95 == 0.0


def test_recall_probe_timing_fields(conn):
    timing = recall_probe(conn, ["kubernetes", "router", "kotlin"])
    assert timing["runs"] == 3
    assert isinstance(timing["median_ms"], float)
    assert isinstance(timing["p95_ms"], float)
    assert timing["median_ms"] >= 0.0
    assert timing["p95_ms"] >= timing["median_ms"]


def test_recall_probe_empty_list_is_zero(conn):
    assert recall_probe(conn, []) == {"median_ms": 0.0, "p95_ms": 0.0, "runs": 0}
    assert recall_probe(conn, None) == {"median_ms": 0.0, "p95_ms": 0.0, "runs": 0}


def test_recall_probe_accepts_a_single_query_string(conn):
    assert recall_probe(conn, "kubernetes")["runs"] == 1


def test_recall_probe_never_raises_on_missing_table(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    path = make_db(tmp_path, with_memory=False, with_facts=True, with_sessions=False)
    conn = open_readonly(path)
    try:
        timing = recall_probe(conn, ["no such table"])
        assert timing["runs"] == 1  # search_memory_fts degrades to [], no exception
        assert timing["median_ms"] >= 0.0
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# layout + ask
# ---------------------------------------------------------------------------


def test_layout_is_bounded_and_deterministic(conn):
    graph = build_graph(conn)
    positions = layout(graph.nodes)
    assert set(positions) == {node.id for node in graph.nodes}
    for x, y in positions.values():
        assert 0.0 <= x <= 1.0
        assert 0.0 <= y <= 1.0
    assert len(set(positions.values())) == len(positions)
    assert layout(list(reversed(graph.nodes))) == positions
    assert layout([]) == {}


def test_layout_keeps_unknown_kinds_apart():
    nodes = [
        GraphNode(id="custom:1", kind="custom", label="one"),
        GraphNode(id="custom:2", kind="custom", label="two"),
        GraphNode(id="other:1", kind="other", label="three"),
    ]
    positions = layout(nodes)
    assert len(set(positions.values())) == 3
    for x, y in positions.values():
        assert 0.0 <= x <= 1.0
        assert 0.0 <= y <= 1.0


def test_ask_wraps_hits_with_source_labels(conn):
    expected = search_memory_fts(conn, "kubernetes", 5)
    hits = ask(conn, "kubernetes", 5)
    assert [hit.id for hit in hits] == [hit.id for hit in expected]
    assert hits
    for hit in hits:
        assert hit.metadata["kind"] == KIND_CHUNK
        assert hit.metadata["label"] == f"MEMORY.md#{hit.id}"
        assert hit.text


def test_ask_unknown_query_returns_empty(conn):
    assert ask(conn, "quantum flux capacitor") == []
    assert ask(conn, "") == []
    assert ask(conn, "   ") == []
    assert ask(conn, None) == []
    assert ask(conn, "kubernetes", 0) == []
