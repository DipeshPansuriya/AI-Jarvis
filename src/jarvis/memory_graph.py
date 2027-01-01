"""Read-only memory graph model and stats probe (row 2488, F-03).

The memory-graph screen needs one shape it can paint without touching the
stores: nodes, edges and a few numbers (chunk / fact / conversation counts,
recall latency, freshness). This module builds that shape from a SQLite
connection opened read-only; it never writes, never reaches the network and
does no background work. Painting owns pixels, this owns topology.

Sources, each optional because the screen must survive a partial install
(memory only, facts never extracted, conversations never used):

- ``memory_fts`` chunks -> ``kind="chunk"`` nodes. Two chunks that share
  content terms are joined by a ``shares_term`` edge whose weight is the
  number of shared terms. Terms found in more than ``MAX_TERM_POSTINGS``
  chunks are skipped: a generic term would otherwise turn the graph into a
  clique and blow the edge budget.
- ``facts`` -> ``kind="fact"`` nodes. When the table also has subject /
  predicate / object columns, the triple is parsed too: subject and object
  become ``kind="entity"`` nodes, ``rel:<predicate>`` joins them, and
  ``subject`` / ``object`` edges hang the fact off its endpoints. Without
  those columns only triple parsing is skipped, so the text-only facts
  table shipped by ``fact_extractor`` still appears as fact nodes. A table
  with neither a text-ish column nor a full triple is skipped.
- ``conversations`` / ``messages`` -> ``kind="session"`` nodes, each
  message linked to its conversation by an ``in_conversation`` edge.

Everything is deterministic. Ids come from row ids (or normalised entity
text), rows are taken newest-first and re-sorted by id, edges are generated
in sorted term/row order and deduped by ``(src, dst, kind)``. Two builds
over the same database return equal graphs, so a repaint cannot reshuffle
the picture.

Read-only is enforced by the connection (``file:...?mode=ro``); every
helper degrades to empty results when a table or column is missing, because
the HUD must draw a blank graph rather than raise a dialog.
"""

import math
import sqlite3
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .memory import MemoryHit, query_terms, search_memory_fts

KIND_CHUNK = "chunk"
KIND_FACT = "fact"
KIND_ENTITY = "entity"
KIND_SESSION = "session"

#: Node families in painting order (inner ring first, see ``layout``).
_KIND_ORDER = {
    KIND_SESSION: 0,
    KIND_CHUNK: 1,
    KIND_FACT: 2,
    KIND_ENTITY: 3,
}

#: Default cap per source family. ``build_graph(limit=N)`` applies it to
#: chunks, facts, conversations and messages separately, and twice to
#: derived entities (each fact can contribute a subject and an object).
DEFAULT_LIMIT = 200

#: Hard ceiling on drawn edges. The first ``EDGE_CAP`` edges in generation
#: order survive, so the result stays deterministic under any dataset.
EDGE_CAP = 2000

#: A term appearing in more chunks than this is treated as generic and is
#: not expanded into pairwise edges.
MAX_TERM_POSTINGS = 12

#: Labels are single-line, bounded, and end in ``...`` when cut.
LABEL_MAX = 80

#: Bounds on the normalised entity key, so an essay pasted into a subject
#: column cannot produce a kilobyte-long node id.
_ENTITY_MAX = 80

#: Text-ish fact columns, in preference order.
_FACT_TEXT_COLUMNS = ("text", "content", "fact", "label", "name", "summary", "memory_line")

#: Timestamp columns per table, in preference order, for ``last_updated``.
_TIMESTAMP_COLUMNS = {
    "facts": ("created_at", "last_confirmed"),
    "conversations": ("updated_at", "created_at"),
    "messages": ("created_at",),
}


@dataclass
class GraphNode:
    """One painted node. ``weight`` primes size / glow in the UI."""

    id: str
    kind: str
    label: str
    weight: float = 1.0


@dataclass
class GraphEdge:
    """One undirected-in-spirit link; ``kind`` names the relation."""

    src: str
    dst: str
    kind: str
    weight: float = 1.0


@dataclass
class GraphStats:
    """Store totals and probe results for the stats strip.

    ``chunks`` / ``facts`` / ``conversations`` count the stores, not the
    drawn subset, so the strip can show "200 of 1,930 chunks drawn".
    """

    nodes: int = 0
    edges: int = 0
    chunks: int = 0
    facts: int = 0
    conversations: int = 0
    recall_ms_median: float = 0.0
    recall_ms_p95: float = 0.0
    last_updated: str | None = None


@dataclass
class MemoryGraph:
    """The paint-ready graph: nodes and edges in a deterministic order."""

    nodes: list[GraphNode]
    edges: list[GraphEdge]


# ---------------------------------------------------------------------------
# connection + schema introspection
# ---------------------------------------------------------------------------


def open_readonly(path: str | Path) -> sqlite3.Connection:
    """Open a SQLite file read-only (``mode=ro``), never creating it.

    Raises ``sqlite3.Error`` when the file is missing or unreadable; callers
    that draw a screen catch that and show "no database" instead.
    """
    p = Path(path).expanduser()
    uri = "file:" + quote(str(p), safe="/") + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _quote_ident(name: str) -> str:
    """Quote an internal table/column name for SQL (names never come from users)."""
    return '"' + str(name).replace('"', '""') + '"'


def _columns(conn: sqlite3.Connection, table: str) -> dict[str, str]:
    """Column names of ``table`` as ``{lower: declared}``; empty when absent.

    ``PRAGMA table_info`` resolves unqualified names across the main database
    and every ATTACHed one, so a UI that attaches facts.db or
    conversations.db to the memory connection gets those families too.
    """
    try:
        rows = conn.execute(f"PRAGMA table_info({_quote_ident(table)})").fetchall()
    except sqlite3.Error:
        return {}
    return {str(row[1]).lower(): str(row[1]) for row in rows}


def _first_column(columns: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    for name in candidates:
        if name in columns:
            return columns[name]
    return None


def _safe_limit(value: Any, default: int = DEFAULT_LIMIT) -> int:
    """A count bound that a config typo cannot turn into a crash."""
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        try:
            return max(0, int(default))
        except (TypeError, ValueError):
            return DEFAULT_LIMIT


def _label(text: object) -> str:
    """One flat line, at most ``LABEL_MAX`` chars, ellipsis when cut."""
    flat = " ".join(str(text or "").split())
    if len(flat) > LABEL_MAX:
        flat = flat[: LABEL_MAX - 3].rstrip() + "..."
    return flat


def _weight(value: Any, default: float = 1.0) -> float:
    """Clamp a stored confidence into (0, 1]; bad or missing values -> default."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number) or number <= 0.0:
        return default
    return round(min(number, 1.0), 3)


def _normalise_entity(value: object) -> str:
    return " ".join(str(value or "").split()).strip().casefold()


def _entity_id(value: object) -> str:
    """Deterministic id from the normalised entity text (truncated, readable)."""
    return "entity:" + _normalise_entity(value)[:_ENTITY_MAX]


def _natural_key(node_id: str) -> tuple[str, int, str]:
    """Sort ``chunk:2`` before ``chunk:10``; leave non-numeric ids alphabetical."""
    head, _, tail = node_id.rpartition(":")
    if tail.isdigit():
        return (head, int(tail), "")
    return (node_id, -1, node_id)


def _row_key(row: tuple) -> int:
    """Numeric row id when it is one, else 0 (stable sort keeps the SQL order)."""
    return int(row[0]) if str(row[0]).lstrip("-").isdigit() else 0


def _node_sort_key(node: GraphNode) -> tuple[int, tuple[str, int, str]]:
    return (_KIND_ORDER.get(node.kind, len(_KIND_ORDER)), _natural_key(node.id))


# ---------------------------------------------------------------------------
# graph construction
# ---------------------------------------------------------------------------


def _add_edge(
    nodes: dict[str, GraphNode],
    edges: dict[tuple[str, str, str], GraphEdge],
    src: str,
    dst: str,
    kind: str,
    weight: float = 1.0,
) -> bool:
    """Add or strengthen one edge; endpoint must exist and self-loops are dropped.

    Repeating the same ``(src, dst, kind)`` adds to the weight, so a chunk
    pair sharing three terms becomes one edge of weight 3. Returns whether
    the edge is present (False when it was dropped by the cap or guards).
    """
    if not src or not dst or src == dst or src not in nodes or dst not in nodes:
        return False
    key = (src, dst, kind)
    existing = edges.get(key)
    if existing is not None:
        existing.weight = round(existing.weight + float(weight), 3)
        return True
    if len(edges) >= EDGE_CAP:
        return False
    edges[key] = GraphEdge(src=src, dst=dst, kind=kind, weight=round(float(weight), 3))
    return True


def _add_chunks(
    conn: sqlite3.Connection,
    limit: int,
    nodes: dict[str, GraphNode],
    chunk_text: dict[str, str],
) -> None:
    """Chunk nodes from ``memory_fts``; full text is kept for edge generation."""
    columns = _columns(conn, "memory_fts")
    text_col = _first_column(columns, ("content", "text", "body"))
    if text_col is None:
        return
    select = (
        f"SELECT rowid, {_quote_ident(text_col)} FROM memory_fts "
        "ORDER BY rowid DESC LIMIT ?"
    )
    try:
        rows = conn.execute(select, (int(limit),)).fetchall()
    except sqlite3.Error:
        return
    for row in sorted(rows, key=lambda r: int(r[0])):
        rowid = int(row[0])
        node_id = f"chunk:{rowid}"
        text = "" if row[1] is None else str(row[1])
        nodes[node_id] = GraphNode(
            id=node_id,
            kind=KIND_CHUNK,
            label=_label(text) or f"chunk {rowid}",
            weight=1.0,
        )
        chunk_text[node_id] = text


def _chunk_edges(
    chunk_text: dict[str, str],
    nodes: dict[str, GraphNode],
    edges: dict[tuple[str, str, str], GraphEdge],
) -> None:
    """Join chunks that share content terms; weight = number of shared terms."""
    postings: dict[str, list[str]] = {}
    for node_id in chunk_text:  # insertion order = ascending rowid
        for term in query_terms(chunk_text[node_id]):
            postings.setdefault(term, []).append(node_id)
    for term in sorted(postings):
        ids = postings[term]
        if len(ids) < 2 or len(ids) > MAX_TERM_POSTINGS:
            continue
        for i, src in enumerate(ids):
            for dst in ids[i + 1 :]:
                _add_edge(nodes, edges, src, dst, "shares_term", 1.0)


def _add_facts(
    conn: sqlite3.Connection,
    limit: int,
    nodes: dict[str, GraphNode],
    edges: dict[tuple[str, str, str], GraphEdge],
) -> None:
    """Fact nodes, plus entity/relation edges when the table has a triple."""
    columns = _columns(conn, "facts")
    if not columns:
        return
    text_col = _first_column(columns, _FACT_TEXT_COLUMNS)
    triple = all(name in columns for name in ("subject", "predicate", "object"))
    if text_col is None and not triple:
        return  # nothing we can label a node with
    id_col = columns.get("id") or "rowid"
    confidence_col = columns.get("confidence")
    selects = [f"{_quote_ident(id_col)} AS _id"]
    selects.append(f"{_quote_ident(text_col)} AS _text" if text_col else "'' AS _text")
    if triple:
        selects.extend(
            f"{_quote_ident(columns[name])} AS _{alias}"
            for name, alias in (("subject", "s"), ("predicate", "p"), ("object", "o"))
        )
    selects.append(
        f"{_quote_ident(confidence_col)} AS _conf" if confidence_col else "1.0 AS _conf"
    )
    sql = (
        f"SELECT {', '.join(selects)} FROM facts "
        f"ORDER BY {_quote_ident(id_col)} DESC LIMIT ?"
    )
    try:
        rows = conn.execute(sql, (int(limit),)).fetchall()
    except sqlite3.Error:
        return
    entity_budget = int(limit) * 2  # a fact can contribute a subject and an object
    entity_count = sum(1 for node in nodes.values() if node.kind == KIND_ENTITY)
    for row in sorted(rows, key=_row_key):
        rowid = row[0]
        fact_id = f"fact:{rowid}"
        text = str(row[1] or "")
        confidence = _weight(row[-1])
        subject = predicate = obj = ""
        if triple:
            subject, predicate, obj = (str(value or "").strip() for value in row[2:5])
        label = _label(text) or _label(f"{subject} {predicate} {obj}".strip())
        nodes[fact_id] = GraphNode(
            id=fact_id,
            kind=KIND_FACT,
            label=label or f"fact {rowid}",
            weight=confidence,
        )
        if not (subject and predicate and obj):
            continue
        src, dst = _entity_id(subject), _entity_id(obj)
        for entity_id, raw in ((src, subject), (dst, obj)):
            if entity_id not in nodes and entity_count < entity_budget:
                nodes[entity_id] = GraphNode(
                    id=entity_id,
                    kind=KIND_ENTITY,
                    label=_label(raw),
                    weight=1.0,
                )
                entity_count += 1
        _add_edge(nodes, edges, fact_id, src, "subject", 1.0)
        _add_edge(nodes, edges, fact_id, dst, "object", 1.0)
        _add_edge(nodes, edges, src, dst, "rel:" + _normalise_entity(predicate), confidence)


def _add_sessions(
    conn: sqlite3.Connection,
    limit: int,
    nodes: dict[str, GraphNode],
    edges: dict[tuple[str, str, str], GraphEdge],
) -> None:
    """Conversation and message nodes, linked by ``in_conversation`` edges."""
    conversation_ids: set[str] = set()
    columns = _columns(conn, "conversations")
    if columns:
        id_col = columns.get("id") or "rowid"
        title_col = _first_column(columns, ("title", "name", "subject", "text"))
        select = f"SELECT {_quote_ident(id_col)}"
        select += f", {_quote_ident(title_col)}" if title_col else ", ''"
        select += f" FROM conversations ORDER BY {_quote_ident(id_col)} DESC LIMIT ?"
        try:
            rows = conn.execute(select, (int(limit),)).fetchall()
        except sqlite3.Error:
            rows = []
        for row in sorted(rows, key=_row_key):
            conversation_id = f"session:{row[0]}"
            conversation_ids.add(conversation_id)
            title = str(row[1] or "").strip()
            nodes[conversation_id] = GraphNode(
                id=conversation_id,
                kind=KIND_SESSION,
                label=_label(title) or f"Session {row[0]}",
                weight=1.0,
            )
    columns = _columns(conn, "messages")
    if not columns:
        return
    id_col = columns.get("id") or "rowid"
    text_col = _first_column(columns, ("text", "content", "body", "message"))
    if text_col is None:
        return
    conversation_col = columns.get("conversation_id")
    role_col = columns.get("role")
    selects = [f"{_quote_ident(id_col)} AS _id", f"{_quote_ident(text_col)} AS _text"]
    selects.append(
        f"{_quote_ident(conversation_col)} AS _conv" if conversation_col else "NULL AS _conv"
    )
    selects.append(f"{_quote_ident(role_col)} AS _role" if role_col else "'' AS _role")
    sql = (
        f"SELECT {', '.join(selects)} FROM messages "
        f"ORDER BY {_quote_ident(id_col)} DESC LIMIT ?"
    )
    try:
        rows = conn.execute(sql, (int(limit),)).fetchall()
    except sqlite3.Error:
        return
    for row in sorted(rows, key=_row_key):
        message_id = f"session:msg:{row[0]}"
        role = str(row[3] or "").strip()
        text = str(row[1] or "")
        label = f"{role}: {text}" if role else text
        nodes[message_id] = GraphNode(
            id=message_id,
            kind=KIND_SESSION,
            label=_label(label) or f"message {row[0]}",
            weight=1.0,
        )
        if row[2] is None:
            continue
        parent = f"session:{row[2]}"
        if parent not in conversation_ids or parent not in nodes:
            continue  # conversation row is outside the limit or table absent
        if _add_edge(nodes, edges, message_id, parent, "in_conversation", 1.0):
            nodes[parent].weight = round(nodes[parent].weight + 1.0, 3)


def _weigh_entities(
    nodes: dict[str, GraphNode], edges: dict[tuple[str, str, str], GraphEdge]
) -> None:
    """Entity weight = 1 + its degree in the drawn graph, so hubs read heavier."""
    degree: dict[str, int] = {}
    for edge in edges.values():
        for endpoint in (edge.src, edge.dst):
            node = nodes.get(endpoint)
            if node is not None and node.kind == KIND_ENTITY:
                degree[endpoint] = degree.get(endpoint, 0) + 1
    for node_id, count in degree.items():
        if count:
            nodes[node_id].weight = round(1.0 + count, 3)


def build_graph(conn: sqlite3.Connection, limit: int = DEFAULT_LIMIT) -> MemoryGraph:
    """Build the deterministic graph from whatever tables the connection has.

    ``limit`` caps each source family (chunks, facts, conversations,
    messages, and 2x for derived entities). Missing tables or columns yield
    fewer nodes, never an exception. The connection is only read.
    """
    bound = _safe_limit(limit)
    nodes: dict[str, GraphNode] = {}
    edges: dict[tuple[str, str, str], GraphEdge] = {}
    if bound:
        chunk_text: dict[str, str] = {}
        _add_chunks(conn, bound, nodes, chunk_text)
        _chunk_edges(chunk_text, nodes, edges)
        _add_facts(conn, bound, nodes, edges)
        _add_sessions(conn, bound, nodes, edges)
        _weigh_entities(nodes, edges)
    ordered_nodes = sorted(nodes.values(), key=_node_sort_key)
    ordered_edges = sorted(edges.values(), key=lambda e: (e.kind, e.src, e.dst))
    return MemoryGraph(nodes=ordered_nodes, edges=ordered_edges)


# ---------------------------------------------------------------------------
# stats + recall probe
# ---------------------------------------------------------------------------


def count_rows(conn: sqlite3.Connection, table: str) -> int:
    """Total rows in ``table``; 0 when it is missing or unreadable."""
    if not _columns(conn, table):
        return 0
    try:
        row = conn.execute(f"SELECT count(*) FROM {_quote_ident(table)}").fetchone()
    except sqlite3.Error:
        return 0
    return int(row[0]) if row and row[0] is not None else 0


def _max_timestamp(conn: sqlite3.Connection, table: str, column: str) -> str | None:
    try:
        row = conn.execute(
            f"SELECT max({_quote_ident(column)}) FROM {_quote_ident(table)}"
        ).fetchone()
    except sqlite3.Error:
        return None
    value = row[0] if row else None
    text = str(value).strip() if value is not None else ""
    return text or None


def _last_updated(conn: sqlite3.Connection) -> str | None:
    """Newest timestamp across facts / conversations / messages.

    All three writers store ISO-8601 strings, so a string max is a valid
    "freshest row" test here; unreadable columns are simply left out.
    """
    stamps: list[str] = []
    for table, candidates in _TIMESTAMP_COLUMNS.items():
        columns = _columns(conn, table)
        column = _first_column(columns, candidates)
        if column is None:
            continue
        stamp = _max_timestamp(conn, table, column)
        if stamp:
            stamps.append(stamp)
    return max(stamps) if stamps else None


def recall_probe(
    conn: sqlite3.Connection, queries: Any, k: int = 5
) -> dict[str, float | int]:
    """Median and p95 recall latency in ms over ``queries``.

    Each query runs once through ``search_memory_fts``; failures (missing
    table, bad expression) are skipped rather than raised, so a probe can
    never take the screen down. An empty or unusable list returns zeros with
    ``runs == 0``. p95 uses nearest-rank on the sorted samples.
    """
    try:
        if isinstance(queries, str):
            query_list = [queries]
        else:
            query_list = list(queries or [])
    except TypeError:
        query_list = []
    try:
        bound_k = int(k)
    except (TypeError, ValueError):
        bound_k = 5
    samples: list[float] = []
    for query in query_list:
        if not isinstance(query, str) or not query.strip():
            continue
        started = time.perf_counter()
        try:
            search_memory_fts(conn, query, bound_k)
        except Exception:  # noqa: BLE001 - a probe must never raise
            continue
        samples.append((time.perf_counter() - started) * 1000.0)
    if not samples:
        return {"median_ms": 0.0, "p95_ms": 0.0, "runs": 0}
    ordered = sorted(samples)
    median = statistics.median(ordered)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "median_ms": round(float(median), 3),
        "p95_ms": round(float(ordered[p95_index]), 3),
        "runs": len(ordered),
    }


def graph_stats(
    conn: sqlite3.Connection,
    graph: MemoryGraph | None = None,
    queries: Any = (),
    k: int = 5,
) -> GraphStats:
    """``GraphStats`` for the strip: drawn counts, store totals, probe, freshness.

    ``graph`` may be passed in when the caller already built one; otherwise
    it is built here. Nothing raises: an unreadable store reads as zero.
    """
    if graph is None:
        try:
            graph = build_graph(conn)
        except Exception:  # noqa: BLE001 - stats must render on a broken file
            graph = MemoryGraph(nodes=[], edges=[])
    timing = recall_probe(conn, queries, k)
    return GraphStats(
        nodes=len(graph.nodes),
        edges=len(graph.edges),
        chunks=count_rows(conn, "memory_fts"),
        facts=count_rows(conn, "facts"),
        conversations=count_rows(conn, "conversations"),
        recall_ms_median=float(timing["median_ms"]),
        recall_ms_p95=float(timing["p95_ms"]),
        last_updated=_last_updated(conn),
    )


# ---------------------------------------------------------------------------
# layout + ask
# ---------------------------------------------------------------------------


#: Ring radius per kind, measured from the centre (0.5, 0.5). Session nodes
#: sit closest to the middle, entities on the outer rim.
_RING_RADIUS = {
    KIND_SESSION: 0.16,
    KIND_CHUNK: 0.27,
    KIND_FACT: 0.37,
    KIND_ENTITY: 0.45,
}

_DEFAULT_RADIUS = 0.22


def layout(nodes: list[GraphNode]) -> dict[str, tuple[float, float]]:
    """Deterministic radial positions in 0..1 for painting.

    Session, chunk, fact and entity nodes get one ring each (inner to
    outer), evenly spaced with a fixed per-ring phase so rings do not line
    up. The result depends only on the node set, not input order: a repaint
    puts every node back where it was.
    """
    positions: dict[str, tuple[float, float]] = {}
    rings: dict[str, list[GraphNode]] = {}
    for node in nodes:
        rings.setdefault(node.kind, []).append(node)
    ordered_kinds = sorted(
        rings, key=lambda name: (_KIND_ORDER.get(name, len(_KIND_ORDER)), name)
    )
    for position_index, kind in enumerate(ordered_kinds):
        ring = sorted(rings[kind], key=lambda node: _natural_key(node.id))
        rank = _KIND_ORDER.get(kind, len(_KIND_ORDER) + position_index)
        radius = _RING_RADIUS.get(kind, min(0.45, _DEFAULT_RADIUS + 0.03 * position_index))
        phase = -math.pi / 2 + 0.37 * rank
        step = 2 * math.pi / len(ring)
        for index, node in enumerate(ring):
            angle = phase + step * index
            x = round(0.5 + radius * math.cos(angle), 4)
            y = round(0.5 + radius * math.sin(angle), 4)
            positions[node.id] = (min(1.0, max(0.0, x)), min(1.0, max(0.0, y)))
    return positions


def ask(conn: sqlite3.Connection, query: str | None, k: int = 5) -> list[MemoryHit]:
    """Ask memory: top-k hits with a printable source label on each.

    Hits keep their ids, text and BM25 scores. Metadata gains ``kind``
    (``chunk`` unless the stored row says otherwise) and ``label`` (for
    example ``MEMORY.md#12``) so the UI does not re-derive provenance.
    A blank query, ``k <= 0``, a missing table or an unreadable file all
    return ``[]`` rather than raising.
    """
    if not isinstance(query, str) or not query.strip():
        return []
    try:
        bound_k = int(k)
    except (TypeError, ValueError):
        return []
    if bound_k <= 0:
        return []
    try:
        hits = search_memory_fts(conn, query, bound_k)
    except Exception:  # noqa: BLE001 - ask-memory must never raise
        return []
    labelled: list[MemoryHit] = []
    for hit in hits:
        metadata = dict(hit.metadata or {})
        source = str(metadata.get("source") or "").strip() or "memory"
        metadata["source"] = source
        metadata.setdefault("kind", KIND_CHUNK)
        short_source = source.rsplit("/", 1)[-1] or source
        metadata["label"] = f"{short_source}#{hit.id}"
        labelled.append(
            MemoryHit(id=hit.id, text=hit.text, metadata=metadata, score=hit.score)
        )
    return labelled
