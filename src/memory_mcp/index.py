"""The local index: SQLite rows, FTS5 words and float32 vectors per chunk. Derived data only: `rebuild` makes it again
from the repository, so it never has to be backed up or synced.

Vectors are one in-RAM matrix (100k chunks x 768 = 300 MB at the far end; a few thousand now, < 1 ms per query), so no
vector extension is needed. Each vector row stores the model id; vectors of another model are never mixed in.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

import numpy as np

from memory_mcp import config
from memory_mcp.documents import Document, norm_alias

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    category TEXT,
    kind TEXT,
    project TEXT,
    tags TEXT,
    status TEXT DEFAULT 'active',
    source_type TEXT,
    source_reference TEXT,
    confidence TEXT,
    importance INTEGER DEFAULT 2,
    author TEXT,
    created_at TEXT,
    updated_at TEXT,
    content_hash TEXT NOT NULL,
    body TEXT NOT NULL,
    indexed_at TEXT,
    schema_version INTEGER DEFAULT 1,
    hits INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS documents_category ON documents(category);
CREATE INDEX IF NOT EXISTS documents_status ON documents(status);
CREATE INDEX IF NOT EXISTS documents_hash ON documents(content_hash);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    emb BLOB,
    model_id TEXT
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(document_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(body, tokenize='unicode61 remove_diacritics 2');
CREATE TABLE IF NOT EXISTS aliases (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    alias TEXT NOT NULL,
    normalized_alias TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS aliases_norm ON aliases(normalized_alias);
CREATE TABLE IF NOT EXISTS relations (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation_type TEXT NOT NULL,
    confidence REAL,
    origin TEXT,
    note TEXT,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS relations_source ON relations(source_id);
CREATE INDEX IF NOT EXISTS relations_target ON relations(target_id);
CREATE TABLE IF NOT EXISTS claims (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    value TEXT NOT NULL,
    conditions_json TEXT,
    evidence TEXT,
    key TEXT NOT NULL,
    extracted_at TEXT
);
CREATE INDEX IF NOT EXISTS claims_key ON claims(key);
CREATE TABLE IF NOT EXISTS verdicts (
    pair TEXT PRIMARY KEY,
    verdict TEXT NOT NULL,
    explanation TEXT,
    confidence REAL,
    by TEXT,
    at TEXT
);
CREATE TABLE IF NOT EXISTS index_errors (path TEXT PRIMARY KEY, error TEXT, at TEXT);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS injected (session TEXT, doc_id TEXT, at TEXT, PRIMARY KEY (session, doc_id));
"""

DOC_COLUMNS = ("id", "path", "title", "category", "kind", "project", "tags", "status", "source_type",
               "source_reference", "confidence", "importance", "author", "created_at", "updated_at", "content_hash",
               "body", "schema_version")

STOP = frozenset("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня еще
нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять уж вам ведь там потом
себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под
будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда
зачем всех никогда можно при наконец два об другой хоть после над больше тот через эти нас про всего них какая много
разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю
между the a an of to in on for is are was were be by with and or not it this that what which how do does did i my me
you
""".split())  # noqa: SIM905


def fts_query(text: str) -> str | None:
    """Words OR-ed, long words cut to a stem prefix so Russian word forms meet ('генерации' ~ 'генерация')."""
    words = [w for w in re.findall(r"\w+", text.lower()) if w not in STOP and len(w) > 1]
    terms = []
    for w in dict.fromkeys(words):
        stem = w[: max(4, len(w) - 2)] if len(w) >= 6 and not w.isdigit() else w
        terms.append(f'"{stem}"*')
    return " OR ".join(terms) or None


def claim_key(subject: str, predicate: str) -> str:
    return f"{norm_alias(subject)}|{norm_alias(predicate)}"


class Index:
    def __init__(self, path: Path = config.DB_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        self.lock = threading.RLock()
        self._cache: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None   # version, chunk ids, doc idx, mat
        self._doc_ids: list[str] = []

    # ---------- meta ----------

    def meta_get(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def meta_set(self, key: str, value: str | None) -> None:
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))
            self.conn.commit()

    # ---------- documents ----------

    def upsert(self, doc: Document, path: str, chunks: list[str], fts_texts: list[str], vecs: np.ndarray,
               model_id: str, indexed_at: str) -> None:
        """Rows, aliases, chunks, words and vectors of one document in one transaction."""
        row = {**doc.model_dump(), "path": path, "content_hash": doc.content_hash(), "tags": ", ".join(doc.tags)}
        with self.lock, self.conn:
            self._delete_children(doc.id)
            self.conn.execute("DELETE FROM documents WHERE path = ? AND id != ?", (path, doc.id))
            cols = ", ".join(DOC_COLUMNS)
            marks = ", ".join("?" for _ in DOC_COLUMNS)
            updates = ", ".join(f"{c} = excluded.{c}" for c in DOC_COLUMNS if c != "id")
            self.conn.execute(f"INSERT INTO documents ({cols}, indexed_at) VALUES ({marks}, ?) "
                              f"ON CONFLICT(id) DO UPDATE SET {updates}, indexed_at = excluded.indexed_at",
                              (*(row[c] for c in DOC_COLUMNS), indexed_at))
            for i, (text, fts, vec) in enumerate(zip(chunks, fts_texts, vecs)):
                cur = self.conn.execute("INSERT INTO chunks (document_id, chunk_index, content, emb, model_id) "
                                        "VALUES (?, ?, ?, ?, ?)", (doc.id, i, text, vec.tobytes(), model_id))
                self.conn.execute("INSERT INTO chunks_fts (rowid, body) VALUES (?, ?)", (cur.lastrowid, fts))
            self.conn.executemany("INSERT INTO aliases VALUES (?, ?, ?)",
                                  [(doc.id, a, norm_alias(a)) for a in doc.aliases if norm_alias(a)])
            self.conn.execute("DELETE FROM index_errors WHERE path = ?", (path,))
        self._cache = None

    def _delete_children(self, doc_id: str) -> None:
        ids = [r[0] for r in self.conn.execute("SELECT id FROM chunks WHERE document_id = ?", (doc_id,))]
        self.conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(i,) for i in ids])
        self.conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
        self.conn.execute("DELETE FROM aliases WHERE document_id = ?", (doc_id,))

    def remove_path(self, path: str) -> str | None:
        row = self.conn.execute("SELECT id FROM documents WHERE path = ?", (path,)).fetchone()
        if not row:
            return None
        with self.lock, self.conn:
            self._delete_children(row[0])
            self.conn.execute("DELETE FROM documents WHERE id = ?", (row[0],))
        self._cache = None
        return row[0]

    def set_error(self, path: str, error: str, at: str) -> None:
        with self.lock, self.conn:
            self.conn.execute("INSERT OR REPLACE INTO index_errors VALUES (?, ?, ?)", (path, error[:500], at))

    def clear(self) -> None:
        with self.lock, self.conn:
            for table in ("chunks_fts", "chunks", "aliases", "documents", "relations", "claims", "verdicts",
                          "index_errors"):
                self.conn.execute(f"DELETE FROM {table}")
        self._cache = None

    def resolve(self, ref: str) -> str | None:
        """Full id from an id, an id prefix (>= 4 chars) or a repository path."""
        ref = (ref or "").strip().lstrip("#")
        if not ref:
            return None
        row = self.conn.execute("SELECT id FROM documents WHERE id = ? OR path = ?", (ref, ref)).fetchone()
        if row:
            return row[0]
        if len(ref) >= 4:
            rows = self.conn.execute("SELECT id FROM documents WHERE id LIKE ? LIMIT 2", (ref + "%",)).fetchall()
            if len(rows) == 1:
                return rows[0][0]
        return None

    def get(self, doc_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["aliases"] = [r[0] for r in self.conn.execute("SELECT alias FROM aliases WHERE document_id = ?",
                                                        (doc_id,))]
        return d

    def by_hash(self, content_hash: str) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT id FROM documents WHERE content_hash = ?", (content_hash,))]

    def list(self, category: str | None = None, status: str | None = "active", kind: str | None = None,
             project: str | None = None, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        where, args = ["1"], []
        for col, val in (("status", status), ("kind", kind), ("project", project)):
            if val:
                where.append(f"{col} = ?")
                args.append(val)
        if category:
            where.append("(category = ? OR category LIKE ?)")
            args += [category, category + "/%"]
        sql = (f"SELECT * FROM documents WHERE {' AND '.join(where)} "
               "ORDER BY importance DESC, updated_at DESC LIMIT ? OFFSET ?")
        return [dict(r) for r in self.conn.execute(sql, (*args, limit, offset))]

    def paths(self) -> dict[str, str]:
        return {r[0]: r[1] for r in self.conn.execute("SELECT path, content_hash FROM documents")}

    def touch(self, ids: list[str]) -> None:
        if ids:
            with self.lock, self.conn:
                self.conn.executemany("UPDATE documents SET hits = hits + 1 WHERE id = ?", [(i,) for i in ids])

    # ---------- vectors ----------

    def stale_vectors(self, model_id: str) -> int:
        return self.conn.execute("SELECT count(*) FROM chunks WHERE model_id IS NOT ?", (model_id,)).fetchone()[0]

    def matrix(self, model_id: str) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
        """(chunk ids, document index per chunk, document ids, normalized vectors) of every chunk embedded by `model_id`."""
        version = self.conn.execute("PRAGMA data_version").fetchone()[0]   # changes when another process writes
        if self._cache is None or self._cache[0] != version:
            rows = self.conn.execute("SELECT id, document_id, emb FROM chunks WHERE model_id = ? AND emb IS NOT NULL "
                                     "ORDER BY id", (model_id,)).fetchall()
            doc_ids = list(dict.fromkeys(r["document_id"] for r in rows))
            pos = {d: i for i, d in enumerate(doc_ids)}
            chunk_ids = np.array([r["id"] for r in rows], dtype=np.int64)
            doc_idx = np.array([pos[r["document_id"]] for r in rows], dtype=np.int64)
            mat = (np.vstack([np.frombuffer(r["emb"], np.float32) for r in rows]) if rows
                   else np.zeros((0, config.DIM), np.float32))
            self._doc_ids = doc_ids
            self._cache = (version, chunk_ids, doc_idx, mat)
        _, chunk_ids, doc_idx, mat = self._cache
        return chunk_ids, doc_idx, self._doc_ids, mat

    def head_vector(self, doc_id: str) -> np.ndarray | None:
        row = self.conn.execute("SELECT emb FROM chunks WHERE document_id = ? AND chunk_index = 0",
                                (doc_id,)).fetchone()
        return np.frombuffer(row[0], np.float32) if row and row[0] else None

    def chunk_text(self, chunk_id: int) -> str:
        row = self.conn.execute("SELECT content FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        return row[0] if row else ""

    # ---------- words and aliases ----------

    def fts(self, query: str, limit: int = 80) -> list[tuple[int, str]]:
        """(chunk id, document id) by BM25, best first."""
        q = fts_query(query)
        if not q:
            return []
        rows = self.conn.execute(
            "SELECT f.rowid, c.document_id FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
            "WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?", (q, limit)).fetchall()
        return [(r[0], r[1]) for r in rows]

    def alias_hits(self, query: str) -> list[tuple[str, str]]:
        """(document id, alias) whose alias appears in the query as whole words, longest alias first."""
        q = f" {norm_alias(query)} "
        out = []
        for doc_id, alias, n in self.conn.execute("SELECT document_id, alias, normalized_alias FROM aliases"):
            if len(n) >= 2 and f" {n} " in q:
                out.append((doc_id, alias, len(n)))
        out.sort(key=lambda x: -x[2])
        return [(d, a) for d, a, _ in out]

    def aliases_of(self, doc_ids: list[str]) -> dict[str, list[str]]:
        """Aliases of these documents, to expand a query with the other names of what it hit."""
        out: dict[str, list[str]] = {}
        for d in doc_ids:
            out[d] = [r[0] for r in self.conn.execute("SELECT alias FROM aliases WHERE document_id = ?", (d,))]
        return out

    # ---------- relations, claims, verdicts (rebuilt from the JSONL files) ----------

    def load_relations(self, records: list[dict]) -> None:
        """Replay the append-only log: the last record of an id wins; `removed` drops it."""
        state: dict[str, dict] = {}
        for r in records:
            if r.get("id"):
                state[r["id"]] = r
        with self.lock, self.conn:
            self.conn.execute("DELETE FROM relations")
            self.conn.executemany(
                "INSERT INTO relations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [(r["id"], r["source"], r["target"], r["type"], r.get("confidence"), r.get("origin"), r.get("note"),
                  r.get("created_at")) for r in state.values() if not r.get("removed")])

    def load_claims(self, records: list[dict]) -> None:
        state: dict[str, dict] = {}
        for r in records:
            if r.get("id"):
                state[r["id"]] = r
        with self.lock, self.conn:
            self.conn.execute("DELETE FROM claims")
            self.conn.executemany(
                "INSERT INTO claims VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(r["id"], r["document_id"], r["subject"], r["predicate"], str(r["value"]),
                  json.dumps(r.get("conditions") or {}, ensure_ascii=False, sort_keys=True), r.get("evidence"),
                  claim_key(r["subject"], r["predicate"]), r.get("extracted_at"))
                 for r in state.values() if not r.get("removed")])

    def load_verdicts(self, records: list[dict]) -> None:
        with self.lock, self.conn:
            self.conn.execute("DELETE FROM verdicts")
            self.conn.executemany(
                "INSERT OR REPLACE INTO verdicts VALUES (?, ?, ?, ?, ?, ?)",
                [(r["pair"], r["verdict"], r.get("explanation"), r.get("confidence"), r.get("by"), r.get("at"))
                 for r in records if r.get("pair") and r.get("verdict")])

    def relations_of(self, doc_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT r.*, CASE WHEN r.source_id = ? THEN r.target_id ELSE r.source_id END AS other, "
            "CASE WHEN r.source_id = ? THEN 'out' ELSE 'in' END AS direction "
            "FROM relations r WHERE r.source_id = ? OR r.target_id = ? ORDER BY r.confidence DESC",
            (doc_id, doc_id, doc_id, doc_id)).fetchall()
        return [dict(r) for r in rows]

    def relation_exists(self, a: str, b: str, rtype: str | None = None) -> bool:
        sql = "SELECT 1 FROM relations WHERE ((source_id = ? AND target_id = ?) OR (source_id = ? AND target_id = ?))"
        args: list[Any] = [a, b, b, a]
        if rtype:
            sql += " AND relation_type = ?"
            args.append(rtype)
        return self.conn.execute(sql, args).fetchone() is not None

    def claims_of(self, doc_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM claims WHERE document_id = ?", (doc_id,))]

    def claims_with_keys(self, keys: list[str]) -> list[dict[str, Any]]:
        if not keys:
            return []
        marks = ", ".join("?" for _ in keys)
        return [dict(r) for r in self.conn.execute(f"SELECT * FROM claims WHERE key IN ({marks})", keys)]

    def claim(self, claim_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM claims WHERE id = ?", (claim_id,)).fetchone()
        return dict(row) if row else None

    def all_claims(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM claims")]

    def verdict(self, pair: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM verdicts WHERE pair = ?", (pair,)).fetchone()
        return dict(row) if row else None

    # ---------- injection bookkeeping ----------

    def injected(self, session: str) -> set[str]:
        return {r[0] for r in self.conn.execute("SELECT doc_id FROM injected WHERE session = ?", (session,))}

    def mark_injected(self, session: str, ids: list[str], at: str) -> None:
        with self.lock, self.conn:
            self.conn.executemany("INSERT OR IGNORE INTO injected VALUES (?, ?, ?)", [(session, i, at) for i in ids])
            self.conn.execute("DELETE FROM injected WHERE at < date('now', '-3 days')")

    # ---------- health ----------

    def counts(self) -> dict[str, Any]:
        q = self.conn.execute
        return {
            "documents": q("SELECT count(*) FROM documents").fetchone()[0],
            "by_status": dict(q("SELECT status, count(*) FROM documents GROUP BY 1 ORDER BY 2 DESC").fetchall()),
            "by_category": dict(q("SELECT category, count(*) FROM documents WHERE status = 'active' "
                                  "GROUP BY 1 ORDER BY 2 DESC").fetchall()),
            "by_kind": dict(q("SELECT kind, count(*) FROM documents WHERE status = 'active' "
                              "GROUP BY 1 ORDER BY 2 DESC").fetchall()),
            "chunks": q("SELECT count(*) FROM chunks").fetchone()[0],
            "relations": q("SELECT count(*) FROM relations").fetchone()[0],
            "claims": q("SELECT count(*) FROM claims").fetchone()[0],
            "index_errors": [dict(r) for r in q("SELECT * FROM index_errors")],
            "db_mb": round(self.path.stat().st_size / 2**20, 2),
        }

    def integrity(self) -> str:
        return self.conn.execute("PRAGMA quick_check").fetchone()[0]
