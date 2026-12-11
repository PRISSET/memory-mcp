"""Knowledge Core: every operation the MCP tools, the CLI and the web page do, over the repository and the index.

Writes go to Markdown in the repository first (committed at once), then to the index; a failed index step never
touches the file. Validation is non-destructive: duplicates and contradictions become relations, verdicts and reports,
never deletions. Ambiguous cases are handed to the calling agent (Claude Code, agy, ...): it is the LLM of this system.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
from datetime import UTC, datetime
from typing import Any

import numpy as np

from memory_mcp import config
from memory_mcp.documents import (
    KIND_LABEL,
    Document,
    ParseError,
    _str_list,
    chunk,
    norm_alias,
    norm_project,
    parse,
    strip_title,
    utcnow,
)
from memory_mcp.embed import EmbeddingProvider, default_provider
from memory_mcp.index import Index, claim_key
from memory_mcp.repo import PERSONAL, GitError, KnowledgeRepo, SyncResult

log = logging.getLogger(__name__)

RELATIONS = "relations/document-relations.jsonl"
CLAIMS = "relations/claims.jsonl"
VERDICTS = "relations/verdicts.jsonl"
SYNC_CONFLICTS = "reports/conflicts/sync-conflicts.jsonl"
FEEDBACK = "reports/feedback.jsonl"
RELATION_TYPES = ("related", "duplicate", "semantic_duplicate", "contradicts", "supersedes", "depends_on", "extends",
                  "references")
VERDICT_TYPES = ("compatible", "contradiction", "conditional", "insufficient_evidence", "duplicate", "not_duplicate")
SYNC_VERDICTS = ("keep_remote", "keep_local")
SCOPES = ("shared", "personal")
LOGS = (RELATIONS, CLAIMS, VERDICTS, FEEDBACK)


class NotFound(KeyError):
    pass


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)?", text))


def _pair(a: str, b: str) -> str:
    return ":".join(sorted((a, b)))


def _rid(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


class KnowledgeService:
    def __init__(self, repo: KnowledgeRepo | None = None, index: Index | None = None,
                 provider: EmbeddingProvider = default_provider, push_after_write: bool = config.AUTO_PUSH):
        self.repo = repo or KnowledgeRepo()
        self.index = index or Index()
        self.emb = provider
        self.push_after_write = push_after_write   # debounced push right after each write
        self.lock = threading.RLock()
        self._push_timer: threading.Timer | None = None
        self._fresh: dict[str, bool] = {}   # documents being added: id -> personal, before they are indexed

    # ================= startup and indexing =================

    def start(self) -> dict[str, int]:
        self.repo.ensure()
        return self.refresh()

    def refresh(self, paths: list[str] | None = None, force: bool = False) -> dict[str, int]:
        """Bring the index in line with the files: only documents whose hash changed are parsed and embedded.
        `paths=None` scans the whole repository (also catches edits made by hand outside git)."""
        with self.lock:
            model = self.emb.get_model_id() + "#" + config.PIPELINE_VERSION
            if self.index.meta_get("model") != model:
                force = True        # another model or pipeline: never mix vectors, embed everything again
            known = self.index.paths()
            files = set(self.repo.markdown_files())
            todo = sorted(files) if paths is None else sorted(p for p in paths if p.startswith("knowledge/"))
            stats = {"indexed": 0, "unchanged": 0, "removed": 0, "errors": 0}
            batch: list[tuple[str, Document]] = []
            for path in todo:
                if path not in files:
                    stats["removed"] += self.index.remove_path(path) is not None
                    continue
                try:
                    doc = parse(self.repo.read(path))
                except (ParseError, OSError) as e:
                    self.index.set_error(path, str(e), utcnow())
                    stats["errors"] += 1
                    continue
                if not force and known.get(path) == doc.content_hash() and self._meta_same(doc, path):
                    stats["unchanged"] += 1
                    continue
                batch.append((path, doc))
            if paths is None:
                for gone in set(known) - files:
                    stats["removed"] += self.index.remove_path(gone) is not None
            self._index_docs(batch, model)
            stats["indexed"] = len(batch)
            self._load_logs()
            self.index.meta_set("model", model)
            head = self.repo.head()
            if head:
                self.index.meta_set("indexed_commit", head)
            return stats

    def _meta_same(self, doc: Document, path: str) -> bool:
        """Front matter edits (status, aliases, tags...) do not change the content hash but must reach the index."""
        row = self.index.get(doc.id)
        return bool(row and row["path"] == path and row["status"] == doc.status
                    and row["updated_at"] == doc.updated_at and sorted(row["aliases"]) == sorted(doc.aliases))

    def _texts(self, doc: Document) -> tuple[list[str], list[str], list[str]]:
        """(chunks as stored, texts to embed, texts for FTS)."""
        parts = chunk(doc)
        label = KIND_LABEL.get(doc.kind, "")
        extra = "; ".join(filter(None, [", ".join(doc.aliases), ", ".join(doc.tags)]))
        emb = [f"{label}: {c}" if (i == 0 and label) else c for i, c in enumerate(parts)]
        if extra:
            emb[0] += f" [{extra}]"
        head_words = " ".join(filter(None, [doc.title, ", ".join(doc.aliases), ", ".join(doc.tags), doc.project,
                                            doc.category.replace("/", " "), label]))
        fts = [f"{head_words}\n{c}" if i == 0 else f"{doc.title}\n{c}" for i, c in enumerate(parts)]
        return parts, emb, fts

    def _index_docs(self, batch: list[tuple[str, Document]], model: str) -> None:
        if not batch:
            return
        prepared = [(path, doc, *self._texts(doc)) for path, doc in batch]
        flat, titles = [], []
        for _, doc, _, emb, _ in prepared:
            flat += emb
            titles += [doc.title] * len(emb)
        vecs = self.emb.encode_documents(flat, titles)
        at, pos = utcnow(), 0
        for path, doc, parts, emb, fts in prepared:
            self.index.upsert(doc, path, parts, fts, vecs[pos: pos + len(emb)], model, at)
            pos += len(emb)

    def _load_logs(self) -> None:
        both = {name: self.repo.read_jsonl(name) + self.repo.read_jsonl(PERSONAL + name) for name in LOGS}
        self.index.load_relations(both[RELATIONS])
        self.index.load_claims(both[CLAIMS])
        self.index.load_verdicts(both[VERDICTS])

    def rebuild(self) -> dict[str, int]:
        """Drop the local index and make it again from the repository (after damage or a model change)."""
        with self.lock:
            self.index.clear()
            self.index.meta_set("model", None)
            return self.refresh(force=True)

    # ================= helpers =================

    def _personal(self, doc_id: str) -> bool:
        if doc_id in self._fresh:
            return self._fresh[doc_id]
        row = self.index.get(doc_id)
        return bool(row and row["path"].startswith(PERSONAL))

    def _log(self, name: str, *doc_ids: str) -> str:
        """A record that names a personal document goes to the personal copy of the log, never to git."""
        return PERSONAL + name if any(self._personal(d) for d in doc_ids) else name

    @staticmethod
    def _scope(doc: Document, scope: str | None) -> bool:
        """True for personal. Shared = reusable ML knowledge (training, models, workflows, measurements) that names
        no project; the user's projects and preferences stay on this machine."""
        mine = bool(doc.project) or doc.kind == "preference" or doc.category.split("/")[0] in ("projects", "user")
        if scope is None:
            return mine
        if scope not in SCOPES:
            raise ValueError(f"scope is one of {', '.join(SCOPES)}")
        if scope == "shared" and mine:
            raise ValueError("shared documents name no project, are not preferences and are not under projects/ "
                             "or user/: drop project / change kind or category, or use scope=personal")
        return scope == "personal"

    def _move_records(self, doc_id: str) -> list[str]:
        """After a document changed scope, put its log records where they belong now (shared only when every
        document a record names is shared). Returns the shared logs that changed."""
        claim_ids = {c["id"] for c in self.index.claims_of(doc_id)}
        touched = []
        for name in LOGS:
            keep: dict[str, list[dict]] = {name: [], PERSONAL + name: []}
            moved = False
            for src in (name, PERSONAL + name):
                for r in self.repo.read_jsonl(src):
                    ids = _record_docs(r, self.index)
                    if doc_id not in ids and not claim_ids & set(r.get("pair", "").split(":")):
                        keep[src].append(r)
                        continue
                    dst = self._log(name, *ids, doc_id)
                    keep[dst].append(r)
                    moved |= dst != src
            if moved:
                for dst, records in keep.items():
                    self.repo.write(dst, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                                                 for r in records))
                touched.append(name)
        return touched

    def _model(self) -> str:
        return self.emb.get_model_id() + "#" + config.PIPELINE_VERSION

    def resolve(self, ref: str) -> str:
        doc_id = self.index.resolve(ref)
        if not doc_id:
            raise NotFound(f"no document '{ref}'")
        return doc_id

    def load(self, ref: str) -> tuple[Document, str]:
        doc_id = self.resolve(ref)
        path = self.index.get(doc_id)["path"]
        return parse(self.repo.read(path)), path

    def _save(self, doc: Document, path: str, message: str, extra: list[str] | None = None) -> None:
        """File first, commit, then the index of this one document."""
        self.repo.write(path, doc.render())
        self.repo.commit([path, *(extra or [])], message)
        self._index_docs([(path, doc)], self._model())
        self._load_logs()
        self._schedule_push()

    def _schedule_push(self, delay: float = config.PUSH_DELAY) -> None:
        """Pushes are batched: a burst of writes goes up as one push a few seconds later."""
        if not self.push_after_write or not self.repo.has_origin():
            return
        if self._push_timer:
            self._push_timer.cancel()
        self._push_timer = threading.Timer(delay, self._background_sync)
        self._push_timer.daemon = True
        self._push_timer.start()

    def _background_sync(self) -> None:
        try:
            self.sync("both")
        except Exception:      # a background push must never kill the server; the next sync retries
            log.exception("background sync failed")

    def _nearest(self, vec: np.ndarray, exclude: str | None = None, limit: int = 5,
                 floor: float = config.RELATED_SIM) -> list[tuple[str, float]]:
        """Documents whose head chunk is closest to `vec` (document-level similarity)."""
        _, doc_idx, doc_ids, mat = self.index.matrix(self._model())
        if not len(doc_ids):
            return []
        sims = mat @ vec
        best: dict[str, float] = {}
        for i in np.argsort(-sims)[: limit * 6]:
            d = doc_ids[doc_idx[i]]
            if d != exclude and sims[i] >= floor and d not in best:
                best[d] = float(sims[i])
        return sorted(best.items(), key=lambda x: -x[1])[:limit]

    def _relation(self, source: str, target: str, rtype: str, confidence: float | None, origin: str,
                  note: str | None = None, removed: bool = False) -> dict:
        rec = {"id": _rid(source, target, rtype), "source": source, "target": target, "type": rtype,
               "confidence": None if confidence is None else round(confidence, 3), "origin": origin, "note": note,
               "created_at": utcnow(), "by": config.AUTHOR}
        if removed:
            rec["removed"] = True
        self.repo.append_jsonl(self._log(RELATIONS, source, target), rec)
        return rec

    # ================= write operations =================

    def add(self, title: str, content: str, category: str = "general", kind: str = "fact",
            tags: list[str] | str | None = None, aliases: list[str] | str | None = None, project: str | None = None,
            source_type: str = "agent", source_reference: str | None = None, confidence: str = "unverified",
            importance: int = 2, claims: list[dict] | None = None, supersedes: list[str] | None = None,
            force: bool = False, scope: str | None = None) -> dict[str, Any]:
        content = (content or "").strip()
        if not content:
            raise ValueError("content is empty")
        if len(content) > config.MAX_CONTENT_CHARS:
            raise ValueError(f"content is longer than {config.MAX_CONTENT_CHARS} characters: split it")
        with self.lock:
            sup = [self.resolve(s) for s in (supersedes or [])]
            doc = Document(title=title, body=content, category=category, kind=kind, tags=tags or [],
                           aliases=aliases or [], project=project, source_type=source_type,
                           source_reference=source_reference, confidence=confidence, importance=importance,
                           supersedes=sup)
            personal = self._scope(doc, scope)
            twins = [d for d in self.index.by_hash(doc.content_hash()) if self.index.get(d)["status"] == "active"]
            if twins and not force:
                return {"status": "duplicate", "duplicate_of": twins[0],
                        "message": "the same content already exists; change it with knowledge_update"}
            head = self.emb.encode_documents([self._texts(doc)[1][0]], [doc.title])[0]
            near = self._nearest(head, limit=5)
            probable = [(d, s) for d, s in near if s >= config.DUP_SIM
                        and _numbers(self.index.get(d)["body"]) == _numbers(content)]
            if probable and not force:
                return {"status": "probable_duplicate", "duplicate_of": probable[0][0], "similarity": probable[0][1],
                        "message": "almost the same document exists: knowledge_update it, or add with force=true "
                                   "if this is really new"}
            path = (PERSONAL if personal else "") + doc.default_path()
            self._fresh[doc.id] = personal
            notes = self._auto_relations(doc.id, near)
            for old in sup:
                self._relation(doc.id, old, "supersedes", 1.0, "author")
                self._set_status(old, "superseded", f"superseded by {doc.id[:8]}")
            if claims:
                self._write_claims(doc.id, claims)
            self._save(doc, path, f"add: {doc.title} ({doc.id[:8]})", [RELATIONS, CLAIMS, "knowledge"])
            self._fresh.pop(doc.id, None)
            out = {"status": "created", "id": doc.id, "path": path, "scope": SCOPES[personal],
                   "validation_status": "needs_review" if notes["review"] else "ok", **notes}
            if claims:
                out["claim_conflicts"] = self._claim_candidates(doc_ids=[doc.id])
            return out

    def _auto_relations(self, doc_id: str, near: list[tuple[str, float]]) -> dict[str, list]:
        review, related = [], []
        for other, sim in near:
            if sim >= config.REVIEW_SIM:
                self._relation(doc_id, other, "semantic_duplicate", sim, "auto", "needs_review")
                review.append({"id": other, "similarity": round(sim, 3), "title": self.index.get(other)["title"]})
            elif sim >= config.RELATED_SIM and len(related) < 3:
                self._relation(doc_id, other, "related", sim, "auto")
                related.append({"id": other, "similarity": round(sim, 3)})
        return {"review": review, "related": related}

    def _set_status(self, doc_id: str, status: str, note: str) -> None:
        doc, path = self.load(doc_id)
        doc.status = status
        doc.updated_at = utcnow()
        self.repo.write(path, doc.render())
        self.repo.commit([path], f"{status}: {doc.title} ({doc.id[:8]}) — {note}")
        self._index_docs([(path, doc)], self._model())

    def update(self, ref: str, content: str | None = None, title: str | None = None, category: str | None = None,
               kind: str | None = None, tags: list[str] | str | None = None, aliases: list[str] | str | None = None,
               add_aliases: list[str] | str | None = None, project: str | None = None, status: str | None = None,
               confidence: str | None = None, importance: int | None = None, source_type: str | None = None,
               source_reference: str | None = None, claims: list[dict] | None = None,
               scope: str | None = None) -> dict[str, Any]:
        """project="" clears the project. scope moves the document between the shared repository and this machine."""
        with self.lock:
            doc, path = self.load(ref)
            data = {**doc.model_dump(), "body": strip_title(doc.title, doc.body)}   # heading follows a new title
            changes = {"body": content, "title": title, "category": category, "kind": kind, "tags": tags,
                       "aliases": aliases, "project": project, "status": status, "confidence": confidence,
                       "importance": importance, "source_type": source_type, "source_reference": source_reference}
            data.update({k: v for k, v in changes.items() if v is not None})
            if add_aliases:
                data["aliases"] = list(data["aliases"]) + _str_list(add_aliases)
            if content is not None and len(content) > config.MAX_CONTENT_CHARS:
                raise ValueError(f"content is longer than {config.MAX_CONTENT_CHARS} characters")
            if project == "":
                data["project"] = None
            new = Document(**{**data, "updated_at": utcnow()})
            was = path.startswith(PERSONAL)
            personal = self._scope(new, scope) if scope or not was else True
            new_path = path
            if new.category != doc.category or new.title != doc.title or personal != was:
                new_path = (PERSONAL if personal else "") + new.default_path()
            if new_path != path:
                self.repo.move(path, new_path)
                self.index.remove_path(path)
            if claims:
                self._fresh[new.id] = personal
                self._write_claims(new.id, claims)
            self._save(new, new_path, f"update: {new.title} ({new.id[:8]})", [path, CLAIMS])
            self._fresh.pop(new.id, None)
            if personal != was:
                self.repo.commit(self._move_records(new.id), f"move: {new.id[:8]} {SCOPES[personal]}")
                self._load_logs()
            out = {"status": "updated", "id": new.id, "path": new_path, "scope": SCOPES[personal]}
            if claims:
                out["claim_conflicts"] = self._claim_candidates(doc_ids=[new.id])
            return out

    def archive(self, ref: str, reason: str | None = None, superseded_by: str | None = None) -> dict[str, Any]:
        """Archived documents stay in the repository and in `get`; search skips them unless asked."""
        with self.lock:
            doc_id = self.resolve(ref)
            status = "archived"
            if superseded_by:
                newer = self.resolve(superseded_by)
                self._relation(newer, doc_id, "supersedes", 1.0, "author", reason)
                status = "superseded"
            self._set_status(doc_id, status, reason or "archived")
            self.repo.commit([RELATIONS], f"relations: {doc_id[:8]} {status}")
            self._load_logs()
            self._schedule_push()
            return {"status": status, "id": doc_id}

    def link(self, source: str, target: str, rtype: str = "related", note: str | None = None,
             remove: bool = False) -> dict[str, Any]:
        if rtype not in RELATION_TYPES:
            raise ValueError(f"type must be one of {', '.join(RELATION_TYPES)}")
        with self.lock:
            a, b = self.resolve(source), self.resolve(target)
            if a == b:
                raise ValueError("a document cannot relate to itself")
            rec = self._relation(a, b, rtype, 1.0, "agent", note, removed=remove)
            self.repo.commit([RELATIONS], f"relation: {a[:8]} {rtype} {b[:8]}" + (" removed" if remove else ""))
            self._load_logs()
            self._schedule_push()
            return {"status": "removed" if remove else "linked", "relation": rec["id"]}

    def feedback(self, ref: str, useful: bool, query: str | None = None, note: str | None = None) -> dict[str, Any]:
        with self.lock:
            doc_id = self.resolve(ref)
            self.repo.append_jsonl(self._log(FEEDBACK, doc_id), {"document_id": doc_id, "useful": useful, "query": query, "note": note,
                                              "by": config.AUTHOR, "at": utcnow()})
            self.repo.commit([FEEDBACK], f"feedback: {doc_id[:8]} {'+' if useful else '-'}")
            if not useful and note:
                self._set_status(doc_id, "needs_review", note[:80])
            self._schedule_push()
            return {"status": "recorded", "id": doc_id}

    def privatize(self, apply: bool = False) -> list[dict[str, str]]:
        """Shared documents that belong to the user (project, preference, projects/ or user/ category): listed, or
        with apply=True moved to the personal folder. They leave the repository from the next commit on."""
        with self.lock:
            found = [r for r in self.index.list(status=None, limit=100000) if not r["path"].startswith(PERSONAL)
                     and self._scope(Document(title=r["title"], body="-", category=r["category"], kind=r["kind"],
                                              project=r["project"]), None)]
            out = [{"id": r["id"], "title": r["title"], "path": r["path"]} for r in found]
            for r in found if apply else []:
                self.update(r["id"], scope="personal")
            return out

    # ================= claims and contradictions =================

    def _write_claims(self, doc_id: str, claims: list[dict]) -> list[str]:
        ids = []
        for c in claims:
            subject, predicate = str(c.get("subject", "")).strip(), str(c.get("predicate", "")).strip()
            value = c.get("value")
            if not subject or not predicate or value in (None, ""):
                raise ValueError("each claim needs subject, predicate and value")
            cond = {str(k): v for k, v in (c.get("conditions") or {}).items() if v not in (None, "")}
            cid = _rid(doc_id, claim_key(subject, predicate), repr(sorted(cond.items())))
            self.repo.append_jsonl(self._log(CLAIMS, doc_id), {"id": cid, "document_id": doc_id, "subject": subject,
                                            "predicate": predicate, "value": value, "conditions": cond,
                                            "evidence": c.get("evidence"), "extracted_at": utcnow(),
                                            "by": config.AUTHOR})
            ids.append(cid)
        return ids

    def claims(self, ref: str, claims: list[dict]) -> dict[str, Any]:
        """Attach technical claims to a document (extracted by the agent) and check them against all others."""
        with self.lock:
            doc_id = self.resolve(ref)
            ids = self._write_claims(doc_id, claims)
            self.repo.commit([CLAIMS], f"claims: {doc_id[:8]} +{len(ids)}")
            self._load_logs()
            self._schedule_push()
            return {"status": "recorded", "claims": ids, "claim_conflicts": self._claim_candidates([doc_id])}

    @staticmethod
    def _compare(a: dict, b: dict) -> tuple[str, str]:
        """Rule-based first pass: (classification, explanation). 'contradiction' here means 'candidate', the
        agent confirms it with knowledge_resolve."""
        va, vb = norm_alias(str(a["value"])), norm_alias(str(b["value"]))
        if va == vb:
            return "compatible", "same value"
        ca, cb = _json(a["conditions_json"]), _json(b["conditions_json"])
        differ = [k for k in set(ca) & set(cb) if norm_alias(str(ca[k])) != norm_alias(str(cb[k]))]
        if differ:
            return "conditional", "different conditions: " + ", ".join(f"{k}={ca[k]} vs {cb[k]}" for k in differ)
        only = sorted(set(ca) ^ set(cb))
        if only:
            return "contradiction", "different values; conditions given only on one side: " + ", ".join(only)
        return "contradiction", "different values under the same conditions"

    def _claim_candidates(self, doc_ids: list[str] | None = None, include_judged: bool = False,
                          category: str | None = None) -> list[dict[str, Any]]:
        """Pairs of claims about the same subject+predicate from different documents that may disagree."""
        claims = self.index.all_claims()
        if doc_ids:
            keys = list({c["key"] for c in claims if c["document_id"] in doc_ids})
            claims = self.index.claims_with_keys(keys)
        groups: dict[str, list[dict]] = {}
        for c in claims:
            groups.setdefault(c["key"], []).append(c)
        out = []
        for group in groups.values():
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    if a["document_id"] == b["document_id"]:
                        continue
                    if doc_ids and a["document_id"] not in doc_ids and b["document_id"] not in doc_ids:
                        continue
                    da, db = self.index.get(a["document_id"]), self.index.get(b["document_id"])
                    if not da or not db or "archived" in (da["status"], db["status"]):
                        continue
                    if category and category not in (da["category"], db["category"]):
                        continue
                    rule, why = self._compare(a, b)
                    judged = self.index.verdict(_pair(a["id"], b["id"]))
                    if rule == "compatible" or (judged and not include_judged):
                        continue
                    out.append({"pair": _pair(a["id"], b["id"]), "kind": "claim", "rule": rule, "explanation": why,
                                "verdict": judged["verdict"] if judged else None,
                                "a": _claim_view(a, da), "b": _claim_view(b, db)})
        out.sort(key=lambda x: (x["rule"] != "contradiction", x["pair"]))
        return out

    def conflicts(self, status: str = "open", category: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """status: open (needs a verdict), confirmed (judged contradictions), all."""
        items = self._claim_candidates(include_judged=status != "open", category=category)
        if status == "confirmed":
            items = [i for i in items if i["verdict"] == "contradiction"]
        sync = self._sync_conflicts()
        if status == "open":
            sync = [s for s in sync if s["status"] == "open"]
        if status != "confirmed":
            items = sync + items
        return items[:limit]

    def _sync_conflicts(self) -> list[dict[str, Any]]:
        state: dict[str, dict] = {}
        for r in self.repo.read_jsonl(SYNC_CONFLICTS):
            key = f"sync:{r.get('at')}:{r.get('path')}"
            state[key] = {**state.get(key, {}), **r, "pair": key, "kind": "sync"}
        return list(state.values())

    def resolve_conflict(self, pair: str, verdict: str, explanation: str | None = None,
                         confidence: float | None = None) -> dict[str, Any]:
        """Record the agent's judgement. A confirmed contradiction links the two documents with 'contradicts';
        a sync conflict is closed by keeping the remote or the local version (the other stays in reports/)."""
        with self.lock:
            if pair.startswith("sync:"):
                return self._resolve_sync(pair, verdict, explanation)
            if verdict not in VERDICT_TYPES:
                raise ValueError(f"verdict must be one of {', '.join(VERDICT_TYPES)}")
            a_id, _, b_id = pair.partition(":")
            rows = {c["id"]: c for c in self.index.all_claims() if c["id"] in (a_id, b_id)}
            touched = [VERDICTS]
            if len(rows) == 2:
                docs = [rows[a_id]["document_id"], rows[b_id]["document_id"]]
            else:                                    # a pair of documents (duplicates)
                docs = [self.resolve(a_id), self.resolve(b_id)]
                pair = _pair(*docs)
            self.repo.append_jsonl(self._log(VERDICTS, *docs), {"pair": pair, "verdict": verdict, "explanation": explanation,
                                              "confidence": confidence, "by": config.AUTHOR, "at": utcnow()})
            if verdict == "contradiction":
                self._relation(docs[0], docs[1], "contradicts", confidence, "agent", explanation)
                touched.append(RELATIONS)
            elif verdict == "duplicate":
                self._relation(docs[0], docs[1], "duplicate", confidence, "agent", explanation)
                touched.append(RELATIONS)
            elif verdict == "not_duplicate":
                self._relation(docs[0], docs[1], "semantic_duplicate", None, "agent", removed=True)
                touched.append(RELATIONS)
            self.repo.commit(touched, f"verdict: {pair[:17]} {verdict}")
            self._load_logs()
            self._schedule_push()
            return {"status": "recorded", "pair": pair, "verdict": verdict}

    def _resolve_sync(self, key: str, verdict: str, explanation: str | None) -> dict[str, Any]:
        if verdict not in SYNC_VERDICTS:
            raise ValueError(f"for a sync conflict the verdict is one of {', '.join(SYNC_VERDICTS)}")
        item = next((s for s in self._sync_conflicts() if s["pair"] == key), None)
        if not item:
            raise NotFound(f"no sync conflict {key}")
        touched = [SYNC_CONFLICTS]
        if verdict == "keep_local" and item.get("local_copy"):
            self.repo.write(item["path"], self.repo.read(item["local_copy"]))
            touched.append(item["path"])
        self.repo.append_jsonl(SYNC_CONFLICTS, {"at": item["at"], "path": item["path"], "status": "resolved",
                                                "verdict": verdict, "note": explanation, "by": config.AUTHOR})
        self.repo.commit(touched, f"conflict resolved: {item['path']} {verdict}")
        self.refresh([item["path"]])
        self._schedule_push()
        return {"status": "resolved", "pair": key, "verdict": verdict}

    # ================= reads =================

    def get(self, ref: str) -> dict[str, Any]:
        doc_id = self.resolve(ref)
        row = self.index.get(doc_id)
        doc = parse(self.repo.read(row["path"]))
        self.index.touch([doc_id])
        return {**doc.model_dump(), "path": row["path"], "content_hash": doc.content_hash(),
                "relations": [_rel_view(r, self.index.get(r["other"])) for r in self.index.relations_of(doc_id)],
                "claims": [{"id": c["id"], "subject": c["subject"], "predicate": c["predicate"], "value": c["value"],
                            "conditions": _json(c["conditions_json"])} for c in self.index.claims_of(doc_id)]}

    def list(self, **filters: Any) -> list[dict[str, Any]]:
        return self.index.list(**filters)

    def search(self, query: str, category: list[str] | str | None = None, status: list[str] | str | None = None,
               kind: str | None = None, project: str | None = None, top_k: int = 8, mode: str = "hybrid",
               include_conflicts: bool = True, min_sim: float = config.MIN_SIM,
               exclude: set[str] | None = None) -> dict[str, Any]:
        """Hybrid retrieval: alias expansion -> BM25 (FTS5) + vector -> Reciprocal Rank Fusion -> filters ->
        relation warnings. Scores: `rrf` is the fused rank score (only comparable within one answer), `sim` is the
        cosine of the best chunk to the query (comparable across queries)."""
        query = (query or "").strip()
        statuses = _as_list(status) or ["active"]
        cats = _as_list(category)
        project = (project or "").strip().lower() or None
        if not query:
            items = [i for c in (cats or [None]) for s in statuses
                     for i in self.index.list(category=c, status=s, kind=kind, limit=top_k)]
            return {"results": [self._view(i, {}) for i in items[:top_k]], "warnings": [],
                    "search_metadata": {"mode": "list"}}
        with self.lock:
            ranks, sim_of, best_chunk, alias_of = self._rank(query, mode, min_sim)
        scores: dict[str, float] = {}
        for ranking in ranks.values():
            for rank, doc_id in enumerate(ranking, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (config.RRF_K + rank)
        results = []
        for doc_id, base in scores.items():
            row = self.index.get(doc_id)
            if (not row or (exclude and doc_id in exclude) or row["status"] not in statuses
                    or (kind and row["kind"] != kind) or (cats and not _in_categories(row["category"], cats))):
                continue
            age = (datetime.now(UTC) - _parse_ts(row["updated_at"])).days
            boost = (0.004 * (project is not None and row["project"] == project) + 0.002 * (row["importance"] - 2)
                     + 0.002 * math.exp(-age / 90))
            info = {"rrf": round(base + boost, 5), "sim": round(sim_of.get(doc_id, 0.0), 3),
                    "matched_by": [m for m, r in ranks.items() if doc_id in r],
                    "chunk": best_chunk.get(doc_id), "alias": alias_of.get(doc_id)}
            results.append((row, info))
        results.sort(key=lambda x: -x[1]["rrf"])
        results = results[:top_k]
        out = [self._view(row, info) for row, info in results]
        warnings = self._warnings([r["id"] for r in out]) if include_conflicts else []
        self.index.touch([r["id"] for r in out])
        return {"results": out, "warnings": warnings,
                "search_metadata": {"mode": mode, "embedding_model": self.emb.get_model_id(),
                                    "score": "rrf = Reciprocal Rank Fusion (k=60) + small project/importance/recency "
                                             "boost; sim = cosine of best chunk"}}

    def _rank(self, query: str, mode: str, min_sim: float):
        ranks: dict[str, list[str]] = {}
        alias_hits = self.index.alias_hits(query)
        alias_of = {}
        for d, a in alias_hits:
            alias_of.setdefault(d, a)
        if alias_hits and mode != "vector":
            ranks["alias"] = list(alias_of)
        expanded = query
        if alias_hits:   # the other names of what the query named: 'rank' also finds 'network_dim'
            names = {a for names in self.index.aliases_of(list(alias_of)).values() for a in names}
            expanded += " " + " ".join(sorted(names))
        sim_of: dict[str, float] = {}
        best_chunk: dict[str, int] = {}
        if mode != "keyword":
            chunk_ids, doc_idx, doc_ids, mat = self.index.matrix(self._model())
            if len(doc_ids):
                sims = mat @ self.emb.encode_query(query)
                for i in np.argsort(-sims):
                    d = doc_ids[doc_idx[i]]
                    if d not in sim_of:
                        sim_of[d] = float(sims[i])
                        best_chunk[d] = int(chunk_ids[i])
                ranks["vector"] = [d for d, s in sim_of.items() if s >= min_sim][:80]
        if mode != "vector":
            fts = []
            for chunk_id, d in self.index.fts(expanded):
                if d in fts:
                    continue
                # word hits must still be roughly on topic (unless vectors are off)
                if mode == "keyword" or sim_of.get(d, -1) >= min_sim - 0.06 or d in alias_of:
                    fts.append(d)
                    best_chunk.setdefault(d, chunk_id)
            ranks["bm25"] = fts
        return ranks, sim_of, best_chunk, alias_of

    def _view(self, row: dict, info: dict) -> dict[str, Any]:
        chunk_id = info.get("chunk")
        snippet = self.index.chunk_text(chunk_id) if chunk_id else row["body"]
        return {"id": row["id"], "title": row["title"], "category": row["category"], "kind": row["kind"],
                "project": row["project"], "status": row["status"], "confidence": row["confidence"],
                "scope": SCOPES[row["path"].startswith(PERSONAL)], "path": row["path"], "updated_at": row["updated_at"], "content": snippet,
                **{k: v for k, v in info.items() if k in ("rrf", "sim", "matched_by", "alias") and v is not None},
                "relations": [{"type": r["relation_type"], "id": r["other"], "direction": r["direction"]}
                              for r in self.index.relations_of(row["id"])][:6]}

    def _warnings(self, ids: list[str]) -> list[str]:
        out = []
        for d in ids:
            for r in self.index.relations_of(d):
                if r["relation_type"] == "contradicts":
                    out.append(f"{d[:8]} contradicts {r['other'][:8]}: {r['note'] or 'see knowledge_conflicts'}")
                elif r["relation_type"] == "supersedes" and r["direction"] == "in":
                    out.append(f"{d[:8]} is superseded by {r['other'][:8]}")
        open_claims = self._claim_candidates(doc_ids=ids)
        out += [f"open claim conflict {c['a']['document'][:8]} vs {c['b']['document'][:8]}: {c['explanation']}"
                for c in open_claims[:3]]
        return list(dict.fromkeys(out))

    def explain(self, query: str, ref: str) -> dict[str, Any]:
        """Why a document is (or is not) found for a query: rank and score per retrieval method."""
        doc_id = self.resolve(ref)
        with self.lock:
            ranks, sim_of, best_chunk, alias_of = self._rank(query, "hybrid", -1.0)
        row = self.index.get(doc_id)
        per = {}
        for method, ranking in ranks.items():
            pos = ranking.index(doc_id) + 1 if doc_id in ranking else None
            per[method] = {"rank": pos, "rrf_part": round(1 / (config.RRF_K + pos), 5) if pos else 0}
        return {"id": doc_id, "title": row["title"], "status": row["status"], "methods": per,
                "cosine_best_chunk": round(sim_of.get(doc_id, 0.0), 3), "min_sim": config.MIN_SIM,
                "alias_matched": alias_of.get(doc_id), "aliases": row["aliases"],
                "best_chunk": self.index.chunk_text(best_chunk[doc_id]) if doc_id in best_chunk else None,
                "filtered_out_by_status": row["status"] != "active"}

    def related(self, ref: str, limit: int = 10) -> dict[str, Any]:
        doc_id = self.resolve(ref)
        stored = [_rel_view(r, self.index.get(r["other"])) for r in self.index.relations_of(doc_id)]
        head = self.index.head_vector(doc_id)
        known = {s["id"] for s in stored}
        similar = []
        if head is not None:
            for d, sim in self._nearest(head, exclude=doc_id, limit=limit, floor=config.MIN_SIM + 0.06):
                row = self.index.get(d)
                if d not in known and row and row["status"] == "active":
                    similar.append({"id": d, "title": row["title"], "similarity": round(sim, 3)})
        return {"id": doc_id, "relations": stored, "similar": similar[:limit]}

    def duplicates(self, ref: str | None = None, threshold: float = config.REVIEW_SIM,
                   limit: int = 30) -> list[dict[str, Any]]:
        """Exact (same SHA-256 of normalized content) and semantic (head-chunk cosine >= threshold) duplicates.
        Pairs already judged 'not_duplicate' are left out."""
        out: list[dict[str, Any]] = []
        rows = self.index.conn.execute(
            "SELECT content_hash, group_concat(id) FROM documents WHERE status = 'active' "
            "GROUP BY content_hash HAVING count(*) > 1").fetchall()
        for _, ids in rows:
            ids = ids.split(",")
            if ref is None or self.resolve(ref) in ids:
                out.append({"kind": "exact", "ids": ids, "similarity": 1.0})
        _, doc_idx, doc_ids, mat = self.index.matrix(self._model())
        heads = [i for i in range(len(doc_idx)) if i == 0 or doc_idx[i] != doc_idx[i - 1]]
        if heads:
            hmat, hdocs = mat[heads], [doc_ids[doc_idx[i]] for i in heads]
            active = {r[0] for r in self.index.conn.execute("SELECT id FROM documents WHERE status = 'active'")}
            sources = [hdocs.index(self.resolve(ref))] if ref else range(len(hdocs))
            for i in sources:
                sims = hmat @ hmat[i]
                for j in np.nonzero(sims >= threshold)[0]:
                    a, b = hdocs[i], hdocs[int(j)]
                    if a == b or (ref is None and int(j) < i) or a not in active or b not in active:
                        continue
                    v = self.index.verdict(_pair(a, b))
                    if v and v["verdict"] == "not_duplicate":
                        continue
                    out.append({"kind": "semantic", "ids": [a, b], "similarity": round(float(sims[j]), 3),
                                "titles": [self.index.get(a)["title"], self.index.get(b)["title"]],
                                "verdict": v["verdict"] if v else None})
        out.sort(key=lambda x: -x["similarity"])
        return out[:limit]

    # ================= sync and health =================

    def sync(self, direction: str = "both", reindex: bool = False) -> dict[str, Any]:
        if direction not in ("pull", "push", "both"):
            raise ValueError("direction is pull, push or both")
        with self.lock:
            res: SyncResult = self.repo.sync(pull=direction != "push", push=direction != "pull")
            stats = (self.rebuild() if reindex
                     else self.refresh([p for _, p in res.pulled]) if res.pulled else {"indexed": 0})
            if res.pulled:
                self._load_logs()
            self.index.meta_set("last_sync_at", utcnow())
            self.index.meta_set("last_sync_error", res.error)
            return {"remote": res.remote, "pulled_files": len(res.pulled), "pushed_commits": res.pushed,
                    "conflicts": res.conflicts, "index": stats, "error": res.error}

    def poll(self) -> dict[str, Any] | None:
        """Background tick: sync only if the remote moved or local commits wait; otherwise nothing but one
        `git ls-remote`. Returns the sync result when one ran."""
        if not self.repo.has_origin():
            return None
        try:
            moved = self.repo.remote_moved()
        except (GitError, OSError) as e:
            self.index.meta_set("last_sync_error", str(e)[:300])
            return {"error": str(e)}
        if moved or self.repo.ahead():
            return self.sync("both" if config.AUTO_PUSH else "pull")
        return None

    def health(self) -> dict[str, Any]:
        counts = self.index.counts()
        try:
            ahead = self.repo.ahead()
        except (GitError, OSError, ValueError) as e:   # health must answer even when git is broken
            ahead = f"error: {e}"
        return {
            **counts,
            "repository": str(self.repo.root), "remote": self.repo.remote_url(), "head": self.repo.head(),
            "indexed_commit": self.index.meta_get("indexed_commit"), "unpushed_commits": ahead,
            "last_sync_at": self.index.meta_get("last_sync_at"), "last_sync_error": self.index.meta_get("last_sync_error"),
            "open_sync_conflicts": sum(s["status"] == "open" for s in self._sync_conflicts()),
            "embedding_model": self.emb.get_model_id(), "vectors_of_other_models": self.index.stale_vectors(self._model()),
            "integrity": self.index.integrity(),
        }

    def categories(self) -> dict[str, int]:
        return self.index.counts()["by_category"]

    def manifest(self) -> list[dict[str, Any]]:
        return [{"id": r[0], "path": r[1], "title": r[2], "content_hash": r[3], "status": r[4]} for r in
                self.index.conn.execute("SELECT id, path, title, content_hash, status FROM documents ORDER BY path")]

    def inject(self, prompt: str, project: str | None, session: str | None, budget_tokens: int = 220) -> str:
        """Documents to put silently next to a user prompt: only confident matches, each once per session."""
        seen = self.index.injected(session) if session else set()
        hits = self.search(prompt[:2000], project=norm_project(project), top_k=4, min_sim=config.INJECT_SIM,
                           exclude=seen, include_conflicts=False)["results"]
        hits = [h for h in hits if h.get("sim", 0) >= config.INJECT_SIM]
        if not hits:
            return ""
        if session:
            self.index.mark_injected(session, [h["id"] for h in hits], utcnow())
        return pack(hits, budget_tokens)


# ================= formatting =================

CHARS_PER_TOKEN = 3.2   # mixed Russian / English


def _json(text: str | None) -> dict:
    try:
        return json.loads(text) if text else {}
    except ValueError:
        return {}


def _record_docs(r: dict, index: Index) -> list[str]:
    """Documents a log record names (a verdict on two claims names their documents)."""
    ids = [r[k] for k in ("document_id", "source", "target") if r.get(k)]
    for part in (r.get("pair") or "").split(":"):
        row = index.get(part) if len(part) > 16 else None
        if row:
            ids.append(row["id"])
        else:
            claim = index.claim(part) if part else None
            if claim:
                ids.append(claim["document_id"])
    return ids


def _as_list(v: list[str] | str | None) -> list[str]:
    if not v:
        return []
    return [x.strip() for x in (v.split(",") if isinstance(v, str) else v) if x and x.strip()]


def _in_categories(category: str, cats: list[str]) -> bool:
    return any(category == c or category.startswith(c.rstrip("/") + "/") for c in cats)


def _parse_ts(ts: str) -> datetime:
    try:
        dt = datetime.fromisoformat(ts)
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return datetime.now(UTC)


def _claim_view(c: dict, doc: dict) -> dict[str, Any]:
    return {"claim": c["id"], "document": c["document_id"], "title": doc["title"], "subject": c["subject"],
            "predicate": c["predicate"], "value": c["value"], "conditions": _json(c["conditions_json"]),
            "evidence": c["evidence"], "source_type": doc["source_type"], "confidence": doc["confidence"]}


def _rel_view(r: dict, other: dict | None) -> dict[str, Any]:
    return {"type": r["relation_type"], "direction": r["direction"], "id": r["other"],
            "title": other["title"] if other else "(missing)", "confidence": r["confidence"], "origin": r["origin"],
            "note": r["note"]}


def line(r: dict[str, Any]) -> str:
    """`id8 kind·project [category] title: text (date)` - one result per line."""
    where = "·".join(filter(None, [r["kind"] if r["kind"] not in ("fact", "note") else "", r.get("project"),
                                   "personal" if r.get("scope") == "personal" else ""]))
    head = r["id"][:8] + (f" {where}" if where else "") + f" [{r['category']}]"
    if r.get("status") and r["status"] != "active":
        head += f" ({r['status']})"
    rels = [f"{x['type']}→{x['id'][:8]}" for x in r.get("relations", []) if x["type"] != "related"][:2]
    text = " ".join(r["content"].split())
    return f"{head} {r['title']}: {text} ({r['updated_at'][:10]})" + (f" {{{', '.join(rels)}}}" if rels else "")


def pack(items: list[dict[str, Any]], budget_tokens: int) -> str:
    """One line per document, best first, cut to the budget; the rest is named by id so it can be fetched."""
    budget = int(budget_tokens * CHARS_PER_TOKEN)
    lines, used = [], 0
    for n, r in enumerate(items):
        s = line(r)
        room = budget - used
        if len(s) > room:
            if room > 120:
                lines.append(s[: room - 1] + "…")
                n += 1
            rest = items[n:]
            if rest:
                lines.append(f"(+{len(rest)}: " + ", ".join(r["id"][:8] for r in rest) + ")")
            break
        lines.append(s)
        used += len(s) + 1
    return "\n".join(lines)
