"""One piece of knowledge = one Markdown file with YAML front matter. Parsing, writing, hashing, chunking.

The `id` (UUID) never changes, so a file can be renamed or moved between categories without losing its relations.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
import uuid
from datetime import UTC, datetime
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

from memory_mcp import config

SCHEMA_VERSION = 1
FRONT = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.DOTALL)


def utcnow() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def slug(text: str, limit: int = 60) -> str:
    """'LoRA Network Dimension' -> 'lora-network-dimension'; Cyrillic is kept, punctuation dropped."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w]+", "-", text, flags=re.UNICODE).strip("-_")
    return text[:limit].rstrip("-") or "note"


def norm_alias(text: str) -> str:
    """'Network_Dim' / 'network dim' / 'network-dim' -> 'network dim'."""
    return " ".join(re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", text).lower()).split())


def norm_project(project: str | None) -> str | None:
    """'/home/u/code/my-app' and 'My-App' are the same project: 'my-app'."""
    if not project or not project.strip():
        return None
    name = project.strip().rstrip("/").rsplit("/", 1)[-1]
    return name.lower() or None


def _str_list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        v = v.split(",")
    return list(dict.fromkeys(str(x).strip() for x in v if str(x).strip()))


class Document(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str
    category: str = "general"
    kind: str = "fact"
    project: str | None = None
    tags: list[str] = []
    aliases: list[str] = []
    author: str = config.AUTHOR
    created_at: str = Field(default_factory=utcnow)
    updated_at: str = Field(default_factory=utcnow)
    status: str = "active"
    source_type: str = "agent"
    source_reference: str | None = None
    confidence: str = "unverified"
    importance: int = 2
    related: list[str] = []
    supersedes: list[str] = []
    schema_version: int = SCHEMA_VERSION
    body: str = ""

    @field_validator("tags", "aliases", "related", "supersedes", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        return _str_list(v)

    @field_validator("title")
    @classmethod
    def _title(cls, v: str) -> str:
        v = " ".join(str(v).split())
        if not v:
            raise ValueError("title is empty")
        return v[:200]

    @field_validator("category")
    @classmethod
    def _category(cls, v: str | None) -> str:
        parts = [slug(p, 40) for p in str(v or "general").split("/") if p.strip()]
        return "/".join(parts[:3]) or "general"

    @field_validator("project", mode="before")
    @classmethod
    def _project(cls, v: str | None) -> str | None:
        return norm_project(v)

    @field_validator("kind")
    @classmethod
    def _kind(cls, v: str) -> str:
        return v if v in config.KINDS else "note"

    @field_validator("status")
    @classmethod
    def _status(cls, v: str) -> str:
        if v not in config.STATUSES:
            raise ValueError(f"status must be one of {', '.join(config.STATUSES)}")
        return v

    @field_validator("confidence")
    @classmethod
    def _confidence(cls, v: str) -> str:
        return v if v in config.CONFIDENCE else "unverified"

    @field_validator("importance")
    @classmethod
    def _importance(cls, v: int) -> int:
        return max(1, min(3, int(v)))

    @field_validator("created_at", "updated_at", mode="before")
    @classmethod
    def _date(cls, v: Any) -> str:
        if isinstance(v, datetime):
            return v.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        return str(v) if v else utcnow()

    # ---------- files ----------

    def filename(self) -> str:
        return f"{slug(self.title)}-{self.id[:8]}.md"

    def default_path(self) -> str:
        return f"knowledge/{self.category}/{self.filename()}"

    def meta(self) -> dict[str, Any]:
        return self.model_dump(exclude={"body"})

    def render(self) -> str:
        head = yaml.safe_dump(self.meta(), allow_unicode=True, sort_keys=False, width=120).strip()
        body = self.body.strip()
        if not body.lstrip().startswith("# "):
            body = f"# {self.title}\n\n{body}"
        return f"---\n{head}\n---\n\n{body}\n"

    def content_hash(self) -> str:
        return content_hash(self.title, self.body)

    def embed_text(self) -> str:
        """What the vector of the head chunk sees besides the body: kind, aliases and tags carry meaning."""
        label = KIND_LABEL.get(self.kind, "")
        extra = " ".join(filter(None, [label, ", ".join(self.aliases), ", ".join(self.tags)]))
        return extra


KIND_LABEL = {
    "rejected": "Отклонено пользователем (rejected)",
    "preference": "Предпочтение пользователя (preference)",
    "decision": "Решение (decision)",
    "result": "Результат замера (result, benchmark)",
    "howto": "Как сделать (howto)",
}


class ParseError(ValueError):
    pass


def parse(text: str) -> Document:
    m = FRONT.match(text.lstrip("﻿"))
    if not m:
        raise ParseError("no YAML front matter")
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as e:
        raise ParseError(f"bad YAML: {e}") from e
    if not isinstance(meta, dict) or not meta.get("id"):
        raise ParseError("front matter without id")
    body = m.group(2).strip()
    meta.setdefault("title", _heading(body) or "untitled")
    known = set(Document.model_fields)
    try:
        return Document(**{k: v for k, v in meta.items() if k in known}, body=body)
    except ValueError as e:
        raise ParseError(str(e)) from e


def _heading(body: str) -> str | None:
    m = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
    return m.group(1).strip() if m else None


def strip_title(title: str, body: str) -> str:
    """The body without its leading '# title' line (the title is stored separately)."""
    lines = body.strip().splitlines()
    if lines and lines[0].startswith("# ") and lines[0][2:].strip() == title:
        lines = lines[1:]
    return "\n".join(lines).strip()


def normalize_content(text: str) -> str:
    """Conservative: line endings, trailing spaces and blank-line runs only; code and punctuation stay."""
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n"))
    lines = [ln.rstrip() for ln in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def content_hash(title: str, body: str) -> str:
    text = normalize_content(strip_title(title, body))
    return hashlib.sha256(f"{' '.join(title.split()).lower()}\n{text}".encode()).hexdigest()


def chunk(doc: Document, limit: int = config.CHUNK_CHARS) -> list[str]:
    """Split by headings, then by paragraphs up to `limit` characters. Each chunk starts with its section heading so
    it reads on its own. Short documents are one chunk."""
    body = strip_title(doc.title, doc.body)
    if len(body) <= limit:
        return [body or doc.title]
    sections, head, buf = [], "", []
    for ln in body.splitlines():
        if re.match(r"^#{2,6}\s", ln):
            if buf:
                sections.append((head, "\n".join(buf).strip()))
            head, buf = ln.lstrip("#").strip(), []
        else:
            buf.append(ln)
    if buf:
        sections.append((head, "\n".join(buf).strip()))
    out: list[str] = []
    for head, text in sections:
        prefix = f"{head}: " if head else ""
        cur = ""
        for para in re.split(r"\n\s*\n", text):
            if cur and len(cur) + len(para) + 2 > limit:
                out.append(prefix + cur)
                cur = ""
            cur = f"{cur}\n\n{para}" if cur else para
            while len(cur) > limit:
                out.append(prefix + cur[:limit])
                cur = cur[limit:]
        if cur.strip():
            out.append(prefix + cur)
    return [c for c in out if c.strip()] or [doc.title]
