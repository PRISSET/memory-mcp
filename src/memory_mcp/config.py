"""Paths and tunables. Everything can be overridden with MEM_* environment variables.

Secrets are never read from here: git talks to GitHub through the system credential helper (`gh auth git-credential`).
"""

from __future__ import annotations

import getpass
import os
import socket
from pathlib import Path

CONFIG_FILE = Path(os.environ.get("MEM_CONFIG", str(Path.home() / ".config/memory-mcp/config.env")))


def _read_file(path: Path) -> dict[str, str]:
    """KEY=value lines written by `mem install`; the environment wins over the file."""
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                out[key.strip()] = value.strip()
    return out


_FILE = _read_file(CONFIG_FILE)


def _env(name: str, default: str) -> str:
    key = f"MEM_{name}"
    return os.environ.get(key, _FILE.get(key, default))


DATA_DIR = Path(_env("DATA_DIR", str(Path.home() / ".local/share/memory-mcp")))
DB_PATH = DATA_DIR / "knowledge.db"            # local index: rebuilt from the repository at any time
LEGACY_DB = DATA_DIR / "memory.db"             # v1 flat memories, read once by `mem migrate`
REPO_DIR = Path(_env("REPO_DIR", str(DATA_DIR / "knowledge")))   # git clone: the source of truth

GITHUB_REPO = _env("GITHUB_REPO", "")         # owner/name or a git URL; empty -> local git only
BRANCH = _env("BRANCH", "main")
AUTHOR = _env("AUTHOR", f"{getpass.getuser()}@{socket.gethostname()}")
# Background sync: a cheap `git ls-remote` probe; fetch/merge/push run only when something changed on either side.
SYNC_ACTIVE_INTERVAL = float(_env("SYNC_ACTIVE_INTERVAL", "5"))   # seconds, while agents use the server
SYNC_IDLE_INTERVAL = float(_env("SYNC_IDLE_INTERVAL", "300"))     # seconds, when nobody asked for a while
ACTIVE_WINDOW = float(_env("ACTIVE_WINDOW", "600"))               # "active" = a request within this many seconds
PUSH_DELAY = float(_env("PUSH_DELAY", "2"))                       # a burst of writes goes up as one push
AUTO_PUSH = _env("AUTO_PUSH", "1") == "1"

HOST = "127.0.0.1"
PORT = int(_env("PORT", "7377"))
URL = f"http://{HOST}:{PORT}"

MODEL_REPO = _env("MODEL_REPO", "onnx-community/embeddinggemma-2-ONNX")
MODEL_FILE = _env("MODEL_FILE", "onnx/model_quantized.onnx")   # INT8: cosine 0.9999 to FP32, 330 MB RAM
DIM = int(_env("DIM", "768"))                                  # Matryoshka: 768 / 512 / 256 / 128
THREADS = int(_env("THREADS", "4"))
MODEL_IDLE_UNLOAD = float(_env("MODEL_IDLE_UNLOAD", "600"))    # seconds without requests -> free the model RAM
PIPELINE_VERSION = "2"   # chunking + embedded-text recipe; a change re-embeds everything

# EmbeddingGemma similarities sit around 0.6 for unrelated short texts, so the floors are above that.
MIN_SIM = float(_env("MIN_SIM", "0.64"))          # weaker vector matches are not hits (unless words match)
INJECT_SIM = float(_env("INJECT_SIM", "0.70"))    # auto-injection into prompts needs a confident match
DUP_SIM = float(_env("DUP_SIM", "0.97"))          # probable semantic duplicate: add is refused without force
REVIEW_SIM = float(_env("REVIEW_SIM", "0.90"))    # duplicate candidate: added, marked for review
RELATED_SIM = float(_env("RELATED_SIM", "0.80"))  # topical link: a 'related' relation is suggested

RRF_K = int(_env("RRF_K", "60"))
CHUNK_CHARS = int(_env("CHUNK_CHARS", "1200"))
MAX_CONTENT_CHARS = int(_env("MAX_CONTENT_CHARS", "60000"))   # bigger MCP inputs are refused

# Comma-separated process names (AI agents and editors): the server lives while any of them runs and exits after
# EXIT_GRACE idle seconds once all are gone (the systemd socket starts it again on the next request).
# Empty -> the server stays up once started.
WATCH_PROCESS = _env("WATCH_PROCESS", "")
AI_CLIENTS = ("claude", "agy", "antigravity", "opencode", "codex", "gemini", "qwen", "crush", "aider", "goose", "amp",
              "cursor", "code", "code-oss", "codium", "windsurf", "zed", "zeditor", "kiro", "trae", "void")
EXIT_GRACE = float(_env("EXIT_GRACE", "90"))

KINDS = ("fact", "decision", "preference", "rejected", "result", "howto", "note")
STATUSES = ("active", "archived", "superseded", "needs_review")
CONFIDENCE = ("unverified", "verified", "disputed")
SOURCE_TYPES = ("experiment", "documentation", "paper", "issue", "conversation", "agent", "manual", "migration")


def process_running(names: str) -> bool:
    """Is any of these comma-separated process names running?"""
    wanted = {n.strip() for n in names.split(",") if n.strip()}
    for comm in Path("/proc").glob("[0-9]*/comm"):
        try:
            if comm.read_text().strip() in wanted:
                return True
        except OSError:
            continue
    return False
