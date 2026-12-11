"""The knowledge repository: a git clone of the GitHub repo, the only source of truth.

Sync is fetch + three-way merge + push, never a force push. Append-only JSONL files merge as a union (.gitattributes),
so two machines adding relations never conflict. When both machines edited the same document and git cannot merge
it, the remote version stays in place and the local one is kept in reports/conflicts/ with a conflict record: nothing
is lost and nothing is decided silently.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

from memory_mcp import config
from memory_mcp.documents import utcnow

log = logging.getLogger(__name__)

PERSONAL = "personal/"   # the user's own notes: same layout, kept in this folder, never committed or pushed

SKELETON = {
    ".gitattributes": "*.jsonl merge=union\n",
    ".gitignore": "*.db\n*.db-*\n.cache/\n__pycache__/\n",
    "relations/document-relations.jsonl": "",
    "relations/claims.jsonl": "",
    "relations/verdicts.jsonl": "",
    "reports/conflicts/sync-conflicts.jsonl": "",
    "README.md": """# ML Knowledge Hub

Shared technical knowledge for ML work. One Markdown file per piece of knowledge under `knowledge/<category>/`,
YAML front matter with a permanent `id` (UUID). Written and searched through the `memory` MCP server (`mem` CLI);
the local search index is rebuilt from this repository at any time.

- `relations/document-relations.jsonl`: links between documents (related, duplicate, contradicts, supersedes, ...)
- `relations/claims.jsonl`: single technical claims extracted from documents (subject, predicate, value, conditions)
- `relations/verdicts.jsonl`: how pairs of claims or documents were judged (compatible, contradiction, ...)
- `reports/`: sync conflicts and validation reports
""",
}


class GitError(RuntimeError):
    pass


@dataclass
class SyncResult:
    pulled: list[tuple[str, str]] = field(default_factory=list)   # (status letter, path) changed by the merge
    conflicts: list[dict] = field(default_factory=list)
    pushed: int = 0
    remote: bool = True
    error: str | None = None


class KnowledgeRepo:
    def __init__(self, root: Path = config.REPO_DIR, remote: str | None = config.GITHUB_REPO,
                 branch: str = config.BRANCH):
        self.root = Path(root)
        self.remote = remote or None
        self.branch = branch
        self.lock = threading.RLock()

    # ---------- git ----------

    def git(self, *args: str, check: bool = True) -> str:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_EDITOR": "true", "LC_ALL": "C"}
        r = subprocess.run(["git", "-c", "core.quotePath=false", "-C", str(self.root), *args], capture_output=True,
                           text=True, env=env,
                           timeout=120, check=False)
        if check and r.returncode:
            raise GitError(f"git {args[0]}: {(r.stderr or r.stdout).strip()[:500]}")
        return r.stdout.strip()

    def remote_url(self) -> str | None:
        if not self.remote:
            return None
        if "://" in self.remote or self.remote.startswith(("git@", "/")):
            return self.remote
        return f"https://github.com/{self.remote}.git"

    def head(self) -> str | None:
        out = self.git("rev-parse", "--verify", "-q", "HEAD", check=False)
        return out or None

    def has_origin(self) -> bool:
        return bool(self.git("remote", check=False))

    def _remote_ref(self) -> str | None:
        ref = f"origin/{self.branch}"
        return ref if self.git("rev-parse", "--verify", "-q", ref, check=False) else None

    # ---------- setup ----------

    def ensure(self) -> None:
        """Clone (or init) the repository and lay out the skeleton. Works offline: without the network a local
        repository is made and connected to the remote; the first sync merges the histories."""
        with self.lock:
            if not (self.root / ".git").exists():
                self.root.parent.mkdir(parents=True, exist_ok=True)
                url = self.remote_url()
                cloned = False
                if url and not (self.root.exists() and any(self.root.iterdir())):
                    r = subprocess.run(["git", "clone", "-q", url, str(self.root)], capture_output=True, text=True,
                                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=300, check=False)
                    cloned = r.returncode == 0
                    if not cloned:
                        log.warning("clone of %s failed, starting a local repository: %s", url, r.stderr.strip())
                if not cloned:
                    self.root.mkdir(parents=True, exist_ok=True)
                    self.git("init", "-q", "-b", self.branch)
                    if url:
                        self.git("remote", "add", "origin", url)
            self.git("config", "user.name", config.AUTHOR)
            self.git("config", "user.email", f"{config.AUTHOR.replace('@', '.')}@users.noreply.local")
            self.git("config", "pull.rebase", "false")
            if self.git("symbolic-ref", "--short", "HEAD", check=False) != self.branch and self.head() is None:
                self.git("symbolic-ref", "HEAD", f"refs/heads/{self.branch}")
            made = []
            for rel, text in SKELETON.items():
                path = self.root / rel
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(text)
                    made.append(rel)
            (self.root / "knowledge").mkdir(exist_ok=True)
            self._exclude_personal()
            if made:
                self.commit(made, "init knowledge repository layout")

    def _exclude_personal(self) -> None:
        exclude = self.root / ".git" / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        lines = exclude.read_text().splitlines() if exclude.exists() else []
        if f"/{PERSONAL}" not in lines:
            exclude.write_text("\n".join([*lines, f"/{PERSONAL}"]) + "\n")

    # ---------- files ----------

    def path(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError(f"path outside the repository: {rel}")
        return p

    def read(self, rel: str) -> str:
        return self.path(rel).read_text(encoding="utf-8")

    def write(self, rel: str, text: str) -> None:
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(p)

    def move(self, old: str, new: str) -> None:
        self.path(new).parent.mkdir(parents=True, exist_ok=True)
        if not new.startswith(PERSONAL) and self.git("ls-files", "--", old):
            self.git("mv", "-f", "--", old, new)
        else:
            self.path(old).replace(self.path(new))

    def append_jsonl(self, rel: str, record: dict) -> None:
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def read_jsonl(self, rel: str) -> list[dict]:
        p = self.path(rel)
        if not p.exists():
            return []
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    def markdown_files(self) -> list[str]:
        out = []
        for base in (self.root / "knowledge", self.root / PERSONAL / "knowledge"):
            if base.exists():
                out += [str(p.relative_to(self.root)) for p in base.rglob("*.md")]
        return sorted(out)

    def commit(self, paths: list[str], message: str) -> str | None:
        with self.lock:
            paths = [p for p in paths if not p.startswith(PERSONAL)]   # personal files never reach git
            tracked = set(self.git("ls-files", "--", *paths).splitlines()) if paths else set()
            paths = [p for p in paths if (self.root / p).exists() or p in tracked]   # a moved file is gone
            if paths:
                self.git("add", "-A", "--", *paths)
            if not self.git("diff", "--cached", "--name-only"):
                return None
            self.git("commit", "-q", "-m", message)
            return self.head()

    def changed(self, since: str | None) -> list[tuple[str, str]]:
        """(status, path) of files changed between `since` and HEAD; renames come as a delete plus an add."""
        if self.head() is None:
            return []
        if not since:
            return [("A", p) for p in self.git("ls-files").splitlines() if p]
        out = []
        for line in self.git("diff", "--name-status", "--no-renames", since, "HEAD").splitlines():
            status, _, path = line.partition("\t")
            out.append((status[:1], path))
        return out

    def remote_moved(self) -> bool:
        """One small network round trip (`git ls-remote`, no objects): did the remote branch change since the last
        fetch? Raises GitError when the remote cannot be reached."""
        line = self.git("ls-remote", "origin", f"refs/heads/{self.branch}")
        remote = line.split()[0] if line else None
        local = self.git("rev-parse", "--verify", "-q", f"origin/{self.branch}", check=False) or None
        return remote != local

    def ahead(self) -> int | None:
        """Commits not on the remote yet; None without a remote."""
        if not self.has_origin():
            return None
        ref = self._remote_ref()
        if self.head() is None:
            return 0
        if not ref:
            return int(self.git("rev-list", "--count", "HEAD"))
        return int(self.git("rev-list", "--count", f"{ref}..HEAD"))

    # ---------- sync ----------

    def sync(self, pull: bool = True, push: bool = True) -> SyncResult:
        with self.lock:
            if not self.has_origin():
                return SyncResult(remote=False)
            res = SyncResult()
            try:
                self.git("fetch", "-q", "origin")
                if pull:
                    self._merge(res)
                if push and self.ahead():
                    res.pushed = self._push(res)
            except (GitError, subprocess.TimeoutExpired) as e:
                res.error = str(e)
                log.warning("sync failed: %s", e)
            return res

    def _merge(self, res: SyncResult) -> None:
        ref = self._remote_ref()
        if not ref:
            return
        before = self.head()
        r = subprocess.run(["git", "-C", str(self.root), "merge", "--no-edit", "--allow-unrelated-histories",
                            "-m", f"sync: merge {ref}", ref], capture_output=True, text=True, timeout=120,
                           env={**os.environ, "GIT_EDITOR": "true", "LC_ALL": "C"}, check=False)
        if r.returncode:
            unmerged = [p for p in self.git("diff", "--name-only", "--diff-filter=U").splitlines() if p]
            if not unmerged:
                self.git("merge", "--abort", check=False)
                raise GitError(f"merge: {(r.stderr or r.stdout).strip()[:500]}")
            res.conflicts = [self._keep_both(p) for p in unmerged]
            self.git("add", "-A")
            self.git("commit", "-q", "--no-edit", "-m", f"sync: merge {ref}, {len(unmerged)} conflict(s) kept")
        res.pulled += self.changed(before) if before else self.changed(None)

    def _keep_both(self, rel: str) -> dict:
        """Remote version stays at the path; the local one is saved next to the conflict report."""
        stamp = utcnow().replace(":", "")
        ours = self.git("show", f":2:{rel}", check=False)
        theirs = self.git("show", f":3:{rel}", check=False)
        saved = f"reports/conflicts/{stamp}-{Path(rel).name}"
        if ours:
            self.write(saved, ours + "\n")
        if theirs:
            self.write(rel, theirs + "\n")
        else:                                 # deleted remotely, edited here: keep the local edit
            self.write(rel, ours + "\n")
        record = {"at": stamp, "path": rel, "local_copy": saved if ours else None, "by": config.AUTHOR,
                  "kind": "sync", "status": "open"}
        self.append_jsonl("reports/conflicts/sync-conflicts.jsonl", record)
        return record

    def _push(self, res: SyncResult) -> int:
        n = self.ahead()
        for _ in range(2):
            r = subprocess.run(["git", "-C", str(self.root), "push", "-q", "origin", f"HEAD:{self.branch}"],
                               capture_output=True, text=True, timeout=120, check=False,
                               env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
            if not r.returncode:
                self.git("fetch", "-q", "origin")
                return n
            if "rejected" not in r.stderr and "fetch first" not in r.stderr:
                raise GitError(f"push: {r.stderr.strip()[:500]}")
            self.git("fetch", "-q", "origin")   # someone pushed meanwhile: merge their work, then try again
            self._merge(res)
            n = self.ahead()
        raise GitError("push rejected twice: the remote keeps moving, try again")
