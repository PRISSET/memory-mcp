"""`mem`: the knowledge base from the terminal. Talks to the running server (systemd starts it on demand); without
the server it opens the repository and the index itself."""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from memory_mcp import config

app = typer.Typer(help="ML Knowledge Hub: общая база знаний агентов (поиск, запись, синхронизация с GitHub).",
                  no_args_is_help=True, add_completion=False)
con = Console()
KIND_COLOR = {"rejected": "red", "decision": "magenta", "preference": "cyan", "result": "green",
              "howto": "yellow", "fact": "white", "note": "dim"}


# ---------- access: HTTP first, the repository + index in-process as fallback ----------

class Api:
    def __init__(self) -> None:
        self._local = None

    def _http(self, method: str, path: str, body: dict | None = None) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(config.URL + path, data, {"Content-Type": "application/json"}, method=method)
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)

    def svc(self):
        if self._local is None:
            from memory_mcp.service import KnowledgeService
            self._local = KnowledgeService()
            self._local.start()
        return self._local

    def call(self, method: str, path: str, body: dict | None = None, local=None) -> Any:
        try:
            return self._http(method, path, body)
        except urllib.error.HTTPError as e:
            con.print(f"[red]{json.load(e).get('error', e)}[/]")
            raise typer.Exit(1) from None
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            return self._local_call(local)

    def _local_call(self, local) -> Any:
        from memory_mcp.service import NotFound
        try:
            return json.loads(json.dumps(local(self.svc()), default=str))
        except (NotFound, ValueError) as e:
            con.print(f"[red]{e.args[0] if e.args else e}[/]")
            raise typer.Exit(1) from None


api = Api()


def _q(**params: Any) -> str:
    return urllib.parse.urlencode({k: v for k, v in params.items() if v not in (None, "", False)})


def _table(items: list[dict], show_score: bool = False) -> None:
    if not items:
        con.print("[dim]ничего[/]")
        return
    t = Table(show_header=True, header_style="bold", box=None, pad_edge=False, expand=True)
    t.add_column("id", style="bold", no_wrap=True)
    t.add_column("тип", no_wrap=True)
    t.add_column("категория / проект", style="blue", no_wrap=True)
    t.add_column("знание", ratio=1)
    t.add_column("дата", style="dim", no_wrap=True)
    if show_score:
        t.add_column("sim", justify="right", style="dim")
    for d in items:
        text = d.get("content") or d.get("body") or ""
        text = f"[bold]{d['title']}[/] · " + " ".join(text.split())[:300]
        if d.get("status", "active") != "active":
            text = f"[dim]({d['status']})[/] " + text
        stars = "★" if d.get("importance") == 3 else ""
        where = d["category"] + (f" · {d['project']}" if d.get("project") else "")
        row = [d["id"][:8], f"[{KIND_COLOR.get(d['kind'], 'white')}]{d['kind']}[/]{stars}", where, text,
               d["updated_at"][:10]]
        if show_score:
            row.append(f"{d.get('sim', 0):.2f}")
        t.add_row(*row)
    con.print(t)


def _dump(obj: Any) -> None:
    con.print_json(json.dumps(obj, ensure_ascii=False, default=str))


# ---------- everyday commands ----------

@app.command("s")
@app.command()
def search(query: list[str], category: str = typer.Option(None, "-c"), project: str = typer.Option(None, "-p"),
           kind: str = typer.Option(None, "-k"), limit: int = typer.Option(10, "-n"),
           archived: bool = typer.Option(False, "--all", help="и архивные")) -> None:
    """Найти по смыслу, словам и синонимам (алиас: s)."""
    q = " ".join(query)
    status = "active,archived,superseded,needs_review" if archived else None
    r = api.call("GET", "/api/docs?" + _q(q=q, category=category, project=project, kind=kind, limit=limit,
                                          status=status), None,
                 lambda s: s.search(q, category=category, project=project, kind=kind, top_k=limit, status=status))
    _table(r["results"], show_score=True)
    for w in r.get("warnings", []):
        con.print(f"[yellow]! {w}[/]")


@app.command()
def ls(category: str = typer.Option(None, "-c"), project: str = typer.Option(None, "-p"),
       kind: str = typer.Option(None, "-k"), status: str = typer.Option("active", "--status"),
       limit: int = typer.Option(30, "-n")) -> None:
    """Список: важные и свежие сверху."""
    items = api.call("GET", "/api/docs?" + _q(category=category, project=project, kind=kind, status=status,
                                              limit=limit), None,
                     lambda s: s.list(category=category, project=project, kind=kind, status=status, limit=limit))
    _table(items)


@app.command()
def show(ref: str, raw: bool = typer.Option(False, "--raw", help="JSON целиком")) -> None:
    """Показать документ, его связи и claims."""
    d = api.call("GET", f"/api/docs/{urllib.parse.quote(ref, safe='')}", None, lambda s: s.get(ref))
    if raw:
        _dump(d)
        return
    con.print(f"[bold]{d['title']}[/]  [dim]{d['id']}  {d['path']}[/]")
    con.print(f"[{KIND_COLOR.get(d['kind'], 'white')}]{d['kind']}[/] · {d['category']} · {d['status']} · "
              f"{d['confidence']} · {d.get('project') or 'общее'} · {d['author']} · {d['updated_at']}")
    if d["aliases"]:
        con.print("[dim]aliases:[/] " + ", ".join(d["aliases"]))
    if d["tags"]:
        con.print("[dim]tags:[/] " + ", ".join(d["tags"]))
    con.print(Markdown(d["body"]))
    for r in d["relations"]:
        con.print(f"[blue]{r['type']}[/] {'→' if r['direction'] == 'out' else '←'} {r['id'][:8]} {r['title']}"
                  + (f" [dim]({r['note']})[/]" if r.get("note") else ""))
    for c in d["claims"]:
        con.print(f"[green]claim[/] {c['subject']} · {c['predicate']} = {c['value']} {c['conditions'] or ''}")


@app.command()
def add(title: str, text: str = typer.Argument(None, help="текст; '-' = stdin; пусто = $EDITOR"),
        category: str = typer.Option("general", "-c"), kind: str = typer.Option("fact", "-k"),
        project: str = typer.Option(None, "-p"), tags: str = typer.Option(None, "--tags"),
        aliases: str = typer.Option(None, "-a", "--aliases", help="через запятую"),
        importance: int = typer.Option(2, "-i", min=1, max=3), force: bool = typer.Option(False, "--force")) -> None:
    """Добавить знание."""
    if text == "-":
        text = sys.stdin.read()
    elif text is None:
        text = _editor("")
    body = {"title": title, "content": text, "category": category, "kind": kind, "project": project,
            "tags": tags, "aliases": aliases, "importance": importance, "source_type": "manual", "force": force}
    r = api.call("POST", "/api/docs", body, lambda s: s.add(**body))
    if r["status"] != "created":
        con.print(f"[yellow]{r['status']}[/] {r['duplicate_of'][:8]}: {r['message']}")
        return
    con.print(f"[green]добавлено[/] {r['id'][:8]}  [dim]{r['path']}[/]")
    for x in r.get("review", []):
        con.print(f"[yellow]похоже на {x['id'][:8]} ({x['similarity']}): {x['title']}[/]")


def _editor(text: str, suffix: str = ".md") -> str:
    with tempfile.NamedTemporaryFile("w+", suffix=suffix, delete=False) as f:
        f.write(text)
    subprocess.call([os.environ.get("EDITOR", "nano"), f.name])
    out = Path(f.name).read_text()
    os.unlink(f.name)
    return out


@app.command()
def edit(ref: str) -> None:
    """Открыть документ целиком (front matter + текст) в $EDITOR и сохранить правки."""
    from memory_mcp.documents import Document, parse, strip_title
    d = api.call("GET", f"/api/docs/{urllib.parse.quote(ref, safe='')}", None, lambda s: s.get(ref))
    fields = {k: v for k, v in d.items() if k in Document.model_fields}
    before = Document(**fields).render()
    after = _editor(before)
    if after == before:
        con.print("[dim]без изменений[/]")
        return
    new = parse(after)
    if new.id != d["id"]:
        con.print("[red]id менять нельзя[/]")
        raise typer.Exit(1)
    body = {"content": strip_title(new.title, new.body), "title": new.title, "category": new.category,
            "kind": new.kind, "tags": new.tags, "aliases": new.aliases, "project": new.project,
            "confidence": new.confidence, "importance": new.importance}
    api.call("PATCH", f"/api/docs/{d['id']}", body, lambda s: s.update(d["id"], **body))
    con.print(f"[yellow]обновлено[/] {d['id'][:8]}")


@app.command()
def archive(refs: list[str], reason: str = typer.Option(None, "-r"),
            by: str = typer.Option(None, "--by", help="id более нового документа")) -> None:
    """Архивировать (файл остаётся в репозитории, поиск его пропускает)."""
    for ref in refs:
        r = api.call("DELETE", f"/api/docs/{urllib.parse.quote(ref, safe='')}?" + _q(reason=reason, superseded_by=by),
                     None, lambda s, x=ref: s.archive(x, reason, by))
        con.print(f"[red]{r['status']}[/] {r['id'][:8]}")


@app.command()
def link(source: str, target: str, rtype: str = typer.Option("related", "-t"), note: str = typer.Option(None, "-m"),
         remove: bool = typer.Option(False, "--remove")) -> None:
    """Связать два документа (related, duplicate, contradicts, supersedes, depends_on, extends, references)."""
    body = {"source": source, "target": target, "type": rtype, "note": note, "remove": remove}
    r = api.call("POST", "/api/link", body, lambda s: s.link(source, target, rtype, note, remove))
    con.print(r["status"])


@app.command()
def sync(pull: bool = typer.Option(False, "--pull"), push: bool = typer.Option(False, "--push"),
         reindex: bool = typer.Option(False, "--reindex")) -> None:
    """Синхронизировать с GitHub (по умолчанию pull + push)."""
    direction = "pull" if pull and not push else "push" if push and not pull else "both"
    r = api.call("POST", "/api/sync", {"direction": direction, "reindex": reindex},
                 lambda s: s.sync(direction, reindex))
    if not r["remote"]:
        con.print("[yellow]remote не настроен: только локальный git[/]")
    con.print(f"получено файлов: {r['pulled_files']}, отправлено коммитов: {r['pushed_commits']}, "
              f"индекс: {r['index']}")
    for c in r["conflicts"]:
        con.print(f"[red]конфликт[/] {c['path']} → локальная версия в {c['local_copy']}")
    if r["error"]:
        con.print(f"[red]{r['error']}[/]")


@app.command()
def dups(ref: str = typer.Argument(None)) -> None:
    """Точные и смысловые дубликаты."""
    items = api.call("GET", "/api/duplicates?" + _q(id=ref), None, lambda s: s.duplicates(ref))
    for x in items:
        titles = " ⟷ ".join(x.get("titles") or [])
        con.print(f"[yellow]{x['kind']}[/] {x['similarity']:.3f} {' : '.join(i[:8] for i in x['ids'])} {titles}"
                  + (f" [dim]({x['verdict']})[/]" if x.get("verdict") else ""))
    if not items:
        con.print("[dim]нет[/]")


@app.command()
def conflicts(status: str = typer.Option("open", "--status", help="open|confirmed|all")) -> None:
    """Противоречия между claims и конфликты синхронизации."""
    items = api.call("GET", "/api/conflicts?" + _q(status=status), None, lambda s: s.conflicts(status, limit=50))
    for c in items:
        if c["kind"] == "sync":
            con.print(f"[red]sync[/] {c['pair']} [{c['status']}] локальная копия: {c.get('local_copy')}")
            continue
        a, b = c["a"], c["b"]
        con.print(f"[red]{c['rule']}[/] [dim]{c['pair']}[/] {c['explanation']}"
                  + (f" → [bold]{c['verdict']}[/]" if c.get("verdict") else ""))
        for side in (a, b):
            con.print(f"   {side['document'][:8]} {side['title']}: {side['subject']} · {side['predicate']} = "
                      f"{side['value']} {side['conditions'] or ''}")
    if not items:
        con.print("[dim]нет[/]")


@app.command()
def resolve(pair: str, verdict: str, explanation: str = typer.Option(None, "-m")) -> None:
    """Записать вердикт: compatible|contradiction|conditional|insufficient_evidence|duplicate|not_duplicate|
    keep_remote|keep_local."""
    body = {"pair": pair, "verdict": verdict, "explanation": explanation}
    r = api.call("POST", "/api/resolve", body, lambda s: s.resolve_conflict(pair, verdict, explanation))
    con.print(f"{r['status']}: {r['verdict']}")


@app.command()
def why(ref: str, query: list[str]) -> None:
    """Почему документ находится (или нет) по запросу."""
    q = " ".join(query)
    _dump(api.call("GET", "/api/explain?" + _q(q=q, id=ref), None, lambda s: s.explain(q, ref)))


@app.command()
def health() -> None:
    """Состояние индекса, репозитория, синхронизации и модели."""
    h = api.call("GET", "/api/health", None, lambda s: s.health())
    con.print(f"[bold]{h['documents']}[/] документов ({', '.join(f'{k} {v}' for k, v in h['by_status'].items())}), "
              f"{h['chunks']} чанков, {h['relations']} связей, {h['claims']} claims, индекс {h['db_mb']} МБ")
    con.print("категории: " + "  ".join(f"[blue]{k}[/] {n}" for k, n in h["by_category"].items()))
    con.print("типы:      " + "  ".join(f"[{KIND_COLOR.get(k, 'white')}]{k}[/] {n}" for k, n in h["by_kind"].items()))
    con.print(f"репозиторий: {h['repository']} → {h['remote'] or '[yellow]без remote[/]'}")
    unpushed = "—" if h["unpushed_commits"] is None else h["unpushed_commits"]
    con.print(f"HEAD {str(h['head'])[:10]}, не отправлено коммитов: {unpushed}, "
              f"последний sync: {h['last_sync_at'] or '—'}" + (f" [red]{h['last_sync_error']}[/]"
                                                                if h["last_sync_error"] else ""))
    con.print(f"[dim]модель {h['embedding_model']}; целостность {h['integrity']}; "
              f"открытых sync-конфликтов {h['open_sync_conflicts']}[/]")
    for e in h["index_errors"]:
        con.print(f"[red]ошибка индексации[/] {e['path']}: {e['error']}")


@app.command()
def rebuild() -> None:
    """Пересобрать локальный индекс из репозитория."""
    _dump(api.call("POST", "/api/rebuild", {}, lambda s: s.rebuild()))


@app.command()
def ui() -> None:
    """Открыть веб-панель."""
    webbrowser.open(config.URL)
    con.print(config.URL)


@app.command()
def serve() -> None:
    """Запустить сервер (обычно это делает systemd)."""
    from memory_mcp.server import main
    main()


# ---------- import ----------

TYPE_TO_KIND = {"user": "preference", "feedback": "preference", "project": "fact", "reference": "fact"}


def _category(kind: str, project: str | None) -> str:
    if project:
        return f"projects/{project}"
    return {"preference": "user/preferences", "rejected": "user/decisions", "decision": "user/decisions",
            "howto": "tools", "result": "benchmarks"}.get(kind, "general")


def _title(topic: str | None, text: str) -> str:
    if topic and topic.strip():
        return topic.strip()
    first = re.split(r"(?<=[.!?:])\s|\n", text.strip(), maxsplit=1)[0]
    return first[:80]


@app.command()
def migrate(dry_run: bool = typer.Option(False, "--dry-run")) -> None:
    """Перенести записи старой памяти (memory.db v1) в Markdown-документы."""
    if not config.LEGACY_DB.exists():
        con.print(f"[dim]нет {config.LEGACY_DB}[/]")
        return
    db = sqlite3.connect(f"file:{config.LEGACY_DB}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    rows = db.execute("SELECT * FROM memories WHERE deleted IS NULL ORDER BY id").fetchall()
    for m in rows:
        project = m["project"]
        body = {"title": _title(m["topic"], m["text"]), "content": m["text"], "kind": m["kind"],
                "category": _category(m["kind"], project), "project": project, "tags": m["tags"],
                "importance": m["importance"], "source_type": "migration", "source_reference": f"memory.db#{m['id']}"}
        if dry_run:
            con.print(f"#{m['id']} → [blue]{body['category']}[/] [bold]{body['title']}[/]")
            continue
        r = api.call("POST", "/api/docs", body, lambda s, b=body: s.add(**b))
        con.print(f"#{m['id']} → {r['status']} {(r.get('id') or r.get('duplicate_of', ''))[:8]} {body['title']}")
    con.print(f"[dim]{len(rows)} записей[/]")


def _parse_claude_memory(path: Path) -> dict | None:
    raw = path.read_text()
    m = re.match(r"---\n(.*?)\n---\n(.*)", raw, re.DOTALL)
    meta, body = (m.group(1), m.group(2)) if m else ("", raw)
    body = re.sub(r"\[\[([^\]]+)\]\]", r"\1", body).strip()
    if not body:
        return None
    get = lambda key: (re.search(rf"^\s*{key}:\s*(.+)$", meta, re.MULTILINE) or [None, None])[1]
    folder = path.parent.parent.name               # -home-user-Documents-my-app
    project = re.sub(r"^-home-[^-]+(-Documents)?-?", "", folder) or None
    kind = TYPE_TO_KIND.get((get("type") or "").strip(), "fact")
    return {"title": (get("name") or path.stem).strip(), "content": body, "kind": kind, "project": project,
            "category": _category(kind, project), "source_type": "migration", "source_reference": str(path)}


@app.command("import-claude")
def import_claude(dry_run: bool = typer.Option(False, "--dry-run")) -> None:
    """Забрать memory-файлы Claude Code из всех проектов (~/.claude/projects/*/memory/*.md)."""
    files = [p for p in Path.home().glob(".claude/projects/*/memory/*.md") if p.name != "MEMORY.md"]
    for path in files:
        item = _parse_claude_memory(path)
        if not item:
            continue
        if dry_run:
            con.print(f"[blue]{item['category']}[/] {item['kind']} [bold]{item['title']}[/]: {item['content'][:100]}")
            continue
        r = api.call("POST", "/api/docs", item, lambda s, it=item: s.add(**it))
        con.print(f"{r['status']} {(r.get('id') or r.get('duplicate_of', ''))[:8]} {item['title']}")
    con.print(f"[dim]{len(files)} файлов[/]")


# ---------- install ----------

UNIT_SOCKET = """[Unit]
Description=ML Knowledge Hub for AI agents (socket, starts the server on demand)

[Socket]
ListenStream={host}:{port}

[Install]
WantedBy=sockets.target
"""
UNIT_SERVICE = """[Unit]
Description=ML Knowledge Hub for AI agents (MCP server)
Requires=memory-mcp.socket

[Service]
ExecStart={exe} serve
EnvironmentFile=-{config_file}
Environment=CUDA_VISIBLE_DEVICES=
Nice=10
CPUSchedulingPolicy=batch
IOSchedulingClass=idle
"""
CLAUDE_MD_MARK = "## Memory MCP (`memory`)"
CLAUDE_MD = """{mark}
- ML Knowledge Hub: shared technical knowledge across projects, machines and agents (Markdown in the git
  repository {repo}, searched locally). `knowledge_search(query)` before asking the user or redoing research /
  benchmarks; `knowledge_get(id)` for a whole document; relevant documents may also arrive next to the prompt.
- `knowledge_add` immediately, without being asked: a workflow / model / approach the user rejected (kind=rejected,
  with why) or accepted (decision); a preference (preference); a measurement (result: GPU, settings, seconds, VRAM,
  verdict); how something was finally made to work (howto). `project` = repo folder name; omit for general facts.
  `aliases` = other names (ru/en, config keys); `claims` for numbers and recommendations.
- One document = one self-contained piece of knowledge with concrete values. Outdated → `knowledge_update` or
  `knowledge_archive(superseded_by=…)`. Claim conflicts / duplicate candidates in a result → judge them with
  `knowledge_resolve`.
- `research` recall/remember hold the research notebook (papers, ComfyUI runs); facts about the user, their
  decisions and results that other projects / agents need go to `memory`.
"""


def _json_merge(path: Path, fn) -> bool:
    data = json.loads(path.read_text()) if path.exists() and path.read_text().strip() else {}
    before = json.dumps(data, sort_keys=True)
    fn(data)
    if json.dumps(data, sort_keys=True) == before:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.copy(path, path.with_suffix(path.suffix + ".bak"))
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return True


def _hook_command() -> str:
    return f"python3 {Path(__file__).with_name('hook.py')}"


def _add_hook(settings: dict) -> None:
    groups = settings.setdefault("hooks", {}).setdefault("UserPromptSubmit", [])
    if not any("memory_mcp/hook.py" in h.get("command", "") for g in groups for h in g.get("hooks", [])):
        groups.append({"hooks": [{"type": "command", "command": _hook_command(), "timeout": 10}]})


def _drop_hook(settings: dict) -> None:
    groups = settings.get("hooks", {}).get("UserPromptSubmit", [])
    for g in groups:
        g["hooks"] = [h for h in g.get("hooks", []) if "memory_mcp/hook.py" not in h.get("command", "")]
    if "hooks" in settings and "UserPromptSubmit" in settings["hooks"]:
        settings["hooks"]["UserPromptSubmit"] = [g for g in groups if g["hooks"]]
        if not settings["hooks"]["UserPromptSubmit"]:
            del settings["hooks"]["UserPromptSubmit"]


def _codium_mcp(data: dict, remove: bool = False) -> None:
    servers = data.setdefault("servers", {})
    if remove:
        servers.pop("memory", None)
    else:
        servers["memory"] = {"type": "http", "url": f"{config.URL}/mcp"}


def _claude_md_section(text: str, new: str) -> str:
    """Replace the memory section (from its heading to the next '## ' heading) or append it."""
    pattern = re.compile(re.escape(CLAUDE_MD_MARK) + r".*?(?=^## |\Z)", re.DOTALL | re.MULTILINE)
    if pattern.search(text):
        return pattern.sub(lambda _: new, text, count=1)
    return text.rstrip("\n") + "\n\n" + new if new else text


def _default_repo() -> str:
    """'<github login>/ml-knowledge' when gh is logged in, else '' (local git only)."""
    if not shutil.which("gh"):
        return ""
    r = subprocess.run(["gh", "api", "user", "--jq", ".login"], capture_output=True, text=True, check=False)
    return f"{r.stdout.strip()}/ml-knowledge" if r.returncode == 0 and r.stdout.strip() else ""


def _ensure_github_repo(repo: str) -> None:
    """Create the private knowledge repository on GitHub if it does not exist; let git use gh's credentials."""
    if not repo or "://" in repo or repo.count("/") != 1 or not shutil.which("gh"):
        return
    if subprocess.run(["gh", "repo", "view", repo], capture_output=True, check=False).returncode:
        subprocess.run(["gh", "repo", "create", repo, "--private",
                        "--description", "ML Knowledge Hub: shared technical knowledge (Markdown)"],
                       check=True, capture_output=True)
        con.print(f"[green]✓[/] GitHub: создан приватный {repo}")
    subprocess.run(["gh", "auth", "setup-git"], capture_output=True, check=False)


def _write_config(values: dict[str, str]) -> None:
    current = {**config._read_file(config.CONFIG_FILE), **{k: v for k, v in values.items() if v is not None}}
    config.CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.CONFIG_FILE.write_text("".join(f"{k}={v}\n" for k, v in current.items()))


@app.command()
def install(repo: str = typer.Option(None, help="репозиторий знаний: owner/name или git URL "
                                                "(по умолчанию <ваш gh login>/ml-knowledge, приватный)"),
            local: bool = typer.Option(False, "--local", help="без GitHub: только локальный git"),
            watch: str = typer.Option(None, help="жить, пока запущен этот процесс (например codium); '' = всегда"),
            hook: bool = typer.Option(True, help="авто-подстановка знаний в промпты Claude Code"),
            claude_md: bool = typer.Option(True, help="правило про базу знаний в ~/.claude/CLAUDE.md")) -> None:
    """Модель, репозиторий знаний, systemd-сокет, подключение Claude Code и VSCodium."""
    from memory_mcp import embed
    from memory_mcp.repo import KnowledgeRepo
    from memory_mcp.service import KnowledgeService

    repo = "" if local else (repo if repo is not None else config.GITHUB_REPO or _default_repo())
    _write_config({"MEM_GITHUB_REPO": repo, "MEM_WATCH_PROCESS": watch})
    with con.status(f"модель {config.MODEL_REPO} (INT8, ~330 МБ)…"):
        embed.download()
        embed._run(["warm up"])
    con.print("[green]✓[/] модель эмбеддингов скачана и работает")
    _ensure_github_repo(repo)
    subprocess.run(["systemctl", "--user", "stop", "memory-mcp.service"], capture_output=True, check=False)
    svc = KnowledgeService(KnowledgeRepo(remote=repo or None))
    with con.status("репозиторий и индекс…"):
        svc.start()
        res = svc.sync("both")
    state = "только локальный git" if not repo else res["error"] or f"синхронизирован с {repo}"
    con.print(f"[green]✓[/] знания: {config.REPO_DIR} ({state}), документов в индексе: {svc.health()['documents']}")

    exe = Path(sys.executable).with_name("mem")
    units = Path.home() / ".config/systemd/user"
    units.mkdir(parents=True, exist_ok=True)
    (units / "memory-mcp.socket").write_text(UNIT_SOCKET.format(host=config.HOST, port=config.PORT))
    (units / "memory-mcp.service").write_text(UNIT_SERVICE.format(exe=exe, config_file=config.CONFIG_FILE))
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", "memory-mcp.socket"], check=True)
    con.print(f"[green]✓[/] systemd: сокет {config.HOST}:{config.PORT}, сервер стартует по запросу")

    if shutil.which("claude"):
        subprocess.run(["claude", "mcp", "remove", "--scope", "user", "memory"], capture_output=True, check=False)
        subprocess.run(["claude", "mcp", "add", "--scope", "user", "--transport", "http", "memory",
                        f"{config.URL}/mcp"], check=True, capture_output=True)
        con.print("[green]✓[/] Claude Code: MCP-сервер memory (для всех проектов)")
    if hook and _json_merge(Path.home() / ".claude/settings.json", _add_hook):
        con.print("[green]✓[/] Claude Code: хук UserPromptSubmit")
    if claude_md:
        md = Path.home() / ".claude/CLAUDE.md"
        old = md.read_text() if md.exists() else ""
        new = _claude_md_section(old, CLAUDE_MD.format(mark=CLAUDE_MD_MARK, repo=repo or "(local)"))
        if new != old:
            md.write_text(new)
            con.print("[green]✓[/] ~/.claude/CLAUDE.md: правило про базу знаний")
    codium = Path.home() / ".config/VSCodium/User/mcp.json"
    if codium.parent.exists() and _json_merge(codium, _codium_mcp):
        con.print("[green]✓[/] VSCodium: mcp.json")
    con.print(f"\nПанель: [bold]{config.URL}[/]   CLI: [bold]mem --help[/]")


@app.command()
def uninstall() -> None:
    """Отключить всё, что сделал install (репозиторий и индекс остаются)."""
    subprocess.run(["systemctl", "--user", "disable", "--now", "memory-mcp.socket", "memory-mcp.service"],
                   capture_output=True, check=False)
    for name in ("memory-mcp.socket", "memory-mcp.service"):
        (Path.home() / ".config/systemd/user" / name).unlink(missing_ok=True)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    if shutil.which("claude"):
        subprocess.run(["claude", "mcp", "remove", "--scope", "user", "memory"], capture_output=True, check=False)
    _json_merge(Path.home() / ".claude/settings.json", _drop_hook)
    codium = Path.home() / ".config/VSCodium/User/mcp.json"
    if codium.exists():
        _json_merge(codium, lambda d: _codium_mcp(d, remove=True))
    md = Path.home() / ".claude/CLAUDE.md"
    if md.exists() and CLAUDE_MD_MARK in md.read_text():
        md.write_text(_claude_md_section(md.read_text(), ""))
    con.print(f"отключено; репозиторий: {config.REPO_DIR}, индекс: {config.DB_PATH}")


@app.command()
def status() -> None:
    """Сокет, сервер, Codium."""
    def state(unit: str) -> str:
        return subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True,
                              text=True, check=False).stdout.strip()
    con.print(f"сокет:  {state('memory-mcp.socket')}")
    con.print(f"сервер: {state('memory-mcp.service')}  [dim](стартует по первому запросу)[/]")
    if config.WATCH_PROCESS:
        running = config.process_running(config.WATCH_PROCESS)
        con.print(f"{config.WATCH_PROCESS}: {'запущен' if running else 'не запущен'}")
    con.print(f"репозиторий: {config.REPO_DIR} → {config.GITHUB_REPO or 'только локальный git'}")
    con.print(f"настройки: {config.CONFIG_FILE}")
    con.print(f"индекс: {config.DB_PATH}")
