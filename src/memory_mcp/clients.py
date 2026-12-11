"""Connect the one knowledge server of this machine to every AI client that is installed: editors (VS Code,
VSCodium, Cursor, Windsurf, Zed, Antigravity) and terminal agents (Claude Code, agy, Codex, Gemini CLI, Qwen Code,
opencode). Each gets the MCP server entry in its own config format and, where the client reads one, the rule to save
knowledge on its own in its global rules file. Clients that are not installed are skipped.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from memory_mcp import config

NAME = "memory"
MCP_URL = f"{config.URL}/mcp"
HOME = Path.home()


@dataclass
class JsonClient:
    label: str
    path: Path
    section: str                      # key holding the servers; dots for nesting (opencode: mcp.servers)
    entry: dict
    installed: Callable[[], bool]


def _dir(rel: str) -> Callable[[], bool]:
    return lambda: (HOME / rel).is_dir()


def _bin_or_dir(binary: str, rel: str) -> Callable[[], bool]:
    return lambda: bool(shutil.which(binary)) or (HOME / rel).is_dir()


JSON_CLIENTS = [
    JsonClient("VS Code", HOME / ".config/Code/User/mcp.json", "servers", {"type": "http", "url": MCP_URL},
               _dir(".config/Code/User")),
    JsonClient("VSCodium", HOME / ".config/VSCodium/User/mcp.json", "servers", {"type": "http", "url": MCP_URL},
               _dir(".config/VSCodium/User")),
    JsonClient("Cursor", HOME / ".cursor/mcp.json", "mcpServers", {"url": MCP_URL}, _dir(".cursor")),
    JsonClient("Windsurf", HOME / ".codeium/windsurf/mcp_config.json", "mcpServers", {"serverUrl": MCP_URL},
               _dir(".codeium/windsurf")),
    JsonClient("Antigravity (agy)", HOME / ".gemini/config/mcp_config.json", "mcpServers", {"serverUrl": MCP_URL},
               _bin_or_dir("agy", ".gemini/config")),
    JsonClient("Antigravity IDE", HOME / ".gemini/antigravity/mcp_config.json", "mcpServers", {"serverUrl": MCP_URL},
               _dir(".gemini/antigravity")),
    JsonClient("Gemini CLI", HOME / ".gemini/settings.json", "mcpServers", {"httpUrl": MCP_URL},
               lambda: bool(shutil.which("gemini"))),
    JsonClient("Qwen Code", HOME / ".qwen/settings.json", "mcpServers", {"httpUrl": MCP_URL}, _dir(".qwen")),
    JsonClient("opencode", HOME / ".config/opencode/opencode.json", "mcp.servers",
               {"type": "remote", "url": MCP_URL, "enabled": True}, _dir(".config/opencode")),
    JsonClient("Zed", HOME / ".config/zed/settings.json", "context_servers", {"url": MCP_URL}, _dir(".config/zed")),
]
CODEX_TOML = HOME / ".codex/config.toml"
CODEX_BLOCK = f'[mcp_servers.{NAME}]\nurl = "{MCP_URL}"\n'

# Global rule files read by each agent on every session (the MCP server's own instructions reach all clients too).
RULE_FILES = [
    (HOME / ".claude/CLAUDE.md", _bin_or_dir("claude", ".claude")),
    (HOME / ".gemini/GEMINI.md", _bin_or_dir("gemini", ".gemini")),          # Gemini CLI, Antigravity
    (HOME / ".codex/AGENTS.md", _bin_or_dir("codex", ".codex")),
    (HOME / ".config/opencode/AGENTS.md", _dir(".config/opencode")),
    (HOME / ".qwen/QWEN.md", _dir(".qwen")),
]
RULE_MARK = "## Memory MCP (`memory`)"
RULES = """{mark}
- ML Knowledge Hub: ML knowledge shared with the team (git repository {repo}) plus the user's personal notes kept
  only on this machine, both searched locally. `knowledge_search(query)` before asking the user or redoing research /
  benchmarks; `knowledge_get(id)` for a whole document; relevant documents may also arrive next to the prompt.
- `knowledge_add` immediately, without being asked: a workflow / model / approach the user rejected (kind=rejected,
  with why) or accepted (decision); a preference (preference); a measurement (result: GPU, settings, seconds, VRAM,
  verdict); how something was finally made to work (howto). `aliases` = other names (ru/en, config keys); `claims`
  for numbers and recommendations.
- Shared (pushed to git for everyone): training, models, workflows, measurements, how-tos, written without project
  names, servers, domains or private details. Personal (this machine only): the user's projects (`project` = repo
  folder name), preferences and rules (kind=preference), servers, accounts. project or kind=preference makes a
  document personal by itself; `scope` sets it explicitly.
- One document = one self-contained piece of knowledge with concrete values. Outdated → `knowledge_update` or
  `knowledge_archive(superseded_by=…)`. Claim conflicts / duplicate candidates in a result → judge them with
  `knowledge_resolve`.
"""


def json_merge(path: Path, fn) -> bool:
    """Apply fn to the parsed JSON file and write it back (with a .bak) only if something changed."""
    text = path.read_text() if path.exists() else ""
    data = json.loads(text) if text.strip() else {}
    before = json.dumps(data, sort_keys=True)
    fn(data)
    if json.dumps(data, sort_keys=True) == before:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.copy(path, path.with_suffix(path.suffix + ".bak"))
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return True


def _set_entry(client: JsonClient, remove: bool) -> Callable[[dict], None]:
    def fn(data: dict) -> None:
        *parents, last = client.section.split(".")
        chain = [data]
        for key in parents:
            chain.append(chain[-1].setdefault(key, {}))
        servers = chain[-1].setdefault(last, {})
        if remove:
            servers.pop(NAME, None)
            for holder, key in zip(reversed(chain), reversed([*parents, last])):   # drop what became empty
                if holder.get(key) == {}:
                    holder.pop(key)
        else:
            servers[NAME] = {**servers.get(NAME, {}), **client.entry}
    return fn


def _codex(remove: bool) -> bool:
    text = CODEX_TOML.read_text() if CODEX_TOML.exists() else ""
    block = re.compile(rf"^\[mcp_servers\.{NAME}\]\n(?:(?!\[).*\n?)*", re.MULTILINE)
    new = block.sub("", text).rstrip("\n")
    if not remove:
        new = (new + "\n\n" if new else "") + CODEX_BLOCK
    elif new:
        new += "\n"
    if new == text:
        return False
    CODEX_TOML.parent.mkdir(parents=True, exist_ok=True)
    CODEX_TOML.write_text(new)
    return True


def rules_section(text: str, new: str) -> str:
    """Replace the memory section (from its heading to the next '## ' heading) or append it; '' removes it."""
    pattern = re.compile(re.escape(RULE_MARK) + r".*?(?=^## |\Z)", re.DOTALL | re.MULTILINE)
    if pattern.search(text):
        return pattern.sub(lambda _: new, text, count=1)
    return (text.rstrip("\n") + "\n\n" + new if text.strip() else new) if new else text


def connect(repo: str, rules: bool = True, remove: bool = False) -> list[str]:
    """Register (or remove) the server in every installed client; returns what changed, for the report."""
    done = []
    if shutil.which("claude"):
        subprocess.run(["claude", "mcp", "remove", "--scope", "user", NAME], capture_output=True, check=False)
        if not remove:
            subprocess.run(["claude", "mcp", "add", "--scope", "user", "--transport", "http", NAME, MCP_URL],
                           check=True, capture_output=True)
        done.append("Claude Code")
    for client in JSON_CLIENTS:
        if not client.installed() and not client.path.exists():
            continue
        try:
            if json_merge(client.path, _set_entry(client, remove)):
                done.append(client.label)
        except ValueError:          # JSON with comments (Zed, VS Code settings): leave it to the user
            done.append(f"{client.label}: {client.path} is not plain JSON, add "
                        f'{client.section} → "{NAME}": {json.dumps(client.entry)} by hand')
    if (shutil.which("codex") or CODEX_TOML.parent.is_dir()) and _codex(remove):
        done.append("Codex")
    if rules:
        text = "" if remove else RULES.format(mark=RULE_MARK, repo=repo or "(local)")
        for path, installed in RULE_FILES:
            if not (installed() or path.exists()):
                continue
            old = path.read_text() if path.exists() else ""
            new = rules_section(old, text)
            if new != old:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(new)
                done.append(f"rules: {path}")
    return done
