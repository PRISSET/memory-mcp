#!/usr/bin/env python3
"""Claude Code UserPromptSubmit hook: put the few knowledge documents that clearly match the prompt next to it.

Standard library only (starts in ~30 ms with the system python). Does nothing when the watched editor (MEM_WATCH_PROCESS) is closed, the prompt
is short, or the server does not answer: a hook must never get in the way.
"""

import json
import os
import sys
import urllib.request
from pathlib import Path

CONFIG = Path(os.environ.get("MEM_CONFIG", str(Path.home() / ".config/memory-mcp/config.env")))
FILE = dict(ln.split("=", 1) for ln in (CONFIG.read_text().splitlines() if CONFIG.exists() else []) if "=" in ln)


def setting(name: str, default: str) -> str:
    return os.environ.get(name, FILE.get(name, default)).strip()


URL = f"http://127.0.0.1:{setting('MEM_PORT', '7377')}/api/inject"
WATCH = setting("MEM_WATCH_PROCESS", "")


def running(name: str) -> bool:
    for comm in Path("/proc").glob("[0-9]*/comm"):
        try:
            if comm.read_text().strip() == name:
                return True
        except OSError:
            continue
    return False


REMINDER = ("memory MCP: save new decisions, rejections, preferences, measurements and fixes with knowledge_add "
            "yourself, without being asked; it syncs to git on its own.")


def main() -> None:
    try:
        event = json.load(sys.stdin)
    except ValueError:
        return
    prompt = (event.get("prompt") or "").strip()
    if len(prompt) < 15 or prompt.startswith("/") or (WATCH and not running(WATCH)):
        return
    body = json.dumps({"prompt": prompt, "cwd": event.get("cwd"), "session_id": event.get("session_id")}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            context = json.load(r).get("context", "")
    except (OSError, ValueError):
        return
    text = REMINDER
    if context:
        text = "Relevant knowledge (memory MCP; knowledge_get / knowledge_update by id):\n" + context + "\n" + REMINDER
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": text}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
