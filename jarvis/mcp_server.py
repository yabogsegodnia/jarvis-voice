"""MCP-сервер (stdio) с инструментами Джарвиса для Claude Code.

Описания берутся из tools.py, а выполнение уходит в запущенный демон через его сокет (`tool <имя> <json>`):
у Claude и Groq одно состояние — напоминания, память, плеер. Протокол — JSON-RPC построчно, без зависимостей.
Запуск: .venv/bin/python -m jarvis.mcp_server
"""
from __future__ import annotations

import json
import os
import socket
import sys

from . import tools

# тот же путь, что в daemon.py (сам демон не импортируем: он тянет микрофон и модели)
SOCK = os.path.join(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"), "jarvis.sock")

# инструменты, которые Claude делает своими средствами лучше
SKIP = {"report_to_claude"}


def call_daemon(name: str, args: dict, timeout: float = 120.0) -> str:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(SOCK)
        cmd = "tool-bg" if os.environ.get("JARVIS_TOOL_FROM") == "agent" else "tool"  # музыка задачи не глушит разговор
        s.sendall(f"{cmd} {name} {json.dumps(args, ensure_ascii=False)}".encode())
        buf = b""
        while chunk := s.recv(65536):
            buf += chunk
        return buf.decode().strip()
    except OSError as e:
        return f"Ошибка: демон Джарвиса недоступен ({e})"
    finally:
        s.close()


def tool_list() -> list[dict]:
    out = []
    for sch in tools.schemas():
        f = sch["function"]
        if f["name"] not in SKIP:
            out.append({"name": f["name"], "description": f["description"],
                        "inputSchema": f.get("parameters") or {"type": "object", "properties": {}}})
    return out


def handle(msg: dict) -> dict | None:
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:  # уведомление (notifications/initialized и т.п.) — ответ не нужен
        return None
    if method == "initialize":
        result = {"protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-06-18"),
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "jarvis", "version": "1.0"}}
    elif method == "tools/list":
        result = {"tools": tool_list()}
    elif method == "tools/call":
        p = msg.get("params", {})
        text = call_daemon(p.get("name", ""), p.get("arguments") or {})
        result = {"content": [{"type": "text", "text": text}], "isError": text.startswith("Ошибка")}
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"нет метода {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            reply = handle(json.loads(line))
        except Exception as e:  # сервер не должен падать от одного кривого запроса
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32603, "message": str(e)}}
        if reply is not None:
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
