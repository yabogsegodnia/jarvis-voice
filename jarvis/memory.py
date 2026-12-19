"""Память Джарвиса (SQLite): история разговоров и напоминания. Факты о владельце — в USER.md (profile.py)."""
from __future__ import annotations

import re
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY, text TEXT NOT NULL UNIQUE, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, ts REAL NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reminders (id INTEGER PRIMARY KEY, due REAL NOT NULL, text TEXT NOT NULL,
                                      kind TEXT NOT NULL DEFAULT 'reminder', done INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
"""


class Memory:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    def _q(self, sql: str, args: tuple = ()) -> list[tuple]:
        with self.lock:
            cur = self.db.execute(sql, args)
            self.db.commit()
            return cur.fetchall()

    # факты ------------------------------------------------------------------
    def drain_legacy_facts(self) -> list[str]:
        """Факты из старой таблицы (до USER.md): отдаёт и удаляет — их переносят в USER.md."""
        rows = [r[0] for r in self._q("SELECT text FROM facts ORDER BY created")]
        if rows:
            self._q("DELETE FROM facts")
        return rows

    # история ----------------------------------------------------------------
    def add_turn(self, role: str, content: str) -> None:
        if content.strip():
            self._q("INSERT INTO history(ts, role, content) VALUES (?, ?, ?)", (time.time(), role, content.strip()))

    def recent(self, since: float, limit: int = 16) -> list[dict]:
        rows = self._q("SELECT role, content FROM history WHERE ts >= ? ORDER BY id DESC LIMIT ?", (since, limit))
        return [{"role": r, "content": c} for r, c in reversed(rows)]

    def earlier(self, before: float, limit: int = 8) -> list[tuple[float, str, str]]:
        """Хвост прошлых разговоров (для контекста «помнит, о чём говорили вчера»)."""
        rows = self._q("SELECT ts, role, content FROM history WHERE ts < ? ORDER BY id DESC LIMIT ?", (before, limit))
        return list(reversed(rows))

    def search(self, query: str, limit: int = 12) -> list[tuple[float, str, str]]:
        """Реплики за всё время, где встречаются слова запроса (по основам: «наушники» ≈ «наушников»)."""
        stems = _stems(query)
        if not stems:
            return []
        rows = self._q("SELECT ts, role, content FROM history ORDER BY id DESC LIMIT 5000")
        scored = []
        for ts, role, content in rows:
            low = content.lower().replace("ё", "е")
            hits = sum(st in low for st in stems)
            if hits:
                scored.append((hits, ts, role, content))
        scored.sort(key=lambda r: (-r[0], -r[1]))
        return sorted(((ts, role, c) for _h, ts, role, c in scored[:limit]), key=lambda r: r[0])

    # напоминания ------------------------------------------------------------
    def add_reminder(self, due: float, text: str, kind: str = "reminder") -> int:
        with self.lock:
            cur = self.db.execute("INSERT INTO reminders(due, text, kind) VALUES (?, ?, ?)", (due, text, kind))
            self.db.commit()
            return cur.lastrowid

    def due_reminders(self, now: float) -> list[tuple[int, float, str, str]]:
        return self._q("SELECT id, due, text, kind FROM reminders WHERE done = 0 AND due <= ? ORDER BY due", (now,))

    def pending_reminders(self) -> list[tuple[int, float, str, str]]:
        return self._q("SELECT id, due, text, kind FROM reminders WHERE done = 0 ORDER BY due")

    def complete_reminder(self, rid: int) -> None:
        self._q("UPDATE reminders SET done = 1 WHERE id = ?", (rid,))

    def cancel_reminders(self, query: str) -> int:
        q = _norm(query)
        if not q:  # пустой запрос подошёл бы к любому тексту и отменил всё
            return 0
        everything = q in ("все", "*")  # «всё» после _norm тоже «все»
        rows = [r for r in self.pending_reminders() if everything or q in _norm(r[2])]
        for r in rows:
            self.complete_reminder(r[0])
        return len(rows)

    # разное -----------------------------------------------------------------
    def get(self, key: str, default: str | None = None) -> str | None:
        rows = self._q("SELECT value FROM kv WHERE key = ?", (key,))
        return rows[0][0] if rows else default

    def set(self, key: str, value: str) -> None:
        self._q("INSERT OR REPLACE INTO kv(key, value) VALUES (?, ?)", (key, value))


def _norm(text: str) -> str:
    return text.strip().lower().replace("ё", "е")


def _stems(query: str) -> list[str]:
    return [w[:max(4, len(w) - 2)] for w in re.findall(r"\w+", query.lower().replace("ё", "е")) if len(w) > 2]


CLAUDE_NOTES = Path.home() / ".claude" / "projects"


def search_notes(query: str, root: Path = CLAUDE_NOTES, limit: int = 6) -> list[str]:
    """Абзацы из памяти Claude Code (~/.claude/projects/*/memory/*.md): то, что владелец рассказывал Клоду."""
    stems = _stems(query)
    scored = []
    for f in root.glob("*/memory/*.md"):
        if f.name == "MEMORY.md":  # оглавление: те же факты короче
            continue
        body = f.read_text(encoding="utf-8", errors="ignore")
        if body.startswith("---"):
            body = body.split("---", 2)[-1]
        for para in re.split(r"\n\s*\n", body):
            para = " ".join(para.split())
            hits = sum(st in para.lower().replace("ё", "е") for st in stems)
            if hits:
                scored.append((-hits, f"{f.stem}: {para[:300]}"))
    return [p for _h, p in sorted(scored)[:limit]]
