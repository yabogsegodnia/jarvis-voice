"""Отчёт текстом, когда вслух его не услышат (звук на ПК выключен): уведомление на столе и сообщение в Telegram.

Telegram идёт через бота OpenClaw (`openclaw message send`): первый в channels.telegram.allowFrom — владелец
(на 19.11 от него 224 входящих, от второго — 2).
"""
from __future__ import annotations

import json
import logging
import subprocess
import threading
from pathlib import Path

log = logging.getLogger("jarvis")

OPENCLAW_CONFIG = Path.home() / ".openclaw" / "openclaw.json"
TELEGRAM_LIMIT = 3900  # у Telegram 4096 знаков на сообщение


def telegram_owner() -> str:
    try:
        return str(json.loads(OPENCLAW_CONFIG.read_text())["channels"]["telegram"]["allowFrom"][0])
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return ""


def desktop(title: str, text: str, slot: str = "") -> None:
    """Только уведомление на столе, без Telegram. slot — новое заменяет прежнее с тем же именем (клавиши звука)."""
    tag = ["-t", "2500", "-h", f"string:x-canonical-private-synchronous:{slot}"] if slot else []
    try:
        subprocess.run(["notify-send", "-a", "Джарвис", *tag, title, text[:600]], timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        log.warning("уведомление на столе не ушло: %s", e)


def report(title: str, text: str) -> None:
    """Не ждёт отправки: openclaw отвечает 4–5 с, а ход Джарвиса не должен стоять."""
    try:
        subprocess.run(["notify-send", "-a", "Джарвис", title, text[:600]], timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        log.warning("уведомление на столе не ушло: %s", e)
    owner = telegram_owner()
    if not owner:
        log.warning("Telegram: не нашёл владельца в %s", OPENCLAW_CONFIG)
        return

    def send():
        msg = f"{title}\n\n{text}"[:TELEGRAM_LIMIT]
        try:
            r = subprocess.run(["openclaw", "message", "send", "--channel", "telegram", "--target", owner, "-m", msg],
                               capture_output=True, text=True, timeout=90)
            ok = r.returncode == 0
            log.info("✉️ Telegram: %s", "отправлено" if ok else (r.stderr or r.stdout)[-200:])
        except (OSError, subprocess.TimeoutExpired) as e:
            log.warning("✉️ Telegram не ушёл: %s", e)

    threading.Thread(target=send, daemon=True, name="telegram").start()
