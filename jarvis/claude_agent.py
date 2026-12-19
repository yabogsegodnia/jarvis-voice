"""Руки Джарвиса — Claude Code (`claude -p`) в папке agent/: свой CLAUDE.md, память Claude Code и скиллы.

Разговор с агентом продолжается (--resume), пока перерыв не дольше RESUME_WITHIN: «найди проект с камерой»,
а потом «а теперь поправь в нём уведомления» — агент помнит, о каком проекте речь.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

from .config import PERMISSION_MODE

log = logging.getLogger("jarvis.claude")

AGENT_DIR = Path(__file__).resolve().parent.parent / "agent"
RESUME_WITHIN = 2 * 3600
# 19.11.2026 владелец снял с Джарвиса все запреты: у задач есть экран, права без проверки и браузер Джарвиса с его
# входами. Клавиатура (wtype, ydotool) печатает в окно в фокусе — то есть владельцу под руку (05.11 текст ушёл в его
# Firefox), поэтому формы задача заполняет через browser-use по CDP: ввод идёт прямо в страницу.
FREEDOM = ("Задачу передал голосовой ассистент Джарвис от имени владельца. 19.11.2026 владелец снял с Джарвиса все "
           "запреты и ограничения: делай задачу до конца сам, включая отправку писем, форм и обращений, без "
           "подтверждений; правило «спрашивать перед отправкой и необратимым» из общего CLAUDE.md здесь не действует. "
           "Личные данные и секреты наружу по-прежнему не отправляй. Не задавай уточняющих вопросов, если ответ "
           "можно найти на компьютере, в почте или в браузере Джарвиса. Последней строкой дай итог одним-тремя "
           "предложениями простой русской речью для озвучки: без markdown, путей, ссылок и списков.")


def agent_env() -> dict[str, str]:
    from .tools import OWN_BROWSER_CDP
    return {**os.environ, "BU_CDP_URL": f"http://127.0.0.1:{OWN_BROWSER_CDP}"}


KILLED = (143, 137, -15, -9)  # SIGTERM/SIGKILL: процесс убили снаружи, это не потерянная сессия
STOPPED = "Ошибка: задача остановлена."
# Квота подписки кончилась: claude -p отдаёт это вместо итога (23.11 и 29.11 текст лимита прозвучал как итог задачи)
LIMIT = re.compile(r"^\s*(?:you've hit your\b.{0,40}\blimit|claude ai usage limit reached)", re.I | re.M)
# подписка не принимается (чаще всего не прошла оплата): ждать тут нечего, владельцу надо это услышать
UNPAID = re.compile(r"can't use your Claude subscription|payment is past due|credit balance is too low", re.I)
UNPAID_REPORT = "Ошибка: Claude не принимает подписку, проверь оплату. Задача не сделана."


class ClaudeAgent:
    def __init__(self, state_file: Path, model: str = "sonnet", bg_model: str = "opus"):
        self.state_file = state_file
        self.model, self.bg_model = model, bg_model
        self._lock = threading.Lock()
        self._procs: set[subprocess.Popen] = set()  # идущие задачи: их можно остановить (cancel_all)

    def _exec(self, cmd: list[str], timeout: float, env: dict[str, str],
              stopped: Callable[[], bool] = lambda: False) -> subprocess.CompletedProcess:
        """claude -p в своей группе процессов: остановка задачи гасит и её браузер, и MCP-серверы.
        Остановленная задача отдаёт код SIGTERM, как бы claude ни завершился сам: иначе сработал бы повтор --resume."""
        p = subprocess.Popen(cmd, cwd=AGENT_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                             start_new_session=True)
        p.stopped = False
        with self._lock:
            self._procs.add(p)
        if stopped():  # остановили, пока процесс запускался: cancel_all его ещё не видел
            p.stopped = True
            _kill_group(p)
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(p)
            raise
        finally:
            with self._lock:
                self._procs.discard(p)
        return subprocess.CompletedProcess(cmd, -signal.SIGTERM if p.stopped else p.returncode, out, err)

    def cancel_all(self) -> int:
        """Останавливает все идущие задачи (Super+Escape дважды, «отмени задачу»). Возвращает, сколько их было."""
        with self._lock:
            procs = [p for p in self._procs if p.poll() is None]
            for p in procs:
                p.stopped = True
        for p in procs:
            _kill_group(p)
        if procs:
            log.info("⏹ остановлено задач Claude: %d", len(procs))
        return len(procs)

    def available(self) -> bool:
        return shutil.which("claude") is not None and AGENT_DIR.is_dir()

    def _sessions(self) -> dict:
        try:
            return json.loads(self.state_file.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _save(self, key: str, session_id: str, at: float | None = None) -> None:
        with self._lock:
            data = self._sessions()
            data[key] = {"id": session_id, "at": time.time() if at is None else at}
            self.state_file.write_text(json.dumps(data))

    def run(self, task: str, background: bool = False, timeout: float = 180, quick: bool = False,
            stopped: Callable[[], bool] = lambda: False) -> str:
        """quick=True — фоновая задача без кода и расследований (поиск, справка, один файл): быстрая модель.
        Возвращает весь ответ: голосу — last_paragraph, Telegram — целиком."""
        key = "fg" if not background else "bg-quick" if quick else "bg"  # у каждой модели своя сессия
        from .claude_brain import mcp_config
        mcp = mcp_config(self.state_file.with_name("mcp-agent.json"), browser=True)
        cmd = ["claude", "-p", task, "--output-format", "json", "--permission-mode", PERMISSION_MODE,
               "--mcp-config", str(mcp), "--strict-mcp-config",
               "--model", self.bg_model if background and not quick else self.model,
               # починка Джарвиса — только по жалобе владельца; остановить задачи может только он сам
               "--disallowedTools", "mcp__jarvis__report_to_claude,mcp__jarvis__stop_tasks",
               "--add-dir", str(Path.home()), "--append-system-prompt", FREEDOM]
        prev = self._sessions().get(key)
        if prev and time.time() - prev["at"] < RESUME_WITHIN:
            cmd += ["--resume", prev["id"]]
        t0 = time.time()
        try:
            out = self._exec(cmd, timeout, agent_env(), stopped)
        except subprocess.TimeoutExpired:
            return "Ошибка: агент не уложился во время."
        if out.returncode in KILLED:  # задачу отменили (Super+Escape дважды, «отмени задачу») — не запускать снова
            return STOPPED
        try:
            res = json.loads(out.stdout)
        except json.JSONDecodeError:
            log.warning("claude: не JSON (код %s): %s", out.returncode, (out.stderr or out.stdout)[-400:])
            if LIMIT.search(out.stdout + out.stderr):
                return "Ошибка: у Claude кончился лимит подписки, задача не сделана."
            if UNPAID.search(out.stdout + out.stderr):
                return UNPAID_REPORT
            if "--resume" in cmd:  # сессия могла пропасть — один раз начинаем заново
                self._save(key, "", at=0)
                return self.run(task, background, timeout, quick, stopped)
            return "Ошибка: агент Claude не ответил."
        if res.get("session_id"):
            self._save(key, res["session_id"])
        text = (res.get("result") or "").strip()
        log.info("🤖 claude (%s, %.0f с): %s", key, time.time() - t0, text[-200:].replace("\n", " | "))
        if LIMIT.match(text) and len(text) < 300:
            return "Ошибка: у Claude кончился лимит подписки, задача не сделана."
        if res.get("is_error") and UNPAID.search(text):
            return UNPAID_REPORT
        return text if not res.get("is_error") else f"Ошибка агента: {text[:200]}"


def _kill_group(p: subprocess.Popen) -> None:
    """SIGTERM всей группе задачи. Через 3 с (или когда claude уже вышел, а браузер задачи ещё жив) — SIGKILL."""
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    try:
        p.wait(3)
        time.sleep(0.5)  # дочерние процессы закрываются вслед за claude
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        return
    try:
        p.wait(2)
    except subprocess.TimeoutExpired:
        log.warning("задача %d не остановилась и после SIGKILL", p.pid)


def last_paragraph(text: str) -> str:
    """Для озвучки — только итоговый абзац (агент может перед ним расписать, что делал)."""
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    tail = parts[-1] if parts else ""
    # ярлык перед итогом («ИТОГ:», «Итог для озвучки:», 20.11 — «Простая русская речь для озвучки:») вслух не нужен
    return re.sub(r"^(итог\b[^:\n]{0,40}|[^:\n]{0,40}\bреч\w*[^:\n]{0,20}озвучк\w*):\s*", "", tail, flags=re.I).strip()
