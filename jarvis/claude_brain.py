"""Мозг на Claude Code: одна постоянная сессия `claude -p --input-format stream-json` в папке agent/.

Процесс живёт между репликами, поэтому первое слово — через 1–2.5 с, а не 15+ с запуска. Инструменты
Джарвиса подключены через MCP (jarvis/mcp_server.py) и разрешены без вопросов; остальное (Bash, файлы,
скиллы, память Claude Code) — по правилам agent/.claude/settings.json и режима auto.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Iterator

from .claude_agent import AGENT_DIR
from .config import PERMISSION_MODE

log = logging.getLogger("jarvis.claude")

FIRST_EVENT_TIMEOUT = 15.0   # с: Claude молчит дольше — ход отдаём Groq
TURN_TIMEOUT = 180.0         # с: потолок одного хода (долгое — через delegate в фоне)
RESET_AFTER = 3 * 3600       # с простоя — новая сессия (контекст не разрастается; память — в recall и Claude)
ROOT = Path(__file__).resolve().parent.parent
FILLERS = ("Секунду.", "Минутку.")  # не «Сейчас.»: выходило «Сейчас. Сейчас у вас открыты горячие клавиши»
# Заполнитель — только там, где правда ждать (Bash, файлы). Инструменты Джарвиса отрабатывают за 0.02–0.05 с,
# и «Секунду. Телеграм открыт» звучало в 37 ходах из 86 (лог 01–12.11.2026): здесь говорим по делу.
MCP = "mcp__jarvis__"
ACKS = {"open_app": "Открываю.", "open_url": "Открываю.", "quit_app": "Закрываю.", "play_music": "Включаю.",
        "web_search": "Ищу.", "read_webpage": "Читаю.", "dota": "Смотрю.", "recall": "Вспоминаю.", "delegate": "Принял.",
        "look_at_screen": "Смотрю.", "weather": "Смотрю.", "system_status": "Смотрю."}
ASKING = ("list", "get", "status")  # действие-вопрос: «Хорошо» перед ответом не к месту
# Голосовой сессии — только то, что нужно для разговора (замер 2026-11-05: контекст 45 → 24 тыс. токенов,
# первое слово 9.1/8.9 с → 0.7/1.7 с). Глобальный CLAUDE.md написан для работы с кодом и вслух звучал так:
# «это предположение, а не проверенный факт». Скиллы и плагины остаются у delegate.
# Поиск — свой (mcp web_search, 2–3 с): встроенный занимал 19 с и пересказывал вслух свои служебные пометки.
VOICE_TOOLS = "Bash,Read,Glob,Grep,Edit,Write"
VOICE_SETTINGS = json.dumps({"disableAllHooks": True})
VOICE_ENV = {
    "ENABLE_TOOL_SEARCH": "false",  # с отложенной подгрузкой первый вызов шёл через круг ToolSearch: 9 с вместо 3.7
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_THINKING": "1",  # размышления перед первым словом занимали до 6 с
    "CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING": "1",
    "MAX_THINKING_TOKENS": "0",
}


class ClaudeUnavailable(Exception):
    """Claude не начал отвечать — ход можно отдать другому мозгу."""


def ack(name: str, args: str, complete: bool) -> str | None:
    """Первое слово, когда Claude молча взялся за инструмент. None — аргументы ещё идут, слово зависит от действия."""
    if not name.startswith(MCP):
        return "Смотрю." if name in ("Read", "Glob", "Grep") else random.choice(FILLERS)
    tool = name.removeprefix(MCP)
    if tool in ACKS:
        return ACKS[tool]
    m = re.search(r'"action"\s*:\s*"(\w+)"', args)
    if m:
        return "Смотрю." if m.group(1) in ASKING else "Хорошо."
    return "Хорошо." if complete else None


CAMOUFOX = Path.home() / ".npm-global/bin/camoufox-mcp-server"


def mcp_config(path: Path, browser: bool = False) -> Path:
    """browser=True — фоновым задачам ещё и Camoufox: клики, формы, каталоги. Голосу нет: схемы его инструментов
    занимают ~100 тыс. знаков на каждый ход, страницы голос читает через read_webpage."""
    cfg = {"mcpServers": {"jarvis": {"type": "stdio", "command": sys.executable,
                                     "args": ["-m", "jarvis.mcp_server"], "env": {"PYTHONPATH": str(ROOT)}}}}
    if browser:  # фоновая задача: демон отличает её вызовы от голосового разговора
        cfg["mcpServers"]["jarvis"]["env"]["JARVIS_TOOL_FROM"] = "agent"
    if browser and CAMOUFOX.exists():
        cfg["mcpServers"]["camoufox"] = {"type": "stdio", "command": str(CAMOUFOX)}
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
    return path


class ClaudeBrain:
    def __init__(self, model: str, data_dir: Path, system: Callable[[], str], effort: str = "low"):
        self.model = model
        self.effort = effort
        self.mcp = mcp_config(data_dir / "mcp.json")
        self.system = system
        self.proc: subprocess.Popen | None = None
        self.events: queue.Queue = queue.Queue()
        self.turn_lock = threading.Lock()
        self.last_use = 0.0
        self.stderr_path = data_dir / "claude_stderr.log"
        self.stderr_path.write_text("")  # новая сессия демона — чистый файл

    def available(self) -> bool:
        return shutil.which("claude") is not None and AGENT_DIR.is_dir()

    # процесс ------------------------------------------------------------------
    def cmd(self) -> list[str]:
        return ["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json",
                "--include-partial-messages", "--verbose", "--model", self.model, "--effort", self.effort,
                "--permission-mode", PERMISSION_MODE,
                "--mcp-config", str(self.mcp), "--strict-mcp-config", "--allowedTools", "mcp__jarvis__*",
                "--tools", VOICE_TOOLS, "--settings", VOICE_SETTINGS, "--disable-slash-commands",
                "--add-dir", str(Path.home()), "--system-prompt", self.system()]

    @staticmethod
    def env() -> dict[str, str]:
        return {**os.environ, **VOICE_ENV}

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        """Запуск в фоне при старте демона: к первой реплике процесс уже прогрет."""
        if self.available() and not self.alive():
            threading.Thread(target=self._spawn, args=(True,), daemon=True, name="claude-start").start()

    def prewarm(self) -> None:
        """Имя услышано: остывшую сессию перезапускаем сейчас, пока владелец договаривает (иначе первый ответ ждал 3–8 с)."""
        if not self.available() or (self.alive() and time.time() - self.last_use <= RESET_AFTER):
            return

        def run():
            if self.alive():
                log.info("🧠 долгий простой — новая сессия Claude, прогреваю, пока владелец говорит")
                self.stop()
            self._spawn(True)
        self.warm_thread = threading.Thread(target=run, daemon=True, name="claude-warm")
        self.warm_thread.start()

    def _spawn(self, warm: bool = False) -> None:
        with self.turn_lock:
            if self.alive():
                return
            self.events = queue.Queue()
            # stderr — в файл (дописываем; больше 1 МБ — начинаем заново), чтобы причина падения не терялась
            big = self.stderr_path.exists() and self.stderr_path.stat().st_size > 1_000_000
            with open(self.stderr_path, "w" if big else "a") as err:
                self.proc = subprocess.Popen(self.cmd(), cwd=AGENT_DIR, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=err, text=True, bufsize=1, env=self.env())
            threading.Thread(target=self._reader, args=(self.proc, self.events), daemon=True, name="claude-read").start()
            self.last_use = time.time()
            log.info("🧠 сессия Claude (%s) запущена", self.model)
            if not warm:  # запуск посреди реплики владельца — его ход и прогреет
                return
            # прогрев при старте демона: первый ход создаёт кэш длинного системного промпта (+3 с) — пусть это
            # будет не ход владельца
            t0 = time.time()
            try:
                for _ in self._turn("[служебное сообщение при запуске, владелец его не слышит] "
                                    "Ответь одним словом: готов.", threading.Event()):
                    pass
                log.info("🧠 сессия Claude прогрета за %.1f с", time.time() - t0)
            except ClaudeUnavailable as e:
                log.warning("🧠 прогрев Claude не удался: %s", e)

    @staticmethod
    def _reader(proc: subprocess.Popen, events: queue.Queue) -> None:
        for line in proc.stdout:
            try:
                events.put(json.loads(line))
            except json.JSONDecodeError:
                continue
        events.put({"type": "_eof"})

    def _log_stderr_tail(self) -> None:
        try:
            tail = self.stderr_path.read_bytes()[-1500:].decode("utf-8", "replace").strip()
        except OSError:
            return
        if tail:
            log.warning("🧠 stderr Claude (хвост): %s", tail)

    def stop(self) -> None:
        if self.alive():
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def _send(self, obj: dict) -> None:
        self.proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    # ход ----------------------------------------------------------------------
    def ask(self, text: str, cancel: threading.Event) -> Iterator[str]:
        """Поток текста ответа. ClaudeUnavailable — если Claude не начал отвечать (можно отдать ход Groq)."""
        if self.alive() and time.time() - self.last_use > RESET_AFTER:
            log.info("🧠 долгий простой — новая сессия Claude")
            self.stop()
        if not self.alive():
            self._spawn()
        if not self.turn_lock.acquire(timeout=10):
            raise ClaudeUnavailable("предыдущий ход Claude ещё не закончился")
        try:
            yield from self._turn(text, cancel)
        finally:
            self.last_use = time.time()
            self.turn_lock.release()

    def _turn(self, text: str, cancel: threading.Event) -> Iterator[str]:
        while not self.events.empty():  # хвосты прошлого хода
            self.events.get_nowait()
        try:
            self._send({"type": "user", "message": {"role": "user", "content": text}})
        except (BrokenPipeError, OSError, AttributeError) as e:
            self.stop()
            self._log_stderr_tail()
            raise ClaudeUnavailable(f"процесс Claude недоступен: {e}")
        t0 = time.time()
        got_event, spoke, new_message, ends_space, tail = False, False, False, False, ""
        silent_tool: list[str] | None = None  # [имя, начало аргументов] инструмента, взятого без единого слова
        while True:
            if cancel.is_set():
                self._interrupt()
                return
            limit = FIRST_EVENT_TIMEOUT if not got_event else TURN_TIMEOUT
            if time.time() - t0 > limit:
                self.stop()
                if not got_event:
                    raise ClaudeUnavailable("Claude молчит")
                log.warning("🧠 ход Claude длиннее %.0f с — прерван", TURN_TIMEOUT)
                return
            try:
                ev = self.events.get(timeout=0.2)
            except queue.Empty:
                continue
            got_event = True
            kind = ev.get("type")
            if kind == "_eof":
                self.proc = None
                if not spoke:
                    time.sleep(0.1)  # stderr успевает дописаться
                    self._log_stderr_tail()
                    raise ClaudeUnavailable("процесс Claude завершился")
                return
            if kind == "stream_event":
                e = ev.get("event", {})
                if e.get("type") == "message_start":
                    new_message = True
                if e.get("type") == "content_block_start" and e.get("content_block", {}).get("type") == "tool_use":
                    if not spoke:
                        # Claude молча взялся за инструмент: до ответа ещё 3–4 с — пусть владелец слышит, что услышан
                        silent_tool = [e["content_block"].get("name", ""), ""]
                    elif not ends_space:
                        # То же для его собственных слов: «Секунду, смотрю.» ждало конца ping 12 с (05.11 09:31)
                        ends_space = True
                        yield " " if tail in tuple(".!?…") else ". "
                d = e.get("delta", {})
                if silent_tool:
                    if d.get("type") == "input_json_delta":
                        silent_tool[1] += d.get("partial_json", "")
                    word = ack(*silent_tool, complete=e.get("type") not in ("content_block_start", "content_block_delta"))
                    if word:
                        log.info("🧠 claude: первое слово («%s», %s) через %.2f с", word, silent_tool[0].removeprefix(MCP),
                                 time.time() - t0)
                        silent_tool, spoke, ends_space = None, True, True
                        yield word + " "  # пробел: без него голос ждёт продолжения фразы
                    continue
                if d.get("type") == "text_delta" and d.get("text"):
                    out = d["text"]
                    if new_message and spoke and not ends_space and not out[0].isspace():
                        out = " " + out  # текст до и после инструмента — не слитно
                    new_message = False
                    if not spoke:
                        log.info("🧠 claude: первое слово через %.2f с", time.time() - t0)
                    spoke, ends_space, tail = True, out[-1].isspace(), out.rstrip()[-1:]
                    yield out
            elif kind == "assistant":
                for block in ev.get("message", {}).get("content", []):
                    if block.get("type") == "tool_use" and not block.get("name", "").startswith("mcp__jarvis__"):
                        log.info("🔧 claude: %s(%s)", block.get("name"), json.dumps(block.get("input"), ensure_ascii=False)[:160])
            elif kind == "result":
                log.info("🧠 claude: ход за %.2f с%s", time.time() - t0,
                         "" if not ev.get("is_error") else f" (ошибка: {str(ev.get('result'))[:120]})")
                if ev.get("is_error") and not spoke:
                    # подписка истекла, лимит, сеть: ход отдаём запасной модели, а не молчим
                    raise ClaudeUnavailable(f"claude: {str(ev.get('result'))[:160]}")
                return

    def _interrupt(self) -> None:
        """Перебили: просим Claude остановиться и дочитываем ход до конца, чтобы не мешал следующему."""
        try:
            self._send({"type": "control_request", "request_id": f"req_{uuid.uuid4().hex[:8]}",
                        "request": {"subtype": "interrupt"}})
        except (BrokenPipeError, OSError, AttributeError):
            self.stop()
            return
        deadline = time.time() + 8
        while time.time() < deadline:
            try:
                ev = self.events.get(timeout=0.3)
            except queue.Empty:
                continue
            if ev.get("type") in ("result", "_eof"):
                return
        log.warning("🧠 Claude не остановился — перезапуск сессии")
        self.stop()
