"""Мозг: реплика → (мгновенная команда | модель с инструментами) → поток текста для голоса."""
from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Callable, Iterator

from . import fastpath, llm, media, notify, persona, tools
from .activity import IDLE_AFTER, Activity
from .claude_agent import STOPPED, UNPAID, ClaudeAgent, last_paragraph
from .claude_brain import ClaudeBrain, ClaudeUnavailable
from .config import CONFIG_DIR, Settings
from .idle import IdleWatch
from .memory import Memory
from .leaving import Leaving
from .presence import Presence
from .profile import Profile

log = logging.getLogger("jarvis.brain")

SESSION_GAP = 20 * 60   # тишина дольше — новый разговор (старый уходит в «конец прошлого разговора»)
MAX_TOOL_ROUNDS = 6


# Итог фоновой задачи целиком — в историю: вслух звучит последний абзац, и 26.11 на «а что было не так?» Джарвису
# нечем было ответить, кроме «программа открыта» (причина была в начале итога).
TASK_NOTE = "Итог фоновой задачи целиком (вслух прозвучал только конец): "
TASK_NOTE_MAX = 2000
CLAUDE_REST = 30 * 60  # с: после лимита или неоплаты Claude не дёргаем, каждый заведомый отказ стоил 1–2 с
_LIMIT = re.compile(r"limit|billing|quota", re.I)


class Brain:
    claude_down_until = 0.0

    def __init__(self, settings: Settings, memory: Memory, announce: Callable[[str], None],
                 wake_scheduler: Callable[[], None] = lambda: None):
        self.settings = settings
        self.memory = memory
        self.profile = Profile(Path(settings.profile_dir).expanduser() if settings.profile_dir else CONFIG_DIR)
        for fact in memory.drain_legacy_facts():  # однократный перенос из старой таблицы фактов
            self.profile.remember(fact)
        self.announce = announce
        self.wake_scheduler = wake_scheduler
        self.openclaw = llm.OpenClaw(settings.openclaw_model)
        self.providers = llm.build(settings, self.openclaw)
        self.claude = ClaudeAgent(settings.data_dir / "claude_sessions.json", settings.claude_model, settings.claude_bg_model)
        watch = None if tools.dry() else IdleWatch(IDLE_AFTER)  # тесты не подключаются к настоящему Wayland
        self.activity = Activity(settings, announce, idle=(lambda: watch.idle) if watch else (lambda: False))
        self.presence = None if tools.dry() else \
            Presence(settings, at_pc=lambda: (not watch.idle) if watch.ok else None)  # кто дома (presence.py)
        if self.presence:  # ушёл из дома — свет гаснет, простаивающий компьютер выключается
            self.presence.on_change = Leaving(self.presence, self.presence.at_pc).changed
        quiet = None if tools.dry() else IdleWatch(tools.QUIET_AFTER)
        if quiet:  # куда открывать окна (tools.free_workspace)
            tools.owner_idle = lambda: quiet.idle and not self.activity.in_game
        self.last_turn = 0.0
        self.session_start = time.time()
        self.end_conversation = False  # выставляется мгновенными командами вроде «спасибо»
        self.last_provider = ""
        self.tool_running = threading.Event()  # для индикации «думаю», пока идёт инструмент
        self.tasks: dict[float, str] = {}  # фоновые задачи Claude: начало → описание
        self.task_lock = threading.Lock()
        self.task_more: list[str] = []  # дополнения владельца к идущей задаче
        self.tasks_stopped: set[float] = set()  # остановлены владельцем: без отчёта
        self.claude_brain = ClaudeBrain(settings.claude_brain_model, settings.data_dir,
                                        lambda: persona.claude_system(self.profile.soul(), self.profile.user()),
                                        settings.claude_brain_effort) \
            if settings.brain == "claude" else None
        self.claude_seen = time.time()  # реплики позже этого Claude не слышал (мгновенные команды, Groq, объявления)

    # контекст ---------------------------------------------------------------
    def _situation(self) -> dict:
        b = tools.battery()
        playing = ""
        try:
            playing = media.now_playing()
        except Exception:
            pass
        output = ""
        try:
            output = tools.current_output()
            output += f", громкость {tools.volume_get()}%"
        except Exception:
            pass
        return {
            "Активное окно": tools.active_window(),
            "Звук идёт в": output,
            "Батарея": f"{b[0]}%{' (заряжается)' if b[1] else ''}" if b else "",
            "Играет": playing,
            "Сегодня": self.activity.summary(),
            "Дома": self.presence.summary() if self.presence else "",
            "Фоновые задачи Claude (ещё идут)": "; ".join(f"{t[:120]} ({(time.time() - t0) / 60:.0f} мин)"
                                                         for t0, t in list(self.tasks.items())),
        }

    def _messages(self, text: str) -> list[dict]:
        now = time.time()
        if now - self.last_turn > SESSION_GAP:
            self.session_start = now
        system = persona.system_prompt(
            self.settings, soul=self.profile.soul(), user=self.profile.user(),
            earlier=self.memory.earlier(self.session_start, 6) if now - self.last_turn > SESSION_GAP else [],
            situation=self._situation())
        return [{"role": "system", "content": system}, *self.memory.recent(self.session_start, 16),
                {"role": "user", "content": text}]

    # ход --------------------------------------------------------------------
    def respond(self, text: str, cancel: threading.Event | None = None, by_name: bool = True) -> Iterator[str]:
        """Поток текста ответа. Пустой поток — модель решила промолчать.
        by_name=False: реплика услышана без имени, в окне продолжения — возможно, она не Джарвису."""
        cancel = cancel or threading.Event()
        self.end_conversation = False
        fast = fastpath.handle(text, self.settings.address)
        if fast:
            self.last_provider = "fast"
            self.end_conversation = fast.end_conversation
            reply = persona.drop_empty_address(fast.reply)
            self._log_turn(text, reply)
            yield reply
            return

        notice = ""
        if self.claude_brain is not None and self.claude_brain.available() and time.time() >= self.claude_down_until:
            said = []
            try:
                for delta in self._claude(text, cancel, by_name):
                    said.append(delta)
                    yield delta
                return
            except ClaudeUnavailable as e:
                log.warning("Claude не ответил (%s) — отвечает Groq", e)
                if said:
                    return
                # владелец слышит, почему ответы стали проще
                if UNPAID.search(str(e)):
                    self.claude_down_until, notice = time.time() + CLAUDE_REST, persona.CLAUDE_UNPAID
                elif _LIMIT.search(str(e)):
                    self.claude_down_until, notice = time.time() + CLAUDE_REST, persona.CLAUDE_DOWN
            finally:
                if said:
                    self._log_turn(text, "".join(said))
                    self.claude_seen = time.time()

        messages = self._messages(text)
        said: list[str] = []
        try:
            if notice:
                said.append(notice)
                yield notice
            for delta in drop_repeated_sentences(self._run(messages, cancel)):
                said.append(delta)
                yield delta
        except llm.ProviderError as e:
            log.error("все модели недоступны: %s", e)
            msg = persona.ERR_BRAIN.format(a=self.settings.address)
            said = [msg]
            yield msg
        finally:
            self._log_turn(text, "".join(said))

    def _claude(self, text: str, cancel: threading.Event, by_name: bool = True) -> Iterator[str]:
        gate = _SilenceGate()
        for delta in drop_repeated_sentences(self.claude_brain.ask(self._claude_message(text, by_name), cancel)):
            out = gate.feed(delta)
            if out:
                yield out
        out = gate.flush()
        if out:
            yield out
        self.last_provider = f"claude:{self.claude_brain.model}"

    def _claude_message(self, text: str, by_name: bool = True) -> str:
        """Реплика для Claude: обстановка и то, что прошло мимо него, в квадратных скобках, потом слова владельца."""
        ctx = [f"Сейчас: {persona.now_text()}"] + [f"{k}: {v}" for k, v in self._situation().items() if v]
        missed = self.memory.recent(self.claude_seen, 8)
        if missed:
            ctx.append("Без тебя было: " + " | ".join(
                f"{'Владелец' if m['role'] == 'user' else 'Джарвис'}: "
                f"{m['content'][:TASK_NOTE_MAX if m['content'].startswith(TASK_NOTE) else 150]}" for m in missed))
        if not by_name:
            ctx.append(persona.NO_NAME)
        return "[" + "; ".join(ctx) + "]\n" + text

    def _log_turn(self, user: str, reply: str) -> None:
        self.last_turn = time.time()
        reply = reply.replace(persona.SILENT, "")
        if reply.strip() and reply.strip() != persona.SILENT:
            self.memory.add_turn("user", user)
            self.memory.add_turn("assistant", reply)

    def _run(self, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        """Цикл «модель ↔ инструменты» с переходом на следующий провайдер при сбое до первого слова."""
        schemas = tools.schemas()
        tool_author = None  # провайдер, вызвавший инструменты: другие получают историю «плоским» текстом
        spoke = False
        repeat_of = ""  # что прозвучало перед вызовом инструмента: если модель начнёт с того же — вырежем
        for _round in range(MAX_TOOL_ROUNDS):
            calls = None
            last_err: Exception | None = None
            candidates = [p for p in self.providers if not p.resting()] or self.providers[-1:]
            for provider in candidates:
                if cancel.is_set():
                    return
                text_parts: list[str] = []
                gate = _SilenceGate()
                msgs = messages if tool_author in (None, provider.name) else flatten(messages)
                said_now = ""  # что уже прозвучало в этом раунде — текст идёт в голос сразу, без ожидания
                cut = _RepeatCut(repeat_of)
                try:
                    t0 = time.time()
                    for kind, payload in provider.stream(msgs, schemas if provider.supports_tools else None, cancel):
                        if kind == "text":
                            text_parts.append(payload)
                            out = cut.feed(gate.feed(payload))
                            if out and spoke and not said_now and not out[0].isspace():
                                out = " " + out
                            if out:
                                spoke = True
                                said_now += out
                                yield out
                        elif kind == "tool_calls":
                            calls = payload
                    out = cut.feed(gate.flush()) + cut.flush()
                    if out:
                        spoke = True
                        said_now += out
                        yield out
                    self.last_provider = provider.name
                    log.info("%s ответил за %.2f с", provider.name, time.time() - t0)
                    break
                except llm.ProviderError as e:
                    last_err = e
                    if text_parts:  # ответ уже звучит — второй раз не начинаем
                        raise
                    log.warning("%s не ответил: %s", provider.name, str(e)[:160])
                    continue
            else:
                raise llm.ProviderError(str(last_err) if last_err else "нет провайдеров")

            if not calls:
                if not spoke and tool_author and not gate.silent:
                    yield persona.pick(persona.DONE, self.settings.address)  # модель сделала дело и промолчала
                return
            if tool_author not in (None, provider.name):
                messages[:] = flatten(messages)
            tool_author = provider.name
            messages.append({"role": "assistant", "content": "".join(text_parts) or None, "tool_calls": calls})
            if said_now.strip():
                # модель успела что-то сказать до вызова — пусть не повторяется (и _RepeatCut подстрахует)
                repeat_of = said_now
                messages.append({"role": "system", "content": f"Ты уже произнёс вслух: «{said_now.strip()}». "
                                 "После инструмента не повторяй это — только добавь новое или поправь, если нужно."})
            if not spoke:
                slow = next((c["function"]["name"] for c in calls if c["function"]["name"] in persona.FILLER), None)
                if slow:
                    spoke = True
                    yield persona.pick(persona.FILLER[slow], self.settings.address) + " "
            self.tool_running.set()
            try:
                for c in calls:
                    if cancel.is_set():
                        return
                    name, args = c["function"]["name"], c["function"]["arguments"]
                    t0 = time.time()
                    result = tools.call(self, name, args, turn=cancel)
                    log.info("🔧 %s(%s) → %.2f с: %s", name, args[:120], time.time() - t0, result[:160].replace("\n", " | "))
                    messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
            finally:
                self.tool_running.clear()
        yield persona.drop_empty_address(f"Прошу прощения, {self.settings.address}, задача оказалась запутаннее, чем я ожидал.")

    # делегирование ----------------------------------------------------------
    def delegate(self, task: str, background: bool = True, quick: bool = False) -> str:
        """Тяжёлое — Claude Code (память, скиллы, весь компьютер); без него — агент OpenClaw.
        Всегда в фоне: Claude думает 15+ с, а ход не должен держать музыку на паузе и молчать.
        Задача идёт — новая просьба дописывается к ней: 19.11 четыре копии задачи про коврик отчитались подряд."""
        with self.task_lock:
            if self.tasks:
                self.task_more.append(task)
                return ("Фоновая задача ещё идёт: это передано ей как дополнение, итог прозвучит один, общий. "
                        "Скажи владельцу коротко, что учёл, не начиная с «Принял» — это слово уже прозвучало.")
            tid = time.time()
            self.tasks[tid] = task

        def work():
            text = ""
            stopped = lambda: tid in self.tasks_stopped  # noqa: E731 — отменили, пока запускался следующий claude
            try:
                text = self._delegate_run(task, True, 1800, quick, stopped)
                while text != STOPPED and not stopped() and (more := self._task_additions(tid)):
                    text = self._delegate_run(persona.TASK_MORE + "\n".join(f"- {m}" for m in more), True, 1800, quick,
                                              stopped)
            except Exception as e:
                log.exception("фоновая задача упала")
                text = f"Ошибка: {e}"
            finally:
                with self.task_lock:
                    stopped = tid in self.tasks_stopped or text == STOPPED
                    self.tasks_stopped.discard(tid)
                    self.tasks.pop(tid, None)
                    self.task_more.clear()  # после падения дополнения уже не к чему приложить
            if stopped:  # владелец сам остановил: отчёт «задача не удалась» был бы враньём
                log.info("⏹ фоновая задача остановлена владельцем: %s", task[:120])
                self.memory.add_turn("assistant", f"Фоновую задачу остановил владелец: {task[:300]}")
                return
            self._report(text)

        threading.Thread(target=work, daemon=True, name="delegate-bg").start()
        return "Задача передана Claude в фоне; итог прозвучит сам по готовности. Скажи владельцу коротко, что занялся, не начиная с «Принял» — это слово уже прозвучало."

    def cancel_tasks(self) -> int:
        """Остановить все фоновые задачи и их дополнения. Возвращает, сколько задач шло."""
        with self.task_lock:
            n = len(self.tasks)
            self.tasks_stopped.update(self.tasks)
            self.task_more.clear()
        self.claude.cancel_all()
        return n

    def _task_additions(self, tid: float) -> list[str]:
        """Пусто — задача закрывается под тем же замком, иначе просьба между проверкой и закрытием потерялась бы."""
        with self.task_lock:
            more, self.task_more = self.task_more, []
            if not more:
                self.tasks.pop(tid, None)
            return more

    def _report(self, text: str) -> None:
        """Итог вслух; звук на ПК выключен — уведомлением на столе и в Telegram (просьба владельца 19.11)."""
        cap = self.settings.address.capitalize()
        failed = text.startswith("Ошибка")
        spoken = re.sub(r"^Ошибка( агента)?:\s*", "", last_paragraph(text)) if failed else last_paragraph(text)
        spoken = spoken.replace(persona.SILENT, "").strip()  # 27.11 и 04.12 агент ответил «[тишина]» — это не «готово»
        line = (f"{cap}, задача не удалась: {spoken}" if failed else f"{cap}, готово. {spoken}" if spoken
                else f"{cap}, задача завершилась, но агент ничего не ответил.")
        line = persona.drop_empty_address(line)
        if text.strip() and text.strip() != spoken:
            self.memory.add_turn("assistant", TASK_NOTE + text.strip()[:TASK_NOTE_MAX])
        if not tools.dry() and tools.sound_off():
            log.info("🔇 звук выключен — итог задачи текстом: %s", line[:140])
            notify.report("Джарвис: задача не удалась" if failed else "Джарвис: задача готова", text or line)
            self.memory.add_turn("assistant", line)  # чтобы «ну что там с задачей?» имело контекст
            return
        self.announce(line, "ready")

    def _delegate_run(self, task: str, background: bool, timeout: float, quick: bool = False,
                      stopped: Callable[[], bool] = lambda: False) -> str:
        if self.claude.available():
            return self.claude.run(task, background, timeout, quick, stopped)
        if not self.openclaw.available():
            return "Ошибка: ни Claude Code, ни OpenClaw недоступны."
        system = ("Задачу передал голосовой ассистент Джарвис от имени владельца. Выполни её полностью сам. "
                  "В конце дай итог одним-тремя предложениями простой речью для озвучки: без markdown, ссылок и списков.")
        return "".join(self.openclaw.run(task, session="agent:main:jarvis-bg" if background else "agent:main:jarvis-delegate",
                                         system=system,
                                         model=self.settings.delegate_bg_model if background and not quick else self.settings.delegate_model,
                                         thinking="medium" if background and not quick else "low", timeout=timeout))


def flatten(messages: list[dict]) -> list[dict]:
    """История с вызовами инструментов → обычный текст. Нужна, когда ход продолжает другой провайдер:
    чужие tool_calls (без подписей Gemini, с чужими id) провайдеры отвергают."""
    out = []
    names = {c["id"]: c["function"]["name"] for m in messages for c in m.get("tool_calls") or []}
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = "; ".join(f"{c['function']['name']}({c['function']['arguments']})" for c in m["tool_calls"])
            out.append({"role": "assistant", "content": ((m.get("content") or "") + f" [вызвал инструменты: {calls}]").strip()})
        elif m["role"] == "tool":
            out.append({"role": "user", "content": f"[результат инструмента {names.get(m['tool_call_id'], '')}]: {m['content']}"})
        else:
            out.append(m)
    return out


_SENT_END = re.compile(r"[.!?…]+(?=\s|[А-ЯЁA-Z]|$)")


def drop_repeated_sentences(deltas: Iterator[str]) -> Iterator[str]:
    """«Наушники.Наушники.» → «Наушники.»: модель иногда дословно повторяет только что сказанное.
    Первое предложение идёт в голос сразу, по кускам: сравнивать его не с чем, а ждать его конца — терять
    полсекунды до первого звука. Следующие придерживаются до точки и сравниваются с предыдущим."""
    buf, last, streamed, first = "", "", 0, True
    for d in deltas:
        if not d.strip() and not buf.strip():
            # пробел между предложениями (перед инструментом): голос понимает по нему, что фраза кончилась
            buf = ""
            yield d
            continue
        buf += d
        while (m := _SENT_END.search(buf)):
            end = m.end()
            while end < len(buf) and buf[end].isspace():  # пробел после точки — с предложением: голосу он
                end += 1                                  # нужен, чтобы понять, что предложение кончилось
            sent, buf = buf[:end], buf[end:]
            key = _norm(sent)
            if first:
                first, out, streamed = False, sent[streamed:], 0
                last = key or last
                if out:
                    yield out
                continue
            if key and key == last:
                continue
            last = key or last
            yield sent
        if first and len(buf) > streamed:
            yield buf[streamed:]
            streamed = len(buf)
    rest = buf[streamed:] if first else buf
    if rest and (first or _norm(rest) != last):
        yield rest


class _RepeatCut:
    """Если ответ после инструмента начинается с того, что уже прозвучало до вызова, — вырезает повтор."""

    def __init__(self, said: str):
        self.target = _norm(said)
        self.buf = ""
        self.done = not self.target
        self.pad = False  # повтор вырезан целиком — следующему куску нужен пробел

    def feed(self, delta: str) -> str:
        if self.pad and delta.strip():
            self.pad = False
            return " " + delta.lstrip()
        if self.done or not delta:
            return delta
        self.buf += delta
        n = _norm(self.buf)
        if n.startswith(self.target):  # повтор целиком — выбрасываем его, остаток отдаём
            self.done = True
            rest, self.buf = _cut_prefix(self.buf, self.target), ""
            self.pad = not rest
            return " " + rest if rest else ""  # пробел после уже сказанного
        if self.target.startswith(n):  # пока совпадает — ждём
            return ""
        self.done = True
        out, self.buf = self.buf, ""
        return out

    def flush(self) -> str:
        out, self.buf = ("" if _norm(self.buf) and self.target.startswith(_norm(self.buf)) else self.buf), ""
        self.done = True
        return out


def _norm(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _cut_prefix(text: str, norm_prefix: str) -> str:
    """Отрезает от text начало, которое после нормализации равно norm_prefix."""
    seen = 0
    for i, ch in enumerate(text):
        if ch.isalnum():
            seen += 1
            if seen == len(norm_prefix):
                return text[i + 1:].lstrip(" .,!?—-")
    return ""


class _SilenceGate:
    """Придерживает начало ответа, пока не ясно, не «[тишина]» ли это."""

    def __init__(self):
        self.buf = ""
        self.open = False
        self.silent = False

    def feed(self, delta: str) -> str:
        if self.open:
            return delta
        if self.silent:
            return ""
        self.buf += delta
        head = self.buf.lstrip()
        if head and not persona.SILENT.startswith(head[:len(persona.SILENT)]) and not head.startswith(persona.SILENT):
            self.open = True
            out, self.buf = self.buf, ""
            return out
        if head.startswith(persona.SILENT):
            self.silent = True
        return ""

    def flush(self) -> str:
        if self.open or self.silent:
            return ""
        out, self.buf = self.buf, ""
        return "" if out.strip() == persona.SILENT else out
