"""Проактивность: приветствие, напоминания и таймеры, батарея, перегрев, возвращение к компьютеру."""
from __future__ import annotations

import datetime as dt
import logging
import os
import subprocess
import threading
import time
from typing import Callable

from . import persona, tools
from .config import Settings
from .memory import Memory

log = logging.getLogger("jarvis.proactive")

TICK = 5.0


class Proactive:
    def __init__(self, settings: Settings, memory: Memory, announce: Callable[..., None]):
        self.s = settings
        self.memory = memory
        self.announce = announce  # announce(text, sound=None, urgent=False)
        self._wake = threading.Event()
        self._battery_warned: set[int] = set()
        self._hot_ticks = 0
        self._last_hot_warn = 0.0
        self._locked_since: float | None = None
        self.activity = None  # время за компьютером (activity.py), подключает демон

    def quiet(self, now: dt.datetime | None = None) -> bool:
        h = (now or dt.datetime.now()).hour
        qs, qe = self.s.quiet_start, self.s.quiet_end
        return (h >= qs or h < qe) if qs > qe else (qs <= h < qe)

    def wake(self) -> None:
        """Новый таймер/напоминание — пересчитать без ожидания тика."""
        self._wake.set()

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name="proactive").start()

    # приветствие --------------------------------------------------------------
    def greeting(self) -> str:
        now = dt.datetime.now()
        a = self.s.address
        parts = [f"{persona.part_of_day(now.hour)}, {a}. Сейчас {now:%H:%M}."]
        try:
            w = tools.weather_data(self.s.latitude, self.s.longitude, self.s.timezone)
            c, d = w["current"], w["daily"]
            parts.append(f"В городе {self.s.city} {c['temperature_2m']:+.0f}, {tools.WMO.get(c['weather_code'], '')}"
                         f", днём до {d['temperature_2m_max'][0]:+.0f}.")
            if d["precipitation_probability_max"][0] >= 60:
                parts.append("Возьмите зонт, вероятен дождь.")
        except Exception as e:
            log.warning("погода для приветствия: %s", e)
        b = tools.battery()
        if b and not b[1] and b[0] <= 30:
            parts.append(f"Заряд батареи {b[0]}%, стоит подключить зарядку.")
        today_end = dt.datetime.combine(now.date(), dt.time(23, 59)).timestamp()
        upcoming = [r for r in self.memory.pending_reminders() if r[1] <= today_end]
        if upcoming:
            first = upcoming[0]
            parts.append(f"Ближайшее напоминание в {dt.datetime.fromtimestamp(first[1]):%H:%M}: {first[2]}."
                         + (f" И ещё {len(upcoming) - 1}." if len(upcoming) > 1 else ""))
        parts.append("Все системы в норме.")
        note = self._night_note()
        if note:
            parts.append(note)
        return " ".join(parts)

    def _night_note(self) -> str:
        """Итог ночного улучшения (bin/jarvis-improve): звучит один раз, при следующем приветствии."""
        path = self.s.data_dir / "improve_note.txt"
        try:
            text = path.read_text(encoding="utf-8").strip()
            path.unlink()
        except OSError:
            return ""
        return f"Ночью я поработал над собой: {text}" if text else ""

    def maybe_greet(self) -> None:
        last = float(self.memory.get("last_greeting", "0") or 0)
        if self.s.greet_on_start and not self.quiet() and time.time() - last > 4 * 3600:
            self.memory.set("last_greeting", str(time.time()))
            self.announce(self.greeting())

    # цикл ---------------------------------------------------------------------
    def _loop(self) -> None:
        while True:
            try:
                self._tick()
            except Exception:
                log.exception("proactive tick failed")
            self._wake.wait(TICK)
            self._wake.clear()

    def _tick(self) -> None:
        now = time.time()
        a = self.s.address
        if self.activity is not None and not tools.dry():
            self.activity.locked = lambda: bool(_session_locked())
            self.activity.tick()
        away = self.activity is not None and (self.activity.locked() or self.activity.idle())
        for rid, due, text, kind in self.memory.due_reminders(now):
            if kind == "presence" and away:
                continue  # владелец не за компьютером — напомним, когда вернётся
            self.memory.complete_reminder(rid)
            late = now - due > 120 and kind != "presence"
            if kind == "timer":
                msg = f"{a.capitalize()}, время вышло" + (f": {text}." if text and text != "таймер" else ".")
            else:
                msg = f"{a.capitalize()}, напоминаю: {text}." + (" Простите, с опозданием." if late else "")
            self.announce(msg, sound="alarm", urgent=True)  # таймеры и напоминания звучат и в тихие часы

        b = tools.battery()
        if b:
            pct, plugged = b
            if plugged:
                self._battery_warned.clear()
            else:
                for th in sorted(self.s.battery_warn):
                    if pct <= th and th not in self._battery_warned:
                        self._battery_warned.update(t for t in self.s.battery_warn if t >= th)
                        crit = th <= 10
                        self.announce(f"{a.capitalize()}, заряд батареи {pct}%."
                                      + (" Рекомендую подключить питание немедленно." if crit else " Стоит подумать о зарядке."),
                                      urgent=crit)
                        break

        t = tools.cpu_temp()
        if t is not None:
            self._hot_ticks = self._hot_ticks + 1 if t >= self.s.cpu_temp_warn else 0
            if self._hot_ticks >= 4 and now - self._last_hot_warn > 1800:
                self._last_hot_warn = now
                self.announce(f"{a.capitalize()}, процессор разогрелся до {t:.0f}°. Возможно, стоит дать ему передышку.")

        locked = _session_locked()
        if locked is True and self._locked_since is None:
            self._locked_since = now
        elif locked is False and self._locked_since is not None:
            away = now - self._locked_since
            self._locked_since = None
            if away >= self.s.welcome_back_after and not self.quiet():
                self.announce(f"С возвращением, {a}. " + self.greeting().split(". ", 1)[-1])


def _session_locked() -> bool | None:
    sid = os.environ.get("XDG_SESSION_ID")
    cmd = ["loginctl", "show-session", sid, "-p", "LockedHint", "--value"] if sid else \
          ["loginctl", "show-session", "auto", "-p", "LockedHint", "--value"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=2).stdout.strip()
    except Exception:
        return None
    return {"yes": True, "no": False}.get(out)
