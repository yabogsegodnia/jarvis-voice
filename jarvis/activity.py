"""Сколько владелец за компьютером и в игре, и когда ему об этом сказать.

Раз в 30 с смотрит на активное окно: только класс и полноэкранность, заголовки не хранит. В игре не перебивает:
когда лимит превышен, раз в 40 с показывает модели кадр окна игры (и только его) и говорит, лишь если она дважды
подряд ответила, что сейчас можно: пауза, смерть, поиск матча, меню. Вышел из игры — тоже подходящий момент.
Данные — в отдельном файле: база разговоров от этого не меняется (её свежесть проверяет ночной разбор).
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import logging
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

from . import tools

log = logging.getLogger("jarvis.activity")

SAMPLE = 30.0       # с: как часто смотреть на активное окно
PROBE = 40.0        # с: как часто смотреть на кадр игры, когда пора сказать
CONFIRM = 7.0       # с: вторая проверка: одна ошибка модели не должна прервать бой
SLEPT = 300.0       # с: такая дыра между замерами — компьютер спал, время не считаем
IDLE_AFTER = 300.0  # с без клавиатуры и мыши — владелец не за компьютером (06.11 ночь с открытым окном засчиталась как 10 ч)
STREAM_SHARE = 0.05 # доля времени видеодекодера: идёт стрим GeForce NOW, а не библиотека игр
KEEP_DAYS = 14

_GAME = re.compile(r"^(geforcenow|steam_app.*|gamescope|dota2?|cs2)$", re.I)

MOMENT_PROMPT = ("Это кадр из компьютерной игры владельца. Можно ли сейчас заговорить с ним, не мешая игре?\n"
                 "МОЖНО: игра на паузе; персонаж мёртв и ждёт возрождения (в Dota 2 мир становится серым и идёт "
                 "таймер); поиск матча, лобби, меню, библиотека игр, загрузка, экран итогов.\n"
                 "НЕЛЬЗЯ: персонаж жив и им управляют, идёт бой или обычная игра; выбор героя или любой выбор "
                 "на время.\nСомневаешься — НЕЛЬЗЯ. Ответь одним словом: МОЖНО или НЕЛЬЗЯ.")


def human(seconds: float) -> str:
    """«2 часа 20 минут»: с точностью до десяти минут, как сказал бы человек."""
    hours, minutes = divmod(int(round(seconds / 600)) * 10, 60)
    n = hours % 100
    word = "часов" if 11 <= n <= 14 else {1: "час", 2: "часа", 3: "часа", 4: "часа"}.get(hours % 10, "часов")
    parts = ([f"{hours} {word}"] if hours else []) + ([f"{minutes} минут"] if minutes else [])
    return " ".join(parts) or "меньше десяти минут"


def stream_video_ns() -> int:
    """Время работы видеодекодера у процессов GeForce NOW: растёт, только пока идёт стрим."""
    total = 0
    pids = subprocess.run(["pgrep", "-f", "GeForceNOW"], capture_output=True, text=True, timeout=3).stdout.split()
    for pid in pids:
        for f in glob.glob(f"/proc/{pid}/fdinfo/*"):
            try:
                with open(f) as fh:
                    for line in fh:
                        if line.startswith("drm-engine-video:"):
                            total += int(line.split()[1])
            except (OSError, ValueError, IndexError):
                continue
    return total


class Activity:
    def __init__(self, settings, announce: Callable[..., None], path: Path | None = None, *,
                 active: Callable[[], dict | None] = None, locked: Callable[[], bool] = lambda: False,
                 idle: Callable[[], bool] = lambda: False,
                 video_ns: Callable[[], int] = stream_video_ns, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep,
                 spawn: Callable[[Callable[[], None]], None] = None, look: Callable[[], bool | None] = None):
        self.s = settings
        self.announce = announce
        self.path = path or settings.data_dir / "activity.json"
        self.active = active or tools.active_client
        self.locked, self.idle, self.video_ns, self.clock, self.sleep = locked, idle, video_ns, clock, sleep
        self.spawn = spawn or (lambda fn: threading.Thread(target=fn, daemon=True, name="game-moment").start())
        self.look = look or self._look
        self.lock = threading.RLock()
        self.data = self._load()
        self.last_sample = 0.0
        self.last_probe = 0.0
        self.last_class = ""
        self.last_video: tuple[float, int] | None = None
        self.in_game = False
        self.at_pc = False
        self.switched = False
        self.probing = False

    # хранение ----------------------------------------------------------------
    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        data.setdefault("days", {})
        data.setdefault("session", {"game": 0.0, "game_last": 0.0, "game_next": 0.0, "pc": 0.0, "pc_last": 0.0, "pc_next": 0.0})
        data.setdefault("limits", {})
        data.setdefault("snooze_until", 0.0)
        return data

    def _save(self) -> None:
        days = self.data["days"]
        for old in sorted(days)[:-KEEP_DAYS]:
            del days[old]
        tmp = self.path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError as e:
            log.warning("activity: не удалось сохранить: %s", e)

    def _today(self, now: float) -> dict:
        key = dt.datetime.fromtimestamp(now).strftime("%Y-%m-%d")
        return self.data["days"].setdefault(key, {"pc": 0.0, "game": 0.0, "apps": {}})

    # пределы ----------------------------------------------------------------
    def limit(self, kind: str) -> float:
        return self.data["limits"].get(kind, getattr(self.s, f"{kind}_limit_min")) * 60.0

    def _next(self, kind: str) -> float:
        return self.data["session"][f"{kind}_next"] or self.limit(kind)

    def _due(self) -> str | None:
        s = self.data["session"]
        for kind in ("game", "pc"):
            if kind == "pc" and self.in_game:
                continue
            if self.limit(kind) and s[kind] >= self._next(kind):
                return kind
        return None

    # замер ------------------------------------------------------------------
    def _is_game(self, w: dict, now: float) -> bool:
        cls = w.get("class", "")
        if not _GAME.match(cls):
            return False
        if cls.lower() != "geforcenow" or w.get("fullscreen"):
            return True
        # GeForce NOW в окне: библиотека игр или стрим — решает видеодекодер
        ns = self.video_ns()
        last, self.last_video = self.last_video, (now, ns)
        return bool(last) and now > last[0] and (ns - last[1]) / ((now - last[0]) * 1e9) > STREAM_SHARE

    def _sample(self, now: float) -> None:
        elapsed = now - self.last_sample if self.last_sample else 0.0
        if elapsed > SLEPT:
            elapsed = 0.0
        self.last_sample = now
        w = None if self.locked() or self.idle() else self.active()
        with self.lock:
            s = self.data["session"]
            self.at_pc = bool(w and w.get("class"))
            if not self.at_pc:
                self.in_game = False
                return
            cls = w["class"]
            self.switched = self.switched or (bool(self.last_class) and cls != self.last_class)
            self.last_class = cls
            self.in_game = self._is_game(w, now)
            gap = self.s.break_min * 60
            if s["pc_last"] and now - s["pc_last"] > gap:
                s.update(pc=0.0, pc_next=0.0)
            s["pc"] += elapsed
            s["pc_last"] = now
            day = self._today(now)
            day["pc"] += elapsed
            day["apps"][cls] = day["apps"].get(cls, 0.0) + elapsed
            if self.in_game:
                if s["game_last"] and now - s["game_last"] > gap:
                    s.update(game=0.0, game_next=0.0)
                s["game"] += elapsed
                s["game_last"] = now
                day["game"] += elapsed
            self._save()

    # когда сказать -----------------------------------------------------------
    def tick(self) -> None:
        now = self.clock()
        if now - self.last_sample >= SAMPLE:
            self._sample(now)
        if not self.at_pc or self.probing or now < self.data["snooze_until"]:
            return
        kind = self._due()
        if kind == "pc":
            if self.switched:  # смена окна — естественная граница между делами; экран при этом не смотрим
                self._tell("pc")
        elif kind == "game":
            if not self.in_game:
                self._tell("game")  # вышел из игры: самое время
            elif now - self.last_probe >= PROBE:
                self.last_probe = now
                self.probing = True
                self.spawn(self._probe)
        self.switched = False

    def _probe(self) -> None:
        try:
            if self.look():
                self.sleep(CONFIRM)
                if self.look():
                    self._tell("game")
        finally:
            self.probing = False

    def _look(self) -> bool | None:
        """Можно ли заговорить: кадр окна игры и вопрос модели. None — не удалось понять, молчим."""
        w = self.active()
        if not w or not _GAME.match(w.get("class", "")):
            return True  # уже не в игре
        if not self.s.watch_game_frames:
            return None
        try:
            reply = tools.ask_vision(self.s, tools.window_frame(w), MOMENT_PROMPT).strip().upper()
        except Exception as e:
            log.info("🎮 кадр: не удалось (%s)", str(e)[:80])
            return None
        log.info("🎮 кадр: %s", reply[:30])
        return "МОЖНО" in reply and "НЕЛЬЗЯ" not in reply

    def _tell(self, kind: str) -> None:
        now = self.clock()
        with self.lock:
            s = self.data["session"]
            if kind == "game":
                text = f"Вы играете уже {human(s['game'])}."
            else:
                text = f"Вы за компьютером уже {human(s['pc'])} без перерыва."
            hour = dt.datetime.fromtimestamp(now).hour
            if hour >= 23 or hour < 6:
                text += " И уже поздно."
            # оба счётчика вперёд: одного напоминания достаточно, второе сразу следом раздражало бы
            for k in ("game", "pc"):
                s[f"{k}_next"] = s[k] + getattr(self.s, f"{k}_repeat_min") * 60.0
            self._save()
        log.info("⏰ %s", text)
        # urgent: тихие часы — чтобы не будить, а он сидит за компьютером. listen: можно сразу ответить
        self.announce(text, urgent=True, listen=True)

    # для инструмента и обстановки --------------------------------------------
    def summary(self) -> str:
        day = self._today(self.clock())
        if not day["pc"]:
            return ""
        text = f"за компьютером {human(day['pc'])}"
        return text + (f", в игре {human(day['game'])}" if day["game"] >= 300 else "")

    def status(self) -> str:
        day = self._today(self.clock())
        s = self.data["session"]
        apps = sorted(day["apps"].items(), key=lambda kv: -kv[1])[:4]
        lines = [f"Сегодня {self.summary() or 'за компьютером ещё меньше десяти минут'}."]
        if apps:
            lines.append("Больше всего: " + ", ".join(f"{a} {human(v)}" for a, v in apps) + ".")
        lines.append(f"Без перерыва: за компьютером {human(s['pc'])}, в игре {human(s['game'])}.")
        limit = self.limit("game")
        lines.append(f"Напомню об игре после {human(limit)}." if limit else "Напоминания об игре выключены.")
        if self.data["snooze_until"] > self.clock():
            when = dt.datetime.fromtimestamp(self.data["snooze_until"]).strftime("%d.%m %H:%M")
            lines.append(f"Напоминания отложены до {when}.")
        return " ".join(lines)

    def snooze(self, minutes: int) -> str:
        now = self.clock()
        if minutes > 0:
            until = now + minutes * 60
        else:  # до завтрашнего утра
            morning = dt.datetime.fromtimestamp(now).replace(hour=6, minute=0, second=0, microsecond=0)
            if morning.timestamp() <= now:
                morning += dt.timedelta(days=1)
            until = morning.timestamp()
        with self.lock:
            self.data["snooze_until"] = until
            self._save()
        return f"Напоминания отложены до {dt.datetime.fromtimestamp(until):%H:%M}."

    def set_limit(self, minutes: int) -> str:
        with self.lock:
            self.data["limits"]["game"] = max(0, int(minutes))
            self.data["session"]["game_next"] = 0.0
            self.data["snooze_until"] = 0.0
            self._save()
        return f"Буду напоминать после {human(minutes * 60)} игры." if minutes else "Напоминания об игре выключены."
