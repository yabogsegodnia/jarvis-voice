"""Владелец ушёл из дома: свет гаснет, компьютер выключается, если им никто не пользуется.

- Сигнал — смена на «ушёл» по /away с iPhone (presence.py), и только пока ноутбук дома. Сеть замечает уход лишь
  через 10 минут и путает его со спящим телефоном, поэтому её «ушёл» ничего не выключает.
- Сразу: подсветка стола и лампа выключаются через настройки deskglow (если он стоит), музыка и видео встают на паузу.
- Компьютер выключается, когда он простаивает: ввода нет IDLE_AFTER (activity.py) и не идёт скан (scanimage).
  До этого — уведомление и WARN секунд: тронуть мышь или клавиатуру — отмена, следующая попытка после нового
  простоя. Владелец вернулся — ожидание прекращается.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from . import tools
from .presence import run

log = logging.getLogger(__name__)

CHECK = 30.0  # с между проверками, пока владельца нет
WARN = 60.0   # с от уведомления до выключения
BUSY = (["pgrep", "-x", "scanimage"],)  # идёт скан: документ не должен оборваться


def lights_off() -> None:
    try:
        _, rgb_config = tools._lighting()
    except ValueError:
        return  # deskglow не стоит: гасить нечего
    cfg = rgb_config.load()
    rgb_config.switch_all(cfg, False, lamp=True)
    rgb_config.save(cfg)


class Leaving:
    def __init__(self, presence, at_pc: Callable[[], bool | None], lights: Callable[[], None] = lights_off,
                 sh: Callable[..., str] = run, wait: Callable[[float], None] = time.sleep):
        self.presence, self.at_pc, self.lights = presence, at_pc, lights
        self.sh, self.wait = sh, wait
        self.gen = 0  # номер ухода: старое ожидание видит, что владелец успел вернуться и уйти снова

    def changed(self, state: str, via: str) -> None:
        """Presence._set: состояние или источник сменились."""
        if state != "away" or via != "iPhone" or self.presence.foreign:
            return
        self.gen += 1
        threading.Thread(target=self.away, args=(self.gen,), daemon=True, name="leaving").start()

    def _still(self, gen: int) -> bool:
        return self.gen == gen and self.presence.state == "away"

    def _idle(self) -> bool:
        """Компьютер простаивает. None от at_pc — простой не узнать: не выключаем."""
        return self.at_pc() is False and not any(self.sh(cmd).strip() for cmd in BUSY)

    def away(self, gen: int) -> None:
        log.info("🏠 владелец ушёл: гашу свет")
        try:
            self.lights()
        except Exception:
            log.exception("уход: свет не выключился")
        self.sh(["playerctl", "-a", "pause"])
        while True:
            self.wait(CHECK)
            if not self._still(gen):
                return
            if not self._idle():
                continue
            self.sh(["notify-send", "-a", "Джарвис", "-u", "critical", "Компьютер выключится через минуту",
                     "Ты ушёл из дома. Тронь мышь или клавиатуру — не выключу."])
            self.wait(WARN)
            if self._still(gen) and self._idle():
                log.info("🏠 владельца нет, компьютер простаивает — выключаю")
                self.sh(["systemctl", "poweroff"])
                return
