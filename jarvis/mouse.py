"""Заряд беспроводной мыши Razer прямо через её донгл, без OpenRazer.

upower мыши Razer не видит (14.11.2026 Джарвис так и ответил: «система её не сообщает»), а OpenRazer требует
модуль ядра и свой демон. Донгл понимает тот же запрос, что шлёт OpenRazer (driver/razermouse_driver.c,
charge_level): feature report 90 байт в интерфейс 0, класс 0x07, команда 0x80, уровень 0–255 во втором
байте аргументов. Доступ к /dev/hidraw* у владельца есть через uaccess, root не нужен.
Спящая мышь не отвечает (статус TIMEOUT), тогда отдаём последнее известное значение.
"""
from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .config import DATA_DIR

VENDOR = 0x1532
# PID донгла → transaction id из OpenRazer (razer_attr_read_charge_level). Новая мышь — дописать сюда.
MICE = {0x00B9: 0x1F}  # Basilisk V3 X HyperSpeed
BUSY, OK, TIMEOUT = 1, 2, 4  # статусы ответа (razercommon.h)
SYS = Path("/sys/class/hidraw")
STATE = DATA_DIR / "mouse_battery.json"
SIZE = 91  # report id + 90 байт


def _iowr(nr: int) -> int:
    return (3 << 30) | (SIZE << 16) | (ord("H") << 8) | nr


HIDIOCSFEATURE, HIDIOCGFEATURE = _iowr(0x06), _iowr(0x07)


def request(tid: int, cls: int, cmd: int, size: int = 2) -> bytes:
    r = bytearray(90)
    r[1], r[5], r[6], r[7] = tid, size, cls, cmd
    crc = 0
    for b in r[2:88]:
        crc ^= b
    r[88] = crc
    return b"\x00" + bytes(r)


def find() -> tuple[str, int] | None:
    """(/dev/hidrawN интерфейса 0, transaction id) известного донгла Razer."""
    for node in sorted(SYS.glob("hidraw*")):
        try:
            ev = dict(ln.split("=", 1) for ln in (node / "device" / "uevent").read_text().splitlines() if "=" in ln)
            _, vid, pid = (int(x, 16) for x in ev.get("HID_ID", "").split(":"))
        except (OSError, ValueError):
            continue
        if vid == VENDOR and pid in MICE and ev.get("HID_PHYS", "").endswith("/input0"):
            return f"/dev/{node.name}", MICE[pid]
    return None


def query(path: str, tid: int) -> int | None:
    """Уровень 0–255 или None, если мышь не ответила (спит, выключена, вне связи)."""
    fd = os.open(path, os.O_RDWR)
    # 19.11: OpenRGB (--server) шлёт в тот же интерфейс команды подсветки и забирал наш ответ — мышь «спала»
    # при 6%. На время запроса (0.1–0.3 с) он стоит; подсветка от этого не гаснет.
    paused = openrgb_pids()
    for pid in paused:
        os.kill(pid, signal.SIGSTOP)
    try:
        out = bytearray(SIZE)
        for _ in range(3):
            fcntl.ioctl(fd, HIDIOCSFEATURE, request(tid, 0x07, 0x80))
            for _ in range(10):  # OpenRazer ждёт этот донгл 31 мс
                time.sleep(0.04)
                fcntl.ioctl(fd, HIDIOCGFEATURE, out)
                if out[1] != BUSY:
                    break
            if out[7:9] == b"\x07\x80":
                break
    finally:
        os.close(fd)
        for pid in paused:
            os.kill(pid, signal.SIGCONT)
    return out[10] if out[1] == OK and out[7:9] == b"\x07\x80" else None


def openrgb_pids() -> list[int]:
    try:
        out = subprocess.run(["pgrep", "-x", "openrgb"], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [int(p) for p in out.split()]


def battery_line() -> str:
    """Строка для system_status; пустая, если мыши Razer нет."""
    dev = find()
    if not dev:
        return ""
    try:
        level = query(*dev)
    except OSError as e:
        return f"мышь: заряд не прочитать ({e.strerror})"
    if level is not None:
        pct = round(level * 100 / 255)
        try:
            STATE.parent.mkdir(parents=True, exist_ok=True)
            STATE.write_text(json.dumps({"percent": pct, "at": int(time.time())}))
        except OSError:
            pass
        return f"мышь: батарейка {pct}%"
    try:
        last = json.loads(STATE.read_text())
        when = dt.datetime.fromtimestamp(last["at"]).strftime("%d.%m в %H:%M")
        return f"мышь спит и заряд не сообщает; в последний раз {last['percent']}% ({when}). Свежий — если ей пошевелить"
    except (OSError, ValueError, KeyError, TypeError):
        return "мышь спит и заряд не сообщает: пусть владелец ей пошевелит и спросит снова"


if __name__ == "__main__":  # команда mouse-battery и fastfetch (-s: только «36%»)
    short = "-s" in sys.argv
    dev = find()
    level = query(*dev) if dev else None
    if level is None:
        print(("no receiver" if not dev else "asleep") if short else
              ("Приёмник мыши Razer не найден" if not dev else "Мышь не ответила: спит или выключена"))
    else:
        print(f"{round(level * 100 / 255)}%" if short else f"Мышь: {round(level * 100 / 255)}%")
