"""Простой ввода от самого Hyprland: протокол ext-idle-notify-v1 прямо по сокету Wayland, без библиотек.

Композитор присылает «idled», когда timeout не было ни клавиатуры, ни мыши, и «resumed», когда ввод вернулся.
Запрет простоя (видео в браузере, игра) он учитывает сам: смотреть кино — тоже «за компьютером».
Окон клиент не создаёт и на экран ничего не выводит: только слушает.
"""
from __future__ import annotations

import logging
import os
import socket
import struct
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

DISPLAY = 1
# Новые id клиент обязан выдавать подряд, без пропусков, иначе сервер рвёт соединение.
REGISTRY, SYNC, SEAT, NOTIFIER, NOTE = 2, 3, 4, 5, 6


def msg(obj: int, op: int, payload: bytes = b"") -> bytes:
    return struct.pack("<II", obj, (8 + len(payload)) << 16 | op) + payload


def wl_str(s: str) -> bytes:
    b = s.encode() + b"\0"
    return struct.pack("<I", len(b)) + b + b"\0" * (-len(b) % 4)


def read_str(data: bytes, at: int) -> tuple[str, int]:
    n = struct.unpack_from("<I", data, at)[0]
    return data[at + 4:at + 3 + n].decode(errors="replace"), at + 4 + n + (-n % 4)


class IdleWatch:
    """idle — True, пока владелец ничего не трогает дольше timeout. ok — протокол работает (иначе idle всегда False)."""

    def __init__(self, timeout: float, connect=None, retry: float = 60.0, inputs: bool = False):
        self.timeout_ms = int(timeout * 1000)
        self.inputs = inputs  # только клавиатура и мышь: запрет простоя (видео, игра) не в счёт — протокол v2
        self.idle = False
        self.ok = False
        self.retry = retry
        self._connect = connect or self._wayland
        threading.Thread(target=self._loop, daemon=True, name="idle").start()

    @staticmethod
    def _wayland() -> socket.socket:
        path = Path(os.environ.get("XDG_RUNTIME_DIR", "/run/user/1000")) / os.environ.get("WAYLAND_DISPLAY", "wayland-1")
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(str(path))
        return s

    def _loop(self) -> None:
        while True:
            try:
                self._session(self._connect())
                log.warning("простой ввода: соединение с Wayland закрылось")
            except Exception as e:
                log.warning("простой ввода не отслеживается: %s", e)
            self.ok, self.idle = False, False
            if self.retry <= 0:
                return
            time.sleep(self.retry)

    def _session(self, sock: socket.socket) -> None:
        with sock:
            send = sock.sendall
            send(msg(DISPLAY, 1, struct.pack("<I", REGISTRY)))  # get_registry
            send(msg(DISPLAY, 0, struct.pack("<I", SYNC)))      # sync: «done» придёт после всех глобалов
            seat = notifier = None
            version = 1
            buf = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    return
                buf += chunk
                while len(buf) >= 8:
                    obj, word = struct.unpack_from("<II", buf)
                    size, op = word >> 16, word & 0xFFFF
                    if size < 8 or len(buf) < size:
                        break
                    body, buf = buf[8:size], buf[size:]
                    if obj == DISPLAY and op == 0:
                        raise RuntimeError(f"ошибка Wayland: {read_str(body, 8)[0]}")
                    if obj == REGISTRY and op == 0:
                        name = struct.unpack_from("<I", body)[0]
                        iface, _at = read_str(body, 4)
                        if iface == "wl_seat" and seat is None:
                            seat = name
                        elif iface == "ext_idle_notifier_v1":
                            notifier, version = name, struct.unpack_from("<I", body, _at)[0]
                    elif obj == SYNC and op == 0:
                        if seat is None or notifier is None:
                            raise RuntimeError("композитор не знает ext_idle_notifier_v1")
                        if self.inputs and version < 2:
                            raise RuntimeError("композитор не знает get_input_idle_notification (ext_idle_notifier_v1 v2)")
                        v = 2 if self.inputs else 1
                        send(msg(REGISTRY, 0, struct.pack("<I", seat) + wl_str("wl_seat") + struct.pack("<II", 1, SEAT)))
                        send(msg(REGISTRY, 0, struct.pack("<I", notifier) + wl_str("ext_idle_notifier_v1") + struct.pack("<II", v, NOTIFIER)))
                        # get_idle_notification (1) или get_input_idle_notification (2)
                        send(msg(NOTIFIER, v, struct.pack("<III", NOTE, self.timeout_ms, SEAT)))
                        # inputs: до первого «resumed» ввод неизвестен, иначе после переподключения TYPING_S секунд
                        # «печатают» и владельца уводит из холла
                        self.ok, self.idle = True, self.inputs
                    elif obj == NOTE:
                        self.idle = op == 0  # 0 idled, 1 resumed
