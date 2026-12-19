"""Микрофон без собственного голоса: эхоподавление PipeWire (модуль echo-cancel, WebRTC) в дочернем процессе.

Без него микрофон ноутбука слышит колонки громче владельца: с 01.11 по 13.11.2026 спот сработал во время ответов
338 раз, 329 проверок вернули «нет» — в записи была речь самого Джарвиса, и перебить его не удавалось.

Модуль берёт образец с монитора текущего выхода (monitor.mode) и вычитает его из микрофона. Системные настройки
звука не меняются: источник NODE живёт, пока жив дочерний процесс, и читает его только Джарвис.
"""
from __future__ import annotations

import collections
import json
import logging
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np


log = logging.getLogger("jarvis.echo")
RATE, BLOCK = 16000, 1440  # как hearing.Mic

NODE = "jarvis_mic"

# Усиление выключено: оно поднимает остатки эха в паузах. Шумоподавление оставлено — распознаванию оно не мешает.
CONF = """\
context.properties = { log.level = 0 }
context.spa-libs = {
    audio.convert.* = audioconvert/libspa-audioconvert
    support.*       = support/libspa-support
}
context.modules = [
    { name = libpipewire-module-rt flags = [ ifexists nofail ] }
    { name = libpipewire-module-protocol-native }
    { name = libpipewire-module-client-node }
    { name = libpipewire-module-adapter }
    { name = libpipewire-module-echo-cancel
        args = {
            monitor.mode = true
            library.name = aec/libspa-aec-webrtc
            aec.args = { webrtc.gain_control = false }
            audio.channels = 1
            audio.position = [ MONO ]
            capture.props = { node.name = "%(node)s.in" %(mic)s }
            source.props = { node.name = "%(node)s" node.description = "Jarvis: микрофон без эха" priority.session = 1 }
            sink.props = { node.name = "%(node)s.ref" %(sink)s }
        }
    }
]
"""


def _target(name: str | None) -> str:
    return f'target.object = "{name}"' if name else ""


class EchoCancel:
    def __init__(self, data_dir: Path, node: str = NODE, mic: str | None = None, sink: str | None = None):
        """mic и sink — имена узлов PipeWire; None — системные по умолчанию (следуют за переключением устройств)."""
        self.node = node
        self.conf = data_dir / f"{node}.conf"
        self.text = CONF % {"node": node, "mic": _target(mic), "sink": _target(sink)}
        self._proc: subprocess.Popen | None = None

    def start(self, timeout: float = 4.0) -> bool:
        """Запускает модуль и ждёт появления источника. False — эхоподавления нет, слушаем обычный микрофон."""
        if not (shutil.which("pipewire") and shutil.which("pw-link")):
            log.warning("Эхоподавление выключено: нет pipewire или pw-link")
            return False
        self.conf.write_text(self.text, encoding="utf-8")
        self._proc = subprocess.Popen(["pipewire", "-c", str(self.conf)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._proc.poll() is not None:
                err = (self._proc.stderr.read() or b"").decode(errors="replace").strip()
                log.warning("Эхоподавление выключено: модуль завершился (%s)", err[-300:] or self._proc.returncode)
                self._proc = None
                return False
            if self.alive():
                return True
            time.sleep(0.1)
        log.warning("Эхоподавление выключено: источник %s не появился за %.0f с", self.node, timeout)
        self.stop()
        return False

    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def alive(self) -> bool:
        """Источник виден в графе PipeWire."""
        if self._proc is None or self._proc.poll() is not None:
            return False
        try:
            out = subprocess.run(["pw-link", "-o"], capture_output=True, text=True, timeout=2).stdout
        except (OSError, subprocess.TimeoutExpired):
            return False
        return any(line.startswith(self.node + ":") for line in out.splitlines())

    def stop(self) -> None:
        if self._proc is None:
            return
        self._proc.terminate()
        try:
            self._proc.wait(2)
        except subprocess.TimeoutExpired:
            self._proc.kill()
        self._proc = None


class CleanMic:
    """Звук источника без эха (pw-record) блоками hearing.Mic. Слушает им Джарвис только себя перебивающего
    владельца: имя, комнаты и распознавание остаются на обычном микрофоне. dont-fallback: пропал источник —
    поток молчит, а не переходит на микрофон с эхом."""

    def __init__(self, node: str = NODE, preroll_s: float = 2.5):
        self.node = node
        self.q: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self.ring: collections.deque[np.ndarray] = collections.deque(maxlen=int(preroll_s * RATE / BLOCK))
        self.last = 0.0  # time.monotonic() последнего блока
        self._proc: subprocess.Popen | None = None

    def start(self) -> None:
        self._proc = subprocess.Popen(
            ["pw-record", "--target", self.node, "--rate", str(RATE), "--channels", "1", "--format", "s16", "--raw",
             "-P", "{ node.dont-fallback = true node.dont-reconnect = true }", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        threading.Thread(target=self._read, args=(self._proc,), daemon=True, name="clean-mic").start()

    def _read(self, proc: subprocess.Popen) -> None:
        need = BLOCK * 2
        while True:
            data = proc.stdout.read(need)
            if len(data) < need:
                return
            if self.q.full():
                self.q.get_nowait()
            self.q.put_nowait(np.frombuffer(data, dtype=np.int16).copy())
            self.last = time.monotonic()

    def fresh(self) -> bool:
        return time.monotonic() - self.last < 0.5

    def drain(self) -> list[np.ndarray]:
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                break
        self.ring.extend(out)
        return out

    def preroll(self, seconds: float) -> list[np.ndarray]:
        n = max(1, int(seconds * RATE / BLOCK))
        return list(self.ring)[-n:]

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            self._proc = None
