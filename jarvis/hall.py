"""Микрофон в холле (телефон рядом с колонкой): звук для разговора оттуда (rooms.py), звонок и замок → «кто-то пришёл».

Звонок и замок с 16.12 выключены (`doorbell = false`): владельцу объявления ни к чему. Как они устроены:

Звук приходит с телефона командой `hall_cmd` (ssh + parec, 16 кГц моно s16le). Каждые 0.5 с, если стало
громко, последняя секунда идёт в CED-tiny (AudioSet, 527 классов, ~7 мс). Микрофон телефона называет звуки
по-своему (звонок — «птица», замок — «печатная машинка»), поэтому сравниваем не названия, а весь вектор
вероятностей с записанными образцами `models/hall-sounds/<вид>_*.wav`.

Реакция (`react`): владелец у компьютера — пауза плееров, звук остальных программ (игры) глушится на
UNMUTE_AFTER, Джарвис говорит, кто пришёл. Не у компьютера — только пауза: музыку не слышно за дверью.
Пока играет плеер, замок не в счёт: удары музыки через стену для модели похожи на замок (26.11 — шесть ложных
«открывает дверь» за час, все при музыке, сходство 0.74–0.80 — как у настоящих). Звонок на музыку не похож.
Так же замок не в счёт, пока работает сканер и минуту после (`ScanWatch`): подача и крышка податчика при
замятии щёлкают как замок (26.11 — пять ложных за 15 мин, через 2–7 с после замятия).
"""
from __future__ import annotations

import json
import logging
import os
import select
import shlex
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Callable

import numpy as np
import psutil

from . import media
from .hearing import BLOCK

log = logging.getLogger("jarvis.hall")

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "ced-tiny" / "model.onnx"
SAMPLES = ROOT / "models" / "hall-sounds"
RATE = 16000
HOP = RATE // 2           # шаг анализа 0.5 с
WIN = RATE                # окно модели 1 с
LOUD_DB = 12.0            # на столько дБ громче фона — стоит смотреть (тишина в холле ≈ −58, звонок ≈ −30)
EVENT_DB = -45.0          # громче этого должен быть хоть один блок события: образцы −38…−25 дБ, ложные 26.11 — −55…−57
FLOOR_MIN = -70.0         # фон не ниже: нули при старте pulse и тишина −63 дБ не должны казаться «громкими»
FLOOR_SPAN = 60           # блоков (30 с) истории уровня для фона
LOG_SIM = 0.6             # в журнал — только похожее (подбор порогов), а не каждый шорох
SPEECH_MAX = 0.5          # речь (класс 0) — не звонок и не замок
# Порог сходства с образцом. Образцы между собой: звонок 0.85–0.90, замок 0.74–0.85;
# речь из tests/audio и samples/ — не выше 0.61 (замер 26.11.2026).
SIM = {"doorbell": 0.75, "door": 0.72}
COOLDOWN = 60.0           # с после события: за звонком человек идёт открывать — замок уже не новость
UNMUTE_AFTER = 20.0       # с: заглушённые программы возвращаем, когда владелец уже ушёл к двери
RETRY = (5.0, 60.0)       # переподключение к телефону: от 5 с до минуты
SILENT_KILL = 10.0        # с без единого байта — parec/ssh завис, переподключаемся
SCAN_QUIET = 60.0         # с после scanimage замок не в счёт: замятие разбирают, крышку податчика захлопывают
SCAN_POLL = 2.0           # с между проверками, жив ли scanimage
SAY = {"doorbell": "Звонят в дверь.", "door": "Кто-то открывает дверь."}


def vec(p: np.ndarray) -> np.ndarray:
    """Вектор вероятностей → центрированный нормированный логарифм (косинус ловит «форму» звука, а не громкость)."""
    v = np.log(np.clip(p, 1e-4, 1.0))
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-9)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


class Matcher:
    """CED-tiny + образцы. classify(x) → вероятности 527 классов для окна 1 с."""

    def __init__(self, model: Path = MODEL, samples: Path = SAMPLES):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1  # 7 мс на окно и одним потоком; не отнимаем ядра у распознавания речи
        self.sess = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.templates: dict[str, np.ndarray] = {}
        for f in sorted(samples.glob("*_*.wav")):
            x = read_wav(f)
            p = np.max([self.classify(x[i:i + WIN]) for i in range(0, max(1, len(x) - WIN + 1), HOP)], axis=0)
            self.templates.setdefault(f.stem.split("_")[0], []).append(vec(p))
        self.templates = {k: np.array(v) for k, v in self.templates.items()}
        if not self.templates:
            raise FileNotFoundError(f"нет образцов в {samples}")

    def classify(self, x: np.ndarray) -> np.ndarray:
        x = np.pad(x, (0, max(0, WIN - len(x))))
        return self.sess.run(None, {"waveform": x[None].astype(np.float32)})[0][0]

    def match(self, p: np.ndarray) -> tuple[str, float]:
        v = vec(p)
        sims = {k: float((t @ v).max()) for k, t in self.templates.items()}
        kind = max(sims, key=sims.get)
        return kind, sims[kind]


class Detector:
    """Поток блоков по 0.5 с → вид события или None. Без потоков и процессов — удобно тестировать."""

    def __init__(self, matcher, clock: Callable[[], float] = time.monotonic):
        self.m = matcher
        self.clock = clock
        self.buf = np.zeros(WIN, np.float32)
        self.levels: list[float] = []
        self.floor = FLOOR_MIN
        self.hot = 0
        self.peak = -200.0
        self.last_event = -1e9

    def feed(self, block: np.ndarray) -> str | None:
        self.buf = np.concatenate([self.buf, block])[-WIN:]
        db = 20 * np.log10(np.sqrt(np.mean(block ** 2)) + 1e-9)
        self.levels = (self.levels + [db])[-FLOOR_SPAN:]
        # фон — тихая пятая часть последних 30 с: не залипает ни на громком, ни на нулях при старте pulse
        self.floor = max(float(np.percentile(self.levels, 20)), FLOOR_MIN)
        if db >= self.floor + LOUD_DB:
            self.peak = max(self.peak, db) if self.hot else db
            self.hot = 2  # громкий кусок попадёт в окно ещё раз — старшей половиной следующего
        elif self.hot:
            self.hot -= 1
        else:
            return None
        if self.peak < EVENT_DB or self.clock() - self.last_event < COOLDOWN:
            return None
        p = self.m.classify(self.buf)
        if p[0] > SPEECH_MAX:
            return None
        kind, sim = self.m.match(p)
        if sim >= LOG_SIM:
            log.info("🔔 холл: %.0f дБ (фон %.0f), похоже на %s %.2f", db, self.floor, kind, sim)
        if sim < SIM.get(kind, 1.0):
            return None
        self.last_event = self.clock()
        return kind


def _pactl_json(what: str) -> list[dict]:
    out = subprocess.run(["pactl", "-f", "json", "list", what], capture_output=True, text=True, timeout=3).stdout
    return json.loads(out or "[]")


def mute_others(pid: int | None = None, pactl: Callable[[str], list[dict]] = _pactl_json) -> list[int]:
    """Глушит звук всех программ, кроме самого Джарвиса. Возвращает заглушённые потоки, чтобы вернуть их.

    Номер процесса PipeWire пишет у клиента, а не у потока (у потока ALSA его нет) — свои потоки ищем через клиента."""
    pid = str(pid or os.getpid())
    own = {str(c["index"]) for c in pactl("clients")
           if pid in (str(c["properties"].get("application.process.id")), str(c["properties"].get("pipewire.sec.pid")))}
    muted = []
    for s in pactl("sink-inputs"):
        if s.get("mute") or str(s.get("client")) in own:  # pactl отдаёт client строкой, index — числом
            continue
        try:  # один зависший pactl не должен потерять список уже заглушённых
            subprocess.run(["pactl", "set-sink-input-mute", str(s["index"]), "1"], capture_output=True, timeout=3)
        except subprocess.TimeoutExpired:
            continue
        muted.append(s["index"])
    return muted


def unmute(ids: list[int]) -> None:
    for i in ids:  # поток мог закрыться — pactl просто вернёт ошибку
        subprocess.run(["pactl", "set-sink-input-mute", str(i), "0"], capture_output=True, timeout=3)


class ScanWatch:
    """Сканер работает или работал SCAN_QUIET назад: процесс scanimage (документный сканер)."""

    def __init__(self, names: Callable = lambda: (p.info["name"] for p in psutil.process_iter(["name"])),
                 clock: Callable[[], float] = time.monotonic):
        self.names, self.clock, self.seen_at = names, clock, -1e9

    def check(self) -> None:
        if "scanimage" in self.names():
            self.seen_at = self.clock()

    def busy(self) -> bool:
        return self.clock() - self.seen_at < SCAN_QUIET

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True, name="scan-watch").start()

    def _run(self) -> None:
        while True:
            try:
                self.check()
            except Exception as e:
                log.warning("сканер не проверить: %s", e)
            time.sleep(SCAN_POLL)


def react(kind: str, at_pc: bool | None, announce: Callable[..., None], keep_paused: Callable[[], None] = lambda: None,
          scanning: Callable[[], bool] = lambda: False) -> None:
    """Пришли: плееры на паузу (сами не вернутся — владелец пошёл к двери). У компьютера ещё глушим игры и говорим.

    keep_paused — Джарвис забывает плееры, которые приглушил сам (идёт разговор), иначе вернёт их после ответа."""
    if kind == "door":
        log.info("🚪 door — молчу: 27.11 восемь ложных за утро, глушил игру; реагирую только на звонок")
        return
    try:
        playing = media.playing_players()
    except Exception as e:
        log.warning("плееры не узнать: %s", e)
        playing = []
    if kind == "door" and playing:
        log.info("🚪 door при музыке (%s) — не верю: так звучит музыка за стеной", ", ".join(playing))
        return
    keep_paused()
    try:
        media.pause_players(playing)
    except Exception as e:
        log.warning("плееры не поставить на паузу: %s", e)
    log.info("🚪 %s, у компьютера: %s", kind, at_pc)
    if at_pc is False:
        return
    try:
        ids = mute_others()
    except Exception as e:
        log.warning("не заглушить программы: %s", e)
        ids = []
    announce(SAY[kind], sound="alarm", urgent=True)
    if ids:
        t = threading.Timer(UNMUTE_AFTER, unmute, args=(ids,))
        t.daemon = True
        t.start()


class Hall:
    """Поток: читает телефон, при обрыве переподключается; событие → on_event(kind), каждый блок → on_block.
    on_event=None — звонок и замок не слушаем, модель не загружается."""

    def __init__(self, cmd: str, on_event: Callable[[str], None] | None, matcher=None, popen=subprocess.Popen,
                 on_block: Callable[[np.ndarray], None] = lambda b: None, echo: Callable[[], bool] = lambda: False):
        self.cmd = shlex.split(cmd)
        self.on_event = on_event
        self.matcher = matcher
        self.popen = popen
        self.on_block = on_block  # каждый блок BLOCK сэмплов int16 — разговору в холле (rooms.Rooms.feed)
        self.echo = echo          # телефон сам звучит: его щелчки и голос Джарвиса — не звонок

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True, name="hall").start()

    def _run(self) -> None:
        if self.on_event and self.matcher is None:
            try:
                self.matcher = Matcher()
            except Exception:
                log.exception("🔔 холл выключен: не загрузить модель или образцы")
                return
        det = Detector(self.matcher) if self.on_event else None
        wait, silent = RETRY[0], False
        while True:
            secs = 0.0
            try:
                secs = self._stream(det)
            except Exception as e:
                log.warning("холл: %s", e)
            if secs:
                log.info("🔔 холл: звук с телефона прервался через %.0f с", secs)
                wait, silent = RETRY[0], False
            elif not silent:  # телефон выключен или ноутбук не дома — пишем один раз, а не каждую минуту
                log.info("🔔 холл: телефон не отвечает, пробую раз в %.0f с", RETRY[1])
                silent = True
            time.sleep(wait)
            wait = min(wait * 2, RETRY[1])
            if det:
                det.levels = []

    def _stream(self, det: Detector | None) -> float:
        """Читает, пока идёт звук. Возвращает секунды прочитанного звука."""
        p, n = self.popen(self.cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0), 0
        pending = np.zeros(0, np.float32)
        try:
            while True:
                raw = self._read(p.stdout, BLOCK * 2)  # мелкими блоками: имя в холле ловится без лишней задержки
                if raw is None:
                    return n * BLOCK / RATE
                if not n:
                    log.info("🔔 холл: слушаю телефон")
                n += 1
                block = np.frombuffer(raw, np.int16)
                self.on_block(block)
                if det is None:
                    continue
                pending = np.concatenate([pending, block.astype(np.float32) / 32768])
                if len(pending) < HOP:
                    continue
                x, pending = pending[:HOP], pending[HOP:]
                if self.echo():
                    continue
                kind = det.feed(x)
                if kind:
                    try:
                        self.on_event(kind)
                    except Exception:
                        log.exception("холл: реакция на %s", kind)
        finally:
            p.kill()
            p.wait()

    @staticmethod
    def _read(f, size: int) -> bytes | None:
        """Ровно size байт; None — конец потока или SILENT_KILL с тишиной в канале (ssh жив, parec завис)."""
        buf = b""
        while len(buf) < size:
            if not select.select([f], [], [], SILENT_KILL)[0]:
                log.info("🔔 холл: телефон молчит %.0f с", SILENT_KILL)
                return None
            chunk = f.read(size - len(buf))
            if not chunk:
                return None
            buf += chunk
        return buf
