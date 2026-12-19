"""Три хлопка в ладоши у компьютера → команда из настройки clap_cmd (например, погасить экран и свет).

Сначала дешёвый отбор по громкости: ровно три коротких удара в ровном ритме, до, между и после — тихо. Только такую
тройку слушает CED-tiny (модель холла, hall.py): хлопки ли это, а не стук, клавиши или шаги. Модель уверенно
слышит хлопки лишь на нормированной громкости, поэтому окно приводится к одному пику.
Громкая музыка из колонок заглушает хлопки: жест не сработает.
"""
from __future__ import annotations

import logging
import queue
import time
import wave
from pathlib import Path
import threading
import subprocess
from typing import Callable

import numpy as np
import psutil

from . import notify
from .hall import vec

log = logging.getLogger("jarvis.claps")

RATE = 16000
HOP = 80                  # 5 мс: шаг огибающей
KEEP = 900                # шагов (4.5 с) истории
QUIET = 130               # шагов (0.65 с) тишины до первого и после третьего хлопка: четвёртый хлопок — уже не жест
GAP = (20, 180)           # шагов (0.1–0.9 с) между хлопками: владелец хлопает через 0.18–0.24 с (16.12)
FLAT_DB = 3.0             # пик держится 10–15 мс: удар — первый шаг у вершины, иначе подъём меряется от самого хлопка
SPLIT = 18                # шагов: ближе — тот же удар и его отзвук
EVEN = 1.8                # во столько раз могут отличаться две паузы
ALIKE_DB = 15.0           # на столько дБ хлопки могут отличаться по громкости
RISE_DB, FALL_DB = 10.0, 5.0  # удар: подъём и спад через 40–70 мс; при 15 и 8 быстрые хлопки терялись в эхе комнаты
LOUD_DB = 20.0            # на столько громче фона — звук, а не тишина
LOUD_MIN = -45.0          # дБ: тише этого не хлопок
CLAP = 0.03               # порог модели (сумма классов). ESC-50 целиком (4.4 ч): из 31 чужой тройки выше две — 0.04 и 0.08
LOG_DB = -12.0            # в журнал — только удары громкости хлопка, а не каждая клавиша
NEAR_DB = -12.0           # хлопки владельца — −1…−10 дБ; тише — вдалеке или не хлопки (16.12: −18 дБ, оценка 0.05)
CLAP_FAR = 0.1            # порог модели для тихих
CLASSES = [61, 62, 63, 67]  # AudioSet: Hands, Finger snapping, Clapping, Applause
TYPING_S = 1.0            # с после клавиатуры или мыши: руки заняты, это не хлопки
SAMPLES = Path.home() / ".local/share/jarvis/claps"  # образцы хлопков владельца, пишутся только по его просьбе
RECORD = SAMPLES / "record"   # пока файл есть, тройки ударов пишутся в образцы, а команда не запускается
PER_STEP = 5
KEEP_FIRED = 30
KEEP_HEARD = 300           # все услышанные серии ударов (heard/): владелец 18.12 — «запиши мои хлопки», не срабатывает через раз
# с образцами решает только сходство: 18.12 08:33 «Сон» включила тройка с оценкой модели 0.51 и сходством 0.84;
# хлопки владельца — 0.91–0.99
SIM = 0.9                 # сходство с образцом владельца: его 48 образцов — все ≥ 0.9 к образцам других мест,
                          # тройки ударов из ESC-50 — до 0.93 только у стука в дверь (2 из 705), остальные ≤ 0.89
# где и как хлопать: у образцов должны быть все места и манеры владельца (16.12, его просьба)
STEPS = ["у компьютера, как обычно", "у компьютера, тихо", "у компьютера, громко", "у компьютера, отвернувшись",
         "у двери, как обычно", "у двери, тихо", "с кровати, как обычно", "с кровати, тихо", "с кровати, отвернувшись"]


def hits(env: np.ndarray) -> list[int]:
    """Номера шагов, где начинаются короткие удары."""
    out: list[int] = []
    for i in np.flatnonzero(env > LOUD_MIN):
        if i < 8 or i + 14 > len(env) or (out and i - out[-1] < SPLIT):
            continue
        if env[i] >= env[i:i + 4].max() - FLAT_DB and env[i] - env[i - 8:i - 2].max() > RISE_DB \
                and env[i] - env[i + 8:i + 14].min() > FALL_DB:
            out.append(int(i))
    return out


class Detector:
    """Блоки int16 с микрофона → True на тройном хлопке. Без потоков — удобно тестировать."""

    def __init__(self, classify: Callable[[np.ndarray], np.ndarray], templates: np.ndarray | None = None):
        self.classify = classify
        self.templates = templates  # vec() образцов владельца (load_templates)
        self.reset()

    def reset(self) -> None:
        self.env = np.full(KEEP, -100.0)
        self.audio = np.zeros(KEEP * HOP, np.float32)
        self.since = KEEP  # шагов после последнего громкого звука
        self.window = None  # последняя тройка, которую слушала модель (для записи образцов)
        self.heard = None  # последняя серия ударов громкости хлопка, даже не засчитанная

    def feed(self, block: np.ndarray) -> bool:
        x = block.astype(np.float32) / 32768
        env = 20 * np.log10(np.sqrt(np.mean(x.reshape(-1, HOP) ** 2, axis=1)) + 1e-5)
        self.audio = np.concatenate([self.audio, x])[-KEEP * HOP:]
        self.env = np.concatenate([self.env, env])[-KEEP:]
        loud = np.flatnonzero(env > self._loud())
        was, self.since = self.since, len(env) - 1 - int(loud[-1]) if len(loud) else self.since + len(env)
        return was < QUIET <= self.since and self._check()  # один раз, когда после звука стало тихо

    def _loud(self) -> float:
        return max(LOUD_MIN, float(np.percentile(self.env, 20)) + LOUD_DB)

    def _check(self) -> bool:
        at = hits(self.env)
        last = [i for i in at if i > KEEP - QUIET - 2 * GAP[1] - 40]  # где может быть жест
        if not last:
            return False
        ref = self.env[last].max()
        at = [i for i in at if self.env[i] > ref - ALIKE_DB][-5:]  # шорох рядом с хлопками — не удар
        if len(at) > 1 and self.env[at].max() > LOG_DB:  # почему жест не засчитан — видно только отсюда
            log.info("👏 удары: %.0f дБ, паузы %s", self.env[at].max(), np.round(np.diff(at) * HOP / RATE, 2).tolist())
            self.heard = self.audio[max(0, at[0] - 60) * HOP:].copy()
        at = at[-4:]
        if len(at) == 4 and at[1] - at[0] >= QUIET:
            at = at[1:]
        if len(at) != 3 or at[0] < QUIET:
            return False
        a, b = at[1] - at[0], at[2] - at[1]
        peaks = self.env[at]
        if not (GAP[0] <= min(a, b) and max(a, b) <= GAP[1] and max(a, b) <= EVEN * min(a, b)):
            return False
        if np.percentile(self.env[at[0] - QUIET:at[0] - 4], 90) > max(self._loud(), ref - ALIKE_DB):
            log.info("👏 не в счёт: перед хлопками шумно")
            return False
        w = self.audio[(at[0] - 8) * HOP:(at[2] + 30) * HOP]  # без комнаты вокруг: с ней модель хлопки узнаёт хуже
        self.window = self.last = w
        p = self.classify(w * (0.3 / (np.abs(w).max() + 1e-9)))
        score = float(p[CLASSES].sum())
        sim = float((self.templates @ vec(p)).max()) if self.templates is not None and len(self.templates) else 0.0
        log.info("👏 три удара: %s дБ, паузы %.2f и %.2f с, хлопки %.2f, как образец %.2f",
                 "/".join(f"{x:.0f}" for x in peaks), a * HOP / RATE, b * HOP / RATE, score, sim)
        if self.templates is None or not len(self.templates):  # образцов ещё нет — только модель
            return score >= (CLAP if peaks.max() > NEAR_DB else CLAP_FAR)
        return sim >= SIM


def load_templates(classify: Callable[[np.ndarray], np.ndarray], folder: Path = SAMPLES) -> np.ndarray:
    """Образцы владельца → векторы для сравнения; повторы и записи с речью (голос Джарвиса) пропускаются."""
    seen, out = set(), []
    for f in sorted(folder.rglob("clap_*.wav")):
        with wave.open(str(f)) as w:
            raw = w.readframes(w.getnframes())
        if raw in seen:
            continue
        seen.add(raw)
        x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
        p = classify(x * (0.3 / (np.abs(x).max() + 1e-9)))
        if p[0] < 0.2:
            out.append(vec(p))
    log.info("👏 образцов хлопков: %d", len(out))
    return np.array(out)


def run_command(cmd: str) -> bool:
    """Запускает команду из clap_cmd через shell; True, если она завершилась без ошибки."""
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=40)
    if r.returncode:
        log.warning("👏 clap_cmd: код %d: %s", r.returncode, r.stderr.strip()[-300:])
    return r.returncode == 0


def scanning() -> bool:
    return any(p.info["name"] == "scanimage" for p in psutil.process_iter(["name"]))


class Claps(threading.Thread):
    """Свой поток: feed() зовёт аудио-колбэк микрофона, ему ждать нельзя."""

    def __init__(self, typing: Callable[[], bool], act: Callable[[], bool] = lambda: False,
                 busy: Callable[[], bool] = scanning, classify=None,
                 say: Callable[[str], None] = lambda t: None):
        super().__init__(daemon=True, name="claps")
        self.typing, self.act, self.busy, self.classify = typing, act, busy, classify
        self.say = say
        self.recording = False
        self.q: queue.Queue[np.ndarray] = queue.Queue(maxsize=100)

    def feed(self, block: np.ndarray) -> None:
        try:
            self.q.put_nowait(block)
        except queue.Full:
            pass

    @staticmethod
    def step() -> int:
        return len(list(SAMPLES.glob("clap_*.wav"))) // PER_STEP

    def record(self, w: np.ndarray) -> None:
        """Образец в папку шага; Джарвис вслух считает и говорит, куда перейти: от двери экрана не видно."""
        step = self.step()
        n = len(list(SAMPLES.glob("clap_*.wav"))) + 1
        with wave.open(str(SAMPLES / f"clap_{step + 1:02d}_{time.strftime('%Y%m%d-%H%M%S')}-{time.monotonic_ns() % 1000000}.wav"), "wb") as f:
            f.setnchannels(1), f.setsampwidth(2), f.setframerate(RATE)
            f.writeframes((np.clip(w, -1, 1) * 32767).astype(np.int16).tobytes())
        log.info("👏 образец %d: %s", n, STEPS[step])
        if n >= PER_STEP * len(STEPS):
            RECORD.unlink(missing_ok=True)
            text = "Все образцы записаны, спасибо."
        elif n % PER_STEP:
            text = f"{n % PER_STEP}."
        else:
            text = f"Готово. Теперь {STEPS[step + 1]}."
        notify.desktop("Хлопки", text, slot="claps")
        self.say(text)

    @staticmethod
    def keep(w: np.ndarray, folder: str = "fired", limit: int | None = None) -> None:
        """Сработавшие тройки — в fired/ (последние KEEP_FIRED): разбирать ложные срабатывания по звуку, а не гадать."""
        d = SAMPLES / folder
        d.mkdir(parents=True, exist_ok=True)
        with wave.open(str(d / f"{time.strftime('%Y%m%d-%H%M%S')}.wav"), "wb") as f:
            f.setnchannels(1), f.setsampwidth(2), f.setframerate(RATE)
            f.writeframes((np.clip(w, -1, 1) * 32767).astype(np.int16).tobytes())
        for old in sorted(d.glob("*.wav"))[:-(limit or KEEP_FIRED)]:
            old.unlink()

    def announce_step(self) -> None:
        """Режим записи только что включили: сказать, с чего начать."""
        if RECORD.exists() and self.step() < len(STEPS):
            self.say(f"Записываю хлопки. Хлопайте {STEPS[self.step()]}, по три, с паузой.")

    def run(self) -> None:
        if self.classify is None:
            from .hall import Matcher
            self.classify = Matcher().classify
        det = Detector(self.classify, load_templates(self.classify))
        while True:
            fired = det.feed(self.q.get())
            if RECORD.exists() != self.recording:
                self.recording = not self.recording
                if self.recording:
                    self.announce_step()
            if det.window is not None and RECORD.exists() and not self.typing():
                self.record(det.window)
                det.reset()  # голос Джарвиса после тройки — громкий звук: та же тройка проверилась бы ещё раз
                fired = False
            det.window = None
            if det.heard is not None:
                self.keep(det.heard, "heard", KEEP_HEARD)
                det.heard = None
            if not fired:
                continue
            self.keep(det.last)
            why = "клавиатура или мышь" if self.typing() else "идёт сканирование" if self.busy() else ""
            if why:
                log.info("👏 не в счёт: %s", why)
                continue
            try:
                log.info("👏 clap_cmd %s", "выполнена" if self.act() else "не вышла")
            except Exception as e:  # команда упала — Джарвис слушает дальше
                log.warning("👏 clap_cmd не запустилась: %s", e)
            while not self.q.empty():  # пока переключалось, накопился звук: это не новый жест
                self.q.get_nowait()
            det.reset()
