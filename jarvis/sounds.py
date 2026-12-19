"""Короткие звуки интерфейса, синтезируются на лету (без файлов).

Отклик на имя короткий: человек уже начинает говорить, длинный звук мешает ему и попадает в запись.
Звук «готово» отдельный: итог фоновой задачи — не то же самое, что «я вас услышал».
Наборы: butler — тёплые низкие ноты, drop — капля, почти незаметно, bell — стеклянный колокольчик,
wood — деревянные пластины маримбы (13.11.2026, собран по замерам, на слух не проверен),
classic — прежние звуки (аккорд отклика выбран 2026-10-31), итог задачи в нём звучит как отклик.
"""
from __future__ import annotations

import numpy as np

RATE = 48000
THEMES = ("butler", "drop", "bell", "wood", "classic")


def _t(dur: float) -> np.ndarray:
    return np.arange(int(dur * RATE)) / RATE


def _felt(freq: float, dur: float, vol: float = 1.0) -> np.ndarray:
    """Мягкая нота, как фетровый молоточек электропиано: быстро гаснут верхние гармоники."""
    t = _t(dur)
    x = sum(a * np.exp(-t / (dur * d)) * np.sin(2 * np.pi * freq * h * t)
            for h, a, d in ((1, 1.0, 0.45), (2, 0.28, 0.2), (3, 0.09, 0.1), (4.01, 0.04, 0.05)))
    return x * np.minimum(1, t / 0.006) * vol


def _bell(freq: float, dur: float, vol: float = 1.0) -> np.ndarray:
    """Стеклянный колокольчик: частотная модуляция, яркая атака быстро смягчается."""
    t = _t(dur)
    mod = 1.6 * np.exp(-t / (dur * 0.18)) * np.sin(2 * np.pi * freq * 2.76 * t)
    return np.sin(2 * np.pi * freq * t + mod) * np.exp(-t / (dur * 0.3)) * np.minimum(1, t / 0.002) * vol


def _wood(freq: float, dur: float, vol: float = 1.0) -> np.ndarray:
    """Пластина маримбы: обертоны около 4-й и 10-й кратности гаснут за сотые доли секунды, остаётся чистый тон."""
    t = _t(dur)
    x = sum(a * np.exp(-t / (dur * d)) * np.sin(2 * np.pi * freq * h * t)
            for h, a, d in ((1, 1.0, 0.3), (3.93, 0.35, 0.07), (9.2, 0.12, 0.03)))
    return x * np.minimum(1, t / 0.002) * vol


def _drop(start: float, end: float, dur: float, vol: float = 1.0) -> np.ndarray:
    """Капля: высота быстро скользит, громкость сразу гаснет."""
    t = _t(dur)
    freq = end + (start - end) * np.exp(-t / (dur * 0.25))
    phase = 2 * np.pi * np.cumsum(freq) / RATE
    return np.sin(phase) * np.minimum(1, t / 0.003) * np.exp(-t / (dur * 0.28)) * vol


def _seq(*notes: tuple[float, np.ndarray]) -> np.ndarray:
    """(начало в секундах, звук) → общая дорожка."""
    out = np.zeros(max(int(at * RATE) + x.size for at, x in notes))
    for at, x in notes:
        i = int(at * RATE)
        out[i:i + x.size] += x
    return out


def _room(x: np.ndarray, wet: float = 0.14, tail: float = 0.22) -> np.ndarray:
    """Небольшая комната: хвост из затухающего шума, всегда один и тот же."""
    t = _t(tail)
    ir = np.random.default_rng(7).normal(0, 1, t.size) * np.exp(-t / (tail * 0.22))
    ir /= np.sqrt((ir ** 2).sum())
    from scipy.signal import fftconvolve  # прямая свёртка собирала будильник 3 с и тормозила старт

    return np.concatenate([x, np.zeros(t.size - 1)]) + wet * fftconvolve(x, ir)


def _pcm(x: np.ndarray, peak: float) -> np.ndarray:
    fade = min(int(0.02 * RATE), x.size)
    x = x.copy()
    x[-fade:] *= np.linspace(1, 0, fade)  # конец без щелчка
    return (x / np.abs(x).max() * peak * 32767).astype(np.int16)


NOTES = {"C4": 261.63, "E4": 329.63, "G4": 392.0, "A4": 440.0, "B4": 493.88, "C5": 523.25, "D5": 587.33, "E5": 659.25,
         "G5": 783.99, "A5": 880.0, "B5": 987.77, "C6": 1046.5, "D6": 1174.66, "E6": 1318.5, "G6": 1568.0}


def _raw(x: np.ndarray) -> np.ndarray:
    """Для прежних звуков: без подгонки громкости, только конец без щелчка."""
    fade = min(int(0.02 * RATE), x.size)
    x = x.copy()
    x[-fade:] *= np.linspace(1, 0, fade)
    return np.clip(x * 32767, -32768, 32767).astype(np.int16)


def _tone(freqs: list[float], dur: float, vol: float, attack: float = 0.01, release: float | None = None) -> np.ndarray:
    t = _t(dur)
    sig = sum(np.sin(2 * np.pi * f * t) / (i + 1) for i, f in enumerate(freqs))
    return sig * np.minimum(1, t / attack) * np.exp(-t / (release or dur / 3)) * vol


def _classic_wake() -> np.ndarray:
    t = _t(0.8)
    swell = np.minimum(1, t / 0.12) * np.exp(-np.maximum(0, t - 0.12) / 0.22)
    x = sum(np.sin(2 * np.pi * f * t) * w for f, w in ((261.6, 1), (329.6, .8), (392.0, .7), (523.3, .6), (784.0, .25))) * swell
    out = x.copy()
    for delay, gain in ((0.037, 0.5), (0.053, 0.42), (0.071, 0.35), (0.097, 0.28), (0.131, 0.2)):
        k = int(delay * RATE)
        out[k:] += x[:-k] * gain * 0.5
    return _raw(out / np.abs(out).max() * 0.32)


def _classic_stop() -> np.ndarray:
    return _raw(_seq((0, _tone([987.8], 0.12, 0.12, release=0.05)), (0.08, _tone([659.3], 0.2, 0.12, release=0.08)),
                     (0.3, np.zeros(1))))


def _classic_alarm() -> np.ndarray:
    beep = _tone([880.0, 1760.0], 0.14, 0.22, release=0.08)
    return _raw(_seq(*[(k * 0.5 + j, beep) for k in range(3) for j in (0.0, 0.18)], (1.6, np.zeros(1))))


def wake(theme: str = "butler") -> np.ndarray:
    """Я вас услышал. Меньше четверти секунды до конца основного звука."""
    n = NOTES
    if theme == "classic":
        return _classic_wake()
    if theme == "drop":
        return _pcm(_room(_drop(620, 1040, 0.16)), 0.26)
    if theme == "bell":
        return _pcm(_room(_seq((0, _bell(n["E6"], 0.2, 0.7)), (0.07, _bell(n["G6"], 0.24)))), 0.2)
    if theme == "wood":
        return _pcm(_room(_seq((0, _wood(n["D5"], 0.18, 0.75)), (0.075, _wood(n["G5"], 0.24)))), 0.3)
    return _pcm(_room(_seq((0, _felt(n["G4"], 0.2, 0.75)), (0.075, _felt(n["D5"], 0.26)))), 0.3)


def think(theme: str = "butler") -> np.ndarray:
    """Ответ задерживается: едва слышный знак, что не забыл."""
    n = NOTES
    if theme == "classic":
        return _raw(_tone([523.3, 784.0], 0.5, 0.05, attack=0.15, release=0.2))
    if theme == "drop":
        return _pcm(_drop(420, 360, 0.2), 0.05)
    if theme == "bell":
        return _pcm(_bell(n["B5"], 0.3), 0.04)
    if theme == "wood":
        return _pcm(_wood(n["G4"], 0.28), 0.07)
    return _pcm(_felt(n["E4"], 0.32), 0.07)


def stop(theme: str = "butler") -> np.ndarray:
    """Понял, замолкаю: нота вниз."""
    n = NOTES
    if theme == "classic":
        return _classic_stop()
    if theme == "drop":
        return _pcm(_room(_drop(900, 480, 0.15)), 0.2)
    if theme == "bell":
        return _pcm(_room(_seq((0, _bell(n["G6"], 0.15, 0.7)), (0.06, _bell(n["C6"], 0.2)))), 0.16)
    if theme == "wood":
        return _pcm(_room(_seq((0, _wood(n["G5"], 0.15, 0.7)), (0.07, _wood(n["D5"], 0.2)))), 0.22)
    return _pcm(_room(_seq((0, _felt(n["D5"], 0.15, 0.7)), (0.07, _felt(n["G4"], 0.2)))), 0.22)


def stop_all(theme: str = "butler") -> np.ndarray:
    """Super+Escape дважды, всё снято: три ноты вниз — зеркало ready(), не спутать с обычным стопом."""
    n = NOTES
    if theme == "classic":
        return np.concatenate([_classic_stop(), _classic_stop()])
    if theme == "drop":
        return _pcm(_room(_seq((0, _drop(1140, 760, 0.13, 0.75)), (0.11, _drop(760, 480, 0.17)))), 0.22)
    if theme == "bell":
        return _pcm(_room(_seq((0, _bell(n["G6"], 0.15, 0.7)), (0.07, _bell(n["E6"], 0.15, 0.7)), (0.14, _bell(n["C6"], 0.22)))), 0.16)
    if theme == "wood":
        return _pcm(_room(_seq((0, _wood(n["B5"], 0.15, 0.7)), (0.08, _wood(n["G5"], 0.15, 0.7)), (0.16, _wood(n["D5"], 0.22)))), 0.22)
    return _pcm(_room(_seq((0, _felt(n["D5"], 0.15, 0.7)), (0.08, _felt(n["B4"], 0.15, 0.7)), (0.16, _felt(n["G4"], 0.22)))), 0.22)


def ready(theme: str = "butler") -> np.ndarray:
    """Фоновая задача закончилась: три ноты вверх, сразу понятно, что это итог, а не отклик."""
    n = NOTES
    if theme == "classic":
        return _classic_wake()
    if theme == "drop":
        return _pcm(_room(_seq((0, _drop(560, 760, 0.13, 0.75)), (0.11, _drop(760, 1140, 0.17)))), 0.26)
    if theme == "bell":
        return _pcm(_room(_seq((0, _bell(n["C6"], 0.2, 0.6)), (0.09, _bell(n["E6"], 0.2, 0.75)), (0.18, _bell(n["G6"], 0.32))), wet=0.2), 0.2)
    if theme == "wood":
        return _pcm(_room(_seq((0, _wood(n["D5"], 0.22, 0.65)), (0.1, _wood(n["G5"], 0.22, 0.75)), (0.2, _wood(n["B5"], 0.36))), wet=0.18), 0.3)
    return _pcm(_room(_seq((0, _felt(n["G4"], 0.24, 0.65)), (0.1, _felt(n["B4"], 0.24, 0.75)), (0.2, _felt(n["D5"], 0.4))), wet=0.18), 0.3)


def alarm(theme: str = "butler") -> np.ndarray:
    """Таймер и напоминание: заметно, но без визга. Три фразы, каждая из трёх нот."""
    n = NOTES
    if theme == "classic":
        return _classic_alarm()
    if theme == "drop":
        phrase = [(0, _drop(700, 1000, 0.14)), (0.16, _drop(700, 1000, 0.14)), (0.32, _drop(800, 1200, 0.2))]
    elif theme == "bell":
        phrase = [(0, _bell(n["E6"], 0.25, 0.8)), (0.16, _bell(n["G6"], 0.25, 0.8)), (0.32, _bell(n["C6"] * 2, 0.4))]
    elif theme == "wood":
        phrase = [(0, _wood(n["G5"], 0.28, 0.8)), (0.17, _wood(n["B5"], 0.28, 0.85)), (0.34, _wood(n["D6"], 0.45))]
    else:
        phrase = [(0, _felt(n["C5"], 0.3, 0.8)), (0.17, _felt(n["E5"], 0.3, 0.85)), (0.34, _felt(n["G5"], 0.5))]
    return _pcm(_room(_seq(*[(at + k * 0.85, x) for k in range(3) for at, x in phrase]), wet=0.16), 0.4)
