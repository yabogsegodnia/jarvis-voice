"""Обработка синтезированной речи: убрать гул и резкие свистящие, чуть больше тепла и разборчивости, ровная громкость."""
from __future__ import annotations

import numpy as np
from scipy import signal

TARGET_RMS = 0.11  # около −19 dBFS: все голоса и все фразы одной громкости
PEAK = 0.89


def _shelf(freq: float, gain_db: float, rate: int, high: bool) -> np.ndarray:
    """Полочный фильтр (RBJ cookbook), коэффициенты sos."""
    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * freq / rate
    c, s = np.cos(w), np.sin(w)
    alpha = s / 2 * np.sqrt(2)
    r = 2 * np.sqrt(a) * alpha
    sign = -1 if high else 1
    b0 = a * ((a + 1) - sign * (a - 1) * c + r)
    b1 = sign * 2 * a * ((a - 1) - sign * (a + 1) * c)
    b2 = a * ((a + 1) - sign * (a - 1) * c - r)
    a0 = (a + 1) + sign * (a - 1) * c + r
    a1 = -sign * 2 * ((a - 1) + sign * (a + 1) * c)
    a2 = (a + 1) + sign * (a - 1) * c - r
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def _bell(freq: float, gain_db: float, q: float, rate: int) -> np.ndarray:
    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * freq / rate
    alpha = np.sin(w) / (2 * q)
    a0 = 1 + alpha / a
    return np.array([[(1 + alpha * a) / a0, -2 * np.cos(w) / a0, (1 - alpha * a) / a0, 1.0, -2 * np.cos(w) / a0, (1 - alpha / a) / a0]])


_cache: dict[int, np.ndarray] = {}


def _chain(rate: int) -> np.ndarray:
    if rate not in _cache:
        nyq = rate / 2
        parts = [signal.butter(2, 75 / nyq, "high", output="sos"),  # гул и щелчки дыхания
                 _shelf(180, 1.5, rate, high=False),                # тепло
                 _bell(3000, 1.5, 1.0, rate)]                       # разборчивость
        if rate > 16000:
            parts.append(_shelf(6800, -3.0, rate, high=True))       # резкие «с», «ш»
        _cache[rate] = np.vstack(parts)
    return _cache[rate]


def polish(pcm: np.ndarray, rate: int) -> np.ndarray:
    """int16 → int16. Отдельная фраза: края без щелчка, громкость к общему уровню, пики мягко срезаны."""
    if pcm.size == 0 or not pcm.any():
        return pcm
    x = signal.sosfilt(_chain(rate), pcm.astype(np.float64) / 32768.0)
    voiced = x[np.abs(x) > 0.01]  # паузы не занижают громкость
    rms = np.sqrt((voiced ** 2).mean()) if voiced.size else 0.0
    if rms > 1e-4:
        x = x * min(TARGET_RMS / rms, 6.0)
    x = np.where(np.abs(x) > 0.6, np.sign(x) * (0.6 + (PEAK - 0.6) * np.tanh((np.abs(x) - 0.6) / (PEAK - 0.6))), x)
    n = min(int(0.004 * rate), x.size // 2)
    if n:
        ramp = np.linspace(0, 1, n)
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)
