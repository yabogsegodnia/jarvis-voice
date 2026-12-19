"""Ударения и «ё» для Supertonic. Расстановщик лежит внутри пакета Silero (models/v5_6_ru.pt), сеть не нужна.

Supertonic сам ударений не знает: отдельное слово он бьёт на первый слог. Знак U+0301 после гласной он понимает —
в 24 словах из 24 ударение ушло туда, где стоит знак (замер 13.11.2026, см. config.supertonic_stress).
Цена: torch и пакет Silero в памяти, +400 МБ и 3.5 с при первом вызове; сама разметка фразы — до 5 мс.
"""
from __future__ import annotations

import logging
import re
import threading
from pathlib import Path

log = logging.getLogger("jarvis.stress")

ACUTE = "\u0301"  # знак ударения, ставится после гласной
VOWELS = "аеёиоуыэюя"
MODES = ("marks", "yo", "off")

_lock = threading.Lock()
_loaded: dict[Path, object] = {}  # путь → расстановщик; None — загрузить не вышло, больше не пробуем


def _accentor(path: Path):
    with _lock:
        if path not in _loaded:
            _loaded[path] = None
            if not path.exists():
                log.warning("Ударения выключены: нет %s", path)
                return None
            try:
                import warnings

                import torch

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = torch.package.PackageImporter(str(path)).load_pickle("tts_models", "model")
                _loaded[path] = model.packages[0].accentor
            except Exception as e:  # чужой пакет: формат может смениться с версией модели
                log.warning("Ударения выключены: расстановщик из %s не загрузился (%s: %s)", path.name, type(e).__name__, e)
        return _loaded[path]


def _letters(text: str) -> str:
    return text.replace("+", "").replace("ё", "е").replace("Ё", "Е")


def _word(word: str, mode: str) -> str:
    if "+" not in word:
        return word
    low = word.lower()
    if mode != "marks" or "ё" in low or sum(c in VOWELS for c in low) < 2:
        return word.replace("+", "")  # «ё» ударна и так, односложному слову знак не нужен
    return re.sub(r"\+(\w)", lambda m: m.group(1) + ACUTE, word).replace("+", "")


def mark(text: str, model: Path, mode: str = "marks") -> str:
    """Текст с восстановленной «ё» и, в режиме marks, со знаком ударения после ударной гласной.

    Любой сбой расстановщика возвращает исходный текст: голос важнее ударений."""
    accentor = _accentor(model)
    if accentor is None:
        return text
    try:
        with _lock:
            out = accentor(text, stress_single_vowel=False)
        if not isinstance(out, str) or _letters(out) != _letters(text):
            raise ValueError(f"расстановщик изменил текст: {out!r}")
    except Exception as e:
        log.warning("Ударения пропущены для %r (%s: %s)", text[:60], type(e).__name__, e)
        return text
    # «+» расстановщика Supertonic произносит как мусор, поэтому в результате его быть не должно
    return re.sub(r"[\w+]+", lambda m: _word(m.group(0), mode), out).replace("+", "")
