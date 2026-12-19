"""Голос Джарвиса. Движки по порядку из настроек: обычно Supertonic (локально, 44 кГц), запасной Silero.
Есть и облачные: Gemini TTS (10 запросов в сутки) и Edge «Дмитрий» (первый звук 2–7 с).

• Речь начинается с первого предложения, пока модель пишет остальное; остаток ответа уходит в синтез
  крупными кусками: у бесплатного Gemini TTS лимит запросов в минуту, а не символов.
• Звук каждого куска приходит потоком и сразу играет; stop() обрывает мгновенно.
• Движок, упёршийся в лимит или ошибку, отдыхает (cooldown), следующий подхватывает.
• Короткие фразы кэшируются на диск и звучат без задержки.
"""
from __future__ import annotations

import asyncio
import base64
import concurrent.futures as cf
import hashlib
import json
import logging
import os
import queue
import re
import subprocess
import threading
import time
import unicodedata
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from . import persona, stress
from .config import MODELS, Settings
from .polish import polish

log = logging.getLogger("jarvis.voice")

OUT_RATE = 48000
CACHE_MAX_CHARS = 90
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"


# ── плеер ──────────────────────────────────────────────────────────────────────

class Player:
    """Один постоянный выходной поток; play() дописывает PCM, stop() обрывает мгновенно."""

    def __init__(self, volume: float = 1.0):
        self.volume = volume
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self._stream = None
        self.level = 0.0  # громкость текущего звука 0..1 (для индикации)
        self.null = bool(os.environ.get("JARVIS_NULL_AUDIO"))  # тесты: звук никуда не выводится
        self.played = 0  # сэмплов отдано в вывод (для тестов)
        self.divert = False  # звук забирает другой вывод через take() (rooms.PhoneOut), карта играет тишину

    def take(self, n: int) -> bytes:
        """До n байт из очереди воспроизведения; очередь опустела — idle."""
        with self._lock:
            chunk = bytes(self._buf[:n])
            del self._buf[:n]
            if not self._buf:
                self._idle.set()
        return chunk

    def _null_sink(self) -> None:
        while True:
            time.sleep(0.02)
            with self._lock:
                n = min(len(self._buf), int(OUT_RATE * 0.02 * 2) * 4)  # «играем» в 4 раза быстрее реального
                del self._buf[:n]
                self.played += n // 2
                if not self._buf:
                    self._idle.set()

    def _ensure(self) -> None:
        if self._stream is not None:
            return
        if self.null:
            self._stream = threading.Thread(target=self._null_sink, daemon=True, name="null-sink")
            self._stream.start()
            return
        import sounddevice as sd

        def cb(outdata, frames, t, status):
            need = frames * 2
            chunk = b"" if self.divert else self.take(need)
            if len(chunk) < need:
                chunk += b"\0" * (need - len(chunk))
            arr = np.frombuffer(chunk, dtype=np.int16)
            outdata[:] = arr.reshape(-1, 1)
            if not self.divert:
                self.level = float(np.abs(arr).mean()) / 8000

        # своё имя потока: tools.audio_output по нему не уносит голос на колонку, а WirePlumber помнит его выход
        os.environ["PIPEWIRE_ALSA"] = '{ application.name = "Джарвис" }'
        try:
            self._stream = sd.OutputStream(samplerate=OUT_RATE, channels=1, dtype="int16", blocksize=OUT_RATE // 20,
                                           latency="low", callback=cb)
        finally:  # иначе имя унаследуют программы, которые Джарвис запускает
            os.environ.pop("PIPEWIRE_ALSA", None)
        self._stream.start()

    def play(self, pcm: np.ndarray) -> None:
        if pcm.size == 0:
            return
        self._ensure()
        if self.volume != 1.0:
            pcm = np.clip(pcm.astype(np.float32) * self.volume, -32768, 32767).astype(np.int16)
        with self._lock:
            self._buf += pcm.tobytes()
            self._idle.clear()

    def stop(self) -> None:
        with self._lock:
            self._buf.clear()
        self._idle.set()

    @property
    def playing(self) -> bool:
        return not self._idle.is_set()

    def wait(self, cancel: threading.Event | None = None) -> None:
        while not self._idle.wait(0.05):
            if cancel is not None and cancel.is_set():
                self.stop()
                return
        time.sleep(0.12)  # хвост последнего блока в звуковой карте


class Rvc:
    """Перекраска голоса RVC в отдельном процессе (.rvc-venv, см. rvc_worker.py). Сбой → звучит исходный голос."""

    VENV_PY = MODELS.parent / ".rvc-venv" / "bin" / "python"
    WORKER = Path(__file__).with_name("rvc_worker.py")

    def __init__(self, s: Settings):
        self.s = s
        self.model = MODELS / s.rvc_model if s.rvc_model else None
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._down_until = 0.0

    def available(self) -> bool:
        return bool(self.model and self.model.exists() and self.VENV_PY.exists())

    def _ensure(self) -> subprocess.Popen:
        if self._proc and self._proc.poll() is None:
            return self._proc
        index = MODELS / self.s.rvc_index if self.s.rvc_index else None
        cmd = [str(self.VENV_PY), "-I", str(self.WORKER), str(self.model),
               str(index) if index and index.exists() else "", str(self.s.rvc_pitch), str(self.s.rvc_index_rate),
               str(self.s.rvc_gate)]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if self._proc.stdout.read(4) != b"RDY!":
            raise RuntimeError("rvc: воркер не запустился")
        return self._proc

    def __call__(self, pcm: np.ndarray) -> np.ndarray:
        if pcm.size == 0 or not pcm.any() or time.time() < self._down_until:
            return pcm  # паузы между предложениями не гоняем через модель
        try:
            with self._lock:
                p = self._ensure()
                data = pcm.astype(np.int16).tobytes()
                p.stdin.write(len(data).to_bytes(4, "little") + data)
                p.stdin.flush()
                n = int.from_bytes(p.stdout.read(4), "little")
                out = np.frombuffer(p.stdout.read(n), dtype=np.int16)
            if out.size == 0:
                raise RuntimeError("пустой ответ")
            return out
        except Exception as e:
            log.warning("rvc: %s — 60 с говорю исходным голосом", e)
            self._down_until = time.time() + 60
            if self._proc:
                self._proc.kill()
                self._proc = None
            return pcm


# ── текст для речи ─────────────────────────────────────────────────────────────

_URL = re.compile(r"https?://[^\s,;!?)»]+(?<![.])")
_MD = re.compile(r"[*_`#>|]+")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️]")
_CLAUSE = re.compile(r"[,;:]\s+|\s+[—–]\s+")
_SENT_END = re.compile(r"[.!?…]+[»\")]?\s+|\n+")  # пробел после точки обязателен: «3.5» не режем
_PATH_PART = r"[\w+-]+(?:\.[\w+-]+)*"
_PATH = re.compile(rf"(?<![\w/.])(?:~/{_PATH_PART}(?:/{_PATH_PART})*|(?:\.{{1,2}})?/{_PATH_PART}(?:/{_PATH_PART})+)/?")


_DEGREES = re.compile(r"(\d+(?:[.,]\d+)?)\s*°C?")
_PERCENT = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
# после этих слов (и в диапазоне «18…21») нужен родительный падеж: «до 21 градуса», «около 3 процентов»
_GENITIVE = re.compile(r"(?:\b(?:до|от|около|более|менее|больше|меньше|свыше|выше|ниже|с|из|без|после)"
                       r"|\d\s*(?:…|\.\.\.|–|—))\s*(?:(?:плюс|минус)\s+|[+−-])?$", re.I)


def _with_unit(m: re.Match, unit: str) -> str:
    """«1 процент», «22 процента», «25 процентов», «3,5 процента»: единица согласуется с числом."""
    number = m.group(1)
    if "." in number or "," in number:
        return f"{number} {unit}а"
    n = int(number)
    one = n % 10 == 1 and n % 100 != 11
    if _GENITIVE.search(m.string[:m.start()]):
        ending = "а" if one else "ов"
    else:
        ending = "" if one else "а" if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else "ов"
    return f"{number} {unit}{ending}"


def clean_for_speech(text: str) -> str:
    text = text.replace(" ", " ").replace(" ", " ").replace("‑", "-")
    text = _URL.sub("ссылка", text)
    text = _PATH.sub("путь", text)  # страховка: диктовать пути модели запрещено, но на слух это каша
    # «[вызвал инструменты: …]» — так история выглядит для другой модели; иная повторяет это текстом
    text = re.sub(r"\[(?:вызвал инструмент|результат инструмента)[^\]]*(?:\]|$)", "", text)
    text = re.sub(r"\[[^\]]{0,24}\]", "", text)  # служебные пометки модели вроде «[тишина]» не озвучиваем
    text = _MD.sub("", text)
    text = _EMOJI.sub("", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    text = _DEGREES.sub(lambda m: _with_unit(m, "градус"), text).replace("°", " градусов")
    text = _PERCENT.sub(lambda m: _with_unit(m, "процент"), text)
    return persona.drop_empty_address(re.sub(r"\s+", " ", text).strip())



class SentenceSplitter:
    """Режет поток дельт на куски для синтеза. Первый кусок — как можно раньше: по первой запятой или тире,
    как только набралось несколько слов (голос стартует с первых слов, а не с конца предложения).
    Дальше — по предложениям; слишком длинные — по запятой."""

    FIRST_MIN = 14  # символов: «Добрый вечер, сэр» — уже можно говорить

    def __init__(self, soft_limit: int = 160):
        self.buf = ""
        self.soft_limit = soft_limit
        self.first = True

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        out = []
        while True:
            m = _SENT_END.search(self.buf)
            if self.first:
                c = _CLAUSE.search(self.buf, self.FIRST_MIN)
                if c and (not m or c.end() < m.end()):
                    m = c
            if m:
                piece, self.buf = self.buf[:m.end()], self.buf[m.end():]
                if piece.strip():
                    out.append(piece.strip())
                    self.first = False
                continue
            if len(self.buf) > self.soft_limit:
                i = self.buf.rfind(", ", 0, self.soft_limit)
                if i > 20:
                    out.append(self.buf[:i + 1].strip())
                    self.first = False
                    self.buf = self.buf[i + 2:]
                    continue
            break
        return out

    def flush(self) -> list[str]:
        rest, self.buf = self.buf.strip(), ""
        return [rest] if rest else []


# ── движки ────────────────────────────────────────────────────────────────────

SENTENCE_PAUSE = 0.2  # с: 0.12 звучало как скороговорка
TRIM_HEAD, TRIM_TAIL = 0.05, 0.15  # с: Supertonic сам дописывает 0.3–0.7 с тишины по краям фразы (замер 19.11)


def trim_silence(audio: np.ndarray, rate: int, threshold: float = 0.01) -> np.ndarray:
    """Срезает тишину по краям, оставляя мягкий запас: хвост короче 0.15 с глотает затухание и глухие согласные."""
    win = max(1, rate // 100)
    peaks = np.abs(audio[: len(audio) // win * win]).reshape(-1, win).max(axis=1)
    loud = np.flatnonzero(peaks > threshold)
    if not len(loud):
        return audio
    start = max(0, loud[0] * win - int(TRIM_HEAD * rate))
    end = min(len(audio), (loud[-1] + 1) * win + int(TRIM_TAIL * rate))
    return audio[start:end]


def pause_after(piece: str) -> float:
    """Первый кусок ответа часто обрывается на запятой: там пауза короче, иначе фраза разваливается."""
    return 0.1 if re.search(r"[,;:—–-]\s*$", piece) else SENTENCE_PAUSE

class EngineDown(Exception):
    def __init__(self, msg: str, cooldown: float):
        super().__init__(msg)
        self.cooldown = cooldown


def to_out_rate(pcm: np.ndarray, rate: int) -> np.ndarray:
    if rate == OUT_RATE or pcm.size == 0:
        return pcm
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(OUT_RATE, rate)
    return np.clip(resample_poly(pcm.astype(np.float32), OUT_RATE // g, rate // g), -32768, 32767).astype(np.int16)


class Upsampler:
    """Для потока мелких кусков (Gemini): частота в целое число раз выше, фильтр помнит хвост прошлого куска,
    поэтому на стыках нет щелчков. Задержка 1 мс."""

    def __init__(self, factor: int):
        from scipy.signal import firwin

        self.k = factor
        self.taps = firwin(48 * factor + 1, 1 / factor) * factor
        self.zi = np.zeros(self.taps.size - 1)

    def __call__(self, pcm: np.ndarray) -> np.ndarray:
        from scipy.signal import lfilter

        up = np.zeros(pcm.size * self.k)
        up[::self.k] = pcm
        y, self.zi = lfilter(self.taps, 1.0, up, zi=self.zi)
        return np.clip(y, -32768, 32767).astype(np.int16)


class Gemini:
    name = "gemini"
    rate = 24000
    pieces = True  # звук идёт кусками по десятку миллисекунд, а не по предложению

    def __init__(self, s: Settings):
        self.s = s
        import httpx

        self.http = httpx.Client(timeout=httpx.Timeout(20.0, connect=5.0))

    def available(self) -> bool:
        return bool(os.environ.get("GEMINI_API_KEY"))

    def stream(self, text: str) -> Iterator[np.ndarray]:
        body = {
            "contents": [{"parts": [{"text": f"[{self.s.gemini_tts_style}] {text}" if self.s.gemini_tts_style else text}]}],
            "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": self.s.gemini_voice}}}},
        }
        url = GEMINI_URL.format(model=self.s.gemini_tts_model)
        got = False
        with self.http.stream("POST", url, json=body, headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}) as r:
            if r.status_code != 200:
                detail = r.read()[:300].decode(errors="replace")
                raise EngineDown(f"gemini tts HTTP {r.status_code}: {detail}",
                                 _retry_delay(detail) if r.status_code == 429 else 30.0)
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                d = json.loads(line[6:])
                for p in (d.get("candidates") or [{}])[0].get("content", {}).get("parts", []):
                    data = p.get("inlineData", {}).get("data")
                    if data:
                        raw = base64.b64decode(data)
                        if raw[:4] == b"RIFF":  # некоторые модели присылают WAV-заголовок
                            raw = raw[44:]
                        got = True
                        yield np.frombuffer(raw, dtype=np.int16)
        if not got:
            raise EngineDown("gemini tts: без звука", 30.0)


def _retry_delay(detail: str) -> float:
    m = re.search(r'"retryDelay":\s*"(\d+)', detail)
    return float(m.group(1)) + 1 if m else 60.0


class Edge:
    name = "edge"
    rate = OUT_RATE
    TIMEOUT = 4.0

    def __init__(self, s: Settings):
        self.s = s
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True, name="edge-loop").start()

    def available(self) -> bool:
        return True

    async def _once(self, text: str) -> bytes:
        import edge_tts

        buf = bytearray()
        # rate≠0 сервис сейчас отвергает (проверено 2026-10-27), поэтому только высота тона
        async for m in edge_tts.Communicate(text, self.s.voice, pitch=self.s.voice_pitch).stream():
            if m["type"] == "audio":
                buf += m["data"]
        if len(buf) < 1500:
            raise RuntimeError("пустой ответ")
        return bytes(buf)

    async def _race(self, text: str) -> bytes:
        async def delayed(d):
            await asyncio.sleep(d)
            return await self._once(text)

        tasks = [asyncio.ensure_future(delayed(d)) for d in (0.0, 0.7)]
        try:
            for fut in asyncio.as_completed(tasks, timeout=self.TIMEOUT):
                try:
                    return await fut
                except Exception as e:
                    log.debug("edge attempt failed: %s", e)
            raise RuntimeError("все попытки неудачны")
        finally:
            for t in tasks:
                t.cancel()

    def stream(self, text: str) -> Iterator[np.ndarray]:
        try:
            mp3 = asyncio.run_coroutine_threadsafe(self._race(text), self._loop).result(self.TIMEOUT + 1)
        except Exception as e:
            raise EngineDown(f"edge: {e}", 60.0) from e
        out = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-f", "s16le", "-ac", "1", "-ar", str(OUT_RATE), "-"],
                             input=mp3, capture_output=True, check=True, timeout=10).stdout
        yield np.frombuffer(out, dtype=np.int16)


LATIN_WORDS = {"firefox": "файрфокс", "youtube": "ютуб", "google": "гугл", "telegram": "телеграм", "steam": "стим",
               "discord": "дискорд", "spotify": "спотифай", "chrome": "хром", "linux": "линукс", "windows": "виндоус",
               "iphone": "айфон", "wi-fi": "вай-фай", "wifi": "вай-фай", "ok": "окей", "jarvis": "джарвис",
               "openclaw": "оупенклоу", "claude": "клод", "gemini": "джемини", "hyprland": "хайпрлэнд",
               "github": "гитхаб", "python": "пайтон", "email": "имейл", "cpu": "процессор", "ram": "оперативка",
               "usb": "ю-эс-би", "ai": "эй-ай", "it": "ай-ти", "pdf": "пэ-дэ-эф", "vpn": "ви-пи-эн",
               "ctrl": "контрол", "control": "контрол", "alt": "альт", "shift": "шифт", "win": "вин", "super": "супер",
               "space": "пробел", "enter": "энтер", "esc": "эскейп", "escape": "эскейп", "tab": "таб",
               "backspace": "бэкспейс", "delete": "делит", "geforce": "джифорс", "now": "нау", "nvidia": "энвидиа",
               "dota": "дота", "keyboard": "кейборд", "layout": "лэйаут", "settings": "сеттингс", "ping": "пинг",
               "hdmi": "эйч-ди-эм-ай", "displayport": "дисплей-порт", "tailscale": "тейлскейл", "bios": "биос",
               "gpu": "видеокарта", "fps": "эф-пи-эс", "sudo": "судо", "bluetooth": "блютуз"}
# Буквы называем как принято: «Ctrl+G» — «контрол джи», а не «ктрл г» (на слух выходило «винспаки», «Гибарт Л»).
LETTERS = {"a": "эй", "b": "би", "c": "си", "d": "ди", "e": "и", "f": "эф", "g": "джи", "h": "эйч", "i": "ай",
           "j": "джей", "k": "кей", "l": "эл", "m": "эм", "n": "эн", "o": "оу", "p": "пи", "q": "кью", "r": "ар",
           "s": "эс", "t": "ти", "u": "ю", "v": "ви", "w": "дабл-ю", "x": "икс", "y": "уай", "z": "зед"}
RU_LETTERS = {"Б": "бэ", "В": "вэ", "Г": "гэ", "Д": "дэ", "Ж": "жэ", "З": "зэ", "К": "кэ", "Л": "эл", "М": "эм",
              "Н": "эн", "П": "пэ", "Р": "эр", "С": "эс", "Т": "тэ", "Ф": "эф", "Х": "ха", "Ц": "цэ", "Ч": "чэ",
              "Ш": "ша", "Щ": "ща"}
_LAT = [("sch", "щ"), ("sh", "ш"), ("ch", "ч"), ("zh", "ж"), ("th", "т"), ("ph", "ф"), ("oo", "у"), ("ee", "и"),
        ("ck", "к"), ("qu", "кв"), ("x", "кс"), ("a", "а"), ("b", "б"), ("c", "к"), ("d", "д"), ("e", "е"), ("f", "ф"),
        ("g", "г"), ("h", "х"), ("i", "и"), ("j", "дж"), ("k", "к"), ("l", "л"), ("m", "м"), ("n", "н"), ("o", "о"),
        ("p", "п"), ("q", "к"), ("r", "р"), ("s", "с"), ("t", "т"), ("u", "у"), ("v", "в"), ("w", "в"), ("y", "й"),
        ("z", "з")]


def _translit(word: str) -> str:
    w = word.lower()
    if w in LATIN_WORDS:
        return LATIN_WORDS[w]
    if "-" in w:  # USB-C: каждая часть читается сама по себе
        return "-".join(_translit(part) for part in word.split("-"))
    # 4 буквы — по буквам только без гласных (HDCP): ASUS и SATA читаются словом
    if len(w) == 1 or (word.isupper() and (len(w) <= 3 or (len(w) == 4 and not set(w) & set("aeiouy")))):  # клавиша или аббревиатура: по буквам
        return "-".join(LETTERS.get(ch, ch) for ch in w)
    out, i = "", 0
    while i < len(w):
        for lat, cyr in _LAT:
            if w.startswith(lat, i):
                out += cyr
                i += len(lat)
                break
        else:
            out += w[i]
            i += 1
    return out


def _clock_part(m: re.Match) -> str:
    """Минуты и секунды после двоеточия. Ведущий ноль называется: иначе num2words читал 20:05 как «двадцать пять»."""
    mm = m.group(1)
    if mm == "00":
        return " ноль ноль"
    return f" ноль {mm[1]}" if mm[0] == "0" else f" {mm}"


_UNITS = {"Гц": "герц", "ГЦ": "герц", "кГц": "килогерц", "МГц": "мегагерц", "ГГц": "гигагерц",
          "МБ": "мегабайт", "ГБ": "гигабайт", "ТБ": "терабайт"}
_UNIT = re.compile(rf"(?:(\d+(?:[.,]\d+)?)\s*)?(?<![A-Za-zА-Яа-яЁё])({'|'.join(_UNITS)})\b")


def _unit(m: re.Match) -> str:
    """«144 Гц» → «144 герца», «60 Гц» → «60 герц»: окончание по числу."""
    number, word = m.group(1), _UNITS[m.group(2)]
    if number is None:
        return word
    if number.isdigit() and _GENITIVE.search(m.string[:m.start()]):  # «до 144 Гц» — «до ста сорока четырёх герц»
        one = int(number) % 10 == 1 and int(number) % 100 != 11
        return f"{number} {word}{'а' if one else ''}"
    few = not number.isdigit() or (int(number) % 10 in (2, 3, 4) and int(number) % 100 not in (12, 13, 14))
    return f"{number} {word}{'а' if few else ''}"


def prepare_for_silero(text: str) -> str:
    """Silero не читает цифры и латиницу: числа — словами, латиница — кириллицей."""
    from num2words import num2words

    def num(m):
        s = m.group(0).replace(",", ".")
        try:
            if "." in s:
                return num2words(float(s), lang="ru")
            # «до 93 градусов» — «до девяноста трёх»; время («до 20 54», «до 12 ноль ноль») и годы не склоняем
            genitive = _GENITIVE.search(m.string[:m.start()]) and not re.match(r"\s+(?:\d|ноль|год)", m.string[m.end():])
            if not genitive:
                return num2words(int(s), lang="ru")
            feminine = re.match(r"\s+(?!и\b|или\b)\w+[ыи]\b", m.string[m.end():])  # «около 1 минуты» — «около одной»
            return num2words(int(s), lang="ru", case="genitive", gender="f" if feminine else "m")
        except (ValueError, OverflowError):
            return s

    text = re.sub(r"(\d)\s*(?:…|\.\.\.|–|—)\s*(?=[+-−]?\d)", r"\1 до ", text)  # +8…+12 → +8 до +12
    text = re.sub(r"(?<=\d):(\d\d)\b", _clock_part, text)        # 20:54 → 20 54, 20:05 → 20 ноль 5
    text = re.sub(r"(?<=\d)\s*×\s*(?=\d)|(?<=\d{3})\s*[xх]\s*(?=\d{3})", " на ", text)    # 2560×1440 — не одно число
    text = re.sub(r"\b([248])[KК]\b", r"\1 ка", text)
    text = _UNIT.sub(_unit, text)
    text = re.sub(r"(?<=\d)(?=[A-Za-zА-ЯЁ])|(?<=[A-Za-z])(?=\d)", " ", text)  # 275Q, 125А: слова не слипаются
    text = re.sub(r"\bм/с\b", "метров в секунду", text)
    text = re.sub(r"\bкм/ч\b", "километров в час", text)
    text = re.sub(r"(?<!\w)\+(?=\d)", "плюс ", text)
    text = re.sub(r"(?<!\w)[-−](?=\d)", "минус ", text)
    text = re.sub(r"\d+(?:[.,]\d+)?", num, text)
    text = re.sub(r"[A-Za-z][A-Za-z'-]*", lambda m: _translit(m.group(0)), text)
    # аббревиатура из одних согласных: «ММР» — «эм-эм-эр»
    text = re.sub(r"\b[БВГДЖЗКЛМНПРСТФХЦЧШЩ]{2,5}\b", lambda m: "-".join(RU_LETTERS[c] for c in m.group(0)), text)
    text = re.sub(r"[…]", ".", text)
    text = re.sub(r"[^\w\s.,!?—:;()«»\"-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class Silero:
    name = "silero"

    def __init__(self, s: Settings):
        self.s = s
        self.rate = 24000 if s.rvc_model else OUT_RATE  # RVC ждёт 24 кГц
        self.path = MODELS / s.silero_model
        self._model = None
        self._lock = threading.Lock()

    def available(self) -> bool:
        return self.path.exists()

    def _get(self):
        with self._lock:
            if self._model is None:
                import warnings

                import torch

                torch.set_num_threads(4)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self._model = torch.package.PackageImporter(str(self.path)).load_pickle("tts_models", "model")
            return self._model

    def stream(self, text: str) -> Iterator[np.ndarray]:
        model = self._get()
        # по предложениям: первое звучит через ~0.1–0.3 с, пока синтезируются остальные
        for sentence in re.split(r"(?<=[.!?])\s+", prepare_for_silero(text)):
            if not re.search(r"\w", sentence):
                continue
            kw = {"text": sentence}
            if (self.s.silero_pitch, self.s.silero_rate) != ("medium", "medium"):
                esc = sentence.replace("&", " и ").replace("<", " ").replace(">", " ")
                kw = {"ssml_text": f'<speak><prosody rate="{self.s.silero_rate}" pitch="{self.s.silero_pitch}">'
                                   f"{esc}</prosody></speak>"}
            with self._lock:
                audio = model.apply_tts(speaker=self.s.local_speaker, sample_rate=self.rate, **kw)
            yield (audio.numpy() * 32767 * 1.3).clip(-32768, 32767).astype(np.int16)
            yield np.zeros(int(pause_after(sentence) * self.rate), dtype=np.int16)


class Supertonic:
    """Supertonic 3 (ONNX, локально, github.com/supertone-oss-archive/supertonic). Основной голос.

    На i5-10210U в 5.4 раза быстрее реального времени при 5 шагах, «Минутку.» за 0.41 с, +440 МБ памяти (замер 2026-11-05).
    Семя шума постоянное: одна и та же фраза звучит одинаково и голос не «плавает» от предложения к предложению."""

    name = "supertonic"
    MAX_CHARS = 280

    def __init__(self, s: Settings):
        if s.supertonic_stress not in stress.MODES:
            raise ValueError(f"supertonic_stress = {s.supertonic_stress!r}: нужно одно из {stress.MODES}")
        self.s = s
        self.root = MODELS / "supertonic3"
        self.rate = 44100
        self._lock = threading.Lock()
        self._sessions = None

    def available(self) -> bool:
        return (self.root / "onnx" / "vocoder.onnx").exists() and (self.root / "voice_styles" / f"{self.s.supertonic_voice}.json").exists()

    def _load(self) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self._sessions = [ort.InferenceSession(str(self.root / "onnx" / f"{n}.onnx"), sess_options=opts,
                                               providers=["CPUExecutionProvider"])
                          for n in ("duration_predictor", "text_encoder", "vector_estimator", "vocoder")]
        cfg = json.loads((self.root / "onnx" / "tts.json").read_text(encoding="utf-8"))
        self.rate = cfg["ae"]["sample_rate"]
        self._chunk = cfg["ae"]["base_chunk_size"] * cfg["ttl"]["chunk_compress_factor"]
        self._latent = cfg["ttl"]["latent_dim"] * cfg["ttl"]["chunk_compress_factor"]
        self._index = json.loads((self.root / "onnx" / "unicode_indexer.json").read_text(encoding="utf-8"))
        style = json.loads((self.root / "voice_styles" / f"{self.s.supertonic_voice}.json").read_text(encoding="utf-8"))
        self._ttl = np.array(style["style_ttl"]["data"], dtype=np.float32).reshape(style["style_ttl"]["dims"])
        self._dp = np.array(style["style_dp"]["data"], dtype=np.float32).reshape(style["style_dp"]["dims"])

    def _ids(self, text: str) -> np.ndarray:
        text = unicodedata.normalize("NFKD", text).replace("—", "-").replace("–", "-")
        if not re.search(r"[.!?;:,…»\"]$", text):
            text += "."
        known = [self._index[ord(c)] for c in f"<ru>{text}</ru>" if ord(c) < len(self._index)]
        return np.array([[i for i in known if i >= 0]], dtype=np.int64)

    def _synth(self, text: str, steps: int, tempo: str | None = None) -> np.ndarray:
        """tempo — текст, по которому считается длина фразы: знаки ударения её растягивают на 6%, хотя звуков не добавляют."""
        dp, enc, est, voc = self._sessions
        ids = self._ids(text)
        mask = np.ones((1, 1, ids.shape[1]), dtype=np.float32)
        paced = self._ids(tempo) if tempo else ids
        dur, *_ = dp.run(None, {"text_ids": paced, "style_dp": self._dp,
                                "text_mask": np.ones((1, 1, paced.shape[1]), dtype=np.float32)})
        dur = dur / self.s.supertonic_speed
        emb, *_ = enc.run(None, {"text_ids": ids, "style_ttl": self._ttl, "text_mask": mask})
        n = int((dur[0] * self.rate + self._chunk - 1) // self._chunk)
        xt = np.random.default_rng(0).standard_normal((1, self._latent, n)).astype(np.float32)
        latent_mask = np.ones((1, 1, n), dtype=np.float32)
        for i in range(steps):
            xt, *_ = est.run(None, {"noisy_latent": xt, "text_emb": emb, "style_ttl": self._ttl, "text_mask": mask,
                                    "latent_mask": latent_mask, "current_step": np.array([i], dtype=np.float32),
                                    "total_step": np.array([steps], dtype=np.float32)})
        wav, *_ = voc.run(None, {"latent": xt})
        return wav[0][: int(self.rate * dur[0])]

    def stream(self, text: str) -> Iterator[np.ndarray]:
        """Все куски за supertonic_steps шагов. Начало ответа за 3 шага пробовали 05.11: на 0.17 с раньше, но короткие
        фразы превращались в кашу («Лучше не есть» → «Гицнить», 12 из 40 начал ответов неразборчивы)."""
        for sentence in re.split(r"(?<=[.!?])\s+", prepare_for_silero(text)):
            if not re.search(r"\w", sentence):
                continue
            steps = self.s.supertonic_steps
            plain = spoken = sentence[: self.MAX_CHARS]
            if self.s.supertonic_stress != "off":
                spoken = stress.mark(plain, MODELS / self.s.silero_model, self.s.supertonic_stress)
            with self._lock:
                if self._sessions is None:
                    self._load()
                audio = trim_silence(self._synth(spoken, steps, tempo=plain), self.rate)
            yield (np.clip(audio, -1, 1) * 32767).astype(np.int16)
            yield np.zeros(int(pause_after(sentence) * self.rate), dtype=np.int16)


class Piper:
    """Piper (ONNX, локально). Числа и латиницу читает сам (espeak), звук идёт по предложениям."""

    name = "piper"

    def __init__(self, s: Settings):
        self.rate = 24000 if s.rvc_model else OUT_RATE  # RVC ждёт 24 кГц
        self.path = MODELS / "piper" / f"{s.piper_voice}.onnx"
        self._voice = None
        self._lock = threading.Lock()

    def available(self) -> bool:
        return self.path.exists()

    def stream(self, text: str) -> Iterator[np.ndarray]:
        from piper import PiperVoice

        with self._lock:
            if self._voice is None:
                self._voice = PiperVoice.load(str(self.path))
            # латиницу espeak читает по буквам — переводим в кириллицу, как для Silero
            text = re.sub(r"[A-Za-z][A-Za-z'-]*", lambda m: _translit(m.group(0)), text)
            chunks = self._voice.synthesize(text)
            for c in chunks:
                pcm = c.audio_int16_array
                if c.sample_rate != self.rate:  # 22050 → 24000 для RVC: линейной интерполяции для речи достаточно
                    n = int(len(pcm) * self.rate / c.sample_rate)
                    pcm = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.int16)
                yield pcm
                yield np.zeros(int(SENTENCE_PAUSE * self.rate), dtype=np.int16)


ENGINES = {"supertonic": Supertonic, "gemini": Gemini, "edge": Edge, "silero": Silero, "piper": Piper}


# ── общий вход ────────────────────────────────────────────────────────────────

class Segment:
    """Кусок текста: PCM приходит потоком из рабочего потока синтеза."""

    def __init__(self, text: str):
        self.text = text
        self.q: queue.Queue[np.ndarray | None] = queue.Queue()

    def chunks(self, timeout: float = 15.0) -> Iterator[np.ndarray]:
        while True:
            try:
                c = self.q.get(timeout=timeout)
            except queue.Empty:
                log.warning("синтез «%s…» завис", self.text[:30])
                return
            if c is None:
                return
            yield c


class Voice:
    def __init__(self, settings: Settings):
        self.s = settings
        self.player = Player(settings.volume)
        self.cache_dir = settings.data_dir / "tts_cache"
        self.cache_dir.mkdir(exist_ok=True)
        self.engines = [ENGINES[n](settings) for n in settings.tts_engines if n in ENGINES]
        self.engines = [e for e in self.engines if e.available()]
        if not self.engines:
            raise RuntimeError("нет ни одного доступного движка речи")
        self._down_until: dict[str, float] = {}
        self._pool = cf.ThreadPoolExecutor(3, thread_name_prefix="tts")
        self.last_engine = ""
        rvc = Rvc(settings)
        self.rvc = rvc if rvc.available() else None

    def warm_up(self) -> None:
        """Загружает основной локальный голос заранее. Запасной — только если понадобится: torch для Silero занимает гигабайт."""
        for e in self.engines:
            if isinstance(e, (Supertonic, Silero, Piper)):
                conv = self.rvc if self.rvc and not isinstance(e, Supertonic) else (lambda x: x)
                self._pool.submit(lambda e=e, conv=conv: [conv(p) for p in e.stream("Готов.")])
                break

    def _cache_key(self, text: str):
        rvc = f"{self.s.rvc_model}|{self.s.rvc_index}|{self.s.rvc_pitch}|{self.s.rvc_index_rate}|{self.s.rvc_gate}" if self.rvc else ""
        key = f"{self.s.tts_engines}|{self.s.piper_voice}|{self.s.silero_model}|{self.s.local_speaker}|{self.s.silero_pitch}|{self.s.silero_rate}|{self.s.voice_fx}|{OUT_RATE}|{self.s.supertonic_voice}|{self.s.supertonic_steps}|{self.s.supertonic_stress}|v4|{self.s.supertonic_speed}|{self.s.gemini_voice}|{self.s.gemini_tts_style}|{self.s.voice}|{self.s.voice_pitch}|{rvc}|{text}"
        return self.cache_dir / (hashlib.sha1(key.encode()).hexdigest() + ".pcm")

    def _synth_into(self, seg: Segment) -> None:
        """Рабочий поток: пробует движки по порядку, складывает PCM в сегмент."""
        text = clean_for_speech(seg.text)
        try:
            if not text:
                return
            cache = self._cache_key(text) if len(text) <= CACHE_MAX_CHARS else None
            if cache and cache.exists():
                self.last_engine = "cache"
                seg.q.put(np.frombuffer(cache.read_bytes(), dtype=np.int16))
                return
            for eng in self.engines:
                if time.time() < self._down_until.get(eng.name, 0):
                    continue
                parts: list[np.ndarray] = []
                conv = self.rvc if self.rvc and isinstance(eng, (Silero, Piper)) else (lambda x: x)
                finish = self._finisher(eng)
                try:
                    for pcm in eng.stream(text):
                        pcm = finish(conv(pcm))
                        parts.append(pcm)
                        seg.q.put(pcm)
                    self.last_engine = eng.name
                    if cache and parts:
                        cache.write_bytes(np.concatenate(parts).tobytes())
                    return
                except EngineDown as e:
                    self._down_until[eng.name] = time.time() + e.cooldown
                    log.warning("%s — отдыхает %.0f с", e, e.cooldown)
                except Exception as e:
                    self._down_until[eng.name] = time.time() + 20
                    log.warning("%s: ошибка синтеза: %s", eng.name, e)
                if parts:  # часть фразы уже прозвучала — второй раз начало не повторяем
                    return
            log.error("ни один движок не озвучил: %s", text[:60])
        finally:
            seg.q.put(None)

    def _finisher(self, eng):
        """Предложение целиком: обработка и частота вывода. Поток кусков: только частота, с памятью между кусками."""
        if getattr(eng, "pieces", False) and OUT_RATE % eng.rate == 0:
            return Upsampler(OUT_RATE // eng.rate) if OUT_RATE != eng.rate else (lambda pcm: pcm)
        return lambda pcm: to_out_rate(polish(pcm, eng.rate) if self.s.voice_fx else pcm, eng.rate)

    def _start(self, text: str) -> Segment:
        seg = Segment(text)
        self._pool.submit(self._synth_into, seg)
        return seg

    def say(self, text: str, cancel: threading.Event | None = None, wait: bool = True) -> str:
        return self.say_stream([text], cancel, wait)

    def say_stream(self, deltas: Iterable[str], cancel: threading.Event | None = None, wait: bool = True,
                   on_first_audio=None) -> str:
        """Озвучивает поток текста. Первое предложение — сразу; остальное копится и уходит крупными кусками,
        пока звучит предыдущее. Возвращает весь сказанный текст."""
        cancel = cancel or threading.Event()
        splitter = SentenceSplitter()
        said: list[str] = []
        segments: queue.Queue[Segment | None] = queue.Queue()
        first_audio = threading.Event()

        def playback():
            while True:
                seg = segments.get()
                if seg is None or cancel.is_set():
                    return
                for pcm in seg.chunks():
                    if cancel.is_set():
                        return
                    if not first_audio.is_set():
                        first_audio.set()
                        if on_first_audio:
                            on_first_audio()
                    self.player.play(pcm)
                    # не убегаем вперёд больше чем на ~0.5 с — иначе после stop() доигрывает хвост
                    while self.player.playing and len(self.player._buf) > OUT_RATE and not cancel.is_set():
                        time.sleep(0.02)

        player_thread = threading.Thread(target=playback, daemon=True, name="playback")
        player_thread.start()

        # Silero (и Edge) — каждое предложение отдельным сегментом: звучит, пока синтезируются следующие.
        # Gemini TTS считает запросы, а не символы, поэтому для него остаток ответа уходит крупными кусками.
        batch = 300 if self.engines[0].name == "gemini" else 0
        pending: list[str] = []
        started = 0
        for delta in deltas:
            if cancel.is_set():
                break
            for sentence in splitter.feed(delta):
                said.append(sentence)
                if started == 0 or not batch:
                    segments.put(self._start(sentence))
                    started += 1
                    continue
                pending.append(sentence)
                if sum(len(p) for p in pending) > batch:
                    segments.put(self._start(" ".join(pending)))
                    pending.clear()
        if not cancel.is_set():
            rest = splitter.flush()
            said += rest
            pending += rest
            if pending:
                segments.put(self._start(" ".join(pending)))
        segments.put(None)

        while player_thread.is_alive():
            player_thread.join(0.05)
            if cancel.is_set():
                break
        if cancel.is_set():
            self.player.stop()
        elif wait:
            self.player.wait(cancel)
        return " ".join(said)

    def stop(self) -> None:
        self.player.stop()
