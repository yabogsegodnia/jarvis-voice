"""Слух: микрофон → спот «Джарвис» (Vosk, грамматика) → конец фразы (Silero VAD) → текст (GigaAM v3).

Vosk с узкой грамматикой дешёво слушает постоянно (~2–4% одного ядра) и только ищет имя.
Сама фраза распознаётся GigaAM: ~0.3 с на CPU, с пунктуацией. Имя в её тексте проверяется
ещё раз нечётко: так отсекаются ложные срабатывания спота на похожие слова.
"""
from __future__ import annotations

import collections
import difflib
import json
import logging
import queue
import os
import re
import threading
import time

import numpy as np

from .config import MODELS

log = logging.getLogger("jarvis.hearing")

RATE = 16000
BLOCK = 1440  # 90 мс: кратно кадру VAD (480)


class Mic:
    """Поток блоков int16 из микрофона + кольцевой буфер последних секунд (пре-ролл)."""

    def __init__(self, device=None, preroll_s: float = 2.5):
        self.device = device
        self.q: queue.Queue[np.ndarray] = queue.Queue(maxsize=400)
        self.ring: collections.deque[np.ndarray] = collections.deque(maxlen=int(preroll_s * RATE / BLOCK))
        self.on_block = lambda b: None  # каждый блок — хлопкам (claps.py), из аудио-колбэка: не ждать
        self._stream = None
        self.status_events = 0  # флаги переполнения/опустошения от PortAudio
        self.drops = 0          # блоки, выброшенные из полной очереди
        self._reported = time.monotonic()

    def _on_audio(self, indata, frames, t, status) -> None:
        # без логирования: в аудио-колбэке оно само может вызвать переполнение; счётчики сообщает read()
        if status:
            self.status_events += 1
        block = indata[:, 0].copy()
        self.on_block(block)
        try:
            self.q.put_nowait(block)
        except queue.Full:  # обработчик отстал — старое не нужно
            self.drops += 1
            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
            self.q.put_nowait(block)

    def _report_losses(self) -> None:
        now = time.monotonic()
        if now - self._reported < 60 or not (self.status_events or self.drops):
            return
        log.warning("mic: потери звука за %.0f с — флагов PortAudio %d, выброшено блоков %d",
                    now - self._reported, self.status_events, self.drops)
        self.status_events = self.drops = 0
        self._reported = now

    def start(self) -> None:
        import sounddevice as sd

        self._stream = sd.InputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=BLOCK,
                                      device=self.device, callback=self._on_audio)
        self._stream.start()

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        self._report_losses()
        try:
            block = self.q.get(timeout=timeout)
        except queue.Empty:
            return None
        self.ring.append(block)
        return block

    def preroll(self, seconds: float) -> list[np.ndarray]:
        n = max(1, int(seconds * RATE / BLOCK))
        return list(self.ring)[-n:]

    def stop(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()


class Spotter:
    """Ищет заданные слова в потоке (Vosk с грамматикой). feed() → найденное слово или None."""

    _model = None
    _lock = threading.Lock()

    @staticmethod
    def _load():
        import vosk

        vosk.SetLogLevel(-1)
        with Spotter._lock:
            if Spotter._model is None:
                Spotter._model = vosk.Model(str(MODELS / "vosk-model-small-ru-0.22"))

    @staticmethod
    def preload() -> None:
        """Грузит модель Vosk (~1.5 с) в фоне, пока стартуют остальные части."""
        threading.Thread(target=Spotter._load, daemon=True, name="vosk-load").start()

    def __init__(self, words: list[str], min_conf: float = 0.45):
        import vosk

        self._load()
        self.words = set(words)
        self.min_conf = min_conf
        grammar = json.dumps(sorted(self.words) + ["[unk]"], ensure_ascii=False)
        self.rec = vosk.KaldiRecognizer(Spotter._model, RATE, grammar)
        self.rec.SetWords(True)

    def feed(self, block: np.ndarray) -> str | None:
        if self.rec.AcceptWaveform(block.tobytes()):
            res = json.loads(self.rec.Result())
            for w in res.get("result", []):
                if w["word"] in self.words and w.get("conf", 1.0) >= self.min_conf:
                    return w["word"]
            return None
        partial = json.loads(self.rec.PartialResult()).get("partial", "")
        for w in partial.split():
            if w in self.words:
                self.rec.Reset()  # партиал без уверенности, но так быстрее на ~0.3 с; GigaAM перепроверит
                return w
        return None

    def reset(self) -> None:
        self.rec.Reset()


def _oww_vad_module():
    """openwakeword/vad.py без пакетного __init__: тот тянет sklearn (+3 с к запуску)."""
    import importlib.util
    import sys

    if "oww_vad" not in sys.modules:
        root = importlib.util.find_spec("openwakeword").submodule_search_locations[0]
        spec = importlib.util.spec_from_file_location("oww_vad", os.path.join(root, "vad.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules["oww_vad"] = mod
    return sys.modules["oww_vad"]


class Vad:
    """Вероятность речи для блока (Silero VAD из openwakeword)."""

    def __init__(self):
        self.v = _oww_vad_module().VAD()

    def __call__(self, block: np.ndarray) -> float:
        return float(self.v.predict(block, frame_size=480))

    def reset(self) -> None:
        self.v.reset_states()


class Stt:
    _model = None
    _lock = threading.Lock()

    def __init__(self, background: bool = False):
        if background:  # ~6 с загрузки — параллельно со стартом микрофона; первый вызов подождёт на замке
            threading.Thread(target=self._load, daemon=True, name="stt-load").start()
        else:
            self._load()

    @staticmethod
    def _load() -> None:
        with Stt._lock:
            if Stt._model is None:
                import onnx_asr
                import onnxruntime as ort

                # Без пула ORT: он не отдаёт память системе. После 90 с записи держал +1 ГБ до перезапуска,
                # без пула память возвращается сразу, скорость та же (замер 2026-11-06).
                opts = ort.SessionOptions()
                opts.enable_cpu_mem_arena = False
                # int8: 0.45 ГБ вместо 1.4, не медленнее. Ошибок в словах столько же (5.0%), при шуме 3 дБ 10.9% против 9.2%
                # (замер 2026-12-12, 30 команд). Вернуть полную модель: убрать quantization.
                Stt._model = onnx_asr.load_model("gigaam-v3-e2e-ctc", quantization="int8", sess_options=opts)

    def __call__(self, audio: np.ndarray, skip=None) -> str:
        """skip() проверяется уже под замком: устаревший черновик не занимает очередь."""
        if audio.size < RATE * 0.25:
            return ""
        wav = audio.astype(np.float32) / 32768.0
        texts = []
        with Stt._lock:
            for part in split_long(wav):
                if skip is not None and skip():
                    return ""
                if part.size >= RATE * 0.25:
                    texts.append(str(Stt._model.recognize(part, sample_rate=RATE)).strip())
        return " ".join(t for t in texts if t)


CHUNK_MAX_S = 25.0
CHUNK_MIN_S = 15.0


def split_long(audio: np.ndarray, max_s: float = CHUNK_MAX_S, min_s: float = CHUNK_MIN_S) -> list[np.ndarray]:
    """Длинная запись — кусками до max_s с разрезом в самом тихом месте между min_s и max_s от начала куска.

    Память внимания GigaAM растёт квадратично с длиной: 30 с — +0.1 ГБ, 90 с — +1 ГБ. Почти 4 минуты
    разговора в комнате (06.11 20:21) подняли Джарвиса до 9.6 ГБ, и распознавание всё равно упало.
    Кусками длина фразы не ограничена, а пик памяти постоянный."""
    n_max, n_min, win = int(max_s * RATE), int(min_s * RATE), RATE // 10
    parts, start = [], 0
    while audio.size - start > n_max:
        seg = audio[start + n_min:start + n_max].astype(np.float32)
        k = seg.size // win
        energy = np.square(seg[:k * win].reshape(k, win)).mean(axis=1)
        cut = start + n_min + int(np.argmin(energy)) * win + win // 2
        parts.append(audio[start:cut])
        start = cut
    parts.append(audio[start:])
    return parts


_WORD = re.compile(r"[а-яёa-z]+", re.I)
# Настоящие слова, похожие на имя. «Сервис» проходил как «Джервис»: «отвёз в сервис», «настройка сервиса» —
# в том числе из собственного ответа в колонках (05.11 11:02:11 Джарвис перебил и переспросил сам себя).
_NOT_NAME = ("сервис", "дарвин", "джерси")


def _similar(word: str, target: str) -> float:
    return difflib.SequenceMatcher(None, word, target).ratio()


def _sounds(word: str) -> str:
    """Близкие звуки — одной буквой: «Чарвиз» и «Джервис» на слух одно имя."""
    for a, b in (("дж", "ж"), ("ч", "ж"), ("з", "с"), ("ф", "в"), ("е", "а"), ("э", "а")):
        word = word.replace(a, b)
    return word


def is_name(word: str, wake_words: list[str]) -> bool:
    w = word.lower().replace("ё", "е")
    if len(w) < 5 or w.startswith(_NOT_NAME):
        return False
    heard = _sounds(w)
    # по звучанию порог выше: при 0.7 проходило частое «через»
    return any(_similar(w, t) >= 0.7 or _similar(heard, _sounds(t)) >= 0.75 for t in [*wake_words, "jarvis"])


def find_name(text: str, wake_words: list[str], search_words: int = 4) -> re.Match | None:
    """Слово-обращение среди первых search_words слов."""
    for m in list(_WORD.finditer(text))[:search_words]:
        if is_name(m.group(0), wake_words):
            return m
    return None


def _cyr(word: str) -> str:
    """Латиница ответа звучит по-русски, и распознавание пишет её кириллицей: «Razer» → «разер» (эхо 19.11 15:46)."""
    if not re.search("[a-z]", word):
        return word
    from .voice import _translit
    return _translit(word)


def in_echo(word: str, spoken: str) -> bool:
    """Это слово есть в том, что Джарвис сейчас говорит: микрофон слышит колонки."""
    w = _cyr(word.lower().replace("ё", "е"))
    return any(_similar(w, _cyr(s)) >= 0.75 for s in words(spoken))


def split_wake(text: str, wake_words: list[str], search_words: int = 4) -> tuple[bool, str]:
    """Есть ли обращение по имени в начале фразы; возвращает (найдено, фраза без имени).

    GigaAM пишет имя по-разному («Джарвис», «Джармис», «Jarvis»), поэтому сравнение нечёткое.
    """
    m = find_name(text, wake_words, search_words)
    if m is None:
        return False, text.strip()
    rest = re.sub(r"^[\s,.!?:;—-]+", "", text[m.end():])
    prefix = text[:m.start()].strip(" ,.!?")
    # 1–2 слова перед именем — часть команды («Включи, Джарвис, музыку»); больше — чужая речь
    # из пре-ролла записи. Обращения вроде «эй», «слушай» отбрасываем.
    if prefix.lower() in ("", "эй", "слушай", "окей", "ок", "привет", "hey") or len(prefix.split()) > 2:
        return True, rest.strip()
    return True, (prefix + " " + rest).strip()


_CALL_FILLER = re.compile(r"а+|э+м*|м+|ну|эй|слушай|hey")


def only_name(text: str, wake_words: list[str]) -> bool:
    """Фраза — один зов: имя, сколько угодно раз, и «а-а» вокруг. 11.12 «А-а. Джарвис. Джарвис.» ушло модели."""
    rest = [w for w in words(text) if not _CALL_FILLER.fullmatch(w)]
    return bool(rest) and not re.search(r"\d", text) and all(is_name(w, wake_words) for w in rest)


# Конец фразы. Один порог тишины либо обрывает думающего вслух, либо тормозит всех, поэтому смотрим на черновик распознавания.
PAUSE_SHORT = 1.5      # короткое утверждение: «Ты вот неправильно смотришь.» — мысль чаще всего продолжается (05.11 14:59)
PAUSE_LONG = 1.1       # длинное утверждение
PAUSE_UNFINISHED = 3.0 # оборвалось на «а-а», «и», «про»; 19.11 думал над «что-то там с» дольше 2.2 с
_HANGING = {"а", "э", "эм", "ээ", "аа", "мм", "м", "ну", "и", "но", "или", "что", "чтобы", "потому", "если", "когда", "как",
            "вот", "значит", "короче", "типа", "это", "то", "в", "на", "с", "у", "по", "для", "от", "до", "за", "не", "из", "к",
            "про", "о", "об", "при", "через", "без", "под", "над", "со", "мой", "моя", "мою", "мои", "наш", "нашу", "свой",
            "этот", "эту", "эти", "такой", "такая", "который", "которая", "чем", "где", "же", "там", "тоже", "ещё", "еще"}
_ASKS = {"что", "как", "где", "когда", "чем", "там", "это", "то", "же", "тоже", "ещё", "еще", "вот", "не"}  # «А что там?» — вопрос
_TAG = {"да", "ага", "угу", "понимаешь", "знаешь"}  # «…док-станцию, да?» — привычка владельца, а не вопрос
_COMMAND = {"включи", "выключи", "открой", "закрой", "поставь", "сделай", "найди", "покажи", "запомни", "забудь", "напомни",
            "переключи", "скажи", "посмотри", "проверь", "останови", "отключи", "подключи", "запусти", "перезапусти",
            "посчитай", "переведи", "убавь", "прибавь", "отправь", "напиши", "расскажи", "объясни", "поищи", "сколько", "какой",
            "какая", "какое", "какие", "где", "когда", "кто", "почему", "зачем"}


def pause_needed(draft: str, base: float) -> float:
    """Сколько тишины считать концом фразы, глядя на её черновик (без имени)."""
    text = draft.strip()
    ws = words(text)
    if not ws:
        return base  # только имя: слушание продолжится само, ничего не теряем
    if (ws[-1] in _HANGING and not (text.endswith("?") and ws[-1] in _ASKS)) or text.endswith((",", "-", "—", "…")):
        return PAUSE_UNFINISHED
    if text.endswith("?") and len(ws) >= 3 and ws[-1] in _TAG:
        return PAUSE_SHORT
    if text.endswith("?") or (len(ws) >= 2 and ws[0] in _COMMAND):
        return base
    return PAUSE_SHORT if len(ws) <= 6 else PAUSE_LONG


def echo_share(text: str, spoken: str) -> float:
    """Какая доля услышанных слов есть в том, что Джарвис сейчас говорит."""
    heard, said = [_cyr(w) for w in words(text) if len(w) >= 2], [_cyr(w) for w in words(spoken)]
    if not heard:
        return 1.0
    return sum(any(_similar(w, s) >= 0.7 for s in said) for w in heard) / len(heard)


def owner_speaking(text: str, spoken: str, min_words: int = 3) -> bool:
    """Поверх Джарвиса говорит человек: несколько слов, и почти ни одного из его собственной речи.
    min_words=2 — для микрофона без эха: там «Подожди, нет» уже не обрывок собственного ответа."""
    return len([w for w in words(text) if len(w) >= 2]) >= min_words and echo_share(text, spoken) <= 0.34


def drop_own_tail(text: str, spoken: str, min_words: int = 3) -> str:
    """Реплика без хвоста собственного ответа в начале: выход с задержкой доигрывает его уже в окне продолжения.
    «Он сам этому удивляется.» → пусто, «Н сверьтесь с текстом. Ну, а можешь подробнее?» → «Ну, а можешь подробнее?»"""
    heard, said = list(_WORD.finditer(text)), [_cyr(w) for w in words(spoken)]
    own = [_cyr(m.group(0).lower().replace("ё", "е")) for m in heard]
    for skip in (0, 1):  # перед хвостом бывает обрывок предыдущего слова
        for n in range(min(len(own) - skip, len(said)), min_words - 1, -1):
            if all(_similar(a, b) >= 0.7 for a, b in zip(own[skip:skip + n], said[-n:])):
                return text[heard[skip + n - 1].end():].lstrip(" .,!?…»")
    return text


def words(text: str) -> list[str]:
    return [w.lower().replace("ё", "е") for w in _WORD.findall(text)]


def is_stop(text: str, stop_words: list[str]) -> bool:
    words_ = words(text)
    return 0 < len(words_) <= 3 and any(w in stop_words for w in words_)
