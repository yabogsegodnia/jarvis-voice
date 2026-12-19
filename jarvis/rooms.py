"""Две комнаты: компьютер и холл (телефон у колонки). Имя услышал холл — разговор идёт там.

Rooms подменяет hearing.Mic в демоне: read()/preroll()/q отдают звук комнаты, где владелец. Блоки холла приносит
поток hall.Hall (feed), там же их слушает свой спотер имени. Имя слышно в обеих комнатах; сравниваем, насколько оно
громче своего фона (pick). Микрофон телефона чувствительнее: от стола он слышит имя на +2 дБ громче компьютера
(медиана 28.11), поэтому холл побеждает, только если перевес больше обычного «от стола» на EDGE_DB. Обычный перевес
от стола (Desk) Джарвис учит сам: подтверждённое имя, которое слышал и телефон, пока за компьютером печатают, —
замер от стола. Позвал из холла — Джарвис слушает и говорит там (ответы, таймеры, объявления), пока владелец не
тронет клавиатуру или мышь, не позовёт от компьютера или HALL_FOR не скажет в холле ни слова.

Голос в холле (HallOut): Bluetooth-колонка компьютера, иначе телефон — его звук Android сам отдаёт колонке,
если она подключена к телефону (с 28.11 так). Оба потока открыты всё время, и раз в KEEP_EVERY в них идёт неслышный
гул: от тишины, даже в открытом потоке, колонка через ~16 минут выключается сама (замер 26.11), а открытый поток
телефона не теряет начало фразы на запуске Bluetooth и не щёлкает динамиком.
"""
from __future__ import annotations

import collections
import json
import logging
import queue
import shlex
import subprocess
import threading
import time

import numpy as np

from .hearing import BLOCK, RATE
from .voice import OUT_RATE

log = logging.getLogger("jarvis.rooms")

RING_S = 2.5         # с звука холла для пре-ролла — как у hearing.Mic
FLOOR_SPAN = 330     # блоков (30 с) истории уровня: фон каждой комнаты
NAME_S = 1.7         # с: в этом хвосте ищем пик громкости имени (пре-ролл спота + дослушивание)
OFFLINE_S = 1.5      # с без блоков из холла — телефон отвалился
CHUNK_S = 0.02       # с звука за одну запись в динамик
IDLE_POLL = 0.1      # с: так часто смотрим, жив ли поток колонки, пока голос идёт не в неё
LEAD_S = 0.25        # с звука в пути впереди воспроизведения: запас на задержки Wi-Fi, stop() обрывает за столько же
ECHO_TAIL = 1.0      # с после звука микрофон телефона ещё слышит Джарвиса: до колонки и обратно 0.4–0.55 с, с заминкой Wi-Fi до 1.07
CLICK_S = (2.0, 4.0)  # с: щелчок динамика телефона при открытии потока и при засыпании (suspend через 3 с)
REOPEN_S = 5.0       # с между попытками заново открыть звук телефона после обрыва
KEEP_RETRY = 10.0    # с между поисками колонки: включили — примерно через столько Джарвис заговорит из неё
ALIVE_S = 6.0        # с: прожил дольше — на связи. pacat к выключенной колонке выходит за ~30 мс, ssh к
                     # пропавшему телефону — через ConnectTimeout=5 из hall_out_cmd
HEARD_S = 3.0        # с: холл побеждает, только если его спотер сам слышал имя столько назад
HALL_FOR = 600.0     # с без разговора в холле — владелец ушёл оттуда: будильник не должен звенеть в пустом холле
TYPING_S = 3.0       # с: клавиатуру или мышь трогали не раньше — владелец за компьютером (idle.IdleWatch inputs)
KEEP_EVERY = 60.0    # с между гулами в колонку, пока она молчит
EDGE_DB = 6.0        # дБ сверх обычного перевеса телефона от стола. 16.12, 27 имён от стола: медиана −1.8, 95 % ≤ +2.9,
                     # максимум +3.8; настоящий зов из холла +8 — при прежних 9 дБ (порог +7) он прошёл на волоске
EDGE_START = 11.0    # дБ: порог холла, пока замеров от стола меньше DESK_MIN (28.11: медиана +2, 95 % ≤ +9)
DESK_MIN = 10        # замеров от стола, чтобы верить своей медиане
DESK_KEEP = 100      # последних замеров от стола: телефон переставили — после ~50 имён от стола медиана новая
# Гул: полсекунды 20 Гц на −30 дБ с плавным краем — маленький динамик такого не воспроизводит, щелчка нет.
_t = np.arange(int(OUT_RATE * 0.5)) / OUT_RATE
HUM = (10 ** (-30 / 20) * 32767 * np.hanning(_t.size) * np.sin(2 * np.pi * 20 * _t)).astype(np.int16).tobytes()


def db(block: np.ndarray) -> float:
    x = block.astype(np.float32) / 32768
    return float(20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-9))


class Level:
    """Громкость блоков за 30 с: насколько последний кусок громче фона своей комнаты."""

    def __init__(self):
        self.levels: collections.deque[float] = collections.deque(maxlen=FLOOR_SPAN)

    def add(self, block: np.ndarray) -> None:
        self.levels.append(db(block))

    def snr(self, seconds: float = NAME_S) -> float:
        lv = list(self.levels)
        if not lv:
            return 0.0
        return max(lv[-max(1, int(seconds * RATE / BLOCK)):]) - float(np.percentile(lv, 20))


class Desk:
    """На сколько дБ телефон слышит имя громче компьютера, когда владелец за столом. Хранится в path между запусками."""

    def __init__(self, path=None):
        self.path = path
        self.diffs: collections.deque[float] = collections.deque(maxlen=DESK_KEEP)
        if path and path.exists():
            try:
                self.diffs.extend(float(d) for d in json.loads(path.read_text())["desk"])
            except (ValueError, KeyError, TypeError) as e:
                log.warning("🏠 %s не читается (%s) — учу порог заново", path, e)

    def add(self, diff: float) -> None:
        self.diffs.append(round(diff, 1))
        if self.path:
            tmp = self.path.with_suffix(".tmp")
            try:
                tmp.write_text(json.dumps({"desk": list(self.diffs)}))
                tmp.replace(self.path)
            except OSError as e:  # порог в памяти работает и так, слух из-за файла не падает
                log.warning("🏠 %s не записать: %s", self.path, e)

    def edge(self) -> float:
        """Холл побеждает при перевесе больше этого."""
        if len(self.diffs) < DESK_MIN:
            return EDGE_START
        return float(np.median(self.diffs)) + EDGE_DB


class PhoneOut:
    """Голос Джарвиса в холле: cmd читает 48 кГц моно s16le со stdin (ssh + pacat на телефон или pacat в колонку).

    Пишем в темпе воспроизведения, впереди не больше LEAD_S: иначе stop() не оборвёт то, что уже ушло в канал.
    keep: процесс живёт всё время (start), гул HUM не даёт колонке уснуть, а open/close только
    направляют в него голос. Без keep процесс открывает open и закрывает close. name — для журнала."""

    switch = threading.Lock()  # player.divert общий у колонки и телефона: обрыв одного не должен снять его у другого

    def __init__(self, cmd: str, player, popen=subprocess.Popen, keep: bool = False, name: str = "колонка"):
        self.cmd = shlex.split(cmd)
        self.player = player
        self.popen = popen
        self.keep = keep
        self.name = name
        self.proc = None
        self.on = False         # голос Джарвиса идёт сюда (player.divert)
        self.alive = False      # keep: процесс прожил ALIVE_S — колонка на связи
        self.failed_at = -1e9   # monotonic последнего обрыва: телефон открываем не чаще REOPEN_S
        self.sound_until = 0.0  # monotonic: до этих пор микрофон телефона слышит голос Джарвиса
        self.click_until = 0.0  # … и щелчки динамика телефона

    def start(self) -> None:
        """keep: держим поток в колонку; пропала — ищем раз в KEEP_RETRY."""
        threading.Thread(target=self._keep, daemon=True, name="speaker").start()

    def _keep(self) -> None:
        while True:
            if self.proc is None:
                self._spawn()
            time.sleep(KEEP_RETRY)

    def ready(self) -> bool:
        """Сюда можно говорить: колонка на связи, телефон не обрывался последние REOPEN_S."""
        if self.keep:
            return self.alive
        return self.proc is not None or time.monotonic() - self.failed_at >= REOPEN_S

    def _spawn(self) -> bool:
        try:
            p = self.popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            log.warning("холл: звук не открыть: %s", e)
            self.failed_at = time.monotonic()
            return False
        self.proc = p
        threading.Thread(target=self._pump, args=(p,), daemon=True, name="hall-out").start()
        return True

    def open(self) -> None:
        if self.on:
            return
        if self.proc is None:
            if self.keep or not self.ready() or not self._spawn():
                return
            self.click_until = time.monotonic() + CLICK_S[0]
        with self.switch:
            self.on = True
            self.player.divert = True

    def close(self) -> None:
        with self.switch:
            if self.on:
                self.on = False
                self.player.divert = False
        if self.keep:
            return
        p, self.proc = self.proc, None
        if p:
            self.click_until = time.monotonic() + CLICK_S[1]
            p.kill()
            p.wait()

    def echo(self) -> bool:
        return time.monotonic() < self.sound_until

    def noisy(self) -> bool:
        return time.monotonic() < max(self.sound_until, self.click_until)

    def _pump(self, p) -> None:
        n = int(OUT_RATE * CHUNK_S) * 2
        end = 0.0  # monotonic: когда доиграет всё, что уже записано
        born = time.monotonic()
        while self.proc is p:
            if p.poll() is not None:  # вышел сам: колонку выключили, телефон пропал
                self._lost(p)
                return
            if self.keep and not self.alive and time.monotonic() - born >= ALIVE_S:
                self.alive = True
                log.info("🔊 %s: на связи", self.name)
            chunk = self.player.take(n) if self.on else b""
            hum = not chunk and self.keep and time.monotonic() - end > KEEP_EVERY
            if hum:
                chunk = HUM
            if not chunk:
                if self.on:
                    self.player.level = 0.0
                time.sleep(CHUNK_S if self.on else IDLE_POLL)
                continue
            try:
                p.stdin.write(chunk)
                p.stdin.flush()
            except (BrokenPipeError, OSError):
                self._lost(p)
                return
            now = time.monotonic()
            end = max(end, now) + len(chunk) / 2 / OUT_RATE
            if not hum:  # гул не слышен и не голос: ни эха, ни уровня для барж-ина
                self.sound_until = end + ECHO_TAIL
                self.player.level = float(np.abs(np.frombuffer(chunk, np.int16)).mean()) / 8000
            time.sleep(max(0.0, end - LEAD_S - now))

    def _lost(self, p) -> None:
        """Процесс кончился не от close(): остаток доиграет компьютер, дальше — заново (open или _keep)."""
        if self.proc is not p:
            return
        if not self.keep:
            log.warning("телефон: звук оборвался, играю на компьютере")
        elif self.alive:
            log.info("🔊 %s: связь пропала", self.name)
        self.failed_at = time.monotonic()
        self.proc, self.alive = None, False
        with self.switch:
            if self.on:
                self.on = False
                self.player.divert = False
        p.kill()
        p.wait()


class HallOut:
    """Куда звучит холл: колонка, если на связи, иначе телефон. route() зовут на каждом шаге главного цикла."""

    def __init__(self, *outs: PhoneOut | None):
        self.outs = [o for o in outs if o]
        self.cur: PhoneOut | None = None

    def route(self, on: bool) -> None:
        best = next((o for o in self.outs if o.ready()), None) if on else None
        if best is self.cur and (best is None or best.on):
            return
        if on and self.cur and self.cur.on and self.cur.echo():
            return  # колонку включили посреди фразы телефона — перейдём после неё
        if self.cur:
            self.cur.close()
        self.cur = best
        if best:
            best.open()

    def echo(self) -> bool:
        return any(o.echo() for o in self.outs)

    def noisy(self) -> bool:
        return any(o.noisy() for o in self.outs)


class Rooms:
    """Микрофон демона из двух комнат. Интерфейс hearing.Mic: start/read/preroll/q."""

    def __init__(self, pc, spot=None, out: HallOut | None = None, pc_spot=None, typing=lambda: False, desk=None):
        self.pc = pc
        self.spot = spot        # hearing.Spotter для холла; кормится в потоке hall, пока слушаем компьютер
        self.pc_spot = pc_spot  # … и для компьютера, пока владелец в холле (кормит главный цикл)
        self.out = out
        self.typing = typing    # клавиатуру или мышь трогали последние TYPING_S
        self.desk = desk or Desk()  # перевес телефона, когда владелец за столом
        self.desk_diff = None       # перевес последнего pick() от стола; в Desk — после named()
        self.room = "pc"
        self.hall_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=400)
        self.hall_ring: collections.deque[np.ndarray] = collections.deque(maxlen=int(RING_S * RATE / BLOCK))
        self.levels = {"pc": Level(), "hall": Level()}
        self.woke = {"hall": threading.Event(), "pc": threading.Event()}  # имя в другой комнате; разбирает демон
        self.heard_at = -1e9  # monotonic: спотер холла слышал имя
        self.hall_at = -1e9   # monotonic: последний разговор в холле
        self.last_feed = -1e9
        self.mute_echo = True  # демон ставит только в простое: хвост ответа — не реплика, а перебить ответ можно
        self._reset_spot = False

    # ── поток hall ───────────────────────────────────────────────────────────
    def feed(self, block: np.ndarray) -> None:
        """Блок BLOCK сэмплов int16 с телефона."""
        self.last_feed = time.monotonic()
        self.levels["hall"].add(block)
        if self.room == "hall":
            try:
                self.hall_q.put_nowait(block)
            except queue.Full:  # демон отстал — старое не нужно
                try:
                    self.hall_q.get_nowait()
                except queue.Empty:
                    pass
                self.hall_q.put_nowait(block)
            return
        self.hall_ring.append(block)
        if self.spot is None:
            return
        if self._reset_spot:  # Kaldi не потокобезопасен: сбрасываем там же, где кормим
            self._reset_spot = False
            self.spot.reset()
        if not self.echo() and self.spot.feed(block):
            self.heard_at = time.monotonic()
            self.woke["hall"].set()

    def echo(self) -> bool:
        """В холле сейчас говорит Джарвис — микрофон телефона слышит его, а не владельца."""
        return self.out is not None and self.out.echo()

    def noisy(self) -> bool:
        """Голос Джарвиса или щелчок динамика телефона — детектору звонка (hall.Hall) не верить."""
        return self.out is not None and self.out.noisy()

    # ── главный цикл демона ──────────────────────────────────────────────────
    def online(self) -> bool:
        return time.monotonic() - self.last_feed < OFFLINE_S

    @property
    def q(self) -> queue.Queue:
        return self.hall_q if self.room == "hall" else self.pc.q

    def start(self) -> None:
        self.pc.start()

    def tick(self, talking: bool) -> None:
        """До read(): владелец ушёл из холла — снова компьютер; голос холла — в колонку или телефон."""
        if self.room == "hall":
            now = time.monotonic()
            if talking:
                self.hall_at = now
            why = "сел за компьютер" if self.typing() else \
                f"{HALL_FOR / 60:.0f} мин молчит в холле" if now - self.hall_at > HALL_FOR else ""
            if why:
                log.info("🏠 владелец %s", why)
                self.use("pc")
        self._route()

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        if self.room == "hall" and not self.online():
            log.warning("🏠 холл: телефон пропал — слушаю компьютер")
            self.use("pc")
        if self.room == "pc":
            block = self.pc.read(timeout)
            if block is not None:
                self.levels["pc"].add(block)
            return block
        while (b := self.pc.read(0)) is not None:  # компьютер: уровень для pick() и имя, если владелец вернулся
            self.levels["pc"].add(b)
            if self.pc_spot and self.pc_spot.feed(b):
                self.woke["pc"].set()
        try:
            block = self.hall_q.get(timeout=timeout)
        except queue.Empty:
            return None
        if self.mute_echo and self.echo():  # это Джарвис из динамика в холле, а не владелец
            block = np.zeros_like(block)
        self.hall_ring.append(block)
        return block

    def preroll(self, seconds: float) -> list[np.ndarray]:
        if self.room == "pc":
            return self.pc.preroll(seconds)
        return list(self.hall_ring)[-max(1, int(seconds * RATE / BLOCK)):]

    def pick(self) -> str:
        """Имя прозвучало: у телефона владелец, если там оно громче своего фона заметно сильнее, чем бывает от стола."""
        self.desk_diff = None
        if not self.online():
            return "pc"
        pc, hall = self.levels["pc"].snr(), self.levels["hall"].snr()
        typing = self.typing()  # за компьютером работают — звал оттуда, что бы ни слышал телефон
        heard = self.room == "hall" or time.monotonic() - self.heard_at < HEARD_S  # громкий холл без имени — не повод
        edge = self.desk.edge()
        room = "hall" if heard and hall - pc > edge and not typing else "pc"
        if typing and heard:
            self.desk_diff = hall - pc
        log.info("🏠 имя: компьютер %+.0f дБ, холл %+.0f дБ над фоном (перевес холла %+.0f, нужно больше %+.0f)%s → %s",
                 pc, hall, hall - pc, edge,
                 " (за компьютером печатают)" if typing else "" if heard else " (телефон имени не слышал)", room)
        return room

    def named(self) -> None:
        """STT подтвердил имя после pick(): его перевес от стола — замер для Desk."""
        if self.desk_diff is not None:
            self.desk.add(self.desk_diff)
            self.desk_diff = None

    def use(self, room: str) -> None:
        if room == self.room:
            return
        log.info("🏠 комната: %s", "холл" if room == "hall" else "компьютер")
        for e in self.woke.values():  # имя, услышанное до смены, уже разобрано
            e.clear()
        if room == "hall":
            with self.hall_q.mutex:
                self.hall_q.queue.clear()
            if self.pc_spot:
                self.pc_spot.reset()
            self.room = "hall"
            self.hall_at = time.monotonic()
        else:
            self.room = "pc"
            self._reset_spot = True
        self._route()

    def _route(self) -> None:
        if self.out:
            self.out.route(self.room == "hall")
