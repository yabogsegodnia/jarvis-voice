"""Демон Джарвиса: один поток читает микрофон и ведёт состояние, ходы выполняются в отдельном потоке.

Состояния:
  idle      — ждём имя; в окне продолжения (followup) любая речь начинает запись без имени
  capture   — пишем фразу до паузы
  busy      — модель думает / Джарвис говорит; слушаем только имя и стоп-слова (перебивание)
"""
from __future__ import annotations

import logging
import os
import queue
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import claps, echo, fastpath, hall, hearing, media, notify, outputs, persona, rooms, sounds, tools
from .brain import Brain
from .config import SOCK, Settings
from .idle import IdleWatch
from .memory import Memory
from .proactive import Proactive
from .voice import Voice

log = logging.getLogger("jarvis")

THINK_CUE_AFTER = 1.3
LISTEN_TIMEOUT = 6.0      # с: сказали только имя — ждём команду
WAKE_PREROLL = 1.3        # с до срабатывания спота: в запись попадает само имя
VERIFY_AFTER = 0.35       # с после срабатывания спота: дослушать слово перед проверкой GigaAM
SPEC_AFTER = 0.3          # с тишины: распознаём фразу заранее, пока ждём её конца (речь дальше — черновик в мусор)
QUICK_END = 0.4           # с тишины: мгновенная команда («пауза», «громче») — не ждём полной паузы
CONTINUE_AFTER = 0.35     # с речи, пока ответа ещё не слышно: владелец договаривает, ответ отменяем
MAX_MERGES = 2            # столько раз можно договорить: разговор в игре не должен держать ответ вечно
ANNOUNCE_QUIET = 2.5      # с тишины перед объявлением: не начинать поверх говорящего владельца
ANNOUNCE_MAX_WAIT = 60.0  # с: дольше не ждём, иначе в болтливой игре итог задачи не прозвучит никогда
DOUBLE_STOP = 0.7         # с между двумя Super+Escape: второе нажатие снимает и все фоновые задачи
BARGE_VOICED = 0.35       # с речи в микрофоне без эха поверх ответа — проверяем, владелец ли перебивает
BARGE_COOLDOWN = 1.0      # с после проверки «не владелец»: остаток того же звука не проверяем заново
OWN_TAIL = 4.0            # с после ответа: запись, начатая раньше, может начинаться его хвостом («Колонка» отстаёт на 1.8 с)
ECHO_CHECK = 3.0          # с между проверками эхоподавления


def wants_reply(said: str) -> bool:
    """Ответ требует реплики владельца: Джарвис задал вопрос (последнее предложение кончается «?»)."""
    return said.replace(persona.SILENT, "").rstrip(" .…»\"'\n").endswith("?")


def keeps_listening(said: str, provider: str, paused: bool, playing: bool) -> bool:
    """Слушать ли следующую реплику без имени. После вопроса — всегда; после обычного ответа — тоже, это разговор.
    Кроме мгновенных команд («Следующий.») и музыки: заигравшая попала бы в запись, а поставленную на паузу
    ради ответа надо вернуть сразу."""
    if wants_reply(said):
        return True
    return provider != "fast" and not paused and not playing


@dataclass
class Spec:
    """Распознавание фразы заранее, в паузе после речи."""
    done: threading.Event = field(default_factory=threading.Event)
    text: str = ""
    seconds: float = 0.0
    stale: bool = False               # речь продолжилась — распознавать незачем


@dataclass
class Capture:
    mode: str                         # wake | listen | followup
    blocks: list[np.ndarray] = field(default_factory=list)
    started: float = field(default_factory=time.time)
    speech: bool = False
    silence: float = 0.0
    voiced: float = 0.0
    spec: Spec | None = None
    window_end: float = 0.0           # до каких пор было открыто окно продолжения (followup)
    merges: int = 0                   # сколько раз владелец договорил после конца фразы
    ended: float = 0.0


@dataclass
class Verify:
    """Быстрый спот (Vosk) мог ошибиться: дослушиваем чуть-чуть и проверяем точным распознаванием."""
    kind: str                         # wake | barge
    until: float
    blocks: list[np.ndarray]
    back: str | None = None           # комната (rooms.py), куда вернуться, если имя не подтвердилось
    clean: bool = False               # звук из микрофона без эха (echo.CleanMic): там слышна и простая речь


@dataclass
class Announcement:
    text: str
    sound: str | None = None
    urgent: bool = False
    listen: bool = False              # можно сразу ответить без имени


class Jarvis:
    rooms: rooms.Rooms | None = None  # микрофон и динамик холла; None — только компьютер
    # перебивание речью: эхоподавление PipeWire и второй поток микрофона, где собственного голоса почти нет
    echo: echo.EchoCancel | None = None
    clean: echo.CleanMic | None = None
    spoke_end = 0.0                   # когда договорил: сразу после этого в микрофоне ещё может звучать хвост ответа
    clean_ok = False                  # эхоподавление живо и вычитает именно голос Джарвиса
    barge_voiced = 0.0                # с речи поверх ответа в микрофоне без эха
    barge_quiet_until = 0.0
    last_stop = 0.0                   # time.monotonic() прошлого Super+Escape
    sound_on = False                  # в этом ходе инструмент запустил звук: дальше Джарвис молчит

    def __init__(self, settings: Settings, use_mic: bool = True):
        self.s = settings
        if use_mic:
            hearing.Spotter.preload()
        self.memory = Memory(settings.data_dir / "jarvis.db")
        self.voice = Voice(settings)
        self.proactive = Proactive(settings, self.memory, self.announce)
        self.brain = Brain(settings, self.memory, announce=self.announce, wake_scheduler=self.proactive.wake)
        self.proactive.activity = self.brain.activity
        self.stt = hearing.Stt(background=use_mic)
        self.use_mic = use_mic
        if use_mic:
            self.mic = hearing.Mic(settings.input_device)
        if use_mic and settings.clap_cmd and not tools.dry():
            hands = IdleWatch(claps.TYPING_S, inputs=True)
            clapping = claps.Claps(typing=lambda: hands.ok and not hands.idle,
                                   act=lambda: claps.run_command(settings.clap_cmd),
                                   say=lambda text: self.announce(text, urgent=True))
            clapping.start()
            self.mic.on_block = clapping.feed  # до Rooms: слушаем только микрофон компьютера
        if use_mic and settings.hall_cmd and not tools.dry():  # микрофон в холле (hall.py)
            if settings.hall_out_cmd or settings.hall_speaker_cmd:  # и разговор там же: имя слышит телефон (rooms.py)
                speaker = rooms.PhoneOut(settings.hall_speaker_cmd, self.voice.player, keep=True) \
                    if settings.hall_speaker_cmd else None
                if speaker:
                    speaker.start()
                phone = rooms.PhoneOut(settings.hall_out_cmd, self.voice.player, keep=True, name="телефон") \
                    if settings.hall_out_cmd else None  # колонка на Bluetooth телефона играет его звук
                if phone:
                    phone.start()
                typing = IdleWatch(rooms.TYPING_S, inputs=True)
                self.mic = self.rooms = rooms.Rooms(self.mic, hearing.Spotter(settings.wake_words),
                                                    rooms.HallOut(speaker, phone),
                                                    pc_spot=hearing.Spotter(settings.wake_words),
                                                    typing=lambda: typing.ok and not typing.idle,
                                                    desk=rooms.Desk(settings.data_dir / "rooms.json"))
            on_event = None
            if settings.doorbell:
                pres, scan = self.brain.presence, hall.ScanWatch()
                scan.start()
                on_event = lambda kind: hall.react(kind, pres.at_pc() if pres else None, self.announce,
                                                   self._keep_paused, scan.busy)
            hall.Hall(settings.hall_cmd, on_event,
                      on_block=self.rooms.feed if self.rooms else lambda b: None,
                      echo=self.rooms.noisy if self.rooms else lambda: False).start()
        if use_mic:
            self.vad = hearing.Vad()
            self.vad_clean = hearing.Vad()  # своё состояние: другой поток звука
            self.spot_wake = hearing.Spotter(settings.wake_words)
            self.spot_busy = hearing.Spotter(settings.wake_words + settings.stop_words)
        if use_mic and settings.barge_speech and not tools.dry():
            self.echo = echo.EchoCancel(settings.data_dir)
            if self.echo.start():
                self.clean = echo.CleanMic()
            else:
                self.echo = None
        self.state = "idle"
        self.capture: Capture | None = None
        self.verify: Verify | None = None
        self.followup_until = 0.0
        self.turn_capture: Capture | None = None  # фраза, на которую идёт ответ: можно договорить, пока его не слышно
        self.spoke_yet = False
        self.continued = 0.0
        self.last_voice = 0.0
        self.announce_since = 0.0
        self.cancel = threading.Event()
        self.turn_thread: threading.Thread | None = None
        self.speaking_text = ""
        self.paused_players: list[str] = []
        self.announcements: queue.Queue[Announcement] = queue.Queue()
        self.sfx = {name: getattr(sounds, name)(settings.sound_theme)
                    for name in ("wake", "think", "stop", "stop_all", "ready", "alarm")}
        self.lock = threading.RLock()
        self.tool_lock = threading.Lock()
        tools.on_sound = self._sound_started

    # ── внешние входы ───────────────────────────────────────────────────────
    def announce(self, text: str, sound: str | None = None, urgent: bool = False, listen: bool = False) -> None:
        """Проактивная реплика: прозвучит, когда Джарвис свободен (не перебивает разговор)."""
        if not urgent and self.proactive.quiet():
            log.info("тихие часы, не озвучиваю: %s", text)
            return
        self.announcements.put(Announcement(persona.drop_empty_address(text), sound, urgent, listen))

    def stop_speaking(self) -> None:
        with self.lock:
            self.cancel.set()
            self.voice.stop()
            self.followup_until = 0
            if self.verify and self.verify.kind == "barge":
                self.verify = None
            self.state = "idle"  # запись тоже: Super+Escape — «замолчи и не слушай»
        self._resume_players()

    def stop_all(self) -> None:
        """Super+Escape дважды: ещё и фоновые задачи Claude с их дополнениями и очередь объявлений (итоги, напоминания,
        которые ждут своей очереди). Музыку, таймеры и будущие напоминания не трогает."""
        dropped, alarms = 0, []
        while True:
            try:
                a = self.announcements.get_nowait()
            except queue.Empty:
                break
            if a.sound == "alarm":
                alarms.append(a)  # сработавший таймер или напоминание — не задача, его владелец ставил сам
            else:
                dropped += 1
        for a in alarms:
            self.announcements.put(a)

        def kill():  # процессы задачи гаснут до 5 с — звук отклика их не ждёт
            n = self.brain.cancel_tasks()
            log.info("⏹⏹ стоп всего: фоновых задач %d, объявлений в очереди %d", n, dropped)
            notify.desktop("Джарвис: всё остановлено", f"Остановлено фоновых задач: {n}." if n else "Фоновых задач не было.")

        threading.Thread(target=kill, daemon=True, name="stop-all").start()

    def _sound_started(self, tool: str, turn: threading.Event) -> None:
        """Инструмент запустил звук (трек, видео, «дальше»): остаток ответа не озвучиваем, чтобы не говорить поверх
        (просьба владельца 05.12). Новый трек — и приглушённое на время разговора не возвращаем, иначе заиграют оба.
        Вызов из прерванного хода (Super+Escape, перебили) ничего не трогает: идёт уже другой разговор."""
        with self.lock:
            if self.state != "busy" or turn is not self.cancel or turn.is_set():
                return
            self.sound_on = True
            if tool == "play_music":
                self.paused_players = []

    # ── плееры ─────────────────────────────────────────────────────────────
    def _away(self) -> bool:
        """Владельца нет за компьютером: музыке место на колонке. Ночью сама она туда не уходит, дома спят, но уже
        играющую там с наступлением ночи не уносим."""
        if self.rooms and self.rooms.room == "hall":
            return True
        pres = self.brain.presence
        return pres is not None and pres.at_pc() is False and (outputs.router.music_out or not self.proactive.quiet())

    def _duck(self) -> None:
        if tools.dry():  # сухой прогон не трогает настоящий плеер владельца
            return
        if not self.paused_players:
            try:
                self.paused_players = media.playing_players()
                media.pause_players(self.paused_players)
            except Exception as e:
                log.warning("не удалось приглушить плееры: %s", e)

    def _media_playing(self) -> bool:
        if tools.dry():
            return False
        try:
            return bool(media.playing_players())
        except Exception as e:
            log.warning("не удалось проверить плееры: %s", e)
            return False

    def _keep_paused(self) -> None:
        """Звонят в дверь: приглушённое на время разговора уже не возвращаем."""
        with self.lock:
            self.paused_players = []

    def _resume_players(self) -> None:
        names, self.paused_players = self.paused_players, []
        if names:
            try:
                media.resume_players(names)
            except Exception as e:
                log.warning("не удалось вернуть плееры: %s", e)

    # ── главный цикл ────────────────────────────────────────────────────────
    def run(self) -> None:
        threading.Thread(target=self._control_server, daemon=True, name="ctl").start()
        self.voice.warm_up()
        if not tools.dry():
            outputs.router.away = self._away
            outputs.router.start()
        self.mic.start()
        if self.clean:
            self.clean.start()
            threading.Thread(target=self._echo_watch, daemon=True, name="echo-watch").start()
        if self.brain.claude_brain is not None:
            self.brain.claude_brain.start()  # прогрев: к первой реплике сессия уже запущена
        self.proactive.start()
        log.info("слушаю — скажите «Джарвис»")
        threading.Timer(1.0, self.proactive.maybe_greet).start()
        while True:
            if self.rooms:
                self._rooms_tick()  # до чтения: блок придёт уже из нужной комнаты
            block = self.mic.read(timeout=0.5)
            clean = self.clean.drain() if self.clean else []
            if block is None:
                self._idle_tasks()
                continue
            with self.lock:
                state = self.state
            if self.verify:
                self._on_verify(block, clean)
            elif state == "idle":
                self._on_idle(block)
            elif state == "capture":
                self._on_capture(block)
            elif state == "busy":
                self._on_busy(block, clean)

    def _echo_watch(self) -> None:
        """Перебивать речью можно, только пока эхоподавление живо и вычитает голос Джарвиса. Упало — поднимаем снова."""
        restarted = 0.0
        while True:
            time.sleep(ECHO_CHECK)
            try:
                ok = self.echo.running() and self.clean.fresh()
                if not ok and time.monotonic() - restarted > 60:
                    restarted = time.monotonic()
                    self.clean_ok = False  # пока поднимается, имя и «стоп» слушает обычный микрофон
                    log.warning("эхоподавление не работает — перезапускаю")
                    self.clean.stop()
                    self.echo.stop()
                    if self.echo.start():
                        self.clean.start()
                ok = outputs.router.voice_ok and ok
            except Exception:
                log.exception("проверка эхоподавления упала")
                ok = False
            if ok != self.clean_ok:
                log.info("👂 перебивание речью %s", "включено" if ok else "выключено: эхо не вычитается")
            self.clean_ok = ok

    def _hear_clean(self) -> bool:
        """Слушать ответ через микрофон без эха: оно работает, и разговор идёт у компьютера, а не в холле."""
        return self.clean_ok and self.clean.fresh() and (self.rooms is None or self.rooms.room == "pc")

    def _idle_tasks(self) -> None:
        with self.lock:
            if self.state != "idle":
                return
            if self.followup_until and time.time() > self.followup_until:
                self.followup_until = 0
                self._resume_players()
            if self.announcements.empty():
                return
            a = self.announcements.queue[0]
            # звонок в дверь и таймер окна не ждут: 05.12 «Звонят в дверь» прозвучало через четыре минуты
            if not self.followup_until or a.sound == "alarm":
                now = time.time()
                self.announce_since = self.announce_since or now
                if a.sound != "alarm" and now - self.last_voice < ANNOUNCE_QUIET and now - self.announce_since < ANNOUNCE_MAX_WAIT:
                    return  # владелец говорит: итог задачи подождёт, таймер — нет
                self.announcements.get()
                self.announce_since = self.followup_until = 0.0
                self.turn_capture = None
                self._start_turn(announcement=a)

    def _rooms_tick(self) -> None:
        """Имя прозвучало в другой комнате — проверяем её звук; владелец ушёл из холла — снова компьютер."""
        r = self.rooms
        with self.lock:
            r.mute_echo = self.state == "idle"
            idle = self.state == "idle" and not self.verify  # окно продолжения не мешает: владелец перешёл
            talking = not idle or bool(self.followup_until)
        r.tick(talking)
        for room, woke in r.woke.items():
            if woke.is_set():
                woke.clear()
                if idle and r.room != room:
                    log.info("👂 %s: имя — проверяю", "холл" if room == "hall" else "компьютер")
                    back = r.room
                    r.use(room)
                    self.verify = Verify("wake", time.time() + VERIFY_AFTER, r.preroll(WAKE_PREROLL), back=back)
                    return

    def _on_idle(self, block: np.ndarray) -> None:
        p = None  # вероятность речи: Vad с состоянием, дважды на один блок не зовём
        if self.followup_until:
            if time.time() > self.followup_until:
                self._idle_tasks()
            else:
                p = self.vad(block)
                if p >= self.s.vad_threshold:
                    self.spot_wake.reset()
                    self._begin_capture("followup", preroll=0.4)
                    return
        if not self.announcements.empty() and (p if p is not None else self.vad(block)) >= self.s.vad_threshold:
            self.last_voice = time.time()
        word = self.spot_wake.feed(block)
        if word:
            log.info("👂 спот: %s — проверяю", word)
            self.verify = Verify("wake", time.time() + VERIFY_AFTER, self.mic.preroll(WAKE_PREROLL))
            return
        self._idle_tasks()

    def _on_verify(self, block: np.ndarray, clean: list[np.ndarray] = ()) -> None:
        v = self.verify
        if v.clean:
            v.blocks.extend(clean)
        else:
            v.blocks.append(block)
        if time.time() < v.until:
            return
        self.verify = None
        if v.kind == "wake" and self.rooms and (room := self.rooms.pick()) != self.rooms.room:
            v.back = v.back or self.rooms.room
            self.rooms.use(room)  # имя громче в другой комнате — там владелец, там и разговор
            v.blocks = self.rooms.preroll(WAKE_PREROLL + VERIFY_AFTER)
        t0 = time.time()
        text = self.stt(np.concatenate(v.blocks))
        if v.kind == "barge" and self.cancel.is_set():
            return  # пока распознавали, ответ уже остановили (Super+Escape): записывать нечего
        echo = self.speaking_text.lower() if v.kind == "barge" else ""
        name = hearing.find_name(text, self.s.wake_words, search_words=50)
        wake = name is not None and not hearing.in_echo(name.group(0), echo)
        words = set(hearing.words(text))
        stop = v.kind == "barge" and any(w in words and w not in echo for w in self.s.stop_words)
        # простая речь перебивает только в микрофоне без эха: в обычном 19.11 эхо колонок сочли владельцем
        owner = v.kind == "barge" and v.clean and self.s.barge_speech and not (wake or stop) \
            and hearing.owner_speaking(text, self.speaking_text, min_words=2)
        log.info("🔎 %s%s: «%s» → %s (%.2f с)", v.kind, " без эха" if v.clean else "", text,
                 "имя" if wake else "стоп" if stop else "речь" if owner else "нет", time.time() - t0)
        if v.kind == "wake":
            if wake:
                if self.rooms:
                    self.rooms.named()
                self.voice.player.play(self.sfx["wake"])
                threading.Thread(target=self._duck, daemon=True, name="duck").start()
                if getattr(self.brain, "claude_brain", None) is not None:
                    self.brain.claude_brain.prewarm()
                with self.lock:
                    self.state = "capture"
                    self.followup_until = 0
                    self.vad.reset()
                    self.capture = Capture("wake", blocks=v.blocks, speech=True)
            else:
                self.spot_wake.reset()
                if self.rooms and v.back:
                    self.rooms.use(v.back)  # имя не подтвердилось — слушаем там же, где до спота
            return
        if not (wake or stop or owner):
            self.spot_busy.reset()
            self.barge_voiced, self.barge_quiet_until = 0.0, time.time() + BARGE_COOLDOWN
            return
        log.info("✋ перебивание: %s", "имя" if wake else "стоп" if stop else "речь")
        self.cancel.set()
        self.voice.stop()
        if self.turn_thread:
            self.turn_thread.join(2.0)
        if wake or owner:
            self.voice.player.play(self.sfx["wake"])
            with self.lock:
                self.state = "capture"
                self.vad.reset()
                self.capture = Capture("wake", blocks=v.blocks, speech=True) if wake else \
                    Capture("followup", blocks=v.blocks, speech=True, voiced=1.0)  # модель сама решит, ей ли это
        else:
            self.voice.player.play(self.sfx["stop"])
            self._end_conversation()

    def _begin_capture(self, mode: str, preroll: float) -> None:
        with self.lock:
            window_end, self.followup_until = self.followup_until, 0
            self.state = "capture"
            self.vad.reset()
            self.capture = Capture(mode, blocks=self.mic.preroll(preroll), speech=(mode != "listen"),
                                   window_end=window_end)

    def _on_capture(self, block: np.ndarray) -> None:
        c = self.capture
        c.blocks.append(block)
        dt_ = len(block) / hearing.RATE
        if self.vad(block) >= self.s.vad_threshold:
            c.speech, c.silence = True, 0.0
            c.voiced += dt_
            if c.spec is not None:              # фраза продолжается — черновик устарел
                c.spec.stale = True
                c.spec = None
        else:
            c.silence += dt_
            if c.speech and c.spec is None and c.silence >= SPEC_AFTER:
                c.spec = self._speculate(list(c.blocks))
        if c.speech and c.spec and c.spec.done.is_set() and c.silence >= QUICK_END \
                and self._instant(c.mode, c.spec.text):
            self.capture = None
            self._finish_capture(c)
            return
        elapsed = time.time() - c.started
        if c.mode == "listen" and not c.speech and elapsed > LISTEN_TIMEOUT:
            log.info("команды не последовало")
            self._end_conversation()
            return
        if (c.speech and c.spec and c.spec.done.is_set() and c.silence >= self._pause_for(c)) \
                or (self.s.max_utterance > 0 and elapsed > self.s.max_utterance):
            self.capture = None
            self._finish_capture(c)

    def _pause_for(self, c: Capture) -> float:
        text = c.spec.text
        if hearing.only_name(text, self.s.wake_words):
            return self.s.end_silence  # позвал и ждёт сигнала
        if c.mode == "wake":
            text = hearing.split_wake(text, self.s.wake_words, search_words=8)[1]
        return hearing.pause_needed(text, self.s.end_silence)

    def _speculate(self, blocks: list[np.ndarray]) -> Spec:
        spec = Spec()

        def run():
            t0 = time.time()
            try:
                spec.text = self.stt(np.concatenate(blocks), skip=lambda: spec.stale)
            except Exception:
                log.exception("распознавание заранее упало")
            spec.seconds = time.time() - t0
            spec.done.set()

        threading.Thread(target=run, daemon=True, name="stt-spec").start()
        return spec

    def _instant(self, mode: str, text: str) -> bool:
        """Фраза — законченная мгновенная команда или стоп: дальше ждать тишину незачем."""
        if mode == "wake":
            found, text = hearing.split_wake(text, self.s.wake_words, search_words=8)
            if not found:
                return False
        text = text.strip()
        return len(text) >= 2 and (fastpath.is_instant(text) or hearing.is_stop(text, self.s.stop_words))

    def _finish_capture(self, c: Capture) -> None:
        t0 = c.ended = time.time()
        if c.spec is not None:
            # распознано заранее по той же речи (после неё была только тишина)
            c.spec.done.wait()
            text = c.spec.text
            log.info("📝 [%s] «%s» (%.2f с, заранее; ждали %.2f с; пауза %.2f с)", c.mode, text, c.spec.seconds,
                     time.time() - t0, c.silence)
        else:
            text = self.stt(np.concatenate(c.blocks))
            log.info("📝 [%s] «%s» (%.2f с)", c.mode, text, time.time() - t0)
        # на вопрос отвечают его же словами («Включить свет в спальне?» — «Включи свет в спальне»): такое не режем
        if c.started - self.spoke_end < OWN_TAIL and not wants_reply(self.speaking_text) and (rest := hearing.drop_own_tail(text, self.speaking_text)) != text:
            log.info("🔇 срезал хвост своего ответа: осталось «%s»", rest)
            text = rest
        call = hearing.only_name(text, self.s.wake_words)  # «Джарвис. Джарвис.» — зов, а не реплика
        if c.mode == "wake":
            # имя уже подтвердила проверка спота. В длинной фразе распознавание может его исказить: 20.11 13:07
            # «трогалервис» — и жалоба владельца пропала как «ложное срабатывание». Тогда берём фразу целиком.
            found, rest = hearing.split_wake(text, self.s.wake_words, search_words=8)
            if found:
                text = rest
            else:
                log.info("имя в полной фразе не расслышал — беру её целиком")
                # одно слово — само искажённое имя («арвес.», 04.12): ждём команду, а не спрашиваем модель о нём
                call = call or len(hearing.words(text)) <= 1 and not self._instant("listen", text)
            if call or len(text) < 2:
                # только имя: сигнал уже прозвучал — сразу слушаем команду, без «Да, сэр?».
                # Преролл ловит начало команды, сказанной, пока шло распознавание (имя — раньше паузы).
                self._begin_capture("listen", preroll=min(time.time() - t0 + 0.4, 1.0))
                return
        else:
            found, text = hearing.split_wake(text, self.s.wake_words)
            if call or (found and len(text) < 2):  # «Джарвис.» в окне продолжения — ждём команду, а не выходим
                self.voice.player.play(self.sfx["wake"])
                self._begin_capture("listen", preroll=min(time.time() - t0 + 0.4, 1.0))
                return
        if hearing.is_stop(text, self.s.stop_words):
            self._end_conversation()
            return
        if not text or (c.mode == "followup" and c.voiced < 0.3):
            self._back_to_window(c)  # пустая запись или короткий шум, а не реплика
            return
        self.turn_capture = c
        self._start_turn(text=text, by_name=found or c.mode != "followup", window_end=c.window_end)

    def _end_conversation(self) -> None:
        with self.lock:
            self.state = "idle"
            self.followup_until = 0
            self.spot_wake.reset()
        self._resume_players()

    def _back_to_window(self, c: Capture) -> None:
        """Записался шум: разговор не закрываем, остаток окна продолжения остаётся."""
        with self.lock:
            self.state = "idle"
            self.followup_until = c.window_end
            self.spot_wake.reset()
        if not c.window_end:
            self._resume_players()

    def _on_busy(self, block: np.ndarray, clean: list[np.ndarray] = ()) -> None:
        c = self.turn_capture
        if c is not None and not self.spoke_yet and c.merges < MAX_MERGES:
            # Ответа ещё не слышно, значит и эха нет: речь в микрофоне — это владелец, он договаривает
            if self.vad(block) >= self.s.vad_threshold:
                self.continued += len(block) / hearing.RATE
                if self.continued >= CONTINUE_AFTER:
                    self._continue_phrase(c)
                    return
            else:
                self.continued = 0.0
        use_clean = self._hear_clean()
        for b in (clean if use_clean else [block]):
            word = self.spot_busy.feed(b)
            if word:
                log.info("👂 спот во время ответа: %s — проверяю", word)
                self._verify_barge(use_clean)
                return
            if use_clean and self.spoke_yet and self._voice_over(b):
                log.info("👂 голос поверх ответа — проверяю")
                self._verify_barge(True)
                return

    def _voice_over(self, block: np.ndarray) -> bool:
        """В микрофоне без эха поверх ответа набралось BARGE_VOICED речи — пора проверить, владелец ли это."""
        dt_ = len(block) / hearing.RATE
        if self.vad_clean(block) >= self.s.vad_threshold:
            self.barge_voiced += dt_
        else:
            self.barge_voiced = max(0.0, self.barge_voiced - dt_ / 2)  # короткие провалы между слогами не обнуляют
        return self.barge_voiced >= BARGE_VOICED and time.time() >= self.barge_quiet_until

    def _verify_barge(self, clean: bool) -> None:
        src = self.clean if clean else self.mic
        self.barge_voiced = 0.0
        self.verify = Verify("barge", time.time() + VERIFY_AFTER, src.preroll(WAKE_PREROLL), clean=clean)

    def _continue_phrase(self, c: Capture) -> None:
        """Владелец договаривает: начатый ответ отменяем, новая запись идёт вместе с уже сказанным."""
        log.info("✋ фраза продолжается, ответ отменён")
        self.cancel.set()
        self.voice.stop()
        if self.turn_thread:
            self.turn_thread.join(2.0)
        self.turn_capture = None
        with self.lock:
            self.state = "capture"
            self.vad.reset()
            self.capture = Capture(c.mode, blocks=c.blocks + self.mic.preroll(min(time.time() - c.ended, 2.5)), speech=True,
                                   voiced=c.voiced, window_end=c.window_end, merges=c.merges + 1)

    # ── ход ─────────────────────────────────────────────────────────────────
    def _start_turn(self, text: str = "", announcement: Announcement | None = None,
                    by_name: bool = True, window_end: float = 0.0) -> None:
        with self.lock:
            self.state = "busy"
            self.cancel = threading.Event()
            self.speaking_text = ""
            self.spoke_yet, self.continued = False, 0.0
            self.sound_on, self.barge_voiced = False, 0.0
            if self.use_mic:
                self.spot_busy.reset()
                self.vad_clean.reset()
        self.turn_thread = threading.Thread(target=self._turn, args=(text, announcement, self.cancel, by_name, window_end),
                                            daemon=True, name="turn")
        self.turn_thread.start()

    def _turn(self, text: str, ann: Announcement | None, cancel: threading.Event,
              by_name: bool = True, window_end: float = 0.0) -> None:
        followup = True
        try:
            if ann:
                self._duck()  # итог задачи / напоминание не должны тонуть в музыке
                if ann.sound:
                    self.voice.player.play(self.sfx[ann.sound])
                self.speaking_text = ann.text
                self.spoke_yet = True  # объявление тоже можно перебить голосом
                log.info("📢 «%s»", ann.text[:140])
                self.voice.say(ann.text, cancel)
                self.memory.add_turn("assistant", ann.text)  # чтобы «ну что там с задачей?» имело контекст
                followup = False
            else:
                followup = self._answer(text, cancel, by_name)
        except Exception:
            log.exception("ход упал")
            try:
                self.voice.say(persona.ERR_BRAIN.format(a=self.s.address))
            except Exception:
                pass
        if cancel.is_set():
            return
        self.spoke_end = time.time()
        playing = followup and (self.sound_on or self._media_playing())  # подпроцесс: вне замка
        with self.lock:
            if self.state != "busy":
                return
            self._drain_mic()
            self.state = "idle"
            self.spot_wake.reset()
            if (ann and ann.listen) or (followup and not self.brain.end_conversation and keeps_listening(
                    self.speaking_text, self.brain.last_provider, bool(self.paused_players), playing)):
                self.followup_until = time.time() + self.s.followup_window
                log.info("👂 окно продолжения: %.0f с", self.s.followup_window)
            elif window_end and not followup and not self.brain.end_conversation:
                # промолчал: реплика была не ему. Разговор не закрыт, но и не продлён — болтовня в игре
                # не должна держать окно открытым бесконечно
                self.followup_until = window_end
            else:
                self.followup_until = 0
                self._resume_players()

    def _answer(self, text: str, cancel: threading.Event, by_name: bool = True) -> bool:
        """Ответ на реплику. Возвращает, нужно ли окно продолжения."""
        t0 = time.time()
        first = {"t": None}
        spoken: list[str] = []
        muted: list[str] = []

        def deltas():
            for d in self.brain.respond(text, cancel, by_name):
                if self.sound_on:  # заиграла музыка: ответ дочитываем молча, он остаётся в истории
                    muted.append(d)
                    continue
                spoken.append(d)
                self.speaking_text = "".join(spoken)
                yield d

        def on_first():
            first["t"] = time.time() - t0
            self.spoke_yet = True

        def think_cue():
            if first["t"] is None and not cancel.is_set():
                self.voice.player.play(self.sfx["think"])

        cue = threading.Timer(THINK_CUE_AFTER, think_cue)
        cue.start()
        try:
            said = self.voice.say_stream(deltas(), cancel, on_first_audio=on_first)
        finally:
            cue.cancel()
        log.info("⏱ %s: до первого звука %.2f с, всего %.2f с — «%s»", self.brain.last_provider,
                 first["t"] or -1, time.time() - t0, said[:140])
        if "".join(muted).strip():
            log.info("🔇 заиграл звук — молчу: «%s»", "".join(muted).strip()[:140])
        return bool(said.strip())

    def _drain_mic(self) -> None:
        """Выкинуть накопленное в очереди (эхо собственного голоса)."""
        if not self.use_mic:
            return
        time.sleep(0.25)
        while True:
            try:
                self.mic.q.get_nowait()
            except queue.Empty:
                break
        self.spot_wake.reset()

    # ── управление извне (горячие клавиши, CLI) ─────────────────────────────
    def _control_server(self) -> None:
        try:
            os.unlink(SOCK)
        except FileNotFoundError:
            pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(SOCK)
        os.chmod(SOCK, 0o600)
        srv.listen(4)
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=self._serve, args=(conn,), daemon=True, name="ctl-conn").start()  # tool на 20 с не держит stop

    def _serve(self, conn: socket.socket) -> None:
        with conn:
            try:
                line = conn.recv(65536).decode().strip()
                conn.sendall((self._control(line) + "\n").encode())
            except Exception as e:
                log.warning("ctl: %s", e)

    def _control(self, line: str) -> str:
        cmd, _, arg = line.partition(" ")
        if cmd == "stop":  # Super+Escape: замолчать сразу; второе нажатие подряд — ещё и снять все задачи
            with self.lock:  # нажатия приходят в разных потоках
                now = time.monotonic()
                double = now - self.last_stop < DOUBLE_STOP
                self.last_stop = 0.0 if double else now  # третье нажатие — снова одиночное
            log.info("⏹ стоп%s", " — второе нажатие" if double else "")
            self.stop_speaking()
            if double:
                self.stop_all()
            self.voice.player.play(self.sfx["stop_all" if double else "stop"])  # слышно, что сработало
            return "ok"
        if cmd == "listen":
            self.stop_speaking()
            self._duck()
            self.voice.player.play(self.sfx["wake"])
            self._begin_capture("listen", preroll=0)
            return "ok"
        if cmd == "say" and arg:
            self.announce(arg, urgent=True)
            return "ok"
        if cmd == "ask" and arg:
            with self.lock:
                if self.state == "busy":
                    return "busy"
            self.turn_capture = None
            self._start_turn(text=arg)
            return "ok"
        if cmd in ("tool", "tool-bg") and arg:  # инструменты для Claude (jarvis/mcp_server.py); tool-bg — фоновые задачи
            name, _, args = arg.partition(" ")
            t0 = time.time()
            with self.lock:
                turn = self.cancel if cmd == "tool" else None  # ход, в котором голос попросил инструмент
            with self.tool_lock:  # вызовы от Claude по-прежнему идут по одному
                out = tools.call(self.brain, name, args or "{}", turn=turn)
            log.info("🔧 claude→%s(%s) → %.2f с: %s", name, args[:120], time.time() - t0, out[:160].replace("\n", " | "))
            return out
        if cmd in ("output", "speaker"):  # клавиши: наушники ↔ динамики, музыка на колонку и обратно (outputs.py)
            try:
                text = outputs.router.toggle() if cmd == "output" else outputs.router.toggle_speaker()
            except (OSError, subprocess.SubprocessError, ValueError) as e:
                log.warning("🔈 клавиша: %s", e)
                text = "Звуковой сервер не ответил, нажмите ещё раз"
            log.info("🔈 клавиша: %s", text)
            notify.desktop("Звук", text, slot="jarvis-output")
            return text
        if cmd == "status":
            return f"state={self.state} provider={self.brain.last_provider} tts={self.voice.last_engine}"
        return "unknown command (stop|listen|output|speaker|say <text>|ask <text>|tool <name> <json>|status)"
