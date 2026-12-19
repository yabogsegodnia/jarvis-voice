"""Где что звучит (решение владельца 16.12).

- На «Колонке» в холле — только Джарвис и музыка. Голос в холл ведёт rooms.HallOut мимо PipeWire компьютера, а поток
  голоса «Джарвис» всегда в выходе компьютера: до «Колонки» задержка, эхо с ней не вычесть. 16.12 в 15:29 голос ушёл
  туда за выбором на панели, и Джарвис пять раз за двадцать минут принял хвост своего ответа за реплику.
- Музыка (MUSIC) сама уходит на «Колонку», когда владельца нет за компьютером, и возвращается с первым движением
  мыши. Выбор «на колонку» (голос, клавиша, панель) держит её там, пока не выберут другой выход.
- Остальное на «Колонку» не попадает: выбрали её на панели — выход по умолчанию возвращается компьютеру.
- Наушники и динамики ноутбука — два профиля одной карты: провод можно не вынимать, переключает клавиша (toggle).
"""
from __future__ import annotations

import json
import logging
import re
import subprocess
import threading
import time
from typing import Callable

log = logging.getLogger("jarvis.outputs")

SPEAKER = "kolonka"         # пустой выход, его гонит на телефон systemd/phone-speaker.service
TUNNEL = "phone_tunnel"     # поток этой службы: есть — телефон на связи
VOICE = "Джарвис"           # поток голоса (voice.Player)
PLAYER = "Джарвис: музыка"  # поток музыки самого Джарвиса (media.play)
MUSIC = {PLAYER.lower(), "spotify", "spotube"}
PERIOD = 3.0       # с между проверками; новый поток и выбор на панели будят раньше
BT_PERIOD = 60.0   # с: столько верим ответу телефона, что колонка к нему подключена
ODD_WAIT = 1.5     # с: столько ждём, что WirePlumber сам вернёт выход по умолчанию
CARD_WAIT = 4.0    # с: выход нового профиля карты появляется за ~0.5 с
BT_ASK = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "phone", "termux-audio-info"]


def pactl(*args: str) -> str:
    return subprocess.run(["pactl", *args], capture_output=True, text=True, timeout=5).stdout


def chosen() -> str:
    """Выход, который выбрал владелец. Выход по умолчанию бывает и не его: пропал выбранный — WirePlumber сам ставит
    что-то взамен, и при смене профиля карты это как раз «Колонка» (16.12)."""
    out = subprocess.run(["pw-metadata", "0", "default.configured.audio.sink"], capture_output=True, text=True, timeout=5).stdout
    m = re.search(r'"name":\s*"([^"]+)"', out)
    return m[1] if m else ""


def listed(what: str) -> list[dict]:
    return json.loads(pactl("-f", "json", "list", what) or "[]")


def app(stream: dict) -> str:
    return stream.get("properties", {}).get("application.name") or ""


def is_music(stream: dict) -> bool:
    return app(stream).lower() in MUSIC


def live(sink: dict) -> bool:
    """Выход компьютера, в который что-то воткнуто (у «Колонки» и заглушек портов нет)."""
    return sink["name"] != SPEAKER and any(p.get("availability") != "not available" for p in sink.get("ports") or ())


def bluetooth_on() -> bool:
    """Колонка подключена к телефону. Телефон не ответил — считаем, что нет: иначе музыка пищала бы из него самого."""
    try:
        out = subprocess.run(BT_ASK, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return bool(re.search(r'A2DP_IS_ON"?\s*:\s*"?true', out))


class Router:
    """away() — владельца нет за компьютером. voice_ok — голос звучит в выходе по умолчанию: только его эхоподавление
    и вычитает (monitor.mode)."""

    def __init__(self, away: Callable[[], bool] = lambda: False, speaker_on: Callable[[], bool] = bluetooth_on):
        self.away = away
        self.speaker_on = speaker_on
        self.home = ""        # выход компьютера, который выбрал владелец
        self.pinned = False   # владелец сам отправил музыку на колонку
        self.music_out = False  # музыка сейчас на колонке
        self.voice_ok = False
        self.lock = threading.RLock()  # клавиша, голос и проверка не двигают потоки одновременно
        self._wake = threading.Event()
        self._bt = (-1e9, False)       # (когда спрашивали, ответ)
        self._bt_due = False           # ответ устарел, а музыке пора на колонку
        self._odd_since = 0.0          # с каких пор по умолчанию «Колонка», которую никто не выбирал
        self._hushed: list[str] = []   # плееры, вставшие на паузу из-за смены профиля карты

    # ── сама по себе ─────────────────────────────────────────────────────────
    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name="outputs").start()
        threading.Thread(target=self._subscribe, daemon=True, name="outputs-events").start()

    def _loop(self) -> None:
        while True:
            try:
                self.voice_ok = self.check()
                if self._bt_due and self._ask_speaker():  # вне замка: телефон отвечает до 10 с, клавиша столько не ждёт
                    continue
            except (OSError, subprocess.SubprocessError, ValueError, KeyError) as e:  # звуковой сервер перезапускается
                log.warning("не понял, что где звучит: %s", e)
                self.voice_ok = False
            self._wake.wait(PERIOD)
            self._wake.clear()

    def _subscribe(self) -> None:
        while True:
            try:
                with subprocess.Popen(["pactl", "subscribe"], stdout=subprocess.PIPE, text=True) as p:
                    for line in p.stdout:
                        if "'new' on sink-input" in line or "on server" in line:
                            self._wake.set()
            except OSError as e:
                log.warning("pactl subscribe: %s", e)
            time.sleep(PERIOD)

    def check(self) -> bool:
        with self.lock:
            default = pactl("get-default-sink").strip()
            sinks = listed("sinks")
            if not default or default.startswith("@"):  # «@DEFAULT_SINK@» — выход как раз меняется
                return False
            choice = chosen()
            if choice == SPEAKER:
                # самый первый раз — прошлый выбор, до правила «музыка на колонке, только когда меня нет»
                self.pinned = self.pinned or bool(self.home)
            elif choice and self.home and choice != self.home:
                self.pinned = False  # выбрали другой выход
            if choice and choice != SPEAKER:
                self.home = choice
            if SPEAKER not in (choice, default):
                self._odd_since = 0.0
            else:
                if choice != SPEAKER:  # «Колонку» подставил WirePlumber: обычно на миг, пока карта меняет профиль
                    self._odd_since = self._odd_since or time.monotonic()
                    if time.monotonic() - self._odd_since < ODD_WAIT:
                        return False
                pc = self._computer(sinks)
                if not pc:  # компьютеру играть некуда: лучше с задержкой, чем молча
                    return False
                log.info("🔈 выход по умолчанию: «Колонка» → %s%s", pc, ", музыка остаётся на ней" if self.pinned else "")
                pactl("set-default-sink", pc)
                self.home = default = pc
            names = {s["index"]: s["name"] for s in sinks}
            streams = listed("sink-inputs")
            self.music_out = self._music_away(default, streams)
            music_to = SPEAKER if self.music_out else default
            for s in streams:
                at = names.get(s["sink"])
                if is_music(s):
                    want = music_to
                elif app(s) == VOICE or at == SPEAKER:
                    want = default
                else:
                    continue  # программу на другой выход компьютера владелец поставил сам
                if at and at != want:  # at нет — выход как раз меняется, WirePlumber ещё не решил
                    log.info("🔈 %s: %s → %s", app(s), at, want)
                    pactl("move-sink-input", str(s["index"]), want)
            return True

    def _computer(self, sinks: list[dict]) -> str:
        names = [s["name"] for s in sinks if live(s)]
        # монитор в счёт, только если звук там уже был: у него может не быть динамиков
        return next((n for n in names if n == self.home), "") or next((n for n in names if "HDMI" not in n), "")

    def _music_away(self, default: str, streams: list[dict]) -> bool:
        if not any(is_music(s) for s in streams):
            return False
        if not self.pinned and (default.startswith("bluez_") or not self.away()):
            return False  # в Bluetooth-наушниках музыка ходит по дому вместе с владельцем
        return self.reachable()

    def reachable(self) -> bool:
        """Колонка сейчас заиграет: туннель до телефона есть, и она к нему подключена (по последнему ответу телефона)."""
        self._bt_due = time.monotonic() - self._bt[0] > BT_PERIOD
        return self._bt[1] and any(o.get("properties", {}).get("node.name") == TUNNEL for o in listed("source-outputs"))

    def _ask_speaker(self) -> bool:
        """Спросить телефон. True — ответ не тот, что был."""
        on, was = self.speaker_on(), self._bt[1]
        self._bt, self._bt_due = (time.monotonic(), on), False
        if on != was:
            log.info("🔈 колонка у телефона: %s", "подключена" if on else "не подключена")
        return on != was

    # ── по просьбе владельца ─────────────────────────────────────────────────
    def pin(self, on: bool) -> bool:
        """Музыку на колонку (или обратно). False — колонка не отвечает, ничего не тронуто."""
        if on:
            self._ask_speaker()
        with self.lock:
            if on and not self.reachable():
                return False
            was, self.pinned = self.pinned, on
            try:
                self.check()
            except (OSError, subprocess.SubprocessError, ValueError):  # звуковой сервер не ответил: выбора не было
                self.pinned = was
                raise
            return True

    def use(self, name: str, music: bool = True) -> None:
        """Выход компьютера name: по умолчанию и для всего, что звучит. music=False — музыка с колонки не уходит."""
        with self.lock:
            self.home = name
            if music:
                self.pinned = False
            pactl("set-default-sink", name)
            names = {s["index"]: s["name"] for s in listed("sinks")}
            for s in listed("sink-inputs"):
                # явный перенос WirePlumber помнит и после перезапуска: без него поток остался бы на прежнем выходе
                if names.get(s["sink"]) != name and not (self.pinned and is_music(s)):
                    pactl("move-sink-input", str(s["index"]), name)
            self._unhush()

    def _unhush(self) -> None:
        from . import media  # media сам импортирует отсюда PLAYER
        names, self._hushed = self._hushed, []
        media.resume_players(names)

    def jack(self, port: str) -> str:
        """Профиль карты с выходом port («Headphones» или «Speaker»). Возвращает имя выхода; пусто — такого нет.
        Дальше нужен use(): он переносит звук и снимает плееры с паузы."""
        from . import media  # media сам импортирует отсюда PLAYER
        with self.lock:  # пока выход меняется, по умолчанию секунду стоит что попало — check() этого не видит
            for card in listed("cards"):
                have = card["active_profile"]
                parts = lambda name: set(re.findall(r"\w+", name.partition("(")[2]))
                want = parts(have) - {"Headphones", "Speaker"} | {port}
                profile = next((p for p in card["profiles"] if parts(p) == want), None)
                if not profile:
                    continue
                if profile != have:
                    self._hushed = media.playing_players()  # Spotify встаёт на паузу, когда его выход исчезает
                    pactl("set-card-profile", card["name"], profile)
                until = time.monotonic() + CARD_WAIT
                while time.monotonic() < until:
                    for s in listed("sinks"):
                        if f"__{port}__" in s["name"]:
                            return s["name"]
                    time.sleep(0.1)
                self._unhush()  # выход не появился, use() не будет
            return ""

    def plugged(self) -> bool:
        """В гнездо ноутбука воткнуты наушники."""
        return any(name.endswith("Headphones") and p.get("availability") != "not available"
                   for card in listed("cards") for name, p in card["ports"].items())

    def headphones(self, bluetooth: bool = True) -> str:
        """Выход с наушниками: Bluetooth, гнездо ноутбука, гнездо монитора. Пусто — наушников нигде не видно."""
        ready = [s["name"] for s in listed("sinks") if live(s)]
        bt = next((n for n in ready if n.startswith("bluez_")), "") if bluetooth else ""
        return bt or (self.jack("Headphones") if self.plugged() else next((n for n in ready if "HDMI" in n), ""))

    def toggle(self) -> str:
        """Клавиша «наушники ↔ динамики». Возвращает, что написать на экране."""
        with self.lock:
            if "__Speaker__" in pactl("get-default-sink"):
                name, text = self.headphones(), "Наушники"
                if not name:
                    return "Наушников не видно: ни в гнезде, ни в мониторе, ни по Bluetooth"
                if "HDMI" in name:
                    text = "Наушники в мониторе"
                elif name.startswith("bluez_"):
                    text = "Bluetooth-наушники"
            else:
                name, text = self.jack("Speaker"), "Динамики ноутбука"
                if not name:
                    return "Динамики ноутбука не нашлись"
            self.use(name, music=False)
            return text

    def toggle_speaker(self) -> str:
        """Клавиша «музыка на колонку и обратно»."""
        if self.pinned:
            self.pin(False)
            return "Музыка — на компьютере"
        return "Музыка — на колонке" if self.pin(True) else "Колонка не отвечает: выключена или не подключена к телефону"


router = Router()  # daemon даёт ему away и запускает; в `jarvis chat` работает только по просьбе
