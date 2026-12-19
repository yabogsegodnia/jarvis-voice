"""Разговор в холле: два микрофона, выбор комнаты, голос из телефона (jarvis/rooms.py)."""
import threading
import time
from types import SimpleNamespace

import numpy as np

from jarvis import hearing, rooms
from jarvis.daemon import VERIFY_AFTER, WAKE_PREROLL, Jarvis, Verify
from jarvis.hearing import BLOCK
from jarvis.rooms import ECHO_TAIL, HALL_FOR, LEAD_S, HallOut, Level, PhoneOut, Rooms


def blk(amp, seed=0):
    return (np.random.default_rng(seed).normal(0, amp, BLOCK)).clip(-32768, 32767).astype(np.int16)


QUIET, LOUD = 30, 3000  # ≈ −60 и −20 дБ


class Spot:
    def __init__(self):
        self.fed, self.resets = 0, 0

    def feed(self, b):
        self.fed += 1
        return "джарвис" if np.abs(b).max() > 1000 else None

    def reset(self):
        self.resets += 1


class Out:
    """HallOut для Rooms: on — голос сейчас в холле."""

    def __init__(self):
        self.on, self.loud = False, False

    def route(self, on):
        self.on = on

    def noisy(self):
        return self.loud

    def echo(self):
        return self.loud


class Typing:
    now = False

    def __call__(self):
        return self.now


def make(spot=None, out=None, typing=None, desk=None):
    return Rooms(hearing.Mic(), spot or Spot(), out or Out(), pc_spot=Spot(), typing=typing or Typing(), desk=desk)


def fill(r, pc_amp, hall_amp, n=40, tail=8):
    """n блоков фона в обеих комнатах, потом tail блоков «имени» с заданной громкостью."""
    for i in range(n + tail):
        loud = i >= n
        r.pc.q.put(blk(pc_amp if loud else QUIET, i))
        r.read(0)
        r.levels["hall"].add(blk(hall_amp if loud else QUIET, i))
    r.last_feed = time.monotonic()


def test_level_measures_name_over_background():
    lv = Level()
    for i in range(100):
        lv.add(blk(QUIET, i))
    for i in range(5):
        lv.add(blk(LOUD, i))
    assert 35 < lv.snr() < 45


def test_name_goes_to_the_louder_room():
    r = make()
    fill(r, pc_amp=LOUD, hall_amp=300)  # у компьютера: телефон слышит имя через дверь, тише
    assert r.pick() == "pc"
    r = make()
    fill(r, pc_amp=200, hall_amp=LOUD)  # в холле: компьютер еле слышит
    assert r.pick() == "pc"  # но телефон имени не разобрал — громко в холле было не от владельца
    r.heard_at = time.monotonic()
    assert r.pick() == "hall"
    r.typing.now = True  # кто-то печатает за компьютером — звали оттуда
    assert r.pick() == "pc"


def test_phone_slightly_louder_from_the_desk_is_not_the_hall():
    r = make()
    fill(r, pc_amp=1000, hall_amp=1800)  # 28.11: от стола телефон слышит имя на +2…+13 дБ громче компьютера
    r.heard_at = time.monotonic()
    assert r.pick() == "pc"


def test_desk_learns_its_edge_and_keeps_it(tmp_path):
    path = tmp_path / "rooms.json"
    r = make(desk=rooms.Desk(path))
    r.typing.now = True  # за столом печатают — каждое подтверждённое имя теперь замер «от стола»
    for _ in range(rooms.DESK_MIN):
        fill(r, pc_amp=1000, hall_amp=2000)  # перевес телефона ≈ +6 дБ
        r.heard_at = time.monotonic()
        assert r.pick() == "pc"
        r.named()
    fill(r, pc_amp=1000, hall_amp=9000)
    r.pick()  # STT имени не подтвердил: музыка, телевизор — не замер
    r.heard_at = -1e9
    r.pick()
    r.named()  # телефон имени не слышал — тоже не замер: порог нужен только для услышанных им имён
    edge = rooms.Desk(path).edge()  # после перезапуска тот же порог
    assert abs(edge - (6 + rooms.EDGE_DB)) < 1
    r.typing.now = False
    r.heard_at = time.monotonic()
    fill(r, pc_amp=1000, hall_amp=7000)  # +17 дБ: больше обычного от стола на 11 — владелец у телефона
    assert r.pick() == "hall"
    path.write_text("{")
    assert rooms.Desk(path).edge() == rooms.EDGE_START  # битый файл — учимся заново


def test_offline_phone_never_wins():
    r = make()
    fill(r, pc_amp=200, hall_amp=LOUD)
    r.last_feed = time.monotonic() - 10
    assert r.pick() == "pc"


def test_hall_spotter_wakes_and_ignores_own_voice():
    out = Out()
    r = make(out=out)
    r.feed(blk(QUIET))
    assert not r.woke["hall"].is_set()
    out.loud = True  # телефон говорит сам — имя в его голосе не считается
    r.feed(blk(LOUD))
    assert not r.woke["hall"].is_set() and r.spot.fed == 1
    out.loud = False
    r.feed(blk(LOUD))
    assert r.woke["hall"].is_set() and time.monotonic() - r.heard_at < 1


def test_hall_room_reads_phone_and_drains_pc():
    out = Out()
    r = make(out=out)
    r.feed(blk(QUIET, 1))
    r.use("hall")
    assert out.on
    for i in range(3):
        r.pc.q.put(blk(QUIET, i))
    h = blk(LOUD, 7)
    r.feed(h)
    assert np.array_equal(r.read(0.1), h)
    assert r.pc.q.empty() and len(r.levels["pc"].levels) == 3
    assert r.spot.fed == 1  # в холле имя слушает уже главный цикл, второй спотер не нужен
    out.loud = True
    r.feed(h)
    assert not r.read(0.1).any()  # голос Джарвиса из телефона — тишина, а не реплика владельца
    r.mute_echo = False  # владелец говорит команду, а телефон пискнул «имя принято»
    r.feed(h)
    assert np.array_equal(r.read(0.1), h)
    assert len(r.preroll(10)) == 4  # блок до переключения + три прочитанных
    assert r.pc_spot.fed == 3 and not r.woke["pc"].is_set()
    r.pc.q.put(blk(LOUD))  # владелец вернулся к компьютеру и зовёт оттуда
    r.feed(h)
    r.read(0.1)
    assert r.woke["pc"].is_set()


def test_owner_stays_in_hall_until_back_at_pc():
    """Позвал из холла — таймеры и ответы звучат там, пока не тронул компьютер."""
    out = Out()
    r = make(out=out)
    r.use("hall")
    r.tick(talking=False)
    assert r.room == "hall" and out.on
    r.typing.now = True
    r.tick(talking=False)
    assert r.room == "pc" and not out.on


def test_owner_leaves_quiet_hall():
    r = make()
    r.use("hall")
    r.hall_at -= HALL_FOR - 1
    r.tick(talking=True)  # разговор идёт — ждём дальше
    r.hall_at -= 2
    r.tick(talking=False)
    assert r.room == "hall"  # молчит меньше HALL_FOR
    r.hall_at -= HALL_FOR
    r.tick(talking=False)
    assert r.room == "pc"


def test_back_to_pc_resets_hall_spotter_in_its_thread():
    out = Out()
    r = make(out=out)
    r.use("hall")
    r.use("pc")
    assert not out.on and r.spot.resets == 0  # Kaldi трогает только поток hall
    r.feed(blk(QUIET))
    assert r.spot.resets == 1


def test_lost_phone_falls_back_to_pc():
    r = make()
    r.use("hall")
    r.last_feed = time.monotonic() - 10
    r.pc.q.put(blk(QUIET))
    assert r.read(0.1) is not None and r.room == "pc"


# ── голос из телефона ────────────────────────────────────────────────────────
class Player:
    def __init__(self, seconds):
        self.buf = bytearray(np.full(int(rooms.OUT_RATE * seconds), 1000, np.int16).tobytes())
        self.divert, self.level = False, 0.0
        self.lock = threading.Lock()

    def take(self, n):
        with self.lock:
            chunk = bytes(self.buf[:n])
            del self.buf[:n]
        return chunk


class Stdin:
    def __init__(self, broken=False):
        self.data, self.broken = bytearray(), broken

    def write(self, b):
        if self.broken:
            raise BrokenPipeError
        self.data += b

    def flush(self):
        pass


class Proc:
    def __init__(self, stdin, exit_after=None):
        self.stdin, self.killed = stdin, False
        self.dies = None if exit_after is None else time.monotonic() + exit_after

    def poll(self):
        return 1 if self.killed or (self.dies and time.monotonic() > self.dies) else None

    def kill(self):
        self.killed = True

    def wait(self):
        pass


def wait_for(cond, timeout=3.0):
    t = time.monotonic()
    while not cond() and time.monotonic() - t < timeout:
        time.sleep(0.01)
    return cond()


def test_phone_plays_in_real_time_and_marks_echo():
    player, stdin = Player(0.6), Stdin()
    total = len(player.buf)
    out = PhoneOut("ssh phone pacat", player, popen=lambda *a, **k: Proc(stdin))
    t0 = time.monotonic()
    out.open()
    assert player.divert
    assert wait_for(lambda: len(stdin.data) == total)
    assert time.monotonic() - t0 > 0.6 - LEAD_S - 0.05  # не залили всё разом в ssh: stop() оборвёт быстро
    assert out.echo() and out.sound_until > time.monotonic() + ECHO_TAIL * 0.5
    out.sound_until = 0.0
    out.close()
    assert not player.divert and not out.echo() and out.noisy()  # щелчок при засыпании динамика — не звонок, но и не эхо


def test_stream_open_click_does_not_mute_the_owner():
    """Открыли звук телефона на имя: щелчок глушит только детектор звонка, команда владельца слышна."""
    out = PhoneOut("x", Player(0), popen=lambda *a, **k: Proc(Stdin()))
    out.open()
    assert out.noisy() and not out.echo()
    out.close()


def test_speaker_stream_stays_open_and_takes_voice_only_when_routed(monkeypatch):
    """Колонка: поток держим всегда (иначе уснёт), голос Джарвиса идёт в него только по open()."""
    monkeypatch.setattr(rooms, "ALIVE_S", 0.05)
    player, stdin = Player(0.1), Stdin()
    out = PhoneOut("pacat", player, popen=lambda *a, **k: Proc(stdin), keep=True)
    assert not out.ready()
    out._spawn()
    assert wait_for(out.ready)
    time.sleep(0.15)
    assert bytes(stdin.data) == rooms.HUM and not player.divert  # только гул, голос пока на компьютере
    out.open()
    assert wait_for(lambda: len(stdin.data) == len(rooms.HUM) + int(rooms.OUT_RATE * 0.1) * 2)
    out.close()
    assert out.proc is not None and out.ready() and not player.divert


def test_quiet_speaker_gets_a_hum_that_is_not_echo(monkeypatch):
    """26.11: в открытом потоке тишины колонка всё равно выключилась через 16 мин — раз в KEEP_EVERY гул."""
    monkeypatch.setattr(rooms, "KEEP_EVERY", 0.1)
    stdin = Stdin()
    out = PhoneOut("pacat", Player(0), popen=lambda *a, **k: Proc(stdin), keep=True)
    out._spawn()
    assert wait_for(lambda: len(stdin.data) >= 2 * len(rooms.HUM))
    assert not out.echo() and not out.noisy()  # детектор двери и спотер холла гул не глушит
    out.proc = None


def test_speaker_switched_off_is_noticed_without_writing(monkeypatch):
    monkeypatch.setattr(rooms, "ALIVE_S", 0.05)
    player = Player(0)
    out = PhoneOut("pacat", player, popen=lambda *a, **k: Proc(Stdin(), exit_after=0.6), keep=True)  # 0.25 с уходит на первый гул
    out._spawn()
    assert wait_for(out.ready)
    out.open()
    assert wait_for(lambda: out.proc is None)  # колонку выключили — pacat вышел сам
    assert not out.ready() and not player.divert


def test_absent_speaker_is_never_ready():
    out = PhoneOut("pacat", Player(0), popen=lambda *a, **k: Proc(Stdin(), exit_after=0.0), keep=True)
    out._spawn()
    assert wait_for(lambda: out.proc is None) and not out.ready()


class FakeOut:
    def __init__(self, ready=True, keep=False):
        self.is_ready, self.keep, self.on, self.loud, self.log = ready, keep, False, False, []

    def ready(self):
        return self.is_ready

    def open(self):
        self.on = True
        self.log.append("open")

    def close(self):
        self.on = False
        self.log.append("close")

    def echo(self):
        return self.loud

    def noisy(self):
        return self.loud


def test_hall_prefers_speaker_and_falls_back_to_phone():
    speaker, phone = FakeOut(ready=False, keep=True), FakeOut()
    h = HallOut(speaker, phone)
    h.route(True)
    assert phone.on and not speaker.on  # колонка выключена — телефон
    speaker.is_ready, phone.loud = True, True
    h.route(True)
    assert phone.on and not speaker.on  # колонку включили посреди фразы — не рвём её
    phone.loud = False
    h.route(True)
    assert speaker.on and not phone.on
    speaker.on, speaker.is_ready = False, False  # колонка пропала посреди разговора
    h.route(True)
    assert phone.on
    h.route(False)
    assert not phone.on and h.cur is None
    phone.is_ready = False  # телефон оборвался недавно — говорит компьютер
    h.route(True)
    assert h.cur is None and phone.log == ["open", "close", "open", "close"]


def test_lost_phone_hands_sound_back_to_pc(monkeypatch):
    monkeypatch.setattr(rooms, "REOPEN_S", 0.0)
    player, pipes = Player(0.2), [Stdin(broken=True), Stdin()]
    out = PhoneOut("x", player, popen=lambda *a, **k: Proc(pipes.pop(0)))
    out.open()
    assert wait_for(lambda: not player.divert) and out.proc is None
    out.open()  # следующий разговор в холле снова пробует телефон
    assert player.divert and out.proc is not None
    out.close()


# ── демон ────────────────────────────────────────────────────────────────────
def jarvis(r):
    j = Jarvis.__new__(Jarvis)
    j.rooms = j.mic = r
    j.lock = threading.RLock()
    j.state, j.verify, j.followup_until = "idle", None, 0.0
    return j


def test_hall_wake_starts_check_and_stays_until_owner_is_back():
    out = Out()
    r = make(out=out)
    r.feed(blk(LOUD))
    j = jarvis(r)
    j._rooms_tick()
    assert r.room == "hall" and isinstance(j.verify, Verify) and len(j.verify.blocks) == 1 and j.verify.back == "pc"
    j._rooms_tick()
    assert r.room == "hall"  # идёт проверка имени — остаёмся
    j.verify, j.state = None, "capture"
    j._rooms_tick()
    assert not r.mute_echo  # владелец говорит — его не глушим
    j.state, j.followup_until = "idle", time.time() + 5
    j._rooms_tick()
    assert r.room == "hall" and r.mute_echo  # окно продолжения — ждём владельца в холле
    j.followup_until = 0.0
    j._rooms_tick()
    assert r.room == "hall" and out.on  # разговор кончился, а владелец ещё в холле: таймер прозвенит там
    r.typing.now = True
    j._rooms_tick()
    assert r.room == "pc" and not out.on


def test_hall_wake_after_pc_answer_is_heard():
    """Ответил у компьютера, окно продолжения открыто, а владелец уже в холле и зовёт оттуда."""
    r = make()
    r.feed(blk(LOUD))
    j = jarvis(r)
    j.followup_until = time.time() + 5
    j._rooms_tick()
    assert r.room == "hall" and j.verify is not None


def test_hall_wake_during_pc_conversation_is_ignored():
    r = make()
    r.feed(blk(LOUD))
    j = jarvis(r)
    j.state = "busy"
    j._rooms_tick()
    assert r.room == "pc" and j.verify is None and not r.woke["hall"].is_set()


def test_answer_in_hall_can_be_interrupted():
    """Пока Джарвис отвечает, микрофон холла открыт (перебить по имени или «стоп»), глушим только хвост в простое."""
    r = make()
    j = jarvis(r)
    j.state = "busy"
    j._rooms_tick()
    assert not r.mute_echo
    j.state = "idle"
    j._rooms_tick()
    assert r.mute_echo


def test_name_at_pc_during_hall_conversation_moves_back():
    r = make()
    r.use("hall")
    r.last_feed = time.monotonic()
    j = jarvis(r)
    j.followup_until = time.time() + 5  # окно продолжения разговора в холле
    r.woke["pc"].set()
    j._rooms_tick()
    assert r.room == "pc" and j.verify.back == "hall"


def test_check_uses_the_room_where_name_was_louder():
    r = make()
    fill(r, pc_amp=200, hall_amp=LOUD)
    for i in range(10):
        r.feed(blk(QUIET, 100 + i))  # звук холла в кольце (спотер молчит на тихом)
    r.heard_at = time.monotonic()  # телефон тоже разобрал имя
    j = jarvis(r)
    heard = []
    j.stt = lambda audio, skip=None: heard.append(audio) or ""
    j.speaking_text = ""
    j.s = SimpleNamespace(wake_words=["джарвис"], stop_words=["стоп"], barge_speech=False)
    j.spot_wake = SimpleNamespace(reset=lambda: None)
    j.verify = Verify("wake", 0.0, [blk(QUIET)])  # спот сработал у компьютера
    stay = []
    r.use = lambda room: (stay.append(room), setattr(r, "room", room))
    j._on_verify(blk(QUIET))
    assert stay == ["hall", "pc"]  # проверили в холле, имя не подтвердилось — обратно к компьютеру
    want = int((WAKE_PREROLL + VERIFY_AFTER) * hearing.RATE / BLOCK)
    assert len(heard[0]) == min(want, 10) * BLOCK  # проверяли звук холла, а не компьютера
