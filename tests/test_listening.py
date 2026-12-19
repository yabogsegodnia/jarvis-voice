"""Он не перебивает. Фразы — из настоящего лога 5 ноября."""
import os
import queue
import threading
import time
from types import SimpleNamespace

os.environ["JARVIS_DRY_RUN"] = "1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from jarvis import hearing  # noqa: E402
from jarvis.config import Settings  # noqa: E402
from jarvis.daemon import ANNOUNCE_MAX_WAIT, Announcement, Capture, Jarvis, Spec, Verify  # noqa: E402

BLOCK = np.zeros(hearing.BLOCK, dtype=np.int16)


@pytest.mark.parametrize("draft,pause", [
    ("Ты вот неправильно смотришь.", hearing.PAUSE_SHORT),            # 14:59:13: оборвал на этом месте
    ("А-а, из дома. Аа живу на Гатве, 56.", hearing.PAUSE_LONG),
    ("Можешь, пожалуйста, поискать какие-нибудь позиции, которые мне были бы интересны.", hearing.PAUSE_LONG),
    ("Посмотри, что там и", hearing.PAUSE_UNFINISHED),
    ("Я хотел, потому что", hearing.PAUSE_UNFINISHED),
    ("Это вот а-а", hearing.PAUSE_UNFINISHED),
    ("Я хотел спросить,", hearing.PAUSE_UNFINISHED),
    ("А-а-а, помнишь наш диалог про", hearing.PAUSE_UNFINISHED),     # 19.11 16:46: ответил посреди фразы
    ("Я хотел, чтобы ты со мной пообщался, что-то там о", hearing.PAUSE_UNFINISHED),
    ("Я купил беспроводную док-станцию, да?", hearing.PAUSE_SHORT),   # «да?» — привычка, а не вопрос
    ("Слушай, а что там?", 0.75),                                    # «там» в конце вопроса — не обрыв
    ("Ну, а можешь мне найти какой-нибудь такой?", hearing.PAUSE_UNFINISHED),  # 19.11 16:01:32: «?» по интонации
    ("Ну и что?", 0.75),
    ("А 24-е число— это какой день недели?", 0.75),
    ("Какая погода завтра", 0.75),
    ("Включи Градусов.", 0.75),
    ("", 0.75),
])
def test_how_long_to_wait(draft, pause):
    assert hearing.pause_needed(draft, 0.75) == pause


@pytest.mark.parametrize("heard,spoken", [
    ("Запомнил номер.", "Запомнил номер дома, пятьдесят шесть."),
    ("ки банка около 2 км.", "До офиса Данске Банка около двух километров, на самокате или автобусе."),
    ("На самокате или автобусе минут.", "На самокате или автобусе минут десять."),
    ("Е статья, но что именно со статьёй?", "ответить на вопросы и статья, но что именно со статьёй, в дневнике не написано."),
    ("Заданий нет, а на сегодня ещё", "На остальные дни недели заданий нет, а на сегодня ещё числится математика."),
    ("Английское, поэтому в чате Doda выйдет.", "раскладка там английская, поэтому в чате Доты выйдет латиница."),
])
def test_own_voice_is_not_the_owner(heard, spoken):
    assert not hearing.owner_speaking(heard, spoken)


@pytest.mark.parametrize("heard,spoken", [
    ("Е насть скрип, который ст.. Секунду.", "Секунду."),          # 14:59:16: он продолжал говорить поверх ответа
    ("Да нет, я про другое спрашивал", "Сейчас у вас открыты горячие клавиши."),
])
def test_owner_talking_over_him(heard, spoken):
    assert hearing.owner_speaking(heard, spoken)


def test_short_noise_is_not_speech():
    assert not hearing.owner_speaking("Пиздец.", "Сейчас у вас открыты горячие клавиши.")
    assert not hearing.owner_speaking("", "Сейчас.")


# ── демон ──────────────────────────────────────────────────────────────────────

class Vad:
    def __init__(self, level=0.0):
        self.level = level

    def __call__(self, block):
        return self.level

    def reset(self):
        pass


def daemon(heard="", vad=0.0):
    j = Jarvis.__new__(Jarvis)
    j.s = Settings()
    j.lock, j.tool_lock = threading.RLock(), threading.Lock()
    j.state, j.capture, j.verify, j.followup_until = "busy", None, None, 0.0
    j.paused_players, j.use_mic = [], False
    j.speaking_text, j.cancel, j.turn_thread = "", threading.Event(), None
    j.brain = SimpleNamespace(end_conversation=False, last_provider="claude:sonnet")
    j.spot_wake = SimpleNamespace(reset=lambda: None, feed=lambda b: None)
    j.spot_busy = SimpleNamespace(reset=lambda: None, feed=lambda b: None)
    j.vad = Vad(vad)
    j.stt = lambda audio, skip=None: heard
    j.voice = SimpleNamespace(player=SimpleNamespace(play=lambda *_: None), stop=lambda: None)
    j.sfx = {"wake": None, "stop": None}
    j.mic = SimpleNamespace(preroll=lambda s: [BLOCK], q=queue.Queue())
    j.turns, j.resumed = [], []
    j._resume_players = lambda: j.resumed.append(True)
    j._start_turn = lambda **kw: j.turns.append(kw)
    j.turn_capture, j.spoke_yet, j.continued = None, False, 0.0
    j.last_voice, j.announce_since = 0.0, 0.0
    j.announcements = queue.Queue()
    j.proactive = SimpleNamespace(quiet=lambda: False)
    return j


def waiting(j, draft, mode="listen", silence=0.0):
    spec = Spec(text=draft)
    spec.done.set()
    c = Capture(mode, blocks=[BLOCK], speech=True, voiced=1.0, spec=spec, silence=silence)
    j.state, j.capture = "capture", c
    return c


def test_short_statement_is_not_cut_at_three_quarters_of_a_second():
    j = daemon(heard="Ты вот неправильно смотришь.")
    waiting(j, "Ты вот неправильно смотришь.", silence=0.85)
    j._on_capture(BLOCK)
    assert j.capture is not None and not j.turns  # ещё слушает
    j.capture.silence = hearing.PAUSE_SHORT
    j._on_capture(BLOCK)
    assert j.capture is None and j.turns[0]["text"] == "Ты вот неправильно смотришь."


def test_question_ends_as_fast_as_before():
    j = daemon(heard="Какой день недели?")
    waiting(j, "Какой день недели?", silence=0.75)
    j._on_capture(BLOCK)
    assert j.turns and j.turns[0]["text"] == "Какой день недели?"


def test_name_in_the_draft_does_not_count():
    j = daemon(heard="Джарвис.")
    assert j._pause_for(waiting(j, "Джарвис.", mode="wake")) == 0.75
    assert j._pause_for(waiting(j, "Джарвис, ты вот неправильно смотришь.", mode="wake")) == hearing.PAUSE_SHORT


def test_draft_is_awaited_before_deciding():
    j = daemon()
    c = Capture("listen", blocks=[BLOCK], speech=True, voiced=1.0, spec=Spec(), silence=5.0)
    j.state, j.capture = "capture", c
    j._on_capture(BLOCK)
    assert j.capture is c


def test_owner_continues_while_the_answer_is_not_heard_yet():
    j = daemon(vad=0.9)
    c = Capture("listen", blocks=[BLOCK, BLOCK], speech=True, voiced=1.5, ended=time.time() - 1.0, window_end=7.0)
    j.turn_capture = c
    for _ in range(5):
        j._on_busy(BLOCK)
        if j.state == "capture":
            break
    assert j.cancel.is_set() and j.state == "capture"
    n = j.capture
    assert n.mode == "listen" and n.merges == 1 and len(n.blocks) == 3 and n.voiced == 1.5 and n.window_end == 7.0
    assert j.turn_capture is None


def test_a_cough_does_not_cancel_the_answer():
    j = daemon(vad=0.9)
    j.turn_capture = Capture("listen", blocks=[BLOCK], ended=time.time())
    j._on_busy(BLOCK)  # 90 мс
    j.vad.level = 0.0
    j._on_busy(BLOCK)
    j.vad.level = 0.9
    j._on_busy(BLOCK)
    assert not j.cancel.is_set() and j.state == "busy"


def test_once_he_speaks_plain_voice_activity_is_echo():
    j = daemon(vad=0.9)
    j.turn_capture = Capture("listen", blocks=[BLOCK], ended=time.time())
    j.spoke_yet = True
    for _ in range(20):
        j._on_busy(BLOCK)
    assert not j.cancel.is_set()


def test_endless_chatter_cannot_hold_the_answer_forever():
    j = daemon(vad=0.9)
    j.turn_capture = Capture("listen", blocks=[BLOCK], ended=time.time(), merges=2)
    for _ in range(20):
        j._on_busy(BLOCK)
    assert not j.cancel.is_set()


def verify(j, heard, clean=False):
    j.stt = lambda audio, skip=None: heard
    j.verify = Verify("barge", 0.0, [BLOCK], clean=clean)
    j._on_verify(BLOCK, [BLOCK])


def test_talking_over_him_stops_him_and_he_listens():
    j = daemon()
    j.s.barge_speech = True
    j.speaking_text = "Перепроверяю заново, по всем предметам и по дате сдачи."
    verify(j, "Да нет, там есть скрипт, который считает", clean=True)
    assert j.cancel.is_set() and j.state == "capture"
    assert j.capture.mode == "followup"  # имени не было: модель решит, ей ли это


def test_his_own_garbled_voice_does_not_stop_him():
    j = daemon()
    j.speaking_text = "Перепроверяю заново, по всем предметам и по дате сдачи."
    verify(j, "Перепроверяю заново пос")
    assert not j.cancel.is_set() and j.state == "busy"


def test_his_own_latin_names_do_not_stop_him():
    # 19.11 15:46: «Razer Basilisk» в тексте, «Разер, Басилиск» в микрофоне — четыре раза перебил сам себя
    j = daemon()
    j.speaking_text = "Мышь Razer Basilisk V3 питается от ноутбука по USB."
    verify(j, "Мышь Разер, Басилиск, витрине.")
    assert not j.cancel.is_set() and j.state == "busy"


def test_name_still_stops_him():
    j = daemon()
    j.speaking_text = "Мышь Razer Basilisk V3 питается от ноутбука по USB."
    verify(j, "Джарвис, подожди")
    assert j.cancel.is_set() and j.capture.mode == "wake"


def test_hotkey_stop_also_drops_the_recording():
    # Super+Escape во время записи эха: раньше запись шла дальше и он отвечал сам себе
    j = daemon()
    j.state, j.capture = "capture", Capture("followup", blocks=[BLOCK], speech=True)
    j.stop_speaking()
    assert j.state == "idle" and j.cancel.is_set()


def test_hotkey_stop_is_heard():
    # 19.11: Super+Escape молчал — непонятно, сработало ли
    j = daemon()
    played = []
    j.voice.player.play = played.append
    j._control("stop")
    assert played == [j.sfx["stop"]]


def test_announcement_waits_while_the_owner_is_talking():
    j = daemon()
    j.state = "idle"
    j.last_voice = time.time()
    j.announcements.put(Announcement("Готово. Вот итог."))
    j._idle_tasks()
    assert not j.turns and not j.announcements.empty()
    j.last_voice = time.time() - 3
    j._idle_tasks()
    assert j.turns and j.announcements.empty()


def test_announcement_does_not_wait_forever():
    j = daemon()
    j.state = "idle"
    j.last_voice = time.time()
    j.announce_since = time.time() - ANNOUNCE_MAX_WAIT - 1
    j.announcements.put(Announcement("Готово."))
    j._idle_tasks()
    assert j.turns


def test_alarm_does_not_wait():
    j = daemon()
    j.state = "idle"
    j.last_voice = time.time()
    j.announcements.put(Announcement("Время вышло.", "alarm"))
    j._idle_tasks()
    assert j.turns


def test_voice_is_tracked_only_while_something_waits():
    j = daemon(vad=0.9)
    j.state = "idle"
    j._on_idle(BLOCK)
    assert j.last_voice == 0.0  # без очереди VAD не гоняем: лишняя нагрузка
    j.announcements.put(Announcement("Готово."))
    j._on_idle(BLOCK)
    assert j.last_voice > 0


def test_stop_not_blocked_by_running_tool(monkeypatch, tmp_path):
    import socket

    from jarvis import daemon as dm
    sock = str(tmp_path / "j.sock")
    monkeypatch.setattr(dm, "SOCK", sock)
    monkeypatch.setattr(dm.tools, "call", lambda ctx, name, args, **kw: time.sleep(1) or "done")
    j = daemon()
    j.stop_speaking = lambda: None
    j.sfx = {"stop": None}
    threading.Thread(target=j._control_server, daemon=True).start()

    def ask(line):
        for _ in range(100):  # файл сокета появляется после bind, а принимать он начинает после listen
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(sock)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                s.close()
                time.sleep(0.02)
        s.sendall(line.encode())
        return s

    slow = ask("tool x {}")
    time.sleep(0.2)
    t0 = time.time()
    fast = ask("stop")
    assert fast.recv(100).decode().strip() == "ok"
    assert time.time() - t0 < 0.3
    assert slow.recv(100).decode().strip() == "done"


def test_followup_quiet_block_with_announcement_runs_vad_once():
    j = daemon(vad=0.0)
    j.state, j.followup_until = "idle", time.time() + 30
    j.announcements.put(Announcement("x"))
    j._idle_tasks = lambda: None
    calls = []
    j.vad = lambda b: calls.append(1) or 0.0
    j._on_idle(BLOCK)
    assert len(calls) == 1


def test_media_check_failure_is_logged(monkeypatch, caplog):
    from jarvis import daemon as dm
    monkeypatch.delenv("JARVIS_DRY_RUN")
    def boom():
        raise OSError("no playerctl")
    monkeypatch.setattr(dm.media, "playing_players", boom)
    with caplog.at_level("WARNING", logger="jarvis"):
        assert daemon()._media_playing() is False
    assert "плееры" in caplog.text
