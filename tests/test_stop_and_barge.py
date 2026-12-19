"""Просьбы владельца 05.12: Super+Escape один раз — замолчать, дважды — снять все задачи; перебивать голосом;
не говорить поверх музыки, которую сам же включил."""
import json
import os
import queue
import subprocess
import threading
import time
from types import SimpleNamespace

os.environ["JARVIS_DRY_RUN"] = "1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from jarvis import brain, claude_agent, daemon as dm, echo, fastpath, hearing, persona, tools  # noqa: E402
from jarvis.config import Settings  # noqa: E402
from jarvis.daemon import Announcement, Jarvis, Verify  # noqa: E402

BLOCK = np.zeros(hearing.BLOCK, dtype=np.int16)
LOUD = np.full(hearing.BLOCK, 3000, dtype=np.int16)


class Vad:
    def __init__(self, level=0.0):
        self.level = level

    def __call__(self, block):
        return self.level if block is not BLOCK else 0.0

    def reset(self):
        pass


def daemon(heard=""):
    j = Jarvis.__new__(Jarvis)
    j.s = Settings()
    j.lock, j.tool_lock = threading.RLock(), threading.Lock()
    j.state, j.capture, j.verify, j.followup_until = "busy", None, None, 0.0
    j.paused_players, j.use_mic = [], False
    j.speaking_text, j.cancel, j.turn_thread = "", threading.Event(), None
    j.brain = SimpleNamespace(end_conversation=False, last_provider="claude:haiku", cancel_tasks=lambda: 0)
    j.spot_wake = SimpleNamespace(reset=lambda: None, feed=lambda b: None)
    j.spot_busy = SimpleNamespace(reset=lambda: None, feed=lambda b: None)
    j.vad, j.vad_clean = Vad(), Vad(0.9)
    j.stt = lambda audio, skip=None: heard
    j.played = []
    j.voice = SimpleNamespace(player=SimpleNamespace(play=j.played.append), stop=lambda: None)
    j.sfx = {"wake": "wake", "stop": "stop", "stop_all": "stop_all"}
    j.mic = SimpleNamespace(preroll=lambda s: [BLOCK], q=queue.Queue())
    j.clean = SimpleNamespace(preroll=lambda s: [LOUD], fresh=lambda: True)
    j.turns, j.resumed = [], []
    j._resume_players = lambda: j.resumed.append(True)
    j.turn_capture, j.spoke_yet, j.continued = None, True, 0.0
    j.announcements = queue.Queue()
    return j


# ── Super+Escape ────────────────────────────────────────────────────────────

def test_one_press_only_silences(monkeypatch):
    j = daemon()
    cancelled = []
    j.brain.cancel_tasks = lambda: cancelled.append(1) or 0
    j._control("stop")
    assert j.cancel.is_set() and j.state == "idle"
    assert j.played == ["stop"] and not cancelled  # фоновые задачи живут дальше


def test_double_press_stops_every_task(monkeypatch):
    shown = []
    monkeypatch.setattr(dm.notify, "desktop", lambda title, text: shown.append(text))
    j = daemon()
    j.brain.cancel_tasks = lambda: 2
    j.announcements.put(Announcement("Готово, итог задачи", "ready"))
    j.announcements.put(Announcement("Таймер: чай", "alarm"))
    j._control("stop")
    j._control("stop")
    assert j.played == ["stop", "stop_all"]
    # ждавшие своей очереди итоги не прозвучат, а сработавший таймер владелец ставил сам — он остаётся
    assert [a.text for a in j.announcements.queue] == ["Таймер: чай"]
    time.sleep(0.05)
    assert shown == ["Остановлено фоновых задач: 2."]
    j._control("stop")  # третье нажатие — снова одиночное
    assert j.played[-1] == "stop"


def test_slow_second_press_is_a_single_one(monkeypatch):
    j = daemon()
    j._control("stop")
    j.last_stop -= dm.DOUBLE_STOP + 0.1
    j._control("stop")
    assert j.played == ["stop", "stop"]


def test_cancel_kills_the_whole_task_group(tmp_path, real_exec):
    """Задача — claude с браузером и MCP: гасить надо всю группу процессов, а не только claude."""
    agent = claude_agent.ClaudeAgent(tmp_path / "s.json")
    child = tmp_path / "child.pid"
    cmd = ["sh", "-c", f"sleep 30 & echo $! > {child}; wait"]
    out = {}
    t = threading.Thread(target=lambda: out.update(r=agent._exec(cmd, 20, dict(os.environ))))
    t.start()
    for _ in range(100):
        if child.exists() and child.read_text().strip():
            break
        time.sleep(0.02)
    assert agent.cancel_all() == 1
    t.join(5)
    assert out["r"].returncode in claude_agent.KILLED
    pid = int(child.read_text())
    time.sleep(0.1)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)  # дочерний процесс задачи тоже остановлен
    assert agent.cancel_all() == 0


def test_stopped_task_reports_nothing():
    """05.12: «закончили задание» ушло дополнением, задача проработала ещё 4 минуты и отчиталась «Готово»."""
    started, said, turns = threading.Event(), [], []
    release = threading.Event()
    b = brain.Brain.__new__(brain.Brain)
    b.settings, b.tasks, b.task_lock, b.task_more, b.tasks_stopped = Settings(), {}, threading.Lock(), [], set()
    b.memory = SimpleNamespace(add_turn=lambda role, text: turns.append(text))
    b.announce = lambda text, sound=None: said.append(text)
    b.claude = SimpleNamespace(cancel_all=lambda: release.set() or 1)

    def run(task, *a):
        started.set()
        release.wait(2)
        return claude_agent.STOPPED

    b._delegate_run = run
    b.delegate("открой GeForce Now")
    started.wait(2)
    b.delegate("и запусти доту")
    assert b.cancel_tasks() == 1
    for _ in range(200):
        if not b.tasks:
            break
        time.sleep(0.01)
    assert not b.tasks and not b.task_more and not said
    assert any("остановил владелец" in t for t in turns)


def test_voice_can_stop_tasks(monkeypatch):
    monkeypatch.setattr(tools, "dry", lambda: False)
    ctx = SimpleNamespace(cancel_tasks=lambda: 1)
    assert "Остановлено фоновых задач: 1" in tools.call(ctx, "stop_tasks", "{}")
    assert "stop_tasks" in persona.CLAUDE_RULES and "stop_tasks" in persona.RULES


@pytest.mark.parametrize("text", ["You've hit your 5-hour limit · resets 6pm", "Claude AI usage limit reached|1764"])
def test_limit_is_not_read_out_as_the_result(tmp_path, monkeypatch, text):
    import json
    agent = claude_agent.ClaudeAgent(tmp_path / "s.json")
    monkeypatch.setattr(claude_agent.ClaudeAgent, "_exec", lambda self, cmd, timeout, env, *_: subprocess.CompletedProcess(
        cmd, 0, stdout=json.dumps({"result": text, "session_id": "s"}), stderr=""))
    assert agent.run("задача", True).startswith("Ошибка: у Claude кончился лимит")


# ── музыка: не говорить поверх ──────────────────────────────────────────────

def test_sound_tools_are_reported(monkeypatch):
    got, turn = [], threading.Event()
    monkeypatch.setattr(tools, "on_sound", lambda name, t: got.append((name, t)))
    tools.call(None, "play_music", '{"query": "Linkin Park Numb"}', turn=turn)
    tools.call(None, "media", '{"action": "next"}', turn=turn)
    tools.call(None, "media", '{"action": "pause"}', turn=turn)
    tools.call(None, "play_music", '{"query": "фоновая задача"}')  # без хода — вызов фоновой задачи
    assert got == [("play_music", turn), ("media", turn)]


@pytest.mark.parametrize("name,args,out", [
    ("play_music", '{"query": "x"}', "Ошибка: не удалось запустить воспроизведение."),
    ("media", '{"action": "next"}', "No players found"),  # playerctl отвечает без «Ошибка»
])
def test_failed_playback_is_not_sound(monkeypatch, name, args, out):
    got = []
    monkeypatch.setattr(tools, "on_sound", lambda *a: got.append(a))
    monkeypatch.setattr(tools, "_call", lambda ctx, n, a: out)
    tools.call(None, name, args, turn=threading.Event())
    assert not got  # о неудаче он скажет


def test_after_the_music_starts_he_says_nothing():
    """03.12 и 04.12: «Включаю… Не нашёл… Если нужна именно та песня…» — поверх заигравшего трека."""
    j = daemon()
    heard = []

    def respond(text, cancel, by_name):
        yield "Включаю. "
        j._sound_started("play_music", j.cancel)
        yield "Играет «Numb» в YouTube Music, "
        yield "в фоне."

    j.brain.respond = respond
    j.voice.say_stream = lambda deltas, cancel, on_first_audio=None: "".join(heard.extend(deltas) or heard)
    j.paused_players = ["spotify"]
    j._answer("включи Numb", threading.Event())
    assert "".join(heard) == "Включаю. "
    assert j.paused_players == []  # Spotify не вернётся поверх нового трека


def test_next_track_keeps_the_paused_player():
    j = daemon()
    j.paused_players = ["spotify"]
    j._sound_started("media", j.cancel)
    assert j.sound_on and j.paused_players == ["spotify"]  # «дальше» — тот же плеер, вернуть его надо


def test_sound_outside_a_turn_is_ignored():
    j = daemon()
    j.state = "idle"
    j._sound_started("play_music", j.cancel)
    assert not j.sound_on


def test_late_sound_from_an_interrupted_turn_is_ignored():
    """Владелец прервал «включи X» и спросил другое: долгий play_music старого хода не глушит новый ответ."""
    j = daemon()
    old = j.cancel
    old.set()
    j.cancel = threading.Event()  # новый ход
    j.paused_players = ["spotify"]
    j._sound_started("play_music", old)
    assert not j.sound_on and j.paused_players == ["spotify"]


@pytest.mark.parametrize("said", ["дальше", "следующий трек", "продолжи", "назад"])
def test_transport_commands_are_silent(said):
    fast = fastpath.handle(said, "сэр")
    assert fast is not None and fast.reply == "" and fast.end_conversation


def test_transport_failure_is_said(monkeypatch):
    monkeypatch.setattr(fastpath, "_DryMedia", lambda: SimpleNamespace(control=lambda a: "нет активного плеера"))
    assert "нет активного плеера" in fastpath.handle("дальше", "сэр").reply


def test_silent_command_in_the_window_closes_the_conversation():
    """Иначе окно продолжения слушало бы музыку, которую «дальше» только что включило."""
    j = daemon()
    j.brain.end_conversation = True
    j._answer = lambda text, cancel, by_name: False
    j._media_playing = lambda: True
    j._drain_mic = lambda: None
    j._turn("дальше", None, threading.Event(), by_name=False, window_end=time.time() + 10)
    assert j.followup_until == 0 and j.resumed


# ── перебивание голосом ─────────────────────────────────────────────────────

def test_plain_voice_over_him_is_checked_in_the_clean_mic():
    j = daemon()
    j.clean_ok = True
    for _ in range(5):
        j._on_busy(BLOCK, [LOUD])
    assert j.verify is not None and j.verify.clean and j.verify.kind == "barge"


def test_voice_in_the_echo_mic_is_never_checked():
    j = daemon()
    j.clean_ok = False  # эхоподавления нет — простая речь не перебивает, как с 19.11
    for _ in range(10):
        j._on_busy(LOUD, [LOUD])
    assert j.verify is None


def test_hall_conversation_does_not_use_the_desk_mic():
    j = daemon()
    j.clean_ok = True
    j.rooms = SimpleNamespace(room="hall")
    for _ in range(10):
        j._on_busy(LOUD, [LOUD])
    assert j.verify is None


def test_owner_talking_over_him_takes_the_turn():
    j = daemon(heard="Подожди, не то")
    j.speaking_text = "Нашёл три ноутбука в пределах вашего бюджета."
    j.verify = Verify("barge", 0.0, [LOUD], clean=True)
    j._on_verify(BLOCK, [LOUD])
    assert j.cancel.is_set() and j.state == "capture" and j.capture.mode == "followup"


def test_his_own_echo_does_not_stop_him():
    j = daemon(heard="Нашёл три ноутбука")
    j.speaking_text = "Нашёл три ноутбука в пределах вашего бюджета."
    j.verify = Verify("barge", 0.0, [LOUD], clean=True)
    j._on_verify(BLOCK, [LOUD])
    assert not j.cancel.is_set() and j.state == "busy"
    assert j.barge_quiet_until > time.time()  # тот же звук сразу не проверяем снова
    j.vad_clean = Vad(0.9)
    j.clean_ok = True
    for _ in range(5):
        j._on_busy(BLOCK, [LOUD])
    assert j.verify is None


def test_plain_speech_in_the_echo_mic_does_not_stop_him():
    """Без микрофона без эха простая речь не перебивает даже с barge_speech: 19.11 эхо сочли владельцем."""
    j = daemon(heard="Да нет, там есть скрипт, который считает")
    j.speaking_text = "Перепроверяю заново, по всем предметам."
    j.verify = Verify("barge", 0.0, [BLOCK])
    j._on_verify(BLOCK, [])
    assert not j.cancel.is_set()


def test_two_clean_words_are_enough():
    assert hearing.owner_speaking("Подожди, нет", "Сейчас открою почту.", min_words=2)
    assert not hearing.owner_speaking("Подожди, нет", "Сейчас открою почту.")


def test_silent_agent_is_not_reported_as_done():
    said = []
    b = brain.Brain.__new__(brain.Brain)
    b.settings = Settings()
    b.memory = SimpleNamespace(add_turn=lambda role, text: None)
    b.announce = lambda text, sound=None: said.append(text)
    b._report(persona.SILENT)
    assert "ничего не ответил" in said[0] and "готово" not in said[0].lower()


def test_stopped_task_counts_as_stopped_even_if_claude_exits_cleanly(tmp_path, real_exec):
    """claude может сам поймать SIGTERM и выйти с кодом 0 и не-JSON: тогда сработал бы повтор --resume."""
    agent = claude_agent.ClaudeAgent(tmp_path / "s.json")
    ready = tmp_path / "ready"
    cmd = ["sh", "-c", f"trap 'echo bye; exit 0' TERM; touch {ready}; sleep 30 & wait"]
    out = {}
    t = threading.Thread(target=lambda: out.update(r=agent._exec(cmd, 20, dict(os.environ))))
    t.start()
    for _ in range(100):
        if ready.exists():
            break
        time.sleep(0.02)
    agent.cancel_all()
    t.join(6)
    assert out["r"].returncode in claude_agent.KILLED


def test_task_stopped_while_starting_is_killed_at_once(tmp_path, real_exec):
    agent = claude_agent.ClaudeAgent(tmp_path / "s.json")
    t0 = time.time()
    r = agent._exec(["sleep", "30"], 20, dict(os.environ), lambda: True)
    assert r.returncode in claude_agent.KILLED and time.time() - t0 < 5


# ── хвост ответа — не реплика (16.12 15:29, выход «Колонка») ──

@pytest.mark.parametrize("heard, said, left", [
    ("Он сам этому удивляется.", "Но к Одинцовой это не укладывается, и он сам этому удивляется.", ""),
    ("Вот всего лишь влечением.", "потому что сам он считает любовь всего лишь влечением.", ""),
    ("Точно следующего сезона я не нашёл.", "Точную дату следующего сезона я не нашёл.", ""),
    ("Н сверьтесь с текстом. Ну, а можешь поподробнее рассказать?", "так что при сочинении сверьтесь с текстом.",
     "Ну, а можешь поподробнее рассказать?"),
    ("...выводится или падает разрешение. Повтори, пожалуйста.", "картинка не выводится или падает разрешение.",
     "Повтори, пожалуйста."),
    # настоящие ответы теми же словами
    ("Сканер документа.", "Какую именно: сканер документов или проверку на вирусы?", "Сканер документа."),
    ("Да, удали, пожалуйста.", "Удалить эти два заказа?", "Да, удали, пожалуйста."),
    ("Про трение.", "Это про трение, тяготение или что-то другое?", "Про трение."),
    ("Да.", "", "Да."),
])
def test_own_tail_is_cut_from_the_reply(heard, said, left):
    assert hearing.drop_own_tail(heard, said) == left


# ── звонок в дверь не ждёт окна продолжения (05.12 опоздал на 248 с, 16.12 — на 28 и 38) ──

def idle_with(ann):
    j = daemon()
    j.state, j.followup_until, j.paused_players = "idle", time.time() + 15, []
    j.last_voice, j.announce_since = time.time(), 0.0
    j._start_turn = lambda **kw: j.turns.append(kw["announcement"].text)
    j.announcements.put(ann)
    j._idle_tasks()
    return j


def test_doorbell_and_timer_do_not_wait_for_the_window():
    j = idle_with(Announcement("Звонят в дверь.", "alarm", urgent=True))
    assert j.turns == ["Звонят в дверь."] and not j.followup_until


@pytest.mark.parametrize("ann", [
    Announcement("Вы за компьютером уже 3 часа.", None, urgent=True, listen=True), Announcement("Готово.", "ready"),
])
def test_other_announcements_let_the_owner_answer_first(ann):
    j = idle_with(ann)
    assert not j.turns and j.followup_until
