"""Джарвис в фоне: не трогает окна владельца; следит за временем и говорит только в подходящий момент."""
import datetime as dt
import json
import os
import threading
import time
from types import SimpleNamespace

os.environ["JARVIS_DRY_RUN"] = "1"

import pytest  # noqa: E402

from jarvis import activity, claude_agent, claude_brain, persona, tools  # noqa: E402
from jarvis.activity import Activity, human  # noqa: E402
from jarvis.config import Settings  # noqa: E402

DISPLAY = {"WAYLAND_DISPLAY": "wayland-1", "DISPLAY": ":0", "HYPRLAND_INSTANCE_SIGNATURE": "x", "YDOTOOL_SOCKET": "/tmp/.y"}


# ── сессии Claude без запретов (19.11.2026: владелец снял все ограничения) ──────

def test_claude_sessions_keep_the_display(monkeypatch, tmp_path):
    for k, v in DISPLAY.items():
        monkeypatch.setenv(k, v)
    env = claude_brain.ClaudeBrain("sonnet", tmp_path, lambda: "x").env()
    for k, v in DISPLAY.items():
        assert env[k] == v


def _delegate_call(monkeypatch, tmp_path, **kw):
    seen = {}

    def fake(self, cmd, timeout, env, *_):
        seen.update(cmd=cmd, env=env)
        return SimpleNamespace(stdout=json.dumps({"result": "итог", "session_id": "s"}), stderr="", returncode=0)

    monkeypatch.setattr(claude_agent.ClaudeAgent, "_exec", fake)
    seen["out"] = claude_agent.ClaudeAgent(tmp_path / "s.json").run("задача", True, **kw)
    return seen


def test_background_task_uses_configured_permission_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    seen = _delegate_call(monkeypatch, tmp_path)
    cmd = seen["cmd"]
    assert seen["env"]["WAYLAND_DISPLAY"] == "wayland-1"
    assert cmd[cmd.index("--permission-mode") + 1] == claude_agent.PERMISSION_MODE
    denied = cmd[cmd.index("--disallowedTools") + 1].split(",")
    assert {"mcp__jarvis__report_to_claude", "mcp__jarvis__stop_tasks"} <= set(denied)  # не жалуется и не гасит задачи
    assert seen["env"]["BU_CDP_URL"] == f"http://127.0.0.1:{tools.OWN_BROWSER_CDP}"
    assert "Личные данные" in cmd[cmd.index("--append-system-prompt") + 1]  # личное наружу не идёт
    assert seen["out"] == "итог"


def test_delegate_picks_the_model_by_task_weight(monkeypatch, tmp_path):
    """Поиск и справки — быстрой модели, код и расследования — сильной; сессии у них раздельные."""
    model = lambda seen: seen["cmd"][seen["cmd"].index("--model") + 1]
    assert model(_delegate_call(monkeypatch, tmp_path)) == "opus"
    assert model(_delegate_call(monkeypatch, tmp_path, quick=True)) == "sonnet"
    sessions = json.loads((tmp_path / "s.json").read_text())
    assert {"bg", "bg-quick"} <= set(sessions)


def test_settings_deny_nothing():
    path = claude_agent.AGENT_DIR / ".claude" / "settings.json"
    assert json.loads(path.read_text(encoding="utf-8"))["permissions"].get("deny", []) == []


def test_logged_in_sites_go_through_jarviss_browser():
    """Задача входит на сайты браузером Джарвиса по CDP, а не мышью в Firefox владельца (05.11 14:57)."""
    text = (claude_agent.AGENT_DIR / "CLAUDE.md").read_text(encoding="utf-8")
    assert "127.0.0.1:9333" in text and "BU_CDP_URL" in text


def test_prompt_has_no_confirmations_but_keeps_manners():
    p = persona.claude_system("душа", "")
    for phrase in ("наугад", "на каком столе", "Подтверждений не спрашивай", "морали", "Говори только то, что прочитал"):
        assert phrase in p
    assert "только по прямой просьбе" not in p


# ── окна: на другом столе и без фокуса ─────────────────────────────────────────

@pytest.mark.parametrize("active,busy,expected", [
    (3, {1, 2, 3}, 4), (3, {1, 2, 3, 4, 5}, 6), (9, {1, 2, 9, 10}, 3), (0, {1}, 2), (-99, {1, 2}, 3),
    (1, set(range(1, 11)), 10),
])
def test_next_free_workspace(active, busy, expected):
    assert tools.next_free_workspace(active, busy) == expected


def test_run_on_workspace_is_silent_and_quoted(monkeypatch):
    sent = []
    monkeypatch.setattr(tools, "hypr_dispatch", sent.append)
    tools.run_on_workspace(["chromium", 'https://x.y/?a=1&b="2"'], 7)
    assert sent[0].startswith('hl.dsp.exec_cmd("uwsm app -- chromium ')
    assert sent[0].endswith('{ workspace = "7 silent" })')
    assert '\\"2\\"' in sent[0] and "'https://x.y/?a=1&b=" in sent[0]  # кавычки экранированы и для Lua, и для шелла


def _desktop(monkeypatch, clients=(), workspace=5, window=True):
    launched, clients = [], list(clients)
    monkeypatch.setattr(tools, "_desktop_entries", lambda: [("spotify.desktop", "Spotify", ["spotify"])])
    monkeypatch.setattr(tools, "hypr_json", lambda what: list(clients) if what == "clients" else {"id": 3})
    monkeypatch.setattr(tools, "free_workspace", lambda: workspace)

    def run(argv, n):
        launched.append((argv, n))
        if window:  # окно появляется на том столе, куда запустили
            clients.append({"class": "spotify", "mapped": True, "address": "0xnew", "workspace": {"id": n, "name": str(n)}})
    monkeypatch.setattr(tools, "run_on_workspace", run)
    monkeypatch.setattr(tools.subprocess, "Popen", lambda *a, **k: pytest.fail("запуск мимо run_on_workspace"))
    return launched


def test_open_app_goes_to_a_free_workspace(monkeypatch):
    launched = _desktop(monkeypatch)
    out = tools.t_open_app(None, "спотифай")
    assert launched == [(["spotify.desktop"], 5)]
    assert "стол 5" in out or "столе 5" in out


def _placing(monkeypatch, windows, idle=True, fullscreen=False, playing=()):
    clients = [{"workspace": {"id": 3}, "mapped": True}, {"workspace": {"id": 4}, "mapped": True}]
    monkeypatch.setattr(tools, "hypr_json", lambda what: clients if what == "clients" else {"id": 3, "windows": windows})
    monkeypatch.setattr(tools, "owner_idle", lambda: idle)
    monkeypatch.setattr(tools, "active_client", lambda: {"fullscreen": fullscreen})
    monkeypatch.setattr(tools.media, "playing_players", lambda: list(playing))


@pytest.mark.parametrize("windows,idle,fullscreen,playing,expected", [
    (0, False, False, ["firefox"], 3),             # пустой стол — прямо у владельца
    (2, False, False, [], 5),                      # работает — на свободный стол
    (2, True, False, [], 3),                       # отошёл от мыши — к нему
    (2, True, False, ["spotify"], 3),              # музыка не мешает
    (2, True, False, ["firefox.instance_1_2"], 5), # видео в браузере — не мешать
    (2, True, True, [], 5),                        # полноэкранная игра или кино
])
def test_free_workspace_follows_owner_rule(monkeypatch, windows, idle, fullscreen, playing, expected):
    """20.11 владелец: мешать нельзя, только пока он работает или играет."""
    _placing(monkeypatch, windows, idle, fullscreen, playing)
    assert tools.free_workspace() == expected


def test_free_workspace_when_players_unknown(monkeypatch):
    _placing(monkeypatch, 2)
    def hung():
        raise tools.subprocess.TimeoutExpired("playerctl", 3)
    monkeypatch.setattr(tools.media, "playing_players", hung)
    assert tools.free_workspace() == 5


def test_open_app_waits_for_the_window(monkeypatch):
    """26.11 15:53: сканер упал при старте, а Джарвис, поверив «Запущено», сказал «Запустил»."""
    monkeypatch.setattr(tools, "APP_WAIT", 0.3)
    _desktop(monkeypatch, window=False)
    monkeypatch.setattr(tools, "_exec_target", lambda did: "/opt/spotify/spotify")
    monkeypatch.setattr(tools, "_target_pids", lambda target: set())
    assert "не запустилась" in tools.t_open_app(None, "спотифай")
    monkeypatch.setattr(tools, "_target_pids", lambda target: {42})
    assert "окна за 0 с ещё нет" in tools.t_open_app(None, "спотифай")


def test_open_app_says_when_window_is_in_front(monkeypatch):
    _desktop(monkeypatch, workspace=3)
    assert "на текущем столе 3" in tools.t_open_app(None, "спотифай")


def test_open_app_on_a_named_workspace(monkeypatch):
    launched = _desktop(monkeypatch)
    tools.t_open_app(None, "Spotify", workspace=8)
    assert launched[0][1] == 8


def test_open_app_does_not_start_a_second_copy(monkeypatch):
    launched = _desktop(monkeypatch, clients=[{"class": "spotify", "mapped": True, "workspace": {"name": "4", "id": 4}}])
    out = tools.t_open_app(None, "Spotify")
    assert not launched and "уже открыт" in out and "4" in out


def _ctx(tmp_path):
    return SimpleNamespace(settings=SimpleNamespace(data_dir=tmp_path))


def test_open_url_never_touches_the_owners_browser(monkeypatch, tmp_path):
    """05.11 14:39: сайт открылся поверх вкладки владельца в его Firefox."""
    launched = _desktop(monkeypatch)
    monkeypatch.setattr(tools, "_xdg_open", lambda url: pytest.fail("открылось в браузере владельца"))
    out = tools.t_open_url(_ctx(tmp_path), "example.com")
    argv, n = launched[0]
    assert n == 5 and argv[0] == "chromium" and "https://example.com" in argv
    assert f"--user-data-dir={tmp_path / 'browser'}" in argv
    assert f"--remote-debugging-port={tools.OWN_BROWSER_CDP}" in argv  # к нему подключаются фоновые задачи
    assert "столе 5" in out


def test_second_page_joins_jarviss_browser_on_its_workspace(monkeypatch, tmp_path):
    launched = _desktop(monkeypatch, clients=[{"class": tools.OWN_BROWSER, "mapped": True, "workspace": {"id": 7, "name": "7"}}])
    assert "столе 7" in tools.t_open_url(_ctx(tmp_path), "example.com")
    assert launched[0][1] == 7


def test_my_browser_only_when_asked(monkeypatch, tmp_path):
    _desktop(monkeypatch)
    opened = []
    monkeypatch.setattr(tools, "_xdg_open", opened.append)
    tools.t_open_url(_ctx(tmp_path), "example.com", my_browser=True)
    assert opened == ["https://example.com"]


def test_move_does_not_switch_the_owner(monkeypatch):
    sent = []
    win = {"class": "spotify", "title": "", "mapped": True, "address": "0xabc", "workspace": {"id": 4, "name": "4"}}
    monkeypatch.setattr(tools, "hypr_json", lambda what: [win])
    monkeypatch.setattr(tools, "hypr_dispatch", sent.append)
    monkeypatch.setattr(tools, "_focus", lambda c: pytest.fail("перевод окна переключил владельца"))
    tools.t_windows(None, "move", target="6", app="spotify")
    assert sent == ['hl.dsp.window.move({ workspace = "6", follow = false, window = "address:0xabc" })']


def test_frame_is_only_the_game_window(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return SimpleNamespace(stdout=b"jpeg")

    monkeypatch.setattr(tools.subprocess, "run", fake_run)
    assert tools.window_frame({"at": [10, 20], "size": [1600, 900]}) == b"jpeg"
    assert seen["cmd"][seen["cmd"].index("-g") + 1] == "10,20 1600x900"


# ── время ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("sec,text", [(7200, "2 часа"), (8400, "2 часа 20 минут"), (3600, "1 час"), (1800, "30 минут"),
                                      (18000, "5 часов"), (39600, "11 часов"), (100, "меньше десяти минут")])
def test_human(sec, text):
    assert human(sec) == text


GAME = {"class": "GeForceNOW", "fullscreen": 2, "at": [0, 0], "size": [1600, 900]}
WORK = {"class": "firefox", "fullscreen": 0}
START = dt.datetime(2026, 11, 5, 15, 0).timestamp()


class World:
    def __init__(self, tmp_path, window=GAME, look=lambda: False, **settings):
        self.now, self.window, self.locked, self.idle, self.look_calls, self.video = START, window, False, False, 0, 0
        self.said = []
        self.answers = look
        s = Settings()
        for k, v in settings.items():
            setattr(s, k, v)
        self.a = Activity(s, lambda text, **kw: self.said.append((text, kw)), tmp_path / "activity.json",
                          active=lambda: self.window, locked=lambda: self.locked, idle=lambda: self.idle,
                          video_ns=lambda: self.video,
                          clock=lambda: self.now, sleep=lambda _: None, spawn=lambda fn: fn(), look=self._look)

    def _look(self):
        self.look_calls += 1
        return self.answers()

    def run(self, seconds, step=5):
        for _ in range(int(seconds / step)):
            self.now += step
            self.a.tick()


def test_counts_time_in_game_and_at_the_computer(tmp_path):
    w = World(tmp_path)
    w.run(1800)
    assert 1700 < w.a.data["session"]["game"] <= 1800
    assert "за компьютером 30 минут, в игре 30 минут" == w.a.summary()
    assert "GeForceNOW" in w.a.status()


def test_a_night_with_an_open_window_is_not_counted(tmp_path):
    """06.11: компьютер простоял ночь с открытым терминалом, утром Джарвис сказал «10 часов без перерыва»."""
    w = World(tmp_path, window=WORK)
    w.run(30 * 60)
    w.idle = True  # владелец ушёл спать, окно осталось открытым
    w.run(9 * 3600, step=30)
    assert not w.said
    w.idle = False
    w.run(10 * 60)
    assert w.a.data["session"]["pc"] <= 10 * 60  # после перерыва счёт начался заново
    total = sum(day["pc"] for day in w.a.data["days"].values())  # ночь перешла через полночь
    assert 39 * 60 < total <= 40 * 60 + 30  # только время с вводом


def test_silent_before_the_limit(tmp_path):
    w = World(tmp_path, look=lambda: True)
    w.run(119 * 60)
    assert w.look_calls == 0 and not w.said


def test_never_interrupts_a_fight(tmp_path):
    w = World(tmp_path, look=lambda: False)
    w.run(125 * 60)
    assert w.look_calls > 3  # смотрит, но молчит
    assert not w.said


def test_one_lucky_frame_is_not_enough(tmp_path):
    answers = iter([True, False] * 500)
    w = World(tmp_path, look=lambda: next(answers))
    w.run(125 * 60)
    assert w.look_calls >= 2 and not w.said


def test_speaks_when_paused_or_dead(tmp_path):
    w = World(tmp_path, look=lambda: True)
    w.run(122 * 60)
    assert len(w.said) == 1
    text, kw = w.said[0]
    assert text == "Вы играете уже 2 часа."
    assert kw == {"urgent": True, "listen": True}  # в тихие часы тоже: он не спит, а играет; можно сразу ответить


def test_says_it_is_late_at_night(tmp_path):
    w = World(tmp_path, look=lambda: True)
    w.now = dt.datetime(2026, 11, 6, 0, 30).timestamp()
    w.run(122 * 60)
    assert w.said[0][0].endswith("И уже поздно.")


def test_failed_vision_stays_silent(tmp_path):
    w = World(tmp_path, look=lambda: None)
    w.run(125 * 60)
    assert not w.said


def test_repeats_after_an_hour(tmp_path):
    w = World(tmp_path, look=lambda: True)
    w.run(122 * 60)
    w.run(50 * 60)
    assert len(w.said) == 1
    w.run(15 * 60)
    assert len(w.said) == 2 and "3 часа" in w.said[1][0]


def test_leaving_the_game_is_a_good_moment(tmp_path):
    w = World(tmp_path, look=lambda: False)
    w.run(125 * 60)
    assert not w.said
    w.window = WORK
    w.run(60)
    assert len(w.said) == 1 and w.said[0][0].startswith("Вы играете уже")
    assert w.look_calls < 10


def test_no_frames_outside_a_game(tmp_path):
    w = World(tmp_path, window=WORK, look=lambda: pytest.fail("снял экран вне игры"), pc_limit_min=0)
    w.run(300 * 60)
    assert not w.said


def test_gfn_library_is_not_play_time(tmp_path):
    w = World(tmp_path, window={"class": "GeForceNOW", "fullscreen": 0})
    w.run(600)
    assert w.a.data["session"]["game"] == 0
    assert w.a.data["session"]["pc"] > 500


def test_gfn_window_with_a_running_stream_is_play_time(tmp_path):
    w = World(tmp_path, window={"class": "GeForceNOW", "fullscreen": 0})
    for _ in range(40):
        w.video += int(5e9)  # 5 с работы декодера за 5 с
        w.run(5)
    assert w.a.data["session"]["game"] > 100


def test_a_break_starts_a_new_session(tmp_path):
    w = World(tmp_path, look=lambda: True)
    w.run(100 * 60)
    w.window = WORK
    w.run(11 * 60)
    w.window = GAME
    w.run(30 * 60)
    assert w.a.data["session"]["game"] < 31 * 60
    assert not [t for t, _ in w.said if t.startswith("Вы играете")]


def test_sleep_is_not_counted(tmp_path):
    w = World(tmp_path)
    w.run(600)
    before = w.a.data["session"]["game"]
    w.now += 8 * 3600
    w.run(30)
    assert w.a.data["session"]["game"] < 650 and before >= 500
    assert w.a.data["session"]["game"] <= 60  # после такой дыры сессия новая


def test_locked_screen_counts_nothing_and_says_nothing(tmp_path):
    w = World(tmp_path, look=lambda: True)
    w.run(119 * 60)
    w.locked = True
    w.run(30 * 60)
    assert not w.said and w.look_calls == 0


def test_snooze_and_limit(tmp_path):
    w = World(tmp_path, look=lambda: True)
    w.a.snooze(200)
    w.run(150 * 60)
    assert not w.said
    w.run(55 * 60)
    assert len(w.said) == 1
    w = World(tmp_path / "x" if (tmp_path / "x").mkdir() is None else None, look=lambda: True)
    w.a.set_limit(30)
    w.run(32 * 60)
    assert len(w.said) == 1 and "30 минут" in w.said[0][0]


def test_snooze_until_morning(tmp_path):
    w = World(tmp_path)
    assert "06:00" in w.a.snooze(0)
    assert w.a.data["snooze_until"] > w.now


def test_limit_off(tmp_path):
    w = World(tmp_path, look=lambda: True, pc_limit_min=0)
    w.a.set_limit(0)
    w.run(300 * 60)
    assert not w.said and w.look_calls == 0


def test_computer_reminder_waits_for_a_change_of_window(tmp_path):
    w = World(tmp_path, window=WORK)
    w.run(185 * 60)
    assert not w.said  # работает в одном окне: не перебиваем
    w.window = {"class": "kitty", "fullscreen": 0}
    w.run(60)
    assert len(w.said) == 1 and w.said[0][0] == "Вы за компьютером уже 3 часа без перерыва."


def test_one_reminder_does_not_trigger_the_other(tmp_path):
    w = World(tmp_path, look=lambda: True)
    w.run(182 * 60)
    w.window = WORK
    w.run(120)
    assert not [t for t, _ in w.said if "за компьютером" in t]


def test_survives_a_restart(tmp_path):
    w = World(tmp_path)
    w.run(1800)
    w2 = World(tmp_path)
    assert w2.a.data["session"]["game"] == w.a.data["session"]["game"]
    assert "30 минут" in w2.a.summary()


def test_look_never_captures_outside_a_game(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "window_frame", lambda w: pytest.fail("снимок вне игры"))
    a = Activity(Settings(), lambda *a, **k: None, tmp_path / "a.json", active=lambda: WORK)
    assert a._look() is True


def test_real_look_parses_the_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "window_frame", lambda w: b"jpeg")
    a = Activity(Settings(), lambda *a, **k: None, tmp_path / "a.json", active=lambda: GAME)
    for reply, result in (("МОЖНО", True), ("можно.", True), ("НЕЛЬЗЯ", False), ("Нельзя, можно позже", False), ("БОЙ", False)):
        monkeypatch.setattr(tools, "ask_vision", lambda s, img, q, r=reply: r)
        assert a._look() is result
    monkeypatch.setattr(tools, "ask_vision", lambda *x: (_ for _ in ()).throw(RuntimeError("503")))
    assert a._look() is None
    a.s.watch_game_frames = False
    monkeypatch.setattr(tools, "window_frame", lambda w: pytest.fail("кадры выключены"))
    assert a._look() is None


def test_data_stays_out_of_the_conversation_database(tmp_path):
    w = World(tmp_path)
    w.run(60)
    assert (tmp_path / "activity.json").exists()
    assert "title" not in (tmp_path / "activity.json").read_text(encoding="utf-8")


# ── демон: напоминание и ответ на него ─────────────────────────────────────────

def _daemon_for_announcement():
    from jarvis.daemon import Jarvis

    j = Jarvis.__new__(Jarvis)
    j.s = Settings()
    j.lock = threading.RLock()
    j.state, j.followup_until, j.use_mic = "busy", 0.0, False
    j.paused_players, j.speaking_text = [], ""
    j.brain = SimpleNamespace(end_conversation=True, last_provider="fast")
    j.spot_wake = SimpleNamespace(reset=lambda: None)
    j.voice = SimpleNamespace(say=lambda *a, **k: None, player=SimpleNamespace(play=lambda *_: None))
    j.memory = SimpleNamespace(add_turn=lambda *a: None)
    j.sfx = {}
    j.resumed = []
    j._resume_players = lambda: j.resumed.append(True)
    j._media_playing = lambda: False
    j._duck = lambda: None
    return j


def test_owner_can_answer_the_reminder_without_the_name():
    from jarvis.daemon import Announcement

    j = _daemon_for_announcement()
    j._turn("", Announcement("Вы играете уже 2 часа.", listen=True), threading.Event())
    assert j.followup_until > time.time() + 5


def test_ordinary_announcement_opens_nothing():
    from jarvis.daemon import Announcement

    j = _daemon_for_announcement()
    j._turn("", Announcement("Заряд батареи 20 процентов."), threading.Event())
    assert j.followup_until == 0 and j.resumed
