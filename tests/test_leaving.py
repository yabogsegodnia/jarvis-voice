"""leaving.py: ушёл из дома — свет гаснет, простаивающий компьютер выключается. Без настоящих команд и ожиданий."""
from types import SimpleNamespace

from jarvis import leaving
from jarvis.leaving import Leaving


def setup(at_pc=False, busy=False, home_after=None):
    """home_after — после стольких ожиданий владелец возвращается."""
    presence = SimpleNamespace(state="away", foreign=False)
    calls, waits, lights = [], [], []

    def sh(cmd):
        calls.append(cmd)
        return "123\n" if busy and cmd[0] == "pgrep" else ""

    def wait(s):
        waits.append(s)
        if home_after is not None and len(waits) >= home_after:
            presence.state = "home"

    pc = at_pc if callable(at_pc) else (lambda: at_pc)
    lv = Leaving(presence, pc, lights=lambda: lights.append(1), sh=sh, wait=wait)
    return lv, presence, calls, lights


def ran(calls, name):
    return [c for c in calls if c[0] == name]


def test_idle_pc_powers_off_after_warning():
    lv, _, calls, lights = setup()
    lv.away(lv.gen)
    assert lights == [1] and ran(calls, "playerctl")
    assert ran(calls, "notify-send") and calls[-1] == ["systemctl", "poweroff"]


def test_someone_at_pc_keeps_it_on_until_owner_returns():
    lv, _, calls, lights = setup(at_pc=True, home_after=5)
    lv.away(lv.gen)
    assert lights == [1] and not ran(calls, "systemctl") and not ran(calls, "notify-send")


def test_scanner_busy_keeps_it_on():
    lv, _, calls, _ = setup(busy=True, home_after=3)
    lv.away(lv.gen)
    assert not ran(calls, "systemctl")


def test_unknown_idle_never_powers_off():
    lv, _, calls, _ = setup(at_pc=None, home_after=3)
    lv.away(lv.gen)
    assert not ran(calls, "systemctl")


def test_touch_during_warning_cancels():
    answers = iter([False, True, True, True])  # простой, уведомление, а за минуту тронули мышь
    lv, _, calls, _ = setup(at_pc=lambda: next(answers, True), home_after=4)
    lv.away(lv.gen)
    assert ran(calls, "notify-send") and not ran(calls, "systemctl")


def test_new_departure_ends_the_old_wait():
    lv, _, calls, _ = setup()
    old = lv.gen
    lv.gen += 1
    lv.away(old)
    assert not ran(calls, "systemctl")


def test_only_iphone_away_while_laptop_home(monkeypatch):
    started = []
    monkeypatch.setattr(leaving.threading, "Thread", lambda **k: started.append(k) or SimpleNamespace(start=lambda: None))
    lv, presence, _, _ = setup()
    lv.changed("away", "сеть")
    lv.changed("home", "iPhone")
    presence.foreign = True
    lv.changed("away", "iPhone")
    assert started == []
    presence.foreign = False
    lv.changed("away", "iPhone")
    assert len(started) == 1 and lv.gen == 1


def test_presence_calls_hook_on_change(tmp_path):
    from jarvis.presence import Presence
    settings = SimpleNamespace(data_dir=tmp_path, owner_phone="iphone", home_router_mac="aa:bb",
                               presence_ignore=[], presence_port=0)
    p = Presence(settings, sh=lambda *a, **k: "", start=False)
    seen = []
    p.on_change = lambda state, via: seen.append((state, via))
    p._set("away", "сеть")
    p._set("away", "сеть")    # повтор — тихо
    p._set("away", "iPhone")  # тот же уход, но теперь точно с iPhone
    assert seen == [("away", "сеть"), ("away", "iPhone")]
