"""presence.py: кто дома — без сети, `ip` и `tailscale` подменены."""
import json
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from jarvis import presence
from jarvis.presence import AWAY_AFTER, GRACE, HOLD, Presence, neighbours

ROUTER, OWNER, OTHER, FRIDGE = "c4:00:00:00:00:01", "92:00:00:00:00:02", "3a:00:00:00:00:03", "50:00:00:00:00:04"


def neigh(**rows):
    """neigh(ip=(mac, state)) → вывод `ip -4 -j neigh`."""
    return json.dumps([{"dst": ip.replace("_", "."), "lladdr": mac, "state": [state]} for ip, (mac, state) in rows.items()])


class Net:
    """Подмена `ip` и `tailscale`: дома (шлюз .254 — роутер), таблица соседей и ответ tailscale ping меняются тестом."""

    def __init__(self):
        self.table = neigh(**{"192_168_0_254": (ROUTER, "REACHABLE")})
        self.pong = "no reply"
        self.gateway_mac = ROUTER

    def __call__(self, cmd, timeout=20):
        if cmd[:3] == ["ip", "-4", "-j"] and cmd[3:5] == ["route", "show"]:
            return json.dumps([{"dst": "default", "gateway": "192.168.0.254", "dev": "enp1s0"}])
        if cmd[3:5] == ["addr", "show"]:
            return json.dumps([{"addr_info": [{"local": "192.168.0.188", "prefixlen": 24}]}])
        if cmd[3:5] == ["neigh", "show"] and cmd[5] == "192.168.0.254":
            return neigh(**{"192_168_0_254": (self.gateway_mac, "STALE")})
        if cmd[3:4] == ["neigh"]:
            return self.table
        if cmd[0] == "tailscale":
            return self.pong
        raise AssertionError(cmd)


@pytest.fixture
def home(tmp_path):
    net, now = Net(), [1_000_000.0]
    settings = SimpleNamespace(data_dir=tmp_path, owner_phone="iphone", home_router_mac=ROUTER.upper(),
                               presence_ignore=[FRIDGE], presence_port=0)
    p = Presence(settings, sh=net, clock=lambda: now[0], start=False)
    p.knock = p.wait = lambda *a: None
    return p, net, now, settings


def test_neighbours_fresh_and_known():
    t = neigh(a=("AA:01", "REACHABLE"), b=("aa:02", "STALE"), c=("aa:03", "FAILED"))
    assert neighbours(t) == {"a": "aa:01"}
    assert neighbours(t, fresh=False) == {"a": "aa:01", "b": "aa:02"}
    assert neighbours("") == {} and neighbours("не json") == {}


def test_not_home_network(home):
    p, net, _, _ = home
    net.gateway_mac = "11:22:33:44:55:66"  # ноутбук в чужой сети
    p.scan()
    assert p.net is None and not p.scanned and p.summary() == ""


def test_laptop_on_foreign_network_means_owner_left(home):
    p, net, _, _ = home
    p.push("home", "100.1.2.3")
    net.gateway_mac = ""  # MAC шлюза ещё не известен — ничего не решаем
    p.scan()
    assert p.state == "home"
    net.gateway_mac = "11:22:33:44:55:66"
    p.scan()
    assert p.state == "away" and p.via == "ноутбук вне дома"


def test_tailscale_finds_owner_and_others_counted(home):
    p, net, now, _ = home
    net.pong = "pong from iphone (100.1.2.3) via DERP(fra) in 80ms\npong from iphone (100.1.2.3) via 192.168.0.57:41641 in 4ms"
    net.table = neigh(**{"192_168_0_254": (ROUTER, "REACHABLE"), "192_168_0_57": (OWNER, "REACHABLE"),
                         "192_168_0_60": (OTHER, "REACHABLE"), "192_168_0_235": (FRIDGE, "REACHABLE")})
    p.scan()
    assert p.state == "home" and p.via == "сеть" and p.owner_macs == {OWNER}
    assert set(p.seen) == {OTHER}  # роутер, холодильник и телефон владельца не люди «кроме него»
    assert "владелец дома" in p.summary() and "других устройств в домашней сети: 1" in p.summary()


def test_derp_only_is_not_home(home):
    p, net, _, _ = home
    net.pong = "pong from iphone (100.1.2.3) via DERP(fra) in 80ms"
    p.scan()
    assert p.state == "" and p.owner_macs == set()
    assert p.summary() == "других устройств в домашней сети нет"


def test_push_from_lan_learns_mac(home):
    p, net, _, _ = home
    p.scan()
    net.table = neigh(**{"192_168_0_57": (OWNER, "STALE")})
    p.sh = lambda cmd, timeout=20: net.table if cmd[3:5] == ["neigh", "show"] else net(cmd)
    p.push("home", "192.168.0.57")
    assert p.state == "home" and p.via == "iPhone" and p.owner_macs == {OWNER}


def test_push_away_wins_over_stale_arp_then_network_corrects(home):
    p, net, now, _ = home
    p.owner_macs = {OWNER}
    net.table = neigh(**{"192_168_0_57": (OWNER, "REACHABLE")})
    p.push("away", "100.1.2.3")
    now[0] += 30
    p.scan()  # запись ARP ещё свежая — сигналу с iPhone верим
    assert p.state == "away"
    now[0] += GRACE
    p.scan()  # телефон всё ещё в сети: Wi-Fi просто мигнул
    assert p.state == "home" and p.via == "сеть"


def test_away_when_phone_vanishes(home):
    p, net, now, _ = home
    p.owner_macs = {OWNER}
    net.table = neigh(**{"192_168_0_57": (OWNER, "REACHABLE")})
    p.scan()
    assert p.state == "home"
    net.table = neigh()
    now[0] += AWAY_AFTER - 1
    p.scan()
    assert p.state == "home"
    now[0] += 2
    p.scan()
    assert p.state == "away" and p.via == "сеть"


def test_push_home_without_sighting_stays_home(home):
    p, net, now, _ = home
    p.push("home", "100.1.2.3")  # MAC ещё не выучен, сеть его не видит
    now[0] += AWAY_AFTER * 3
    p.scan()
    assert p.state == "home"


def test_repeated_push_keeps_since(home):
    p, _, now, _ = home
    p.push("away", "100.1.2.3")
    t = p.since
    now[0] += 100
    p.push("away", "100.1.2.3")
    assert p.since == t


def test_others_held_then_dropped(home):
    p, net, now, _ = home
    net.table = neigh(**{"192_168_0_60": (OTHER, "REACHABLE")})
    p.scan()
    net.table = neigh()
    now[0] += HOLD - 1
    p.scan()
    assert OTHER in p.seen  # спящий телефон отвечает не всегда
    now[0] += 2
    p.scan()
    assert p.seen == {}


def test_state_survives_restart(home):
    p, _, _, settings = home
    p.owner_macs = {OWNER}
    p.push("away", "100.1.2.3")
    q = Presence(settings, start=False)
    assert (q.state, q.via, q.owner_macs) == ("away", "iPhone", {OWNER})


def test_summary_at_pc(home):
    p, _, _, _ = home
    p.push("home", "100.1.2.3")
    p.at_pc = lambda: True
    assert p.summary() == "владелец дома, у компьютера"
    p.at_pc = lambda: False
    assert p.summary() == "владелец дома, не у компьютера"
    p.at_pc = lambda: None
    assert p.summary() == "владелец дома"


def test_http(home):
    p, _, _, _ = home
    assert p._serve(0)
    url = f"http://127.0.0.1:{p.server.server_address[1]}"
    try:
        req = urllib.request.Request(url + "/away", method="POST")
        assert urllib.request.urlopen(req, timeout=5).status == 204
        assert p.state == "away" and p.via == "iPhone"
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(url + "/x", method="POST"), timeout=5)
        assert e.value.code == 404
        assert "владелец ушёл" in urllib.request.urlopen(url + "/", timeout=5).read().decode()
    finally:
        p.server.shutdown()


def test_busy_port_means_passive(home, monkeypatch):
    p, _, _, _ = home
    assert p._serve(0)
    try:
        started = []
        monkeypatch.setattr(presence.threading, "Thread", lambda *a, **k: started.append(k) or SimpleNamespace(start=lambda: None))
        settings = SimpleNamespace(data_dir=p.path.parent, owner_phone="", home_router_mac=ROUTER,
                                   presence_ignore=[], presence_port=p.server.server_address[1])
        Presence(settings)
        assert started == []  # ни сервера, ни прохода по сети: этим занят демон
    finally:
        p.server.shutdown()
