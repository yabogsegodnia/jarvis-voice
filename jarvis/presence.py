"""Кто дома: владелец — по сигналу с iPhone и по домашней сети, остальные — по чужим устройствам в сети.

- iPhone сам сообщает о приходе и уходе: автоматизации «Быстрых команд» на подключение к домашнему Wi-Fi
  и отключение от него шлют POST /home и /away на presence_port. Это мгновенно.
- Запасной путь: раз в минуту ноутбук шлёт по UDP-пакету на каждый адрес своей /24 (ядро само спрашивает
  MAC по ARP, root не нужен) и читает `ip neigh`. Телефон владельца узнаётся по MAC, выученному из его
  сигнала /home или из `tailscale ping` по домашней сети. Не виден AWAY_AFTER — ушёл.
- Остальные: устройства в сети, кроме presence_ignore (роутер, репитер, холодильник…) и телефона владельца.
  Спящий телефон отвечает не всегда, поэтому устройство считается дома ещё HOLD после последнего ответа.
- Сеть смотрим только дома: MAC шлюза должен совпасть с home_router_mac (ноутбук ездит с владельцем).
"""
from __future__ import annotations

import ipaddress
import json
import logging
import re
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

PERIOD = 60.0           # с между проходами по сети
SETTLE = 10.0           # с после рассылки: ядро успевает получить ответы ARP или сдаться
HOLD = 15 * 60.0        # с: чужое устройство молчит столько — его нет
AWAY_AFTER = 10 * 60.0  # с: телефон владельца не виден в сети столько — ушёл
GRACE = 3 * 60.0        # с после сигнала с iPhone сеть ему не возражает: запись ARP живёт ещё ~30 с
TAILNET = ipaddress.ip_network("100.64.0.0/10")
PONG = re.compile(r"pong from .* via (\d+\.\d+\.\d+\.\d+):\d+")


def run(cmd: list[str], timeout: float = 20) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        log.warning("%s: %s", cmd[0], e)
        return ""


def neighbours(text: str, fresh: bool = True) -> dict[str, str]:
    """`ip -4 -j neigh` → {ip: mac}. fresh — только ответившие сейчас (REACHABLE), иначе все известные."""
    try:
        rows = json.loads(text or "[]")
    except ValueError:
        return {}
    return {r["dst"]: r["lladdr"].lower() for r in rows if r.get("lladdr")
            and ("REACHABLE" in r.get("state", []) if fresh else not {"FAILED", "INCOMPLETE"} & set(r.get("state", [])))}


def knock(net: ipaddress.IPv4Network, own: str) -> None:
    """По пакету на каждый адрес: ответ не нужен, нужен запрос ARP. Порт 5353 будит спящий iPhone."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        for ip in net.hosts():
            if str(ip) != own:
                try:
                    s.sendto(b"\0", (str(ip), 5353))
                except OSError:
                    pass
                time.sleep(0.01)  # не всё разом: таблица соседей ядра небольшая


class Presence:
    def __init__(self, settings, at_pc: Callable[[], bool | None] | None = None, sh: Callable[..., str] = run,
                 clock: Callable[[], float] = time.time, start: bool = True):
        self.path: Path = settings.data_dir / "presence.json"
        self.owner_phone = settings.owner_phone
        self.router_mac = settings.home_router_mac.lower()
        self.ignore = {m.lower() for m in settings.presence_ignore}
        self.at_pc = at_pc or (lambda: None)
        self.sh, self.clock = sh, clock
        self.knock, self.wait = knock, time.sleep
        self.lock = threading.Lock()
        self.state, self.since, self.via = "", 0.0, ""  # владелец: home | away | "" (неизвестно)
        self.owner_macs: set[str] = set()
        self.owner_last = 0.0             # когда телефон владельца последний раз был виден в сети
        self.seen: dict[str, float] = {}  # чужие MAC → последний ответ
        self.net: ipaddress.IPv4Network | None = None
        self.scanned = False
        self.foreign = False              # шлюз по умолчанию — не домашний роутер: ноутбук уехал
        self.on_change: Callable[[str, str], None] = lambda state, via: None  # leaving.py: ушёл — гасим свет
        self._load()
        if start and settings.presence_port and self._serve(settings.presence_port) and self.router_mac:
            threading.Thread(target=self._loop, daemon=True, name="presence").start()

    # состояние ---------------------------------------------------------------
    def _load(self) -> None:
        try:
            d = json.loads(self.path.read_text())
            self.state, self.since, self.via = d["state"], d["since"], d["via"]
            self.owner_macs = set(d["owner_macs"])
        except (OSError, ValueError, KeyError):
            pass

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"state": self.state, "since": self.since, "via": self.via,
                                   "owner_macs": sorted(self.owner_macs)}))
        tmp.replace(self.path)

    def _set(self, state: str, via: str) -> None:
        if state != self.state:  # повторный сигнал время прихода или ухода не сдвигает
            log.info("🏠 владелец: %s (%s)", "дома" if state == "home" else "ушёл", via)
            self.since = self.clock()
        changed = (state, via) != (self.state, self.via)
        self.state, self.via = state, via
        self._save()
        if changed:
            self.on_change(state, via)

    def _learn(self, mac: str) -> None:
        if mac not in self.owner_macs and mac not in self.ignore and mac != self.router_mac:
            self.owner_macs.add(mac)
            self.seen.pop(mac, None)
            log.info("🏠 телефон владельца в сети: %s", mac)
            self._save()

    def push(self, where: str, ip: str) -> None:
        """Сигнал с iPhone. Пришёл из домашней сети — заодно запоминаем MAC телефона."""
        mac = ""
        if where == "home" and self.net and ipaddress.ip_address(ip) in self.net:
            mac = neighbours(self.sh(["ip", "-4", "-j", "neigh", "show", ip]), fresh=False).get(ip, "")
        with self.lock:
            if mac:
                self._learn(mac)
            self._set(where, "iPhone")

    # сеть --------------------------------------------------------------------
    def home_net(self) -> tuple[ipaddress.IPv4Network, str] | None:
        """Сеть и свой адрес, если шлюз по умолчанию — домашний роутер."""
        self.foreign = False
        try:
            routes = json.loads(self.sh(["ip", "-4", "-j", "route", "show", "default"]) or "[]")
            for r in routes:
                gw, dev = r.get("gateway"), r.get("dev")
                mac = neighbours(self.sh(["ip", "-4", "-j", "neigh", "show", gw]), fresh=False).get(gw) if gw else None
                if mac != self.router_mac:
                    self.foreign = self.foreign or bool(mac)  # MAC ещё не известен — не повод решать
                    continue
                for a in json.loads(self.sh(["ip", "-4", "-j", "addr", "show", "dev", dev]) or "[]")[0]["addr_info"]:
                    net = ipaddress.ip_interface(f"{a['local']}/{a['prefixlen']}").network
                    if ipaddress.ip_address(gw) in net and net.num_addresses <= 1024:
                        return net, a["local"]
        except (ValueError, KeyError, IndexError) as e:
            log.warning("присутствие: сеть не разобрать: %s", e)
        return None

    def phone_lan_ip(self, net: ipaddress.IPv4Network) -> str:
        """Адрес iPhone в домашней сети, если Tailscale достучался до него напрямую через неё."""
        out = self.sh(["tailscale", "ping", "-c", "3", "--timeout", "3s", self.owner_phone], timeout=15)
        ips = [ip for ip in PONG.findall(out) if ipaddress.ip_address(ip) in net]
        return ips[-1] if ips else ""

    def scan(self) -> None:
        home = self.home_net()
        if not home:
            with self.lock:
                self.net, self.scanned = None, False
                if self.foreign and self.state == "home":  # уехал с ноутбуком, а /away не дошёл: тот спал
                    self._set("away", "ноутбук вне дома")
            return
        net, own = home
        self.net = net
        lan_ip = self.phone_lan_ip(net) if self.owner_phone else ""
        self.knock(net, own)
        self.wait(SETTLE)
        table = self.sh(["ip", "-4", "-j", "neigh"])
        present = {ip: mac for ip, mac in neighbours(table).items() if ipaddress.ip_address(ip) in net}
        with self.lock:
            now = self.clock()
            if lan_ip:
                mac = present.get(lan_ip) or neighbours(table, fresh=False).get(lan_ip)
                if mac:
                    self._learn(mac)
            if lan_ip or self.owner_macs & set(present.values()):
                self.owner_last = now
                if self.state != "home" and (self.via != "iPhone" or now - self.since > GRACE):
                    self._set("home", "сеть")
            elif self.state == "home" and self.owner_last >= self.since and now - self.owner_last > AWAY_AFTER:
                self._set("away", "сеть")  # был виден после прихода и пропал; сигнал с iPhone не дошёл
            for mac in set(present.values()) - self.ignore - self.owner_macs - {self.router_mac}:
                self.seen[mac] = now
            self.seen = {m: t for m, t in self.seen.items() if now - t < HOLD}
            self.scanned = True

    def _loop(self) -> None:
        while True:
            t0 = time.monotonic()
            try:
                self.scan()
            except Exception:
                log.exception("присутствие: проход по сети упал")
            time.sleep(max(1.0, PERIOD - (time.monotonic() - t0)))

    # для модели ----------------------------------------------------------------
    def summary(self) -> str:
        with self.lock:
            parts = []
            if self.state == "home":
                pc = self.at_pc()
                parts.append("владелец дома" + {True: ", у компьютера", False: ", не у компьютера"}.get(pc, ""))
            elif self.state == "away":
                fmt = "%H:%M" if time.strftime("%F") == time.strftime("%F", time.localtime(self.since)) else "%d.%m %H:%M"
                parts.append(f"владелец ушёл в {time.strftime(fmt, time.localtime(self.since))}")
            if self.scanned:
                n = len(self.seen)
                parts.append(f"других устройств в домашней сети: {n} — похоже, дома кто-то есть" if n
                             else "других устройств в домашней сети нет")
            return "; ".join(parts)

    # приём сигналов с iPhone ----------------------------------------------------
    def _serve(self, port: int) -> bool:
        presence = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 10  # телефон ушёл из Wi-Fi посреди запроса — не держать поток вечно

            def _ok(self) -> bool:
                ip = ipaddress.ip_address(self.client_address[0])
                if ip.is_private or ip in TAILNET:
                    return True
                self.send_error(403)
                return False

            def do_POST(self):
                if not self._ok():
                    return
                where = self.path.strip("/")
                if where not in ("home", "away"):
                    return self.send_error(404)
                presence.push(where, self.client_address[0])
                self.send_response(204)
                self.end_headers()

            def do_GET(self):  # проверка: curl http://<ноутбук>:<порт>/
                if not self._ok():
                    return
                body = (presence.summary() or "ничего не известно").encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt, *args):
                log.info("🏠 %s %s", self.client_address[0], fmt % args)

        try:
            self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        except OSError as e:  # порт занят: работает демон, а это `jarvis chat` — только читаем сохранённое
            log.warning("присутствие: порт %s занят (%s), сеть не смотрю", port, e)
            return False
        threading.Thread(target=self.server.serve_forever, daemon=True, name="presence-http").start()
        return True
