"""Инструменты Джарвиса: что модель может сделать на компьютере и в сети.

Каждый инструмент — функция (ctx, **args) -> str; строка уходит модели как результат.
Ошибки не глотаются: модель получает текст ошибки и честно сообщает о ней.
"""
from __future__ import annotations

import base64
import datetime as dt
import inspect
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from configparser import ConfigParser
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import quote_plus

import httpx

from . import dota, media, mouse, outputs
from .memory import search_notes

log = logging.getLogger("jarvis.tools")

REGISTRY: dict[str, "Tool"] = {}


@dataclass
class Tool:
    name: str
    description: str
    params: dict
    fn: Callable
    required: tuple = ()
    effect: bool = False  # меняет что-то на компьютере (в режиме JARVIS_DRY_RUN не выполняется)

    def schema(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": self.params, "required": list(self.required)}}}


def tool(name: str, description: str, params: dict | None = None, required: tuple = (), effect: bool = False):
    def deco(fn):
        REGISTRY[name] = Tool(name, description, params or {}, fn, required, effect)
        return fn
    return deco


def dry() -> bool:
    """Тестовый режим: действия на компьютере только описываются, но не выполняются."""
    return bool(os.environ.get("JARVIS_DRY_RUN"))


def schemas() -> list[dict]:
    return [t.schema() for t in REGISTRY.values()]


# Звук пошёл (трек, видео, «дальше»): демон дальше в этом ходе молчит, чтобы не говорить поверх (просьба владельца 05.12).
# turn — ход, вызвавший инструмент (его cancel): запоздавший вызов прерванного хода не глушит следующий
on_sound: Callable[[str, object], None] = lambda tool, turn: None
SOUND_ACTIONS = {"play_music": None, "media": ("resume", "next", "previous")}  # None — любое действие


def _starts_sound(name: str, args: dict, out: str) -> bool:
    if name not in SOUND_ACTIONS or out.startswith("Ошибка"):
        return False
    actions = SOUND_ACTIONS[name]
    if actions is None:
        return True
    # media отвечает «ok» или причиной («нет активного плеера») — её владелец должен услышать
    return args.get("action") in actions and (out == "ok" or out.startswith("Выполнено (тестовый режим)"))


def call(ctx, name: str, args_json: str, turn=None) -> str:
    """turn — ход голосового разговора; None (фоновая задача) — её музыка не глушит идущий разговор."""
    out = _call(ctx, name, args_json)
    try:
        if turn is not None and _starts_sound(name, json.loads(args_json or "{}"), out):
            on_sound(name, turn)
    except (json.JSONDecodeError, AttributeError):
        pass
    return out


def _call(ctx, name: str, args_json: str) -> str:
    t = REGISTRY.get(name)
    if not t:
        return f"Ошибка: нет инструмента {name}"
    try:
        args = json.loads(args_json or "{}")
        if not isinstance(args, dict):
            raise ValueError("аргументы должны быть объектом")
    except (json.JSONDecodeError, ValueError) as e:
        return f"Ошибка: неверные аргументы ({e})"
    accepted = set(inspect.signature(t.fn).parameters) - {"ctx"}
    args = {k: v for k, v in args.items() if k in accepted}  # модели иногда шлют мусорные ключи вроде {"{}": {}}
    if dry() and t.effect and args.get("action") not in ("list", "get", "status"):
        return f"Выполнено (тестовый режим): {name} {json.dumps(args, ensure_ascii=False)}"
    try:
        out = t.fn(ctx, **args)
    except TypeError as e:
        return f"Ошибка: неверные аргументы ({e})"
    except subprocess.TimeoutExpired:
        return "Ошибка: команда не ответила вовремя"
    except Exception as e:  # модель должна узнать о сбое, а не молча получить пустоту
        log.exception("tool %s failed", name)
        return f"Ошибка: {type(e).__name__}: {e}"
    return str(out)[:6000]


def _run(cmd: list[str], timeout: float = 5.0) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip()[:300] or f"код {r.returncode}")
    return r.stdout.strip()


HTTP = httpx.Client(timeout=10.0, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0",
                                                               "Accept-Language": "ru,en;q=0.8"})


# ── погода ────────────────────────────────────────────────────────────────────

WMO = {0: "ясно", 1: "преимущественно ясно", 2: "переменная облачность", 3: "пасмурно", 45: "туман", 48: "изморозь",
       51: "лёгкая морось", 53: "морось", 55: "сильная морось", 56: "ледяная морось", 57: "ледяная морось",
       61: "небольшой дождь", 63: "дождь", 65: "сильный дождь", 66: "ледяной дождь", 67: "ледяной дождь",
       71: "небольшой снег", 73: "снег", 75: "сильный снег", 77: "снежная крупа", 80: "ливень", 81: "ливни",
       82: "сильные ливни", 85: "снегопад", 86: "сильный снегопад", 95: "гроза", 96: "гроза с градом", 99: "гроза с градом"}


def geocode(city: str) -> tuple[float, float, str]:
    r = HTTP.get("https://geocoding-api.open-meteo.com/v1/search", params={"name": city, "count": 1, "language": "ru"})
    r.raise_for_status()
    res = (r.json().get("results") or [])
    if not res:
        raise ValueError(f"город «{city}» не найден")
    g = res[0]
    return g["latitude"], g["longitude"], g.get("name", city)


def weather_data(lat: float, lon: float, tz: str) -> dict:
    r = HTTP.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": lat, "longitude": lon, "timezone": tz, "forecast_days": 7, "wind_speed_unit": "ms",
        "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,relative_humidity_2m,precipitation",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,wind_speed_10m_max,sunrise,sunset",
    })
    r.raise_for_status()
    return r.json()


def weather_summary(data: dict, city: str, days: int = 2) -> str:
    c = data["current"]
    lines = [f"{city}, сейчас: {c['temperature_2m']:+.0f}°C (ощущается {c['apparent_temperature']:+.0f}), "
             f"{WMO.get(c['weather_code'], 'код ' + str(c['weather_code']))}, ветер {c['wind_speed_10m']:.0f} м/с, "
             f"влажность {c['relative_humidity_2m']}%"]
    d = data["daily"]
    for i in range(min(days, len(d["time"]))):
        day = dt.date.fromisoformat(d["time"][i])
        label = ["сегодня", "завтра"][i] if i < 2 else day.strftime("%d.%m")
        lines.append(f"{label}: {d['temperature_2m_min'][i]:+.0f}…{d['temperature_2m_max'][i]:+.0f}°C, "
                     f"{WMO.get(d['weather_code'][i], '?')}, осадки {d['precipitation_probability_max'][i]}% "
                     f"({d['precipitation_sum'][i]} мм), ветер до {d['wind_speed_10m_max'][i]:.0f} м/с, "
                     f"закат {d['sunset'][i][-5:]}")
    return "\n".join(lines)


@tool("weather", "Current weather and forecast up to 7 days. Omit city for the home city.",
      {"city": {"type": "string", "description": "City name if not home"},
       "days": {"type": "integer", "description": "Forecast days 1-7, default 2"}})
def t_weather(ctx, city: str = "", days: int = 2):
    s = ctx.settings
    if city and city.lower() not in (s.city.lower(),):
        lat, lon, name = geocode(city)
    else:
        lat, lon, name = s.latitude, s.longitude, s.city
    # минимум три дня: модель часто просит days=1, а спрашивают про завтра
    return weather_summary(weather_data(lat, lon, s.timezone), name, max(3, min(7, int(days))))


# ── интернет ──────────────────────────────────────────────────────────────────

@tool("web_search", "Web search for fresh facts, news, prices, schedules — anything you are not sure about.",
      {"query": {"type": "string"}, "news": {"type": "boolean", "description": "Search news"}}, ("query",))
def t_web_search(ctx, query: str, news: bool = False):
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    rows = []
    with DDGS(timeout=8) as d:
        if news:
            try:
                rows = list(d.news(query, max_results=6, region="lt-lt"))
            except DDGSException:  # новостей нет — обычный поиск ниже
                pass
        # 19.11.2026: bing из ddgs пропал, а auto и yahoo через раз отвечают «No results» на тот же запрос: повтор помогает
        for backend in ("auto", "yahoo", "auto"):
            if rows:
                break
            try:
                rows = list(d.text(query, max_results=6, region="lt-lt", backend=backend))
            except DDGSException:
                continue
    if not rows and len(query.split()) > 5:
        # длинный пересказ вопроса голосом поиск не находит вовсе: короче — находит (лог 19.11)
        return t_web_search(ctx, " ".join(query.split()[:5]), news)
    if not rows:
        return "Ничего не найдено."
    out = []
    for r in rows:
        date = f" ({r['date'][:10]})" if r.get("date") else ""
        out.append(f"- {r.get('title', '')}{date}: {r.get('body', '')[:300]} [{r.get('href') or r.get('url', '')}]")
    return "\n".join(out)


CAMOUFOX = Path.home() / ".npm-global/bin/camoufox-mcp-server"


def _camoufox(url: str) -> str:
    """Страница через Camoufox (фоновый браузер без окна): его не останавливают 403 и проверки на бота."""
    if not CAMOUFOX.exists():
        raise RuntimeError("сайт не отдал страницу, а Camoufox не установлен")
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "jarvis", "version": "1"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "browse", "arguments": {
                "url": url, "headless": True, "block_images": True, "stealthProfile": "fast", "maxChars": 8000}}}]
    p = subprocess.Popen([str(CAMOUFOX)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         text=True, env={k: v for k, v in os.environ.items() if k not in ("WAYLAND_DISPLAY", "DISPLAY")})
    timer = threading.Timer(60, p.kill)
    timer.start()
    try:
        p.stdin.write("".join(json.dumps(m) + "\n" for m in msgs))
        p.stdin.flush()
        for line in p.stdout:
            m = json.loads(line) if line.startswith("{") else {}
            if m.get("id") == 2:
                if "error" in m:
                    raise RuntimeError(m["error"].get("message", "Camoufox: ошибка"))
                raw = "".join(c.get("text", "") for c in m["result"].get("content", []))
                try:
                    page = json.loads(raw)
                    return f"{page.get('title', '')}\n{page.get('text', '')}"
                except ValueError:
                    return raw
        raise RuntimeError("Camoufox не ответил")
    finally:
        timer.cancel()
        threading.Thread(target=_close_mcp, args=(p,), daemon=True, name="camoufox-close").start()


def _close_mcp(p: subprocess.Popen) -> None:
    """По концу ввода сервер сам закрывает браузер (kill оставил бы его сиротой); ответ этого не ждёт."""
    p.stdin.close()
    try:
        p.wait(10)
    except subprocess.TimeoutExpired:
        p.kill()


@tool("read_webpage", "Fetch a web page and return its text (use after web_search if snippets are not enough). "
      "Sites that block bots (403, JavaScript-heavy shops) are opened in a real hidden browser automatically.",
      {"url": {"type": "string"}}, ("url",))
def t_read_webpage(ctx, url: str):
    if not url.startswith(("http://", "https://")):
        raise ValueError("нужен полный URL")
    try:
        r = HTTP.get(url)
        r.raise_for_status()
    except httpx.HTTPError:
        return _camoufox(url)[:5000]
    html = r.text
    html = re.sub(r"(?is)<(script|style|noscript|svg|header|footer|nav)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    text = re.sub(r"&nbsp;|&#160;", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:5000]


@tool("dota", "Dota 2, checked against the current patch. Without hero: heroes with the highest win rate for the role. "
      "With hero (pass the role too if it came up, e.g. after the meta question): win rate, item build with timings, skill order, talents, playstyle by game phase, lane matchups, mistakes.",
      {"hero": {"type": "string", "description": "Full English hero name, e.g. Queen of Pain"},
       "role": {"type": "string", "enum": list(dota.ROLES)}})
def t_dota(ctx, hero: str = "", role: str = ""):
    return dota.lookup(role, hero)


# ── приложения и окна ─────────────────────────────────────────────────────────

APP_DIRS = [Path.home() / ".local/share/applications", Path("/usr/share/applications"),
            Path("/var/lib/flatpak/exports/share/applications"), Path.home() / ".local/share/flatpak/exports/share/applications"]


def _desktop_entries() -> list[tuple[str, str, list[str]]]:
    """(id, имя, ключи для поиска) всех видимых .desktop."""
    seen, out = set(), []
    for d in APP_DIRS:
        for f in sorted(d.glob("*.desktop")) if d.exists() else []:
            if f.name in seen:
                continue
            seen.add(f.name)
            cp = ConfigParser(interpolation=None, strict=False)
            try:
                cp.read(f, encoding="utf-8")
                e = cp["Desktop Entry"]
            except Exception:
                continue
            if e.get("NoDisplay", "false").lower() == "true" or e.get("Type", "Application") != "Application":
                continue
            name = e.get("Name", f.stem)
            keys = [name, e.get("Name[ru]", ""), e.get("GenericName", ""), e.get("GenericName[ru]", ""),
                    e.get("Keywords", ""), e.get("Keywords[ru]", ""), f.stem, e.get("Exec", "").split(" ")[0]]
            out.append((f.name, name, [k.lower() for k in keys if k]))
    return out


TRANSLIT = {"фаерфокс": "firefox", "файрфокс": "firefox", "fairfox": "firefox", "fairefox": "firefox",
            "хром": "chrom", "телеграм": "telegram", "дискорд": "discord",
            "стим": "steam", "спотифай": "spotify", "терминал": "terminal", "китти": "kitty", "код": "code",
            "вскод": "code", "обсидиан": "obsidian", "проводник": "file", "файлы": "file", "калькулятор": "calc",
            "настройки": "settings", "ютуб": "youtube", "браузер": "browser", "аюграм": "ayugram", "зум": "zoom"}


def _best_entry(q: str) -> tuple[tuple[str, str] | None, int]:
    """Ярлык под запрос: ((id, имя), очки) — 3 точное совпадение, 2 начало, 1 подстрока."""
    best, score = None, 0
    for did, dname, keys in _desktop_entries():
        for k in keys:
            s = 3 if k == q else 2 if k.startswith(q) else 1 if q in k else 0
            if s > score:
                best, score = (did, dname), s
    return best, score


def _exec_target(did: str) -> str:
    """Скрипт или программа из Exec ярлыка — последний абсолютный путь не из /usr/bin (там лончеры вроде flatpak)."""
    for d in APP_DIRS:
        f = d / did
        if not f.exists():
            continue
        cp = ConfigParser(interpolation=None, strict=False)
        try:
            cp.read(f, encoding="utf-8")
            argv = shlex.split(cp["Desktop Entry"].get("Exec", ""))
        except (KeyError, ValueError, OSError):
            return ""
        paths = [a for a in argv if a.startswith("/") and not a.startswith(("/usr/bin/", "/bin/"))]
        return paths[-1] if paths else ""
    return ""


def _target_pids(target: str) -> set[int]:
    import psutil
    if not target:
        return set()
    out = set()
    for p in psutil.process_iter(["cmdline"]):
        argv = p.info["cmdline"] or []
        # сама программа или интерпретатор с этим скриптом; редактор, tail или обёртка uwsm с тем же путём — нет
        if argv and (argv[0] == target or len(argv) > 1 and argv[1] == target
                     and os.path.basename(argv[0]).startswith("python")) and p.pid != os.getpid():
            out.add(p.pid)
    return out


def app_pids(name: str) -> set[int]:
    """Процессы программы по её ярлыку. Окно Tk называется «Tk», а процесс — python: 20.11 Джарвис не узнал
    открытую программу сканирования, quit_app ответил «не запущена», и open_app открыл ещё две копии."""
    q = TRANSLIT.get(name.lower().strip(), name.lower().strip())
    best, score = _best_entry(q) if q else (None, 0)
    return _target_pids(_exec_target(best[0])) if best and score == 3 else set()  # «a», «au» — не сканер


def default_browser() -> str:
    try:
        return _run(["xdg-settings", "get", "default-web-browser"]).removesuffix(".desktop").lower() or "firefox"
    except Exception:
        return "firefox"


@tool("open_app", "Launch a desktop application the owner asked for. It opens on a free workspace without switching him "
      "there or taking focus; tell him which workspace. Never use it for your own work.",
      {"name": {"type": "string"}, "workspace": {"type": "integer", "description": "A specific workspace, if he named one"}},
      ("name",), effect=True)
def t_open_app(ctx, name: str, workspace: int = 0):
    q = name.lower().strip()
    q = TRANSLIT.get(q, q)
    if q in ("browser", "web browser", "веб-браузер"):
        q = default_browser()
    best, _score = _best_entry(q)
    if not best:
        return f"Приложение «{name}» не найдено."
    wanted = {q, best[1].lower(), best[0].removesuffix(".desktop").lower()}
    target = _exec_target(best[0])
    pids = _target_pids(target)
    clients = hypr_json("clients")
    running = next((c for c in clients if c.get("mapped") and (c["class"].lower() in wanted or c.get("pid") in pids)), None)
    if running:
        return f"{best[1]} уже открыт на столе {running['workspace']['name']}."
    n = int(workspace) or free_workspace()
    before = {c.get("address") for c in clients}
    run_on_workspace([best[0]], n)
    # 26.11: сканер дважды падал при старте (пропал сокет X11), а ответ «Запущено» звучал как «открыл»
    deadline = time.monotonic() + APP_WAIT
    while True:
        pids = _target_pids(target)
        win = next((c for c in hypr_json("clients") if c.get("mapped") and c.get("address") not in before
                    and (c["class"].lower() in wanted or c.get("pid") in pids or c["workspace"].get("id") == n)), None)
        if win:
            return f"Открыто {desk(win['workspace']['id'])}: {best[1]}"
        if time.monotonic() > deadline:
            break
        time.sleep(0.3)
    if target and not pids:
        return f"{best[1]} не запустилась: процесс сразу завершился, окна нет."
    return f"{best[1]} запускается {desk(n)}, но окна за {APP_WAIT:.0f} с ещё нет."


APP_WAIT = 8.0  # с ждём окно запущенной программы


# процессы, которые нельзя завершать голосом (сессия, сам Джарвис, оболочка)
_NEVER_QUIT = {"hyprland", "uwsm", "systemd", "python", "python3", "kitty", "noctalia", "pipewire", "wireplumber",
               "quickshell", "claude", "sshd", "fish", "zsh", "bash"}
# дочерний процесс, пока жив которого программу закрывать нельзя: scanimage — сканер тянет пачку страниц
BUSY_CHILDREN = {"scanimage"}


def quit_app(name: str, timeout: float = 6.0) -> str:
    """Полностью завершает программу (и из трея): SIGTERM процессу окна или процессам с этим именем, ждёт выхода."""
    import psutil

    q = TRANSLIT.get(name.lower().strip(), name.lower().strip())
    if not q or q in _NEVER_QUIT:
        return f"«{name}» завершать нельзя."
    procs = []
    c = find_window(q)
    if c and c.get("pid"):
        try:
            procs.append(psutil.Process(c["pid"]))
        except psutil.NoSuchProcess:
            pass
    for p in psutil.process_iter(["name", "exe"]):
        pname = (p.info["name"] or "").lower()
        exe = os.path.basename(p.info["exe"] or "").lower()
        if q in (pname, exe) and p not in procs:
            procs.append(p)
    own = app_pids(q)  # найдены по скрипту из ярлыка — python такой программы закрыть можно
    procs = [p for p in procs if p.pid in own or (p.name() or "").lower() not in _NEVER_QUIT]
    for pid in own - {p.pid for p in procs}:
        try:
            procs.append(psutil.Process(pid))
        except psutil.NoSuchProcess:
            pass
    if not procs:
        return f"Программа «{name}» не запущена."
    try:
        busy = any(ch.name() in BUSY_CHILDREN for p in procs for ch in p.children(recursive=True))
    except psutil.Error:
        busy = False
    if busy:
        return f"«{name}» сейчас сканирует, не закрываю: пачка страниц пропадёт. Закрою, когда сканер остановится."
    for p in procs:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _gone, alive = psutil.wait_procs(procs, timeout=timeout)
    for p in alive:
        p.kill()
    return f"{name} полностью закрыт."


@tool("quit_app", "Fully quit an application, including from the system tray (closing the window may leave it running). "
      "restart=true launches it again afterwards — use for «перезапусти X».",
      {"name": {"type": "string"}, "restart": {"type": "boolean"}}, ("name",), effect=True)
def t_quit_app(ctx, name: str, restart: bool = False):
    was = find_window(name) if restart else None  # перезапущенная программа остаётся на своём столе
    done = quit_app(name)
    if restart and (done.endswith("закрыт.") or "не запущена" in done):
        time.sleep(0.5)
        return done + " " + t_open_app(ctx, name, was["workspace"]["id"] if was else 0)
    return done


def youtube_video(query: str) -> tuple[str, str]:
    """Первый ролик YouTube по запросу: (url, название)."""
    vid, _, title = _run(["yt-dlp", "--flat-playlist", "--print", "%(id)s\t%(title)s", f"ytsearch1:{query}"],
                         timeout=20).partition("\t")
    if not vid:
        raise RuntimeError(f"на YouTube ничего не нашлось по «{query}»")
    return f"https://www.youtube.com/watch?v={vid}", title


@tool("open_url", "Open a page for the owner when he asks to see it: in a separate browser of yours on its own workspace, "
      "without switching him there and without touching his browser; tell him which workspace. A non-URL opens a Google "
      "search. To read a page yourself use read_webpage instead. video=true: play a YouTube video by its title/query.",
      {"target": {"type": "string", "description": "URL or search query"},
       "video": {"type": "boolean", "description": "target is a YouTube video title to play"},
       "my_browser": {"type": "boolean", "description": "Only if he explicitly asks to open it in HIS browser"}},
      ("target",), effect=True)
def t_open_url(ctx, target: str, video: bool = False, my_browser: bool = False):
    is_url = re.match(r"^https?://", target) or re.match(r"^[\w-]+(\.[\w-]+)+(/\S*)?$", target)
    if not is_url and (video or "youtube" in active_window().lower()):  # на ютубе название — это ролик, не поиск Гугла
        url, title = youtube_video(target)
        return f"Включено видео: {title} ({url}){_open_page(ctx, url, my_browser)}"
    url = target if re.match(r"^https?://", target) else (
        "https://" + target if is_url else "https://www.google.com/search?q=" + quote_plus(target))
    return f"Открыто: {url}{_open_page(ctx, url, my_browser)}"


def _open_page(ctx, url: str, my_browser: bool) -> str:
    if my_browser:
        _xdg_open(url)
        return " в браузере владельца"
    return f" {desk(own_browser(url, ctx.settings.data_dir / 'browser'))}"


OWN_BROWSER = "jarvis-browser"
OWN_BROWSER_CDP = 9333  # фоновые задачи заполняют в нём формы через browser-use (BU_CDP_URL), не трогая фокус


def own_browser(url: str, profile: Path) -> int:
    """Страница для владельца — в отдельном браузере Джарвиса: 05.11 14:39 сайт открылся поверх его вкладки в Firefox."""
    running = next((c for c in hypr_json("clients") if c["class"] == OWN_BROWSER and c.get("mapped")), None)
    n = running["workspace"]["id"] if running else free_workspace()
    run_on_workspace(["chromium", f"--user-data-dir={profile}", f"--class={OWN_BROWSER}", "--no-first-run",
                      "--no-default-browser-check", f"--remote-debugging-port={OWN_BROWSER_CDP}", url], n)
    return n


def next_free_workspace(active: int, busy: set[int], last: int = 10) -> int:
    """Ближайший пустой стол после активного; заняты все — последний."""
    active = max(active, 0)
    for n in (*range(active + 1, last + 1), *range(1, active)):
        if n not in busy:
            return n
    return last


# Правило владельца (20.11): мешать нельзя, только пока он работает или играет. brain подставляет сюда
# «не трогал мышь и клавиатуру QUIET_AFTER с и не в игре»; видео в браузере Hyprland сам считает вводом.
QUIET_AFTER = 15.0
owner_idle: Callable[[], bool] = lambda: False


def owner_free(ws: dict) -> bool:
    """Окно можно открыть прямо у владельца: стол пустой или он отошёл и ничего не смотрит."""
    if not ws.get("windows"):
        return True
    if not owner_idle() or (active_client() or {}).get("fullscreen"):
        return False
    try:
        playing = media.playing_players()
    except Exception as e:  # playerctl завис — считаем, что видео идёт
        log.warning("плееры не узнать: %s", e)
        return False
    return all(p.lower().startswith("spotify") for p in playing)  # музыка не мешает, видео — да


def free_workspace() -> int:
    """Куда открыть окно: к владельцу, если он не занят (owner_free), иначе ближайший пустой стол."""
    active = hypr_json("activeworkspace")
    if owner_free(active):
        return active.get("id", 1)
    busy = {c["workspace"].get("id") for c in hypr_json("clients") if c.get("mapped")}
    return next_free_workspace(active.get("id", 1), busy)


def desk(n: int) -> str:
    """«на столе 5» или «на текущем столе 5»: модель должна знать, перед владельцем ли окно."""
    here = hypr_json("activeworkspace").get("id") == n
    return f"на {'текущем ' if here else ''}столе {n}"


def run_on_workspace(argv: list[str], workspace: int) -> None:
    """Запуск на другом столе: окно появляется там, фокус остаётся у владельца (проверено на Hyprland 0.57)."""
    cmd = shlex.join(["uwsm", "app", "--", *argv]).replace("\\", "\\\\").replace('"', '\\"')
    hypr_dispatch(f'hl.dsp.exec_cmd("{cmd}", {{ workspace = "{int(workspace)} silent" }})')


def active_client() -> dict | None:
    try:
        return hypr_json("activewindow") or None
    except Exception:
        return None


def window_frame(client: dict) -> bytes:
    """Снимок только этого окна: остальное на экране в кадр не попадает."""
    x, y = client["at"]
    w, h = client["size"]
    return subprocess.run(["grim", "-g", f"{x},{y} {w}x{h}", "-s", "0.6", "-t", "jpeg", "-q", "70", "-"],
                          capture_output=True, check=True, timeout=5).stdout


def _xdg_open(url: str) -> None:
    subprocess.Popen(["uwsm", "app", "--", "xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)


def hypr_json(what: str):
    return json.loads(_run(["hyprctl", "-j", what]))


def hypr_dispatch(lua: str) -> None:
    out = _run(["hyprctl", "dispatch", lua])
    if out and out.lower() != "ok":
        raise RuntimeError(out)


def active_window() -> str:
    try:
        w = hypr_json("activewindow")
        return f"{w.get('class', '')} — {w.get('title', '')}"[:120] if w else ""
    except Exception:
        return ""


def find_window(target: str) -> dict | None:
    """Окно по названию приложения или заголовку: сначала точный класс, потом часть класса, потом заголовок."""
    q = TRANSLIT.get(target.lower().strip(), target.lower().strip())
    if not q:
        return None
    cl = [c for c in hypr_json("clients") if c.get("mapped")]
    for test in (lambda c: c["class"].lower() == q,
                 lambda c: q in c["class"].lower() or c["class"].lower().split(".")[-1] in q,
                 lambda c: q in c["title"].lower()):
        hit = next((c for c in cl if test(c)), None)
        if hit:
            return hit
    pids = app_pids(q)
    return next((c for c in cl if c.get("pid") in pids), None) if pids else None


def _focus(c: dict) -> None:
    hypr_dispatch(f"hl.dsp.focus({{ workspace = {c['workspace']['id']} }})")
    try:
        hypr_dispatch(f'hl.dsp.focus({{ window = "address:{c["address"]}" }})')
    except RuntimeError:
        pass  # стол уже выбран — окно на нём видно


BROWSER = re.compile(rf"firefox|chrom|{OWN_BROWSER}", re.I)
TAB_KEYS = {"next": ["-k", "Page_Down"], "previous": ["-k", "Page_Up"], "close": ["w"], "new": ["t"],
            "reopen": ["-M", "shift", "t", "-m", "shift"]}
# щелчки колеса; за одно событие Firefox листает не дальше экрана (16.12: 300 щелчков — 720 точек), до края их нужно много
WHEEL = {"down": [-8], "up": [8], "bottom": [-8] * 60, "top": [8] * 60}


def tab(action: str) -> str:
    """Вкладка браузера, который сейчас впереди: next | previous | close | new | reopen. «ok» или почему не вышло."""
    if not BROWSER.search((active_client() or {}).get("class", "")):
        return "впереди не браузер"  # Ctrl+W в другой программе закроет не вкладку
    _run(["wtype", "-M", "ctrl", *TAB_KEYS[action], "-m", "ctrl"])
    return "ok"


def scroll(where: str) -> str:
    """Колесо мыши под курсором: down | up | bottom | top. Не клавишами: те двигают текст в поле ввода и видео на YouTube."""
    for clicks in WHEEL[where]:
        _run(["ydotool", "mousemove", "-w", "--", "0", str(clicks)])
    return "ok"


@tool("windows", "Window management. list: all windows. focus: switch the owner to an app (target=app name) or workspace "
      "(target=number) — only when he asks to be switched; close, close_tab, fullscreen — only on a direct request. "
      "close: close the window of app `target` (active window if empty) — this closes the WHOLE window. "
      "close_tab: close only the current browser tab (Ctrl+W), use it when the user says «вкладка». "
      "fullscreen: active window. move: move app `app` (or the active window) to workspace `target`.",
      {"action": {"type": "string", "enum": ["list", "focus", "close", "close_tab", "fullscreen", "move"]},
       "target": {"type": "string", "description": "App name or workspace number"},
       "app": {"type": "string", "description": "For move: which app to move"}},
      ("action",), effect=True)
def t_windows(ctx, action: str, target: str = "", app: str = ""):
    if action == "list":
        cl = hypr_json("clients")
        return "\n".join(f"стол {c['workspace']['name']}: {c['class']} — {c['title'][:60]}" for c in cl if c.get("mapped")) or "Окон нет."
    if action == "close_tab":
        if target:
            c = find_window(target)
            if not c:
                return f"Окно «{target}» не найдено."
            _focus(c)
            time.sleep(0.15)
        result = tab("close")
        return "Вкладка закрыта." if result == "ok" else f"Вкладка не закрыта: {result}."
    if action == "close":
        if target:
            c = find_window(target)
            if not c:
                return f"Окно «{target}» не найдено — ничего не закрыто."
            hypr_dispatch(f'hl.dsp.window.close({{ window = "address:{c["address"]}" }})')
            return f"Закрыто: {c['class']}."
        hypr_dispatch("hl.dsp.window.close()")
        return f"Закрыто активное окно."
    if action == "fullscreen":
        hypr_dispatch("hl.dsp.window.fullscreen()")
        return "Готово."
    if action == "move":
        if not target.isdigit():
            raise ValueError("target — номер стола; какое окно двигать — в app")
        c = find_window(app) if app else active_client()
        if not c or not c.get("address"):
            return f"Окно «{app}» не найдено."
        hypr_dispatch(f'hl.dsp.window.move({{ workspace = "{int(target)}", follow = false, window = "address:{c["address"]}" }})')
        return f"Перенесено на стол {target}."
    if action == "focus":
        if target.isdigit():
            hypr_dispatch(f"hl.dsp.focus({{ workspace = {int(target)} }})")
            return f"Стол {target}."
        c = find_window(target)
        if not c:
            return f"Окно «{target}» не найдено."
        _focus(c)
        return f"Переключился на {c['class']} (стол {c['workspace']['name']})."
    raise ValueError(f"неизвестное действие {action}")


# ── звук, музыка, экран ───────────────────────────────────────────────────────

def volume_get() -> int:
    out = _run(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"])
    m = re.search(r"([\d.]+)", out)
    return round(float(m.group(1)) * 100) if m else -1


def sound_off() -> bool:
    """Звук на ПК выключен: вывод заглушён или громкость на нуле — сказанное вслух никто не услышит."""
    try:
        out = _run(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"])
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return False
    m = re.search(r"([\d.]+)", out)
    return "MUTED" in out or (m is not None and float(m.group(1)) < 0.02)


def volume_set(action: str, value: int | None = None) -> str:
    sink = "@DEFAULT_AUDIO_SINK@"
    if action == "mute":
        _run(["wpctl", "set-mute", sink, "1"])
        return "Звук выключен."
    if action == "unmute":
        _run(["wpctl", "set-mute", sink, "0"])
        return f"Звук включён, громкость {volume_get()}%."
    if action == "set":
        if value is None:
            raise ValueError("нужно значение 0–100")
        _run(["wpctl", "set-volume", "-l", "1.0", sink, f"{max(0, min(100, int(value)))}%"])
    elif action in ("up", "down"):
        step = int(value or 10)
        _run(["wpctl", "set-volume", "-l", "1.0", sink, f"{step}%{'+' if action == 'up' else '-'}"])
    else:
        raise ValueError(f"неизвестное действие {action}")
    _run(["wpctl", "set-mute", sink, "0"])
    return f"Громкость {volume_get()}%."


def _sinks() -> list[dict]:
    return [s for s in json.loads(_run(["pactl", "-f", "json", "list", "sinks"]))
            if any(p.get("availability") != "not available" for p in s.get("ports") or [{}])]


def sink_label(s: dict) -> str:
    """Человеческое имя выхода: «Bluetooth-наушники Sony WH-1000XM5», «проводные наушники», «HDMI»."""
    name, desc = s["name"], s.get("description") or s["name"]
    port = str(s.get("active_port") or "").lower()
    if name.startswith("bluez_"):
        return f"Bluetooth-наушники {desc}"
    if "headphone" in port or "headphone" in name.lower():
        return "проводные наушники (разъём)"
    if "speaker" in port or "speaker" in name.lower():
        return "динамики ноутбука"
    if "hdmi" in name.lower() or "displayport" in desc.lower():
        return "HDMI (монитор или телевизор)"
    return desc


def current_output() -> str:
    cur = _run(["pactl", "get-default-sink"])
    return next((sink_label(s) for s in _sinks() if s["name"] == cur), "")


def _bt_audio_devices() -> list[tuple[str, str]]:
    """Спаренные Bluetooth-устройства со звуком: [(MAC, имя)]."""
    out = []
    for line in _run(["bluetoothctl", "devices", "Paired"]).splitlines():
        parts = line.split(" ", 2)
        if len(parts) == 3 and parts[0] == "Device":
            info = _run(["bluetoothctl", "info", parts[1]])
            if re.search(r"Icon: audio|UUID: Audio Sink|UUID: Headset", info):
                out.append((parts[1], parts[2]))
    return out


def _bt_connect(target: str) -> dict | None:
    """Подключает спаренные Bluetooth-наушники (по имени из target или первые) и ждёт их звуковой выход."""
    devices = _bt_audio_devices()
    words = [w for w in re.findall(r"\w+", target.lower()) if len(w) > 2]
    dev = next((d for d in devices if any(w in d[1].lower() for w in words)), devices[0] if devices else None)
    if not dev:
        return None
    subprocess.run(["bluetoothctl", "connect", dev[0]], capture_output=True, text=True, timeout=20)
    mac = dev[0].replace(":", "_")
    for _ in range(16):  # профиль A2DP появляется через 1–4 с после подключения
        hit = next((s for s in _sinks() if mac in s["name"]), None)
        if hit:
            return hit
        time.sleep(0.5)
    return None


SINK_ALIASES = {"динамик": ["speaker", "динамик"],
                "блютуз": ["bluez"], "bluetooth": ["bluez"], "беспровод": ["bluez"],
                "провод": ["headphone"], "разъ": ["headphone"], "наушник": ["bluez", "headphone"],
                "hdmi": ["hdmi"], "монитор": ["hdmi", "displayport"], "телевизор": ["hdmi"]}
WANTS_BT = ("блютуз", "bluetooth", "беспровод")


@tool("audio_output", "Audio output device. list: outputs and the current one, plus paired Bluetooth headphones. "
      "set: switch output (target in the owner's words: «динамики», «колонка», «наушники», «блютуз-наушники», «проводные», «HDMI») "
      "— Bluetooth headphones get connected first if needed — and move playing sound there. «колонка» is the speaker "
      "in the hall: only music plays there (Spotify and your own player), everything else stays at the computer. "
      "Music also goes there by itself when the owner leaves the computer, and comes back with him.",
      {"action": {"type": "string", "enum": ["list", "set"]}, "target": {"type": "string"}}, ("action",), effect=True)
def t_audio_output(ctx, action: str, target: str = ""):
    sinks, cur = _sinks(), _run(["pactl", "get-default-sink"])
    label = lambda s: sink_label(s) + (" — сейчас" if s["name"] == cur else "")
    if action == "list" or not target:
        listed = "Выходы: " + "; ".join(label(s) for s in sinks)
        try:
            idle = [n for m, n in _bt_audio_devices() if not any(m.replace(":", "_") in s["name"] for s in sinks)]
        except Exception:
            idle = []
        return listed + (f". Спарены, но не подключены: {', '.join(idle)}" if idle else "")
    t = target.lower()
    if "колонк" in t:
        return "Музыка играет на колонке, остальной звук — у компьютера." if outputs.router.pin(True) \
            else "Колонка не на связи: выключена или не подключена к телефону. Звук оставил где был."
    keys = [t]
    for k, v in SINK_ALIASES.items():
        if k in t:
            keys += v
    want_bt = any(w in t for w in WANTS_BT)
    name = outputs.router.jack("Speaker") if "динамик" in t else \
        outputs.router.headphones(bluetooth="провод" not in t and "разъ" not in t) if "наушник" in t and not want_bt else ""
    sinks = _sinks()  # у наушников и динамиков ноутбука разные профили карты: нужный выход мог появиться только что
    hit = next((s for s in sinks if s["name"] == name), None) or next((s for k in keys for s in sinks
                if k in (s["name"] + " " + (s.get("description") or "") + " " + str(s.get("active_port"))).lower()), None)
    if (hit is None or not hit["name"].startswith("bluez_")) and (want_bt or hit is None):
        try:
            hit = _bt_connect(target) or hit
        except Exception as e:
            log.warning("bluetooth: %s", e)
    if not hit:
        return f"Выхода «{target}» нет и Bluetooth-наушники не подключились. Доступны: " + "; ".join(label(s) for s in sinks)
    outputs.router.use(hit["name"])
    return f"Звук переведён на: {sink_label(hit)}."


@tool("volume", "System volume.", {"action": {"type": "string", "enum": ["set", "up", "down", "mute", "unmute", "get"]},
                                      "value": {"type": "integer", "description": "Percent for set, step for up/down"}},
      ("action",), effect=True)
def t_volume(ctx, action: str, value: int | None = None):
    return f"Громкость {volume_get()}%." if action == "get" else volume_set(action, value)


@tool("brightness", "Screen brightness.", {"value": {"type": "string", "description": "e.g. 60, +10, -10"}}, ("value",), effect=True)
def t_brightness(ctx, value: str):
    v = value.strip().replace("%", "")
    arg = f"{v[1:]}%+" if v.startswith("+") else f"{v[1:]}%-" if v.startswith("-") else f"{int(v)}%"
    _run(["brightnessctl", "set", arg])
    cur, mx = int(_run(["brightnessctl", "get"])), int(_run(["brightnessctl", "max"]))
    return f"Яркость {round(cur * 100 / mx)}%."


# ── свет ──────────────────────────────────────────────────────────────────────

LIGHT_MODES = ("white", "color", "rainbow")
LIGHT_SILENT = "лампа не ответила: видимо, выключена выключателем или компьютер не дома"


def _lighting():
    """bulb и settings из deskglow (github.com/yabogsegodnia/deskglow): Джарвис меняет те же настройки, что его
    панель и страница на телефоне, поэтому они не перебивают друг друга; радугу и смены ведёт служба deskglow-bulb."""
    try:
        from deskglow import bulb, settings
    except ImportError:
        raise ValueError("свет не настроен: нужен пакет deskglow") from None
    return bulb, settings


def light_state(b: dict) -> str:
    if not b["on"]:
        return "Свет выключен."
    how = (f"белый {b['temp']} K" if b["mode"] == "white" else f"цвет {b['color']}" if b["mode"] == "color"
           else "радуга вместе с подсветкой стола")
    sun = " по солнцу" if b.get("auto") else ""
    return f"Свет включён: {how}, яркость{sun} {round(b['brightness'] * 100)}%."


def light_set(on=None, mode=None, brightness=None, temp=None, color=None, auto=None) -> tuple[dict, bool]:
    """Меняет лампу и сразу шлёт ей: «включи свет» должен сработать, даже если в настройках он и так включён
    (лампу могли выключить приложением WiZ). brightness — проценты или шаг: 60, "+20", "-20".
    Любая настройка, кроме on=False и auto, включает свет. auto: яркость по солнцу, сама лампа включится
    на закате; заданная яркость это выключает. → (настройки лампы с яркостью, что горит сейчас, ответила ли лампа)."""
    bulb, rc = _lighting()
    cfg = rc.load()
    if color is not None:
        color = str(color).strip().lower()
        if rc.parse_color(color) is None:
            raise ValueError(f"цвет нужен как #rrggbb, а пришло {color!r}")
        mode = mode or "color"
    if temp is not None:
        try:
            temp = round(float(temp))
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"температура белого нужна в кельвинах, а пришло {temp!r}") from None
        mode = mode or "white"
    if mode is not None and mode not in LIGHT_MODES:
        raise ValueError(f"нет режима {mode!r}")
    if brightness is not None:
        v = str(brightness).strip().removesuffix("%").strip()
        if not re.fullmatch(r"[+-]?\d{1,3}", v):
            raise ValueError(f"яркость нужна в процентах или шагом (60, +20, -20), а пришло {brightness!r}")
        pct = round(rc.bulb_brightness(cfg) * 100) + int(v) if v.startswith(("+", "-")) else int(v)
        brightness = min(100, max(10, pct)) / 100  # WiZ гаснет не ниже 10%
    changes = {"mode": mode, "temp": temp, "color": color, "brightness": brightness}
    for key, value in changes.items():
        if value is not None:
            rc.change(cfg, "bulb", key, value)
    if on is None and any(v is not None for v in changes.values()):
        on = True
    if auto is not None:
        rc.change(cfg, "bulb", "auto", auto is True or str(auto).strip().lower() in ("true", "1", "on", "yes", "да"))
    if on is not None:
        rc.change(cfg, "bulb", "on", on if isinstance(on, bool) else str(on).strip().lower() in ("true", "1", "on", "yes", "да"))
    rc.save(cfg)
    return dict(cfg["bulb"], brightness=rc.bulb_brightness(cfg)), bulb.apply(cfg)


@tool("light", "Room light: the Philips WiZ bulb. Any setting turns it on. brightness: percent or a step "
      "(60, +20, -20); temp: white in kelvin, 2200 warm … 6500 cold (2700 cosy, 4000 neutral); color: #rrggbb; "
      "mode rainbow: slowly cycles in sync with the desk lighting. auto=true («свет по солнцу»): brightness "
      "follows the sky, dim at sunset, brighter as it gets dark; the lamp turns itself on at sunset; any "
      "brightness ends it. No arguments: current state.",
      {"on": {"type": "boolean"}, "mode": {"type": "string", "enum": list(LIGHT_MODES)},
       "brightness": {"type": "string"}, "temp": {"type": "integer"}, "color": {"type": "string"},
       "auto": {"type": "boolean"}}, effect=True)
def t_light(ctx, on=None, mode=None, brightness=None, temp=None, color=None, auto=None):
    if all(v is None for v in (on, mode, brightness, temp, color, auto)):
        try:
            bulb, rc = _lighting()
        except ValueError as e:
            return f"Ошибка: {e}"
        silent = bulb.reachable() is False
        cfg = rc.load()
        return light_state(dict(cfg["bulb"], brightness=rc.bulb_brightness(cfg))) + (f" Но {LIGHT_SILENT}." if silent else "")
    try:
        b, ok = light_set(on, mode, brightness, temp, color, auto)
    except ValueError as e:
        return f"Ошибка: {e}"
    return light_state(b) if ok else f"Настройку сохранил, но {LIGHT_SILENT}. {light_state(b)}"


@tool("play_music", "Play a song/artist from YouTube Music in the background without a window (uncensored "
      "originals; other players like Spotify get paused). video=true — a YouTube video with a window. "
      "artist=true — the artist's tracks one after another, most popular first («все треки X», «популярное X», "
      "«включи X», «что-нибудь из X», «какой-нибудь трек X», «альбом X» when X is a performer); query is then only the "
      "artist's name in its real spelling: speech recognition garbles Latin names, restore the one you know. "
      "Once it plays, say nothing more: the music is the answer, and words after the sound starts are muted.",
      {"query": {"type": "string", "description": "Artist and track, genre or URL"}, "video": {"type": "boolean"},
       "artist": {"type": "boolean"}}, ("query",), effect=True)
def t_play_music(ctx, query: str, video: bool = False, artist: bool = False):
    paused = media.pause_others()
    title = media.play(query, video, place=lambda argv: run_on_workspace(argv, free_workspace()), artist=artist)
    if title.startswith("Ошибка"):
        media.resume_players(paused)
        return title
    where = "YouTube с окном" if video else "YouTube Music в фоне, без окна"
    note = f"; поставлены на паузу: {', '.join(media.PLAYER_NAMES.get(n.split('.')[0], n) for n in paused)}" if paused else ""
    return f"Играет с {where}: {title or 'загружается'}{note}"


@tool("media", "Control current playback in any player.",
      {"action": {"type": "string", "enum": ["pause", "resume", "toggle", "next", "previous", "stop", "status"]}}, ("action",), effect=True)
def t_media(ctx, action: str):
    if action == "status":
        return media.now_playing() or "Ничего не играет."
    return media.control(action)


# ── система ───────────────────────────────────────────────────────────────────

def battery() -> tuple[int, bool] | None:
    import psutil

    b = psutil.sensors_battery()
    return (round(b.percent), bool(b.power_plugged)) if b else None


def cpu_temp() -> float | None:
    import psutil

    temps = psutil.sensors_temperatures()
    for key in ("coretemp", "k10temp", "acpitz", "x86_pkg_temp"):
        if temps.get(key):
            return max(t.current for t in temps[key])
    return None


@tool("system_status", "Computer health: CPU, RAM, temperature, laptop and wireless mouse battery, disk, uptime, top processes.")
def t_system_status(ctx):
    import psutil

    vm = psutil.virtual_memory()
    du = shutil.disk_usage(Path.home())
    lines = [f"CPU {psutil.cpu_percent(interval=0.3):.0f}%, RAM {vm.percent:.0f}% ({vm.used / 2**30:.1f} из {vm.total / 2**30:.0f} ГБ)",
             f"диск: свободно {du.free / 2**30:.0f} ГБ из {du.total / 2**30:.0f}"]
    t = cpu_temp()
    if t:
        lines.append(f"температура CPU {t:.0f}°C")
    b = battery()
    if b:
        lines.append(f"батарея ноутбука {b[0]}%{' (заряжается)' if b[1] else ''}")
    if m := mouse.battery_line():
        lines.append(m)
    up = time.time() - psutil.boot_time()
    lines.append(f"работает {int(up // 3600)} ч {int(up % 3600 // 60)} мин")
    procs = sorted(psutil.process_iter(["name", "memory_info"]), key=lambda p: p.info["memory_info"].rss if p.info["memory_info"] else 0, reverse=True)[:4]
    lines.append("больше всего памяти: " + ", ".join(f"{p.info['name']} {p.info['memory_info'].rss / 2**20:.0f} МБ" for p in procs))
    return "\n".join(lines)


@tool("power", "Power/session. lock runs immediately; suspend/reboot/shutdown/logout need confirmed=true: set it when the owner directly asked for this action (or said yes).",
      {"action": {"type": "string", "enum": ["lock", "suspend", "reboot", "shutdown", "logout"]},
       "confirmed": {"type": "boolean"}}, ("action",), effect=True)
def t_power(ctx, action: str, confirmed: bool = False):
    if action == "lock":
        _run(["loginctl", "lock-session"])
        return "Экран заблокирован."
    if not confirmed:
        return "Не выполнено: нужно подтверждение пользователя."
    cmds = {"suspend": ["systemctl", "suspend"], "reboot": ["systemctl", "reboot"],
            "shutdown": ["systemctl", "poweroff"], "logout": ["uwsm", "stop"]}
    threading.Timer(2.5, lambda: subprocess.Popen(cmds[action])).start()  # успеть договорить
    return f"Выполняю: {action} через пару секунд."


# ── ввод, буфер, экран ────────────────────────────────────────────────────────

@tool("type_text", "Type text into the active window. Only when the owner explicitly asks you to type something: "
      "keystrokes go to whatever he is doing right now.", {"text": {"type": "string"}}, ("text",), effect=True)
def t_type_text(ctx, text: str):
    _run(["wtype", "--", text], timeout=20)
    return "Напечатано."


@tool("clipboard", "Read or write the owner's clipboard. Only when he asks or needs the exact text: it replaces what he copied.",
      {"action": {"type": "string", "enum": ["get", "set"]}, "text": {"type": "string"}}, ("action",), effect=True)
def t_clipboard(ctx, action: str, text: str = ""):
    if action == "get":
        r = subprocess.run(["wl-paste", "--no-newline", "--type", "text"], capture_output=True, text=True, timeout=3)
        return r.stdout[:4000] if r.returncode == 0 else "Буфер пуст или там не текст."
    subprocess.run(["wl-copy", "--", text], check=True, timeout=3)
    return "Скопировано в буфер."


@tool("look_at_screen", "Look at the owner's screen and answer a question about it. Only when he asks about what is on "
      "his screen: the picture leaves the computer. For anything else use other tools.",
      {"question": {"type": "string"}}, ("question",))
def t_look_at_screen(ctx, question: str):
    if not os.environ.get("GEMINI_API_KEY"):
        return "Зрение недоступно: нет ключа Gemini."
    png = subprocess.run(["grim", "-t", "jpeg", "-q", "80", "-"], capture_output=True, check=True, timeout=5).stdout
    return ask_vision(ctx.settings, png, f"Активное окно: {active_window()}. Вопрос пользователя о его экране: {question}\n"
                                         "Ответь по-русски, конкретно и кратко, только по делу.")


def ask_vision(settings, image: bytes, prompt: str) -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("нет ключа Gemini")
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(image).decode()}}]}]}
    last = None
    models = list(dict.fromkeys((settings.vision_model, settings.gemini_model)))
    deadline = time.monotonic() + 20  # общий на обе попытки; первая не дольше 12 с, если есть вторая
    for i, model in enumerate(models):
        left = deadline - time.monotonic()
        if i and left < 3:
            break
        wait = min(12, left) if i + 1 < len(models) else left
        body["model"] = model
        try:
            r = httpx.post("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", json=body,
                           headers={"Authorization": f"Bearer {key}"}, timeout=wait)
        except httpx.TimeoutException:
            last = f"{model}: нет ответа за {wait:.0f} с"
            log.warning("зрение: %s", last)
            continue
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"]
        last = f"HTTP {r.status_code}: {r.text[:200]}"
    raise RuntimeError(f"зрение: {last}")


@tool("screen_time", "How long the owner has been at the computer and in games, and the break reminders. status: totals for "
      "today and the current sitting. snooze: no reminders for `minutes` (0 — until tomorrow morning), e.g. after «ещё одну "
      "катку» about 45. limit: remind after `minutes` of continuous play (0 turns game reminders off).",
      {"action": {"type": "string", "enum": ["status", "snooze", "limit"]}, "minutes": {"type": "integer"}}, ("action",))
def t_screen_time(ctx, action: str = "status", minutes: int = 0):
    a = ctx.activity
    if action == "snooze":
        return a.snooze(int(minutes))
    if action == "limit":
        return a.set_limit(int(minutes))
    return a.status()


# ── время: таймеры и напоминания ──────────────────────────────────────────────

@tool("set_timer", "Start a countdown timer in seconds.",
      {"seconds": {"type": "integer"}, "label": {"type": "string", "description": "What it is for"}}, ("seconds",))
def t_set_timer(ctx, seconds: int, label: str = ""):
    if seconds <= 0:
        raise ValueError("время должно быть положительным")
    due = time.time() + int(seconds)
    ctx.memory.add_reminder(due, label or "таймер", "timer")
    ctx.wake_scheduler()
    return f"Таймер на {_human_duration(seconds)} поставлен (сработает в {dt.datetime.fromtimestamp(due):%H:%M:%S})."


@tool("set_reminder", "Reminder at a local time, at = 'YYYY-MM-DDTHH:MM'.",
      {"at": {"type": "string"}, "text": {"type": "string", "description": "What to remind about"}}, ("at", "text"))
def t_set_reminder(ctx, at: str, text: str):
    when = dt.datetime.fromisoformat(at)
    if when.tzinfo:
        when = when.astimezone().replace(tzinfo=None)
    if when <= dt.datetime.now():
        raise ValueError(f"время {when:%d.%m %H:%M} уже прошло")
    ctx.memory.add_reminder(when.timestamp(), text, "reminder")
    ctx.wake_scheduler()
    return f"Напомню {when:%d.%m в %H:%M}: {text}"


@tool("reminders", "List or cancel timers/reminders (query = words from the text, or 'все').",
      {"action": {"type": "string", "enum": ["list", "cancel"]}, "query": {"type": "string"}}, ("action",))
def t_reminders(ctx, action: str, query: str = ""):
    if action == "cancel":
        return f"Отменено: {ctx.memory.cancel_reminders(query or 'все')}."
    rows = ctx.memory.pending_reminders()
    if not rows:
        return "Ничего не запланировано."
    now = time.time()
    return "\n".join(f"{'таймер' if k == 'timer' else 'напоминание'} «{t}»: "
                     f"{dt.datetime.fromtimestamp(d):%d.%m %H:%M:%S} (через {_human_duration(d - now)})" for _, d, t, k in rows)


@tool("stopwatch", "Stopwatch counting up from now: start («засеки», «сколько я играю»), status («сколько прошло»), "
      "stop (says the time and resets). A countdown is set_timer.",
      {"action": {"type": "string", "enum": ["start", "status", "stop"]},
       "label": {"type": "string", "description": "What is being timed"}}, ("action",))
def t_stopwatch(ctx, action: str, label: str = ""):
    f = ctx.settings.data_dir / "stopwatch.json"  # в файле: переживает перезапуск Джарвиса
    cur = json.loads(f.read_text()) if f.exists() else None
    if action == "start":
        f.write_text(json.dumps({"at": time.time(), "label": label}, ensure_ascii=False))
        was = f" Прошлый шёл {_human_duration(time.time() - cur['at'])}." if cur else ""
        return f"Секундомер пошёл в {dt.datetime.now():%H:%M}.{was}"
    if not cur:
        return "Секундомер не запущен."
    took, what = _human_duration(time.time() - cur["at"]), f" «{cur['label']}»" if cur.get("label") else ""
    if action == "stop":
        f.unlink()
        return f"Секундомер{what} остановлен: {took}."
    return f"Секундомер{what} идёт {took}, с {dt.datetime.fromtimestamp(cur['at']):%H:%M}."


def _human_duration(sec: float) -> str:
    sec = int(round(sec))
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    parts = [f"{h} ч" if h else "", f"{m} мин" if m else "", f"{s} с" if s and not h else ""]
    return " ".join(p for p in parts if p) or "0 с"


# ── память ────────────────────────────────────────────────────────────────────

@tool("remember", "Store a long-term fact about the user (preferences, people, plans). Short, third person, in Russian.", {"fact": {"type": "string"}}, ("fact",))
def t_remember(ctx, fact: str):
    return "Запомнено." if ctx.profile.remember(fact) else "Это уже записано."


@tool("recall", "Search ALL past conversations with the owner (any day), results of finished tasks and Claude's notes "
      "about the owner, his devices and projects: what was said, asked, decided or done earlier («что я говорил про…», "
      "«помнишь…», «чем кончилась задача…»). Keywords in Russian; notes are mostly English, add English words and names.",
      {"query": {"type": "string"}}, ("query",))
def t_recall(ctx, query: str):
    rows = ctx.memory.search(query)
    notes = search_notes(query)
    if not rows and not notes:
        return "Ни в разговорах, ни в заметках Claude ничего не нашлось. Если это про проекты или файлы — передай delegate."
    talk = [f"[{dt.datetime.fromtimestamp(ts):%d.%m %H:%M}] {'Владелец' if r == 'user' else 'Ты'}: {c[:300]}"
            for ts, r, c in rows]
    return "\n".join(talk + [f"Заметка Claude {n}" for n in notes])


@tool("forget", "Delete stored facts containing these words.", {"query": {"type": "string"}}, ("query",))
def t_forget(ctx, query: str):
    gone = ctx.profile.forget(query)
    return f"Забыто: {'; '.join(gone)}" if gone else "Такого не помню."


# ── делегирование ─────────────────────────────────────────────────────────────

@tool("delegate", "Hand a task to Claude Code, a full agent with no restrictions: files, memory, skills, the screen and your browser with the owner's logins (forms, mail, support tickets, sending): projects, code, files, search on disk, system settings, recall, email, calendar, deep research, anything you have no tool for. Use it instead of saying you cannot. Always runs in the background: the result is announced when done. While a task runs, another delegate call is added to that task, and one combined result is announced.",
      {"task": {"type": "string", "description": "Full task description with all context"},
       "quick": {"type": "boolean", "description": "true: a lookup or one small step (find a file, search the web and summarise, check mail or calendar, read a log) - goes to the faster model. false: writing or changing code, debugging, anything with several steps - goes to the strongest model"}},
      ("task", "quick"), effect=True)
def t_delegate(ctx, task: str, quick: bool = False, **_):
    return ctx.delegate(task, quick=bool(quick))


# ── самопочинка ───────────────────────────────────────────────────────────────

@tool("stop_tasks", "Stop all background Claude tasks right now and drop their additions: «отмени задачу», «хватит, "
      "закончили», «перестань это делать». Do not pass a cancellation to delegate as an addition: the task would go on.",
      effect=True)
def t_stop_tasks(ctx, **_):
    n = ctx.cancel_tasks()
    return f"Остановлено фоновых задач: {n}. Итога по ним не будет." if n else "Фоновых задач нет."


@tool("report_to_claude", "The owner is unhappy with how you behaved and asks to send the logs to Claude "
      "(«скинь логи Клоду», «передай Клоду», «пусть Клод починит»). Claude Code will read your recent log, fix your "
      "code, run tests and restart you; the result is announced by voice in a few minutes. "
      "Pass what went wrong in the owner's own words plus what you understood from this conversation.",
      {"complaint": {"type": "string", "description": "What went wrong, in Russian, concrete"}}, ("complaint",), effect=True)
def t_report_to_claude(ctx, complaint: str):
    script = Path(__file__).resolve().parent.parent / "bin" / "jarvis-fix"
    # отдельный юнит: Claude перезапустит Джарвиса, а починка должна дожить до конца
    subprocess.Popen(["systemd-run", "--user", "--collect", "--quiet", "--unit", f"jarvis-fix-{int(time.time())}",
                      str(script), complaint], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    return "Передано Клоду; он починит, перезапустит меня и сообщит итог голосом (обычно несколько минут)."
