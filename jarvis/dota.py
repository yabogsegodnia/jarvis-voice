"""Dota 2: мета по роли и гайд по герою (билд, прокачка, плейстайл) с Dota2ProTracker (матчи 7000+ MMR).

Страницы разбираются по видимому тексту и заголовкам. Dotabuff отвечает скрипту проверкой Cloudflare,
поэтому оттуда данных нет, только ссылка: её можно открыть владельцу на экране.
С 16.12.2026 так же закрыты и гайды Dota2ProTracker (мета открыта): тогда сборка считается по последним
про-матчам из OpenDota, это открытый API для программ (60 запросов в минуту без ключа).

Патч спрашиваем у самой Valve: в заголовках Dota2ProTracker 16.12 стоял 7.41f, хотя с 24.11 шёл 7.42a. Винрейт героя —
всегда с Dota2ProTracker, по роли, из тысяч матчей: «43% у Акса» 16.12 было долей побед в 191 про-матче за три патча.
"""
from __future__ import annotations

import collections
import difflib
import functools
import html
import logging
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

log = logging.getLogger("jarvis.dota")

SITE = "https://dota2protracker.com"
PATCHES = "https://www.dota2.com/datafeed/patchnoteslist?language=english"
DAY = 86400
META_DAYS = 8       # за столько дней Dota2ProTracker считает мету
META_SHARE = 0.01   # герой с меньшей долей матчей роли — не мета: у десятка мейнеров винрейт высокий на чём угодно
META_TOP = 10
ROLES = {"carry": 1, "mid": 2, "offlane": 3, "support": 4, "hard support": 5}
_BLOCK = r"(?i)</?(?:div|p|h[1-6]|li|ul|ol|section|article|table|tr|td|th|br|button|summary|details|nav)\b[^>]*>"


def _page(path: str) -> str:
    # язык явно английский: разбор идёт по английским заголовкам
    r = httpx.get(SITE + path, timeout=15, follow_redirects=True,
                  headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0",
                           "Accept-Language": "en"})
    r.raise_for_status()
    return r.text


def _lines(page: str, icons: bool = False) -> list[str]:
    """Видимый текст построчно; icons — подставить названия картинок (предметы и умения без подписи)."""
    page = re.sub(r"(?is)<(script|style|svg|noscript)\b.*?</\1>", "", page)
    if icons:
        page = re.sub(r'<img[^>]*\balt="([^"]+)"[^>]*>', r"[\1] ", page)
    text = html.unescape(re.sub(r"<[^>]+>", "", re.sub(_BLOCK, "\n", page)))
    return [s for s in (re.sub(r"\s+", " ", x).strip() for x in text.split("\n")) if s]


def _between(lines: list[str], start: str, *ends: str) -> list[str]:
    """Строки после заголовка start до первого из ends; нет start — пусто."""
    for i, s in enumerate(lines):
        if s.startswith(start):
            rest = lines[i + 1:]
            stop = next((j for j, x in enumerate(rest) if x.startswith(ends)), len(rest))
            return rest[:stop]
    return []


def _role(role: str) -> int:
    role = role.strip().lower()
    if role in ROLES:
        return ROLES[role]
    if role in "12345" and len(role) == 1:
        return int(role)
    raise ValueError(f"роль — одна из: {', '.join(ROLES)}")


def lookup(role: str = "", hero: str = "") -> str:
    pos = _role(role) if role else 0
    if not hero:
        if not pos:
            raise ValueError("нужна роль или герой")
        return _meta(pos)
    try:
        return _find_guide(hero, pos)
    except httpx.HTTPStatusError as e:
        log.info("гайды Dota2ProTracker закрыты (%s) — считаю по про-матчам OpenDota", e.response.status_code)
        return _pro_build(hero, pos)


def _slug(hero: str) -> str:
    return re.sub(r"[^a-z]+", "-", hero.lower().replace("'", "").replace("&", "and")).strip("-")


def _find_guide(hero: str, pos: int) -> str:
    guides: dict[str, list[int]] = {}
    for slug, p in re.findall(r'href="/guides/([a-z-]+)-pos(\d)"', _page("/guides")):
        if int(p) not in guides.setdefault(slug, []):
            guides[slug].append(int(p))
    if not guides:
        raise RuntimeError("Dota2ProTracker сменил вёрстку: список гайдов не найден")
    near = difflib.get_close_matches(_slug(hero), guides, n=1, cutoff=0.75)
    if not near:
        return f"Гайда по герою «{hero}» на Dota2ProTracker нет. Имя нужно полное, английское."
    slug = near[0]
    if pos and pos not in guides[slug]:
        names = ", ".join(n for n, p in ROLES.items() if p in guides[slug])
        return f"Гайда на {slug} для этой роли нет: так почти не играют. Есть для ролей: {names}."
    return _guide(slug, pos or guides[slug][0])


def _hour() -> int:
    return int(time.time() // 3600)


@functools.lru_cache(maxsize=1)
def _patches(hour: int) -> list[tuple[str, int]]:
    """[(номер, время выхода)], последний — текущий. hour — чтобы переспрашивать раз в час."""
    r = httpx.get(PATCHES, timeout=10)
    r.raise_for_status()
    now = time.time()
    return sorted(((p["patch_number"], p["patch_timestamp"]) for p in r.json()["patches"]
                   if p["patch_timestamp"] <= now), key=lambda p: p[1])


def _patch() -> list[tuple[str, int]]:
    """Текущий патч и начало его версии: [("7.42a", …), ("7.42", …)]. Пусто — Valve не ответила."""
    try:
        patches = _patches(_hour())
    except (httpx.HTTPError, ValueError, KeyError) as e:
        log.warning("номер патча не узнать: %s", e)
        return []
    if not patches:
        return []
    major = re.match(r"[\d.]+", patches[-1][0])[0]
    return [patches[-1], *[p for p in patches[:-1] if p[0] == major]]


def _day(ts: float) -> str:
    return time.strftime("%d.%m", time.localtime(ts))


_ROW = re.compile(r'\{hero_id:\d+,hero_name:"([^"]+)",npc:"[^"]*",position:"pos (\d)",mmr:\d+,[^{}]*?tier:(null|"\w"),'
                  r'[^{}]*?\bmatches:(\d+),[^{}]*?\bwins:(\d+),')


@functools.lru_cache(maxsize=8)
def _heroes(pos: int, hour: int) -> dict[str, tuple[int, float, str]]:
    """{герой: (матчей, доля побед, тир)} для роли: таблица лежит в данных страницы, на экране видны только первые семь.
    hour — час держим в памяти: после меты обычно спрашивают сборку на героя из неё."""
    rows = {m[1]: (int(m[4]), int(m[5]) / int(m[4]), m[3].strip('"').replace("null", ""))
            for m in _ROW.finditer(_page(f"/meta?position=pos%20{pos}")) if int(m[2]) == pos and int(m[4])}
    if not rows:
        raise RuntimeError("Dota2ProTracker сменил вёрстку: таблица меты не найдена")
    return rows


def _meta(pos: int) -> str:
    heroes = _heroes(pos, _hour())
    least = sum(n for n, _w, _t in heroes.values()) * META_SHARE
    best = sorted(((name, *h) for name, h in heroes.items() if h[0] >= least), key=lambda h: -h[2])[:META_TOP]
    patch, note = _patch(), ""
    if patch:
        number, since = patch[0]
        note = f", патч {number} (с {_day(since)})"
        if (days := (time.time() - since) / DAY) < META_DAYS:
            note += f"; он вышел {days:.0f} дн. назад, часть матчей сыграна ещё на прошлом"
    role = next(n for n, p in ROLES.items() if p == pos)
    return (f"Мета, {role}: самый высокий винрейт, игроки 7000+ MMR, последние {META_DAYS} дней{note}. "
            f"Только герои, у которых на этой роли не меньше {least:.0f} матчей. Источник Dota2ProTracker.\n"
            + "\n".join(f"{name}: {won:.1%} побед, {n} матчей" + (f", тир {tier}" if tier else "") for name, n, won, tier in best))


def _winrate(name: str, pos: int) -> str:
    try:
        n, won, _tier = _heroes(pos, _hour())[name]
    except (httpx.HTTPError, RuntimeError, KeyError) as e:
        log.warning("винрейта %s нет: %r", name, e)
        return "Винрейт героя сейчас не узнать: Dota2ProTracker не ответил"
    return f"Винрейт на этой роли: {won:.1%} в {n} матчах игроков 7000+ MMR за {META_DAYS} дней (Dota2ProTracker)"


def _guide(slug: str, pos: int) -> str:
    page = _page(f"/guides/{slug}-pos{pos}")
    text, icons = _lines(page), _lines(page, icons=True)

    rules = [b for a, b in zip(text, text[1:]) if re.fullmatch(r"Key rule \d", a)]
    core = _between(text, "Core items", "Also common", "Situational items")
    items = [f"{core[i - 1]} ({t}): {core[i + 1]}" for i, t in enumerate(core[:-1])
             if i and re.fullmatch(r"[\d–+-]+ min", t)]
    if not rules or not items:
        raise RuntimeError("Dota2ProTracker сменил вёрстку: в гайде не нашлись правила или предметы")

    start = " ".join(_between(_between(icons, "Item build", "Ability build"), "Start", "Core progression")[:1])
    start = ", ".join(f"{n} ×{c}" if c else n for n, c in re.findall(r"\[(.+?)\] ?(\d+)?", start))
    skills = [f"{m[2]} {m[1]}" for s in _between(icons, "Levels 1–10", "Talents")
              if (m := re.fullmatch(r"\[(.+?)\] (\d+)", s))]
    phases, phase = [], ""
    for s in text:
        if re.fullmatch(r"\d+(–\d+|\+) min", s):
            phase = s
        elif s.startswith(("Goal: ", "Spell & Farm Loop: ", "Win Condition: ", "Avoid: ")):
            phases.append(f"{phase}. {s}")
    lane = [s for s in _between(text, "In lane against", "Even lane", "Over the whole") if re.search(r"[+-][\d.]+%$", s)]
    throws = [s for s in _between(text, "Biggest ways games are thrown", "What winners do", "Next:")
              if not s.isdigit()]
    stats = [s for s in text if re.match(r"(D2PT Rating [A-Z]|Win rate [\d.]+%|Games [\d,]+)", s)][:3]
    title = next((s for s in text if s.startswith("How to play ")), slug)

    parts = [
        ("", [title, *stats, "источник Dota2ProTracker"]),
        ("Страницы", [f"{SITE}/guides/{slug}-pos{pos}", f"https://www.dotabuff.com/heroes/{slug}/guides"]),
        ("Стиль", _between(text, "How to play ", "Key rule")),
        ("Правила", rules),
        ("Старт", [start]),
        ("Предметы", items),
        ("Часто берут ещё", _between(text, "Also common", "Situational items")),
        ("Прокачка по уровням", [", ".join(skills)]),
        ("Таланты", _between(_between(text, "Ability build", "Game flow"), "Talents")),
        ("План игры", phases),
        ("Линия против (преимущество к 10-й минуте)", lane),
        ("Частые ошибки", throws),
    ]
    return "\n".join(f"{name}: {' | '.join(body)}".removeprefix(": ") for name, body in parts if any(body))


# ── запасной путь: последние про-матчи из OpenDota ────────────────────────────
OPENDOTA = "https://api.opendota.com/api"
SUPPORT_WARDS = 8   # столько вардов за матч ставит поддержка, кор — меньше
MIN_MATCHES = 10    # меньше (или меньше десятой части) — не роль, а случайность или ошибка разметки линий
_WHOLE = {"blink", "aghanims_shard"}  # готовые предметы, которые не собираются из частей
_SQL = """select pm.lane_role lane, pm.obs_placed + pm.sen_placed wards, pm.ability_upgrades_arr skills,
pm.purchase_log buys, m.start_time ts
from player_matches pm join matches m using(match_id)
where pm.hero_id = {} and pm.purchase_log is not null order by pm.match_id desc limit 200"""


def _api(path: str, **params):
    r = httpx.get(OPENDOTA + path, params=params, timeout=15)
    if r.status_code != 200:  # без адреса: в нём весь запрос, модель читает его как ответ
        raise RuntimeError(f"OpenDota сейчас не отвечает (код {r.status_code})")
    return r.json()


@functools.lru_cache(maxsize=1)
def _names() -> tuple[dict, dict, dict]:
    """Справочник на весь запуск: герой (слаг → id и имя), предметы, умения по id."""
    with ThreadPoolExecutor() as pool:
        heroes, items, ids, skills = pool.map(
            _api, ("/heroes", "/constants/items", "/constants/ability_ids", "/constants/abilities"))
    return ({_slug(h["localized_name"]): (h["id"], h["localized_name"]) for h in heroes}, items,
            {int(i): _title(skills.get(n, {}).get("dname")) or n for i, n in ids.items() if i.isdigit()})


def _title(name: str | None) -> str:
    return name if name and "{" not in name else ""  # «+{s:value} Damage» — шаблон без числа


def _played(row: dict) -> int:
    """Роль 1–5 по линии и вардам; 0 — не понять."""
    lane = row["lane"] if row["lane"] in (1, 2, 3) else 0
    if lane and (row["wards"] or 0) >= SUPPORT_WARDS:
        return 5 if lane == 1 else 4
    return lane


def _by_role(found: list[dict]) -> dict[int, list[dict]]:
    by_role = collections.defaultdict(list)
    for row in found:
        by_role[_played(row)].append(row)
    by_role.pop(0, None)
    enough = max(MIN_MATCHES, sum(map(len, by_role.values())) / 10)
    return {p: rows for p, rows in by_role.items() if len(rows) >= enough}


def _pro_build(hero: str, pos: int) -> str:
    heroes, items, skills = _names()
    near = difflib.get_close_matches(_slug(hero), heroes, n=1, cutoff=0.75)
    if not near:
        return f"Героя «{hero}» нет. Имя нужно полное, английское."
    hero_id, name = heroes[near[0]]
    found = _api("/explorer", sql=_SQL.format(int(hero_id))).get("rows") or []
    patch = _patch()
    for number, since in [*patch, ("", 0)]:  # текущий патч, вся его версия, всё что есть
        known = _by_role([r for r in found if r["ts"] >= since])
        if pos in known or known and not pos:
            break
    if not known:
        return f"Про-матчей на {name} слишком мало, сборку по ним не собрать."
    pos = pos or max(known, key=lambda p: len(known[p]))
    if pos not in known:
        names = ", ".join(n for n, p in ROLES.items() if p in known)
        return f"Про-матчей на {name} для этой роли почти нет: так не играют. Есть для ролей: {names}."
    rows = known[pos]
    total = len(rows)

    start, bought = collections.Counter(), collections.defaultdict(list)
    for row in rows:
        first: dict[str, int] = {}
        for buy in row["buys"]:
            first.setdefault(buy["key"], buy["time"])
        start.update(k for k, t in first.items() if t <= 0)
        for key, t in first.items():
            it = items.get(key, {})
            if (it.get("created") or key in _WHOLE) and (it.get("cost") or 0) >= 900:
                bought[key].append(t / 60)
    bought = {k: t for k, t in bought.items() if len(t) >= total * 0.15}
    # часть не называем, если её обычно и собирают дальше; Blink берут все, а улучшают к концу игры единицы
    parts = {c for k, t in bought.items() for c in items[k].get("components") or () if len(t) >= len(bought.get(c, ())) / 2}
    build = [f"{items[k]['dname']} {statistics.median(t):.0f} мин ({len(t) / total:.0%})"
             for k, t in sorted(bought.items(), key=lambda kv: statistics.median(kv[1])) if k not in parts]

    picks = [[skills.get(i, "") for i in row["skills"] or ()] for row in rows]
    order, same = [], [p[:10] for p in picks if len(p) >= 10 and all(p[:10])]
    while same and len(order) < 10:  # самый частый шаг среди матчей, где прокачка до него такая же
        order.append(collections.Counter(p[len(order)] for p in same).most_common(1)[0][0])
        same = [p for p in same if p[:len(order)] == order]
    talents = collections.Counter(s for p in picks for s in set(p) if s.startswith(("+", "-")))
    role = next(n for n, p in ROLES.items() if p == pos)
    oldest = _day(min(r["ts"] for r in rows))
    if not patch:
        when = f"патч не проверен, матчи с {oldest}"
    elif not number:
        when = f"сейчас патч {patch[0][0]}, но про-матчей на нём мало, сборка по матчам с {oldest}: может быть устаревшей"
    else:
        when = f"патч {number}, матчи с {oldest}" + (f"; на {patch[0][0]} их ещё мало" if number != patch[0][0] else "")
    slug = near[0]
    lines = [
        f"{name}, {role}, {when}. Сборка из {total} про-матчей, источник OpenDota",
        _winrate(name, pos),
        f"Страницы: {SITE}/guides/{slug}-pos{pos} | https://www.dotabuff.com/heroes/{slug}/guides",
        "Старт: " + ", ".join(items.get(k, {}).get("dname", k) for k, n in start.most_common(8) if n >= total * 0.3),
        "Предметы, когда куплен и в какой доле матчей: " + " | ".join(build),
        "Прокачка по уровням: " + ", ".join(f"{i} {s}" for i, s in enumerate(order, 1)),
        "Таланты: " + ", ".join(f"{s} ({n / total:.0%})" for s, n in talents.most_common(6) if n >= total * 0.25),
        "Стиля игры и плана на линию в этих данных нет.",
    ]
    return "\n".join(x for x in lines if x and not x.endswith(": "))  # раздел без данных не показываем
