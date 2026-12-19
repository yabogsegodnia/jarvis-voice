"""Разбор работы Джарвиса в цифрах: только чтение лога и истории разговоров.

Вход для ночного улучшения (bin/jarvis-improve); вручную — `jarvis review`.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
import statistics
import time
from collections import Counter
from pathlib import Path

from . import hearing

_LINE = re.compile(r"^(\d\d)\.(\d\d) (\d\d):(\d\d):(\d\d) (\S+) ([DIWE]) (.*)$")
_SOUND = re.compile(r"⏱ \S+: до первого звука (-?[\d.]+) с")
_WORD = re.compile(r"первое слово(?: \([^)]*\))? через ([\d.]+) с")  # в скобках — заполнитель или слово по инструменту
_CHECK = re.compile(r"🔎 (wake|barge): «(.*)» → (имя|стоп|нет)")
_HEARD = re.compile(r"📝 \[(\w+)\] «(.*)» \(")
_INVITE = re.compile(r"скажите, и я|назовите|если хотите|хотите,|если не получится|если не найд"
                     r"|могу (?:посмотреть|проверить|напечатать|поискать|выполнить)", re.I)
_COMPLAINT = re.compile(r"(?<!\w)(?:не так|не то|неправильно|зачем ты|заткнись|опять|не понял|не слышишь|короче|проще"
                        r"|слишком|длинно|ерунд|бред|туп|бесит|тормоз|долго|не надо|не нравится|ошибся|не работает)", re.I)
_LATIN = re.compile(r"[A-Za-z]{2,}")

LONG_ANSWER = 35         # слов: вслух это уже монолог
NAME_AGAIN_AFTER = 40.0  # с: снова позвали сразу после ответа — разговор не склеился
NEAR_NAME = 0.55         # отброшено, но похоже на имя: возможно, звали по-настоящему
# Что сравниваем с прошлым разбором: чем меньше, тем лучше
TRACKED = {"first_sound_median": "первый звук, медиана, с", "first_sound_p90": "первый звук, p90, с",
           "name_again_n": "снова звали сразу после ответа", "near_name_n": "отброшено, но похоже на имя",
           "false_wake": "позвали ошибочно (ответ — тишина)", "long_n": f"ответы длиннее {LONG_ANSWER} слов",
           "invites_n": "приглашения ответить", "latin_n": "ответы с латиницей", "complaints_n": "реплики с недовольством"}


def _when(m: re.Match, now: dt.datetime) -> dt.datetime:
    day, month, h, mi, s = (int(m.group(i)) for i in range(1, 6))
    t = dt.datetime(now.year, month, day, h, mi, s)
    return t.replace(year=now.year - 1) if t > now + dt.timedelta(days=1) else t  # в логе нет года


def _stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "median": None, "p90": None, "max": None}
    v = sorted(values)
    return {"n": len(v), "median": round(statistics.median(v), 2), "p90": round(v[int(len(v) * 0.9)] if len(v) > 1 else v[0], 2),
            "max": round(v[-1], 2)}


def _near_name(text: str) -> bool:
    return any(len(w) >= 4 and hearing._similar(w, "джарвис") >= NEAR_NAME for w in hearing.words(text))


def collect(lines: list[str], history: list[tuple[float, str, str]], since: dt.datetime, now: dt.datetime | None = None) -> dict:
    now = now or dt.datetime.now()
    sounds, firsts, silent = [], [], 0
    heard, checks, warnings = Counter(), Counter(), Counter()
    near, again, interrupts, last_answer = [], [], 0, None
    for line in lines:
        m = _LINE.match(line)
        if not m:
            continue
        t = _when(m, now)
        if t < since:
            continue
        level, msg = m.group(7), m.group(8)
        if level in "WE":
            warnings[re.sub(r"\d+(?:\.\d+)?", "N", msg)[:100]] += 1
        if s := _SOUND.search(msg):
            first = float(s.group(1))
            if first < 0:
                silent += 1
            else:
                sounds.append(first)
            last_answer = t
        elif w := _WORD.search(msg):
            firsts.append(float(w.group(1)))
        elif c := _CHECK.search(msg):
            kind, text, result = c.groups()
            checks[f"{kind}_{'да' if result != 'нет' else 'нет'}"] += 1
            if result == "нет" and kind == "wake" and _near_name(text):
                near.append(text)
        elif h := _HEARD.search(msg):
            heard[h.group(1)] += 1
            if h.group(1) == "wake" and last_answer and (t - last_answer).total_seconds() < NAME_AGAIN_AFTER:
                again.append(h.group(2))
        elif "✋" in msg:
            interrupts += 1

    counts, long_, invites, latin, complaints, before = [], [], [], [], [], ""
    for _ts, role, content in history:
        if role == "assistant":
            n = len(content.split())
            counts.append(n)
            for found, bucket in ((n > LONG_ANSWER, long_), (_INVITE.search(content), invites), (_LATIN.search(content), latin)):
                if found:
                    bucket.append(content[:220])
            before = content
        elif _COMPLAINT.search(content):
            complaints.append({"owner": content[:200], "before": before[:220]})
    fs = _stats(sounds)
    return {"turns": len(sounds) + silent, "silent": silent, "first_sound": fs, "first_word": _stats(firsts),
            "first_sound_median": fs["median"], "first_sound_p90": fs["p90"],
            "heard": dict(heard), "checks": dict(checks), "interrupts": interrupts,
            "name_again": again, "name_again_n": len(again), "near_name": near, "near_name_n": len(near),
            # разговор начат по имени, а модель ответила тишиной: имя послышалось
            "false_wake": silent if not heard.get("followup") else max(0, silent - heard["followup"]),
            "answer_words": _stats(counts), "long": long_, "long_n": len(long_), "invites": invites, "invites_n": len(invites),
            "latin": latin, "latin_n": len(latin), "complaints": complaints, "complaints_n": len(complaints),
            "warnings": warnings.most_common(10)}


def render(d: dict, prev: dict | None, lessons: list[str], history: list[tuple[float, str, str]]) -> str:
    out = ["# Разбор работы Джарвиса", "", "## Цифры",
           f"- Ходов: {d['turns']}, из них ответ-тишина: {d['silent']}. Услышано: {d['heard'] or 'ничего'}.",
           f"- Первый звук, с: {d['first_sound']}.", f"- Первое слово модели, с: {d['first_word']}.",
           f"- Длина ответа, слов: {d['answer_words']}.",
           f"- Проверки имени: {d['checks'] or 'нет'}. Перебиваний: {d['interrupts']}."]
    if prev:
        out += ["", "## С прошлого раза (меньше — лучше)"]
        for key, title in TRACKED.items():
            was, now_ = prev.get(key), d.get(key)
            if was is None or now_ is None:
                continue
            mark = "лучше" if now_ < was else "хуже" if now_ > was else "так же"
            out.append(f"- {title}: {was} → {now_} ({mark})")
    for title, items in (("Недовольство владельца", [f"«{c['owner']}» — после ответа «{c['before']}»" for c in d["complaints"]]),
                         ("Снова звали по имени сразу после ответа", d["name_again"]),
                         ("Отброшено, но похоже на имя (возможно, звали)", d["near_name"]),
                         (f"Ответы длиннее {LONG_ANSWER} слов", d["long"]), ("Приглашения ответить", d["invites"]),
                         ("Латиница в ответах", d["latin"]), ("Предупреждения и ошибки в логе", [f"{n} × {w}" for w, n in d["warnings"]]),
                         ("Уже выученные правила «Манера:»", lessons)):
        if items:
            out += ["", f"## {title}", *[f"- {i}" for i in items[:20]]]
    if history:
        out += ["", "## Разговоры"]
        for ts, role, content in history[-120:]:
            who = "Владелец" if role == "user" else "Джарвис"
            out.append(f"[{dt.datetime.fromtimestamp(ts):%d.%m %H:%M}] {who}: {content[:500]}")
    return "\n".join(out) + "\n"


def read_history(db: Path, since: float) -> list[tuple[float, str, str]]:
    if not db.exists():
        return []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return list(con.execute("SELECT ts, role, content FROM history WHERE ts >= ? ORDER BY id", (since,)))
    finally:
        con.close()


def cmd_review(args) -> int:
    """Код 3 — разговоров не было, разбирать нечего."""
    from .config import CONFIG_DIR, DATA_DIR
    from .profile import Profile

    since = args.since if args.since else time.time() - 86400
    log = DATA_DIR / "jarvis.log"
    lines = log.read_text(encoding="utf-8", errors="ignore").splitlines() if log.exists() else []
    history = read_history(DATA_DIR / "jarvis.db", since)
    d = collect(lines, history, dt.datetime.fromtimestamp(since))
    if not d["turns"] and not any(role == "user" for _, role, _c in history):
        print("Разговоров не было.")
        return 3
    prev = None
    if args.prev and Path(args.prev).exists():
        prev = json.loads(Path(args.prev).read_text(encoding="utf-8"))
    lessons = [f for f in Profile(CONFIG_DIR).facts() if f.startswith("Манера:")]
    print(render(d, prev, lessons, history), end="")
    if args.json:
        Path(args.json).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0
