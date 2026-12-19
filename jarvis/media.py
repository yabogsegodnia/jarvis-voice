"""Музыка без окон: mpv + yt-dlp в фоне, управление по JSON IPC. Остальные плееры — через playerctl.

Имя исполнителя приходит из распознавания русской речи: латинский ник часто слышится русскими или чужими словами,
и вместо исполнителя играет случайный ролик с похожими словами. Поэтому незнакомое имя сверяется по звучанию с теми,
кого владелец уже слушал (ARTISTS), а если не похож никто — play ничего не включает и говорит, что не нашёл.
"""
from __future__ import annotations

import json
import math
import os
import re
import socket
import subprocess
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path

from .outputs import PLAYER

SOCK = os.path.join(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"), "jarvis-mpv.sock")
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "jarvis" / "music"  # скачанные треки, имя — id
CACHE_MAX = 1 << 30  # байт: ~300 треков, старые уходят
ARTISTS = Path.home() / ".local" / "share" / "jarvis" / "artists.json"  # кого владелец слушал
PRELOAD = Path(__file__).with_name("preload.lua")
WATCH = "https://music.youtube.com/watch?v="


def ipc(cmd: list, timeout: float = 1.0):
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(timeout)
    try:
        s.connect(SOCK)
        s.sendall((json.dumps({"command": cmd}) + "\n").encode())
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
        for line in buf.splitlines():
            msg = json.loads(line)
            if "error" in msg:
                return msg.get("data") if msg["error"] == "success" else None
    except (OSError, json.JSONDecodeError):
        return None
    finally:
        s.close()


def mpv_running() -> bool:
    return ipc(["get_property", "pid"]) is not None


_VARIANTS = ("gay", "remix", "ремикс", "cover", "кавер", "nightcore", "speed", "slowed", "instrumental", "караоке",
             "karaoke", "8d", "bass boosted", "минус", "reverb")


_GAY = {"gay", "гей"}


def _tokens(text: str) -> set[str]:
    words = set(re.findall(r"\w+", text.lower().replace("ё", "е")))
    return words | _GAY if words & _GAY else words


def _match(query_words: set[str], text_words: set[str]) -> float:
    """Доля слов запроса, найденных в названии (длинные слова — по основе: «траве» ≈ «трава», и на слух)."""
    if not query_words:
        return 0.0

    sounds = {_sound(t) for t in text_words}

    def found(w):
        # «Скриллекс» ≈ «SKRILLEX»: модель пишет запрос кириллицей, YouTube — латиницей
        return (w in text_words or (len(w) >= 5 and any(t.startswith(w[:-2]) for t in text_words))
                or (len(_sound(w)) >= 3 and _sound(w) in sounds))
    return sum(found(w) for w in query_words) / len(query_words)


def _label(r: dict) -> str:
    return " ".join(a["name"] for a in r.get("artists") or [] if a.get("name")) + " " + r["title"]


def _has(variant: str, text: str) -> bool:
    """В тексте есть пометка версии, в любом алфавите: «ремикс» = «remix», «гей» = «gay»."""
    return variant in text.lower() or _match(set(variant.split()), _tokens(text)) == 1


def _youtube(query: str) -> list[dict]:
    """Обычный YouTube (yt-dlp): то, чего нет в YouTube Music, в виде строк её выдачи."""
    out = subprocess.run(["yt-dlp", "--flat-playlist", "--print", "%(id)s\t%(title)s\t%(channel)s\t%(view_count)s\t%(duration)s",
                          f"ytsearch8:{query}"], capture_output=True, text=True, timeout=20).stdout
    return [{"resultType": "video", "videoId": v, "title": t, "artists": [{"name": c}] if c != "NA" else [],
             "_views": int(n) if n.isdigit() else 0, "_seconds": float(d) if d != "NA" else 0}
            for v, t, c, n, d in (line.split("\t") for line in out.splitlines() if line.count("\t") == 4)]


def find_track(query: str) -> tuple[str, str] | None:
    """Трек на YouTube Music: (ссылка, «Исполнитель — Название»). Выбирается по совпадению названия с запросом:
    в каталоге треки бывают зацензурены («Тп на аме» вместо «фп ам»), а оригинал есть клипом. Ремиксы,
    каверы и ускоренные версии — только если их просили."""
    q = {w for w in _tokens(query) if len(w) >= 2}
    try:
        from ytmusicapi import YTMusic
        yt = YTMusic()
        rows = [r for r in yt.search(query, limit=10)
                if r.get("videoId") and r.get("resultType") in ("song", "video")][:8]
        # ремиксы в общую выдачу не попадают: сначала видео YouTube Music, потом обычный YouTube (18.12:
        # «Gay remix ASPHALT 8» есть только там); оттуда — почти полные совпадения, иначе чужой ремикс
        singers = []
        if not any(_match(q, _tokens(_label(r))) == 1 for r in rows):
            singers = [a.get("artist", "") for a in yt.search(query, filter="artists", limit=3)]
            rows += [r for r in yt.search(query, filter="videos", limit=10) + _youtube(query)
                     if r.get("videoId") and _match(q, _tokens(_label(r))) >= 0.75]
    except Exception:
        return None
    if not rows:
        return None
    asked = {v for v in _VARIANTS if _has(v, query)}
    # имя исполнителя в чужих заливах часто не пишут («Gay remix ASPHALT 8» — это Macan): оно весит мало
    singer = {w for w in q if any(_match({w}, _tokens(name)) for name in singers)}
    core = q - singer or q

    def score(i_r):
        i, r = i_r
        title = r["title"]
        words = _tokens(_label(r))
        s = 2 * _match(core, words) + 0.1 * _match(singer, words)
        s += 0.1 * math.log10(r.get("_views", 0) + 1) - (r.get("_seconds", 0) > 900)  # популярное; не «1 час»
        # версия, которую не просили, и просимая, которой нет («гей ремикс» — не любой ремикс)
        s -= 0.6 * sum(_has(v, title) != (v in asked) for v in _VARIANTS)
        s += 0.1 * (r["resultType"] == "song") - 0.02 * i  # равные — трек из каталога, потом выше в выдаче
        return s

    best = max(enumerate(rows), key=score)[1]
    artists = ", ".join(a["name"] for a in best.get("artists") or [] if a.get("name"))
    return WATCH + best["videoId"], (f"{artists} — " if artists else "") + best["title"]


def pause_others() -> list[str]:
    """Ставит на паузу остальные плееры (Spotify, браузер), чтобы не играли два трека сразу."""
    names = [n for n in playing_players() if n != "jarvis-mpv"]
    pause_players(names)
    return names


def find_artist(name: str) -> tuple[list[tuple[str, str]], str] | None:
    """Исполнитель на YouTube Music: ([(ссылка, название)] от самого популярного, имя). None — если среди
    найденных нет исполнителя, чьё имя целиком есть в запросе (23.11 вместо Серёги Пирата заиграл «Мой мир»)."""
    q = _tokens(name)
    try:
        from ytmusicapi import YTMusic
        yt = YTMusic()
        hits = [a for a in yt.search(name, filter="artists", limit=5)
                if a.get("browseId") and a.get("artist") and _match(_tokens(a["artist"]), q) == 1]
        if not hits:
            return None
        best = max(hits, key=lambda a: _match(q, _tokens(a["artist"])))
        songs = (yt.get_artist(best["browseId"]).get("songs") or {}).get("browseId") or ""
        rows = yt.get_playlist(songs.removeprefix("VL"), limit=100)["tracks"] if songs else []
    except Exception:
        return None
    tracks = [(WATCH + r["videoId"], r["title"]) for r in rows if r.get("videoId") and r.get("isAvailable") is not False]
    return (tracks, best["artist"]) if tracks else None


_LATIN = str.maketrans(dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                                "a b v g d e e j z i i k l m n o p r s t u f h ts ch sh sh _ i _ e u a".split())))


def _sound(name: str) -> str:
    """Остов имени на слух, одни согласные: «Скриллекс» и «skrillex» → skrlks."""
    s = name.lower().translate(_LATIN)
    for a, b in (("th", "z"), ("ph", "f"), ("ck", "k"), ("x", "ks"), ("q", "k"), ("w", "v")):
        s = s.replace(a, b)
    s = re.sub(r"c(?=[eiy])", "s", s).replace("ch", "4").replace("c", "k").replace("4", "ch")
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[^a-z0-9]|[aeiouy]", "", s))


def _known() -> list[str]:
    try:
        return json.loads(ARTISTS.read_text())
    except (OSError, ValueError):
        return []


_artists_lock = threading.Lock()


def _remember(artist: str) -> None:
    with _artists_lock:  # зовут разные потоки: разговор, мгновенные команды, фоновые задачи
        names = _known()
        if artist and artist not in names:
            ARTISTS.parent.mkdir(parents=True, exist_ok=True)
            tmp = ARTISTS.with_suffix(".tmp")
            tmp.write_text(json.dumps([*names, artist][-500:], ensure_ascii=False))
            tmp.replace(ARTISTS)  # читатель не застанет файл пустым


def _sounds_like(name: str) -> str:
    """Знакомый исполнитель, чьё имя звучит почти так же; короткие остовы («Баста» — bst) похожи на что угодно."""
    heard = _sound(name)
    if len(heard) < 4:
        return ""
    ratio, best = max(((SequenceMatcher(None, heard, _sound(n)).ratio(), n) for n in _known()), default=(0, ""))
    return best if ratio >= 0.75 else ""  # 16.12: верные 0.77–1.0, чужие до 0.67


def _no_artist(name: str) -> str:
    """Ответ модели вместо случайного трека."""
    track = find_track(name)
    return (f"Ошибка: исполнителя «{name}» на YouTube Music нет, ничего не включено. Скорее всего, имя расслышано неверно: "
            "латинские ники распознавание речи пишет русскими или чужими словами. "
            "Догадался, кто это, — вызови ещё раз с настоящим написанием; не догадался — скажи, какое имя услышал, и "
            "попроси назвать трек." + (f" Если это название песни, есть «{track[1]}»: тогда вызови без artist." if track else ""))


def _prune() -> None:
    """Папка с треками не больше CACHE_MAX: уходят скачанные раньше всех."""
    files = []
    for p in CACHE.iterdir():
        try:
            st = p.stat()
        except FileNotFoundError:  # прежний mpv ещё качает: «….part» как раз стал готовым файлом
            continue
        files.append((st.st_mtime, st.st_size, p))
    total = 0
    for _mtime, size, p in sorted(files, reverse=True):
        total += size
        if total > CACHE_MAX:
            p.unlink(missing_ok=True)


def play(query: str, video: bool = False, place=None, artist: bool = False) -> str:
    """place(argv) — запуск окна с видео на другом столе, чтобы не мешать владельцу. artist=True — треки
    исполнителя подряд, от самого популярного. Возвращает, что нашлось («Исполнитель — Трек»), а не ссылку,
    или «Ошибка: …» — тогда ничего не тронуто, прежняя музыка играет дальше."""
    found = by_artist = None
    if query.startswith(("http://", "https://")):
        tracks = [(query, "")]
    else:
        if artist and not video:
            by_artist = find_artist(query) or ((known := _sounds_like(query)) and find_artist(known)) or None
            if not by_artist:
                return _no_artist(query)
            _remember(by_artist[1])
        found = None if by_artist or video else find_track(query)
        tracks = by_artist[0] if by_artist else [found or (f"ytdl://ytsearch1:{query}", "")]
    stop()
    label = f"{by_artist[1]}: популярные треки по порядку" if by_artist else found[1] if found else ""
    args = ["mpv", f"--input-ipc-server={SOCK}", "--force-window=no", "--really-quiet",
            "--ytdl-format=bestaudio/best" if not video else "--ytdl-format=bestvideo[height<=1080]+bestaudio/best"]
    if video:
        targets = [tracks[0][0]]
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        _prune()
        args += ["--no-video", f"--audio-client-name={PLAYER}", f"--script={PRELOAD}", f"--script-opts=jarvis-cache={CACHE}"]
        targets = []
        for url, title in tracks:
            path = CACHE / url.removeprefix(WATCH)
            if title and url.startswith(WATCH):
                path.with_name(path.name + ".title").write_text(title)  # preload.lua: у файла из кэша названия нет
            title = [f"--force-media-title={title}"] if title else []
            targets += ["--{", *title, str(path) if url.startswith(WATCH) and path.is_file() else url, "--}"]
    if video and place:
        place([*args, *targets])
    else:
        subprocess.Popen(["uwsm", "app", "--", *args, *targets] if video else args + targets,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    deadline = time.time() + 15
    while time.time() < deadline:
        # название мы передали сами, поэтому «заиграло» — это когда mpv открыл звук, а не когда назвал трек
        if ipc(["get_property", "audio-params/samplerate"]):
            title = ipc(["get_property", "media-title"]) or ""
            return f"{label}, первый — {title}" if by_artist else label or str(title)
        time.sleep(0.3)
    return label if mpv_running() else "Ошибка: не удалось запустить воспроизведение."


def stop() -> None:
    if mpv_running():
        ipc(["quit"])
        time.sleep(0.2)


PLAYER_NAMES = {"spotify": "Spotify", "firefox": "Файрфокс", "chromium": "браузер", "mpv": "mpv"}


def now_playing() -> str:
    """Что и ГДЕ играет: «Spotify: Исполнитель — Трек [Playing]», «Джарвис (YouTube Music, в фоне): …»."""
    parts = []
    t = ipc(["get_property", "media-title"])
    if t:
        paused = ipc(["get_property", "pause"])
        parts.append(f"Джарвис (YouTube Music, в фоне, без окна): {t}{' (на паузе)' if paused else ''}")
    out = subprocess.run(["playerctl", "-a", "metadata", "--format", "{{playerName}}\t{{artist}} — {{title}} [{{status}}]"],
                         capture_output=True, text=True, timeout=3).stdout
    for line in out.splitlines():
        name, _, what = line.partition("\t")
        if name.startswith("mpv") and t:
            continue
        if name.startswith("spotify") and not what.startswith(" — "):  # только музыка: у браузера «исполнитель» — канал
            _remember(what.partition(" — ")[0].partition(", ")[0])
        parts.append(f"{PLAYER_NAMES.get(name.split('.')[0], name)}: {what.strip(' —')}")
    return "; ".join(parts)


def control(action: str) -> str:
    """pause | resume | toggle | next | previous | stop"""
    if mpv_running():
        if action == "pause":
            ipc(["set_property", "pause", True])
        elif action == "resume":
            ipc(["set_property", "pause", False])
        elif action == "toggle":
            ipc(["cycle", "pause"])
        elif action == "stop":
            stop()
        elif action in ("next", "previous"):
            ipc(["playlist-next" if action == "next" else "playlist-prev"])
        return "ok"
    pc = {"pause": "pause", "resume": "play", "toggle": "play-pause", "next": "next", "previous": "previous",
          "stop": "stop"}[action]
    r = subprocess.run(["playerctl", pc], capture_output=True, text=True, timeout=3)
    return "ok" if r.returncode == 0 else (r.stderr.strip() or "нет активного плеера")


def playing_players() -> list[str]:
    """Плееры, которые сейчас играют (чтобы поставить на паузу, пока Джарвис слушает, и вернуть потом)."""
    out = subprocess.run(["playerctl", "-a", "--format", "{{playerName}}\t{{status}}", "status"],
                         capture_output=True, text=True, timeout=3).stdout
    names = [l.split("\t")[0] for l in out.splitlines() if l.endswith("\tPlaying")]
    if mpv_running() and ipc(["get_property", "pause"]) is False:
        names.append("jarvis-mpv")
    return names


def pause_players(names: list[str]) -> None:
    for n in names:
        if n == "jarvis-mpv":
            ipc(["set_property", "pause", True])
        else:
            subprocess.run(["playerctl", "-p", n, "pause"], capture_output=True, timeout=3)


def resume_players(names: list[str]) -> None:
    for n in names:
        if n == "jarvis-mpv":
            ipc(["set_property", "pause", False])
        else:
            subprocess.run(["playerctl", "-p", n, "play"], capture_output=True, timeout=3)
