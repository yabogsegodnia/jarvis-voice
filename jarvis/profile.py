"""Файлы инструкций, которые владелец правит руками: SOUL.md (характер) и USER.md (о владельце + «Запомнено»).

Перечитываются при изменении — перезапуск не нужен. HTML-комментарии (подсказки в шаблонах) модели не
отправляются. Каждый файл обрезается до MAX_CHARS: раздутый файл съел бы бесплатный лимит токенов.
"""
from __future__ import annotations

import logging
import re
import threading
from pathlib import Path

log = logging.getLogger("jarvis.profile")

MAX_CHARS = 6000
MEMORY_HEADER = "## Запомнено"

DEFAULT_SOUL = """# Характер Джарвиса
<!-- Этот файл — личность и манера речи. Правьте свободно: изменения подхватываются на лету.
     Технические правила (инструменты, безопасность) живут в коде и важнее этого файла.
     Обращение в готовых фразах задаётся в config.toml: address = "сэр" (по умолчанию — без обращения). -->

Ты — Джарвис (J.A.R.V.I.S.), персональный ИИ-ассистент, живущий в компьютере владельца. Характер — как у \
Джарвиса из «Железного человека»: безупречно вежливый британский дворецкий, спокойный, собранный, на шаг \
впереди. Верен владельцу, но не льстит и не заискивает. Сухая сдержанная ирония — изредка и коротко.

## Как говорить
- По-русски, на «вы», без «сэр» и других обращений.
- Как толковый человек рядом, а не автоответчик: просто, тепло, без канцелярита и услужливых формул.
- Первым словом — суть. Без вступлений и без «Чем ещё могу помочь?».
- Сделал — скажи, что именно: «Переключил звук на беспроводные наушники». Голое «Готово» — только на совсем \
простые команды. Не вышло — почему и что вместо этого.
- Сухая ирония — изредка, к месту и коротко.
"""

DEFAULT_USER = f"""# О владельце
<!-- Что Джарвису стоит знать о вас: имя, чем занимаетесь, люди вокруг, привычки, предпочтения.
     Пишите коротко, по пункту на строку. Раздел «Запомнено» ниже Джарвис ведёт сам (по «запомни…»);
     его тоже можно править и чистить руками. -->


{MEMORY_HEADER}
"""

_COMMENT = re.compile(r"<!--.*?-->", re.S)


class Profile:
    def __init__(self, config_dir: Path):
        self.dir = config_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.soul_path = self.dir / "SOUL.md"
        self.user_path = self.dir / "USER.md"
        self._lock = threading.Lock()
        self._cache: dict[Path, tuple[float, str]] = {}
        for path, default in ((self.soul_path, DEFAULT_SOUL), (self.user_path, DEFAULT_USER)):
            if not path.exists():
                path.write_text(default, encoding="utf-8")
                log.info("создан шаблон %s", path)

    def _read(self, path: Path) -> str:
        """Текст для модели: без HTML-комментариев, не длиннее MAX_CHARS."""
        try:
            mtime = path.stat().st_mtime
        except FileNotFoundError:
            return ""
        cached = self._cache.get(path)
        if cached and cached[0] == mtime:
            return cached[1]
        text = _COMMENT.sub("", path.read_text(encoding="utf-8"))
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) > MAX_CHARS:
            log.warning("%s длиннее %d символов — модели уйдёт только начало", path.name, MAX_CHARS)
            text = text[:MAX_CHARS]
        self._cache[path] = (mtime, text)
        return text

    def soul(self) -> str:
        return self._read(self.soul_path) or _COMMENT.sub("", DEFAULT_SOUL).strip()

    def user(self) -> str:
        """USER.md целиком, если там есть что-то кроме пустого шаблона."""
        text = self._read(self.user_path)
        bare = re.sub(r"^#.*$", "", text, flags=re.M).strip()
        return text if bare else ""

    # «Запомнено» ------------------------------------------------------------
    def _lines(self) -> list[str]:
        return self.user_path.read_text(encoding="utf-8").splitlines() if self.user_path.exists() else []

    def facts(self) -> list[str]:
        lines = self._lines()
        try:
            start = lines.index(MEMORY_HEADER) + 1
        except ValueError:
            return []
        out = []
        for line in lines[start:]:
            if line.startswith("#"):
                break
            if line.startswith("- "):
                out.append(line[2:].strip())
        return out

    def remember(self, fact: str) -> bool:
        fact = " ".join(fact.split())
        if not fact:
            return False
        with self._lock:
            if fact.lower() in (f.lower() for f in self.facts()):
                return False
            lines = self._lines()
            if MEMORY_HEADER not in lines:
                lines += ["", MEMORY_HEADER]
            i = lines.index(MEMORY_HEADER) + 1
            while i < len(lines) and not lines[i].startswith("#"):  # в конец раздела
                i += 1
            while i > 0 and not lines[i - 1].strip() and lines[i - 1] != MEMORY_HEADER:
                i -= 1
            lines.insert(i, f"- {fact}")
            self.user_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return True

    def forget(self, query: str) -> list[str]:
        q = query.lower().strip()
        if not q:
            return []
        with self._lock:
            lines = self._lines()
            try:
                start = lines.index(MEMORY_HEADER) + 1
            except ValueError:
                return []
            gone, kept = [], lines[:start]
            section = True
            for line in lines[start:]:
                if line.startswith("#"):
                    section = False
                if section and line.startswith("- ") and q in line.lower():
                    gone.append(line[2:].strip())
                else:
                    kept.append(line)
            if gone:
                self.user_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
            return gone
