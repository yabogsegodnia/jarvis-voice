"""Мгновенные команды без модели (~10 мс): время, дата, громкость, плеер, свет, вкладки и прокрутка, вежливости."""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

from . import media, persona, tools

UNITS = {"один": 1, "одну": 1, "два": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9}
TENS = {"двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
        "восемьдесят": 80, "девяносто": 90}
NUM_WORDS = {"ноль": 0, "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
             "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19, "сто": 100,
             "половину": 50, "половина": 50, **UNITS, **TENS,
             **{f"{t} {u}": tens + one for t, tens in TENS.items() for u, one in UNITS.items()}}  # «двадцать три» — 23, а не 20
NUMBER = "|".join(sorted(NUM_WORDS, key=len, reverse=True))  # одно число словами, длинные первыми

TABS = {
    "next": r"((переключи(сь)?|перейди|открой) )?(на )?следующ(ая|ую) вкладк[ау]|переключи вкладку|вкладк[ау] (вперед|вправо)",
    "previous": r"((переключи(сь)?|перейди|открой|верни(сь)?) )?(на )?(предыдущ|прошл)(ая|ую) вкладк[ау]|вкладк[ау] (назад|влево)",
    "close": r"закрой (эту |текущую )?вкладку",
    "new": r"(открой )?нов(ая|ую) вкладк[ау]",
    "reopen": r"(верни|восстанови|открой) ((последнюю )?закрытую вкладку|вкладку обратно)|(верни|восстанови) вкладку",
}
_ROLL = r"(прокрути|пролистай|полистай|листай|листни|скролль|проскролль)( страницу| экран)?"
_BIT = r"( еще| чуть| немного| дальше)*"
_EDGE = rf"(?!(в|до) \w+$)({_ROLL} )?(в|до)( самый| самого| самое)?"  # одно «до конца» может быть и про трек
SCROLL = {  # «промотай» — это про видео, уходит модели
    "down": rf"(еще )?{_ROLL}{_BIT}( вниз| ниже)?{_BIT}|(еще |чуть )*вниз( еще)?",
    "up": rf"(еще )?{_ROLL}{_BIT} (вверх|наверх|выше){_BIT}|(еще |чуть )*(вверх|наверх)( еще)?",
    "bottom": rf"{_EDGE} (низ|низа|конец|конца)( страницы)?",
    "top": rf"{_EDGE} (верх|верха|начало|начала)( страницы)?",
}


@dataclass
class Fast:
    reply: str
    end_conversation: bool = False
    hurry: bool = True  # False — дождаться полной паузы: «закрой вкладку… с видео», «прокрути… вверх»


def _norm(text: str) -> str:
    t = text.lower().replace("ё", "е")
    t = re.sub(r"[^\w\s%]", " ", t)
    t = re.sub(r"\b(пожалуйста|джарвис|а|ну|слушай|эй)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _number(t: str) -> int | None:
    m = re.search(r"\b(\d{1,3})\b", t)
    if m:
        return int(m.group(1))
    for w in sorted(NUM_WORDS, key=len, reverse=True):
        if re.search(rf"\b{w}\b", t):
            return NUM_WORDS[w]
    return None


def _say_time(now: dt.datetime) -> str:
    return f"{now:%H:%M}"


def handle(text: str, address: str) -> Fast | None:
    if tools.dry():  # в тестовом режиме мгновенные команды тоже ничего не трогают
        return _handle(text, address, _DryTools(), _DryMedia())
    return _handle(text, address, tools, media)


def is_instant(text: str) -> bool:
    """Это мгновенная команда («пауза», «громче»)? Ничего не выполняет."""
    fast = _handle(text, "", _DryTools(), _DryMedia())
    return fast is not None and fast.hurry


class _DryTools:
    @staticmethod
    def volume_set(action, value=None):
        return f"Громкость (тест): {action} {value or ''}".strip()

    @staticmethod
    def light_set(on=None, brightness=None):
        pct = int(brightness) if brightness and brightness[0] not in "+-" else 50
        return {"on": on is not False, "brightness": pct / 100}, True

    @staticmethod
    def tab(action):
        return "ok"

    @staticmethod
    def scroll(where):
        return "ok"


class _DryMedia:
    @staticmethod
    def control(action):
        return "ok"

    @staticmethod
    def now_playing():
        return ""


def _silent(result: str, a: str, hurry: bool = True) -> Fast:
    """Новый трек слышно, вкладку видно — это и есть ответ («Следующий.» звучало поверх трека). Не вышло — скажем."""
    return Fast("" if result == "ok" else f"Не получилось, {a}: {result}.", end_conversation=True, hurry=hurry)


def _handle(text: str, address: str, tools, media) -> Fast | None:
    t = _norm(text)
    if not t:
        return None
    a = address
    words = t.split()
    if len(words) > 7:  # длинная фраза — почти наверняка не простая команда
        return None
    now = dt.datetime.now()

    if re.fullmatch(r"(скажи )?(который (сейчас )?час|сколько (сейчас )?времени|время)( сейчас)?", t):
        return Fast(f"Сейчас {_say_time(now)}, {a}.")
    if re.fullmatch(r"(скажи )?(какое (сегодня )?число|какой (сегодня )?день|какая (сегодня )?дата)( сегодня)?", t):
        return Fast(f"Сегодня {persona.WEEKDAYS[now.weekday()]}, {now.day} {persona.MONTHS[now.month - 1]}.")

    if re.fullmatch(r"(сделай |чуть |немного |еще )*(громче|погромче)( еще| чуть)?", t):
        return Fast(tools.volume_set("up", 10))
    if re.fullmatch(r"(сделай |чуть |немного |еще )*(тише|потише)( еще| чуть)?", t):
        return Fast(tools.volume_set("down", 10))
    m = re.fullmatch(r"(поставь |сделай |установи )?громкость( на)? (.+)", t)
    if m:
        n = _number(m.group(3))
        if n is not None:
            return Fast(tools.volume_set("set", n))
    if re.fullmatch(r"(выключи|отключи) звук|без звука|mute", t):
        return Fast(tools.volume_set("mute"))
    if re.fullmatch(r"(включи|верни) звук", t):
        return Fast(tools.volume_set("unmute"))

    if re.fullmatch(r"(поставь )?((трек|музыку|песню|видео) )?(на )?паузу|пауза|(останови|приостанови) (трек|песню|видео)", t):
        media.control("pause")
        return Fast("Пауза.", end_conversation=True)
    if re.fullmatch(r"(продолжи|продолжай|сними с паузы|играй дальше)( музыку| воспроизведение)?", t):
        return _silent(media.control("resume"), a)
    if re.fullmatch(r"(следующ(ий|ую|ая)( трек| песню| песня)?|дальше|переключи( трек| песню)?)", t):
        return _silent(media.control("next"), a)
    if re.fullmatch(r"(предыдущ(ий|ую|ая)( трек| песню| песня)?|назад)", t):
        return _silent(media.control("previous"), a)
    if re.fullmatch(r"(выключи|останови|убери) музыку|стоп музыка", t):
        media.control("stop")
        return Fast("Выключил.", end_conversation=True)
    if re.fullmatch(r"что (сейчас )?играет|что это (за песня|играет)", t):
        np_ = media.now_playing()
        return Fast(f"Играет {np_}." if np_ else f"Сейчас ничего не играет, {a}.")

    if re.fullmatch(r"(включи|зажги)( в комнате)? свет( в комнате)?|свет включи", t):
        return _light(tools, a, lambda b: "Свет включён.", on=True)
    if re.fullmatch(r"(выключи|погаси|отключи)( в комнате)? свет( в комнате)?|свет выключи", t):
        return _light(tools, a, lambda b: "Свет выключен.", on=False)
    if re.fullmatch(r"(сделай |чуть |немного |еще )*(свет (ярче|поярче)|(ярче|поярче) свет|прибавь свет)( еще| чуть)?", t):
        return _light(tools, a, _light_pct, brightness="+20")
    if re.fullmatch(r"(сделай |чуть |немного |еще )*(свет (тусклее|потусклее|темнее|потемнее)|(приглуши|убавь) свет)"
                    r"( еще| чуть)?", t):
        return _light(tools, a, _light_pct, brightness="-20")
    # только число в хвосте: «свет на 5 минут» и «свет на 30 и включи музыку» уходят модели
    m = re.fullmatch(rf"(поставь |сделай )?(свет|яркость света)( на)? (\d{{1,3}}|{NUMBER})( ?%| процент\w*)?", t)
    if m:
        return _light(tools, a, _light_pct, brightness=str(_number(m.group(4))))

    for action, said in TABS.items():
        if re.fullmatch(said, t):
            return _silent(tools.tab(action), a, hurry=action not in ("close", "new"))
    for where, said in SCROLL.items():
        if re.fullmatch(said, t):
            return _silent(tools.scroll(where), a, hurry=not re.fullmatch(_ROLL + _BIT, t))

    if re.fullmatch(r"(спасибо|благодарю|спс)( большое| тебе)?", t):
        return Fast(persona.pick(persona.THANKS, a), end_conversation=True)
    if re.fullmatch(r"(ничего|отбой|отмена|забудь|все|всё|неважно|проехали)", t):
        return Fast(persona.pick(persona.BYE, a), end_conversation=True)
    if re.fullmatch(r"(ты (тут|здесь)|ты меня слышишь|ты на связи)", t):
        return Fast(f"Всегда на связи, {a}.")
    return None


def _light(tools, a: str, said, **change) -> Fast:
    """Лампа WiZ через общие настройки deskglow (tools.light_set); said(настройки) — что сказать."""
    b, ok = tools.light_set(**change)
    return Fast(said(b) if ok else f"Лампа не отвечает, {a}: видимо, выключена выключателем.")


def _light_pct(b: dict) -> str:
    return f"Свет на {round(b['brightness'] * 100)}%."
