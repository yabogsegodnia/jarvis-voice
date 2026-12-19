"""Быстрые тесты без сети и микрофона."""
import os
import shutil
import time

import httpx
import numpy as np
import pytest

os.environ["JARVIS_DRY_RUN"] = "1"

from jarvis import brain, fastpath, hearing, llm, outputs, persona, tools, voice  # noqa: E402
from jarvis.config import Settings  # noqa: E402
from jarvis.memory import Memory  # noqa: E402
from jarvis.proactive import Proactive  # noqa: E402
from jarvis.profile import Profile  # noqa: E402

WAKE = ["джарвис", "джервис"]


@pytest.mark.parametrize("text,found,rest", [
    ("Джарвис, который сейчас час.", True, "который сейчас час."),
    ("Джармис, открой Firefox.", True, "открой Firefox."),
    ("Эй, Джарвис, ты тут?", True, "ты тут?"),
    ("Jarvis, включи музыку", True, "включи музыку"),
    ("Джарвис.", True, ""),
    ("Вчера мы с Петей ходили в магазин", False, "Вчера мы с Петей ходили в магазин"),
    ("Мы говорили про джинсы", False, "Мы говорили про джинсы"),
    ("Слушай, Джарвис, сколько градусов", True, "сколько градусов"),
])
def test_split_wake(text, found, rest):
    assert hearing.split_wake(text, WAKE) == (found, rest)


def test_is_stop():
    stops = Settings().stop_words
    assert hearing.is_stop("Стоп.", stops)
    assert hearing.is_stop("хватит уже", stops)
    # «Джарвис, стой» → остаток «стой.» должен останавливать, а не уходить в модель («Остановил.» без действия)
    found, rest = hearing.split_wake("Джарви, стой.", WAKE)
    assert found and hearing.is_stop(rest, stops)
    assert not hearing.is_stop("стоп-кран в поезде где находится", stops)
    assert not hearing.is_stop("", stops)


def test_sentence_splitter_streams_sentences():
    sp = voice.SentenceSplitter()
    out = []
    for d in ["Добрый ве", "чер, сэр. Сей", "час 3.5 гр", "адуса! Что-то ещё", "?"]:
        out += sp.feed(d)
    assert out == ["Добрый вечер, сэр.", "Сейчас 3.5 градуса!"]
    assert sp.flush() == ["Что-то ещё?"]


def test_sentence_splitter_long_clause():
    sp = voice.SentenceSplitter(soft_limit=60)
    out = sp.feed("Это очень длинное предложение без точки, которое всё тянется и тянется, и тянется дальше")
    assert out and out[0].endswith(",")


def test_clean_for_speech():
    t = voice.clean_for_speech("**Готово** 👍 смотри https://x.y/z, +8 °C и 40%")
    assert t == "Готово смотри ссылка, +8 градусов и 40 процентов"


@pytest.mark.parametrize("text,says", [
    ("Громкость 31%.", "Громкость 31 процент."),
    ("Заряд батареи 4%.", "Заряд батареи 4 процента."),
    ("Громкость 11%, было 112%.", "Громкость 11 процентов, было 112 процентов."),
    ("Сейчас -1°C, ощущается -22°.", "Сейчас -1 градус, ощущается -22 градуса."),
    ("Инфляция 3,5 %.", "Инфляция 3,5 процента."),
    ("Днём до +21°, осадки около 3%.", "Днём до +21 градуса, осадки около 3 процентов."),
    ("Завтра +18…+21°C.", "Завтра +18…+21 градуса."),
    ("Разогрелся до 93°.", "Разогрелся до 93 градусов."),
    ("Влажность — 82%.", "Влажность — 82 процента."),
])
def test_percent_and_degrees_agree_with_number(text, says):
    assert voice.clean_for_speech(text) == says


@pytest.mark.parametrize("text,expect", [
    ("который час", "Сейчас"),
    ("Джарвис, сколько времени?", "Сейчас"),
    ("какое сегодня число", "Сегодня"),
    ("сделай громче", "Громкость"),
    ("громкость пятьдесят", "set 50"),
    ("громкость на 30", "set 30"),
    ("громкость на двадцать три", "set 23"),   # раньше слышалось как 20
    ("громкость сорок семь процентов", "set 47"),
    ("громкость на пятнадцать", "set 15"),
    ("громкость на семь", "set 7"),
    ("громкость на половину", "set 50"),
    ("громкость на сто", "set 100"),
    ("пауза", "Пауза."),
    ("Останови трек.", "Пауза."),          # 163 фразы лога 31.10–12.11: это уходило модели, ответ через 2–3 с
    ("поставь музыку на паузу", "Пауза."),
    ("спасибо", ""),
    ("Джарвис, включи свет.", "Свет включён."),
    ("погаси свет", "Свет выключен."),
    ("свет на 30", "Свет на 30%."),
    ("яркость света пятьдесят", "Свет на 50%."),
    ("сделай свет потемнее", "Свет на"),
])
def test_fastpath(text, expect):
    r = fastpath.handle(text, "сэр")
    assert r is not None and expect in r.reply


@pytest.mark.parametrize("text", ["какая погода завтра", "открой телеграм", "расскажи про чёрные дыры",
                                  "поставь паузу между словами в моём тексте и отправь его коллеге по почте",
                                  "свет на кухне", "включи свет и музыку", "сделай ярче",
                                  "сделай свет на 30 и включи музыку", "яркость света экрана 50", "свет на 5 минут"])
def test_fastpath_passes_to_model(text):
    assert fastpath.handle(text, "сэр") is None


@pytest.mark.parametrize("text,done", [
    ("Джарвис, следующая вкладка.", "tab next"), ("переключись на следующую вкладку", "tab next"),
    ("предыдущая вкладка", "tab previous"), ("вернись на прошлую вкладку", "tab previous"),
    ("Закрой вкладку.", "tab close"), ("закрой, пожалуйста, эту вкладку", "tab close"),
    ("открой новую вкладку", "tab new"), ("верни вкладку", "tab reopen"), ("открой вкладку обратно", "tab reopen"),
    ("вниз", "scroll down"), ("ещё вниз", "scroll down"), ("листай", "scroll down"),
    ("прокрути страницу чуть ниже", "scroll down"), ("прокрути ещё", "scroll down"),
    ("вверх", "scroll up"), ("листай вверх", "scroll up"), ("прокрути немного выше", "scroll up"),
    ("в самый низ", "scroll bottom"), ("прокрути до конца", "scroll bottom"), ("в начало страницы", "scroll top"),
    ("прокрути в самый верх", "scroll top"),
    ("закрой вкладку с видео", None), ("закрой все вкладки", None), ("переключись на вкладку с ютубом", None),
    ("закрой", None), ("до конца", None), ("в начало", None), ("выше", None), ("промотай вперёд", None),
    ("следующий", None), ("назад", None), ("дальше", None),
])
def test_tabs_and_scroll(monkeypatch, text, done):
    """16.12: вкладки и прокрутка без модели — ответ через 2–3 с на «вниз» ни к чему."""
    did = []
    monkeypatch.setattr(tools, "dry", lambda: False)
    monkeypatch.setattr(tools, "tab", lambda a: did.append(f"tab {a}") or "ok")
    monkeypatch.setattr(tools, "scroll", lambda w: did.append(f"scroll {w}") or "ok")
    monkeypatch.setattr(fastpath.media, "control", lambda a: "ok")
    fast = fastpath.handle(text, "сэр")
    assert did == ([done] if done else [])
    assert not done or fast.reply == ""  # видно и так


def test_half_said_tab_command_waits_for_the_rest():
    """«Закрой вкладку… с видео» и «прокрути… вверх»: на первом же вдохе сделали бы не то."""
    for text in ("закрой вкладку", "открой новую вкладку", "прокрути", "прокрути ещё"):
        assert not fastpath.is_instant(text)
    for text in ("следующая вкладка", "вниз", "прокрути вверх", "листай вниз"):
        assert fastpath.is_instant(text)


def test_tab_keys_go_only_to_a_browser(monkeypatch):
    """Ctrl+W в другой программе закроет не вкладку: файл, чат, окно целиком."""
    ran = []
    monkeypatch.setattr(tools, "_run", lambda cmd, timeout=5: ran.append(cmd) or "")
    for name in ("kitty", "Tk", ""):
        monkeypatch.setattr(tools, "active_client", lambda: {"class": name})
        assert tools.tab("close") != "ok" and "не закрыта" in tools.t_windows(None, "close_tab")
    monkeypatch.setattr(tools, "active_client", lambda: None)
    assert tools.tab("next") != "ok" and not ran
    for name in ("firefox", "chromium", "google-chrome", tools.OWN_BROWSER):
        monkeypatch.setattr(tools, "active_client", lambda: {"class": name})
        assert tools.tab("close") == "ok" and ran.pop() == ["wtype", "-M", "ctrl", "w", "-m", "ctrl"]


def test_page_edge_takes_many_wheel_events(monkeypatch):
    """16.12: «в самый низ» одним событием в 300 щелчков сдвинуло страницу на один экран."""
    ran = []
    monkeypatch.setattr(tools, "_run", lambda cmd, timeout=5: ran.append(int(cmd[-1])) or "")
    assert tools.scroll("bottom") == "ok" and len(ran) >= 50 and max(ran) < 0
    ran.clear()
    assert tools.scroll("top") == "ok" and len(ran) >= 50 and min(ran) > 0


def test_light_set_shares_rgb_settings(tmp_path, monkeypatch):
    """Свет меняется в общих настройках deskglow и сразу уходит лампе."""
    pytest.importorskip("deskglow")
    bulb, rc = tools._lighting()
    monkeypatch.setattr(rc, "PATH", tmp_path / "settings.json")
    sent = []
    monkeypatch.setattr(bulb, "apply", lambda cfg: sent.append(bulb.pilot(cfg, 0.0)) or True)
    b, ok = tools.light_set(brightness="30")
    assert ok and b["on"] and b["brightness"] == 0.3 and sent[-1]["dimming"] == 30
    assert tools.light_set(brightness="-30")[0]["brightness"] == 0.1  # WiZ не тусклее 10%
    b, _ = tools.light_set(color="#FF0000")
    assert b["mode"] == "color" and (sent[-1]["r"], sent[-1]["g"]) == (255, 0)
    b, _ = tools.light_set(temp=9000)
    assert b["mode"] == "white" and sent[-1]["temp"] == 6500
    b, _ = tools.light_set(on=False)
    assert sent[-1] == {"state": False} and rc.load()["bulb"]["on"] is False
    with pytest.raises(ValueError):
        tools.light_set(color="red")
    assert tools.light_set(on="yes")[0]["on"] is True
    assert tools.light_set(temp="4000.0")[0]["temp"] == 4000
    with pytest.raises(ValueError, match="яркость"):
        tools.light_set(brightness="abc")


def test_light_follows_sun(tmp_path, monkeypatch):
    """«Свет по солнцу»: яркость от неба, лампа сама включается на закате; «ярче» шагает от неё и режим снимает."""
    pytest.importorskip("deskglow")
    bulb, rc = tools._lighting()
    monkeypatch.setattr(rc, "PATH", tmp_path / "settings.json")
    monkeypatch.setattr(bulb, "apply", lambda cfg: True)
    tools.light_set(on=False)
    b, _ = tools.light_set(auto=True)
    assert b["auto"] and not b["on"]  # днём режим включается, лампа ждёт заката
    monkeypatch.setattr(rc.sun, "brightness", lambda t=None: 0.45)
    bulb.sunset_on()
    cfg = rc.load()
    assert cfg["bulb"]["on"] and bulb.pilot(cfg, 0.0)["dimming"] == 45
    b, _ = tools.light_set(brightness="+20")
    assert b["brightness"] == 0.65 and not b["auto"]


def test_silence_gate():
    g = brain._SilenceGate()
    assert g.feed("[ти") == "" and g.feed("шина]") == "" and g.flush() == ""
    g = brain._SilenceGate()
    assert g.feed("[") == "" and g.feed("Внимание") == "[Внимание"
    g = brain._SilenceGate()
    assert g.feed("Да, сэр") == "Да, сэр"


def test_flatten_tool_history():
    msgs = [{"role": "user", "content": "погода?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "+8"}]
    flat = brain.flatten(msgs)
    assert all("tool_calls" not in m and m["role"] != "tool" for m in flat)
    assert "weather" in flat[1]["content"] and "+8" in flat[2]["content"]


def test_retry_after_parsing():
    r = httpx.Response(429)
    assert llm._retry_after(r, "Please try again in 3.57s.") == pytest.approx(4.07)
    assert llm._retry_after(r, "try again in 1m2.5s") == pytest.approx(63.0)
    assert llm._retry_after(r, '"retryDelay": "12s"') == pytest.approx(12.5)
    assert llm._retry_after(httpx.Response(429, headers={"retry-after": "7"}), "") == 7.0


class Ctx:
    def __init__(self, tmp_path):
        self.settings = Settings()
        self.memory = Memory(tmp_path / "m.db")
        self.profile = Profile(tmp_path / "cfg")
        self.woken = 0

    def wake_scheduler(self):
        self.woken += 1


def test_tool_call_filters_junk_args_and_reports_errors(tmp_path):
    ctx = Ctx(tmp_path)
    assert tools.call(ctx, "remember", '{"fact": "любит чай", "junk": 1}') == "Запомнено."
    assert ctx.profile.facts() == ["любит чай"]
    assert tools.call(ctx, "remember", '{"fact": "Любит чай"}') == "Это уже записано."
    assert tools.call(ctx, "nope", "{}").startswith("Ошибка")
    assert tools.call(ctx, "set_timer", '{"seconds": -5}').startswith("Ошибка")
    assert tools.call(ctx, "remember", "not json").startswith("Ошибка")


def test_dry_run_blocks_effects(tmp_path):
    out = tools.call(Ctx(tmp_path), "power", '{"action": "shutdown", "confirmed": true}')
    assert "тестовый режим" in out


def test_open_url_plays_youtube_video_instead_of_google(monkeypatch):
    opened, cmds = [], []
    monkeypatch.setattr(tools, "_open_page", lambda ctx, url, my_browser: opened.append(url) or " на столе 5")
    monkeypatch.setattr(tools, "_run", lambda cmd, timeout=5.0: cmds.append(cmd) or "abc123\tИнтерны, 3 сезон")
    monkeypatch.setattr(tools, "active_window", lambda: "firefox — Главная - YouTube — Mozilla Firefox")
    out = tools.t_open_url(None, "Интерны 3 сезон все серии подряд")  # на ютубе название ролика — не поиск Гугла
    assert opened == ["https://www.youtube.com/watch?v=abc123"] and "Интерны" in out
    assert cmds[0][-1] == "ytsearch1:Интерны 3 сезон все серии подряд"
    monkeypatch.setattr(tools, "active_window", lambda: "kitty — ~")
    tools.t_open_url(None, "Интерны", video=True)
    assert opened[-1] == "https://www.youtube.com/watch?v=abc123"
    tools.t_open_url(None, "погода в Берлине")
    assert opened[-1].startswith("https://www.google.com/search?q=")
    tools.t_open_url(None, "youtube.com")
    assert opened[-1] == "https://youtube.com"


def test_timers_and_reminders(tmp_path):
    ctx = Ctx(tmp_path)
    assert "поставлен" in tools.call(ctx, "set_timer", '{"seconds": 90, "label": "чай"}')
    assert "уже прошло" in tools.call(ctx, "set_reminder", '{"at": "2020-01-01T10:00", "text": "x"}')
    assert "чай" in tools.call(ctx, "reminders", '{"action": "list"}')
    assert ctx.memory.due_reminders(time.time() + 100)[0][2] == "чай"
    assert tools.call(ctx, "reminders", '{"action": "cancel", "query": "чай"}') == "Отменено: 1."
    assert ctx.woken == 1


def test_stopwatch_counts_up(tmp_path, monkeypatch):
    """26.11 14:42: «засеки, сколько я играю» — трижды «таймер считает только вниз», время так и не засёк."""
    ctx = Ctx(tmp_path)
    monkeypatch.setattr(Settings, "data_dir", tmp_path)
    assert tools.call(ctx, "stopwatch", '{"action": "status"}') == "Секундомер не запущен."
    t = time.time()
    monkeypatch.setattr(tools.time, "time", lambda: t)
    assert "пошёл" in tools.call(ctx, "stopwatch", '{"action": "start", "label": "VR"}')
    monkeypatch.setattr(tools.time, "time", lambda: t + 25 * 60)
    assert "«VR» идёт 25 мин" in tools.call(ctx, "stopwatch", '{"action": "status"}')
    assert tools.call(ctx, "stopwatch", '{"action": "stop"}') == "Секундомер «VR» остановлен: 25 мин."
    assert tools.call(ctx, "stopwatch", '{"action": "status"}') == "Секундомер не запущен."


def test_memory_history(tmp_path):
    m = Memory(tmp_path / "m.db")
    m.add_turn("user", "привет")
    m.add_turn("assistant", "Добрый вечер")
    assert [t["role"] for t in m.recent(0)] == ["user", "assistant"]


def test_profile_templates_and_memory_section(tmp_path):
    p = Profile(tmp_path)
    assert (tmp_path / "SOUL.md").exists() and (tmp_path / "USER.md").exists()
    assert "Джарвис" in p.soul() and "<!--" not in p.soul()
    assert p.user() == ""  # пустой шаблон модели не отправляется
    assert p.remember("любит кофе без сахара") and p.remember("кота зовут Барсик")
    assert not p.remember("Любит кофе  без сахара")
    assert p.facts() == ["любит кофе без сахара", "кота зовут Барсик"]
    assert "кота зовут Барсик" in p.user()
    assert p.forget("кофе") == ["любит кофе без сахара"] and p.facts() == ["кота зовут Барсик"]


def test_profile_keeps_user_text_and_hot_reloads(tmp_path):
    p = Profile(tmp_path)
    user = tmp_path / "USER.md"
    user.write_text("# О владельце\n- Зовут Алекс, учится в Берлине\n\n## Запомнено\n- любит чай\n\n## Другое\n- x\n",
                    encoding="utf-8")
    assert "Алекс" in p.user()
    p.remember("кота зовут Барсик")
    text = user.read_text(encoding="utf-8")
    assert text.index("кота зовут Барсик") < text.index("## Другое")  # дописано в свой раздел
    assert p.facts() == ["любит чай", "кота зовут Барсик"]


def test_profile_size_limit(tmp_path):
    p = Profile(tmp_path)
    (tmp_path / "SOUL.md").write_text("а" * 10000, encoding="utf-8")
    assert len(p.soul()) == 6000


def test_legacy_facts_migrate_to_user_md(tmp_path, monkeypatch):
    m = Memory(tmp_path / "m.db")
    m._q("INSERT INTO facts(text, created) VALUES ('любит чай', 0)")
    monkeypatch.setattr(llm, "build", lambda s, oc: [])
    b = brain.Brain(Settings(profile_dir=str(tmp_path / "cfg"), brain="groq"), m, announce=lambda t: None)
    assert b.profile.facts() == ["любит чай"] and m.drain_legacy_facts() == []


def test_weather_summary():
    data = {"current": {"temperature_2m": 7.6, "apparent_temperature": 5.1, "weather_code": 3, "wind_speed_10m": 2.2,
                        "relative_humidity_2m": 85},
            "daily": {"time": ["2026-10-27", "2026-10-28", "2026-10-29"], "temperature_2m_min": [5, 6, 7],
                      "temperature_2m_max": [11, 12, 13], "weather_code": [61, 3, 0],
                      "precipitation_probability_max": [70, 10, 0], "precipitation_sum": [2.1, 0, 0],
                      "wind_speed_10m_max": [4, 3, 2], "sunset": ["2026-10-27T16:53"] * 3}}
    s = tools.weather_summary(data, "Берлин", 3)
    assert "сейчас: +8°C" in s and "завтра: +6…+12°C, пасмурно" in s and "29.10" in s


def test_quiet_hours(tmp_path):
    import datetime as dt

    p = Proactive(Settings(quiet_start=23, quiet_end=8), Memory(tmp_path / "m.db"), lambda *a, **k: None)
    assert p.quiet(dt.datetime(2026, 1, 1, 23, 30)) and p.quiet(dt.datetime(2026, 1, 1, 3))
    assert not p.quiet(dt.datetime(2026, 1, 1, 8)) and not p.quiet(dt.datetime(2026, 1, 1, 22, 59))


def test_persona_prompt_has_context():
    sp = persona.system_prompt(Settings(), soul="Ты Джарвис.", user="- любит чай",
                               earlier=[(time.time(), "user", "привет")], situation={"Батарея": "50%", "Играет": ""})
    assert sp.startswith("Ты Джарвис.") and "Правила" in sp and persona.SILENT in sp
    assert "любит чай" in sp and "Батарея: 50%" in sp and "Играет" not in sp and "привет" in sp


def test_splitter_starts_speech_at_first_clause():
    sp = voice.SentenceSplitter()
    assert sp.feed("Завтра в Берлине ") == []
    assert sp.feed("пасмурно, около восьми") == ["Завтра в Берлине пасмурно,"]
    assert sp.feed(" градусов, без дождя. Зонт не нужен") == ["около восьми градусов, без дождя."]
    assert sp.flush() == ["Зонт не нужен"]


class FakeProvider:
    name = "fake"
    supports_tools = True

    def __init__(self, rounds):
        self.rounds = list(rounds)

    def resting(self):
        return False

    def stream(self, messages, tools=None, cancel=None):
        yield from self.rounds.pop(0)


def make_brain(tmp_path, monkeypatch, rounds):
    monkeypatch.setattr(llm, "build", lambda s, oc: [FakeProvider(rounds)])
    monkeypatch.setattr(brain.Brain, "_situation", lambda self: {})
    return brain.Brain(Settings(profile_dir=str(tmp_path / "cfg"), brain="groq"), Memory(tmp_path / "m.db"), announce=lambda t: None)


def test_answer_streams_before_tool_and_model_is_told_not_to_repeat(tmp_path, monkeypatch):
    call = {"id": "c1", "type": "function", "function": {"name": "remember", "arguments": '{"fact": "x"}'}}
    seen = []

    class Spy(FakeProvider):
        def stream(self, messages, tools=None, cancel=None):
            seen.append(list(messages))
            yield from super().stream(messages, tools, cancel)

    early = "Завтра будет плюс восемь и пасмурно, осадков почти нет, сэр, так что зонт не нужен."
    monkeypatch.setattr(llm, "build", lambda s, oc: [Spy([[("text", early), ("tool_calls", [call])],
                                                          [("text", " Запомнил.")]])])
    monkeypatch.setattr(brain.Brain, "_situation", lambda self: {})
    b = brain.Brain(Settings(profile_dir=str(tmp_path / "cfg"), brain="groq"), Memory(tmp_path / "m.db"), announce=lambda t: None)
    assert "".join(b.respond("запомни x")) == early + " Запомнил."
    assert any(m["role"] == "system" and "не повторяй" in m["content"] for m in seen[1])


def test_short_filler_before_tool_is_kept(tmp_path, monkeypatch):
    call = {"id": "c1", "type": "function", "function": {"name": "remember", "arguments": '{"fact": "x"}'}}
    b = make_brain(tmp_path, monkeypatch, [[("text", "Секунду, сэр."), ("tool_calls", [call])], [("text", " Готово.")]])
    assert "".join(b.respond("запомни x")) == "Секунду, сэр. Готово."


def test_silent_model_after_tool_gets_default_ack(tmp_path, monkeypatch):
    call = {"id": "c1", "type": "function", "function": {"name": "remember", "arguments": '{"fact": "x"}'}}
    b = make_brain(tmp_path, monkeypatch, [[("tool_calls", [call])], []])
    assert "".join(b.respond("запомни x")) in [persona.drop_empty_address(p.format(a="")) for p in persona.DONE]


def test_silence_marker_produces_nothing(tmp_path, monkeypatch):
    b = make_brain(tmp_path, monkeypatch, [[("text", "[тиш"), ("text", "ина]")]])
    assert "".join(b.respond("...и тогда она сказала")) == ""
    assert b.memory.recent(0) == []


def test_repeat_after_tool_is_cut(tmp_path, monkeypatch):
    call = {"id": "c1", "type": "function", "function": {"name": "system_status", "arguments": "{}"}}
    monkeypatch.setattr(tools.REGISTRY["system_status"], "fn", lambda ctx: "CPU 2%")
    b = make_brain(tmp_path, monkeypatch, [[("text", "Состояние в порядке, сэр."), ("tool_calls", [call])],
                                            [("text", "Состояние в "), ("text", "порядке, сэр. Процессор свободен.")]])
    assert "".join(b.respond("как компьютер")) == "Состояние в порядке, сэр. Процессор свободен."


def test_repeat_cut_passes_different_text():
    c = brain._RepeatCut("Секунду, сэр.")
    assert c.feed("Сек") == "" and c.feed("тор занят") == "Сектор занят"
    c = brain._RepeatCut("")
    assert c.feed("Привет") == "Привет"


def test_silence_marker_inside_answer_is_not_spoken():
    assert voice.clean_for_speech("Пасмурно, сэр.[тишина]") == "Пасмурно, сэр."


def test_empty_address_leaves_no_dangling_commas():
    assert persona.drop_empty_address("Сейчас 08:30, .") == "Сейчас 08:30."
    assert persona.drop_empty_address(", фоновая задача готова.") == "Фоновая задача готова."
    assert persona.drop_empty_address(persona.ERR_BRAIN.format(a="")).startswith("Прошу прощения, у меня")
    assert persona.drop_empty_address("пасмурно, без осадков.") == "пасмурно, без осадков."


def test_followup_only_after_question():
    from jarvis.daemon import wants_reply
    assert wants_reply("Какой файл включить?")
    assert wants_reply("Включить «Интернов»?»")
    assert not wants_reply("Следующий.")
    assert not wants_reply("Сейчас семь градусов, пасмурно.")
    assert not wants_reply("")


def test_claude_agent_speaks_only_summary():
    from jarvis.claude_agent import last_paragraph
    assert last_paragraph("Искал в ~/x.\n\n- файл a\n\nИТОГ: Нашёл проект с камерой.") == "Нашёл проект с камерой."
    assert last_paragraph("Готово.") == "Готово."
    # 20.11: агент повторил слова промпта ярлыком, и вслух прозвучало «Простая русская речь для озвучки: …»
    assert last_paragraph("Удалил.\n\nПростая русская речь для озвучки: Simple Scan удалён.") == "Simple Scan удалён."
    assert last_paragraph("Итог для озвучки: Готово, файл на месте.") == "Готово, файл на месте."
    assert last_paragraph("Итог: всё работает.") == "всё работает."
    assert last_paragraph("Итоговая сумма: пятьдесят евро.") == "Итоговая сумма: пятьдесят евро."
    assert last_paragraph("Голос для озвучки: Ксения, она звучит мягче.") == "Голос для озвучки: Ксения, она звучит мягче."
    assert last_paragraph("Причина: диск был полон, я освободил место.") == "Причина: диск был полон, я освободил место."


def test_instant_commands_detected_without_side_effects():
    from jarvis import fastpath
    assert fastpath.is_instant("Пауза.")
    assert fastpath.is_instant("Следующий трек")
    assert fastpath.is_instant("громче")
    assert not fastpath.is_instant("Поставь что-нибудь из Серёги Пирата")
    assert not fastpath.is_instant("Какая погода на улице?")


def test_sink_labels_are_human():
    from jarvis.tools import sink_label
    assert sink_label({"name": "bluez_output.00_11.1", "description": "Sony WH-1000XM5"}) == "Bluetooth-наушники Sony WH-1000XM5"
    assert sink_label({"name": "alsa_output.x.HiFi__Headphones__sink", "description": "400 Series Chipset",
                       "active_port": "[Out] Headphones"}) == "проводные наушники (разъём)"


def test_player_stream_named_for_audio_output(monkeypatch):
    import sys
    import types
    seen = []
    sd = types.SimpleNamespace(OutputStream=lambda **kw: seen.append(os.environ.get("PIPEWIRE_ALSA"))
                               or types.SimpleNamespace(start=lambda: None))
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.delenv("JARVIS_NULL_AUDIO", raising=False)
    voice.Player()._ensure()
    assert outputs.VOICE in seen[0]  # по имени outputs оставляет голос у компьютера
    assert "PIPEWIRE_ALSA" not in os.environ  # программы, запущенные Джарвисом, своё имя не теряют


def test_repeated_sentence_dropped():
    from jarvis.brain import drop_repeated_sentences
    assert "".join(drop_repeated_sentences(iter(["Нау", "шники.", "Наушники."]))) == "Наушники."
    assert "".join(drop_repeated_sentences(iter(["Сейчас 7.5 градусов. ", "Тепло."]))) == "Сейчас 7.5 градусов. Тепло."


def test_recall_searches_all_history(tmp_path):
    from jarvis.memory import Memory
    m = Memory(tmp_path / "m.db")
    m.add_turn("user", "Подключи блютуз-наушники")
    m.add_turn("assistant", "Наушники подключены, звук идёт в них.")
    m.add_turn("user", "Какая погода?")
    found = [c for _ts, _r, c in m.search("наушники")]
    assert found == ["Подключи блютуз-наушники", "Наушники подключены, звук идёт в них."]
    assert m.search("") == []


def test_quit_app_terminates_by_process_name(tmp_path, monkeypatch):
    import shutil, subprocess, time
    from jarvis import tools
    from jarvis.tools import quit_app
    monkeypatch.setattr(tools, "find_window", lambda q: None)  # ночью Hyprland не виден: 16.12 из-за этого пропала правка
    exe = tmp_path / "jarvistestproc"
    shutil.copy(shutil.which("sleep"), exe)
    p = subprocess.Popen([str(exe), "300"])
    time.sleep(0.3)
    assert quit_app("jarvistestproc").endswith("закрыт.")
    assert p.wait(timeout=5) is not None
    assert "нельзя" in quit_app("hyprland")
    assert "не запущена" in quit_app("jarvistestproc")


def test_music_source_reported():
    from jarvis import media
    assert "Spotify" in media.PLAYER_NAMES.values()


def test_find_track_prefers_matching_title_over_censored_catalog(monkeypatch):
    import sys, types
    from jarvis import media
    rows = [
        {"resultType": "song", "videoId": "cens", "title": "Тп на аме", "artists": [{"name": "Серега Пират"}]},
        {"resultType": "video", "videoId": "orig", "title": "Серега пират - фп ам (слив клипа)", "artists": [{"name": "СЕРЕГА ПИРАТ"}]},
        {"resultType": "video", "videoId": "nc", "title": "Серёга пират - ФП АМ (Soft Nightcore)", "artists": [{"name": "Str1nt"}]},
    ]
    fake = types.SimpleNamespace(YTMusic=lambda: types.SimpleNamespace(search=lambda q, limit=10: rows))
    monkeypatch.setitem(sys.modules, "ytmusicapi", fake)
    assert media.find_track("Серёга Пират фп ам")[0].endswith("orig")
    rows[:] = [{"resultType": "video", "videoId": "clip", "title": "Мой байк", "artists": [{"name": "СЕРЕГА ПИРАТ"}]},
               {"resultType": "song", "videoId": "song", "title": "Мой байк", "artists": [{"name": "Серега Пират"}]}]
    assert media.find_track("Серёга Пират мой байк")[0].endswith("song")


def test_artist_is_his_popular_tracks_playlist(monkeypatch):
    # 23.11: «все треки Серёги Пирата, начиная с популярных» — заиграл «Мой мир — Пират Серёга»
    import sys, types
    from jarvis import media
    yt = types.SimpleNamespace(
        search=lambda q, filter=None, limit=5: [{"artist": "SERYOGA", "browseId": "UCx"},
                                                {"artist": "Серега Пират", "browseId": "UCpirat"}],
        get_artist=lambda bid: {"songs": {"browseId": "VLOLAKtop" if bid == "UCpirat" else "VLwrong"}},
        get_playlist=lambda pid, limit: {"tracks": [{"videoId": "a1", "title": "прости я не знаю", "isAvailable": True},
                                                    {"videoId": None, "title": "удалён", "isAvailable": False},
                                                    {"videoId": "b2", "title": "Маша"}] if pid == "OLAKtop" else []})
    monkeypatch.setitem(sys.modules, "ytmusicapi", types.SimpleNamespace(YTMusic=lambda: yt))
    assert media.find_artist("Серёга Пират") == ([(media.WATCH + "a1", "прости я не знаю"), (media.WATCH + "b2", "Маша")],
                                                 "Серега Пират")
    yt.search = lambda q, filter=None, limit=5: [{"artist": "Мой мир", "browseId": "UCm"}]
    assert media.find_artist("Серёга Пират") is None


def test_play_names_what_it_found_not_the_link(monkeypatch, tmp_path):
    # 23.11 mpv ещё не знал названия, инструмент вернул «watch?v=…», и модель досочинила, что играет
    from jarvis import media
    ran = []
    monkeypatch.setattr(media, "CACHE", tmp_path / "music")
    monkeypatch.setattr(media, "stop", lambda: None)
    monkeypatch.setattr(media.subprocess, "Popen", lambda argv, **k: ran.append(argv))
    monkeypatch.setattr(media.time, "sleep", lambda s: None)
    monkeypatch.setattr(media, "find_track", lambda q: (media.WATCH + "ID", "Мой мир — Пират Серёга"))
    monkeypatch.setattr(media, "find_artist", lambda q: ([(media.WATCH + "ID", "прости я не знаю"), (media.WATCH + "B2", "Маша")],
                                                         "Серега Пират"))
    rate = iter([None, 48000, None, 48000])  # сначала трек ищется, звука ещё нет
    monkeypatch.setattr(media, "ipc", lambda cmd: next(rate) if "audio-params" in cmd[1] else "прости я не знаю")
    assert media.play("Серёга Пират") == "Мой мир — Пират Серёга"
    (media.CACHE / "B2").write_bytes(b"x")  # второй трек уже скачан: играем файл
    out = media.play("Серёга Пират", artist=True)
    assert "Серега Пират" in out and "популярн" in out and "прости я не знаю" in out
    assert ran[1][-8:] == ["--{", "--force-media-title=прости я не знаю", media.WATCH + "ID", "--}",
                           "--{", "--force-media-title=Маша", str(media.CACHE / "B2"), "--}"]


def test_unknown_artist_plays_nothing(monkeypatch):
    # незнакомое имя: лучше ничего, чем случайный ролик с похожими словами
    from jarvis import media
    media._remember("Серега Пират")
    monkeypatch.setattr(media, "stop", lambda: pytest.fail("прежняя музыка играет дальше"))
    monkeypatch.setattr(media.subprocess, "Popen", lambda *a, **k: pytest.fail("нечего запускать"))
    monkeypatch.setattr(media, "find_artist", lambda q: None)
    monkeypatch.setattr(media, "find_track", lambda q: (media.WATCH + "X", "Godstin — Curse of the EXE"))
    back = []
    monkeypatch.setattr(media, "pause_others", lambda: ["spotify"])
    monkeypatch.setattr(media, "resume_players", back.extend)
    out = tools.t_play_music(None, "The Exe Curse", artist=True)
    assert out.startswith("Ошибка") and "расслышано" in out and "Godstin" in out
    assert back == ["spotify"]  # поставленное на паузу ради неудачного поиска возвращаем


def test_artists_heard_in_spotify_are_remembered(monkeypatch):
    import types
    from jarvis import media
    monkeypatch.setattr(media, "ipc", lambda cmd: None)
    monkeypatch.setattr(media.subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        stdout="spotify\tskrillex, someone — astral step [Playing]\nfirefox\tБлогер — Обзор [Paused]\n"))
    assert "astral step" in media.now_playing() and media._known() == ["skrillex"]
    assert media._sounds_like("скриллекс") == "skrillex" and media._sounds_like("Баста") == ""


@pytest.mark.skipif(not shutil.which("mpv"), reason="нет mpv")
def test_track_from_the_cache_keeps_its_title(tmp_path):
    """Скачан раньше, в этот раз качать нечего — в «что играет» было бы «CCC»."""
    import subprocess
    import wave
    from jarvis import media
    for name in ("AAA", "CCC"):
        with wave.open(str(tmp_path / name), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000); w.writeframes(b"\0\0" * 8000)
    (tmp_path / "CCC.title").write_text("где")
    out = subprocess.run(["mpv", "--no-config", "--ao=null", "--no-video", "--ytdl=no", f"--script={media.PRELOAD}",
                          f"--script-opts=jarvis-cache={tmp_path},jarvis-ytdl=/bin/false",
                          "--term-playing-msg=играет ${media-title}", str(tmp_path / "AAA"), media.WATCH + "CCC"],
                         capture_output=True, text=True, timeout=30).stdout
    assert "играет где" in out


def test_music_cache_drops_oldest(monkeypatch, tmp_path):
    from jarvis import media
    monkeypatch.setattr(media, "CACHE", tmp_path)
    monkeypatch.setattr(media, "CACHE_MAX", 25)
    for i, name in enumerate(["старый", "средний", "новый"]):
        (tmp_path / name).write_bytes(b"x" * 10)
        os.utime(tmp_path / name, (i, i))
    media._prune()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["новый", "средний"]


@pytest.mark.skipif(not shutil.which("mpv"), reason="нет mpv")
def test_next_tracks_are_downloaded_before_they_play(monkeypatch, tmp_path):
    """16.12: между треками 5–9 с тишины — mpv искал следующий, когда он уже должен был играть. Настоящий mpv, звук в никуда."""
    import subprocess
    import wave
    from jarvis import media
    cache, calls = tmp_path / "music", tmp_path / "calls"
    cache.mkdir()
    (cache / "CCC.title").write_text("Своё название")  # media.play знает его из YouTube Music
    for name, seconds in (("AAA", 3), ("sample", 1)):
        with wave.open(str(cache / name if name == "AAA" else tmp_path / name), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000); w.writeframes(b"\0\0" * 8000 * seconds)
    ytdl = tmp_path / "yt-dlp"  # «скачивает» за треть секунды; трек BAD недоступен
    ytdl.write_text(f"""#!/bin/sh
for url; do :; done
id="${{url##*=}}"; echo "$id" >> {calls}
sleep 0.3
[ "$id" = BAD ] && exit 1
cp {tmp_path}/sample {cache}/"$id"; echo "Трек $id"
""")
    ytdl.chmod(0o755)
    log = tmp_path / "log"
    W = media.WATCH
    subprocess.run(["mpv", "--no-config", "--ao=null", "--no-video", "--ytdl=no", f"--script={media.PRELOAD}",
                    f"--script-opts=jarvis-cache={cache},jarvis-ytdl={ytdl}", "--term-playing-msg=играет ${path} / ${media-title}",
                    str(cache / "AAA"), W + "BBB", W + "BAD", W + "CCC"], stdout=log.open("w"), stderr=subprocess.STDOUT, timeout=30)
    played = [l.removeprefix("играет ") for l in log.read_text().splitlines() if l.startswith("играет ")]
    assert played == [f"{cache}/AAA / AAA", f"{cache}/BBB / Трек BBB", f"{cache}/CCC / Своё название"]
    assert sorted(calls.read_text().split()) == ["BAD", "BBB", "CCC"]  # каждый один раз, неудачный не мучаем


def test_claude_filler_before_silent_tool_call():
    import queue
    import threading
    from jarvis import claude_brain as cb
    evs = [{"type": "stream_event", "event": {"type": "message_start"}},
           {"type": "stream_event", "event": {"type": "content_block_start", "content_block": {"type": "tool_use"}}},
           {"type": "stream_event", "event": {"type": "message_start"}},
           {"type": "stream_event", "event": {"type": "content_block_delta",
                                              "delta": {"type": "text_delta", "text": "Сорок один процент."}}},
           {"type": "result"}]
    b = cb.ClaudeBrain.__new__(cb.ClaudeBrain)
    b.events = queue.Queue()
    b._send = lambda obj: [b.events.put(e) for e in evs]  # _turn чистит очередь до отправки
    out = list(b._turn("x", threading.Event()))
    assert out[0].strip() in cb.FILLERS and out[0].endswith(" ")
    assert "".join(out[1:]) == "Сорок один процент."


def _claude_turn(evs):
    import queue
    import threading
    from jarvis import claude_brain as cb
    b = cb.ClaudeBrain.__new__(cb.ClaudeBrain)
    b.events = queue.Queue()
    b._send = lambda obj: [b.events.put(e) for e in evs]  # _turn чистит очередь до отправки
    return list(b._turn("x", threading.Event()))


def _tool_start(name):
    return {"type": "stream_event", "event": {"type": "content_block_start",
                                              "content_block": {"type": "tool_use", "name": name}}}


def _tool_args(part):
    return {"type": "stream_event", "event": {"type": "content_block_delta",
                                              "delta": {"type": "input_json_delta", "partial_json": part}}}


_TOOL_STOP = {"type": "stream_event", "event": {"type": "content_block_stop"}}
_SAID = {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Готово."}}}
_NEW_MESSAGE = {"type": "stream_event", "event": {"type": "message_start"}}


@pytest.mark.parametrize("name,args,expect", [
    ("mcp__jarvis__open_app", ['{"name": "telegram"}'], "Открываю."),
    ("mcp__jarvis__web_search", ['{"query": "x"}'], "Ищу."),
    ("mcp__jarvis__media", ['{"act', 'ion": "ne', 'xt"}'], "Хорошо."),     # действие — согласие
    ("mcp__jarvis__media", ['{"action": "status"}'], "Смотрю."),           # вопрос — «Хорошо» не к месту
    ("mcp__jarvis__windows", ['{"action":"list"}'], "Смотрю."),
    ("mcp__jarvis__volume", [], "Хорошо."),                                 # аргументы так и не пришли
    ("mcp__jarvis__delegate", ['{"task": "почини сайт"}'], "Принял."),
])
def test_claude_names_the_action_instead_of_filler(name, args, expect):
    """«Открой телеграм» звучало как «Секунду. Телеграм открыт»: инструмент известен — говорим по делу."""
    out = _claude_turn([_NEW_MESSAGE, _tool_start(name), *map(_tool_args, args), _TOOL_STOP,
                        _NEW_MESSAGE, _SAID, {"type": "result"}])
    assert out[0] == expect + " "
    assert "".join(out[1:]) == "Готово."


def test_claude_filler_stays_for_slow_tools():
    from jarvis import claude_brain as cb
    out = _claude_turn([_NEW_MESSAGE, _tool_start("Bash"), _tool_args('{"command": "ls"}'), _TOOL_STOP,
                        _NEW_MESSAGE, _SAID, {"type": "result"}])
    assert out[0].strip() in cb.FILLERS


def test_claude_no_ack_after_own_words():
    said = {"type": "stream_event", "event": {"type": "content_block_delta",
                                              "delta": {"type": "text_delta", "text": "Открываю почту."}}}
    out = _claude_turn([_NEW_MESSAGE, said, _tool_start("mcp__jarvis__open_url"), _TOOL_STOP, {"type": "result"}])
    assert "".join(out) == "Открываю почту. "


def test_first_sentence_streams_immediately():
    from jarvis.brain import drop_repeated_sentences
    seen = []

    def gen():
        for d in ["Добрый ", "вечер, ", "сэр. ", "Готово.", "Готово."]:
            yield d
            seen.append(d)

    out = []
    for piece in drop_repeated_sentences(gen()):
        out.append((piece, len(seen)))
    assert out[0] == ("Добрый ", 0)  # первый кусок ушёл до того, как пришёл второй
    assert "".join(p for p, _ in out) == "Добрый вечер, сэр. Готово."


def test_cancelled_agent_task_is_not_restarted(tmp_path, monkeypatch):
    """«Перестань смотреть домашку» убивает claude (код 143); повторного запуска быть не должно."""
    import json, subprocess
    from jarvis import claude_agent
    agent = claude_agent.ClaudeAgent(tmp_path / "s.json")
    agent._save("bg", "old-session")
    calls = []

    def fake_run(self, cmd, timeout, env, *_):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 143, stdout="", stderr="")

    monkeypatch.setattr(claude_agent.ClaudeAgent, "_exec", fake_run)
    assert "остановлена" in agent.run("Что по домашке на следующую неделю?", background=True)
    assert len(calls) == 1


def test_recall_finds_claude_notes(tmp_path):
    from jarvis.memory import search_notes
    d = tmp_path / "-home-x" / "memory"
    d.mkdir(parents=True)
    (d / "rgb.md").write_text("---\nname: rgb\n---\n\nКоврик Corsair MM700 светится от OpenRGB.\n\nПро другое.\n",
                              encoding="utf-8")
    (d / "MEMORY.md").write_text("- [RGB](rgb.md) — Corsair\n", encoding="utf-8")
    hits = search_notes("коврик corsair", tmp_path)
    assert hits == ["rgb: Коврик Corsair MM700 светится от OpenRGB."]


def test_blocked_page_is_read_by_the_real_browser(monkeypatch):
    # магазин отвечал 403, и Джарвис говорил «сайт не отдаёт страницу»
    monkeypatch.setattr(tools.HTTP, "get", lambda url: httpx.Response(403, request=httpx.Request("GET", url)))
    monkeypatch.setattr(tools, "_camoufox", lambda url: "Matt 2.0 mėlynas dėklas €3,99")
    assert "3,99" in tools.t_read_webpage(None, "https://shop.example/x")


def test_search_tries_the_next_engine(monkeypatch):
    import ddgs

    tried = []

    class Fake:
        def __init__(self, timeout):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def text(self, query, max_results, region, backend):
            tried.append(backend)
            if len(tried) < 3:
                raise ddgs.exceptions.DDGSException("No results found.")
            return [{"title": "Dėklas", "body": "3,99 €", "href": "https://kama.lt/p"}]

    monkeypatch.setattr(ddgs, "DDGS", Fake)
    assert "kama.lt" in tools.t_web_search(None, "iphone 17 dėklas") and tried == ["auto", "yahoo", "auto"]


def test_only_background_tasks_get_the_browser(tmp_path):
    import json as j

    from jarvis.claude_brain import mcp_config
    voice = j.loads(mcp_config(tmp_path / "v.json").read_text())["mcpServers"]
    agent = j.loads(mcp_config(tmp_path / "a.json", browser=True).read_text())["mcpServers"]
    assert "camoufox" not in voice and "camoufox" in agent  # схемы Camoufox — ~100 тыс. знаков на каждый ход


def _script_app(tmp_path, monkeypatch, body="import time\ntime.sleep(300)\n"):
    """Программа как сканер: python-скрипт из ярлыка, окно Tk."""
    import subprocess, sys, time
    from jarvis import tools
    script = tmp_path / "app.py"
    script.write_text(body)
    p = subprocess.Popen([sys.executable, str(script)])
    (tmp_path / "scanapp.desktop").write_text(
        f"[Desktop Entry]\nType=Application\nName=Scan App\nExec=uwsm app -- {sys.executable} {script}\n")
    monkeypatch.setattr(tools, "APP_DIRS", [tmp_path])
    monkeypatch.setattr(tools, "hypr_json", lambda what: [
        {"class": "Tk", "title": "Automatinis", "pid": p.pid, "mapped": True, "workspace": {"name": "4", "id": 4}}])
    monkeypatch.setattr(tools, "run_on_workspace", lambda *a: pytest.fail("открыл вторую копию"))
    time.sleep(0.5)
    return p


def test_python_program_is_found_by_its_shortcut(tmp_path, monkeypatch):
    # 20.11: окно сканера — «Tk», процесс — python: quit_app отвечал «не запущена», open_app открыл ещё две копии
    from jarvis import tools
    p = _script_app(tmp_path, monkeypatch)
    try:
        assert "уже открыт на столе 4" in tools.t_open_app(None, "scanapp")
        assert not tools.app_pids("scan")  # начало названия — ещё не эта программа
        assert tools.quit_app("scanapp").endswith("закрыт.")
        assert p.wait(timeout=5) is not None
    finally:
        p.kill()


def test_a_process_that_only_mentions_the_script_is_not_the_program(tmp_path, monkeypatch):
    # редактор или tail с путём к app.py в аргументах — не сканер, закрывать его нельзя
    import subprocess, sys, time
    from jarvis import tools
    p = _script_app(tmp_path, monkeypatch)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)", str(tmp_path / "app.py")])
    time.sleep(0.3)
    try:
        assert tools.app_pids("scanapp") == {p.pid}
    finally:
        other.kill()
        p.kill()


def test_program_is_not_closed_while_it_scans(tmp_path, monkeypatch):
    import shutil
    from jarvis import tools
    fake = tmp_path / "scanimage"
    shutil.copy(shutil.which("sleep"), fake)
    p = _script_app(tmp_path, monkeypatch, f"import subprocess\nsubprocess.run([{str(fake)!r}, '300'])\n")
    try:
        assert "сканирует" in tools.quit_app("scanapp")
        assert p.poll() is None
    finally:
        import psutil
        for ch in psutil.Process(p.pid).children(recursive=True):
            ch.kill()
        p.kill()


# ── ask_vision: общий дедлайн ─────────────────────────────────────────────────

def _vision_run(monkeypatch, steps):
    """steps: по одному на попытку — (сколько «прошло» секунд, ответ или исключение). Возвращает (timeouts, результат)."""
    from types import SimpleNamespace
    clock = [1000.0]
    timeouts = []
    it = iter(steps)

    def post(url, json, headers, timeout):
        timeouts.append(timeout)
        spent, res = next(it)
        clock[0] += spent
        if isinstance(res, Exception):
            raise res
        return res

    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(tools.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(tools.httpx, "post", post)
    s = SimpleNamespace(vision_model="a", gemini_model="b")
    try:
        out = tools.ask_vision(s, b"img", "q")
    except RuntimeError as e:
        out = e
    return timeouts, out


def test_vision_deadline_first_capped_second_gets_remainder(monkeypatch):
    t = httpx.TimeoutException("t")
    ok = httpx.Response(200, json={"choices": [{"message": {"content": "ответ"}}]})
    timeouts, out = _vision_run(monkeypatch, [(12.0, t), (3.0, ok)])
    assert timeouts[0] == 12 and timeouts[1] == pytest.approx(8.0)
    assert out == "ответ"


def test_vision_second_skipped_when_under_3s_left(monkeypatch):
    t = httpx.TimeoutException("t")
    timeouts, out = _vision_run(monkeypatch, [(18.0, t)])
    assert len(timeouts) == 1 and isinstance(out, RuntimeError)


# ── Claude: stderr процесса не теряется ───────────────────────────────────────

def test_claude_stderr_tail_logged(tmp_path, monkeypatch, caplog):
    import sys
    from jarvis.claude_brain import ClaudeBrain, ClaudeUnavailable
    b = ClaudeBrain("m", tmp_path, lambda: "sys")
    monkeypatch.setattr(b, "cmd", lambda: [sys.executable, "-c", "import sys; sys.stderr.write('auth-expired-marker\\n')"])
    with caplog.at_level("WARNING", logger="jarvis.claude"):
        with pytest.raises(ClaudeUnavailable):
            list(b.ask("привет", __import__("threading").Event()))
    assert "auth-expired-marker" in caplog.text


# ── Mic: переполнения считаются и логируются раз в минуту ────────────────────

def test_mic_overflow_counted_and_reported_once_a_minute(monkeypatch, caplog):
    clock = [100.0]
    monkeypatch.setattr(hearing.time, "monotonic", lambda: clock[0])
    m = hearing.Mic()
    blk = np.zeros((hearing.BLOCK, 1), dtype=np.int16)
    m._on_audio(blk, hearing.BLOCK, None, "input overflow")
    m._on_audio(blk, hearing.BLOCK, None, None)
    with caplog.at_level("WARNING", logger="jarvis.hearing"):
        m.read(0.01)
        assert "mic" not in caplog.text  # минута ещё не прошла с последнего отчёта
        clock[0] += 61
        m.read(0.01)
    assert "1" in caplog.text and "mic" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger="jarvis.hearing"):
        clock[0] += 61
        m.read(0.01)
    assert caplog.text == ""  # счётчики обнулены


def test_cancel_reminders_is_case_and_yo_insensitive(tmp_path):
    m = Memory(tmp_path / "m.db")
    due = time.time() + 600
    m.add_reminder(due, "Позвонить Серёже")
    m.add_reminder(due, "чай", "timer")
    assert m.cancel_reminders("") == 0 and m.cancel_reminders("   ") == 0  # пустой запрос не отменяет всё
    assert m.cancel_reminders("сереже") == 1
    assert [r[2] for r in m.pending_reminders()] == ["чай"]
    assert m.cancel_reminders(" Всё ") == 1 and m.pending_reminders() == []


def test_empty_news_fall_back_to_the_usual_search(monkeypatch):
    """16.12 15:49: новостей о сериале нет — инструмент возвращал ошибку DDGSException вместо обычного поиска."""
    import ddgs
    from ddgs.exceptions import DDGSException
    from jarvis import tools

    class Fake:
        def __init__(self, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def news(self, *a, **kw): raise DDGSException("No results found.")
        def text(self, *a, **kw): return [{"title": "Ninjago", "body": "сезон 5", "href": "https://x"}]

    monkeypatch.setattr(ddgs, "DDGS", Fake)
    assert "сезон 5" in tools.t_web_search(None, "Ниндзяго новый сезон", news=True)


def test_cyrillic_query_matches_latin_title():
    from jarvis import media
    title = media._tokens("SKRILLEX - Bangarang remix")
    assert media._match({"скриллекс", "бангаранг", "ремикс"}, title) == 1
    assert media._match({"банька"}, title) == 0
