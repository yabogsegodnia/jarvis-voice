"""Разговор: имя, эхо, окно продолжения, поток речи. Фразы — настоящие, из лога Джарвиса (ноябрь 2026)."""
import os
import queue
import threading
import time
from types import SimpleNamespace

os.environ["JARVIS_DRY_RUN"] = "1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from jarvis import brain, claude_agent, claude_brain, hearing, persona, voice  # noqa: E402
from jarvis.config import Settings  # noqa: E402
from jarvis.daemon import Capture, Jarvis, Verify, keeps_listening  # noqa: E402

WAKE = ["джарвис", "джервис"]


# ── имя ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "Я её в сервис отвёз.", "Третий сервис.", "VPN-сервис, так что выбирай", "Настройка сервиса.",
    "В настройках сервиса я переключаю.", "Чарльз Дарвин был прав", "Катанрон!", "Что ж так лагаешь?",
    "Держарусь.", "Джонс.", "Нормально это?", "Подёмак.", "Через", "Резко не пришёл через 20.",
    "Помнишь Медузу через шесть?", "Угодно, но у тебя через 45",
])
def test_real_words_are_not_the_name(text):
    assert not hearing.split_wake(text, WAKE, search_words=50)[0]


@pytest.mark.parametrize("text", [
    "Джарвис.", "Джарвес.", "Дарвес.", "Джарис.", "Дарвис.", "Джарес.", "арвис.", "ервис. Трек на паузу.",
    "Чарвиз.", "Чаервис.", "На на экран. Джавис.", "Джаревес.", "Дарвеес.", "аервис.", "Джарфис.", "Джаррис?",
    "жарвиiс.", "Джерлис.", "Джариф.", "Джарест.", "Джавеес.", "Джарби, что-то?", "Эй, Джарлис.",
])
def test_name_as_recognition_writes_it(text):
    assert hearing.split_wake(text, WAKE, search_words=50)[0]


def test_own_words_are_echo():
    said = "В настройках сервиса я переключателя языка не знаю, это Джарвис говорит"
    assert hearing.in_echo("сервиса", said)
    assert hearing.in_echo("Джарвес", said)  # своё имя, услышанное из колонок
    assert not hearing.in_echo("Джарвис", "Сейчас у вас открыты горячие клавиши")


# ── демон: заглушка без микрофона, голоса и модели ─────────────────────────────

def daemon(heard="", reply="Сейчас семь градусов.", playing=False, paused=(), provider="claude:sonnet"):
    j = Jarvis.__new__(Jarvis)
    j.s = Settings()
    j.lock = threading.RLock()
    j.state, j.capture, j.verify, j.followup_until = "busy", None, None, 0.0
    j.paused_players, j.use_mic = list(paused), False
    j.speaking_text, j.cancel, j.turn_thread = "", threading.Event(), None
    j.brain = SimpleNamespace(end_conversation=False, last_provider=provider)
    noop = SimpleNamespace(reset=lambda: None)
    j.spot_wake, j.spot_busy, j.vad = noop, noop, noop
    j.stt = lambda audio, skip=None: heard
    j.voice = SimpleNamespace(player=SimpleNamespace(play=lambda *_: None), stop=lambda: None)
    j.sfx = {"wake": None, "stop": None}
    j.mic = SimpleNamespace(preroll=lambda s: [])
    j.resumed, j.turns = [], []
    j._resume_players = lambda: j.resumed.append(True)
    j._media_playing = lambda: playing
    j._start_turn = lambda **kw: j.turns.append(kw)

    def answer(text, cancel, by_name=True):
        j.speaking_text = reply
        return bool(reply)

    j._answer = answer
    return j


def test_window_after_a_plain_answer():
    j = daemon()
    j._turn("почему так мало кадров", None, threading.Event())
    assert j.followup_until > time.time() + 5  # следующую реплику можно сказать без имени
    assert not j.resumed


@pytest.mark.parametrize("kw", [
    {"reply": "Следующий.", "provider": "fast"},           # мгновенная команда
    {"reply": "Включаю Градусов.", "playing": True},       # заиграла музыка: окно ловило бы песню
    {"reply": "Ещё семь минут.", "paused": ["spotify"]},   # музыка на паузе ради ответа — вернуть сразу
])
def test_no_window_while_music_or_after_a_command(kw):
    j = daemon(**kw)
    j._turn("текст", None, threading.Event())
    assert j.followup_until == 0
    assert j.resumed


def test_question_opens_window_even_with_paused_music():
    j = daemon(reply="Какой файл включить?", paused=["spotify"])
    j._turn("включи", None, threading.Event())
    assert j.followup_until > time.time()
    assert not j.resumed


def test_silent_reply_keeps_the_rest_of_the_window_without_extending_it():
    end = time.time() + 4
    j = daemon(reply="")
    j._turn("да не обошёл, блядь", None, threading.Event(), window_end=end)
    assert j.followup_until == end  # разговор не закрыт, но и не вечен: болтовня в игре его не продлевает
    assert not j.resumed


def test_silent_reply_outside_a_conversation_returns_the_music():
    j = daemon(reply="")
    j._turn("третий сервис", None, threading.Event())
    assert j.followup_until == 0
    assert j.resumed


def test_dry_run_does_not_touch_the_real_player(monkeypatch):
    """05.11 14:33: сквозной тест ставил на паузу настоящий Spotify владельца."""
    from jarvis import media

    def boom(*_):
        raise AssertionError("тест добрался до настоящего плеера")

    monkeypatch.setattr(media, "playing_players", boom)
    monkeypatch.setattr(media, "pause_players", boom)
    j = Jarvis.__new__(Jarvis)
    j.paused_players = []
    j._duck()
    assert j._media_playing() is False


def test_keeps_listening_rules():
    assert keeps_listening("Какой файл?", "fast", False, False)
    assert keeps_listening("Около восьми.", "claude:sonnet", False, False)
    assert not keeps_listening("Тише.", "fast", False, False)
    assert not keeps_listening("Включаю.", "claude:sonnet", False, True)
    assert not keeps_listening("Около восьми.", "claude:sonnet", True, False)


def capture(mode, voiced=1.0, window_end=0.0):
    return Capture(mode, blocks=[np.zeros(1600, dtype=np.int16)], speech=True, voiced=voiced, window_end=window_end)


def test_noise_in_the_window_does_not_close_it():
    end = time.time() + 5
    j = daemon(heard="М.")
    j.state = "capture"
    j._finish_capture(capture("followup", voiced=0.1, window_end=end))
    assert (j.state, j.followup_until) == ("idle", end)
    assert not j.turns and not j.resumed


def test_empty_recognition_in_the_window_does_not_close_it():
    end = time.time() + 5
    j = daemon(heard="")
    j._finish_capture(capture("followup", window_end=end))
    assert (j.state, j.followup_until) == ("idle", end)


def test_stop_word_closes_the_window():
    j = daemon(heard="Хватит.")
    j._finish_capture(capture("followup", window_end=time.time() + 5))
    assert j.followup_until == 0
    assert j.resumed


def test_followup_without_name_is_marked_for_the_model():
    end = time.time() + 5
    j = daemon(heard="Почему так?")
    j._finish_capture(capture("followup", window_end=end))
    assert j.turns == [{"text": "Почему так?", "by_name": False, "window_end": end}]


@pytest.mark.parametrize("mode,heard", [("followup", "Джарвис, почему так?"), ("wake", "Джарвис, почему так?"),
                                        ("listen", "почему так?")])
def test_name_or_listen_means_addressed(mode, heard):
    j = daemon(heard=heard)
    j._finish_capture(capture(mode))
    assert j.turns[0]["text"] == "почему так?"
    assert j.turns[0]["by_name"] is True


def test_phrase_after_a_confirmed_name_is_kept_even_if_the_name_is_garbled():
    # 20.11 13:07: имя подтвердила проверка перебивания, а в 20-секундной фразе распознавание склеило его
    # с соседним словом («трогалервис») — жалоба владельца пропала как «ложное срабатывание спота»
    heard = "Я не трогалервис сканер. Мне не нужен никакой Simple Scan, мне нужна моя программа."
    j = daemon(heard=heard)
    j._finish_capture(capture("wake"))
    assert j.turns and j.turns[0]["text"] == heard
    assert j.turns[0]["by_name"] is True


def test_begin_followup_capture_remembers_the_deadline():
    j = daemon()
    end = time.time() + 5
    j.followup_until = end
    j._begin_capture("followup", preroll=0.4)
    assert j.capture.window_end == end
    assert j.followup_until == 0


def verify(j, heard):
    j.stt = lambda audio, skip=None: heard
    j.verify = Verify("barge", 0.0, [np.zeros(1600, dtype=np.int16)])
    j._on_verify(np.zeros(1440, dtype=np.int16))


def test_own_voice_does_not_interrupt():
    """05.11 11:02:11: из колонок услышал «настройка сервиса», принял за имя, ответил сам себе."""
    j = daemon()
    j.speaking_text = "В настройках сервиса я переключателя языка не знаю"
    verify(j, "Настройка сервиса.")
    assert not j.cancel.is_set()


def test_owner_interrupts_by_name():
    j = daemon()
    j.speaking_text = "Сейчас у вас открыты горячие клавиши"
    verify(j, "Джарвис, стой.")
    assert j.cancel.is_set()


# ── поток речи ─────────────────────────────────────────────────────────────────

def _fake_claude(events):
    c = claude_brain.ClaudeBrain.__new__(claude_brain.ClaudeBrain)
    c.events = queue.Queue()
    # _turn перед отправкой выбрасывает хвосты прошлого хода, поэтому события приходят уже после отправки
    c._send = lambda obj: [c.events.put(e) for e in events]
    return c


def _text(t):
    return {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": t}}}


def _tool():
    return {"type": "stream_event", "event": {"type": "content_block_start", "content_block": {"type": "tool_use", "name": "x"}}}


def _speak(c):
    """Весь путь текста до голоса; flush не вызываем: важно, что голос получил фразу сам, а не в конце хода."""
    sp = voice.SentenceSplitter()
    spoken = []
    for d in brain.drop_repeated_sentences(c._turn("x", threading.Event())):
        spoken += sp.feed(d)
    return spoken


def test_phrase_before_a_tool_is_spoken_at_once():
    """05.11 09:31: «Секунду, смотрю.» готово через 1.86 с, а прозвучало через 13.89 с — ждало конца ping."""
    assert _speak(_fake_claude([_text("Секунду, "), _text("смотрю."), _tool(), {"type": "result"}])) == ["Секунду, смотрю."]


def test_phrase_without_a_full_stop_before_a_tool_too():
    assert _speak(_fake_claude([_text("Смотрю"), _tool(), {"type": "result"}])) == ["Смотрю."]


def test_text_after_a_tool_is_separated_once():
    start = {"type": "stream_event", "event": {"type": "message_start"}}
    c = _fake_claude([_text("Смотрю."), _tool(), start, _text("Порт занят."), {"type": "result"}])
    assert "".join(c._turn("x", threading.Event())) == "Смотрю. Порт занят."


def test_filler_does_not_collide_with_the_answer():
    """«Сейчас. Сейчас у вас открыты горячие клавиши.»"""
    assert all(not f.startswith("Сейчас") for f in claude_brain.FILLERS)


# ── голосовая сессия: только то, что нужно для разговора ───────────────────────

def test_voice_session_is_light(tmp_path):
    c = claude_brain.ClaudeBrain("sonnet", tmp_path, lambda: "характер и правила")
    cmd = c.cmd()
    assert cmd[cmd.index("--system-prompt") + 1] == "характер и правила"
    assert "--append-system-prompt" not in cmd
    assert "--disable-slash-commands" in cmd
    env = c.env()
    assert env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"  # глобальные инструкции для кода — не для голоса
    assert env["CLAUDE_CODE_DISABLE_THINKING"] == "1"


def test_new_session_gets_fresh_lessons(tmp_path):
    prompts = iter(["старое", "с новым уроком"])
    c = claude_brain.ClaudeBrain("sonnet", tmp_path, lambda: next(prompts))
    first, second = c.cmd(), c.cmd()
    assert "старое" in first and "с новым уроком" in second


def test_message_marks_speech_without_the_name():
    b = brain.Brain.__new__(brain.Brain)
    b.memory = SimpleNamespace(recent=lambda *_: [])
    b.claude_seen = 0
    b._situation = lambda: {}
    assert persona.NO_NAME in b._claude_message("почему так", by_name=False)
    assert persona.NO_NAME not in b._claude_message("почему так", by_name=True)


# ── что написано в промпте ─────────────────────────────────────────────────────

def test_prompt_has_the_rules_that_matter():
    p = persona.claude_system("душа", "")
    for phrase in ("скажите, и я", "буфер", "Манера:", persona.SILENT):
        assert phrase in p
    assert "Манера:" in persona.RULES  # у запасного мозга те же правила речи


# ── произношение ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,says", [
    ("Нажмите Ctrl+G", "контрол джи"),
    ("Alt+Shift", "альт шифт"),
    ("Win+Space", "вин пробел"),
    ("GeForce Now", "джифорс нау"),
    ("Keyboard layout", "кейборд лэйаут"),
    ("MMR", "эм-эм-ар"),
    ("ММР", "эм-эм-эр"),
    ("USB", "ю-эс-би"),
])
def test_silero_reads_keys_and_abbreviations(text, says):
    assert says in voice.prepare_for_silero(text)


@pytest.mark.parametrize("text,says", [
    ("Сейчас 20:05, сэр.", "Сейчас двадцать ноль пять, сэр."),  # было «двадцать пять» — на слух 20:25
    ("Сейчас 09:00.", "Сейчас девять ноль ноль."),
    ("Сработает в 18:05:00.", "Сработает в восемнадцать ноль пять ноль ноль."),
    ("Сейчас 20:54.", "Сейчас двадцать пятьдесят четыре."),
    ("Открыто 10:00–12:00.", "Открыто десять ноль ноль до двенадцать ноль ноль."),
])
def test_clock_time_keeps_the_zeros(text, says):
    assert voice.prepare_for_silero(text) == says


def test_russian_words_stay_as_they_are():
    assert voice.prepare_for_silero("Он сказал ПК") == "Он сказал пэ-кэ"
    assert voice.prepare_for_silero("Сегодня в США") == "Сегодня в США"


@pytest.mark.parametrize("text,says", [
    ("Лежит в /home/alex/jarvis/x.py, там", "Лежит в путь, там"),
    ("Смотри ~/jarvis/logs.", "Смотри путь."),
    ("Ветер 5 м/с", "Ветер 5 м/с"),
])
def test_paths_are_not_dictated(text, says):
    assert voice.clean_for_speech(text) == says


def test_cold_session_warms_up_when_his_name_is_heard(tmp_path, monkeypatch):
    # после 3 ч простоя первый ответ ждал запуска сессии 3–8 с; имя слышно раньше, чем фраза закончится
    c = claude_brain.ClaudeBrain("sonnet", tmp_path, lambda: "x")
    c.proc = SimpleNamespace(poll=lambda: None)
    c.last_use = time.time() - claude_brain.RESET_AFTER - 1
    calls = []
    monkeypatch.setattr(c, "stop", lambda: calls.append("stop"))
    monkeypatch.setattr(c, "_spawn", lambda warm=False: calls.append(("spawn", warm)))
    c.prewarm()
    c.warm_thread.join(1)
    assert calls == ["stop", ("spawn", True)]


def test_fresh_session_is_left_alone(tmp_path, monkeypatch):
    c = claude_brain.ClaudeBrain("sonnet", tmp_path, lambda: "x")
    c.proc = SimpleNamespace(poll=lambda: None)
    c.last_use = time.time()
    monkeypatch.setattr(c, "_spawn", lambda warm=False: pytest.fail("лишний запуск"))
    c.prewarm()


def test_claude_limit_is_said_once_and_not_retried():
    # 09.11, 13.11: лимит Claude — Groq отвечал молча и хуже, а каждый ход снова тратил 1–2 с на заведомый отказ
    b = brain.Brain.__new__(brain.Brain)
    b.settings, b.claude_seen = Settings(), 0
    calls = []

    def claude(*_a, **_k):
        calls.append(1)
        raise claude_brain.ClaudeUnavailable("claude: You've hit your 5-hour limit · resets 11pm")
        yield

    b.claude_brain = SimpleNamespace(available=lambda: True)
    b._claude = claude
    b._messages = lambda text: []
    b._run = lambda messages, cancel: iter(["Ответ."])
    b._log_turn = lambda *a: None
    first = "".join(b.respond("почему небо синее"))
    second = "".join(b.respond("а закат красный почему"))
    assert first.startswith(persona.CLAUDE_DOWN) and second == "Ответ." and len(calls) == 1


# ── повторный зов (11.12 16:23) ────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "А-а, Джарвис. Джарвес.", "А-а. Джарвис. Джарвис. Джарвис.", "Джарвес.", "Эй, Джарвис, Джарвис!",
])
def test_repeated_name_is_only_a_call(text):
    assert hearing.only_name(text, WAKE)


@pytest.mark.parametrize("text", [
    "Джарвис, включи свет.", "А-а, рвес.", "А-а.", "", "Джарвис, а что?", "Ну что там?",
    "Джарвис, 30.", "50, Джарвис.", "Джарвис, привет.", "Джарвис, мама.",
])
def test_a_request_is_not_only_a_call(text):
    assert not hearing.only_name(text, WAKE)


@pytest.mark.parametrize("mode", ["followup", "wake", "listen"])
def test_repeated_name_gets_a_signal_and_no_model_turn(mode):
    j = daemon(heard="А-а. Джарвис. Джарвис. Джарвис.")
    begun = []
    j._begin_capture = lambda m, preroll: begun.append(m)
    j._finish_capture(capture(mode, window_end=time.time() + 5))
    assert begun == ["listen"] and not j.turns


def test_name_alone_in_the_window_does_not_wait_longer():
    j = daemon()
    c = capture("followup")
    c.spec = SimpleNamespace(text="Джарвес.")
    assert j._pause_for(c) == j.s.end_silence


# ── подписка не принимается ────────────────────────────────────────────────────

def test_unpaid_subscription_is_not_called_a_limit():
    b = brain.Brain.__new__(brain.Brain)
    b.settings, b.claude_seen = Settings(), 0

    def claude(*_a, **_k):
        raise claude_brain.ClaudeUnavailable(
            "claude: Claude Code can't use your Claude subscription, usually because a payment is past due")
        yield

    b.claude_brain = SimpleNamespace(available=lambda: True)
    b._claude = claude
    b._messages = lambda text: []
    b._run = lambda messages, cancel: iter(["Ответ."])
    b._log_turn = lambda *a: None
    assert "".join(b.respond("почему небо синее")) == persona.CLAUDE_UNPAID + "Ответ."


@pytest.mark.parametrize("stdout", [
    '{"is_error": true, "result": "Claude Code can\'t use your Claude subscription, usually because a payment is past due"}',
    "Claude Code can't use your Claude subscription, usually because a payment is past due",
])
def test_background_task_reports_unpaid_in_russian(tmp_path, monkeypatch, stdout):
    agent = claude_agent.ClaudeAgent(tmp_path / "sessions.json")
    monkeypatch.setattr(agent, "_exec", lambda *a, **k: SimpleNamespace(stdout=stdout, stderr="", returncode=1))
    assert agent.run("проверь монитор") == claude_agent.UNPAID_REPORT


# ── числа и латиница вслух (11.12, монитор и кабель) ───────────────────────────

@pytest.mark.parametrize("text, says", [
    ("разрешением 2560×1440", "две тысячи пятьсот шестьдесят на одна тысяча четыреста сорок"),
    ("то есть 144 Гц на 4K.", "то есть сто сорок четыре герца на четыре ка."),
    ("частотой 60 Гц", "частотой шестьдесят герц"),
    ("внешний монитор MAG 275Q", "внешний монитор эм-эй-джи двести семьдесят пять кью"),
    ("проспекте, 125А", "проспекте, сто двадцать пять А"),
    ("переходник USB-C на DisplayPort", "переходник ю-эс-би-си на дисплей-порт"),
    ("Скорее всего, это HDCP.", "Скорее всего, это эйч-ди-си-пи."),
    ("по HDMI", "по эйч-ди-эм-ай"),
    ("памяти 16ГБ", "памяти шестнадцать гигабайт"),
    ("экран 2560x1440", "на одна тысяча"),
    ("слот x16", "слот икс шестнадцать"),
    ("плата ASUS", "плата асус"),
])
def test_units_and_abbreviations_are_readable(text, says):
    assert says in voice.prepare_for_silero(text)


# ── хвост своего ответа в окне продолжения (16.12 15:30:14) ─────────────────────

def test_own_tail_in_the_window_is_not_a_turn():
    j = daemon(heard="Он сам этому удивляется.")
    j.speaking_text, j.spoke_end = "Это не укладывается, и он сам этому удивляется.", time.time() - 1
    end = time.time() + 12
    j._finish_capture(capture("followup", window_end=end))
    assert not j.turns and j.state == "idle" and j.followup_until == end  # окно живо


def test_same_words_said_later_are_the_owner():
    j = daemon(heard="Он сам этому удивляется.")
    j.speaking_text, j.spoke_end = "Это не укладывается, и он сам этому удивляется.", time.time() - 10
    j._finish_capture(capture("followup", window_end=time.time() + 5))
    assert [t["text"] for t in j.turns] == ["Он сам этому удивляется."]


def test_answer_in_the_words_of_the_question_is_the_owner():
    j = daemon(heard="Включи свет в спальне.")
    j.speaking_text, j.spoke_end = "Нашёл. Включить свет в спальне?", time.time() - 1
    j._finish_capture(capture("followup", window_end=time.time() + 12))
    assert [t["text"] for t in j.turns] == ["Включи свет в спальне."]


def test_turn_remembers_when_it_stopped_talking():
    j = daemon()
    j._turn("погода", None, threading.Event())
    assert time.time() - j.spoke_end < 2


# ── имя, исказившееся в полной фразе (04.12 16:21, 16.12 15:06) ─────────────────

@pytest.mark.parametrize("heard", ["арвес.", "жаrvс.", "Дарвез."])
def test_garbled_name_alone_waits_for_the_command(heard):
    j = daemon(heard=heard)
    begun = []
    j._begin_capture = lambda m, preroll: begun.append(m)
    j._finish_capture(capture("wake"))
    assert begun == ["listen"] and not j.turns


@pytest.mark.parametrize("heard", ["трогалервис почему ты закрыл сканер", "Громче."])
def test_garbled_name_with_a_request_is_still_a_turn(heard):
    j = daemon(heard=heard)
    j._finish_capture(capture("wake"))
    assert [t["text"] for t in j.turns] == [heard]
