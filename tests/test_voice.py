"""Голос и звуки: обработка, частоты, запасной движок, настоящая модель, если она установлена."""
import os
import threading
import time
from types import SimpleNamespace

os.environ["JARVIS_DRY_RUN"] = "1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from jarvis import brain, hearing, persona, polish, sounds, stress, voice  # noqa: E402
from jarvis.config import MODELS, Settings  # noqa: E402

RATE = 44100


def tone(seconds=1.0, amp=0.5, freq=220.0, rate=RATE):
    t = np.arange(int(seconds * rate)) / rate
    return (np.sin(2 * np.pi * freq * t) * amp * 32767).astype(np.int16)


def rms(x):
    return float(np.sqrt((x.astype(np.float64) ** 2).mean())) / 32768


# ── обработка ──────────────────────────────────────────────────────────────────

def test_quiet_and_loud_phrases_come_out_equal():
    quiet, loud = polish.polish(tone(amp=0.05), RATE), polish.polish(tone(amp=0.6), RATE)
    assert quiet.dtype == np.int16 and abs(rms(quiet) - rms(loud)) / rms(loud) < 0.15


def test_rumble_is_removed_and_speech_range_stays():
    assert rms(polish.polish(tone(freq=30.0, amp=0.3), RATE)) < rms(polish.polish(tone(freq=300.0, amp=0.3), RATE))
    # без подравнивания громкости: сравниваем сами фильтры
    from scipy import signal
    chain = polish._chain(RATE)
    low = signal.sosfilt(chain, tone(freq=30.0).astype(np.float64))
    mid = signal.sosfilt(chain, tone(freq=300.0).astype(np.float64))
    harsh = signal.sosfilt(chain, tone(freq=9000.0).astype(np.float64))
    assert np.std(low[RATE // 2:]) < 0.3 * np.std(mid[RATE // 2:])
    assert np.std(harsh[RATE // 2:]) < np.std(mid[RATE // 2:])


def test_no_clicks_at_the_edges_and_no_clipping():
    out = polish.polish(tone(amp=0.99), RATE)
    assert abs(int(out[0])) < 400 and abs(int(out[-1])) < 400
    assert np.abs(out).max() < 32767


def test_silence_and_empty_stay_as_they_are():
    silent = np.zeros(1000, dtype=np.int16)
    assert (polish.polish(silent, RATE) == silent).all()
    assert polish.polish(np.zeros(0, dtype=np.int16), RATE).size == 0


@pytest.mark.parametrize("rate", [22050, 24000, 44100, 48000])
def test_every_engine_rate_works(rate):
    assert polish.polish(tone(rate=rate), rate).size == int(rate)


@pytest.mark.parametrize("rate", [24000, 44100, 48000])
def test_resampling_keeps_duration_and_pitch(rate):
    out = voice.to_out_rate(tone(seconds=1.0, freq=440.0, rate=rate), rate)
    assert abs(out.size - voice.OUT_RATE) <= 2
    peak = np.argmax(np.abs(np.fft.rfft(out))) * voice.OUT_RATE / out.size
    assert abs(peak - 440) < 3


# ── запасной движок ────────────────────────────────────────────────────────────

class Engine:
    def __init__(self, name, rate, fail=False):
        self.name, self.rate, self.fail, self.calls = name, rate, fail, 0

    def stream(self, text):
        self.calls += 1
        if self.fail:
            raise RuntimeError("модель сломалась")
        yield tone(seconds=0.5, rate=self.rate)


def make_voice(*engines, fx=True):
    v = voice.Voice.__new__(voice.Voice)
    v.s = Settings()
    v.s.voice_fx = fx
    v.engines, v._down_until, v.rvc, v.last_engine = list(engines), {}, None, ""
    return v


TEXT = "Длинная фраза, которая точно не попадает в кэш на диске, потому что в ней больше девяноста символов, вот так."


def drain(v, text=TEXT):
    seg = voice.Segment(text)
    v._synth_into(seg)
    return np.concatenate(list(seg.chunks(timeout=1)))


def test_broken_main_voice_falls_back_to_the_second():
    bad, good = Engine("supertonic", 44100, fail=True), Engine("silero", 24000)
    v = make_voice(bad, good)
    out = drain(v)
    assert v.last_engine == "silero"
    assert abs(out.size - voice.OUT_RATE // 2) < 50  # полсекунды на частоте вывода
    assert time.time() < v._down_until["supertonic"]  # какое-то время основной голос не дёргаем


def test_any_engine_comes_out_at_the_player_rate():
    for rate in (44100, 24000, 48000):
        assert abs(drain(make_voice(Engine("x", rate))).size - voice.OUT_RATE // 2) < 50


def test_streamed_pieces_join_without_clicks():
    """Gemini присылает куски по 20 мс: на стыках не должно быть ни провалов громкости, ни скачков."""
    e = Engine("gemini", 24000)
    e.pieces = True
    whole = tone(seconds=0.5, freq=440.0, rate=24000)
    e.stream = lambda text: (whole[i:i + 480] for i in range(0, whole.size, 480))
    out = drain(make_voice(e)).astype(np.float64)
    assert out.size == whole.size * 2
    body = out[200:-200]
    assert np.abs(np.diff(body, 2)).max() < 0.01 * np.abs(body).max()  # синус 440 Гц гладкий, щелчок дал бы пик
    assert abs(rms(out[200:].astype(np.int16)) - rms(whole)) / rms(whole) < 0.05  # громкость та же, без выравнивания


def test_processing_can_be_turned_off():
    v = make_voice(Engine("x", voice.OUT_RATE), fx=False)
    assert (drain(v) == tone(seconds=0.5, rate=voice.OUT_RATE)).all()


def test_cache_depends_on_the_voice():
    v = make_voice()
    v.cache_dir = voice.Path("/tmp")
    a = v._cache_key("Минутку.")
    v.s.supertonic_voice = "M5"
    assert a != v._cache_key("Минутку.")


def test_warm_up_loads_only_the_main_voice(monkeypatch):
    """Silero тянет torch: при основном Supertonic это лишний гигабайт памяти."""
    v = make_voice()
    a, b = voice.Supertonic.__new__(voice.Supertonic), voice.Silero.__new__(voice.Silero)
    seen = []
    monkeypatch.setattr(voice.Supertonic, "stream", lambda self, t: seen.append("supertonic") or [])
    monkeypatch.setattr(voice.Silero, "stream", lambda self, t: seen.append("silero") or [])
    v.engines = [a, b]
    v._pool = SimpleNamespace(submit=lambda fn: fn())
    v.warm_up()
    assert seen == ["supertonic"]


def test_missing_model_is_simply_not_available(tmp_path, monkeypatch):
    monkeypatch.setattr(voice, "MODELS", tmp_path)
    assert not voice.Supertonic(Settings()).available()


def test_defaults_prefer_supertonic_and_keep_a_fallback():
    s = Settings()
    assert s.tts_engines == ["supertonic", "silero"] and s.local_speaker == "aidar"


@pytest.mark.skipif(not (MODELS / "supertonic3" / "onnx" / "vocoder.onnx").exists(), reason="нет модели Supertonic")
def test_real_model_speaks_at_a_usable_speed():
    e = voice.Supertonic(Settings())
    assert e.available()
    t0 = time.time()
    chunks = list(e.stream("Минутку. Какой у вас сейчас рейтинг?"))
    took = time.time() - t0
    speech = np.concatenate(chunks)
    assert speech.dtype == np.int16 and rms(speech) > 0.01
    seconds = speech.size / e.rate
    assert 1.0 < seconds < 8.0
    assert took < 15  # с загрузкой модели; без неё в 5 раз быстрее речи
    again = np.concatenate(list(e.stream("Минутку. Какой у вас сейчас рейтинг?")))
    assert (again == speech).all()  # постоянное семя: голос не плавает


@pytest.mark.skipif(not (MODELS / "supertonic3" / "onnx" / "vocoder.onnx").exists(), reason="нет модели Supertonic")
def test_short_phrases_stay_intelligible():
    """06.11: за 3 шага «Лучше не есть» звучало как «Гицнить». Распознавание должно слышать то, что сказано."""
    from jarvis import hearing

    e, stt = voice.Supertonic(Settings()), hearing.Stt()
    for text in ("Лучше не есть.", "Секунду.", "Их три.", "Коэффициент трения —"):
        x = np.concatenate(list(e.stream(text)))
        x = np.interp(np.linspace(0, x.size - 1, int(x.size * hearing.RATE / e.rate)), np.arange(x.size), x).astype(np.int16)
        heard = stt(x).lower()
        assert text.lower().split()[0].strip(".,—") in heard, (text, heard)


# ── ударения ───────────────────────────────────────────────────────────────────

ACUTE = "\u0301"


def fake_accentor(monkeypatch, fn):
    monkeypatch.setattr(stress, "_accentor", lambda path: fn)


def test_plus_marks_become_acute_accents_and_never_reach_the_model(monkeypatch):
    fake_accentor(monkeypatch, lambda text, **kw: "Вс+ё гот+ово, зам+ок н+а двер+и.")
    out = stress.mark("Все готово, замок на двери.", MODELS / "нет.pt")
    assert out == f"Всё гото{ACUTE}во, замо{ACUTE}к на двери{ACUTE}."  # «ё» и односложные слова — без знака
    assert "+" not in out


def test_yo_mode_restores_only_the_letter(monkeypatch):
    fake_accentor(monkeypatch, lambda text, **kw: "Вс+ё гот+ово.")
    assert stress.mark("Все готово.", MODELS / "нет.pt", "yo") == "Всё готово."


def test_accentor_is_asked_not_to_stress_single_vowel_words(monkeypatch):
    seen = {}
    fake_accentor(monkeypatch, lambda text, **kw: seen.update(kw) or text)
    stress.mark("Он тут.", MODELS / "нет.pt")
    assert seen == {"stress_single_vowel": False}


@pytest.mark.parametrize("broken", [lambda text, **kw: 1 / 0, lambda text, **kw: "совсем другой текст", lambda text, **kw: None])
def test_broken_accentor_leaves_the_text_alone(monkeypatch, broken):
    fake_accentor(monkeypatch, broken)
    assert stress.mark("Все готово.", MODELS / "нет.pt") == "Все готово."


def test_missing_stress_model_leaves_the_text_alone(tmp_path):
    assert stress.mark("Все готово.", tmp_path / "нет.pt") == "Все готово."


def supertonic(monkeypatch, mode):
    e = voice.Supertonic(Settings(supertonic_stress=mode))
    e._sessions, calls = object(), []
    monkeypatch.setattr(voice.Supertonic, "_synth", lambda self, text, steps, tempo=None: calls.append((text, tempo)) or np.zeros(10))
    return e, calls


def test_supertonic_speaks_marked_text_at_the_old_tempo(monkeypatch):
    monkeypatch.setattr(stress, "mark", lambda text, path, mode: text.replace("о", "о" + ACUTE))
    e, calls = supertonic(monkeypatch, "marks")
    list(e.stream("Готово. Да."))
    assert calls == [(f"Го{ACUTE}то{ACUTE}во{ACUTE}.", "Готово."), ("Да.", "Да.")]


def test_supertonic_stress_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(stress, "mark", lambda *a: 1 / 0)
    e, calls = supertonic(monkeypatch, "off")
    list(e.stream("Готово."))
    assert calls == [("Готово.", "Готово.")]


def test_unknown_stress_mode_is_rejected():
    with pytest.raises(ValueError, match="supertonic_stress"):
        voice.Supertonic(Settings(supertonic_stress="да"))


def test_silero_gets_no_stress_marks(monkeypatch):
    monkeypatch.setattr(stress, "mark", lambda *a: 1 / 0)
    e, said = voice.Silero(Settings(rvc_model="")), []
    e._model = SimpleNamespace(apply_tts=lambda **kw: said.append(kw["text"]) or SimpleNamespace(numpy=lambda: np.zeros(10)))
    list(e.stream("Все готово."))
    assert said == ["Все готово."]


def test_cache_key_depends_on_stress_mode():
    v = make_voice()
    v.cache_dir = voice.Path("/tmp")
    a = v._cache_key("Минутку.")
    v.s.supertonic_stress = "off"
    assert a != v._cache_key("Минутку.")


@pytest.mark.skipif(not (MODELS / Settings().silero_model).exists(), reason="нет модели Silero")
def test_real_accentor_restores_yo_and_resolves_homographs():
    path = MODELS / Settings().silero_model
    assert stress.mark("Все готово, замок на двери закрыт.", path) == f"Всё гото{ACUTE}во, замо{ACUTE}к на двери{ACUTE} закры{ACUTE}т."
    assert stress.mark("Еще пойдет дождь.", path, "yo") == "Ещё пойдёт дождь."


def test_pause_is_shorter_after_a_comma():
    assert voice.pause_after("До третьего Властелина хватит одной победы,") < voice.pause_after("Подключить кабель?")


# ── звуки ──────────────────────────────────────────────────────────────────────

EVENTS = ("wake", "think", "stop", "ready", "alarm")


@pytest.mark.parametrize("theme", sounds.THEMES)
@pytest.mark.parametrize("event", EVENTS)
def test_sound_is_valid(theme, event):
    x = getattr(sounds, event)(theme)
    assert x.dtype == np.int16 and x.size > 0 and np.abs(x).max() > 500
    assert abs(int(x[-1])) < 300  # конец без щелчка


def test_player_and_sounds_use_the_same_rate():
    assert sounds.RATE == voice.OUT_RATE


NEW = [t for t in sounds.THEMES if t != "classic"]


@pytest.mark.parametrize("theme", NEW)
def test_wake_is_short(theme):
    """Прежний длился 0.8 с: человек уже говорит, а он ещё звучит и попадает в запись."""
    x = np.abs(sounds.wake(theme).astype(np.float64))
    loud = np.nonzero(x > x.max() * 0.1)[0]
    assert (loud[-1] - loud[0]) / sounds.RATE < 0.45


@pytest.mark.parametrize("theme", sounds.THEMES)
def test_think_is_barely_audible(theme):
    assert np.abs(sounds.think(theme)).max() < 0.1 * 32767


@pytest.mark.parametrize("theme", NEW)
def test_ready_differs_from_wake(theme):
    assert sounds.ready(theme).size != sounds.wake(theme).size


def test_classic_keeps_the_chord_chosen_in_october():
    x = sounds.wake("classic")
    assert abs(x.size / sounds.RATE - 0.8) < 0.01
    spectrum = np.abs(np.fft.rfft(x))
    assert abs(np.argmax(spectrum) * sounds.RATE / x.size - 261.6) < 3  # до первой октавы
    assert np.array_equal(sounds.ready("classic"), x)


def _loudness(x: np.ndarray) -> float:
    """Самые громкие 50 мс по кривой A, дБ от полной шкалы: ближе к слуху, чем пик."""
    x = x.astype(np.float64) / 32768
    f = np.fft.rfftfreq(x.size, 1 / sounds.RATE)
    a = (12194 ** 2 * f ** 4) / ((f ** 2 + 20.6 ** 2) * np.sqrt((f ** 2 + 107.7 ** 2) * (f ** 2 + 737.9 ** 2)) * (f ** 2 + 12194 ** 2) + 1e-30)
    y = np.fft.irfft(np.fft.rfft(x) * a * 1.2589, x.size)
    w = int(0.05 * sounds.RATE)
    return 10 * np.log10(np.convolve(y ** 2, np.ones(w) / w, "same").max() + 1e-12)


@pytest.mark.parametrize("event", EVENTS)
def test_wood_is_its_own_theme(event):
    assert "wood" in sounds.THEMES
    assert not np.array_equal(getattr(sounds, event)("wood"), getattr(sounds, event)("butler"))


@pytest.mark.parametrize("theme", NEW)
@pytest.mark.parametrize("event", EVENTS)
def test_themes_are_equally_loud(theme, event):
    """Смена набора не должна менять громкость: мерим по слуху, а не по пику."""
    assert abs(_loudness(getattr(sounds, event)(theme)) - _loudness(getattr(sounds, event)("butler"))) < 3.5


def test_unknown_theme_still_gives_a_sound():
    assert np.array_equal(sounds.wake("нет такого"), sounds.wake("butler"))


def _task_brain(run):
    said, turns = [], []
    b = brain.Brain.__new__(brain.Brain)
    b.settings, b.tasks, b.task_lock, b.task_more, b.tasks_stopped = Settings(), {}, threading.Lock(), [], set()
    b.memory = SimpleNamespace(add_turn=lambda role, text: turns.append(text))
    b.announce = lambda text, sound=None: said.append((text, sound))
    b._delegate_run = run
    return b, said, turns


def _wait(cond):
    for _ in range(300):
        if cond():
            return
        time.sleep(0.01)


def test_task_result_has_its_own_sound():
    b, said, _ = _task_brain(lambda *a: "итог")
    b.delegate("задача")
    _wait(lambda: said)
    assert [s for _, s in said] == ["ready"]


def test_additions_join_the_running_task_and_one_result_is_said():
    """19.11: на одну просьбу ушли четыре задачи, и «Готово…» прозвучало четыре раза подряд."""
    started, release, runs = threading.Event(), threading.Event(), []

    def run(task, *a):
        runs.append(task)
        started.set()
        release.wait(2)
        return f"итог {len(runs)}"

    b, said, _ = _task_brain(run)
    b.delegate("письмо в Corsair")
    started.wait(2)
    assert "дополнение" in b.delegate("приложи чек")
    assert "дополнение" in b.delegate("прошивка 1.0.5")
    release.set()
    _wait(lambda: said)
    time.sleep(0.05)
    assert len(runs) == 2 and runs[1].startswith(persona.TASK_MORE)
    assert "- приложи чек" in runs[1] and "- прошивка 1.0.5" in runs[1]
    assert len(said) == 1 and "итог 2" in said[0][0]
    assert not b.tasks and not b.task_more


def test_muted_pc_gets_the_report_in_writing(monkeypatch):
    sent = []
    monkeypatch.delenv("JARVIS_DRY_RUN", raising=False)
    monkeypatch.setattr(brain.tools, "sound_off", lambda: True)
    monkeypatch.setattr(brain.notify, "report", lambda title, text: sent.append((title, text)))
    b, said, turns = _task_brain(lambda *a: "Длинный отчёт.\n\nОбращение отправлено.")
    b._report(b._delegate_run())
    assert not said and turns and "Обращение отправлено" in turns[0]
    assert sent == [("Джарвис: задача готова", "Длинный отчёт.\n\nОбращение отправлено.")]


@pytest.mark.parametrize("out,muted", [("Volume: 0.40 [MUTED]", True), ("Volume: 0.00", True), ("Volume: 0.40", False)])
def test_sound_off(monkeypatch, out, muted):
    monkeypatch.setattr(brain.tools, "_run", lambda *a, **k: out)
    assert brain.tools.sound_off() is muted


def test_echo_matches_latin_words_heard_in_cyrillic():
    """19.11 15:46: «Razer Basilisk» из ответа слышался как «раазер басилиск» и уходил новым вопросом."""
    assert hearing.echo_share("Мышь раазер, Басилиск.", "Посмотрел мышь Razer Basilisk V3.") > 0.6


def test_numbers_are_asked_in_words():
    assert "словами в нужном падеже" in persona.claude_system("душа", "")


def test_supertonic_silence_is_trimmed():
    # 19.11: модель дописывает 0.3–0.7 с тишины по краям, между предложениями выходила пауза около секунды
    rate = 44100
    speech = np.sin(np.arange(int(rate * 0.5)) / 5).astype(np.float32) * 0.5
    audio = np.concatenate([np.zeros(int(rate * 0.4), np.float32), speech, np.zeros(int(rate * 0.6), np.float32)])
    out = voice.trim_silence(audio, rate)
    assert abs(len(out) / rate - (0.5 + voice.TRIM_HEAD + voice.TRIM_TAIL)) < 0.02
    assert np.abs(out).max() == np.abs(audio).max()  # сама речь не тронута


def test_quiet_phrase_is_not_trimmed_away():
    rate = 44100
    hush = np.full(rate, 0.001, np.float32)
    assert len(voice.trim_silence(hush, rate)) == rate


def test_whole_task_result_reaches_the_next_question(monkeypatch):
    """26.11 16:09: вслух — «программа открыта», причина была выше; на «что было не так?» ответить было нечем."""
    monkeypatch.setenv("JARVIS_DRY_RUN", "1")
    cause = "Пропал сокет X11, поэтому окно не открывалось. " * 30
    b, said, turns = _task_brain(lambda *a: f"{cause}\n\nПрограмма открыта на пятом столе.")
    b._report(b._delegate_run())
    assert said and turns[0].startswith(brain.TASK_NOTE) and "сокет X11" in turns[0]
    b.memory = SimpleNamespace(recent=lambda *_: [{"role": "assistant", "content": t} for t in turns])
    b.claude_seen, b._situation = 0, lambda: {}
    msg = b._claude_message("а что было не так?")
    assert msg.count("Пропал сокет X11") > 20  # итог не обрезан до 150 знаков, как обычная реплика


@pytest.mark.parametrize("text, says", [
    ("Процессор разогрелся до 93 градусов.", "до девяноста трёх градусов"),
    ("свободно больше 21 гигабайта", "больше двадцати одного гигабайта"),
    ("от 5 до 10 минут", "от пяти до десяти минут"),
    ("около 1 минуты", "около одной минуты"),
    ("до 144 Гц", "до ста сорока четырёх герц"),
    ("до 21 ГБ", "до двадцати одного гигабайта"),
    ("до 1 или 2 часов", "до одного или два"),
    ("после 2020 года", "после две тысячи двадцать года"),  # нужно порядковое, не «двух тысяч двадцати года»
    ("до 20:54", "до двадцать пятьдесят четыре"),
    ("Вы играете уже 2 часа", "уже два часа"),
])
def test_numbers_after_a_preposition_are_declined(text, says):
    """До 16.12 каждое предупреждение о перегреве звучало «до девяносто три градусов»."""
    from jarvis.voice import prepare_for_silero
    assert says in prepare_for_silero(text) and not prepare_for_silero(text).endswith("герца")


def test_empty_address_before_a_colon():
    from jarvis import persona
    assert persona.drop_empty_address("Лампа не отвечает, : видимо, выключена.") == "Лампа не отвечает: видимо, выключена."
