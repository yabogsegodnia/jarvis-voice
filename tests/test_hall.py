"""Холл: звонок и замок по микрофону телефона (jarvis/hall.py)."""
import os
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest

from jarvis import hall
from jarvis.hall import BLOCK, COOLDOWN, HOP, SAY, SIM, Detector, Hall, react

AUDIO = Path(__file__).parent / "audio"


class FakeMatcher:
    def __init__(self, kind="doorbell", sim=0.9, speech=0.0):
        self.kind, self.sim, self.speech, self.calls = kind, sim, speech, 0

    def classify(self, x):
        self.calls += 1
        p = np.full(527, 0.01)
        p[0] = self.speech
        return p

    def match(self, p):
        return self.kind, self.sim


def quiet(n=4):
    return [np.random.default_rng(i).normal(0, 0.001, HOP).astype(np.float32) for i in range(n)]


def loud():
    return np.random.default_rng(9).normal(0, 0.05, HOP).astype(np.float32)


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


def test_quiet_room_is_not_classified():
    m = FakeMatcher()
    d = Detector(m)
    assert [d.feed(b) for b in quiet(10)] == [None] * 10
    assert m.calls == 0


def test_loud_match_fires_once_per_cooldown():
    clock = Clock()
    d = Detector(FakeMatcher(), clock)
    for b in quiet():
        d.feed(b)
    assert d.feed(loud()) == "doorbell"
    assert d.feed(loud()) is None  # второй звонок подряд — то же событие
    clock.t += COOLDOWN + 1
    assert d.feed(loud()) == "doorbell"


def test_weak_match_and_speech_are_ignored():
    for m in (FakeMatcher(sim=SIM["doorbell"] - 0.05), FakeMatcher(speech=0.9)):
        d = Detector(m)
        for b in quiet():
            d.feed(b)
        assert d.feed(loud()) is None


def test_faint_sound_is_not_an_event():
    """26.11: шорох на −55 дБ при фоне −70 похож на «дверь» 0.75 — без громкого блока это не событие."""
    m = FakeMatcher()
    d = Detector(m)
    for b in quiet():
        d.feed(b * 0.3)  # ≈ −70 дБ
    faint = np.random.default_rng(3).normal(0, 0.0018, HOP).astype(np.float32)  # ≈ −55 дБ
    assert d.feed(faint) is None and d.feed(faint) is None
    assert m.calls == 0


def test_digital_silence_does_not_make_everything_loud():
    m = FakeMatcher()
    d = Detector(m)
    for _ in range(5):
        d.feed(np.zeros(HOP, np.float32))
    assert d.feed(quiet(1)[0]) is None
    assert m.calls == 0


class Proc:
    """Процесс-заглушка: stdout — настоящий pipe (Hall._read ждёт его через select)."""

    def __init__(self, data: bytes, close: bool = True):
        r, self.w = os.pipe()
        self.stdout = os.fdopen(r, "rb", buffering=0)

        def write():  # больше 64 КБ в pipe одним write не влезет — пишем из потока
            os.write(self.w, data)
            if close:
                self.kill()
        threading.Thread(target=write, daemon=True).start()

    def kill(self):
        w, self.w = self.w, None  # зовут и поток-писатель, и Hall._stream
        if w is not None:
            os.close(w)

    def wait(self):
        pass


def pcm(blocks):
    return b"".join((b * 32767).astype(np.int16).tobytes() for b in blocks)


def seconds(blocks):
    return len(blocks) * HOP / hall.RATE


def test_stream_reads_until_eof_and_reports_events():
    blocks = quiet() + [loud()] + quiet(1)
    got, fed = [], []
    h = Hall("ssh phone parec", got.append, matcher=FakeMatcher(), popen=lambda *a, **k: Proc(pcm(blocks) + b"\x00" * 10),
             on_block=fed.append)
    assert abs(h._stream(Detector(h.matcher)) - seconds(blocks)) < BLOCK / hall.RATE
    assert got == ["doorbell"]
    assert {len(b) for b in fed} == {BLOCK} and len(fed) == len(blocks) * HOP // BLOCK


def test_phone_own_sound_is_not_a_doorbell():
    """Телефон говорит или щёлкает динамиком (rooms.PhoneOut) — детектор молчит, а разговору блоки идут."""
    blocks = quiet() + [loud()] + quiet(1)
    got, fed = [], []
    h = Hall("x", got.append, matcher=FakeMatcher(), popen=lambda *a, **k: Proc(pcm(blocks)), on_block=fed.append,
             echo=lambda: True)
    h._stream(Detector(h.matcher))
    assert got == [] and fed


def test_doorbell_off_still_feeds_the_conversation(monkeypatch):
    monkeypatch.setattr("jarvis.hall.Matcher", lambda: pytest.fail("модель звонка загружать незачем"))
    blocks, fed = quiet(2), []
    h = Hall("x", None, popen=lambda *a, **k: Proc(pcm(blocks)), on_block=fed.append)
    monkeypatch.setattr("jarvis.hall.time.sleep", lambda s: (_ for _ in ()).throw(SystemExit))
    with pytest.raises(SystemExit):
        h._run()
    assert sum(map(len, fed)) >= sum(map(len, blocks)) - 1280


def test_silent_pipe_is_dropped(monkeypatch):
    monkeypatch.setattr(hall, "SILENT_KILL", 0.2)
    h = Hall("x", lambda k: None, matcher=FakeMatcher(), popen=lambda *a, **k: Proc(pcm(quiet(2)), close=False))
    assert 0 < h._stream(Detector(h.matcher)) <= seconds(quiet(2))  # два блока, потом тишина в канале — выходим, а не висим


def test_failing_reaction_does_not_stop_listening():
    def boom(kind):
        raise RuntimeError("announce упал")
    blocks = quiet() + [loud()] + quiet(2)
    h = Hall("x", boom, matcher=FakeMatcher(), popen=lambda *a, **k: Proc(pcm(blocks)))
    assert abs(h._stream(Detector(h.matcher)) - seconds(blocks)) < BLOCK / hall.RATE


@pytest.fixture
def players(monkeypatch):
    paused = []
    monkeypatch.setattr(hall.media, "playing_players", lambda: ["spotify"])
    monkeypatch.setattr(hall.media, "pause_players", paused.extend)
    monkeypatch.setattr(hall, "mute_others", lambda: [])
    return paused


def test_away_from_pc_only_pauses(players):
    said = []
    react("doorbell", False, lambda *a, **k: said.append(a))
    assert players == ["spotify"] and said == []


def test_lock_sound_during_music_is_ignored(players):
    """26.11: музыка за стеной — «замок» 0.74–0.80; звонок при музыке по-прежнему говорим."""
    said, kept = [], []
    react("door", True, lambda *a, **k: said.append(a), keep_paused=lambda: kept.append(1))
    assert players == [] and said == [] and kept == []
    react("doorbell", True, lambda *a, **k: said.append(a))
    assert players == ["spotify"] and said == [(SAY["doorbell"],)]


def test_lock_in_quiet_flat_is_silent(monkeypatch, players):
    """27.11: восемь ложных «открывает дверь» за утро глушили игру — на замок не реагируем вовсе."""
    monkeypatch.setattr(hall.media, "playing_players", lambda: [])
    said = []
    react("door", True, lambda *a, **k: said.append(a))
    assert said == [] and players == []


def test_lock_while_scanning_is_ignored(monkeypatch, players):
    """26.11 16:40–16:54: пять «открывает дверь» через 2–7 с после замятия в сканере — это его крышка и подача."""
    monkeypatch.setattr(hall.media, "playing_players", lambda: [])
    said = []
    react("door", True, lambda *a, **k: said.append(a), scanning=lambda: True)
    assert said == []
    react("doorbell", True, lambda *a, **k: said.append(a), scanning=lambda: True)
    assert said == [(SAY["doorbell"],)]


def test_scanner_counts_a_minute_after_scanimage():
    clock, names = Clock(), ["bash", "scanimage"]
    w = hall.ScanWatch(names=lambda: names, clock=clock)
    assert not w.busy()
    w.check()
    names.remove("scanimage")  # замятие: scanimage вышел, оператор открывает податчик
    clock.t += hall.SCAN_QUIET - 1
    w.check()
    assert w.busy()
    clock.t += 2
    assert not w.busy()


def test_unknown_pc_state_still_tells(players):
    said = []
    react("doorbell", None, lambda text, **k: said.append(text))
    assert said == [SAY["doorbell"]]  # IdleWatch не работает — лучше сказать лишний раз, чем промолчать


def test_conversation_ducked_players_are_kept_paused(players):
    kept = []
    react("doorbell", False, lambda *a, **k: None, keep_paused=lambda: kept.append(1))
    assert kept == [1]


def test_muted_apps_come_back(monkeypatch, players):
    back = []
    monkeypatch.setattr(hall, "mute_others", lambda: [11, 12])
    monkeypatch.setattr(hall, "unmute", back.append)
    monkeypatch.setattr(hall, "UNMUTE_AFTER", 0.05)
    react("doorbell", True, lambda *a, **k: None)
    import time
    time.sleep(0.3)
    assert back == [[11, 12]]


def test_at_pc_pauses_and_tells(players):
    said = []
    react("doorbell", True, lambda text, **k: said.append((text, k)))
    assert players == ["spotify"]
    assert said == [(SAY["doorbell"], {"sound": "alarm", "urgent": True})]


def test_mute_others_spares_own_streams(monkeypatch):
    ran = []
    monkeypatch.setattr(hall.subprocess, "run", lambda cmd, **k: ran.append(cmd))
    data = {"clients": [{"index": 1, "properties": {"application.process.id": "42"}},
                        {"index": 2, "properties": {"application.process.id": "7"}}],
            "sink-inputs": [{"index": 10, "client": 1, "mute": False},   # голос Джарвиса
                            {"index": 11, "client": 2, "mute": False},   # игра
                            {"index": 12, "client": 2, "mute": True}]}   # уже заглушён владельцем — не трогаем
    assert hall.mute_others(42, pactl=data.get) == [11]
    assert ran == [["pactl", "set-sink-input-mute", "11", "1"]]


# ── на настоящих образцах ────────────────────────────────────────────────────
real = pytest.mark.skipif(not (hall.MODEL.exists() and any(hall.SAMPLES.glob("*.wav"))), reason="нет модели или образцов")


def _feed_file(det, x):
    for b in quiet(6):
        det.feed(b)
    x = np.concatenate([x, np.zeros(HOP, np.float32)])
    return [k for i in range(0, len(x) - HOP + 1, HOP) if (k := det.feed(x[i:i + HOP]))]


@real
def test_each_sample_is_found_by_the_others(tmp_path):
    """Без самого себя в образцах каждый звонок узнаётся как звонок, каждый замок — как замок."""
    files = sorted(hall.SAMPLES.glob("*_*.wav"))
    for f in files:
        d = tmp_path / f.stem
        d.mkdir()
        for g in files:
            if g != f:
                shutil.copy(g, d)
        got = _feed_file(Detector(hall.Matcher(samples=d)), hall.read_wav(f))
        assert got == [f.stem.split("_")[0]], f.name


@real
def test_speech_is_not_a_door():
    m = hall.Matcher()
    import wave
    for f in sorted(AUDIO.glob("*.wav")):
        with wave.open(str(f)) as w:
            assert w.getframerate() == 16000 and w.getnchannels() == 1, f.name
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        assert _feed_file(Detector(m), x) == [], f.name
