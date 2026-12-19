"""Три хлопка → «Сон» (jarvis/claps.py). Хлопок здесь — шум с быстрым спадом, модель подменена."""
import time

import numpy as np
import pytest

from jarvis import claps
from jarvis.hearing import BLOCK

RATE = claps.RATE


@pytest.fixture(autouse=True)
def own_samples(tmp_path, monkeypatch):
    """Настоящий флаг записи на диске не должен влиять на тесты."""
    monkeypatch.setattr(claps, "SAMPLES", tmp_path)
    monkeypatch.setattr(claps, "RECORD", tmp_path / "record")


def sound(times, length=5.0, level=0.3, background=0.0008):
    rng = np.random.default_rng(0)
    x = rng.normal(0, background, int(length * RATE))
    for t in times:
        n = int(0.1 * RATE)
        a = int(t * RATE)
        x[a:a + n] += rng.normal(0, level, n) * np.exp(-np.arange(n) / (0.012 * RATE))
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    return [pcm[i:i + BLOCK] for i in range(0, len(pcm) - BLOCK + 1, BLOCK)]


def fires(blocks, score=0.5):
    p = np.zeros(527)
    p[63] = score
    det = claps.Detector(lambda w: p)
    return sum(det.feed(b) for b in blocks)


@pytest.mark.parametrize("gap", [0.14, 0.18, 0.25, 0.4, 0.7])
def test_three_claps_fire_once(gap):
    assert fires(sound([1.5, 1.5 + gap, 1.5 + 2 * gap])) == 1


@pytest.mark.parametrize("times", [
    [1.5], [1.5, 1.9], [1.5, 1.9, 2.3, 2.7], [1.5, 1.8, 2.1, 2.4, 2.7, 3.0],  # не три
    [1.5, 1.75, 2.6],   # неровно
])
def test_other_rhythms_ignored(times):
    assert fires(sound(times)) == 0


def test_not_claps_by_model():
    assert fires(sound([1.5, 1.9, 2.3]), score=0.007) == 0


@pytest.mark.parametrize("background,times", [(0.05, 1), (0.15, 0)])
def test_background(background, times):
    """Ровный шум тише хлопков не мешает, звук вровень с ними — мешает."""
    assert fires(sound([1.5, 1.9, 2.3], background=background)) == times


def test_two_gestures():
    assert fires(sound([1.5, 1.9, 2.3, 5.5, 5.9, 6.3], length=9)) == 2


@pytest.mark.parametrize("typing,busy,acts", [(False, False, 1), (True, False, 0), (False, True, 0)])
def test_thread_guards(typing, busy, acts):
    p = np.zeros(527)
    p[63] = 0.5
    done = []
    c = claps.Claps(lambda: typing, act=lambda: done.append(1) or True, busy=lambda: busy, classify=lambda w: p)
    c.start()
    for b in sound([1.5, 1.9, 2.3]):
        c.feed(b)
    time.sleep(0.5)
    assert len(done) == acts


def test_run_command_reports_exit_code(tmp_path):
    out = tmp_path / "ran"
    assert claps.run_command(f"touch {out}") is True and out.exists()
    assert claps.run_command("exit 3") is False


def test_flat_top_is_a_hit():
    """16.12, запись владельца: хлопок держит пик 3 шага (−33, −28, −28, −28) — детектор терял его через раз."""
    env = np.full(60, -60.0)
    env[20:28] = [-54, -33, -28.2, -28.1, -28, -33, -34, -35]
    env[28:] = np.linspace(-36, -60, 32)
    assert len(claps.hits(env)) == 1


@pytest.mark.parametrize("level,score,times", [(0.9, 0.05, 1), (0.1, 0.05, 0), (0.1, 0.2, 1)])
def test_quiet_hits_need_a_sure_model(level, score, times):
    """16.12 19:01: три удара на −18 дБ с оценкой 0.05 погасили экраны; хлопки владельца — −1…−5 дБ."""
    assert fires(sound([1.5, 1.9, 2.3], level=level), score=score) == times


def test_faint_noises_around_do_not_break_the_gesture():
    """16.12 19:24–19:25: громкие хлопки пропадали из-за шороха до них и между ними."""
    loud, faint = sound([1.5, 1.9, 2.3], level=0.6), sound([1.1, 1.7, 2.1], level=0.03, background=0)
    assert fires([a + b for a, b in zip(loud, faint)]) == 1


def test_recording_steps(tmp_path, monkeypatch):
    monkeypatch.setattr(claps, "SAMPLES", tmp_path)
    monkeypatch.setattr(claps, "RECORD", tmp_path / "record")
    monkeypatch.setattr(claps, "PER_STEP", 2)
    monkeypatch.setattr(claps, "STEPS", ["тут", "там"])
    monkeypatch.setattr(claps.notify, "desktop", lambda *a, **k: None)
    (tmp_path / "record").touch()
    p = np.zeros(527)
    p[63] = 0.5
    said, done = [], []
    c = claps.Claps(lambda: False, act=lambda: done.append(1) or True, busy=lambda: False, classify=lambda w: p,
                    say=said.append)
    c.start()
    for b in sound([1.5, 1.9, 2.3, 5.5, 5.9, 6.3, 9.5, 9.9, 10.3, 13.5, 13.9, 14.3, 17.5, 17.9, 18.3], length=21):
        while c.q.qsize() > 50:  # очередь — 9 с звука, больше в жизни не копится
            time.sleep(0.01)
        c.feed(b)
    time.sleep(1.5)
    assert said == ["Записываю хлопки. Хлопайте тут, по три, с паузой.", "1.", "Готово. Теперь там.", "1.",
                    "Все образцы записаны, спасибо."]
    assert sorted(f.name[:7] for f in tmp_path.glob("clap_*.wav")) == ["clap_01", "clap_01", "clap_02", "clap_02"]
    assert done == [1] and not (tmp_path / "record").exists()  # после записи хлопки снова переключают сон


def test_owner_template_fires_when_the_model_doubts(tmp_path):
    p = np.zeros(527) + 1e-3
    p[359] = 0.6  # «стук»: так модель иногда слышит хлопки владельца
    det = claps.Detector(lambda w: p, templates=np.array([claps.vec(p)]))
    assert sum(det.feed(b) for b in sound([1.5, 1.9, 2.3])) == 1


def test_load_templates_skips_repeats_and_speech(tmp_path):
    import wave
    rng = np.random.default_rng(1)
    for name, seed in (("clap_01_a.wav", 1), ("clap_01_b.wav", 1), ("clap_02_c.wav", 2)):
        with wave.open(str(tmp_path / name), "wb") as f:
            f.setnchannels(1), f.setsampwidth(2), f.setframerate(16000)
            f.writeframes(np.random.default_rng(seed).integers(-3000, 3000, 9600).astype(np.int16).tobytes())
    speech = np.zeros(527)
    speech[0] = 0.9
    calls = []
    t = claps.load_templates(lambda x: calls.append(1) or (speech if len(calls) == 2 else np.full(527, 0.01)), tmp_path)
    assert len(calls) == 2 and len(t) == 1


@pytest.mark.parametrize("score,similar,times", [(0.03, False, 0), (0.6, False, 0), (0.0, True, 1)])
def test_with_samples_a_weak_model_score_is_not_enough(score, similar, times):
    """17.12: оценки 0.03 (сходство 0.66, 0.87), 18.12: 0.51 (0.84) — «Сон» включали не хлопки владельца."""
    p = np.full(527, 1e-3)
    p[63] = score
    other = np.full(527, 1e-3)
    other[400] = 0.9
    det = claps.Detector(lambda w: p, templates=np.array([claps.vec(p if similar else other)]))
    assert sum(det.feed(b) for b in sound([1.5, 1.9, 2.3])) == times


def test_fired_triples_are_kept_for_review(monkeypatch):
    monkeypatch.setattr(claps, "KEEP_FIRED", 2)
    times = iter(range(100))
    monkeypatch.setattr(claps.time, "strftime", lambda f: f"t{next(times):03d}")
    for _ in range(3):
        claps.Claps.keep(np.zeros(800, np.float32))
    assert sorted(f.name for f in (claps.SAMPLES / "fired").glob("*.wav")) == ["t001.wav", "t002.wav"]
