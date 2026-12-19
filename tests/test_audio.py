"""Слух на записанных фразах (голоса Edge «Дмитрий»/«Светлана»): спот имени + GigaAM + проверка имени."""
import wave
from pathlib import Path

import numpy as np
import pytest

from jarvis import hearing

AUDIO = Path(__file__).parent / "audio"
WAKE = ["джарвис", "джервис"]


def load(name: str) -> np.ndarray:
    w = wave.open(str(AUDIO / f"{name}.wav"))
    return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def spot(audio: np.ndarray) -> str | None:
    sp = hearing.Spotter(WAKE)
    hit = None
    for i in range(0, audio.size, hearing.BLOCK):
        hit = hit or sp.feed(audio[i:i + hearing.BLOCK])
    return hit


@pytest.fixture(scope="module")
def stt():
    return hearing.Stt()


@pytest.mark.parametrize("name,command", [
    ("cmd_time_dmi", "который сейчас час"),
    ("cmd_time_sve", "который сейчас час"),
    ("cmd_weather_dmi", "какая погода будет завтра в берлине"),
    ("cmd_weather_sve", "какая погода будет завтра в берлине"),
    # int8-модель (2026-12-12) слышит здесь «Fairefox»; Firefox из него делает tools.TRANSLIT
    ("cmd_open_dmi", "открой fairefox и включи музыку погромче"),
])
def test_command_recognized(stt, name, command):
    audio = load(name)
    assert spot(audio), "имя не услышано"
    found, rest = hearing.split_wake(stt(audio), WAKE)
    assert found
    norm = "".join(ch for ch in rest.lower() if ch.isalnum() or ch == " ")
    assert norm.strip() == command


@pytest.mark.parametrize("name", ["noise_talk_dmi", "noise_talk_sve"])
def test_no_false_wake(stt, name):
    audio = load(name)
    assert not spot(audio)
    assert not hearing.split_wake(stt(audio), WAKE)[0]


def test_only_name(stt):
    found, rest = hearing.split_wake(stt(load("only_wake_dmi")), WAKE)
    assert found and rest == ""


def test_split_long_cuts_at_pause():
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(hearing.RATE * 40) * 3000).astype(np.int16)
    gap = slice(int(hearing.RATE * 19.8), int(hearing.RATE * 20.2))
    audio[gap] = 0
    parts = hearing.split_long(audio)
    assert len(parts) == 2
    assert gap.start <= parts[0].size <= gap.stop
    assert np.array_equal(np.concatenate(parts), audio)


def test_split_long_keeps_short():
    audio = np.ones(hearing.RATE * 20, dtype=np.int16)
    parts = hearing.split_long(audio)
    assert len(parts) == 1 and np.array_equal(parts[0], audio)


def test_long_phrase_recognized(stt):
    """Минута речи целиком: раньше GigaAM брал её одним куском (+7 ГБ на 4 минутах и падение 06.11 20:21)."""
    pause = np.zeros(hearing.RATE * 3, dtype=np.int16)
    clips = ["cmd_time_dmi", "cmd_weather_sve", "cmd_open_dmi"] * 3
    audio = np.concatenate([x for c in clips for x in (load(c), pause)])
    assert audio.size > hearing.RATE * 50
    norm = "".join(ch for ch in stt(audio).lower() if ch.isalnum() or ch == " ")
    assert norm.count("который сейчас час") == 3
    assert norm.count("погода будет завтра") == 3
    assert norm.count("музыку погромче") == 3
