"""Где что звучит: outputs.Router с поддельным pactl."""
import json
import os
import subprocess

import pytest

os.environ["JARVIS_DRY_RUN"] = "1"

from jarvis import media, outputs, tools  # noqa: E402

CARD = "alsa_output.pci.HiFi__{}__sink"
SPEAKERS, JACK, HDMI, BT_HEADPHONES = CARD.format("Speaker"), CARD.format("Headphones"), CARD.format("HDMI1"), "bluez_output.00.1"
HALL = outputs.SPEAKER
PROFILE = "HiFi (HDMI1, {}Mic1{})"
AT_SPEAKERS, AT_JACK = PROFILE.format("", ", Speaker"), PROFILE.format("Headphones, ", "")


class Sound:
    """Звуковой сервер: выходы, потоки и карта, у которой динамики и гнездо — разные профили."""

    def __init__(self):
        self.sinks = {SPEAKERS: "availability unknown", HDMI: "available", HALL: None}
        self.default = self.chosen = SPEAKERS
        self.playing = []
        self.streams = {"Джарвис": SPEAKERS, "spotify": SPEAKERS, "Firefox": SPEAKERS}
        self.profile = AT_SPEAKERS
        self.jack = "not available"
        self.tunnel = True

    def pactl(self, *args):
        names = list(self.sinks)
        match args:
            case ["get-default-sink"]:
                return self.default + "\n"
            case ["set-default-sink", name]:
                self.default = self.chosen = name
            case ["move-sink-input", index, name]:
                assert name in self.sinks
                self.streams[list(self.streams)[int(index)]] = name
            case ["set-card-profile", _, profile]:
                self.profile = profile
                gone, new = (SPEAKERS, JACK) if profile == AT_JACK else (JACK, SPEAKERS)
                self.sinks = {new if n == gone else n: p for n, p in self.sinks.items()}
                self.default = HALL  # WirePlumber на секунду ставит прошлый выбор владельца
                self.playing = []    # Spotify потерял выход и встал на паузу
            case ["-f", "json", "list", "sinks"]:
                return json.dumps([{"index": i, "name": n, "description": n, "ports": [{"availability": p}] if p else []}
                                   for i, (n, p) in enumerate(self.sinks.items())])
            case ["-f", "json", "list", "sink-inputs"]:
                return json.dumps([{"index": i, "sink": names.index(s) if s in names else 99,
                                    "properties": {"application.name": a}} for i, (a, s) in enumerate(self.streams.items())])
            case ["-f", "json", "list", "source-outputs"]:
                return json.dumps([{"properties": {"node.name": outputs.TUNNEL}}] if self.tunnel else [])
            case ["-f", "json", "list", "cards"]:
                return json.dumps([{"name": "card", "active_profile": self.profile, "profiles": {AT_JACK: {}, AT_SPEAKERS: {}},
                                    "ports": {"[Out] Headphones": {"availability": self.jack}}}])
            case _:
                raise AssertionError(args)
        return ""


@pytest.fixture
def sound(monkeypatch):
    s = Sound()
    monkeypatch.setattr(outputs, "pactl", s.pactl)
    monkeypatch.setattr(outputs, "chosen", lambda: s.chosen)
    monkeypatch.setattr(media, "playing_players", lambda: list(s.playing))
    monkeypatch.setattr(media, "resume_players", lambda names: s.playing.extend(names))
    return s


def router(away=False, on=True):
    r = outputs.Router(lambda: r.gone, lambda: on)
    r.gone = away
    r._ask_speaker()  # в жизни телефон спрашивает _loop
    return r


def test_music_goes_to_the_hall_speaker_with_the_owner_and_back(sound):
    r = router()
    assert r.check() and set(sound.streams.values()) == {SPEAKERS}
    r.gone = True
    r.check()
    assert sound.streams == {"Джарвис": SPEAKERS, "spotify": HALL, "Firefox": SPEAKERS} and r.music_out
    r.gone = False
    r.check()
    assert set(sound.streams.values()) == {SPEAKERS} and not r.music_out


@pytest.mark.parametrize("case", ["телефон не на связи", "колонка выключена", "музыка в Bluetooth-наушниках"])
def test_music_stays_when_the_speaker_cannot_play(sound, case):
    r = router(away=True, on=case != "колонка выключена")
    sound.tunnel = case != "телефон не на связи"
    if "наушниках" in case:
        sound.sinks[BT_HEADPHONES] = "available"
        sound.default = sound.chosen = BT_HEADPHONES
        sound.streams["spotify"] = BT_HEADPHONES
    r.check()
    assert sound.streams["spotify"] == sound.default


def test_panel_choice_of_the_speaker_is_about_music_only(sound):
    # 16.12 15:29: «Колонка» на панели унесла туда всё, голос ушёл следом и Джарвис стал слышать сам себя
    r = router()
    r.check()
    sound.default = sound.chosen = HALL
    sound.streams = dict.fromkeys(sound.streams, HALL)
    assert r.check() and sound.default == SPEAKERS
    assert sound.streams == {"Джарвис": SPEAKERS, "spotify": HALL, "Firefox": SPEAKERS}
    r.check()
    assert sound.streams["spotify"] == HALL  # держится, хотя владелец за компьютером
    sound.default = sound.chosen = HDMI  # выбрал другой выход
    r.check()
    assert sound.streams["spotify"] == HDMI == sound.streams["Джарвис"] and not r.pinned


def test_speaker_put_by_wireplumber_is_not_a_choice(sound):
    """Карта меняет профиль: выбранный выход на миг пропал, WirePlumber подставил «Колонку» (16.12 18:23). Вмешались —
    закрепили бы не тот выход; подождали — он вернётся сам."""
    r = router()
    r.check()
    del sound.sinks[SPEAKERS]
    sound.default, sound.streams = HALL, dict.fromkeys(sound.streams, HALL)
    assert not r.check() and sound.default == HALL and sound.chosen == SPEAKERS
    sound.sinks[SPEAKERS] = "availability unknown"
    sound.default, sound.streams = SPEAKERS, dict.fromkeys(sound.streams, SPEAKERS)
    assert r.check() and not r.pinned and set(sound.streams.values()) == {SPEAKERS}


def test_speaker_put_by_wireplumber_for_long_is_replaced(sound, monkeypatch):
    sound.sinks[BT_HEADPHONES] = "available"
    sound.default = sound.chosen = BT_HEADPHONES
    r = router()
    r.check()
    del sound.sinks[BT_HEADPHONES]
    sound.default, sound.streams = HALL, dict.fromkeys(sound.streams, HALL)
    assert not r.check()
    monkeypatch.setattr(outputs, "ODD_WAIT", 0)
    assert r.check() and sound.default == SPEAKERS and set(sound.streams.values()) == {SPEAKERS} and not r.pinned


def test_pinned_music_survives_a_card_switch(sound):
    r = router()
    r.pin(True)
    sound.default = HDMI  # выбранные динамики на миг пропали
    r.check()
    sound.default = SPEAKERS
    r.check()
    assert r.pinned and sound.streams["spotify"] == HALL


def test_choice_made_before_the_start_does_not_hold_the_music(sound):
    sound.default = sound.chosen = HALL
    r = router()
    r.check()
    assert sound.default == SPEAKERS and not r.pinned


def test_stream_without_an_output_is_left_to_wireplumber(sound):
    sound.streams["spotify"] = "пропал"
    router().check()
    assert sound.streams["spotify"] == "пропал"


def test_everything_stays_on_the_speaker_when_the_computer_is_mute(sound):
    sound.sinks = {HDMI: "available", JACK: "not available", HALL: None}
    sound.default = sound.chosen = HALL
    sound.streams = {"Джарвис": HALL}
    assert not router().check() and sound.streams == {"Джарвис": HALL}  # у монитора может не быть динамиков


@pytest.mark.parametrize("nothing", ["", "@DEFAULT_SINK@"])
def test_no_default_output_is_not_a_place(sound, nothing):
    sound.default = nothing
    assert not router(away=True).check() and sound.streams["spotify"] == SPEAKERS


def test_program_put_on_another_output_by_hand_is_left_there(sound):
    sound.streams["Firefox"] = HDMI
    router().check()
    assert sound.streams["Firefox"] == HDMI


def test_key_switches_headphones_and_speakers(sound):
    r = router()
    r.check()
    sound.jack, sound.playing = "available", ["spotify"]
    assert r.toggle() == "Наушники" and sound.playing == ["spotify"]  # встал на паузу — вернули
    assert sound.default == JACK and set(sound.streams.values()) == {JACK}
    r.check()
    assert not r.pinned  # «Колонка», мелькнувшая при смене профиля, — не выбор
    assert r.toggle() == "Динамики ноутбука"
    assert sound.default == SPEAKERS and set(sound.streams.values()) == {SPEAKERS}


def test_key_finds_headphones_in_the_monitor_or_says_there_are_none(sound):
    r = router()
    assert r.toggle() == "Наушники в мониторе" and sound.default == HDMI
    r.toggle()
    sound.sinks[HDMI] = "not available"
    assert "не видно" in r.toggle() and sound.default == SPEAKERS


def test_key_for_music_on_the_speaker(sound):
    r = router()
    assert r.toggle_speaker() == "Музыка — на колонке" and sound.streams["spotify"] == HALL
    sound.jack = "available"
    r.toggle()  # надел наушники: остальное в них, музыка где была
    assert sound.streams == {"Джарвис": JACK, "spotify": HALL, "Firefox": JACK}
    assert r.toggle_speaker() == "Музыка — на компьютере" and sound.streams["spotify"] == JACK
    assert "не отвечает" in router(on=False).toggle_speaker() and sound.streams["spotify"] == JACK


def test_voice_command_switches_outputs(sound, monkeypatch):
    monkeypatch.setattr(outputs, "router", router())
    monkeypatch.setattr(tools, "_run", lambda cmd, timeout=5.0: sound.pactl(*cmd[1:]).strip())
    assert "Музыка играет на колонке" in tools.t_audio_output(None, "set", "на колонку")
    assert sound.default == SPEAKERS and sound.streams == {"Джарвис": SPEAKERS, "spotify": HALL, "Firefox": SPEAKERS}
    sound.jack = "available"
    tools.t_audio_output(None, "set", "проводные наушники")
    assert set(sound.streams.values()) == {JACK}  # назвал выход — туда и музыку
    tools.t_audio_output(None, "set", "динамики")
    assert set(sound.streams.values()) == {SPEAKERS}
    sound.tunnel = False
    assert "не на связи" in tools.t_audio_output(None, "set", "колонка") and sound.streams["spotify"] == SPEAKERS


@pytest.mark.parametrize("answer, on", [('{\n  "BLUETOOTH_A2DP_IS_ON": true,\n}', True), ('{"BLUETOOTH_A2DP_IS_ON": "true"}', True),
                                        ('{"BLUETOOTH_A2DP_IS_ON": false}', False), ("", False)])
def test_phone_says_if_the_speaker_is_connected(monkeypatch, answer, on):
    monkeypatch.setattr(outputs.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, answer))
    assert outputs.bluetooth_on() is on


def test_slow_phone_does_not_hold_the_key(sound):
    """Телефон отвечает до 10 с: спрашивать его под замком нельзя — клавиша наушников ждала бы столько же."""
    r = outputs.Router(lambda: True, lambda: pytest.fail("check() не спрашивает телефон сам"))
    assert r.check() and r._bt_due and sound.streams["spotify"] == SPEAKERS
    r.speaker_on = lambda: r.lock.acquire(blocking=False) and (r.lock.release() or True)
    assert r._ask_speaker() and not r._bt_due
    r.check()
    assert sound.streams["spotify"] == HALL


def test_failed_switch_leaves_no_trace(sound, monkeypatch):
    r = router()
    r.check()
    real = sound.pactl

    def broken(*args):
        if args[0] == "move-sink-input":
            raise subprocess.TimeoutExpired("pactl", 5)
        return real(*args)
    monkeypatch.setattr(outputs, "pactl", broken)
    with pytest.raises(subprocess.TimeoutExpired):
        r.toggle_speaker()
    assert not r.pinned


def test_players_resume_when_the_jack_output_never_appears(sound, monkeypatch):
    r = router()
    monkeypatch.setattr(outputs, "CARD_WAIT", 0.05)
    real = sound.pactl

    def stuck(*args):
        out = real(*args)
        sound.sinks.pop(JACK, None)
        return out
    monkeypatch.setattr(outputs, "pactl", stuck)
    sound.jack, sound.playing = "available", ["spotify"]
    assert r.jack("Headphones") == "" and sound.playing == ["spotify"] and not r._hushed
