"""Сквозной прогон демона без микрофона и колонок: записанные фразы подаются как с микрофона (в реальном времени).

  JARVIS_SIM_SCRIPT по умолчанию — полный сценарий: команда, окно продолжения, только имя, чужая речь, перебивание.
  Запуск: .venv/bin/python tests/sim_daemon.py    (нужна сеть: модели Groq/Gemini)
"""
import os
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TMP = tempfile.mkdtemp(prefix="jarvis-sim-")
os.environ.update(JARVIS_DRY_RUN="1", JARVIS_NULL_AUDIO="1", JARVIS_DATA_DIR=TMP, XDG_RUNTIME_DIR=TMP)

import numpy as np  # noqa: E402

from jarvis import config, hearing  # noqa: E402
from jarvis.__main__ import setup_logging  # noqa: E402
from jarvis.daemon import Jarvis  # noqa: E402

AUDIO = ROOT / "tests" / "audio"

SCRIPT = [
    ("silence", 1.5),
    ("cmd_time_dmi", "имя + мгновенная команда"),
    ("silence", 7.0),
    ("cmd_weather_sve", "имя + вопрос к модели с инструментом"),
    ("silence", 4.5),
    ("plain_date", "без имени, в окне после ответа — услышит"),
    ("silence", 7.0),
    ("only_wake_dmi", "только имя → сигнал → команда"),
    ("silence", 2.5),
    ("plain_time", "команда после отклика"),
    ("silence", 7.0),
    ("noise_talk_sve", "чужая речь — должен промолчать"),
    ("silence", 3.0),
    ("cmd_story_puck", "длинный ответ…"),
    ("silence", 4.0),
    ("only_wake_sve", "…перебивание по имени"),
    ("silence", 9.0),
]


def load(name: str) -> np.ndarray:
    w = wave.open(str(AUDIO / f"{name}.wav"))
    return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


class FakeMic(hearing.Mic):
    def __init__(self, script):
        super().__init__()
        self.script = script
        self.done = threading.Event()

    def start(self):
        threading.Thread(target=self._feed, daemon=True).start()

    def _feed(self):
        rng = np.random.default_rng(0)
        for item, note in self.script:
            if item == "silence":
                audio = (rng.normal(0, 30, int(note * hearing.RATE))).astype(np.int16)  # тихий фон комнаты
            else:
                print(f"\n🎤 {item}: {note}", flush=True)
                audio = load(item)
            for i in range(0, audio.size, hearing.BLOCK):
                block = audio[i:i + hearing.BLOCK]
                if block.size < hearing.BLOCK:
                    block = np.pad(block, (0, hearing.BLOCK - block.size))
                self.q.put(block)
                time.sleep(hearing.BLOCK / hearing.RATE)
        self.done.set()


def main():
    s = config.load()
    s.greet_on_start = False
    s.profile_dir = TMP  # не трогать настоящие SOUL.md/USER.md
    setup_logging(s, verbose=False)
    j = Jarvis(s)
    j.mic = FakeMic(SCRIPT)
    threading.Thread(target=j.run, daemon=True).start()
    j.mic.done.wait()
    time.sleep(1.0)
    print(f"\nлог: {TMP}/jarvis.log")


if __name__ == "__main__":
    main()
