"""jarvis — голосовой ассистент.

  python -m jarvis run                 демон: микрофон → «Джарвис» → ответ голосом
  python -m jarvis chat [--mute]       разговор текстом в терминале (с голосом или без)
  python -m jarvis ask "вопрос"        один вопрос
  python -m jarvis say "текст"         проверить голос
  python -m jarvis inject file.wav     прогнать запись через слух (как будто сказали в микрофон)
  python -m jarvis ctl stop|listen|output|speaker|status|say <текст>|ask <текст>   команда работающему демону
  python -m jarvis doctor              проверка: микрофон, модели, ключи, задержки
"""
from __future__ import annotations

import argparse
import logging
import socket
import sys
import time
from logging.handlers import RotatingFileHandler


def setup_logging(settings, verbose: bool) -> None:
    fmt = logging.Formatter("%(asctime)s %(name)s %(levelname).1s %(message)s", "%d.%m %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fh = RotatingFileHandler(settings.data_dir / "jarvis.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)
    for noisy in ("httpx", "httpcore", "primp", "ddgs", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_ctl(args) -> int:
    from .config import SOCK  # не daemon: тот тянет numpy и модели, Super+Escape ждал секунду

    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect(SOCK)
    except OSError:
        print("демон не запущен (systemctl --user start jarvis)", file=sys.stderr)
        return 1
    s.sendall(" ".join(args.words).encode())
    print(s.recv(65536).decode().strip())
    return 0


class TextSession:
    """Мозг и голос создаются один раз — для chat и ask."""

    def __init__(self, settings, mute: bool):
        from .brain import Brain
        from .memory import Memory

        self.voice = None
        if not mute:
            from .voice import Voice

            self.voice = Voice(settings)
        self.brain = Brain(settings, Memory(settings.data_dir / "jarvis.db"),
                           announce=lambda t: print(f"\n[Джарвис, фоном] {t}"))

    def ask(self, question: str) -> None:
        t0 = time.time()
        first = []

        def deltas():
            for d in self.brain.respond(question):
                if not first:
                    first.append(time.time() - t0)
                print(d, end="", flush=True)
                yield d

        if self.voice:
            self.voice.say_stream(deltas())
        else:
            for _ in deltas():
                pass
        print(f"\n  ({self.brain.last_provider}, первое слово {first[0] if first else -1:.2f} с)")


def run_text(settings, question: str, mute: bool) -> None:
    TextSession(settings, mute).ask(question)


def cmd_inject(settings, path: str, mute: bool) -> None:
    import wave

    import numpy as np

    from . import hearing

    w = wave.open(path)
    if w.getframerate() != hearing.RATE or w.getnchannels() != 1:
        raise SystemExit("нужен WAV 16 кГц моно (ffmpeg -i in -ar 16000 -ac 1 out.wav)")
    audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    spot = hearing.Spotter(settings.wake_words)
    hit = None
    for i in range(0, audio.size, hearing.BLOCK):
        hit = hit or spot.feed(audio[i:i + hearing.BLOCK])
    t0 = time.time()
    text = hearing.Stt()(audio)
    found, rest = hearing.split_wake(text, settings.wake_words)
    print(f"спот: {hit or '—'} | распознано за {time.time() - t0:.2f} с: «{text}» | имя: {found} | команда: «{rest}»")
    if found and rest:
        run_text(settings, rest, mute)


def cmd_doctor(settings) -> int:
    import os

    ok = True

    def check(name, fn):
        nonlocal ok
        t0 = time.time()
        try:
            res = fn()
            print(f"  ✔ {name}: {res} ({time.time() - t0:.2f} с)")
        except Exception as e:
            ok = False
            print(f"  ✘ {name}: {e}")

    import sounddevice as sd

    print("Звук:")
    check("микрофон", lambda: sd.query_devices(settings.input_device, "input")["name"])
    check("вывод", lambda: sd.query_devices(None, "output")["name"])
    print("Слух:")
    from . import hearing

    check("Vosk (имя)", lambda: hearing.Spotter(settings.wake_words) and "ok")
    check("GigaAM (речь)", lambda: hearing.Stt() and "ok")
    print("Ключи:")
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        print(f"  {'✔' if os.environ.get(k) else '·'} {k} {'задан' if os.environ.get(k) else 'нет'}")
    print("Мозг:")
    from . import llm

    for p in llm.build(settings, llm.OpenClaw(settings.openclaw_model)):
        def probe(p=p):
            t0 = time.time()
            for kind, val in p.stream([{"role": "user", "content": "Ответь одним словом: столица Литвы?"}]):
                if kind == "text":
                    return f"первое слово через {time.time() - t0:.2f} с"
            return "пустой ответ"
        check(p.name, probe)
    print("Голос:")
    from .voice import Voice

    v = Voice(settings)
    for e in v.engines:
        def synth(e=e):
            t0 = time.time()
            for _ in e.stream("Проверка связи."):
                return f"первый звук через {time.time() - t0:.2f} с"
        check(e.name, synth)
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="jarvis", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    p = sub.add_parser("chat"); p.add_argument("--mute", action="store_true")
    p = sub.add_parser("ask"); p.add_argument("text"); p.add_argument("--mute", action="store_true")
    p = sub.add_parser("say"); p.add_argument("text")
    p = sub.add_parser("inject"); p.add_argument("wav"); p.add_argument("--mute", action="store_true")
    p = sub.add_parser("ctl"); p.add_argument("words", nargs="+")
    sub.add_parser("doctor")
    p = sub.add_parser("review", help="цифры и разговоры за сутки (только чтение)")
    p.add_argument("--since", type=float, help="с какого момента, unix-время; по умолчанию сутки назад")
    p.add_argument("--prev", help="json прошлого разбора: для сравнения")
    p.add_argument("--json", help="куда сохранить цифры")
    args = ap.parse_args(argv)

    if args.cmd == "ctl":
        return cmd_ctl(args)
    if args.cmd == "review":
        from .review import cmd_review

        return cmd_review(args)

    from . import config

    settings = config.load()
    setup_logging(settings, args.verbose)
    if args.cmd == "run":
        from .daemon import Jarvis

        Jarvis(settings).run()
    elif args.cmd == "say":
        from .voice import Voice

        Voice(settings).say(args.text)
    elif args.cmd == "ask":
        run_text(settings, args.text, args.mute)
    elif args.cmd == "chat":
        print("Разговор с Джарвисом. Пустая строка или Ctrl+D — выход.")
        session = TextSession(settings, args.mute)
        while True:
            try:
                q = input("\nВы: ").strip()
            except EOFError:
                break
            if not q:
                break
            print("Джарвис: ", end="")
            session.ask(q)
    elif args.cmd == "inject":
        cmd_inject(settings, args.wav, args.mute)
    elif args.cmd == "doctor":
        return cmd_doctor(settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
