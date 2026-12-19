"""Настройки Джарвиса: значения по умолчанию ← ~/.config/jarvis/config.toml ← переменные окружения.

Ключи моделей лежат отдельно в ~/.config/jarvis/secrets.env (chmod 600) и попадают только в os.environ.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

SOCK = os.path.join(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"), "jarvis.sock")

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
CONFIG_DIR = Path(os.environ.get("JARVIS_CONFIG_DIR", Path.home() / ".config" / "jarvis"))
DATA_DIR = Path(os.environ.get("JARVIS_DATA_DIR", Path.home() / ".local" / "share" / "jarvis"))
# Права сессий Claude Code: default — только то, что разрешено в agent/.claude/settings.json (и инструменты Джарвиса);
# bypassPermissions — всё без вопросов (так задумано автором, но решать тебе).
PERMISSION_MODE = os.environ.get("JARVIS_PERMISSION_MODE", "default")


@dataclass
class Settings:
    # Обращение и место
    address: str = ""                      # обращение в готовых фразах («сэр»); пусто — без обращения
    profile_dir: str = ""                  # где SOUL.md и USER.md; пусто — ~/.config/jarvis
    city: str = ""                         # для погоды и обстановки, например «Берлин»
    latitude: float = 0.0
    longitude: float = 0.0
    timezone: str = "UTC"                  # например Europe/Berlin

    # Слух
    wake_words: list[str] = field(default_factory=lambda: ["джарвис", "джервис"])
    stop_words: list[str] = field(default_factory=lambda: ["стоп", "стой", "хватит", "замолчи", "отбой", "тихо"])
    input_device: str | None = None        # имя/номер микрофона для sounddevice; None — системный
    end_silence: float = 0.75              # с тишины после речи — конец фразы
    max_utterance: float = 0.0  # 0 — без ограничения длины фразы
    followup_window: float = 15.0          # с после ответа: реплика без «Джарвис»; 10 с не хватало подумать (19.11: 8 повторных «Джарвис» через 14–37 с)
    vad_threshold: float = 0.5
    clap_cmd: str = ""                     # три хлопка у компьютера → эта команда (claps.py); пусто — выкл
    # перебивать любой речью (просьба владельца 05.12). Слушается микрофон без эха (echo.py): 19.11 без него эхо
    # колонок («Razer» → «Разер») сочли владельцем. Нет эхоподавления — перебивают только имя и стоп-слова
    barge_speech: bool = True

    # Голос: движки по порядку. supertonic — локально, 44 кГц, основной (модель: tools/get-supertonic.sh); без неё сразу
    # следующий. silero — локально, быстрее, но беднее интонацией; piper — тоже локально (голос dmitri).
    # gemini — красивее, но бесплатно лишь 10 запросов в сутки на модель; edge — облако Microsoft,
    # с осени 2026 обрывает фразы длиннее ~3 с. Оба — только по желанию, в config.toml.
    tts_engines: list[str] = field(default_factory=lambda: ["supertonic", "silero"])
    supertonic_voice: str = "M2"           # мужские M1–M5: M2 и M5 самые низкие и неторопливые
    supertonic_steps: int = 5              # 5 — разборчиво (как Silero); 3 глотает короткие фразы; 8 — на 50% дольше без выигрыша
    supertonic_speed: float = 1.05         # темп
    # Ударения (stress.py): marks — «ё» и знак ударения, yo — только «ё», off — как раньше. Замер 13.11.2026, 60 фраз:
    # ударный слог самый громкий у 58% слов против 55% без знаков, ошибок распознавания 10 и 12 на 400 слов. +400 МБ памяти.
    supertonic_stress: str = "marks"
    silero_model: str = "v5_6_ru.pt"
    piper_voice: str = "ru_RU-dmitri-medium"  # для tts_engines = ["piper", "silero"]  # новее v5: точнее ударения и омографы
    gemini_tts_model: str = "gemini-3.8-flash-lite-tts"
    gemini_voice: str = "Charon"
    gemini_tts_style: str = "calm, dry British butler, measured pace, subtle irony"
    voice: str = "ru-RU-DmitryNeural"
    voice_pitch: str = "-6Hz"
    voice_fx: bool = True                  # обработка голоса: без гула и резких свистящих, ровная громкость (polish.py)
    sound_theme: str = "butler"            # звуки: butler (тёплые ноты) | drop (капля) | bell (колокольчик) | wood (маримба) | classic (прежние)
    local_speaker: str = "aidar"           # голос Silero: aidar | eugene (eugene тараторит: 17 знаков в секунду против 13)
    silero_pitch: str = "medium"           # x-low | low | medium | high
    silero_rate: str = "medium"            # x-slow | slow | medium | fast
    volume: float = 1.0
    # Перекраска голоса своей моделью RVC (models/rvc/*.pth + .index). Пусто — выключено.
    # На CPU ~1× реального времени: первое предложение звучит с задержкой ≈ его длине.
    rvc_model: str = ""
    rvc_index: str = ""
    rvc_pitch: int = 0                     # полутона
    rvc_index_rate: float = 0.5
    rvc_gate: float = 0.0                  # дБ ниже пика входа, где выход глушится (0 — выкл.)

    # Мозг: порядок провайдеров; без ключа провайдер пропускается
    # deepseek — платный (дёшево), подключается, если в secrets.env есть DEEPSEEK_API_KEY
    # 2026-10-31: Gemini сразу после 120b. При 429 у 120b раньше шла gpt-oss-20b — она портит имена инструментов
    # («windows<|channel|>commentary»), а qwen изображает вызов текстом вместо настоящего вызова.
    providers: list[str] = field(default_factory=lambda: ["groq:openai/gpt-oss-120b", "gemini", "groq:openai/gpt-oss-20b",
                                                          "groq:qwen/qwen3.8-27b", "deepseek", "openclaw"])
    deepseek_model: str = "deepseek-v4-flash"  # как в рабочем конфиге OpenClaw
    # Groq: ~0.2 с до первого слова (замерено 2026-10-27). У каждой модели свой бесплатный лимит
    # 8000 токенов/мин — при 429 переходим к следующей, первая отдыхает.
    groq_models: list[str] = field(default_factory=lambda: ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"])
    groq_reasoning: str = "medium"  # low быстрее на ~0.3 с, но путает факты (проверено: путает исторические факты)
    gemini_model: str = "gemini-flash-lite-latest"
    vision_model: str = "gemini-flash-lite-latest"  # 2026-10-31: flash-latest не отвечал за 20 с, lite — ~2 с
    openclaw_model: str = "anthropic/claude-haiku-5-5"
    delegate_model: str = "anthropic/claude-sonnet-5-5"
    delegate_bg_model: str = "anthropic/claude-opus-5-5"
    claude_model: str = "sonnet"            # delegate → Claude Code (agent/), быстрые задачи
    brain: str = "claude"                  # claude — разговор ведёт постоянная сессия Claude Code; groq — как раньше
    # 12.11.2026, 9 фраз на модель: haiku — первое слово через 0.5–0.9 с, весь ответ 2.0–6.8 с; sonnet — 0.7–1.6 и 3.0–8.8 с.
    # Инструменты и delegate (с верным quick) обе выбрали одинаково; тяжёлое всё равно уходит в delegate → sonnet/opus.
    # 19.11: владелец просил «поумнее» — haiku выдумывал содержимое страниц и путался в задачах; берём sonnet.
    # 20.11: sonnet в голосе ошибок не убрал (сам брался за многошаговое, выбирал не то действие), а первый звук
    # вырос с 1.4 до 2.9 с. Владелец согласился на haiku; всё сложное CLAUDE_RULES отдают в delegate → sonnet/opus.
    claude_brain_model: str = "haiku"
    claude_brain_effort: str = "low"       # low: на 0.3–0.6 с быстрее; для управления ПК хватает
    claude_bg_model: str = "opus"           # фоновые задачи
    first_token_timeout: float = 6.0       # провайдер молчит дольше — переходим к следующему

    # Проактивность
    quiet_start: int = 23
    quiet_end: int = 8
    greet_on_start: bool = True
    welcome_back_after: float = 30 * 60    # с блокировки экрана — поприветствовать при разблокировке
    battery_warn: list[int] = field(default_factory=lambda: [20, 10, 5])
    cpu_temp_warn: float = 92.0
    # Время за компьютером (activity.py). 0 в *_limit_min — без напоминаний
    game_limit_min: int = 120              # мин игры подряд до первого напоминания
    game_repeat_min: int = 60              # дальше — через столько минут
    pc_limit_min: int = 180                # мин за компьютером без перерыва
    pc_repeat_min: int = 60
    break_min: int = 10                    # такая пауза считается перерывом и обнуляет счётчик
    watch_game_frames: bool = True         # кадр окна игры уходит в Gemini, чтобы не перебить бой; False — только при выходе из игры
    # Кто дома (presence.py)
    presence_port: int = 8766              # сюда iPhone шлёт POST /home и /away; 0 — не слушать
    owner_phone: str = ""                  # имя iPhone владельца в Tailscale: tailscale ping находит его в домашней сети
    home_router_mac: str = ""              # MAC домашнего роутера; пусто — сеть не смотрим
    presence_ignore: list[str] = field(default_factory=list)  # MAC не-людей: репитер, умные устройства, серверы
    hall_cmd: str = ""                     # микрофон в холле (hall.py): команда, отдающая 16 кГц моно s16le; пусто — выкл
    doorbell: bool = False                 # объявлять звонок в дверь и замок; 16.12 владелец: «бесполезны»
    hall_out_cmd: str = ""                 # динамик в холле (rooms.py): команда, играющая 48 кГц моно s16le со stdin; пусто — в холле только звонок
    hall_speaker_cmd: str = ""             # колонка в холле на Bluetooth компьютера: такая же команда, поток держим открытым (не уснёт); пусто — только телефон

    @property
    def data_dir(self) -> Path:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        return DATA_DIR


def load_secrets(path: Path | None = None) -> None:
    """KEY=VALUE из secrets.env в os.environ (уже заданные переменные не трогаем)."""
    path = path or CONFIG_DIR / "secrets.env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


def load(path: Path | None = None) -> Settings:
    load_secrets()
    s = Settings()
    path = path or CONFIG_DIR / "config.toml"
    if path.exists():
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(Settings)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"{path}: неизвестные параметры {sorted(unknown)}")
        for k, v in data.items():
            setattr(s, k, v)
    return s
