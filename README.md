<p align="center"><img src="docs/icon.svg" width="112" alt="jarvis-voice icon"></p>

<h1 align="center">jarvis-voice</h1>

<p align="center">A local voice assistant for the Linux desktop. Call it by name, interrupt it mid-sentence, let Claude Code do the heavy lifting.</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-MIT-2b2b2b" alt="MIT">
  <img src="https://img.shields.io/badge/python-3.12-2b2b2b" alt="Python 3.12">
  <img src="https://img.shields.io/badge/speech-Russian-2b2b2b" alt="Russian speech">
  <img src="https://img.shields.io/badge/brain-Claude%20Code-2b2b2b" alt="Claude Code">
</p>

Most "Jarvis" projects are a microphone loop around a chat API: you wait for a beep, speak, wait for the whole answer to be generated, and then listen to all of it. This one tries to behave like a person in the room. It listens for its name without a push-to-talk key, starts talking while the model is still writing, stops the moment you talk over it, and keeps listening for a follow-up without being called again. Anything bigger than one action (fix a config, fill a form, research a product) goes to a background Claude Code task, and you hear the result when it is done.

It speaks and understands Russian out of the box: the wake word, speech recognition (GigaAM) and voices (Supertonic, Silero) are Russian models. The code is language-agnostic in most places, but switching to another language means swapping those models and the prompts in `jarvis/persona.py`.

<p align="center"><img src="docs/pipeline.svg" width="860" alt="How one turn flows"></p>

## Features

- Wake word with no cloud: a Vosk spotter at about 3 % CPU, every hit double-checked by GigaAM, so music and TV rarely wake it.
- Follow-up window: for 15 seconds after an answer you can keep talking without the name. Speech that is clearly not for it ("ugh, missed again") gets silence.
- Barge-in: talk over it and it stops and listens. A second PipeWire instance runs WebRTC echo cancellation, so it can hear you over its own voice. Without echo cancellation, the name and stop words still work.
- Streaming voice: the first clause is synthesized as soon as a few words arrive, the rest sentence by sentence while the next ones render. Numbers, units and Latin words are spelled out for the Russian voice.
- Brain: a persistent Claude Code session (`claude -p` in stream-JSON mode) with Jarvis's own MCP tools; Groq, Gemini, DeepSeek or an OpenClaw gateway as fallbacks.
- `delegate`: multi-step jobs go to a background Claude Code run in `agent/` (Sonnet by default, Opus for long background work). You can add details while it works; the summary is spoken when it finishes.
- Instant commands without any model (about 0.1 s): time, volume, pause and next, browser tabs, scrolling, the room light.
- Music with no window: YouTube Music through mpv and yt-dlp, the next track downloaded in advance so there is no gap. Unknown artist names are matched by sound against what you have listened to before, instead of playing a random video.
- Desktop control: apps open on a free workspace so your focus stays put (Hyprland), audio output switching, screenshots described by Gemini, reminders and timers that survive restarts, weather from Open-Meteo, web search and reading.
- Memory: "remember that..." writes to `USER.md`; past conversations are searchable. Corrections about manners ("too long", "don't offer") are saved as rules and apply from the next answer.
- Optional extras: three hand claps run a command of your choice, a second-room microphone over SSH, presence detection for "I left home", a Philips WiZ lamp through [deskglow](https://github.com/yabogsegodnia/deskglow), Dota 2 meta and builds, nightly self-review (below).

## Requirements

- Linux with PipeWire. Hyprland for the window and workspace tools; the rest works on other desktops.
- Python 3.12. Everything runs on the CPU; no GPU needed.
- [Claude Code](https://docs.anthropic.com/en/docs/claude-code) (`claude` on PATH, logged in) for the default brain. Without it, set `brain = "groq"` and put a Groq or Gemini key in `secrets.env`.
- `mpv`, `yt-dlp`, `playerctl`, `wpctl`; optionally `ydotool` and `grim`.

## Install

```sh
git clone https://github.com/yabogsegodnia/jarvis-voice ~/jarvis
cd ~/jarvis
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
tools/get-models.sh                    # Vosk, Silero and Supertonic, about 600 MB
mkdir -p ~/.config/jarvis
cp config.example.toml ~/.config/jarvis/config.toml     # set your city and coordinates
./install.sh                           # `jarvis` command + user service
systemctl --user start jarvis
journalctl --user -u jarvis -f         # what it hears and does
```

The systemd unit expects the checkout at `~/jarvis`. GigaAM (about 250 MB) downloads itself on the first start.

Check the setup with `jarvis doctor`: microphone, models, keys, latency.

## Usage

Say "Джарвис, какая погода завтра?" in one breath, or "Джарвис." and wait for the short answer before your request.

```sh
jarvis chat               # talk by text instead of voice
jarvis ask "вопрос"       # one question
jarvis say "текст"        # test the voice
jarvis inject file.wav    # run a 16 kHz mono recording through hearing and brain
jarvis ctl status|stop|listen|say <text>   # talk to the running daemon
```

Useful key bindings (Hyprland): `jarvis ctl listen` to speak without the name, `jarvis ctl stop` to make it stop talking (pressed twice within 0.7 s it also cancels background tasks).

## Configuration

`~/.config/jarvis/config.toml` takes any field of `jarvis/config.py`; [config.example.toml](config.example.toml) lists the common ones. Two Markdown files next to it shape the conversation and are re-read on the fly:

- `SOUL.md`: character and manner. The default is a dry British butler who speaks Russian and keeps it short.
- `USER.md`: about you. Jarvis maintains its "Запомнено" section itself.

The working rules (use tools instead of guessing, never claim an action it did not take, stay silent on speech not meant for it) live in `jarvis/persona.py` and take priority over both files.

### Permissions

By default the Claude Code sessions run in the `default` permission mode: they may use Jarvis's own tools and the commands allowed in `agent/.claude/settings.json`, nothing else. To let Jarvis do anything on your machine without asking, set `JARVIS_PERMISSION_MODE=bypassPermissions` in the service environment. Do that knowingly: it can then delete files and send messages on a misheard command.

Edit `agent/CLAUDE.md` to tell background tasks where your projects are and what they may do.

## Nightly self-review

`jarvis-improve.timer` (off by default, `systemctl --user enable --now jarvis-improve.timer`) runs `bin/jarvis-improve` once a day at night. `jarvis review` counts the past day: latencies, false wake-ups, repeated calls by name, long answers, signs of irritation. Claude Code reads the numbers and the conversations and makes at most three small changes on a separate branch, each with a regression test. If the tests pass, the change is merged and the service restarted; if Jarvis does not come back up, the commit is reverted. Uncommitted work of yours is never touched: the change is left as a patch instead.

## Tests

```sh
.venv/bin/python -m pytest -q          # logic, hearing on recorded phrases, brain with a fake model
.venv/bin/python tests/sim_daemon.py   # end-to-end run of the daemon on recorded phrases
```

The recorded phrases in `tests/audio` are synthetic (Edge TTS voices). `JARVIS_DRY_RUN=1` only describes actions instead of doing them; `JARVIS_NULL_AUDIO=1` disables audio output. Some tests need the models from `tools/get-models.sh`, and one checks voice synthesis speed, so it can fail on a busy CPU.

## Limitations

- Russian only without model and prompt changes.
- Built and tuned on one laptop with one microphone. Thresholds in `jarvis/hearing.py` may need adjusting for yours; the log shows every wake-word check (`🔎`) to tune by.
- The claps detector and room-sound detection need a CED-tiny audio tagger exported to ONNX at `models/ced-tiny/model.onnx`; it is not downloaded by `get-models.sh`.
- The comments and log messages are in Russian.

## License

MIT for the code. The models it downloads come with their own licenses; check them before any commercial use.
