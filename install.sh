#!/bin/sh
# Установка Джарвиса: команда `jarvis` в ~/.local/bin и автозапуск с графическим сеансом.
set -eu
cd "$(dirname "$0")"
DIR="$(pwd)"

[ -x .venv/bin/python ] || { echo "нет .venv — см. README, раздел Install"; exit 1; }
[ -d models/vosk-model-small-ru-0.22 ] || { echo "нет моделей — запустите tools/get-models.sh"; exit 1; }
[ -f models/supertonic3/onnx/vocoder.onnx ] || echo "нет голоса Supertonic: tools/get-supertonic.sh (без него говорит Silero)"

mkdir -p "$HOME/.local/bin" "$HOME/.config/systemd/user" "$HOME/.config/jarvis"
ln -sf "$DIR/bin/jarvis" "$HOME/.local/bin/jarvis"
cp systemd/jarvis.service systemd/jarvis-improve.service systemd/jarvis-improve.timer "$HOME/.config/systemd/user/"
systemctl --user daemon-reload

systemctl --user enable jarvis.service
echo "Ночной самоулучшатель (по желанию): systemctl --user enable --now jarvis-improve.timer"
echo "Готово. Запуск сейчас: systemctl --user start jarvis   •   лог: journalctl --user -u jarvis -f"
