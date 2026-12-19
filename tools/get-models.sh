#!/bin/sh
# Downloads the models Jarvis needs into models/ (about 610 MB on disk).
#   vosk-model-small-ru-0.22  wake-word spotter (88 MB)
#   v5_6_ru.pt                Silero TTS, the fallback voice (141 MB)
#   supertonic3               Supertonic 3 TTS, the main voice (382 MB), via get-supertonic.sh
# GigaAM (speech-to-text) downloads itself on first start through the Hugging Face cache.
set -eu
cd "$(dirname "$0")/.."
mkdir -p models
cd models
if [ ! -d vosk-model-small-ru-0.22 ]; then
    curl -fL -o vosk.zip https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip
    unzip -q vosk.zip && rm vosk.zip
fi
[ -f v5_6_ru.pt ] || curl -fL -o v5_6_ru.pt https://models.silero.ai/models/tts/ru/v5_6_ru.pt
cd ..
[ -f models/supertonic3/onnx/vocoder.onnx ] || sh tools/get-supertonic.sh
echo "models ready"
