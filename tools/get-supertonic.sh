#!/bin/sh
# Модель голоса Supertonic 3 (около 400 МБ, ONNX): models/supertonic3. Снимок архива закреплён по версии.
set -eu
cd "$(dirname "$0")/../models"
BASE=https://huggingface.co/supertone-oss-archive/supertonic-3/resolve/aafc6e32416a594460b32413efc49d7fe4ce6d46
mkdir -p supertonic3/onnx supertonic3/voice_styles
for f in LICENSE onnx/tts.json onnx/unicode_indexer.json onnx/duration_predictor.onnx onnx/text_encoder.onnx \
         onnx/vector_estimator.onnx onnx/vocoder.onnx voice_styles/M1.json voice_styles/M2.json voice_styles/M3.json \
         voice_styles/M4.json voice_styles/M5.json; do
    curl -fsSL -o "supertonic3/$f" "$BASE/$f"
done
echo "Готово: models/supertonic3"
