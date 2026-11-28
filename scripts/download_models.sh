#!/usr/bin/env bash
# Download the local speech models (run once). Whisper downloads itself on first use.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
BASE=https://huggingface.co/rhasspy/piper-voices/resolve/main/en
# lessac: the analyst's voice. ryan and alan (British): used only to generate evaluation questions.
for v in en_US/lessac/medium/en_US-lessac-medium en_US/ryan/medium/en_US-ryan-medium en_GB/alan/medium/en_GB-alan-medium; do
  f=$(basename "$v")
  [ -f "models/$f.onnx" ] || curl -L --fail -o "models/$f.onnx" "$BASE/$v.onnx"
  [ -f "models/$f.onnx.json" ] || curl -L --fail -o "models/$f.onnx.json" "$BASE/$v.onnx.json"
done
echo "Pre-downloading Whisper model..."
python -c "from faster_whisper import WhisperModel; WhisperModel('${WHISPER_MODEL:-small.en}', device='cpu', compute_type='int8')"
echo "Models ready in ./models"
