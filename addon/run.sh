#!/usr/bin/env bash
set -euo pipefail

OPTIONS_FILE="/data/options.json"
MODELS_DIR="/share/llama-voice/models"
SPEAKERS_DIR="/share/llama-voice/speakers"
mkdir -p "${MODELS_DIR}" "${SPEAKERS_DIR}"

DEFAULT_VOICE=$(jq -r '.default_voice // "af_heart"' "${OPTIONS_FILE}" 2>/dev/null || echo "af_heart")
STT_LANG=$(jq -r '.stt_language // "en"' "${OPTIONS_FILE}" 2>/dev/null || echo "en")
IDLE_SLEEP=$(jq -r '.idle_sleep_s // 300' "${OPTIONS_FILE}" 2>/dev/null || echo "300")
TAG_SPK=$(jq -r '.speaker_tag_transcript // false' "${OPTIONS_FILE}" 2>/dev/null || echo "false")
LLM_URL=$(jq -r '.llm_url // ""' "${OPTIONS_FILE}" 2>/dev/null || echo "")
LLM_MODEL=$(jq -r '.llm_model // ""' "${OPTIONS_FILE}" 2>/dev/null || echo "")

if [ ! -f "${MODELS_DIR}/kokoro-82m-f16.gguf" ]; then
    echo "[llama-voice add-on] Downloading MIT/Apache-2.0 starter-pack into ${MODELS_DIR}..."
    /opt/llama-voice/llama-voice-cli --download starter-pack --models-dir "${MODELS_DIR}"
fi

ARGS=(
    --kokoro "${MODELS_DIR}/kokoro-82m-f16.gguf"
    --default-voice "${DEFAULT_VOICE}"
    --stt "${MODELS_DIR}/whisper-tiny-q5_0.gguf"
    --stt-lang "${STT_LANG}"
    --vad "${MODELS_DIR}/silero-vad-v5.gguf"
    --speaker-id "${MODELS_DIR}/wespeaker-resnet34-f16.gguf"
    --speaker-dir "${SPEAKERS_DIR}"
    --wake "${MODELS_DIR}/openwakeword.gguf"
    --http-host 0.0.0.0 --http-port 10208
    --wyoming-host 0.0.0.0 --wyoming-port 10207
    --idle-sleep-s "${IDLE_SLEEP}"
)

if [ "${TAG_SPK}" = "true" ]; then
    ARGS+=(--speaker-tag-transcript)
fi
if [ -n "${LLM_URL}" ]; then
    ARGS+=(--llm-url "${LLM_URL}")
fi
if [ -n "${LLM_MODEL}" ]; then
    ARGS+=(--llm-model "${LLM_MODEL}")
fi

exec /opt/llama-voice/llama-voice-server "${ARGS[@]}"
