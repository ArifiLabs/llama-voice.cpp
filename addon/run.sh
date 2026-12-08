#!/usr/bin/env bash
set -euo pipefail

OPTIONS_FILE="/data/options.json"
MODELS_DIR="/share/llama-voice/models"
SPEAKERS_DIR="/share/llama-voice/speakers"
mkdir -p "${MODELS_DIR}" "${SPEAKERS_DIR}"

PROFILE=$(jq -r '.profile // "smart-home"' "${OPTIONS_FILE}" 2>/dev/null || echo "smart-home")
DEFAULT_VOICE=$(jq -r '.default_voice // "af_heart"' "${OPTIONS_FILE}" 2>/dev/null || echo "af_heart")
STT_LANG=$(jq -r '.stt_language // "en"' "${OPTIONS_FILE}" 2>/dev/null || echo "en")
IDLE_SLEEP=$(jq -r '.idle_sleep_s // 300' "${OPTIONS_FILE}" 2>/dev/null || echo "300")
TAG_SPK=$(jq -r '.speaker_tag_transcript // false' "${OPTIONS_FILE}" 2>/dev/null || echo "false")
LLM_URL=$(jq -r '.llm_url // ""' "${OPTIONS_FILE}" 2>/dev/null || echo "")
LLM_MODEL=$(jq -r '.llm_model // ""' "${OPTIONS_FILE}" 2>/dev/null || echo "")

case "${PROFILE}" in
    smart-home)
        PACK="smart-home-pack"
        SENTINEL="cohere-transcribe-2.0-nano-q5_0.gguf"
        SRV_PROFILE="smart-home"
        ;;
    smart-home-cpu)
        PACK="smart-home-cpu-pack"
        SENTINEL="cohere-transcribe-2.0-nano-q4_k.gguf"
        SRV_PROFILE="smart-home-cpu"
        ;;
    starter)
        PACK="starter-pack"
        SENTINEL="whisper-tiny-q5_0.gguf"
        SRV_PROFILE="smart-home-cpu"
        ;;
    *)
        PACK="smart-home-pack"
        SENTINEL="cohere-transcribe-2.0-nano-q5_0.gguf"
        SRV_PROFILE="smart-home"
        ;;
esac

if [ ! -f "${MODELS_DIR}/${SENTINEL}" ] || [ ! -f "${MODELS_DIR}/kokoro-82m-f16.gguf" ]; then
    echo "[llama-voice add-on] Downloading MIT/Apache-2.0 ${PACK} into ${MODELS_DIR}..."
    /opt/llama-voice/llama-voice-cli --download "${PACK}" --models-dir "${MODELS_DIR}"
fi

ARGS=(
    --profile "${SRV_PROFILE}"
    --models-dir "${MODELS_DIR}"
    --default-voice "${DEFAULT_VOICE}"
    --stt-lang "${STT_LANG}"
    --speaker-dir "${SPEAKERS_DIR}"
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
