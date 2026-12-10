# Drop-In Integration Recipes for `llama-voice.cpp`

Copy-paste setups to wire `llama-voice.cpp` into **Open-WebUI**, **Home Assistant (Wyoming)**, **OpenAI Realtime / Pipecat / LiveKit**, and **sibling `ArifiLabs/llama.cpp` servers** with zero Python runtime dependencies.

All examples use strictly permissive MIT / Apache-2.0 GGUF models from [ArifiLabs on Hugging Face](https://huggingface.co/collections/ArifiLabs/local-voice-ai-gguf-6b1a2267c1ca6f3c94fb4723).

---

## 1. Open-WebUI (Local Kokoro-82M TTS + Cohere Transcribe 2.0 STT)

Start `llama-voice-server` once (OpenAI-compatible `/v1/audio/speech` and `/v1/audio/transcriptions`):

```bash
llama-voice-cli --download smart-home-pack --models-dir models
llama-voice-server --profile smart-home --models-dir models --http-host 0.0.0.0 --http-port 10208
```

In **Open-WebUI -> Admin Panel -> Settings -> Audio**:

| Setting | Value |
| :--- | :--- |
| **Speech-to-Text Engine** | `OpenAI` |
| **STT API Base URL** | `http://127.0.0.1:10208/v1` (or `http://host.docker.internal:10208/v1` from Docker) |
| **STT API Key** | `local` (any non-empty string) |
| **STT Model** | `cohere-transcribe-2.0-nano` |
| **Text-to-Speech Engine** | `OpenAI` |
| **TTS API Base URL** | `http://127.0.0.1:10208/v1` |
| **TTS API Key** | `local` |
| **TTS Model** | `kokoro-82m` |
| **TTS Voice** | `af_heart` (or any of the 54 voices: `bm_george`, `am_michael`, `bf_emma`, `ef_dora`, `ff_siwis`) |

> **Tip:** Add custom word pronunciations anytime at `http://127.0.0.1:10208/` (TTS Studio -> Custom Pronunciations) with `0` LLM tokens and `0` VRAM.

---

## 2. Home Assistant (Single-PID Multi-Port Wyoming: STT + TTS + Wake)

Run all three Wyoming services from one C++20 binary (no separate Piper, Whisper, or openWakeWord containers):

```bash
llama-voice-cli --download smart-home-pack --models-dir models
llama-voice-server --profile smart-home --models-dir models \
  --pronunciations-file ./pronunciations.json \
  --wyoming-bind tts=0.0.0.0:10207 \
  --wyoming-bind stt=0.0.0.0:10301 \
  --wyoming-bind wake=0.0.0.0:10400 \
  --http-host 0.0.0.0 --http-port 10208
```

In **Home Assistant -> Settings -> Devices & Services -> Add Integration -> Wyoming Protocol**:
1. Add `127.0.0.1` port `10207` (TTS: Kokoro-82M / Reverb / Kale-Nano)
2. Add `127.0.0.1` port `10301` (STT: Cohere Transcribe 2.0 Nano + DPDFNet Natural Mode + Smart-EOS)
3. Add `127.0.0.1` port `10400` (Wake Word: 3-Stage openWakeWord + Cohere LLR + WeSpeaker Shield)

Select all three inside **Settings -> Voice Assistants -> Assist Pipeline**.

---

## 3. OpenAI Realtime API / Pipecat / LiveKit (`/v1/realtime` Full-Duplex)

Start the server bridged directly to any local `llama.cpp` (or OpenAI-compatible) LLM:

```bash
llama-voice-server --profile voice-chat --models-dir models \
  --llm-url http://127.0.0.1:8080 \
  --http-port 10208
```

Connect via WebSocket (`ws://127.0.0.1:10208/v1/realtime`) and configure style-aware full-duplex barge-in (`patient`, `balanced`, or `assertive`) with zero-clip FIFO opening-syllable replay:

```json
{
  "type": "session.update",
  "voice": "af_heart",
  "input_sample_rate": 16000,
  "turn_detection": {
    "type": "server_vad",
    "threshold": 0.45,
    "silence_duration_ms": 650,
    "smart_eos": true,
    "turn_style": "balanced",
    "create_response": true
  }
}
```

- **Built-in Browser Test:** Open `http://127.0.0.1:10208/` -> **Live Voice Chat** tab to test full-duplex speech, live `turn.decision` telemetry, and barge-in styles directly in your browser.
- **Turn styles:**
  - `patient`: `380 ms` sustained speech confirm + `320 ms` grace (ignores coughs, clicks, and listener `"mm-hmm"`).
  - `balanced`: `260 ms` confirm + `200 ms` grace (default conversational smart-home voice).
  - `assertive`: `180 ms` confirm + `140 ms` grace (fast cut-in for power users).

---

## 4. Zero-Contention Pairing with `ArifiLabs/llama.cpp` (Same Mini-PC / iGPU)

When running a large local LLM on `:8080` (`Qwen4-35B-A3B`, `Llama`, etc.) on the same consumer AMD/Intel iGPU machine:

1. **Hide cold LLM wake latency behind your voice (`--wake-prewarm-url`):** When your `llama-server` uses `--sleep-idle-seconds 3600`, pass `--wake-prewarm-url http://127.0.0.1:8080`. The moment your wake word fires, `llama-voice-server` checks `GET /props` (`< 1 ms`, zero KV touch when awake) and wakes cold experts in the background while you speak your question.
2. **Optional zero-GPU-contention CPU pinning (`--stt-cpu`, `--speaker-id-cpu`, `--cpu-affinity`):** Pin STT (`Cohere Nano Q4_K` runs at `38.9x` real-time on AVX-512 CPU!) and WeSpeaker strictly to dedicated CPU cores (`0 MiB` VRAM) so the iGPU stays 100% dedicated to your LLM:

```bash
llama-voice-server \
  --stt models/cohere-transcribe-2.0-nano-q4_k.gguf --stt-no-align --stt-cpu \
  --speaker-id models/wespeaker-resnet34-f16.gguf --speaker-id-cpu \
  --kokoro models/kokoro-82m-f16.gguf --lazy-kokoro \
  --audio-filter-model models/dpdfnet8-q8_0.gguf --audio-filter-natural \
  --vad models/silero-vad-v5.gguf \
  --wake models/openwakeword.gguf \
  --cpu-affinity 4-7 \
  --wake-prewarm-url http://127.0.0.1:8080 \
  --http-port 10208 --wyoming-port 10207
```

---

## 5. Multi-Speaker Meeting Subtitles (`curl` One-Liner)

Export labeled `.srt` or `.vtt` subtitles locally (`37.3x` real-time, `0` cloud uploads):

```bash
curl -s -F "file=@meeting.wav" \
  -F "response_format=srt" \
  -F "diarize=true" \
  http://127.0.0.1:10208/v1/audio/transcriptions > meeting.srt
```
