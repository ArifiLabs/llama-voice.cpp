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

---

## 6. Pure C++20 Push-to-Talk Desktop Dictation (`llama-voice-dictate`)

Dictate directly into any app on Linux (Wayland/X11), macOS, or Windows with zero Python and zero extra RAM when pointing at a running `llama-voice-server` (or standalone with `--stt` + `--denoise`):

```bash
# Against a running server (fastest, 0 extra RAM, 268 ms on 4s speech):
llama-voice-dictate --server http://127.0.0.1:10208 --copy --type

# Standalone offline mode (no server required, 0 MiB VRAM):
llama-voice-dictate --stt models/cohere-transcribe-2.0-nano-q4_k.gguf \
  --denoise models/dpdfnet8-q8_0.gguf --cpu --copy --type

# Transcribe a recorded WAV directly to stdout:
llama-voice-dictate --server http://127.0.0.1:10208 --wav note.wav --quiet
```

- **KDE Plasma / GNOME / Hyprland Global Hotkey (Press once to start, press again to stop and paste):**
  ```bash
  pkill -USR1 llama-voice-dictate || llama-voice-dictate --server http://127.0.0.1:10208 --copy --type
  ```

---

## 7. Engine #16 `Srota-Turn` Stereo Full-Duplex, WebRTC Signaling & Proactive Turns

Add causal neural turn-taking (`Suraj527/srota-turn`, Apache-2.0, `123 MiB` `Q4_K`, `1.000` barge-in vs backchannel ROC-AUC, `56.4 ms` Vulkan / `169 ms` CPU `0 MiB` VRAM) alongside WebRTC SDP signaling and room-quiet proactive announcements:

```bash
llama-voice-server \
  --stt models/cohere-transcribe-2.0-nano-q4_k.gguf --stt-no-align --stt-cpu \
  --kokoro models/kokoro-82m-f16.gguf \
  --vad models/silero-vad-v5.gguf \
  --srota-turn models/srota-turn-q4_k.gguf --srota-turn-cpu \
  --llm-url http://127.0.0.1:8080 --llm-reasoning-mode auto \
  --http-port 10208
```

- **WebRTC Realtime Session & SDP Offer/Answer:**
  - `POST /v1/realtime/sessions` returns a session token, WebSocket URL, WebRTC URL, and active `turn_engine` (`"srota-turn"`).
  - `POST /v1/realtime/webrtc` accepts either `Content-Type: application/sdp` or JSON `{"sdp": "..."}` and returns an ICE-Lite `opus/48000/2` SDP answer (`201 Created`).
- **Direct Turn Probability Endpoint:** `POST /v1/turn/analyze` accepts base64 PCM16 `user_pcm16_b64` + `agent_pcm16_b64` and returns `{eot_prob, int_prob, infer_ms}`.
- **Room-Quiet Proactive Spoken Turns (`arXiv:2608.28630`):**
  ```bash
  curl -s -X POST http://127.0.0.1:10208/v1/realtime/proactive \
    -H "Content-Type: application/json" \
    -d '{"text":"The garage door has been open for twenty minutes.","urgency":"normal","cooldown_s":60}'
  ```
  Queued alerts wait until the room is quiet on an active `/v1/realtime` session, emit `proactive.spoken`, and enforce cooldown rate-limiting (`429`) for non-urgent repeats (`"urgency":"high"` bypasses cooldown).
- **Live Voice Context Headers & Sub-100 ms `ArifiLabs/llama.cpp` Hooks:** When bridged via `--llm-url`, `llama-voice-server` automatically forwards `X-Voice-Speaker`, `X-Voice-Prosody` (live speaking rate, energy, pitch trend), and `X-Voice-Turn-Style`, runs zero-LM-head speculative KV pre-warm (`n_predict: 0` + `cache_prompt: true`, auto-falling back to `max_tokens: 1` on older servers), reads SSE chunk-0 `reasoning_auto` (`engaged`, `mode`, `trig`, `tok_idx`, `lp`, `entropy`) to trigger or suppress the spoken thinking bridge in `< 100 ms` (`--no-llm-bridge-ack` to disable), and couples `--llm-reasoning-mode auto|on|off|server` with `ArifiLabs/llama.cpp`.

---

## 8. Engine #15 `LavaSR v2` 48 kHz Generative Studio Speech Restoration

Upscale narrowband 8/16 kHz audio to crisp 48 kHz studio speech or chain `DPDFNet-8 -> LavaSR v2` (`14.6 MiB` `Q8_0`, `58.8x` RT Vulkan / `41.1x` RT CPU `0 MiB` VRAM, `FastLRMerge` Linkwitz-Riley low-band preservation):

```bash
# CLI coupled denoise + 48 kHz studio restore:
llama-voice-cli \
  --denoise models/dpdfnet8-q8_0.gguf --denoise-natural \
  --restore models/lavasr-v2-q8_0.gguf --cpu \
  --in noisy_16k.wav --out studio_48k.wav

# HTTP standalone 48 kHz upscale or coupled denoise+restore:
curl -s -X POST "http://127.0.0.1:10208/v1/audio/restore?mode=upscale" \
  -H "Content-Type: audio/wav" --data-binary @mic_16k.wav -o studio_48k.wav

curl -s -X POST "http://127.0.0.1:10208/v1/audio/denoise?mode=restore&natural=1" \
  -H "Content-Type: audio/wav" --data-binary @fan_0db.wav -o clean_48k.wav
```

---

## 9. Opt-In AMD XDNA 2 NPU Sidecar & Per-Voice Expressiveness Calibration

- **AMD XDNA 2 NPU Probing (`--npu-sidecar`):** Zero compile-time SDK dependency. Probes `VitisAIExecutionProvider` on Windows 11 and `/dev/accel/accel0` (`amdxdna`) on Linux, reports status under `GET /health` -> `"npu"`, and falls back cleanly to isolated AVX-512 CPU cores when no vendor runtime is loaded. See **[`docs/NPU-XDNA2.md`](./NPU-XDNA2.md)**.
- **Per-Voice Expressiveness Override (`<voice>.expr.json`):** Place a small JSON file next to any Reverb `.voice` file (for example `jarvis.expr.json` with `{"expressive_pos_temp": 4.85}`) to calibrate a poised voice's `[expr:expressive]` temperature without touching global expressive presets for theatrical voices.

---

## 10. Omarchy Voice Drop-In Backend (`voice-lite` Compatible)

`llama-voice-server` natively implements the full `omacom/omarchy-local-ai` `voice-lite` HTTP contract (`GET /health`, `GET /props`, `GET /v1/models`, `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`, `POST /v1/audio/vad`, `POST /v1/audio/turn`) with constant-time Bearer auth (`--api-key-file` / `VOICE_API_KEY`), `--health-check`, and `woman`/`man` + OpenAI voice preset aliases (`af_heart`, `am_michael`, etc.), using zero Python and zero `espeak-ng`:

```bash
# Run as a drop-in CPU-only (0 MiB VRAM) or Vulkan-accelerated voice backend on :8086:
llama-voice-server \
  --stt models/cohere-transcribe-2.0-nano-q4_k.gguf --stt-no-align \
  --kokoro models/kokoro-82m-f16.gguf \
  --vad models/silero-vad-v5.gguf \
  --srota-turn models/srota-turn-q4_k.gguf \
  --cpu --host 127.0.0.1 --port 8086 --wyoming-port 0 \
  --api-key-file /run/secrets/voice_api_key

# Zero-model-load container healthcheck (reads VOICE_API_KEY or --api-key-file, never leaks key in ps argv):
llama-voice-server --health-check http://127.0.0.1:8086/health --api-key-file /run/secrets/voice_api_key
```

- **`GET /props`:** Reports `models.stt`, `models.tts`, `models.vad`, `models.turn`, `sample_rate`, `stt_sample_rate`, `voice_presets` (`["woman","man"]`), `voices`, `threads`, and `load_seconds`.
- **`POST /v1/audio/vad`:** Stateful per-session `Silero VAD v5` (keyed by `X-Voice-Session`, bounded 16-session LRU, supports `?reset=1` and `?threshold=0.5`, raw 16 kHz s16le PCM -> `{"prob", "speech", "pending"}`).
- **`POST /v1/audio/turn`:** Accepts WAV or raw s16le PCM (`?sample_rate=16000&threshold=0.55`) and runs Engine #16 `Srota-Turn` (#1 open-weight on Sesame `TurnBench v2`, `0.894` AUC) when loaded, or falls back cleanly to `Silero VAD v5` trailing-silence EOT estimation.
- **Full-Duplex Desktop Dialogue (`Super+D`) & Risk-Tiered Confidence Gating (`llama-voice-dictate --dialogue`):**
  ```bash
  # Continuous hands-free desktop voice assistant (VAD -> Turn EOT -> STT -> LLM -> TTS + barge-in + PipeWire ducking):
  llama-voice-dictate --dialogue \
    --server http://127.0.0.1:8086 --api-key-file /run/secrets/voice_api_key \
    --llm-url http://127.0.0.1:8080 --voice woman

  # Risk-tiered dictation gating (reversible=0.85, destructive=0.92, screen=0.78):
  llama-voice-dictate --server http://127.0.0.1:8086 --api-key-file /run/secrets/voice_api_key \
    --risk-tier destructive --copy --type
  ```

---

## 11. Engines #18 to #21 (Diarization, Target-Speaker Isolation, Qwen3-TTS & Breeze-TTS-2 Actor Streaming)

```bash
# Engine #18: Nemotron-3-Diarization (8 overlapping speakers at 10 ms, 360x RT Vulkan / 140x RT CPU):
llama-voice-cli --diarizer models/Nemotron-3-Diarization.q8_0.gguf \
  --in meeting.wav --diarizer-preset offline --rttm --out meeting.rttm

# Engine #19: VoxLock target-speaker isolation (24 ms causal, 0 MiB VRAM, +9.3 to +10.8 dB SI-SDR):
llama-voice-cli --voxlock models/voxlock-q8_0.gguf \
  --target-wav owner_ref.wav --in noisy_overlap.wav --out isolated_owner.wav

# Engine #20: Qwen3-TTS-12Hz expressive multilingual TTS (Q5_0+CP:Q4_K, 2.20x RT Vulkan, 512 ms streaming TTFA):
llama-voice-cli --qwen3-tts models/qwen3-tts-1b7-customvoice-q5_0-cp4k.gguf \
  --voice ryan --lang en --instruct "Speak in a soft, hushed, secretive whisper." \
  --text "Keep your voice down, everyone else is still asleep." --out whisper.wav

# Engine #21: Breeze-TTS-2 Dual-CFG Voice Direction + inline (laugh)/(sigh) + 0 ms .breeze.codes ref cache:
llama-voice-cli --breeze-tts models/breeze-tts-2-q4_k.gguf \
  --breeze-dec models/qwen3-tts-decoder-12hz-f16.gguf \
  --ref-wav voices/jarvis-ref.wav --ref-text "At your service, sir." \
  --instruct "Speak in a hushed, amused whisper." --guidance-ref 2.3 --guidance-ins 1.5 \
  --text "(laugh) All house systems are completely nominal, sir." --out jarvis_acted.wav
```

- **Server HTTP & Wyoming Endpoints:**
  - `POST /v1/audio/diarize?mode=offline|streaming|low_latency&format=json|rttm|srt` (with `--diarizer`, auto-bridged onto enrolled WeSpeaker Person Cards).
  - `POST /v1/audio/isolate/enroll?speaker=owner` and `POST /v1/audio/isolate?speaker=owner` (with `--voxlock`, `0 MiB` VRAM).
  - **Multi-Person Home Wake Isolation (`--wake-voxlock auto --aux-cpu`):** Locks Wyoming ASR onto whoever spoke the wake word (pre-enrolled `--voxlock-target` for household members or automatic ephemeral wake-voice enrollment for any guest) with `0 ms` overhead on single-speaker turns and `0 MiB` GPU VRAM (`--aux-cpu` pins `Srota-Turn`, `Nemotron-3-Diarization`, `WeSpeaker`, and `VoxLock` to CPU with parallel mutexes).
  - **Hybrid Cinema Actor Router & Causal Streaming (`--breeze-actor-auto`, `--breeze-voices <csv|all>`, `--qwen3-actor-auto`):** Auto-routes utterances containing `(laugh)`/`(sigh)`/`[laugh]`/`[sigh]` or `[instruct:...]` to `Breeze-TTS-2` (auto-resolving sibling `<persona>-ref.wav` + `.breeze.codes` with Dual-CFG `2.3 / 1.5` while keeping Bosnian/Arabic/Romanian on `OmniVoice`) and streams causal 12.5 Hz BigVGAN chunks over Wyoming TTS (`512 ms` TTFA on `Qwen3-TTS-12Hz`, `810 ms` TTFA on `Breeze-TTS-2`), `/v1/realtime` WebSocket (with per-chunk barge-in cancellation), and HTTP `/v1/audio/speech` (`stream=true`, `response_format=pcm`).
  - **Live Wake & Wyoming ASR Incident Diagnostics:** `GET /v1/wake/recent?limit=32&kind=wake|asr` and `GET /v1/wake/stats` expose the last 32 wake and Wyoming ASR turns (handoff ms, `has_cmd`, EOS reason, `avg_logprob`, SNR, VoxLock wins, custom wake phrases) in `< 16 KB` RAM (`0 MiB` VRAM), mirrored in the embedded Web Voice Console (`GET /`).
