<p align="center">
  <img src="./docs/assets/arifi-llamavoice-hero.png" alt="ArifiLabs llama-voice.cpp v0.5.0 - Unified Native C++20 Voice AI Engine" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama-voice.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama-voice.cpp?color=ff7a00&label=Release" alt="Release" /></a>
  <a href="https://huggingface.co/collections/ArifiLabs/local-voice-ai-gguf-6b1a2267c1ca6f3c94fb4723"><img src="https://img.shields.io/badge/Hugging%20Face-9%20GGUF%20Repos%20%2B%20Audio%20Demos-ffb347" alt="ArifiLabs Hugging Face GGUF Collection" /></a>
  <a href="https://huggingface.co/spaces/ArifiLabs/llama-voice-showcase"><img src="https://img.shields.io/badge/Live%20Space-Audio%20Studio%20%2B%20Calculator-ff7a00" alt="ArifiLabs llama-voice-showcase Live Space" /></a>
  <img src="https://img.shields.io/badge/Engines-16%20Neural%20%2B%205%20DSP-f97316" alt="16 Neural + 5 DSP Engines" />
  <img src="https://img.shields.io/badge/Backends-Vulkan%20%2B%20CUDA%20%2B%20Metal%20%2B%20AVX--512-0ea5e9" alt="Vulkan + CUDA + Metal + AVX-512" />
  <a href="https://github.com/ArifiLabs/llama-voice.cpp/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/ArifiLabs/llama-voice.cpp/ci.yml?label=CI" alt="CI Linux + Windows Vulkan + macOS Metal" /></a>
  <img src="https://img.shields.io/badge/Tests-35%2F35%20ctest%20%C2%B7%200%20Warnings-22c55e" alt="35/35 ctest · 0 Warnings" />
</p>

---

## The 10-Second Version

Running a private local voice assistant (Home Assistant, Open-WebUI, or a local voice chat app) usually means babysitting **4 to 6 separate Python, PyTorch, ONNX Runtime, Node.js, and `ffmpeg` daemons** eating **`4 to 8+ GiB` of RAM and VRAM**, or paying per-minute cloud voice APIs.

**`llama-voice.cpp` replaces the entire local voice stack with ONE native C++20 binary (`~3.5 MB` server / `~2.5 MB` CLI, stripped)**: **zero Python, zero PyTorch, zero ONNX Runtime, zero Node.js, and zero `ffmpeg`** in the hot path, powered by the same `ggml-vulkan` / `ggml-cuda` / `ggml-metal` and AVX-512/AVX2/NEON foundation as sister project [`ArifiLabs/llama.cpp`](https://github.com/ArifiLabs/llama.cpp).

<p align="center">
  <img src="./docs/assets/v050/01-voice-pipeline-flow.svg" alt="llama-voice.cpp End-to-End Local Voice Pipeline" width="100%" />
</p>

- **16 Native Neural Audio Engines + 5 Zero-VRAM Acoustic DSP Engines** in one single-PID daemon: **Cohere Transcribe 2.0 & 2.0 Nano** (`56.4x` RT Vulkan / `38.9x` RT CPU, `14` langs, `10 ms` timestamps, streaming partial deltas), **Kokoro-82M** (`54` voices, `9` langs, `160 ms` lazy load), **Reverb-TTS** (multi-mood `[mood:...]` personas + per-voice `<voice>.expr.json` calibration + nonverbal cue splicing + 1-click zero-Python voice cloning), **Kale-TTS Nano** (`118.5x` RT CPU), **Ceva-IP DPDFNet Natural Mode v3** (`DNSMOS 3.17 OVRL` at 5 dB / `3.41` at 10 dB, `0 MiB` VRAM), **LavaSR v2 48 kHz Generative Studio Restorer** (`14.6 MiB Q8_0`, `58.8x` RT Vulkan / `41.1x` RT CPU, `FastLRMerge`), **Srota-Turn Causal Stereo Full-Duplex Turn-Taking** (`123 MiB Q4_K`, `1.000` barge-in vs backchannel ROC-AUC, `129x` RT Vulkan / `43x` RT CPU), **Silero VAD v5/v6.3** (`1,819x` RT), **Style-Aware Full-Duplex `TurnController`** (`patient` / `balanced` / `assertive` barge-in + FIFO zero-clip replay), **openWakeWord 3-Stage Wake Shield** (`92.2%` hard recall, `0/81` TV false wakes), **WeSpeaker ResNet34-LM** (`37.3x` RT diarization to `.SRT`/`.VTT`/`.JSON`), **Moonshine**, **Whisper**, **Sidechat**, **LFM3-Omni**, and 5 zero-VRAM DSP stages (AEC-RES, GSC Beamformer, WPE Dereverb, MMSE-LSA, AGC).
- **Pure C++20 Push-to-Talk Dictation (`llama-voice-dictate`), WebRTC Signaling & Smarter LLM Bridges:** Global hotkey desktop dictation (`268 to 295 ms`), ICE-Lite `opus/48000` WebRTC SDP signaling (`/v1/realtime/webrtc`), speculative LLM KV pre-warm, sub-600 ms Sophon-style thinking bridges, `--llm-reasoning-mode auto`, live `X-Voice-Prosody` headers, room-quiet `/v1/realtime/proactive` turns, and opt-in dynamic AMD XDNA 2 NPU probing (`--npu-sidecar`, zero SDK dependency).
- **Human Spoken-Prose & Zero-VRAM Custom Pronunciations:** Reads years (`1865`, `1990s`), homographs (`read`/`live`/`lead`), formulas (`CO2`), and modern tech compounds (`prefill`, `dequantize`) cleanly, plus live-reloading `--pronunciations-file` + `/v1/pronunciations` overrides at `0` LLM context tokens and `0 MiB` VRAM.
- **Zero-Contention Pairing with Local LLMs:** Supports per-engine CPU pinning (`--stt-cpu`, `--speaker-id-cpu`, `--tts-cpu`), Linux `--cpu-affinity 4-7`, non-blocking `--wake-prewarm-url http://127.0.0.1:8080` (wakes sleeping `llama.cpp` experts behind your voice with zero KV touch when awake), and auto-shrinking shared GPU scratch (reclaiming up to `752 MiB` after long synthesis spikes).
- **Drop-In Integrations & 5-Tab Web Voice Console (`GET /`):** Ready out of the box for **Home Assistant Wyoming**, **Open-WebUI**, and **OpenAI HTTP + `/v1/realtime` WebSocket**. See **[`docs/INTEGRATIONS.md`](./docs/INTEGRATIONS.md)** and **[`docs/RECIPES.md`](./docs/RECIPES.md)**.

---

## Visual Walkthrough: How It Works

### 1. Human Spoken-Prose & Custom Pronunciations (`0` LLM Tokens, `0` VRAM)
<p align="center">
  <img src="./docs/assets/v050/02-spoken-prose-before-after.svg" alt="Spoken-Prose Normalization and Custom Pronunciations Before and After" width="100%" />
</p>

### 2. Multi-Speaker Meeting Diarization & Subtitles in `0.3 s` (`37.3x` Real-Time)
<p align="center">
  <img src="./docs/assets/v050/04-meeting-diarization-flow.svg" alt="Cohere Transcribe 2.0 plus WeSpeaker Multi-Speaker Diarization Flow" width="100%" />
</p>

---

## Dedicated Hugging Face GGUF Models (MIT & Apache-2.0)

Browse the full **[ArifiLabs: Local Voice AI (GGUF) Collection](https://huggingface.co/collections/ArifiLabs/local-voice-ai-gguf-6b1a2267c1ca6f3c94fb4723)** (every standalone repo includes visual benchmark cards, SHA-256 checksums, and playable audio demos where applicable):

| Model | Standalone Hugging Face Repo | Task | License | Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **Cohere Transcribe 2.0 Nano** | **[ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF](https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF)** | Fast Edge STT | Apache-2.0 | `273 MiB Q4_K` (`38.9x` RT CPU), `315 MiB Q5_0` (`56.4x` RT Vulkan), `3.4%` WER over `-6 dB` fan |
| **Cohere Transcribe 2.0 (2B)** | **[ArifiLabs/Cohere-Transcribe-2.0-GGUF](https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-GGUF)** | Max-Accuracy STT | Apache-2.0 | `1.43 GiB Q5_0`, `6.5%` WER, `3.4%` custom name error, `14` langs, `10 ms` alignment |
| **Kokoro-82M** | **[ArifiLabs/Kokoro-82M-GGUF](https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF)** | Multilingual TTS | Apache-2.0 | `F16` + `162 MiB Q8_0`, `54` voices (`9` langs), `13.5x` RT, **live audio demos** |
| **Ceva-IP DPDFNet** | **[ArifiLabs/DPDFNet-GGUF](https://huggingface.co/ArifiLabs/DPDFNet-GGUF)** | Speech Denoiser | Apache-2.0 | First on HF: 5 `Q8_0` 16/48 kHz models, Natural Mode v3 (`DNSMOS 3.17`), `0` VRAM, **before/after demos** |
| **WeSpeaker ResNet34-LM** | **[ArifiLabs/WeSpeaker-ResNet34-LM-GGUF](https://huggingface.co/ArifiLabs/WeSpeaker-ResNet34-LM-GGUF)** | Speaker ID & Diarize | Apache-2.0 | `12.7 MiB F16`, voice enrollment & `37.3x` RT diarization |
| **openWakeWord** | **[ArifiLabs/openWakeWord-GGUF](https://huggingface.co/ArifiLabs/openWakeWord-GGUF)** | 24/7 Wake Word | Apache-2.0 | First on HF: `4.71 MiB` 5-wake bundle (`0` VRAM, `92.2%` hard recall, `0/81` false wakes) |
| **Silero VAD v5** | **[ArifiLabs/Silero-VAD-v5-GGUF](https://huggingface.co/ArifiLabs/Silero-VAD-v5-GGUF)** | Voice Activity | MIT | `1.18 MiB`, `0` VRAM, `1,819x` RT, Smart-EOS & style-aware barge-in |
| **Whisper Tiny** | **[ArifiLabs/Whisper-Tiny-GGUF](https://huggingface.co/ArifiLabs/Whisper-Tiny-GGUF)** | 99-Lang Fallback | MIT | `36.9 MiB Q5_0` for tiny 2 to 4 GB RAM machines |
| **Unified Bundle Pack** | **[ArifiLabs/llama-voice-gguf](https://huggingface.co/ArifiLabs/llama-voice-gguf)** | 1-Command Pack | MIT / Apache-2.0 | Powers `llama-voice-cli --download smart-home-pack` |

---

## Honest Memory Footprint (Measured via Linux `fdinfo`)

We always report **TRUE Total Memory = Host CPU RSS + GPU VRAM + GPU GTT** separately from optional external LLMs, never hiding GPU model weights behind CPU-only `VmRSS`:

<p align="center">
  <img src="./docs/assets/v050/03-single-binary-footprint.svg" alt="Honest Single-Binary Memory Footprint vs Python Stack" width="100%" />
</p>

| Hardware Tier / Deployment Mode | TRUE Total Memory (Voice Engine Only) | Breakdown (`CPU RSS` + `GPU VRAM/GTT`) | 24/7 Wake CPU | What Fits Next to It |
| :--- | :---: | :--- | :---: | :--- |
| **Tier 1: Lean CPU-Only** (any 8 GB laptop / mini-PC) | **`~0.40 GiB`** | `396 to 420 MiB` CPU + **`0 MiB` GPU** | `~3 to 5%` of 1 core | `3 to 5 GiB` local 4B to 8B LLM |
| **Tier 2: Studio iGPU** (16 GB Ryzen mini-PC / Mac Mini) | **`~0.78 GiB`** (`~0.20 GiB` asleep) | `~210 MiB` CPU + `~570 MiB` GPU (`0 MiB` w/ `--idle-sleep-s 300`) | `~3 to 5%` of 1 core | `6 to 9 GiB` local 8B to 14B LLM |
| **Tier 3: 8-Engine Always-Hot Hub** (48 GB SER7 Radeon 780M) | **`1.18 GiB`** (post-E2E live) | `200 MiB` CPU + `1,005 MiB` GPU (`758 MiB` VRAM + `248 MiB` GTT; `320 MiB` auto-shrink scratch ceiling reclaims `>320 MiB` spikes) | `~3 to 5%` of 1 core | External LLM accounted separately (`~20.9 GiB` single-engine 35B on `:8080`) |

---

## Verified SER7 Speedups (`ArifiLabs llama.cpp v1.2.5-dev` Backend)

Every number below is measured on the exact same consumer iGPU mini-PC (**Beelink SER7**: AMD Ryzen 7 7840HS 8C/16T AVX-512 + AMD Radeon 780M RDNA3 iGPU, Mesa RADV `wave64`, Linux x64, `0` AMDGPU resets):

| Engine / Workload | Hardware Target | Measured SER7 Speed / Latency | Quality / Parity |
| :--- | :--- | :--- | :--- |
| **Cohere Transcribe 2.0 Nano (`Q5_0`, `beam=3`)** | Vulkan0 (`v1.2.5-dev`) | **`137.3 ms`** for `7.75 s` audio (**`56.4x` RT**), **`58.3 ms`** for `2.32 s` command | `7.1%` WER, `3.4%` over `-6 dB` fan |
| **Cohere Transcribe 2.0 Nano (`Q4_K`, `beam=3`)** | Pure CPU AVX-512 (`0` VRAM) | **`199.4 ms`** for `7.75 s` audio (**`38.9x` RT**) | `7.0%` WER (`14` langs, `10 ms` align) |
| **Kokoro-82M (`F16`, 54 voices)** | Vulkan0 (`v1.2.5-dev`) | **`259.3 ms`** total (**`13.5x` RT**), `160 ms` lazy load | `0.00%` EN/FR/ES WER |
| **Reverb-TTS (`Q8_0`, 12 steps, studio cloning)** | Vulkan0 (`v1.2.5-dev`) | **`390.8 to 456.4 ms`** (**`5.6 to 5.9x` RT**), **`625 ms`** live Wyoming TTFA (`48/48` `RMS_NORM_MUL_ROPE` fused) | Studio mastered, multi-mood & cues |
| **Cohere + WeSpeaker Meeting Diarization** | Vulkan0 | **`299.7 ms`** for `11.16 s` 2-speaker clip (**`37.3x` RT**) | `3/3` exact turns (`.SRT`/`.VTT`/`.JSON`) |
| **DPDFNet-8 Natural Mode v3 (`16 kHz` / `48 kHz`)** | Pure CPU AVX-512 (`0` VRAM) | **`35.8x` RT** (`16 kHz`) / **`19x to 35x` RT** (`48 kHz`) | `DNSMOS 1.19 -> 3.17` (`3.41` @ 10 dB), `Bark-LSD 11.78`, flat `+/-0.3 dB` tilt |
| **Silero VAD v5 & openWakeWord 3-Stage Shield** | Pure CPU SIMD (`0` VRAM) | **`1,819x` RT** VAD · **`137x` active / `553x` silence** wake | **`92.2%`** (`107/116`) hard recall, **`0/81`** false wakes |
| **Kale-TTS Nano (`22.6 MiB`)** | Pure CPU SIMD (`0` VRAM) | **`31.9 to 34.7 ms`** (**`118.5x` RT**) | `0.00%` WER, `10` US/UK voices |
| **Engine #15 `LavaSR v2` 48 kHz Restorer (`14.6 MiB Q8_0`)** | Vulkan0 / CPU AVX-512 | **`51.0 ms` (`58.8x` RT)** Vulkan · **`73.0 ms` (`41.1x` RT, `0` VRAM)** CPU | `corr=0.9998`, `0 dB` fan Bark-LSD `14.09 -> 9.95` |
| **Engine #16 `Srota-Turn` Stereo Duplex (`123 MiB Q4_K`)** | Vulkan0 / CPU AVX-512 | **`56.4 ms` (`129x` RT)** Vulkan · **`169.2 ms` (`43x` RT, `0` VRAM)** CPU | `1.000` barge-in vs backchannel AUC, `4/4` pauses held |
| **Native Verification Suite** | Linux + Windows + macOS | **`35/35` `ctest` PASS** (`0` warnings) | Native + portable `-march=x86-64-v3` |

---

## Copy-Paste Launch Recipes

For full hardware recipes see **[`docs/RECIPES.md`](./docs/RECIPES.md)**, and for **Open-WebUI**, **Home Assistant Wyoming**, **OpenAI Realtime**, and **`llama.cpp` co-execution** see **[`docs/INTEGRATIONS.md`](./docs/INTEGRATIONS.md)**!

### 0. Zero-Python 2-Command Quickstart (Download Pack + Built-In `--profile`)
```bash
# 1. Pull non-redundant MIT/Apache-2.0 GGUFs directly from Hugging Face (SHA-256 verified, zero Python!)
./build/llama-voice-cli --download smart-home-pack --models-dir models
#    (CPU-only / no-GPU box? Use: --download smart-home-cpu-pack)
#    (Offline dictation / meetings? Use: --download dictation-pack or dictation-lite-pack)

# 2. Launch with one built-in profile (auto-detects CPU threads + tuned defaults; any flag can still be overridden)
./build/llama-voice-server --profile smart-home --models-dir models
#    Other built-in profiles: --profile smart-home-cpu | dictation | voice-chat | studio-denoise

# 3. Open http://127.0.0.1:10208/ in your browser, or run via Docker Compose:
LLAMA_VOICE_PROFILE=smart-home docker compose up -d
```

### 0b. Custom Explicit Flags (Starter Pack + Manual Overrides)
```bash
./build/llama-voice-cli --download starter-pack --models-dir models
./build/llama-voice-server \
  --kokoro models/kokoro-82m-f16.gguf --lazy-kokoro \
  --stt models/whisper-tiny-q5_0.gguf \
  --vad models/silero-vad-v5.gguf \
  --audio-filter-model models/dpdfnet2-q8_0.gguf --audio-filter-adaptive \
  --speaker-id models/wespeaker-resnet34-f16.gguf --speaker-dir ./speakers \
  --wake models/openwakeword.gguf --wake-denoise --wake-verify --wake-verify-strong \
  --aec-res \
  --http-port 10208 --wyoming-port 10207 --idle-sleep-s 300
```

### 1. Always-On Smart-Home Hub (Multi-Port Wyoming + Dynamic Hotword Beam + Adaptive Denoise + Follow-Up)
```bash
# Single ~3.5 MB PID serving 5 ports with live-reloaded domain hotwords (0 hardcoded words in engine!)
./build/llama-voice-server \
  --reverb models/reverb-tts-q8_0.gguf --dac models/higgs-dac-decoder-f16.gguf \
  --clone-encoder models/higgs-codec-encoder-f16.gguf --voices-dir ./voices \
  --kale models/kale-nano.gguf --kokoro models/kokoro-82m-f16.gguf --lazy-kokoro \
  --stt /path/to/moonshine-q5_0.gguf --stt-beam-size 3 --stt-hotwords-file ./hotwords.txt \
  --vad models/silero-vad-v5.gguf \
  --audio-filter-model models/dpdfnet8-q8_0.gguf --audio-filter-adaptive \
  --speaker-id models/wespeaker-resnet34-f16.gguf --speaker-dir ./speakers \
  --chatter-gate-model models/sidechat.gguf \
  --wake models/openwakeword.gguf --wake-denoise --wake-vad-spotter --wake-verify --wake-verify-strong \
  --wake-followup-s 7.0 --wake-preroll-ms 600 --aec-res --beamform \
  --wyoming-bind kale=127.0.0.1:10206 --wyoming-bind reverb=127.0.0.1:10207 \
  --wyoming-bind stt=127.0.0.1:10301  --wyoming-bind wake=127.0.0.1:10400 \
  --http-port 10208 --idle-sleep-s 300
```

### 2. Zero-Python Local Quantization, 48 kHz Denoise, AEC, Beamforming & Dereverb (CLI & HTTP)
```bash
# Quantize any supported GGUF natively without Python (q8_0, q6_k, q5_0, q5_k, q4_k, q4_0, f16)
./build/llama-voice-cli --quantize models/reverb-tts-f16.gguf models/reverb-tts-q5_0.gguf q5_0

# Moonshine Tree-KV Beam + Dynamic Hotwords via CLI or HTTP
./build/llama-voice-cli --stt models/moonshine-q5_0.gguf --stt-beam-size 3 --stt-hotwords "ecobee,chandelier,Dyson" --in mic.wav
curl -s http://127.0.0.1:10208/v1/audio/transcriptions -F "file=@mic.wav" -F "hotwords=ecobee,chandelier,Dyson"

# Denoise 48 kHz studio audio with Natural Mode v3 at 0 MiB GPU VRAM (19x RT CPU)
./build/llama-voice-cli --download dpdfnet8-48khz-hr --models-dir models
./build/llama-voice-cli --denoise models/dpdfnet8-48khz-hr-q8_0.gguf --denoise-natural --in noisy_48k.wav --out clean_48k.flac

# Zero-VRAM Acoustic DSP HTTP endpoints (AEC, Multi-Mic Beamformer, Online WPE Dereverb, MMSE-LSA)
curl -s "http://127.0.0.1:10208/v1/audio/beamform?angle=0&spacing_mm=50" -H "Content-Type: audio/wav" --data-binary @array4ch.wav -o clean.wav
curl -s "http://127.0.0.1:10208/v1/audio/dereverb?rt60=0.7"             -H "Content-Type: audio/wav" --data-binary @echo_room.wav -o dry.wav
```

### 3. Instant CPU TTS (`Kale-Nano` 118.5x RT), Multilingual `Kokoro-82M` (54 Voices), `Whisper` & Full-Duplex LLM Bridge
```bash
# Instant CPU TTS (32 ms, 0 MB GPU VRAM)
./build/llama-voice-cli --kale models/kale-nano.gguf --voice jack --text "All systems are online." --out reply.wav

# Multilingual Kokoro-82M (54 voices, EN/FR/ES/IT/PT-BR pure C++20 G2P)
./build/llama-voice-cli --kokoro models/kokoro-82m-f16.gguf --voice af_heart --text "Hello from Kokoro." --out reply.flac

# Long-form Whisper (>30s VAD-chunked, WAV/FLAC/MP3/Opus input) + Speaker Diarization
./build/llama-voice-cli --whisper models/whisper-tiny-q5_0.gguf --speaker-id models/wespeaker-resnet34-f16.gguf --diarize --srt --in meeting.flac

# Full-duplex Voice-to-Voice assistant bridging /v1/realtime directly to local llama.cpp (--llm-url)
./build/llama-voice-server \
  --kokoro models/kokoro-82m-f16.gguf --stt models/whisper-tiny-q5_0.gguf --vad models/silero-vad-v5.gguf \
  --speaker-id models/wespeaker-resnet34-f16.gguf --llm-url http://127.0.0.1:8080/v1 --llm-model default --http-port 8090
```

---

## Building & Installing (Linux Vulkan/CUDA, Windows Vulkan/Scoop, macOS Metal/Homebrew, Docker & Home Assistant)

```bash
git clone https://github.com/ArifiLabs/llama-voice.cpp.git
cd llama-voice.cpp

# Linux / Windows (Vulkan GPU - AMD, Intel & NVIDIA):
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_VOICE_VULKAN=ON
# NVIDIA CUDA (optional native cuBLAS/CUDA build):
# cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_VOICE_CUDA=ON -DLLAMA_VOICE_VULKAN=OFF
# macOS Apple Silicon (Metal GPU - enabled automatically on Apple):
# cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_VOICE_METAL=ON

cmake --build build -j$(nproc)

# Run all 35 native parity, DSP, AEC, AGC, Beamformer, Dereverb, MMSE-LSA, Quantize, EOS, TurnController, Srota-Turn, LavaSR Restorer, NPU Probe, Codec, TTS, STT, VAD, SpeakerID, Wake, Server & WS suites
ctest --test-dir build --output-on-failure
```

- **Prebuilt Portable Tarball (`tools/package-release.sh`):** Builds a self-contained `-march=x86-64-v3` Linux Vulkan + CPU bundle with `$ORIGIN` RPATH and SHA-256 checksums; prebuilt Linux, Windows Vulkan, and macOS Apple Silicon archives ship on the [Releases page](https://github.com/ArifiLabs/llama-voice.cpp/releases).
- **Pre-Converted Open-License GGUFs:** Browse the **[ArifiLabs Local Voice AI (GGUF) Collection](https://huggingface.co/collections/ArifiLabs/local-voice-ai-gguf-6b1a2267c1ca6f3c94fb4723)** or pull the turnkey bundle via `llama-voice-cli --download smart-home-pack`.
- **Drop-In Integrations:** **[`docs/INTEGRATIONS.md`](./docs/INTEGRATIONS.md)** (Open-WebUI, Home Assistant Wyoming, OpenAI Realtime / Pipecat, `llama.cpp` co-execution) · **[`docs/RECIPES.md`](./docs/RECIPES.md)** · [`Dockerfile`](./Dockerfile) · **Home Assistant Add-on** ([`addon/`](./addon/DOCS.md)) · **Homebrew** · **Scoop**.

---

## Engineering Docs & Verified Receipts

- **[`v0.6.0-dev` Canonical Benchmark & Quality Facts (`docs/facts/v0.6.0.json`)](./docs/facts/v0.6.0.json)** · **[`v0.5.0` Published Facts (`docs/facts/v0.5.0.json`)](./docs/facts/v0.5.0.json)** · **[AMD XDNA 2 NPU Sidecar Guide (`docs/NPU-XDNA2.md`)](./docs/NPU-XDNA2.md)** · **[`MINE` Entropy Study (`docs/MINE-ENTROPY-STUDY.md`)](./docs/MINE-ENTROPY-STUDY.md)** · **[Product Hub & Live A/B Lab (`arifilabs.com/llama-voice-cpp`)](https://arifilabs.com/llama-voice-cpp/)** · **[Release Story](https://arifilabs.com/news/llamavoice-v0-5-0/)**
- *Historical receipts (`v0.1.0` to `v0.4.3`):*

- **[R-031 `v0.4.3-rc16`: Tree-KV Beam Search, Refund-on-Abort Dynamic Hotwords (`-28.6%` WER) & Silero-VAD Wake Crop (`97/116`, `0/81` FA)](./docs/receipts/2026-12-08-v0.4.3-rc16-tree-beam-hotwords-vad-crop-report.md)**
- **[R-030 `v0.4.3-rc15`: `-88.6%` Anon RAM & Shared GPU Scratch, `DPDFNet8 OPT4` (`35.3x RT`), `openWakeWord` Silence Cache, `--audio-filter-adaptive` & FIR-Halo Streaming `HiggsDAC`](./docs/receipts/2026-12-07-v0.4.3-rc15-footprint-dpdf8-opt4-silence-wake-tts-report.md)**
- **[R-029 `v0.4.3-rc14`: `AVX-512 BF16` `openWakeWord`, `DPDFNet8 OPT3`, `--lazy-kokoro` & Keyword-Protected LLR](./docs/receipts/2026-12-07-v0.4.3-rc14-bf16-wake-lazy-ram-kwllr-report.md)**
- **[R-028 `v0.4.3-rc13`: `Silero VAD` `8.18x` (`1,819x RT`), `DPDFNet8 OPT2`, Pure-Physics `MMSE-LSA` & Cached GPU LLR](./docs/receipts/2026-12-07-v0.4.3-rc13-simd-mmse-llr-wake-report.md)**
- **[R-027 `v0.4.3-rc12`: Wyoming Adaptive Semantic Smart-EOS (`-351 ms`), Moonshine Warmup & Online WPE Dereverb](./docs/receipts/2026-12-07-v0.4.3-rc12-smart-eos-warmup-dereverb-wake-report.md)**
- **[R-025 `v0.4.3-rc10`: Stage-1B Custom Wake Phrases, `AEC-RES` (`40 dB`) & Multi-Mic GSC Beamformer (`24.8 dB`)](./docs/receipts/2026-12-07-v0.4.3-rc10-vad-spotter-aec-res-beamformer-report.md)**
- **[R-016 `v0.4.3-rc1`: Always-On `DPDFNet` Wake, Software `AEC`, Portable `Pack16` SIMD & Native `--quantize`](./docs/receipts/2026-12-07-v0.4.3-rc1-wake-aec-quant-report.md)**
- **[R-015 `v0.4.2`: Native `Ceva-IP/DPDFNet` 8/16/48 kHz HR & Coupled Streaming Report](./docs/receipts/2026-12-07-v0.4.2-dpdfnet-benchmark-report.md)**
- **[R-012 `v0.4.0` Report](./docs/receipts/2026-12-06-v0.4.0-benchmark-report.md)** · **[R-011 `v0.3.0` Report](./docs/receipts/2026-12-06-v0.3.0-benchmark-report.md)** · **[R-008..R-010 `v0.2.0` Report](./docs/receipts/2026-12-06-v0.2.0-benchmark-report.md)** · **[R-007 `v0.1.0` Baseline A/B Report](./docs/receipts/2026-12-05-ab-benchmark-report.md)**
- **[Turnkey Hardware-Agnostic Recipes & Profiles (`docs/RECIPES.md`)](./docs/RECIPES.md)** · **[Architecture Blueprint](./ARCHITECTURE.md)** · **[Tooling & Benchmarking Methodology](./docs/TOOLING-AND-METHODOLOGY.md)**

---

## License & Credits

MIT License (see [`LICENSE`](./LICENSE)). Built on top of [`ggml`](https://github.com/ggml-org/ggml) and ArifiLabs' portable `ggml-vulkan` RDNA3 optimizations from [`ArifiLabs/llama.cpp`](https://github.com/ArifiLabs/llama.cpp).
