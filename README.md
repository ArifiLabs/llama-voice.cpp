# llama-voice.cpp (v0.7.1)

**One C++20 binary with 6 swappable voice pipeline stages (25 neural models + 5 CPU DSP filters). Swap any stage independently without rewriting your pipeline, from an 8 GB CPU laptop up to a 32 GB studio home server.**

- **Interactive Website & Live 48 kHz Audio Library:** https://arifilabs.com/llama-voice-cpp/
- **Interactive Hugging Face Space (Full Web Showcase):** https://huggingface.co/spaces/ArifiLabs/llama-voice-showcase
- **Hugging Face GGUF Collections (26 repos, 70 verified GGUFs):** https://huggingface.co/collections/ArifiLabs

![llama-voice.cpp 6-Stage Architecture](docs/assets/v070/01-v070-architecture-overview.png)

---

## Why One Unified Binary?

Typical local voice stacks glue together 4 to 6 separate Python/PyTorch/ONNX services (4 to 8 GiB RAM overhead, fragile venvs, competing GPU memory). `llama-voice.cpp` compiles **all 25 neural models + 5 CPU acoustic DSPs** into one C++20 binary (`ggml-vulkan`, CUDA, Apple Metal, AVX-512 / AVX2 / NEON) with **zero Python in the hot path** and automatic GPU idle sleep (`0 MiB` VRAM asleep).

## What's New in v0.7.1

- **NEW | EdgeIn-Omni-2B Full-Duplex** (`6.4 -> 1.63 GiB · 71 ms reply start`): Talk, pause, and interrupt live in one local model.
- **NEW | Inworld SAVA Turn Detector** (`-770 ms faster turn · 28 MiB CPU`): Detects finished speech by tone, not silence timers.
- **NEW | Host Speaker Echo Cancel** (`-30.2 dB speaker echo · 0 MiB GPU`): Cancels desktop YouTube and music out of your mic.
- **FASTER | Stateful Streaming Voice Decoder** (`3.6x faster GPU · 6.3x CPU`): Reuses audio cache between chunks instead of redoing work.
- **FIXED | Per-Frame Adaptive Mic Cleaning** (`60.8% -> 25.5% misheard`): Cleans noisy frames while leaving quiet speech untouched.
- **FASTER | AVX-512 VNNI / AVX2 / NEON SAVA SIMD Kernels** (`29.3x RT 1-core · 11.4x vs PyTorch`): Single-core 29.3x real-time streaming VAD + 4-horizon EOT on CPU.
- **NEW | MIT AP-BWE 48 kHz Amplitude + Phase Restorer** (`26-34x RT Vulkan · 33.8 MiB`): Zero-hiss deterministic 8k/16k/24k -> 48 kHz bandwidth extension.
- **NEW | Real-Time Speaker-Attributed Streaming Transcription** (`100% speaker match · 0.77x CPU`): Live 8-speaker WebSocket timeline aligning Cohere AlignAtt with Nemotron.
- **NEW | Adaptive VoicePrint + Auto-Guest Discovery & Speaker Memory** (`0.00% EER · auto guest_NNN`): Learns multi-room acoustics safely and remembers enrolled speakers.
- **FIXED | Neural-First SAVA Turn Gate + UTF-8 Multilingual Support** (`224 ms close · AR/FR/EN/ZH`): Confident neural EOT closes cleanly without English word-list vetoes.
- **FIXED | WPE Dereverb Stability, Custom 616 KiB KWS & Nutrition Units** (`0 NaN · 616 KiB custom wake`): Zero 8 s WPE NaN blowups, --wake-extra heads, and natural g/ml/kcal.

## 6 Swappable Pipeline Stages

Swap any engine inside any stage without rewriting your server, Home Assistant Wyoming bridge, OpenAI client, or MCP agent:

| Stage | Technical Role | Included Engines |
| :--- | :--- | :--- |
| **Stage 1: Clean Mic** | Denoise + Isolate + 5 DSPs | Ceva-IP DPDFNet (5 models), VoxLock TSE, 5 Built-In Acoustic DSPs |
| **Stage 2: Wake & Turn** | VAD + EOT + Wake + Gate | Inworld SAVA, openWakeWord + Custom 616 KiB KWS, Silero VAD v5, Pipecat Sidechat, Srota-Turn (Optional Legacy) |
| **Stage 3: Speech to Text** | Swappable STT / ASR | Cohere Transcribe 2.0 Nano, Cohere Transcribe 2.0 Full (2B), Whisper Large-v3-Turbo (Lazy), Moonshine Streaming Medium, Whisper Tiny |
| **Stage 4: Who Spoke** | Voiceprint + Diarization | WeSpeaker ResNet34-LM, NVIDIA Nemotron-3-Diarization |
| **Stage 5: Speak & Clone** | Swappable TTS + Normalizer | k2-fsa OmniVoice, Kokoro-82M, Qwen3-TTS-12Hz 1.7B, Breeze-TTS-2, Kale-TTS-1-Nano, Reverb-TTS + Higgs Audio V2 Codec |
| **Stage 6: 48 kHz Polish** | Studio Upscale & Restore | AP-BWE (8k/16k/24k -> 48 kHz), LavaSR v2 48 kHz, Overtone Base 48 kHz |
| **Direct Full-Duplex** | 1-Model Listen + Think + Speak | EdgeIn-Omni-2B |

## Quick Start (2 Commands, Zero Python)

```bash
# 1. Pull a verified SHA-256 pack (tier1-cpu, tier2-allrounder, or tier3-studio)
llama-voice-cli --download tier2-allrounder --models-dir models

# 2. Launch unified OpenAI HTTP (:10206), Wyoming (:10207/:10301/:10400), MCP (/mcp), and Web Console
llama-voice-server --profile smart-home --models-dir models --sava models/sava-q8_0.gguf --idle-sleep-s 300
```

## Real Machine Memory Tiers

Always plan for your **OS + optional Docker/VM + Local LLM + llama-voice.cpp** together:

| Tier | Disk Pack | Live Voice Memory |
| :--- | :--- | :--- |
| **Tier 1: Lightweight CPU (8 GB Laptop / Mini-PC)** | `198 MiB` | `396 MiB` CPU + `0 MiB` GPU (`0 MiB` GPU asleep) |
| **Tier 2: Smart Home + Daily Voice (16 GB Machine)** | `834 MiB` | `456 MiB` CPU + `495 MiB` GPU (`0 MiB` GPU asleep) |
| **Tier 3: 48 kHz Studio, Diarization & Full-Duplex (32 GB+ Machine)** | `986 MiB` | `620 MiB` CPU + `1680 MiB` GPU (`0 MiB` GPU asleep) |

## Built-In Web Console (Served Directly From the Binary)

Open `http://127.0.0.1:10206/` for Voice ID Training, TTS Studio, Denoise & Echo Lab, Live 8-Speaker Diarization, and Full-Duplex Talk with zero extra frontend setup:

![Built-In Web Console: Live Diarize & Duplex Talk](tools/site_templates/assets/real_ui_diar.png)

## Hugging Face Model Collections (26 Repos)

Every quantized GGUF carries a measured `F16` parity receipt (`corr`, `WER`, or `DNSMOS`), keeps vocoders/codecs/acoustic heads `>= Q8_0`, keeps tiny KV caches lossless (`F16`/`F32`), and ships alongside its `F16` or `Q8_0` reference:

| # | Collection | Scope | Size |
| :--- | :--- | :--- | :--- |
| **1** | **Voice: Clean Mic & Turn-Taking** | Stages 1-2: Per-frame denoisers, target-speaker isolation, neural VAD/EOT, wake word, and ambient chatter gate (all 0 MiB GPU). | 7 items |
| **2** | **Voice: Speech-to-Text (STT)** | Stage 3: Fast multilingual offline transcription (Cohere Transcribe 2.0 Nano & Full, Whisper Large-v3-Turbo & Tiny, Moonshine). | 5 items |
| **3** | **Voice: Speaker ID & Diarization** | Stage 4: Far-field owner VoicePrint verification and 8-speaker overlapping meeting diarization. | 2 items |
| **4** | **Voice: Text-to-Speech & Cloning** | Stage 5: Swappable TTS and voice-cloning engines sharing one pronunciation/unit normalizer (600+ langs, acting, fast CPU/GPU). | 7 items |
| **5** | **Voice: 48 kHz Studio Restoration** | Stage 6: Deterministic and generative 48 kHz speech upscaling and studio bandwidth restoration. | 3 items |
| **6** | **Voice: Full-Duplex & Starter Packs** | Direct full-duplex listen-think-speak model, 1-command GGUF pack hub, and live interactive showcase. | 3 items |

## Build From Source (Linux, Windows, macOS)

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure -j1
```

Verified across **47 automated test suites** (native + portable `-march=x86-64-v3`, `0` warnings, `0` `%zmm` in portable builds).

## Documentation & Engineering Receipts

- [Engineering Ledger (As-Is State, Incidents, Tested & Ruled Out Log & Radar)](docs/ENGINEERING-LEDGER.md)
- [Changelog](CHANGELOG.md)
- [Integrations Guide](docs/INTEGRATIONS.md)
- [Voice Production Playbook](docs/VOICE-PRODUCTION-PLAYBOOK.md)
- [Single Source of Truth (`docs/facts/latest.json`)](docs/facts/latest.json)
