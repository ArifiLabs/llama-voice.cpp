# llama-voice.cpp (v0.7.3)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-f07d22.svg)](./LICENSE)

**Local voice AI, in one C++20 binary.** Sister project to [`ArifiLabs/llama.cpp`](https://github.com/ArifiLabs/llama.cpp): transcribe speech, clone voices, clean noisy mics, separate 8-speaker meetings, and run interruptible two-way voice calls offline on Linux, Windows, and macOS with zero Python.

- **Product Site & Live 48 kHz Audio Library:** https://arifilabs.com/llama-voice-cpp/
- **AI Agent Docs (Machine-Readable):** [`llms.txt`](https://arifilabs.com/llama-voice-cpp/llms.txt) · [`capabilities.json`](https://arifilabs.com/llama-voice-cpp/capabilities.json)
- **Hugging Face GGUF Collections (26 repos, 70 verified GGUFs):** https://huggingface.co/collections/ArifiLabs
- **Interactive Hugging Face Showcase Space:** https://huggingface.co/spaces/ArifiLabs/llama-voice-showcase

![llama-voice.cpp 6-Stage Architecture](docs/assets/v073/01-v073-architecture-overview.png)

---

## Why One Unified Binary?

Typical local voice stacks glue together 4 to 6 separate Python/PyTorch/ONNX services (fragile venvs, duplicated weights, competing GPU memory). `llama-voice.cpp` compiles **all 25 neural models + 5 CPU acoustic DSPs** into one standalone C++20 binary sharing our hand-tuned `ggml` Vulkan GPU and AVX2/AVX-512 CPU backends (plus upstream `ggml-metal` for macOS Apple Silicon and optional CUDA). Always-on mic cleanup, echo cancellation, and wake words run on CPU, and idle sleep unloads GPU weights back to your local LLM.

## What's New in v0.7.3

- **FASTER | `ArifiLabs/llama.cpp v1.3.0-b13203` Vulkan Fusions + Fused CPU `Snake1D`:** Fixed 3 real Vulkan graph fusion misses (`Breeze-TTS-2` 28/28 `RMS_NORM_MUL_ROPE_VIEW_SET_ROWS` `-15.4%`, `Cohere` leaf `CONV_2D_ADD`, `BigVGAN` `CONV_2D_DW` `12.56x -> 17.30x RT`) plus single-pass AVX-512/AVX2/NEON CPU `Snake1D` (`HiggsDAC` CPU `-27.4%`, `Kokoro-82M` `22.8x RT` GPU).
- **FIXED | Zero-Stutter Shared-GPU Streaming (`--vocoder-backend auto`):** Keeps GPU vocoding when idle (`723 ms` OmniVoice TTFA) and dynamically offloads `HiggsDAC` to CPU (`0.0 ms` stall) with anti-fragmentation chunk batching when a co-resident LLM is actively generating on the same GPU.
- **FIXED | Bluetooth / High-Latency Loopback AEC Auto-Relock:** Speech-band GCC-PHAT + phase-invariant envelope NCC handles `180 to 400+ ms` Bluetooth A2DP delays (`19.3 dB` ERLE at `280 ms`) and auto-unlocks broken `0 ms` locks cleanly.
- **FIXED | Zero-FP Wake Hardening & Short `cont=1` Follow-Ups:** Mandatory Stage-2 STT confirmation for `--wake-extra` heads, owner- & phonetic-gated LLR rescue (`0/10` FP, `100%` recall enrolled; graceful zero-owner fallback), and duration-aware short `<= 1.6 s` `cont=1` follow-up margin.
- **NEW | Release Scorecard, 3 Unified Presets (`lite` / `balanced` / `studio`), `[arifi-advisor]` & Code-Verified Product Registry:** Single-command `tools/release_scorecard.py`, `0.26 ms` read-only host advisor, and `docs/product/` + `tools/lint_product_truth.py` mapping `53/53` server routes and `20/20` CLI modes.

## Quick Start (2 Commands, Zero Python)

Grab a prebuilt `v0.7.3` archive from [GitHub Releases](https://github.com/ArifiLabs/llama-voice.cpp/releases/tag/v0.7.3) (Linux x64 Vulkan, Windows x64 Vulkan, macOS ARM64 Metal, or Docker `ghcr.io/arifilabs/llama-voice.cpp:v0.7.3`), then:

```bash
# 1. Pull a verified preset pack (lite, balanced, studio, or duplex-edgein)
llama-voice-cli --download balanced

# 2. Launch unified OpenAI HTTP + Web Console (:8080), Wyoming (:10207/:10301/:10400), and MCP (/mcp)
llama-voice-server --profile balanced --idle-sleep-s 300
```

## Presets & Real Memory Footprint

The voice memory figures below are **only `llama-voice.cpp`** and vary with which models are actively loaded. Idle sleep (`--idle-sleep-s`) unloads GPU weights when quiet while the always-on CPU server still holds ~0.3 to 0.5 GiB RAM. If you also run OS + Home Assistant + a local 8B to 35B LLM on the same machine, **total system memory is typically 12 to 28+ GB**.

| Preset | Disk Pack | Voice Layer Memory | Recommended Machine RAM | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **`lite`** | `485 MiB` | `~0.5 GiB RAM` (0 GPU) | `8 GB+` PC | CPU-only voice typing, wake word, Voice ID |
| **`balanced`** | `834 MiB` | `~0.6 to 1.5 GiB` (varies) | `16 GB+` (`32 GB+` w/ 35B LLM) | Smart home (Home Assistant), 600+ lang cloning, Bluetooth AEC |
| **`studio`** | `986 MiB` | `~1.1 to 2.5 GiB` (varies) | `16 GB+` (`32 GB+` w/ large LLM) | Live 8-speaker meetings, VoxLock target isolation, 48 kHz restore |
| **`duplex`** | `1.65 GiB` | `~2.2 GiB` active | `16 GB+` PC | Interruptible full-duplex voice calls (`EdgeIn-Omni-2B`, 59 to 71 ms start) |

## Works With Your Microphone & Speakers

| Hardware Setup | Recommended Flags | What Works Out of the Box |
| :--- | :--- | :--- |
| **Built-In Laptop / Webcam Mic** | `--profile lite --audio-filter-adaptive` | CPU DPDFNet-8 strips laptop fan and AC hum every 10 ms with 0 GPU usage |
| **USB / XLR Studio Mic (48 kHz)** | `--denoise models/dpdfnet8-48khz-hr-q8_0.gguf --denoise-natural` | Native 48 kHz close-mic capture for cleanest voice clones and narration |
| **Bluetooth / USB / HDMI Speakers** | `--aec-loopback auto --aec-res` | Monitors host speaker output and auto-locks up to 400 ms Bluetooth A2DP delay on CPU |
| **2-to-8 Mic USB Arrays** | `--beamform --beamform-auto-steer --beamform-null-angle 90` | 360-deg broadband SRP-PHAT tracking + 18.9 dB fixed TV/fan LCMV quiet zone |
| **ESPHome / ReSpeaker Satellites** | `--profile balanced --aec-loopback auto --vocoder-backend auto` | Drop-in Wyoming Wake/STT/TTS + `/v1/audio/doa` TV ignore-cone bridge |

## Which Model Should I Pick?

On a desktop or mini-PC with an integrated or discrete GPU, jump straight to our top quality engines below. The smaller models (`Kokoro-82M`, `Kale-TTS-1-Nano`, `Whisper Tiny`, `Silero VAD`) exist for CPU-only laptops, tight RAM, or leaving maximum GPU headroom for a large text LLM.

| Job | Recommended Stack | Why |
| :--- | :--- | :--- |
| **Videos, podcasts & English acting** | **`Breeze-TTS-2`** + **`Overtone Base 48 kHz`** | Most natural human phrasing, inline `(laugh)`/`(sigh)` cues, and genuine `12 to 24 kHz` studio air |
| **Voice cloning, French, Bosnian & 600+ languages** | **`OmniVoice Q5_0`** + **`Overtone Base 48 kHz`** | Compact `414 MiB` (`~4x RT`), clones any speaker from 5 seconds or generates native regional accents offline |
| **Live smart home & daily voice typing** | **`DPDFNet-8`** (`0 GPU`) + **`Cohere 2.0 Nano`** + **`LavaSR v2` / `AP-BWE`** | Sub-200 ms live response without fighting your local text LLM for GPU memory (`Whisper Turbo` handles 99-language fallback) |
| **CPU-only laptops & instant alerts** | **`Kokoro-82M`** (`22.8x RT`) or **`Kale Nano`** (`22.6 MiB`, `91x CPU`) | Zero GPU required, instant turnaround for notifications, spoken math/code, and 8 GB machines |

## 6 Swappable Pipeline Stages (25/25 Verified on v0.7.3)

| Stage | Role | Included Engines |
| :--- | :--- | :--- |
| **Stage 1: Clean Mic** | Denoise + Isolate + 5 DSPs | Ceva-IP DPDFNet (8/16/48 kHz), VoxLock TSE, 5 Built-In CPU DSPs (AEC, DOA/LCMV, WPE, MMSE, AGC) |
| **Stage 2: Wake & Turn** | VAD + EOT + Wake + Gate | Inworld SAVA, openWakeWord + 10s Custom KWS (`train_wakeword.py`), Silero VAD v5, Sidechat, Srota-Turn |
| **Stage 3: Speech to Text** | Swappable STT (99 langs) | Cohere Transcribe 2.0 Nano (`64.5x` single / `177.4x` batch), Cohere Full (2B), Whisper Large-v3-Turbo, Whisper Tiny, Moonshine |
| **Stage 4: Who Spoke** | Voice ID + 8-Spk Diarize | WeSpeaker ResNet34-LM (`0.00%` EER + guest auto-clustering), NVIDIA Nemotron-3-Diarization (`361x` RT GPU) |
| **Stage 5: Speak & Clone** | Swappable TTS (600+ langs) | OmniVoice (`414 MiB` Q5_0), Breeze-TTS-2 (`--instruct` acting), Qwen3-TTS-12Hz, Kokoro-82M (`22.8x` RT), Kale-Nano (`91x` CPU), Reverb-TTS (fast legacy fallback) + HiggsDAC |
| **Stage 6: 48 kHz & Duplex** | Studio 48 kHz + Live Two-Way | Overtone Base (studio 48 kHz mastering & muffled clip rescue), AP-BWE (zero-hiss GPU/CPU), LavaSR v2 (`311x` RT live smart-home polish), EdgeIn-Omni-2B (`59 to 71 ms` full-duplex) |

## Built-In C++20 Extras (Zero External Dependencies)

- **Spoken-Prose Text Normalizer & Live Pronunciation Dictionary:** Built-in 1,978-line C++20 normalizer turns numbers, currencies, dates, units (`241.3g`, `500ml`), math equations, code (`C++20`, `AVX-512`), 13 homograph rules, and technical acronyms into natural spoken prose, layered with hot-reloading custom overrides (`--pronunciations-file` / `/v1/pronunciations`).
- **Zero-FFmpeg Multi-Format Audio Codecs:** Reads and writes WAV (`pcm16`, `pcm24`, `f32`), pure C++20 RFC 9639 lossless FLAC, MP3, Ogg-Opus, and raw PCM natively without installing `ffmpeg`.
- **Built-In Studio Mastering FX & Speech-Gated AGC:** Pure C++20 float32 broadcast chain (75 Hz high-pass, warmth, de-mud, presence EQ, 2:1 dynamics compressor, soft-knee peak limiter, smooth utterance tail fades, and speech-gated AGC) running at `0 MiB` GPU.

## Built-In Web Voice Console

Launch `llama-voice-server` and open `http://localhost:8080/` for Voice ID Training, TTS Studio, Denoise & Echo Lab, Live 8-Speaker Diarization, and Full-Duplex Talk with zero external frontend dependencies:

![Built-In Web Console: Live Diarize & Duplex Talk](tools/site_templates/assets/real_ui_diar.png)

## Build From Source & Automated Verification

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure -j1
python3 tools/lint_product_truth.py
```

Verified across **48 automated test suites** (native + portable `-march=x86-64-v3`, `0` warnings, `0` `%zmm` in portable builds) plus `tools/release_scorecard.py` and `tools/qa_audio_gate.py`.

## Documentation & Benchmarks

- [Engineering Ledger (As-Is State, Post-Mortems, Rejected Log & v0.7.4 Radar)](docs/ENGINEERING-LEDGER.md)
- [Changelog](CHANGELOG.md)
- [Presets & Hardware Recipes](docs/RECIPES.md)
- [Integrations Guide (OpenAI, Home Assistant Wyoming, MCP, WebRTC)](docs/INTEGRATIONS.md)
- [Voice Production Playbook](docs/VOICE-PRODUCTION-PLAYBOOK.md)
- [Canonical Product Catalog (`docs/product/catalog.json`)](docs/product/catalog.json) · [Release Scorecard (`docs/facts/scorecard-v0.7.3.json`)](docs/facts/scorecard-v0.7.3.json)

## License

**MITNC-1.0 License** (`SPDX: LicenseRef-MITNC-1.0`) · See [`LICENSE`](./LICENSE).

> Standard MIT for everyone except Anthropic (free to use, modify, and ship commercially). Corporate or enterprise teams whose compliance scanners flag `LicenseRef-MITNC-1.0` are welcome to contact Arifi Labs (`angelo.arifi@arifilabs.com`) for written confirmation.
