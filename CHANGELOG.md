# Changelog

All notable changes to `ArifiLabs/llama-voice.cpp` are documented here.

## v0.3.0 — 2026-12-06

**11-Engine Universal Voice AI Stack: Native `Kokoro-82M` (54 Voices), Speaker Diarization, Full-Duplex Voice-to-Voice Barge-In, Zero-Dep FLAC/MP3/Opus, Whisper Quants/SRT & Triple-Platform GPU Releases (Linux Vulkan + Windows Vulkan + macOS Metal)**

### New Native C++20/ggml Engines
- **Native `Kokoro-82M` Multilingual TTS (`L-018`):** Pure C++20/ggml engine (12-layer shared ALBERT, TextEncoder, 6× SIMD+parallel BiLSTMs, F0/N `AdainResBlk1d`, SineGen, fused GPU `Decoder` + `iSTFTNet Generator`, exact 20-pt periodic Hann STFT/iSTFT) with zero-PyTorch `tools/convert_kokoro_to_gguf.py` packing Apache-2.0 `hexgrad/Kokoro-82M` + **all 54 voices across 9 languages** + 114-symbol IPA vocab + US/GB CMUdict & KG2P into one **`216 MiB` F16 GGUF**. Verified exact `67,800/67,800` sample duration parity, `log-STFT Pearson r = 0.9910`, `0.00%` Whisper round-trip WER, and **`10.1× RT` on Radeon 780M `Vulkan0`** (**`2.1×` faster** than ONNX Runtime CPU). Wired across CLI (`--kokoro`, `--ipa`), OpenAI HTTP, `/v1/realtime` WS, Home Assistant Wyoming, and idle-sleep.
- **Native Speaker Recognition & Diarization (`L-017`):** Pure C++20/ggml `Wespeaker ResNet34-LM` (`12.66 MiB` F16 GGUF via zero-dep `tools/convert_speaker_id_to_gguf.py`, Apache-2.0): exact Kaldi 80-dim Fbank+CMN, 36-conv ResNet34 on Vulkan/Metal/CPU, Bessel TSTP pooling, gallery enrollment/identification, and unsupervised cosine diarization. Exact ONNX Runtime parity (`cos = 0.999994` F32 / `0.999955` F16 Vulkan0 / `0.999995` CPU) at **`48.5 ms` infer (`69× RT`)**. Wired into CLI (`--speaker-id`, `--speaker name=audio`, `--diarize`) and server (`POST /v1/audio/speaker`, `POST /v1/audio/transcriptions?diarize=true`).

### Whisper, Audio Codecs & Full-Duplex Realtime Upgrades
- **Whisper `Q8_0`/`Q5_0` Quants, Timestamps, VAD Long-Form (`> 30 s`) & SRT/VTT (`L-014`):** Zero-PyTorch vectorized NumPy `Q8_0` (`42.85 MiB`, `-43%`) & `Q5_0` (`36.94 MiB`, `-51%`, **`57.4 ms` / `59.2× RT`** Vulkan0), OpenAI `ApplyTimestampRules` decoding, backward-scanning VAD silence-trough long-form chunking (`34.8 s` in `145.7 ms` = `239× RT`, `0.00%` WER), and `text|json|srt|vtt|verbose_json` output across CLI & `/v1/audio/transcriptions`.
- **Zero-Dep WAV/FLAC/MP3/Ogg-Opus Audio I/O & Technical-Unit Normalizer (`L-015`):** Vendored CC0 `minimp3.h` + MIT-0 `dr_flac.h`, pure C++20 MIT RFC 9639 lossless FLAC encoder (`2.36×`, `max_err = 0.00e+00`), pure C++20 Ogg-Opus muxer/demuxer with zero-link runtime `dlopen`/`LoadLibrary` for BSD-3 `libopus` & optional `libmp3lame`, wired across all CLI & HTTP speech/transcription/embedding/speaker endpoints (`0.00%` Whisper round-trip WER). Extended `TextNormalizer` with quant names (`Q5_0`, `Q4_K_M`), arches (`x64`, `arm64`), media acronyms (`MP3`, `FLAC`, `SRT`, `VTT`, `JSON`, `WS`, `TTFA`, `EOS`), and units (`kbps`, `Mbps`, `Gbps`, `km/h`, `m/s`).
- **Sub-350 ms Progressive Reverb TTFA + True Full-Duplex Barge-In, `server_vad` & `--llm-url` Bridge (`L-016`):** Progressive first-clause splitting cuts long single-sentence Reverb HTTP PCM TTFA to **`323.2 ms`**; pure C++20 SSE OpenAI `/v1/chat/completions` bridge (`--llm-url`) delivers **`210.3 ms` end-to-end Voice-to-Voice TTFA** (Whisper → LLM SSE → Kale-Nano) over `/v1/realtime` with live RMS `server_vad` and immediate mid-stream `response.cancelled` barge-in.

### Cross-Platform GPU Backends, CI & Releases
- **macOS Apple Silicon `Metal` + Windows x64 `Vulkan` + Linux x64 `Vulkan` Matrix (`L-019`):** Added `LLAMA_VOICE_METAL` (`GGML_METAL=ON` + embedded Metal shaders) across all 9 GPU neural engines, guarded x86 ISA flags for `arm64` / `AppleClang`, upgraded Windows CI & releases to LunarG Vulkan SDK (`LLAMA_VOICE_VULKAN=ON`), and automated triple-platform CI (`19/19` `ctest` suites) & prebuilt release binaries for Linux x64 Vulkan, Windows x64 Vulkan, and macOS `arm64` Metal.

## v0.2.0 — 2026-12-06

**100% Zero-Python, Single-PID Voice Assistant Engine (Linux x64 Vulkan + Windows x64 MSVC)**

### New Native C++20/ggml Engines
- **OpenAI Whisper STT (`L-013`):** Pure C++20/ggml implementation supporting `tiny`, `base`, `small`, `medium`, `large-v3`, and `large-v3-turbo` (80 & 128 mels, 99 languages + translate) on shared `Vulkan0` or CPU (`whisper-tiny` runs `3.40 s` audio in `66.7 ms` = `50.9× RT` on Vulkan0, `0.00%` WER), plus zero-PyTorch `tools/convert_whisper_to_gguf.py` and automatic Whisper/Moonshine GGUF detection across CLI, Wyoming ASR, OpenAI HTTP, and `/v1/realtime` WS.
- **Native Streaming `Inworld Voice Isolator v1` Denoiser (`L-011`):** Pure C++20/ggml dual-path RoPE Exclusive-Attention + AVX-512/AVX2 Mamba-1 SSM denoiser loading stock `realtime.gguf` directly on shared `Vulkan0` or CPU (`38.4 dB` white-noise suppression, `r = 0.9984` vs `inworld-worker`, `r = 1.000000` / `SNR = 73.5–169.3 dB` bit-exact causal streaming with `113.9 ms` EOS latency via 16-frame CoopMat1 chunks), eliminating external denoiser subprocesses (`--audio-filter-model` & CLI `--denoise`).
- **Native Zero-Python Voice Cloner (`L-008`):** Pure C++20/Vulkan Higgs Audio V2 Codec Encoder (`tools/convert_higgs_encoder_gguf.py`, `--clone-encoder`, `--clone-wav`), enrolling any 3–10 s WAV directly into `.voice` in `708 ms` on Vulkan0 (`95.8%` F16 / `98.6%` F32 CB0 parity vs PyTorch, one-shot auto-transcribe + clone + speak with `0.00%` WER).
- **Native `Sidechat` Chatter-Gate (`L-005`):** Pure C++20/ggml Two-Tower ModernBERT GGUF (`37.29 MiB` Q8_0, `9.8–15.8 ms`, `0` VRAM, exact probability parity vs Python ONNX Runtime).
- **Always-On `openWakeWord` Engine (`L-003`):** Pure C++20 SIMD `4.71 MiB` single GGUF bundle (`50× RT`, `3.4×` faster than TFLite, `≤ 9e-6` exact parity, dual-path `RoomNoiseFilter`, dynamic threshold floor file & Wyoming `Detect`/`Detection`).

### Protocols, Streaming & Architecture
- **Pure C++20 RFC 6455 OpenAI Realtime WebSocket (`/v1/realtime`, `L-009`):** Zero-dependency full-duplex WebSocket streaming TTS (`18.5 ms` Kale TTFA / `557 ms` Reverb TTFA) and STT transcription.
- **True Producer-Consumer Pipelined Clause Streaming (`L-012`):** Synthesizes clause `i+1` concurrently while streaming clause `i` over Wyoming, OpenAI chunked PCM `/v1/audio/speech`, and `/v1/realtime` WS with instant mid-stream cancel on client disconnect — cutting multi-sentence Reverb TTFA from `~1,840 ms` down to **`549.7 ms`** (`3.3×` faster TTFA).
- **Repeatable Multi-Port Single-Daemon Mode (`--wyoming-bind`, `L-006`):** Role-scoped Wyoming listeners (`all|tts|reverb|kale|stt|wake`) plus `--kale-default-voice` allow one single PID sharing one Vulkan0 context to replace 4–5 separate voice daemons (`465 MiB` active RAM on live 6-model SER7 stack, `0` idle VRAM).
- **GPU-Only Idle-Sleep (`L-011`):** `--idle-sleep-s` evicts GPU models (`Reverb`, `HiggsDAC`, `Moonshine`/`Whisper`, `VoiceIsolator`, `Omni`) to `0` VRAM while CPU-only engines (`openWakeWord`, `Kale-Nano`, `Sidechat`) stay permanently hot without ever waking GPU VRAM.

### ABBA-Proven Performance Wins
- **Incremental Streaming `Moonshine` STT + GPU `argmax` (`L-007`):** Per-layer sliding-window KV caches + GPU `ggml_argmax` cut EOS→text latency to `63.7 ms` short (`12.0 ms` tail enc) and `6.8×` faster medium tail encode (`18.4 vs 125.5 ms`), `0.00%` WER.
- **Reverb Compacted-Head GPU Sampler + Dual-Bucket Warmup (`L-008`):** Exact GPU `log_softmax` + `argmax` (`-6.6 ms` short / `-15.8 ms` med ABBA win) + dual-bucket FlashAttention warmup eliminating `195 ms` cold-start stall.
- **`HiggsDAC` FP32 Zero-Transpose LC-GEMM (`L-012`):** `GGML_ARIFI_DAC_LC_GEMM` eliminates 20+ large `CONT` transposes on high-L residual blocks (`175.5 ms → 161.1 ms` = `-14.4 ms` / `-8.2%` ABBA win, `27.0× RT`, bit-exact `SNR = 65.00 dB`, `r = 1.000000`).

### Cross-Platform & CI
- **Windows x64 MSVC 2022 + Linux x64 Vulkan CI & Releases (`L-004`, `L-010`):** Full Winsock2/MSVC portability, exception-safe headless Vulkan→CPU fallback, `16/16` native `ctest` suites passing on both Linux x64 Vulkan and Windows x64 MSVC, and automated tagged release binaries for both platforms.

## v0.1.0 — 2026-12-05

- Initial public release: Unified 4-engine C++20/`ggml-vulkan` + AVX-512 voice engine (`Reverb-TTS`, `HiggsDAC`, `Moonshine STT`, `Kale-TTS Nano`, `LFM3-Omni` audio encoder) with OpenAI HTTP + Home Assistant Wyoming protocols and quiet-SER7 verified A/B & ABBA benchmarks.
