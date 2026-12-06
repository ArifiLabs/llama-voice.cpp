# Changelog

All notable changes to `ArifiLabs/llama-voice.cpp` are documented here.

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
