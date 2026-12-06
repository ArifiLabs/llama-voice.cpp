# Changelog

All notable changes to `ArifiLabs/llama-voice.cpp` are documented here.

## v0.4.1 — 2026-12-06

**Stage-2 Multi-Factor Wake Verification, Self-Voice Loop Prevention & Context-Aware ChatterGate (`L-027`)**

- **Stage-2 Multi-Factor Wake Gate (`--wake-verify`, `POST /v1/wake/verify`):** Pairs `openWakeWord` Stage-1 rolling 16 kHz audio (`WakeWordSession::recent_audio_16k()`) with sub-27 ms multi-factor verification:
  - **Self-Voice Hard-Block (`--wake-block-speaker <name>`, `--wake-block-min-cos` + automatic `*_self` profile suffix matching):** Rejects assistant TTS self-wakes even at `0.999` Stage-1 probability (`25.4 ms`).
  - **Enrolled Owner Verification (`--wake-owner-min-cos`):** Lets enrolled household speakers wake and barge in cleanly during active speaker playback (`--wake-playback-flag-file`, `--wake-playback-floor`) while rejecting non-owner/TV false wakes (`25.6–26.9 ms`).
  - **Phonetic STT Fallback:** Weak unverified wakes (`< --wake-strong-threshold`) run bounded Moonshine phonetic confirmation before firing.
- **Moonshine Token Confidence + Context-Aware `ChatterGate`:** Computes GPU-side `avg_logprob` / `avg_prob` on `MoonshineResult` (4-byte readback via `ggml_soft_max` + `ggml_get_rows`), passes live wake & waveform SNR metadata (`ChatterGateContext`) into Sidechat `ChatterGate`, drops garbled low-confidence hallucinations on weak unverified wakes (`weak_wake_min_logprob`), and bounds keyword bypass (`<= 10` words) so long TV monologues never slip through.
- **Auto-Detect Newest Local `ggml` Release & C++20 Portability:** `CMakeLists.txt` automatically discovers the newest timestamped staged `libggml.so` locally (linked and verified on `arifi-v122-rc1-e8ccb73167`, `20/20` `ctest` PASS) while building cleanly from public `ArifiLabs/llama.cpp` `ggml` source everywhere else; fixed `std::filesystem::file_time_type::clock::now()` for AppleClang/MSVC/GCC parity.

## v0.4.0 — 2026-12-06

**12-Engine Complete Local Voice Platform: Native `Silero VAD v5`, Guided Biometric Voice ID Training & Embedded Web Voice Console, Zero-Python Hugging Face Model Downloader (`--download`), `Kokoro-82M` Romance G2P & Streaming, O(1) Streaming Denoiser, Per-Engine Lazy GPU Wake & Universal Packaging (Docker, CUDA, Home Assistant Add-on, Homebrew, Scoop)**

### New Native Engine & Biometric Speaker Recognition
- **Native `Silero VAD v5` GGUF (`L-022`, `1.18 MiB`, `0` VRAM):** Pure C++20 SIMD neural speech detector with zero-PyTorch converter (`tools/convert_silero_vad_to_gguf.py`). Verified exact ONNX Runtime 1.31.1 parity (`max_abs_err = 6.9e-6`, `mean_abs_err = 3e-7`) at **`0.151 ms/chunk` (`207–211× RT` CPU)**; wired into `/v1/realtime` `server_vad` & mid-stream barge-in (zero false triggers on white noise) and Voice ID enrollment quality gating (`--vad`, `--vad-threshold`).
- **Guided Multi-Sample Voice Biometric Enrollment & Speaker-Aware Mode (`L-022`):** Upgraded `SpeakerIdModel` to Face-ID/Siri-style multi-exemplar profiles (`centroid` + up to 12 exemplars + auto-calibrated per-speaker threshold), Silero VAD speech/loudness/clipping quality coaching (`prepare_speech_clip()`), intra-speaker outlier rejection (`< 0.45`), inter-speaker impostor margin gate (`+0.06`), and portable `.speaker` JSON persistence (`--speaker-dir`, zero raw audio stored). Added `GET /v1/audio/speakers`, `POST /v1/audio/speakers/enroll-step`, `POST /v1/audio/speakers/verify`, `DELETE /v1/audio/speakers`, plus automatic speaker attribution across `/v1/realtime` (`[Speaker: <name>] ` LLM tagging), `/v1/audio/transcriptions` (`X-Speaker`), and Wyoming ASR (`--speaker-tag-transcript`).

### Embedded Web UI & Zero-Python Model Distribution
- **Embedded Single-File Web Voice Console (`L-023`, `GET /`):** Zero-external-dependency `37.5 KB` dark console compiled directly into `llama-voice-server` with four tabs: **Guided 5-Step Voice ID Enrollment Wizard** (live mic ring + real-time coaching + Step 6 Live Recognition Test + profile gallery), **Full-Duplex `/v1/realtime` Voice Chat** (live mic + Silero VAD barge-in + speaker badges), **69-Voice TTS Studio** (Reverb/Kokoro/Kale with WAV/FLAC/Opus playback), and **Transcribe & Diarize** (file upload or mic -> JSON/SRT/VTT + diarization).
- **Pre-Converted Hugging Face GGUF Pack & Zero-Python `--download` / `--hf` (`L-024`):** Published 7 verified MIT/Apache-2.0 GGUF models (`silero-vad-v5`, `openwakeword`, `wespeaker-resnet34-f16`, `whisper-tiny` `Q5_0`/`Q8_0`/`F16`, `kokoro-82m-f16`) to `https://huggingface.co/angeloarifi/llama-voice-gguf` and added built-in FIPS-180-4 SHA-256 verified model downloading (`llama-voice-cli --download starter-pack`, `--list-models`, `--hf <repo:file>`).

### Performance, Multilingual & Reliability Upgrades
- **O(1) Incremental `VoiceIsolator` EOS + Per-Engine Lazy GPU Wake + Socket Hardening (`L-020`):** Moved Stage-2 band heads, 2048-pt iFFT overlap-add, and exact 48→16 kHz polyphase Hann-sinc decimation into `process_stream_frames()`, cutting EOS latency **`113.9 ms -> 93.1 ms`** (`dec = 5.0 ms` O(1) flat, bit-exact `r = 1.000000`, `SNR = 169.3 dB`). Added fine-grained per-engine lazy GPU wake (`Kokoro` wakes alone in `196 ms` while other GPU models stay asleep; 54 Kokoro voices stay cached while sleeping) and bounded 30s/60s HTTP socket deadlines with `EAGAIN`/`EWOULDBLOCK` retry on long-lived Wake/WS sockets.
- **`Kokoro-82M` Clause-Pipelined Streaming & Pure C++20 Romance G2P (`L-021`):** Added `synthesize_stream()` (`373 ms` first-clause TTFA on an 11.4 s paragraph) and zero-dep UTF-8 grapheme-to-IPA rules for French (`fr`), Spanish (`es`), Italian (`it`), and Brazilian Portuguese (`pt-br`) — verified at **`0.00%` exact Whisper multilingual WER** on French (`ff_siwis`, `10.2× RT`) and Spanish (`ef_dora`, `10.0× RT`).

### Packaging & Hardware Expansion (`L-025`)
- **Unified NVIDIA CUDA + Vulkan + Metal + CPU Backend:** Added `-DLLAMA_VOICE_CUDA=ON` (`GGML_CUDA=ON`) and consolidated all 9 GPU models onto `create_shared_gpu_backend()` (`CUDA -> Vulkan -> Metal -> CPU`), plus optional `linux-x64-cuda` CI workflow dispatch.
- **Turnkey Packaging:** Added multi-stage `Dockerfile` (Vulkan/CPU), `Dockerfile.cuda` (NVIDIA CUDA 12.4), `docker-compose.yml`, Home Assistant Add-on (`repository.yaml` + `addon/` with Sidebar Ingress), macOS/Linux Homebrew formula (`packaging/homebrew/llama-voice.rb`), and Windows Scoop manifest (`packaging/scoop/llama-voice.json`). All **`20/20`** `ctest` suites passing with zero warnings.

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
