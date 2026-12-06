<p align="center">
  <img src="./docs/assets/arifi-llamavoice-hero.png" alt="ArifiLabs llama-voice.cpp — 4 Voice Engines in One 711 KB Native C++20 Binary" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama-voice.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama-voice.cpp?color=ff7a00&label=Release" alt="Release v0.1.0" /></a>
  <img src="https://img.shields.io/badge/Binary-711%20KB%20C%2B%2B20-10b981" alt="711 KB C++20" />
  <img src="https://img.shields.io/badge/Backend-Portable%20Vulkan%20%2B%20AVX--512-0ea5e9" alt="Portable Vulkan + AVX-512" />
  <a href="https://github.com/ArifiLabs/llama-voice.cpp/actions/workflows/ci.yml"><img src="https://github.com/ArifiLabs/llama-voice.cpp/actions/workflows/ci.yml/badge.svg" alt="CI Linux + Windows" /></a>
  <img src="https://img.shields.io/badge/Protocols-OpenAI%20HTTP%20%2B%20Realtime%20WS%20%7C%20Wyoming-8b5cf6" alt="OpenAI HTTP + Realtime WS + Home Assistant Wyoming" />
  <img src="https://img.shields.io/badge/Parity-0.00%25%20WER%20%C2%B7%2014%2F14%20ctest-22c55e" alt="0.00% WER Parity" />
</p>

---

## The 10-Second Version

Running a private local voice assistant (Home Assistant, a Jarvis-style home setup, or an offline voice app) usually means babysitting **four separate Python, PyTorch, ONNX Runtime, Node.js, and `ffmpeg` daemons** eating **`3.3–3.6 GB` of RAM** forever — or paying per-minute cloud voice APIs.

**`llama-voice.cpp` replaces the entire voice stack with one `711 KB` pure C++20 binary** — **zero Python, zero PyTorch, zero ONNX Runtime, zero Node.js, zero `ffmpeg`** in the hot path — built on the same portable **`ggml-vulkan`** + **AVX-512** foundation as sister project [`ArifiLabs/llama.cpp`](https://github.com/ArifiLabs/llama.cpp):

- **4-in-1 Unified Voice Assistant Server (`711 KB`)** → **`471 MB` ready / `706 MB` peak RAM** for **all 4 engines + 13 voices** simultaneously (**`6.9×` less ready RAM** and **`5.1×` less peak RAM** than our live SER7 legacy Jarvis daemons at `3,267–3,591 MB`), serving **OpenAI HTTP** (`/v1/audio/*`) + **Home Assistant Wyoming TCP** at the same time.
- **Studio Voice Cloning (`Reverb-TTS` + `HiggsDAC` on `Vulkan0`)** → **`612 ms`** for `4.16 s` audio (`6.8× RT`, **`2.49×` faster** than Python PyTorch + `ffmpeg`), **`1,573 ms`** for `12.76 s` (`8.1× RT`), **`7.0×` less RAM** (`421 MB` vs `2,939 MB`), **`0.00%` WER**, **`65.0 dB` DAC SNR** (`r = 1.000000`), **100% voice-agnostic**.
- **Instant Smart-Home Replies (`Kale-TTS Nano` on CPU AVX-512)** → **`40.0–44.3 ms`** end-to-end (`89–99× RT`, **`5.39×` faster** than Python + ORT + Node.js), **`0.02 ms`** built-in C++ G2P frontend, **`0` VRAM**, **`22.6 MiB`** self-contained GGUF (10 US/UK voices + CMUdict + neural `KG2P`), **`cos = 1.000000`** across all 8 stages, **`0.00%` WER**.
- **Private Streaming Ears (`Moonshine STT` on `Vulkan0`)** → **`113–409 ms`** (`30–36× RT`), **`1.12×–1.48×` faster** than reference `libtranscribe.so` with **`6/6` exact character-for-character transcript matches (`0.00%` WER diff)** + built-in Hann-windowed sinc resampler & adaptive VAD.
- **Multimodal Audio Bridge (`LFM3-Omni` on `Vulkan0`)** → **`15.0 ms` GPU encode (`278–282× RT`)**, loading only **`117 MiB`** directly from stock `483 MiB` `mmproj` GGUFs (**`-75.8%` footprint**), **`cos = 0.999862`** vs CPU.
- **Always-On Wake Word (`openWakeWord` on CPU AVX-512 / AVX2)** → **`50× RT`** (`1.6 ms` per `80 ms` frame = `< 2%` of 1 CPU core, **`3.4×` faster than TFLite**), **`0` VRAM**, **`39 MB` standalone RAM**, **`4.71 MiB`** single GGUF bundle (melspectrogram + speech embedding + all 5 built-in wake words), **`≤ 9e-6` exact parity** vs `pyopen_wakeword`, built-in dual-path `RoomNoiseFilter`, dynamic threshold flag file & Wyoming `Detect`/`Detection` protocol.
- **Native Chatter-Gate (`Sidechat` Two-Tower ModernBERT on CPU)** → **`9.8–14.5 ms`**, **`0` VRAM**, **`37.29 MiB`** deduplicated Q8_0 GGUF (replacing `198 MB` ONNX + `260 MB` Python/ORT worker) with exact probability parity (`0.9999 vs 0.9999` pass, `0.0058 vs 0.0051` drop).
- **True Incremental Streaming STT (`Moonshine`) + GPU `argmax`** → Per-layer sliding-window streaming encoder + GPU `ggml_argmax` decoder cuts end-of-speech latency to **`63.7 ms` EOS→text** (`12.0 ms` tail encode) on short utterances and **`6.8×` faster tail encode** (`18.4 ms` vs `125.5 ms`) on medium utterances with **`0.00%` WER** bit-exact frame parity.
- **Zero-Python Native Voice Cloning (`Higgs Audio V2` Encoder GGUF)** → Pure C++20/Vulkan HuBERT + DAC encoder + 8-stage RVQ enrolls any 3–10 s WAV directly into `.voice` (or one-shot clone-and-speak with optional Moonshine auto-transcribe!) in **`~708 ms`** (`peak_rss = 414 MB`, **`95.8%` F16 / `98.6%` F32 CB0 parity** vs PyTorch, **`0.00%` round-trip WER**).
- **Pure C++20 OpenAI Realtime WebSocket (`/v1/realtime`) + Multi-Port Wyoming (`--wyoming-bind`)** → Zero-dependency RFC 6455 WebSocket full-duplex streaming TTS (`18.5 ms` Kale TTFA / `699 ms` Reverb) + STT transcription, plus repeatable `--wyoming-bind <role=host:port>` so one single daemon serves all Home Assistant ports sharing one Vulkan context.
- **Low-TTFA Clause Streaming & Native Audio Pipeline** → **`40–42 ms` TTFA** on HTTP chunked PCM (`/v1/audio/speech` with `"stream": true`) and Wyoming streaming, native C++20 radix-2 STFT phase-preserving denoiser blend, external JSON regex transcript rules, and built-in `Sidechat` chatter gate.
- **Polite Shared-GPU Neighbor (`--idle-sleep-s`)** → Evicts GPU voice buffers back to **`0` VRAM** when quiet (while keeping `/health` `200 OK`) so sibling `llama.cpp` never fights your voice assistant for memory.

<p align="center">
  <img src="./docs/assets/arifi-llamavoice-x-card.png" alt="ArifiLabs llama-voice.cpp Verified 4-Engine Quiet-SER7 A/B Scorecard" width="100%" />
</p>

---

## Meet the Llama Siblings (Brain + Voice on One Mini-PC)

<p align="center">
  <img src="./docs/assets/llama-siblings-duo.png" alt="ArifiLabs Brother Llama (llama.cpp) and Sister Llama (llama-voice.cpp)" width="420" />
</p>

- **Brother Llama ([`ArifiLabs/llama.cpp`](https://github.com/ArifiLabs/llama.cpp))** is the **thinking brain** — running 4B to 763B LLMs on portable Vulkan.
- **Sister Llama (`ArifiLabs/llama-voice.cpp`)** is the **ears & voice** — hearing live mic input, speaking instant 40 ms replies, cloning studio voices, and encoding multimodal audio in one `711 KB` binary.
- Together, they turn a single consumer AMD mini-PC (like a Radeon 780M / 890M box) into a completely private, zero-cloud Jarvis or Home Assistant hub — sharing tuned `ggml-vulkan` kernels and polite `--idle-sleep-s` memory management.

---

## Built for Real Local Voice Assistants (At a Glance)

Everything below runs inside a single zero-dependency C++20 binary — mix and match whichever engines your assistant needs:

| Voice Workflow | Engine in `llama-voice.cpp` | Compute Target | Verified SER7 Speed | Why It Helps (Plain English) |
|---|---|---|---|---|
| **Instant Smart-Home Replies** *(lights, timers, quick answers)* | **`Kale-TTS Nano`** (`22.6 MiB` single GGUF, 10 US/UK voices) | **CPU AVX-512** (`0` VRAM) | **`40–44 ms`** (`89–99× RT`) · **`0.00%` WER** | Replies faster than a light switch without touching your GPU, leaving 100% of VRAM for your LLM. |
| **Studio Voice Cloning & Briefings** *(Jarvis persona, narration)* | **`Reverb-TTS`** (24L Qwen3) + **`HiggsDAC`** (`Q8_0` + `F16`) | **Portable Vulkan** *(or CPU)* | **`612 ms`** (`6.8–8.3× RT`) · **`65 dB` SNR** | Clone any speaker from a short clean clip with studio broadcast polish — `2.5×` faster & `7×` smaller RAM than PyTorch. |
| **Always-On Private Ears** *(wake-word follow-up, dictation)* | **`Moonshine Streaming STT`** + Sinc Resampler + Adaptive VAD | **Portable Vulkan** *(or CPU)* | **`113–409 ms`** (`30–36× RT`) · **`6/6` exact** | Turns any 48/24/16 kHz mic stream into text `1.12–1.48×` faster than `libtranscribe.so` with zero Python wrapper. |
| **Speech-Native Multimodal LLMs** *(tone & audio understanding)* | **`LFM3-Omni` Audio Encoder** (`117 MiB` selective loader) | **Portable Vulkan** *(or CPU)* | **`15.0 ms` GPU** (`278–282× RT`) | Streams 2048-dim audio tokens straight from stock `mmproj` GGUFs while skipping `366 MiB` of unused vision weights. |
| **Always-On Wake Word** *(hands-free trigger)* | **`openWakeWord`** (`4.71 MiB` single GGUF, 5 models) + `RoomNoiseFilter` | **CPU SIMD** (`0` VRAM) | **`50× RT`** (`1.6 ms/chunk`) · **`≤ 9e-6` exact** | Replaces Python + TFLite containers at `39 MB` RAM and `3.4×` faster speed while keeping the GPU 100% idle. |
| **Chatter-Gate & Voice Cloner** *(zero-Python enrollment & filtering)* | **`Sidechat`** (`37.3 MiB` GGUF) + **`Higgs Encoder`** (`316 MiB` F16 GGUF) | **CPU / Vulkan** | **`10–14 ms`** gate · **`708 ms`** WAV clone | Kills the last Python worker (`Sidechat` chatter gate) and clones any speaker WAV natively without PyTorch. |
| **Drop-In Assistant Protocols** *(Home Assistant, OpenWebUI, Realtime apps)* | **OpenAI HTTP + `/v1/realtime` WS** + **Multi-Port Wyoming** (`--wyoming-bind`) | Single C++20 process | **`18.5 ms` WS TTFA** · **`0.7 ms`** Studio DSP | One daemon replaces 4–5 containers and speaks OpenAI HTTP, Realtime WebSocket & role-scoped Wyoming ports out of the box. |

---

## What Makes This Engine Fast & Tiny (Plain English + Real Tech)

1. **Zero-Runtime Consolidation (`711 KB` Server · `627 KB` CLI):** No Python interpreter, no PyTorch wheel, no ONNX Runtime, no Node.js subprocess, and no `ffmpeg` pipes. Weights are `mmap`-loaded straight from GGUF, cutting ready RAM from `3,267 MiB` (live SER7 legacy stack) down to **`471 MB`**.
2. **In-Place KV Cache + Fused Vulkan `HiggsDAC`:** `Reverb-TTS` pre-allocates unified layer K/V caches and updates diffusion slices in place via `ggml_cpy` (**`-1.72%` strict non-overlapping ABBA win**, `-3.3%` process wall time), paired with GPU `COL2IM_1D` and fused Vulkan `Snake1D` periodic activations (`65.00 dB` SNR vs PyTorch FP32).
3. **Self-Contained `22.6 MiB` `Kale-Nano` GGUF + `0.02 ms` C++ Frontend:** `tools/convert_kale_gguf.py` packs the acoustic network, 10 US/UK voices, US/GB CMUdict lexicons, and neural `KG2P` BiGRU models into a single file — replacing a `200 ms` Node.js frontend with a `0.02 ms` zero-alloc binary search and unit-stride AVX-512 factored Cooley-Tukey RFFT/IRFFT (`600 = 25×24`, `150 = 15×10`).
4. **Native Vulkan `Moonshine` STT + Built-In Audio DSP:** Full Hann-windowed sinc resampling, adaptive energy VAD, native text normalization (`3×` fewer number/unit errors than Python), and broadcast biquad EQ + lookahead limiter run in-process in under `0.7 ms`.
5. **Selective `117 MiB` `LFM3-Omni` Bridge & Idle-Sleep VRAM Eviction:** Reads only audio + projector tensors from stock `483 MiB` `mmproj` files (`-75.8%` RAM) and supports `--idle-sleep-s` to release GPU buffers cleanly between voice turns.

---

## Full Verified A/B & ABBA Benchmarks (Quiet SER7)

> **Radical Transparency Rule:** Every number below was measured on a quiet, settled **SER7** (AMD Ryzen 7 7840HS 8C/16T AVX-512 · **AMD Radeon 780M iGPU** Mesa `RADV PHOENIX` `wave64` · Linux x64) with live voice daemons paused, exclusive GPU lock (`scripts/gpu_lock.py`), `seed=42`, neutral voice-agnostic prompts, 3-run medians, and automatic round-trip Moonshine STT verification on both native and baseline WAVs. Full receipt: [`docs/receipts/2026-12-05-ab-benchmark-report.md`](./docs/receipts/2026-12-05-ab-benchmark-report.md).

### 1. Whole-Stack Voice Assistant Consolidation (Live SER7 Jarvis Footprint)

| Metric | Legacy Multi-Daemon Stack (Live SER7) | Unified `llama-voice-server` (All 4 Engines) | Verified Win |
|---|---:|---:|---|
| **Voice Daemons / Runtimes** | 3–4 daemons (Python + PyTorch + ORT + Node + `ffmpeg`) | **1 binary (`711 KB` C++20)** | **Zero external runtimes** |
| **Ready / Idle RAM** | `3,267 MiB` (`3,070` Reverb + `162` Kale + `35` STT) | **`471.0 MB`** (all 4 engines + 13 voices) | **`6.9×` smaller ready RAM** |
| **Active Peak RAM** | `3,591 MB` (`2,939` + `477` + `176` combined) | **`706.2 MB`** (all 4 engines exercised) | **`5.1×` smaller peak RAM** |
| **Idle VRAM Policy** | `3.07 GiB` permanently pinned | **`0 Bytes`** (`--idle-sleep-s`) | **Never starves `llama.cpp`** |

### 2. Text-to-Speech A/B (`Reverb-TTS` Vulkan & `Kale-Nano` AVX-512)

| Engine & Case | Audio | Legacy Baseline (PyTorch / ORT+Node) | `llama-voice.cpp` (Native C++20) | Speedup | Round-Trip WER & Parity |
|---|---:|---:|---:|---:|---|
| **Reverb-TTS · Short 8-step** | `4.16 s` | `1,525.4 ms` (`2.71× RT`) | **`611.8 ms` (`6.8× RT`)** | **`2.49×`** | **`0.00%` WER** (`65.0 dB` DAC SNR) |
| **Reverb-TTS · Studio 12-step** | `4.11 s` | `1,873.1 ms` (`2.20× RT`) | **`753.5 ms` (`5.5× RT`)** | **`2.49×`** | **`0.00%` WER** (exact match) |
| **Reverb-TTS · Medium 8-step** | `12.76 s` | `3,528.2 ms` (`3.62× RT`) | **`1,572.7 ms` (`8.1× RT`)** | **`2.24×`** | **Exact transcript match** vs Python |
| **Reverb-TTS · Numbers/Units** | `12.08 s` | `3,824.7 ms` (`15%` WER) | **`1,464.2 ms` (`8.3× RT`, `5%` WER)** | **`2.61×`** | **`3×` fewer WER errors** vs Python |
| **Reverb-TTS · Standalone RSS** | — | `2,938.7 MB` (`3,070 MiB` systemd) | **`420.9 MB`** | **`7.0×` less** | `cos = 0.999979` · `39/39 TOKENS_EXACT` |
| **Kale-Nano · Short US (`kenzie`)** | `3.95 s` | `238.6 ms` (`200.7` Node + `37.9` ORT) | **`44.28 ms`** (`0.02 ms` C++ FE) | **`5.39×`** | **`0.00%` WER** · `89.2× RT` |
| **Kale-Nano · Short UK (`jack`)** | `3.77 s` | — | **`39.96 ms`** (`0` VRAM) | — | **`0.00%` WER** · `94.5× RT` |
| **Kale-Nano · Medium US (`kenzie`)** | `11.29 s` | `281.7 ms` (`187.9` Node + `93.9` ORT) | **`113.68 ms`** | **`2.48×`** | **Exact match** · `99.4× RT` |
| **Kale-Nano · Standalone RSS** | — | `476.5 MB` (excl. Node) | **`69–113 MB`** (`22.6 MiB` GGUF) | **`4.2–6.9×` less** | **`cos = 1.000000`** (8/8 stages, `69–97 dB`) |

### 3. Speech-to-Text (`Moonshine`), Multimodal Audio (`LFM3-Omni`) & Same-Binary ABBA

| Engine / Proof | Clip / Mode | Reference Baseline | `llama-voice.cpp` (`Vulkan0`) | Gain & Verification |
|---|---|---:|---:|---|
| **Moonshine STT · Short** | `4.0–4.2 s` (`reverb` & `kale`) | `128.0–133.1 ms` (`libtranscribe.so`) | **`112.6–114.5 ms` (`35–36× RT`)** | **`1.12–1.18×` faster** · `0.00%` WER exact |
| **Moonshine STT · Medium** | `11.3–12.8 s` (`reverb` & `kale`) | `496.8–596.4 ms` (`libtranscribe.so`) | **`370.4–408.9 ms` (`31× RT`)** | **`1.34–1.46×` faster** · `0.00%` WER exact |
| **Moonshine STT · Numbers** | `12.08 s` (`reverb_numbers`) | `586.7 ms` (`libtranscribe.so`) | **`396.9 ms` (`30.4× RT`)** | **`1.48×` faster** · **`6/6` char-exact** |
| **LFM3-Omni Audio Bridge** | `4.16 s` / `12.76 s` | `483 MiB` full `mmproj` | **`15.0 ms` / `45.2 ms` GPU (`117 MiB`)** | **`278–282× RT`** · **`-75.8%` RAM** · `cos=0.9999` |
| **ABBA · In-Place KV Cache** | Same binary (`GGML_ARIFI_REVERB_KV_INPLACE`) | `1,777.4 ± 8.1 ms` (Off) | **`1,746.9 ± 3.7 ms` (On)** | **`-1.72%` strict non-overlapping WIN** |

---

## Us vs. Legacy & Cloud Voice Stacks

| Alternative | Typical Cost / Pain Point | `ArifiLabs/llama-voice.cpp` |
|---|---|---|
| **Python + PyTorch TTS + `ffmpeg`** | ~`3.0 GB` RAM, `1.5–3.8 s` latency, spawns `ffmpeg` per call, `3 s` startup | **`421 MB`** standalone, **`612 ms`** short (`2.49×` faster), **`0.7 ms`** in-process DSP |
| **ONNX Runtime + Node.js Fast TTS** | ~`477 MB` RAM + `200 ms` Node.js subprocess overhead on every sentence | **`69–113 MB`**, **`40–44 ms`** total E2E (**`5.39×` faster**), single `22.6 MiB` GGUF |
| **Multi-Container Home Assistant Stacks** | 3–4 Docker containers (`Piper`/`Kokoro` + `Faster-Whisper` + Wyoming bridges) = `3.3+ GB` RAM | **1 binary (`711 KB`)** speaking both **Wyoming TCP** & **OpenAI HTTP** (`471 MB` ready) |
| **Cloud Voice APIs** *(ElevenLabs, OpenAI, Deepgram)* | Ongoing per-character/minute fees, `300–900 ms` network round-trip, household audio leaves home | **`$0` forever**, `40 ms` CPU / `612 ms` cloned studio voice, **100% offline & private** |

---

## Copy-Paste Launch Recipes

### 1. Unified 4-Engine Voice Assistant Server (OpenAI HTTP + Home Assistant Wyoming)
```bash
# One 711 KB server for Jarvis, Home Assistant Assist, OpenWebUI & local voice apps
./build/llama-voice-server \
  --reverb models/reverb-tts-q8_0.gguf \
  --dac models/higgs-dac-decoder-f16.gguf \
  --kale models/kale-nano.gguf \
  --stt /path/to/moonshine/model.gguf \
  --omni /path/to/mmproj-LFM3-Omni-2B-Q8_0.gguf \
  --voice narrator=/path/to/en_male_narrator_1.json \
  --http-port 8090 --wyoming-port 10200 \
  --idle-sleep-s 300
```

### 2. Instant CPU Speech (`Kale-Nano` · `40 ms` · `0` VRAM)
```bash
# One-time offline conversion (packs model + 10 US/UK voices + CMUdict + neural KG2P into 22.6 MiB)
python3 tools/convert_kale_gguf.py --src /path/to/kale-nano --out models/kale-nano.gguf

# Speak in ~40 ms on CPU AVX-512
./build/llama-voice-cli \
  --kale models/kale-nano.gguf --voice kenzie \
  --text "All systems are online and operating within normal parameters." \
  --out reply.wav
```

### 3. Studio Voice Cloning (`Reverb-TTS` + `HiggsDAC` on Vulkan)
```bash
# 8-step fast (612 ms) or 12-step studio (754 ms) with built-in zero-alloc broadcast DSP
./build/llama-voice-cli \
  --reverb models/reverb-tts-q8_0.gguf \
  --dac models/higgs-dac-decoder-f16.gguf \
  --voice /path/to/speaker_profile.json \
  --steps 8 \
  --text "Good morning. All local systems are running completely offline." \
  --out briefing.wav
```

### 4. Streaming STT (`Moonshine`) & Multimodal Audio (`LFM3-Omni`)
```bash
# CLI transcription (auto-resamples any WAV sample rate to 16 kHz + adaptive VAD)
./build/llama-voice-cli --stt /path/to/moonshine/model.gguf --in mic.wav

# CLI LFM3-Omni audio embeddings (117 MiB selective loader, 280x RT GPU)
./build/llama-voice-cli --omni /path/to/mmproj-LFM3-Omni-2B-Q8_0.gguf --in mic.wav

# OpenAI-compatible HTTP endpoints against the unified server
curl -s http://127.0.0.1:8090/v1/audio/transcriptions -H "Content-Type: audio/wav" --data-binary @mic.wav
curl -s http://127.0.0.1:8090/v1/audio/embeddings     -H "Content-Type: audio/wav" --data-binary @mic.wav
```

### 5. Always-On Wake Word (`openWakeWord`) & Native Chatter-Gate (`Sidechat`)
```bash
# One-time offline conversion: openWakeWord (4.71 MiB) & Sidechat (37.29 MiB)
python3 tools/convert_openwakeword_to_gguf.py --models-dir /path/to/openwakeword/models --out models/openwakeword.gguf
python3 tools/convert_sidechat_to_gguf.py     --model-dir  /path/to/sidechat            --out models/sidechat.gguf

# Single unified multi-port Wyoming + OpenAI HTTP + Realtime WS daemon (zero Python!)
./build/llama-voice-server \
  --reverb models/reverb-tts-f16.gguf --dac models/higgs-dac-decoder-f32.gguf --voice speaker=/path/to/speaker.voice \
  --kale models/kale-nano.gguf \
  --stt /path/to/moonshine/model.gguf --chatter-gate-model models/sidechat.gguf \
  --wake models/openwakeword.gguf \
  --wyoming-bind reverb=127.0.0.1:10207 --wyoming-bind kale=127.0.0.1:10206 \
  --wyoming-bind stt=127.0.0.1:10301    --wyoming-bind wake=127.0.0.1:10400 \
  --http-port 8090 --idle-sleep-s 300
```

### 6. Native Zero-Python Voice Cloning (`Higgs Audio V2` Encoder GGUF)
```bash
# One-time offline conversion of the Higgs encoder (316 MiB F16 GGUF)
python3 tools/convert_higgs_encoder_gguf.py --codec-dir /path/to/higgs-codec --out models/higgs-codec-encoder-f16.gguf

# Enroll any 3-10s WAV directly into .voice in ~708 ms on Vulkan (or omit --clone-text and pass --stt to auto-transcribe!)
./build/llama-voice-cli \
  --clone-encoder models/higgs-codec-encoder-f16.gguf \
  --clone-wav reference.wav --stt /path/to/moonshine/model.gguf \
  --out my_voice.voice

# Or one-shot clone-and-speak with zero intermediate files
./build/llama-voice-cli \
  --reverb models/reverb-tts-f16.gguf --dac models/higgs-dac-decoder-f32.gguf \
  --clone-encoder models/higgs-codec-encoder-f16.gguf --clone-wav reference.wav --stt /path/to/moonshine/model.gguf \
  --text "Hello! This voice was cloned and spoken in pure C++20." --out cloned_reply.wav
```

---

## Building from Source (Linux x64 & Windows x64 · Vulkan + AVX2/AVX-512)

```bash
git clone https://github.com/ArifiLabs/llama-voice.cpp.git
cd llama-voice.cpp

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_VOICE_VULKAN=ON
cmake --build build -j$(nproc)

# Run all 14 native parity, DSP, STFT, streaming, vocoder, TTS, STT, Omni, Wake-Word, Sidechat, Cloner & WebSocket suites
ctest --test-dir build --output-on-failure
```

*(Prebuilt Linux x64 Vulkan binaries are published on the [Releases page](https://github.com/ArifiLabs/llama-voice.cpp/releases). Cross-platform Winsock2/MSVC portability is built into `main` ahead of the next tagged release.)*

---

## Engineering Docs & Verified Receipts

- **[R-007 Full 4-Engine A/B & ABBA Benchmark Report](./docs/receipts/2026-12-05-ab-benchmark-report.md)** — Quiet SER7 head-to-head vs Python PyTorch, ORT+Node, `libtranscribe.so` & live Jarvis RAM
- **[Architecture Blueprint](./ARCHITECTURE.md)** — Zero-dependency C++20 graph architecture, GGUF schemas, Vulkan kernels & Wyoming/HTTP protocols
- **[Tooling & Benchmarking Methodology](./docs/TOOLING-AND-METHODOLOGY.md)** — GPU lock, ABBA kill-switches, SNR/WER parity gates & receipt discipline
- **[Phase 1 Receipt: Reverb-TTS + HiggsDAC Vulkan](./docs/receipts/2026-12-05-phase1-reverb-e2e-vulkan.md)**
- **[Phase 2 Receipt: Moonshine Streaming STT Vulkan](./docs/receipts/2026-12-05-phase2-moonshine-stt-vulkan.md)**
- **[Phase 3 Receipt: Kale-Nano + LFM3-Omni + Unified 4-in-1 Server](./docs/receipts/2026-12-05-phase3-kale-omni-unified-engine.md)**

---

## License & Credits

MIT License (see [`LICENSE`](./LICENSE)). Built on top of [`ggml`](https://github.com/ggml-org/ggml) and ArifiLabs' portable `ggml-vulkan` RDNA3 optimizations from [`ArifiLabs/llama.cpp`](https://github.com/ArifiLabs/llama.cpp).
