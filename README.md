<p align="center">
  <img src="./docs/assets/arifi-llamavoice-hero.png" alt="ArifiLabs llama-voice.cpp — Unified Native C++20 Voice AI Engine" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama-voice.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama-voice.cpp?color=ff7a00&label=Release" alt="Release v0.4.2" /></a>
  <img src="https://img.shields.io/badge/Binary-2.4%20MB%20C%2B%2B20-10b981" alt="2.4 MB C++20" />
  <img src="https://img.shields.io/badge/Backends-Vulkan%20%2B%20CUDA%20%2B%20Metal%20%2B%20AVX--512-0ea5e9" alt="Vulkan + CUDA + Metal + AVX-512" />
  <a href="https://github.com/ArifiLabs/llama-voice.cpp/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/ArifiLabs/llama-voice.cpp/ci.yml?label=CI" alt="CI Linux + Windows Vulkan + macOS Metal" /></a>
  <img src="https://img.shields.io/badge/Protocols-Web%20UI%20%7C%20OpenAI%20HTTP%2FWS%20%7C%20Wyoming-8b5cf6" alt="Web Console + OpenAI HTTP + Realtime WS + Home Assistant Wyoming" />
  <img src="https://img.shields.io/badge/Parity-0.00%25%20WER%20%C2%B7%2021%2F21%20ctest-22c55e" alt="0.00% WER · 21/21 ctest" />
</p>

---

## The 10-Second Version

Running a private local voice assistant (Home Assistant, a Jarvis-style home setup, or an offline voice app) usually means babysitting **four to six separate Python, PyTorch, ONNX Runtime, Node.js, and `ffmpeg` daemons** eating **`3.3–3.6 GB` of RAM** forever — or paying per-minute cloud voice APIs.

**`llama-voice.cpp` replaces the entire voice stack with ONE `2.4 MB` pure C++20 binary (`1.8 MB` CLI)** — **zero Python, zero PyTorch, zero ONNX Runtime, zero Node.js, zero `ffmpeg`, zero subprocesses** in the hot path — built on the same portable **`ggml-vulkan` / `ggml-cuda` / `ggml-metal`** + **AVX-512/AVX2/NEON** foundation as sister project [`ArifiLabs/llama.cpp`](https://github.com/ArifiLabs/llama.cpp):

- **Engine #13: Native `Ceva-IP/DPDFNet` 8/16/48 kHz HR Speech Enhancer (`v0.4.2`, `0` VRAM, `4.74×–7.44×` faster than ONNX Runtime)** → Pure C++20 **`Pack16` Broadcast-VNNI512** (`_mm512_dpbusd_epi32` with zero horizontal reductions, AVX2/NEON fallbacks) + **`2.42–4.19 MiB`** Apache-2.0 `Q8_0` GGUFs (`3.3×–3.5×` smaller than ONNX): **`183.7× RT`** `baseline`, **`76.0× RT`** `dpdfnet2`, **`35.3× RT`** `48 kHz HR` studio audio (`131–134 dB` F32 / `40.7–45.8 dB` Q8_0 ORT parity)! Coupled live into `DPDFNet → Silero VAD → Moonshine` Wyoming streaming for **`67.8 ms` EOS (`4.84×` faster than GPU Inworld)**, **`-42.5%` lower noisy WER (`4.6%` vs `8.0%`)**, **`-226 MB` RAM**, **`+75%` more noisy Stage-2 wake recoveries (`0%` FA)**, and full-band **`POST /v1/audio/denoise`**!
- **Stage-2 Multi-Factor Wake Shield & Context-Aware `ChatterGate` (`25 ms`)** → Pairs always-on `openWakeWord` (`50× RT`, `0` VRAM) with **`--wake-verify`** (`POST /v1/wake/verify`): **`24.3 ms`** WeSpeaker owner verification (+ **`DPDFNet` noisy fallback**), **`25.4 ms`** TTS **self-voice hard-block** (`--wake-block-speaker` / `*_self`, blocks even at `0.999` Stage-1 peak), **`25.6 ms`** owner playback barge-in vs **`26.9 ms`** non-owner reject, plus GPU Moonshine token confidence (`avg_logprob`) to drop weak-wake hallucinations!
- **Zero-Python One-Command Setup + Embedded Web Voice Console (`GET /`)** → Pull **11 verified MIT/Apache-2.0 pre-converted GGUFs** straight from [Hugging Face](https://huggingface.co/angeloarifi/llama-voice-gguf) with **`llama-voice-cli --download starter-pack`** (built-in SHA-256 verification, now including `dpdfnet2`!), launch `llama-voice-server`, and open **`http://127.0.0.1:10208/`** for a built-in dark Web Console with **5-Step Guided Voice ID Training**, **Live Voice-to-Voice Chat**, **69-Voice TTS Studio**, and **Transcribe & Diarize**.
- **All-in-One Single-PID Voice Assistant (`2.4 MB`, 13 Native Engines)** → **`447.5 MB` active RAM** running live TTS, STT, coupled `0`-VRAM `DPDFNet` denoiser, neural VAD, speaker biometrics, Stage-2 wake shield, chatter-gate & full-duplex `/v1/realtime` WS across **5 ports simultaneously** sharing **1 GPU context** (**`7.3×` less active RAM**) with **fine-grained per-engine lazy GPU wake (`196 ms`)** & **`0` idle VRAM**.
- **Native `Silero VAD v5` (`1.18 MiB`, `0` VRAM) + Guided Biometric Voice ID (`Wespeaker`, `12.7 MiB`)** → **`207–211× RT`** neural VAD (`max_abs_err = 6.9e-6` vs ORT, zero false barge-in on loud noise) paired with Face-ID-style **5-step guided voice enrollment**, outlier rejection, impostor margin gate, `.speaker` persistence (`--speaker-dir`, zero raw audio saved), and live speaker-aware attribution across `/v1/realtime`, HTTP STT & Home Assistant Wyoming!
- **Native `Kokoro-82M` Multilingual TTS (54 Voices, Single `216 MiB` GGUF)** → Pure C++20/ggml (`Vulkan` / `CUDA` / `Metal` / `CPU`) with **clause-pipelined streaming (`373 ms` TTFA)** + built-in **zero-dep US/GB English + French, Spanish, Italian & Brazilian Portuguese G2P** (**`0.00%` exact Whisper WER** on EN/FR/ES), **`10.0–10.2× RT` on Radeon 780M `Vulkan0`** (`2.1×` faster than ORT CPU), exact `67,800/67,800` frame parity.
- **Studio Voice Cloning (`Reverb-TTS` + `HiggsDAC`) & `40 ms` CPU Replies (`Kale-Nano`)** → **`323 ms` progressive TTFA**, **`612 ms`** 8-step (`6.8× RT`, `2.49×` faster than PyTorch), **`161.1 ms` FP32 HiggsDAC** (`27.0× RT`, `65.00 dB` SNR), plus **`40.0–44.3 ms`** `Kale-Nano` (`89–99× RT`, `0` VRAM, `22.6 MiB` GGUF).
- **Private Streaming & Long-Form Ears (`Moonshine` + `Whisper` `Q5_0`/`Q8_0`) + O(1) `93.1 ms` Streaming Denoiser** → **`63.7 ms`** `Moonshine` EOS (+ GPU `avg_logprob` confidence), **`57.4 ms` (`59.2× RT`)** `Whisper Q5_0` (`36.9 MiB`, 99 languages, `239× RT` long-form SRT/VTT), **`93.1 ms` O(1) EOS** `Inworld Voice Isolator` (`r = 1.000000`, `SNR = 169.3 dB`), **`50× RT`** `openWakeWord`, **`10 ms`** `Sidechat`, **`280× RT`** `LFM3-Omni` (`117 MiB`), and **zero-dep WAV/FLAC/MP3/Ogg-Opus** + **`210.3 ms` Voice-to-Voice TTFA** (`--llm-url`).

<p align="center">
  <img src="./docs/assets/arifi-llamavoice-x-card.png" alt="ArifiLabs llama-voice.cpp v0.4.1 Verified 12-Engine SER7 A/B & Single-PID Scorecard" width="100%" />
</p>

---

## Meet the Llama Siblings (Brain + Voice on One Mini-PC)

<p align="center">
  <img src="./docs/assets/llama-siblings-duo.png" alt="ArifiLabs Brother Llama (llama.cpp) and Sister Llama (llama-voice.cpp)" width="420" />
</p>

- **Brother Llama ([`ArifiLabs/llama.cpp`](https://github.com/ArifiLabs/llama.cpp))** is the **thinking brain** — running 4B to 763B LLMs on portable Vulkan.
- **Sister Llama (`ArifiLabs/llama-voice.cpp`)** is the **ears & voice** — always-on wake word + 25 ms Stage-2 self-voice shield, native Silero VAD v5, 5-step Guided Voice ID, O(1) streaming noise isolation, Moonshine & 99-language Whisper STT, 40 ms CPU replies, Kokoro multilingual TTS, zero-Python voice cloning, embedded Web Voice Console, and `/v1/realtime` WebSocket in one `2.4 MB` binary.
- Together, they turn a single consumer AMD mini-PC (like a Radeon 780M / 890M box) into a completely private, zero-cloud Jarvis or Home Assistant hub — sharing tuned `ggml-vulkan` kernels and GPU-only `--idle-sleep-s` memory management.

---

## Built for Real Local Voice Assistants (At a Glance)

Everything below runs inside a single zero-dependency C++20 binary — mix and match whichever engines your assistant needs:

| Voice Workflow | Engine in `llama-voice.cpp` | Compute Target | Verified SER7 Speed | Why It Helps (Plain English) |
|---|---|---|---|---|
| **Multilingual Studio TTS** *(54 voices across 9 languages)* | **`Kokoro-82M`** (`216 MiB` single GGUF, Apache-2.0) | **Vulkan / CUDA / Metal / CPU** | **`286 ms` (`10.2× RT`)** · **`373 ms` TTFA** | Packs 54 voices + EN/FR/ES/IT/PT-BR pure C++20 G2P + streaming into one GGUF; `2.1×` faster than ORT CPU with `0.00%` EN/FR/ES WER. |
| **Instant Smart-Home Replies** *(lights, timers, quick answers)* | **`Kale-TTS Nano`** (`22.6 MiB` single GGUF, 10 US/UK voices) | **CPU AVX-512** (`0` VRAM) | **`40–44 ms`** (`89–99× RT`) · **`0.00%` WER** | Replies faster than a light switch without touching your GPU, leaving 100% of VRAM for your LLM. |
| **Studio Voice Cloning & Briefings** *(Jarvis persona, narration)* | **`Reverb-TTS`** (24L Qwen3) + **`HiggsDAC`** (`Q8_0` + `F16`) | **Vulkan / CUDA / Metal / CPU** | **`323 ms` TTFA** · **`612 ms` (`6.8–8.3× RT`)** | Clone any speaker from a short clean clip with studio broadcast polish — `2.5×` faster & `7×` smaller RAM than PyTorch. |
| **Always-On Private Ears** *(wake-word follow-up, long-form SRT/VTT)* | **`Moonshine Streaming`** & **`OpenAI Whisper`** (`F16`/`Q8_0`/`Q5_0`) | **Vulkan / CUDA / Metal / CPU** | **`63.7 ms` Moonshine** · **`57.4 ms` Whisper Q5 (`59× RT`)** | Auto-detects Moonshine (+ GPU `avg_logprob`) or Whisper GGUF via `--stt`; 99 langs, `>30s` VAD long-form (`239× RT`), SRT/VTT, `0.00%` WER. |
| **Neural VAD & Guided Voice ID** *(noise-immune barge-in & who spoke)* | **`Silero VAD v5`** (`1.18 MiB`) + **`Wespeaker ResNet34-LM`** (`12.7 MiB`) | **CPU SIMD + GPU** | **`207× RT` VAD** · **`44.4 ms` verify** | Zero noise false triggers (`6.9e-6` vs ORT), 5-step Web Voice ID enrollment wizard, outlier/impostor gate & live speaker diarization (`cos=0.999994`). |
| **Studio & Real-Time Speech Enhancer** *(8/16/48 kHz HR, TV/kitchen noise)* | **`Ceva-IP DPDFNet`** (`2.4–4.2 MiB` Apache-2.0) + **`VoiceIsolator v1`** | **CPU AVX-512 VNNI** (`0` VRAM) | **`184× RT` / `76× RT` / `35× RT` (48k)** · **`67.8 ms` Wyo EOS** | **`4.74×–7.44×` faster than ORT**; coupled `DPDFNet → Silero VAD → Moonshine` cuts EOS **`4.84×`**, WER **`-42.5%`**, RAM **`-226 MB`**! |
| **Stage-2 Wake Shield & Self-Block** *(zero self-wakes & noisy barge-in)* | **`openWakeWord`** + **Stage-2 Wake Gate (`DPDFNet` fallback)** | **CPU SIMD + GPU** | **`25.4 ms` self-block** · **`+75%` noisy wake recovery** | Blocks assistant TTS self-wakes even at `0.999`, recovers noisy kitchen wakes via `DPDFNet` (`0%` false accepts on 15s TV clips). |
| **Speech-Native Multimodal LLMs** *(tone & audio understanding)* | **`LFM3-Omni` Audio Encoder** (`117 MiB` selective loader) | **Vulkan / CUDA / Metal / CPU** | **`15.0 ms` GPU** (`278–282× RT`) | Streams 2048-dim audio tokens straight from stock `mmproj` GGUFs while skipping `366 MiB` of unused vision weights. |
| **Chatter-Gate & Voice Cloner** *(zero-Python enrollment & filtering)* | **`Sidechat`** (`37.3 MiB` GGUF) + **`Higgs Encoder`** (`316 MiB` F16 GGUF) | **CPU / Vulkan** | **`10–14 ms`** gate · **`708 ms`** WAV clone | Context-aware `ChatterGate` (wake + SNR + Moonshine confidence) kills TV hallucinations; clones any speaker WAV natively without PyTorch. |
| **Drop-In Hub & Protocols** *(Browser, Home Assistant, OpenWebUI, Realtime)* | **Embedded Web Console (`GET /`) + OpenAI HTTP/WS + Multi-Port Wyoming** | Single `2.4 MB` C++20 PID | **`18.5 ms` WS TTFA** · **`196 ms` lazy wake** | One daemon replaces 4–5 containers with built-in Web Console, `--download starter-pack`, Docker/CUDA/HA Add-on & `0` idle VRAM. |

---

## What Makes This Engine Fast & Tiny (Plain English + Real Tech)

1. **Zero-Runtime Single-PID Consolidation (`2.4 MB` Server · `1.8 MB` CLI):** Hosts **13 native C++20/ggml audio engines** + an embedded `37.5 KB` Web Voice Console (`GET /`), OpenAI HTTP, RFC 6455 `/v1/realtime` WebSocket, and repeatable multi-port Wyoming TCP (`--wyoming-bind`) with zero Python, PyTorch, ONNX Runtime, TFLite, Node.js, `ffmpeg`, or subprocesses — sharing **one unified GPU context** (`CUDA → Vulkan → Metal → CPU`) with **per-engine lazy GPU wake (`196 ms`)** and **`0` idle VRAM**.
2. **`Pack16` Broadcast-VNNI512 `DPDFNet` + Coupled Streaming + 25 ms Stage-2 Wake Shield (`v0.4.1–v0.4.2`):** Packs `Ceva-IP/DPDFNet` (`8`/`16`/`48 kHz HR`) into `2.42–4.19 MiB` `Q8_0` GGUFs with zero-hsum `Pack16` Broadcast-VNNI512 (`4.74×–7.44×` faster than ORT, `0` VRAM) and couples it live into `DPDFNet → Silero VAD → Moonshine` streaming (**`67.8 ms` EOS**, `-42.5%` WER) plus `DPDFNet`-assisted Stage-2 Wake Shield (`+75%` noisy wake recovery, `25.4 ms` self-voice hard-block even at `0.999`), native `Silero VAD v5/v6.3` (`207× RT`), and a 5-step Web Voice ID Training Wizard.
3. **In-Place KV Cache + Zero-Transpose FP32 `HiggsDAC` + Pipelined Clause Streaming:** `Reverb-TTS` pairs pre-allocated in-place K/V caches (`-1.72%` ABBA win), GPU `log_softmax`+`argmax` sampler (`-6.6/-15.8 ms`), and dual-bucket FlashAttention warmup (`-195 ms` cold stall) with FP32 zero-transpose `LC-GEMM` `HiggsDAC` (`175.5 → 161.1 ms` = **`-14.4 ms` ABBA win**, bit-exact **`65.00 dB` SNR**) and producer-consumer clause pipelining (**`323.2 ms` HTTP / `549.7 ms` Wyoming TTFA**), plus **`Kokoro-82M`** clause streaming (`373 ms` TTFA) & pure C++20 EN/FR/ES/IT/PT-BR G2P (`0.00%` WER).
4. **Self-Contained `22.6 MiB` `Kale-Nano` GGUF + O(1) `93.1 ms` Streaming `VoiceIsolator`:** Packs `Kale-Nano`'s acoustic net, 10 US/UK voices, CMUdict, and neural `KG2P` into one file (`40–44 ms`, `89–99× RT`, `0` VRAM), and runs incremental Stage-2 band heads + 2048-pt iFFT + 48→16 kHz resampling inside `VoiceIsolator::process_stream_frames()` (**`93.1 ms` EOS**, `36.1×` lower than subprocess worker, `r=1.000000`, `169.3 dB` SNR).
5. **Selective `117 MiB` `LFM3-Omni` Bridge & Zero-Python Hugging Face Distribution:** Reads only audio + projector tensors from stock `483 MiB` `mmproj` files (`-75.8%` RAM, `280× RT` GPU), pulls **11 verified MIT/Apache-2.0 GGUFs** straight from Hugging Face via `llama-voice-cli --download starter-pack` (pure C++20 SHA-256), and evicts GPU weights cleanly to **`0` VRAM** under `--idle-sleep-s` while CPU engines (`DPDFNet`, `Silero VAD`, `openWakeWord`, `Kale-Nano`) stay hot 24/7.

---

## Full Verified A/B, ABBA & Single-PID Benchmarks (SER7)

> **Radical Transparency Rule:** Every number below was measured on **SER7** (AMD Ryzen 7 7840HS 8C/16T AVX-512 · **AMD Radeon 780M iGPU** Mesa `RADV PHOENIX` `wave64` · Linux x64) with exclusive GPU lock (`scripts/gpu_lock.py`), `seed=42`, neutral voice-agnostic prompts, multi-run medians, strict same-binary ABBA kill-switches, adversarial wake & noisy-room verification, and automatic round-trip STT verification (**`21/21` ctest green** on Linux x64 Vulkan, Windows x64 Vulkan & macOS `arm64` Metal). Full receipts: **[`v0.4.2` DPDFNet & Coupled Streaming Report](./docs/receipts/2026-12-07-v0.4.2-dpdfnet-benchmark-report.md)** · **[`v0.4.0` 12-Engine Report](./docs/receipts/2026-12-06-v0.4.0-benchmark-report.md)** · **[Changelog](./CHANGELOG.md)** · **[`v0.3.0` Report](./docs/receipts/2026-12-06-v0.3.0-benchmark-report.md)**.

### 1. Whole-Stack Voice Assistant Consolidation (Live SER7 Jarvis Footprint)

| Metric | Legacy Multi-Daemon Stack (Python/PyTorch/ORT/TFLite/Node/`ffmpeg`) | Unified `llama-voice-server v0.4.2` (13 Engines · 8 Live + 79 Voices, 5 Ports) | Verified Win |
|---|---:|---:|---|
| **Voice Daemons / Subprocesses** | 4–5 daemons + Node.js, `ffmpeg`, `inworld-worker` | **1 single PID (`2.4 MB` binary), 0 subprocesses** | **100% zero-Python / zero-subprocess** |
| **Active / Ready RAM** | `3,267 MiB` (`3,070` Reverb + `162` Kale + `35` STT) | **`447.5 MB` active** (`~25 MiB` idle-sleep) | **`7.3×` smaller active RAM** |
| **Coupled Wyoming STT EOS** | `328.3 ms` (`Inworld 0.35` GPU batch, `565.7 MB` RSS) | **`67.8 ms`** (`DPDFNet2 0.50 + Silero VAD + Moonshine`, `339.8 MB` RSS, `0` VRAM) | **`4.84×` faster EOS · `-42.5%` WER · `-226 MB` RAM** |
| **Idle VRAM Policy** | `3.07 GiB` permanently pinned | **`0 Bytes`** (`196 ms` per-engine wake; CPU engines hot 24/7) | **Never starves `llama.cpp`** |

#### Transparent Memory, VRAM & 24/7 CPU Breakdown (What "0 MB VRAM" vs Real Host RAM Actually Means)

To avoid any ambiguity between GPU VRAM, steady host CPU RAM (`VmRSS`), and brief startup staging peaks (`VmHWM`), here are exact Linux `/proc/<pid>/status` + GPU VRAM measurements on SER7:

| Deployment Mode / Component | GPU VRAM | Steady Host RAM (`VmRSS`) | Startup Peak (`VmHWM`) | 24/7 Idle Wake CPU | Notes |
|---|---:|---:|---:|---:|---|
| **CPU-Only / Always-On Engines** (`DPDFNet8`, `Silero VAD v6.3`, `openWakeWord`, `MMSE-LSA`, `Dereverb`, `AEC`, `Beamformer`, `Kale-TTS`) | **`0 MB`** | **`~35–75 MiB`** (`15–30 MiB` anon, read-only `mmap`) | `~85–120 MB` | **`~3–5%` of 1 core** (`DPDFNet8 OPT4` + `VAD 8.2×` + `OWW BF16+SilenceCache`) | Never allocates GPU memory; stays hot 24/7 while leaving 100% of VRAM for your LLM. |
| **Unified Multi-Engine Server (`--idle-sleep-s 300`, Idle)** | **`0 MB`** | **`~130–160 MiB`** (`~25 MiB` anon) | `~522 MB` (brief boot upload) | **`~3–5%` of 1 core** | GPU models evict to `0 MB` VRAM after idle timeout; `mallopt(128 KB)` + `malloc_trim(0)` + read-only `mmap` keep anonymous RSS tiny; lazy GPU wake takes `196 ms`. |
| **Unified 8-Engine Hub (`--idle-sleep-s 0 --lazy-kokoro`, Always-Hot Production)** | **`~0.9–1.0 GB`** (`90.7 MiB` shared scratch) | **`~163 MiB`** (**`29.3 MiB` anon!**) | **`~522 MB`** (`-132..-204 MB` vs `rc13`) | **`~3–5%` of 1 core** | Keeps `Reverb Q8_0`, `HiggsDAC F16`, `Moonshine Q5_0`, and `WeSpeaker F16` hot on GPU sharing ONE `90.7 MiB` `gallocr` scratch buffer; all `54` Kokoro voices stay indexed (`0` idle RAM/VRAM) via metadata-only `peek_voices()` and auto-evict after `--lazy-idle-s` (`300 s`). |

### 2. Text-to-Speech & Native Voice Cloning A/B (`Kokoro-82M`, `Reverb-TTS`, `HiggsDAC`, `Kale-Nano`)

| Engine & Case | Audio | Legacy Baseline (PyTorch / ORT+Node) | `llama-voice.cpp v0.4.1` (Native C++20) | Speedup | Round-Trip WER & Parity |
|---|---:|---:|---:|---:|---|
| **Kokoro-82M · 54 Voices + EN/FR/ES G2P** | `2.83–4.67 s` | `603.0 ms` ORT CPU · EN-only G2P | **`286.4 ms` (`10.0–10.2× RT`)** · **`373 ms` TTFA** | **`2.1×`** | **Exact `67800/67800`** · **`0.00%` EN/FR/ES WER** |
| **Reverb-TTS · Progressive / Pipelined TTFA** | `4.95–6.65 s` | `~1,840 ms` sequential TTFA | **`323.2 ms` HTTP PCM · `549.7 ms` Wyo** | **`3.3–5.7×` TTFA** | **Progressive first-clause + producer-consumer** |
| **Reverb-TTS · Short 8-step** | `4.16 s` | `1,525.4 ms` (`2.71× RT`) | **`611.8 ms` (`6.8× RT`)** | **`2.49×`** | **`0.00%` WER** (`65.00 dB` DAC SNR) |
| **Reverb-TTS · Studio 12-step** | `4.11 s` | `1,873.1 ms` (`2.20× RT`) | **`753.5 ms` (`5.5× RT`)** | **`2.49×`** | **`0.00%` WER** (exact match) |
| **Reverb-TTS · Medium / Numbers 8-step** | `12.1–12.8 s` | `3,528–3,825 ms` (`15%` num WER) | **`1,464–1,573 ms` (`8.1–8.3× RT`)** | **`2.24–2.61×`** | **`3×` fewer number WER errors** (`5%`) |
| **Reverb-TTS · Standalone RSS** | — | `2,938.7 MB` (`3,070 MiB` systemd) | **`420.9 MB`** | **`7.0×` less** | `cos = 0.999979` · `39/39 TOKENS_EXACT` |
| **Higgs Audio V2 Cloner (WAV → `.voice`)** | `3–10 s` ref | Python + PyTorch enrollment script | **`708 ms` Vulkan0** (`414 MB` RSS) | **Zero Python** | **`95.8%` F16 / `98.6%` F32 CB0** · `0.00%` WER |
| **Kale-Nano · Short US / UK (`0` VRAM)** | `3.8–4.0 s` | `238.6 ms` (`200.7` Node + `37.9` ORT) | **`40.0–44.3 ms`** (`0.02 ms` C++ FE) | **`5.39×`** | **`89–99× RT`** · **`0.00%` WER** · `18.5 ms` WS TTFA |
| **Kale-Nano · Medium US & Standalone RSS** | `11.29 s` | `281.7 ms` · `476.5 MB` (excl. Node) | **`113.7 ms` (`99.4× RT`)** · **`69–113 MB`** | **`2.48×` / `4.2–6.9×`** | **`cos = 1.000000`** (8/8 stages, `22.6 MiB` GGUF) |

### 3. `DPDFNet` 8/16/48 kHz Speech Enhancement, Stage-2 Wake Shield, Silero VAD, STT, `LFM3-Omni` & Same-Binary ABBA

| Engine / Proof | Clip / Mode | Reference Baseline | `llama-voice.cpp v0.4.2` | Gain & Verification |
|---|---|---:|---:|---|
| **DPDFNet `baseline` / `dpdfnet2` (16 kHz, 0 VRAM)** | `10.0 s`, 1-thread CPU | ORT `1.32.0`: `332.2` / `771.8 ms` | **`44.6 ms` (`183.7× RT`) / `121.5 ms` (`76.0× RT`)** | **`7.44×` / `6.35×` vs ORT** · `2.42–2.79 MiB` · `r=0.99999` |
| **DPDFNet `dpdfnet2` / `dpdfnet8` 48 kHz HR (0 VRAM)** | `10.0 s` 48 kHz, 1-thread CPU | ORT `1.32.0`: `1,158.6` / `3,238.1 ms` | **`244.5 ms` (`35.3× RT`) / `607.5 ms` (`15.4× RT`)** | **`4.74×` / `5.33×` vs ORT** · `3.08–4.19 MiB` · `131.9 dB` F32 |
| **ABBA · `DPDFNet` `Pack16` Broadcast-VNNI512** | Same binary (`GGML_ARIFI_DPDFNET_*`) | AVX-512F `612–3,414 ms` / RowQ8 `182–979 ms` | **`121.1–609.7 ms`** (`Pack16+C8`, zero hsum) | **`4.03×–5.60×` ladder** · **`1.40×–1.61×` strict ABBA WIN** |
| **Coupled Wyoming STT (`DPDFNet2 0.50 + VAD + Moonshine`)** | 5 noisy scenarios + 15 s timeout | Inworld GPU `0.35`: `328.3 ms` EOS · `8.0%` WER | **`67.8 ms` RT-EOS · `4.6%` WER · `339.8 MB` RSS** | **`4.84×` faster EOS** · **`-42.5%` WER** · **`77.8×` 15 s timeout** |
| **Stage-2 Wake Gate & Self-Voice Shield** | Owner / Noisy Fan / Self-TTS | Stage-1 `openWakeWord` only | **`24.3 ms` owner · `25.4 ms` block · `+75%` noisy** | **Blocks self-TTS at `0.999` · `DPDFNet` fallback (`0%` FA)** |
| **Native `Silero VAD v5` (`1.18 MiB`, 0 VRAM)** | 512-sample chunks (CPU SIMD) | RMS energy / Python ORT | **`0.151 ms/chunk` (`207–211× RT`)** | **`max_abs_err=6.9e-6` vs ORT · 0 noise triggers** |
| **Guided 5-Step Voice ID (`ResNet34-LM`)** | `3.75 s` (`12.7 MiB` F16 GGUF) | `voxceleb_resnet34_LM.onnx` ORT | **`44.4 ms` live verify (`48.5 ms` infer)** | **`cos=0.999994` · outlier & impostor rejected** |
| **Inworld Voice Isolator v1 (O(1) Streaming)** | `realtime.gguf` (16-fr chunks) | `3,364 ms` (`113.9 ms` v0.3) | **`93.1 ms` EOS (`dec=5.0 ms` O(1))** | **`36.1×` lower EOS** · `r=1.000000` · `169.3 dB` SNR |
| **Moonshine Streaming STT + Confidence** | Short / Medium EOS | `125.5 ms` med tail (`128–596 ms` batch) | **`63.7 ms` EOS** (`12.0` / `18.4 ms` tail) + GPU `avg_logprob` | **`6.8×` med tail** · drops weak hallucinations · `0%` WER |
| **OpenAI Whisper STT (`Q5_0` / `Q8_0` / `F16`)** | `3.40 s` / `34.8 s` long-form | `75.4 MiB` F16 (`64.8 ms`) | **`57.4 ms` Q5 (`59.2× RT`, `36.9 MiB`)** · **`145.7 ms` Q8 long (`239× RT`)** | **`-51%` size** · **`0.00%` WER** · SRT/VTT/JSON |
| **Full-Duplex `/v1/realtime` Voice-to-Voice** | Whisper `Q8_0` → `--llm-url` SSE → Kale | Cloud Realtime API (`400–900 ms`) | **`210.3 ms` E2E TTFA** + Silero VAD barge-in | **Speaker-aware `[Speaker: Name]` + 0 cloud** |
| **Zero-Dep Audio Codecs (WAV/FLAC/MP3/Opus)** | Pure C++20 I/O (`0` `ffmpeg`) | External `ffmpeg` subprocess | **RFC 9639 FLAC (`2.36×`, `max_err=0`)** | **MP3 / Opus / FLAC `0.00%` Whisper round-trip** |
| **openWakeWord + Context-Aware Sidechat** | CPU SIMD (`0` VRAM) | Python TFLite + Python ORT | **`1.6 ms/chunk` (`50× RT`)** · **`9.8–15.8 ms`** | **`3.4×` faster wake** · SNR/prob `ChatterGate` |
| **LFM3-Omni Audio Bridge (`Vulkan0`)** | `4.16 s` / `12.76 s` | `483 MiB` full `mmproj` | **`15.0 ms` / `45.2 ms` GPU (`117 MiB`)** | **`278–282× RT`** · **`-75.8%` RAM** · `cos=0.9999` |
| **ABBA · `HiggsDAC` FP32 `LC-GEMM`** | Same binary (`GGML_ARIFI_DAC_LC_GEMM`) | `175.5 ms` (Off) | **`161.1 ms` (`27.0× RT`, On)** | **`-14.4 ms` (`-8.2%`) WIN** · exact **`65.00 dB` SNR** |
| **ABBA · Reverb GPU Sampler & In-Place KV** | Same binary (`GGML_ARIFI_REVERB_*`) | CPU readback / `1,777.4 ± 8.1 ms` | **GPU sampler / `1,746.9 ± 3.7 ms`** | **`-6.6/-15.8 ms`** sampler · **`-1.72%`** strict KV WIN |

---

## Us vs. Legacy & Cloud Voice Stacks

| Alternative | Typical Cost / Pain Point | `ArifiLabs/llama-voice.cpp v0.4.2` |
|---|---|---|
| **Python + PyTorch TTS + `ffmpeg`** | ~`3.0 GB` RAM, `1.5–3.8 s` latency, spawns `ffmpeg` per call, `3 s` startup | **`421 MB`** standalone, **`323 ms` progressive TTFA / `286 ms` Kokoro (54 voices)**, **`0.7 ms`** in-process DSP |
| **ONNX Runtime + Node.js Fast TTS** | ~`477 MB` RAM + `200 ms` Node.js subprocess overhead on every sentence | **`69–113 MB`**, **`40–44 ms`** total E2E (**`5.39×` faster**), **`18.5 ms` WS TTFA**, single `22.6 MiB` GGUF |
| **Multi-Container Home Assistant Stacks** | 4–5 containers (`Piper`/`Kokoro` + `Whisper` + `openWakeWord` + `Sidechat` + denoiser) = `3.6 GB` peak | **1 PID (`2.4 MB` binary)** + embedded Web Console + **25 ms Stage-2 Wake Shield** (`665–704 MB` peak, `0` idle VRAM) |
| **Cloud Voice APIs** *(ElevenLabs, OpenAI, Deepgram)* | Ongoing per-character/minute fees, `300–900 ms` network round-trip, household audio leaves home | **`$0` forever**, `40 ms` CPU / `210 ms` V2V TTFA, **99-lang Whisper + Moonshine + Voice ID**, **100% offline & private** |

---

## Copy-Paste Launch Recipes

### 0. Zero-Python 60-Second Quickstart (Download Starter Pack + Open Web Voice Console)
```bash
# 1. Download all 6 open-license MIT/Apache-2.0 GGUFs directly from Hugging Face (~275 MiB, SHA-256 verified, zero Python!)
./build/llama-voice-cli --download starter-pack --models-dir models

# 2. Launch the unified Web Console + 0-VRAM DPDFNet Coupled Streaming + OpenAI HTTP/WS + Home Assistant Wyoming server
./build/llama-voice-server \
  --kokoro models/kokoro-82m-f16.gguf \
  --stt models/whisper-tiny-q5_0.gguf \
  --vad models/silero-vad-v5.gguf \
  --audio-filter-model models/dpdfnet2-q8_0.gguf --audio-filter-blend 0.50 \
  --speaker-id models/wespeaker-resnet34-f16.gguf --speaker-dir ./speakers \
  --wake models/openwakeword.gguf --wake-verify \
  --http-port 10208 --wyoming-port 10207 --idle-sleep-s 300

# 3. Open http://127.0.0.1:10208/ in your browser to train Voice IDs, chat live, test 54 voices & transcribe!
# Or run via Docker Compose:
docker compose up -d
```

### 1. Unified Single-PID Voice Assistant Server (OpenAI HTTP + `/v1/realtime` WS + Multi-Port Wyoming)
```bash
# One 2.4 MB server for Jarvis, Home Assistant Assist, OpenWebUI & Realtime voice apps
./build/llama-voice-server \
  --reverb models/reverb-tts-q8_0.gguf \
  --dac models/higgs-dac-decoder-f16.gguf \
  --kale models/kale-nano.gguf \
  --stt /path/to/moonshine_or_whisper.gguf \
  --audio-filter-model /path/to/realtime.gguf \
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

### 7. Multilingual `OpenAI Whisper` (`Q8_0`/`Q5_0`, SRT/VTT, Long-Form) & Streaming Denoiser
```bash
# Zero-PyTorch conversion with Q8_0 (-43%) or Q5_0 (-51%, 59.2x RT Vulkan0) quantization
python3 tools/convert_whisper_to_gguf.py openai/whisper-tiny --dtype q5_0 -o models/whisper-tiny-q5_0.gguf

# Transcribe long-form audio (>30s VAD-chunked) directly to SRT/VTT/verbose_json (WAV/FLAC/MP3/Opus input!)
./build/llama-voice-cli --whisper models/whisper-tiny-q5_0.gguf --lang en --srt --in podcast.mp3

# Denoise 48 kHz studio audio natively at 0 VRAM with Ceva-IP DPDFNet (35.3x RT CPU!)
./build/llama-voice-cli --download dpdfnet2-48khz-hr --models-dir models
./build/llama-voice-cli --denoise models/dpdfnet2-48khz-hr-q8_0.gguf --in noisy_48k.wav --out clean_48k.flac --attn-limit-db 12.0

# Or via HTTP POST /v1/audio/denoise (WAV/FLAC/MP3/Opus, bit-identical to CLI, 0 VRAM):
curl -s "http://127.0.0.1:10208/v1/audio/denoise?response_format=flac&attn_limit_db=12" -H "Content-Type: audio/wav" --data-binary @noisy_48k.wav -o clean_48k.flac
```

### 8. Native `Kokoro-82M` Multilingual TTS (54 Voices), Speaker Diarization & Full-Duplex LLM Bridge
```bash
# Convert Kokoro-82M + all 54 voices into one self-contained 216 MiB GGUF (zero PyTorch!)
python3 tools/convert_kokoro_to_gguf.py /path/to/kokoro-82m --frontend-gguf models/kale-nano.gguf -o models/kokoro-82m-f16.gguf

# Speak in 54 voices (English US/GB auto-G2P, or --ipa for all 9 languages) directly to WAV/FLAC/Opus
./build/llama-voice-cli --kokoro models/kokoro-82m-f16.gguf --voice af_heart --text "Hello from Kokoro eighty two M." --out reply.flac

# Convert Wespeaker ResNet34-LM (12.7 MiB) & run diarized transcription
python3 tools/convert_speaker_id_to_gguf.py voxceleb_resnet34_LM.onnx -o models/wespeaker-resnet34-f16.gguf
./build/llama-voice-cli --whisper models/whisper-tiny-q8_0.gguf --speaker-id models/wespeaker-resnet34-f16.gguf --diarize --in meeting.flac

# Full-duplex Voice-to-Voice assistant bridging /v1/realtime directly to local llama.cpp (--llm-url)
./build/llama-voice-server \
  --kokoro models/kokoro-82m-f16.gguf --stt models/whisper-tiny-q8_0.gguf --speaker-id models/wespeaker-resnet34-f16.gguf \
  --llm-url http://127.0.0.1:8080/v1 --llm-model default --http-port 8090
```

---

## Building & Installing (Linux Vulkan/CUDA · Windows Vulkan/Scoop · macOS Metal/Homebrew · Docker · Home Assistant)

```bash
git clone https://github.com/ArifiLabs/llama-voice.cpp.git
cd llama-voice.cpp

# Linux / Windows (Vulkan GPU — AMD, Intel & NVIDIA):
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_VOICE_VULKAN=ON
# NVIDIA CUDA (optional native cuBLAS/CUDA build):
# cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_VOICE_CUDA=ON -DLLAMA_VOICE_VULKAN=OFF
# macOS Apple Silicon (Metal GPU — enabled automatically on Apple):
# cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_VOICE_METAL=ON

cmake --build build -j$(nproc)

# Run all 20 native parity, codec, DSP, STFT, streaming, vocoder, TTS, Kokoro, Moonshine, Whisper, SpeakerID, Silero VAD, Omni, Wake, Sidechat, Cloner, Isolator & WS suites
ctest --test-dir build --output-on-failure
```

- **Prebuilt Binaries:** **Linux x64 Vulkan** `.tar.gz`, **Windows x64 Vulkan** `.zip`, and **macOS `arm64` Apple Silicon Metal** `.tar.gz` on the [Releases page](https://github.com/ArifiLabs/llama-voice.cpp/releases).
- **Pre-Converted Open-License GGUFs:** [`huggingface.co/angeloarifi/llama-voice-gguf`](https://huggingface.co/angeloarifi/llama-voice-gguf) (`llama-voice-cli --download starter-pack`).
- **Turnkey Packages:** [`Dockerfile`](./Dockerfile) / [`Dockerfile.cuda`](./Dockerfile.cuda) / [`docker-compose.yml`](./docker-compose.yml) · **Home Assistant Add-on** ([`addon/`](./addon/DOCS.md)) · **Homebrew** ([`packaging/homebrew/llama-voice.rb`](./packaging/homebrew/llama-voice.rb)) · **Scoop** ([`packaging/scoop/llama-voice.json`](./packaging/scoop/llama-voice.json)). See [`CHANGELOG.md`](./CHANGELOG.md) for full release notes.

---

## Engineering Docs & Verified Receipts

- **[R-012 `v0.4.0` 12-Engine Silero VAD, Guided Voice ID, Web Console, Romance G2P & Packaging Report](./docs/receipts/2026-12-06-v0.4.0-benchmark-report.md)** — Full `v0.4.0` Silero VAD v5 (`207× RT`, `6.9e-6`), 5-step Guided Voice ID enrollment & impostor rejection, embedded Web Console, O(1) `93.1 ms` VoiceIsolator EOS, Kokoro FR/ES `0.00%` WER & HF `--download` receipts

- **[R-011 `v0.3.0` 11-Engine, Kokoro-82M, Speaker ID, Full-Duplex & Codec Report](./docs/receipts/2026-12-06-v0.3.0-benchmark-report.md)** — Full `v0.3.0` Kokoro-82M, Wespeaker ResNet34-LM, Whisper `Q8_0`/`Q5_0` & long-form, FLAC/MP3/Opus, `323 ms` TTFA & `210 ms` Voice-to-Voice barge-in receipts
- **[R-008..R-010 `v0.2.0` 9-Engine, ABBA & Single-PID Live Report](./docs/receipts/2026-12-06-v0.2.0-benchmark-report.md)** — Full `v0.2.0` Whisper, streaming VoiceIsolator, FP32 HiggsDAC `LC-GEMM`, pipelined TTFA, cloner, wake word, Sidechat, `/v1/realtime` & 1-PID SER7 consolidation receipts
- **[R-007 Full 4-Engine A/B & ABBA Benchmark Report](./docs/receipts/2026-12-05-ab-benchmark-report.md)** — Quiet SER7 head-to-head vs Python PyTorch, ORT+Node, `libtranscribe.so` & live Jarvis RAM
- **[Architecture Blueprint](./ARCHITECTURE.md)** — Zero-dependency C++20 graph architecture, GGUF schemas, Vulkan kernels & Wyoming/HTTP protocols
- **[Tooling & Benchmarking Methodology](./docs/TOOLING-AND-METHODOLOGY.md)** — GPU lock, ABBA kill-switches, SNR/WER parity gates & receipt discipline
- **[Phase 1 Receipt: Reverb-TTS + HiggsDAC Vulkan](./docs/receipts/2026-12-05-phase1-reverb-e2e-vulkan.md)**
- **[Phase 2 Receipt: Moonshine Streaming STT Vulkan](./docs/receipts/2026-12-05-phase2-moonshine-stt-vulkan.md)**
- **[Phase 3 Receipt: Kale-Nano + LFM3-Omni + Unified 4-in-1 Server](./docs/receipts/2026-12-05-phase3-kale-omni-unified-engine.md)**

---

## License & Credits

MIT License (see [`LICENSE`](./LICENSE)). Built on top of [`ggml`](https://github.com/ggml-org/ggml) and ArifiLabs' portable `ggml-vulkan` RDNA3 optimizations from [`ArifiLabs/llama.cpp`](https://github.com/ArifiLabs/llama.cpp).
