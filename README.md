<p align="center">
  <img src="./docs/assets/v070/05-v070-release-hero.png" alt="ArifiLabs llama-voice.cpp v0.7.0: Unified Native C++20 Voice AI Engine" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama-voice.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama-voice.cpp?color=ff7a00&label=Release" alt="Release" /></a>
  <a href="https://huggingface.co/collections/ArifiLabs/local-voice-ai-gguf-6b1a2267c1ca6f3c94fb4723"><img src="https://img.shields.io/badge/Hugging%20Face-GGUF%20Collection%20%2B%20Audio%20Demos-ffb347" alt="ArifiLabs Hugging Face GGUF Collection" /></a>
  <a href="https://huggingface.co/spaces/ArifiLabs/llama-voice-showcase"><img src="https://img.shields.io/badge/Live%20Space-Audio%20Studio%20%2B%20Calculator-ff7a00" alt="ArifiLabs llama-voice-showcase Live Space" /></a>
  <img src="https://img.shields.io/badge/Engines-22%20Neural%20%2B%205%20DSP-f97316" alt="22 Neural + 5 DSP Engines" />
  <img src="https://img.shields.io/badge/Backends-Vulkan%20%2B%20CUDA%20%2B%20Metal%20%2B%20AVX--512-0ea5e9" alt="Vulkan + CUDA + Metal + AVX-512" />
  <a href="https://github.com/ArifiLabs/llama-voice.cpp/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/ArifiLabs/llama-voice.cpp/ci.yml?label=CI" alt="CI Linux + Windows Vulkan + macOS Metal" /></a>
  <img src="https://img.shields.io/badge/Tests-41%2F41%20ctest%20%C2%B7%200%20Warnings-22c55e" alt="41/41 ctest · 0 Warnings" />
</p>

---

## The 10-Second Version

Running a private local voice assistant (Home Assistant, Open-WebUI, or a local voice chat app) usually means babysitting **4 to 6 separate Python, PyTorch, ONNX Runtime, Node.js, and `ffmpeg` daemons** eating **`4 to 8+ GiB` of RAM and VRAM**, or paying per-minute cloud voice APIs.

**`llama-voice.cpp` replaces the entire local voice stack with ONE native C++20 binary (`~3.5 MB` server / `~2.5 MB` CLI, stripped)**: **zero Python, zero PyTorch, zero ONNX Runtime, zero Node.js, and zero `ffmpeg`** in the hot path, powered by the same `ggml-vulkan` / `ggml-cuda` / `ggml-metal` and AVX-512/AVX2/NEON foundation as sister project [`ArifiLabs/llama.cpp`](https://github.com/ArifiLabs/llama.cpp).

---

## Pick Your Hardware Tier (Don't Load All 22 Engines)

`llama-voice.cpp` ships **22 native neural audio engines + 5 zero-VRAM DSP stages**, but you should only load the tier that fits your machine. Everything heavier stays lazy-loaded (`0 MiB` idle VRAM, auto-evicted after idle timeout).

| Recommended Tier | Target Hardware | One-Command Download | TRUE Total Memory (Voice Only) | What You Get |
| :--- | :--- | :--- | :---: | :--- |
| **Tier 1: Lightweight CPU** | Any 8 GB laptop, mini-PC, or CPU-only server | `--download tier1-cpu` (`~510 MiB`) | **`~0.40 GiB`** (`0 MiB` GPU) | `Cohere Nano Q4_K` (`39.5x` RT CPU), `Kokoro-82M` (54 voices), `DPDFNet-8` Natural, `Silero VAD`, `openWakeWord`, `WeSpeaker` (100% MIT/Apache-2.0). |
| **Tier 2: Daily All-Rounder** | 16+ GB iGPU mini-PC (Ryzen 780M / Mac Mini) or desktop GPU | `--download tier2-allrounder` (`~717 MiB`) | **`~0.93 GiB`** idle (`692 MiB` GPU + `260 MiB` CPU via `--lazy-reverb`, `--aux-cpu`) | Tier 1 + `Cohere Nano Q5_0` (`AlignAtt` streaming + `-84.9%` sparse CTC), `LavaSR v2` 48 kHz (`311x` RT), `VoxLock` (`0 MiB` VRAM overlap isolation), `Srota-Turn` (`8.35 ms` full-duplex). Add `omnivoice` (`413 MiB`) for 600+ languages & voice cloning. |
| **Tier 3: Cinema Studio & Mastering** | 32+ GB UMA mini-PC or 8+ GB VRAM GPU (lazy-loaded) | `--download tier3-studio` (`~1.73 GiB`, Apache/NV) or `--download tier3-actor` (`~2.01 GiB`, Breeze-NC*) | **`0 MiB` idle** (lazy on demand; `2.21 GiB` hot Omni+Breeze) | **`Overtone Base Q8_0`** (`35.2 MiB`, true 48 kHz `0-24 kHz` studio air at `1.91x to 2.73x` RT), **`Qwen3-TTS-12Hz 1.7B`** (Apache-2.0 commercial streaming at `2.18x` RT), **`Breeze-TTS-2 arifi-q4hq`** (personal/research theatrical Dual-CFG acting, `(laugh)`/`(sigh)`, broadcast narrator EQ), shared `Q8_0` BigVGAN (`-18.1%` faster), **`Nemotron-3-Diarization`** (8 overlapping speakers), native **`POST /mcp`**, and **24/32-bit WAV + `--batch-chapters`** audiobooks. |

*(\*`Breeze-TTS-2` inference code and 12 Hz audio tokenizer are Apache-2.0; `BreezeBlue/Breeze-TTS-2` model weights are licensed `Breeze-NC` for research and non-commercial use. For commercial expressive TTS, use `tier3-studio` with Apache-2.0 `Qwen3-TTS-12Hz` and `OmniVoice`.)*

### 2-Command Quickstart
```bash
# 1. Pull your tier's SHA-256-verified GGUFs directly from Hugging Face (zero Python!)
./build/llama-voice-cli --download tier2-allrounder --models-dir models
#    (CPU-only laptop? Use: --download tier1-cpu | Studio/Overtone? Use: --download tier3-studio or --download overtone-pack)

# 2. Launch with one built-in profile (auto-detects CPU threads + tuned defaults; any flag can still be overridden)
./build/llama-voice-server --profile smart-home --models-dir models
#    Other built-in profiles: --profile smart-home-cpu | dictation | voice-chat | studio-denoise
#    Open http://127.0.0.1:10208/ in your browser, or run via Docker Compose:
#    LLAMA_VOICE_PROFILE=smart-home docker compose up -d
```

---

## Full 22-Engine Architecture Overview

<p align="center">
  <img src="./docs/assets/v070/01-v070-architecture-overview.png" alt="llama-voice.cpp v0.7.0 Unified 22-Engine Architecture" width="100%" />
</p>

- **Speech Recognition, Overlapping Diarization & Target-Speaker Lock:** **Cohere Transcribe 2.0 & 2.0 Nano** (`177.4x` RT batched Vulkan / `78.7x` RT batched pure CPU, zero-training **`AlignAtt`** streaming `-37%` latency, **sparse CTC word alignment** `-84.9%` align time & `-35.5 MiB` RSS, `14` langs), **Nemotron-3-Diarization** (Engine #18, `102.1 MiB Q8_0`, 8 overlapping speakers at `10 ms`, `360.7x` RT Vulkan / `139.9x` RT CPU), **VoxLock** (Engine #19, `27.0 MiB Q8_0`, pure CPU AVX-512 `0 MiB` VRAM, `+9.3 to +10.8 dB` SI-SDR, `--wake-voxlock auto`), lazy **Whisper Large-v3-Turbo / Tiny** fallback (99 languages, `0 MiB` idle), **Moonshine**, and **WeSpeaker ResNet34-LM** (`37.3x` RT + persistent **Speaker Person Cards**).
- **Expressive Actor, Multilingual & Voice-Design Speech Synthesis:** **Breeze-TTS-2** (Engine #21, **`1.70 GiB arifi-q4hq`** `-763 MiB` GPU VRAM via zero-copy `mmap` TE offload + ref prefix KV cache, Voice Design, zero-shot Voice Cloning with `.breeze.codes` `0 ms` ref cache, Dual-CFG acting, inline `(laugh)`/`(sigh)`, multi-beat acting, native 48 kHz broadcast narrator mastering, `Breeze-NC` weights), **Qwen3-TTS-12Hz** (Engine #20, `1.42 GiB Q5_0+CP:Q4_K`, Apache-2.0 commercial, 9 voices, 10 langs, `--instruct`, `2.18x` RT Vulkan, `512 ms` TTFA, bidirectional text-stream), shared **`Q8_0` 12 Hz BigVGAN** (`165 MiB`, `-18.1%` faster), **k2-fsa/OmniVoice** (`413.5 MiB Q5_0`, **600+ languages**, 16-step studio, zero-ref Voice Design), **Reverb-TTS** (`--lazy-reverb` shared HiggsDAC, `12.0x` RT), **Kokoro-82M** (`54` voices, `9` langs, `13.5x` RT), **Kale-TTS Nano** (`118.5x` RT pure CPU), and **LFM3-Omni**.
- **48 kHz Denoise & Dual Generative Audio Restoration:** **Engine #22 `Overtone`** (`35.2 MiB Q8_0`, Apache-2.0, full `0 to 24 kHz` stereo/mono 48 kHz studio reconstruction with `--overtone-pause-gate`, **`1.91x to 2.73x` RT Vulkan** on `v1.2.8` fusions, `corr=1.000000`), **LavaSR v2** (`14.95 MiB Q8_0`, `310.9x` RT Vulkan / `153.8x` RT CPU, `8.5 kHz` studio TTS mastering), and **Ceva-IP DPDFNet Natural Mode v3** (`0 MiB` VRAM, `DNSMOS 3.28 / 3.41`).
- **Full-Duplex Turn-Taking, Agent MCP, Audiobooks & Desktop Dictation:** **Srota-Turn** (`#1` open-weight on Sesame `TurnBench v2` at `0.894` AUC, `8.35 ms` tick), `--aux-cpu` (`0 MiB` VRAM auxiliary isolation), native **`POST /mcp`** Model Context Protocol endpoint, **24/32-bit WAV** export & CLI **`--batch-chapters`** audiobook mastering, **3-slot multilingual `PronunciationLexicon`**, **Heard-Words-Only Barge-In**, **Async Task Delegation**, **Think-While-Talking**, **`Omarchy voice-lite` compat** + **`llama-voice-dictate --dialogue`**, **WebRTC ICE-Lite**, **5-Tab Web Voice Console (`GET /`)**, and 5 zero-VRAM acoustic DSP stages (`AEC-RES`, `GSC Beamformer`, `WPE Dereverb`, `MMSE-LSA`, `AGC`).

---

## Visual Walkthrough: Benchmarks, Full-Duplex & Footprint

### 1. Verified `v0.7.0` Speed & Quality Scorecard (Beelink SER7 Consumer iGPU)
<p align="center">
  <img src="./docs/assets/v070/02-v070-benchmark-scorecard.png" alt="llama-voice.cpp v0.7.0 Verified SER7 Benchmark Scorecard" width="100%" />
</p>

### 2. New Studio, Agent MCP, Multi-Speaker & Streaming Capabilities
<p align="center">
  <img src="./docs/assets/v070/03-v070-studio-and-mcp.png" alt="llama-voice.cpp v0.7.0 Studio, MCP, VoxLock, Nemotron & AlignAtt" width="100%" />
</p>

### 3. Honest Single-Binary Memory Footprint Across 3 Hardware Tiers (`fdinfo`)
We always report **TRUE Total Memory = Host CPU RSS + GPU VRAM + GPU GTT** separately from optional external LLMs, never hiding GPU weights behind CPU-only `VmRSS`:

<p align="center">
  <img src="./docs/assets/v070/04-v070-three-hardware-tiers.png" alt="Honest Single-Binary Memory Footprint Across 3 Hardware Tiers" width="100%" />
</p>

| Hardware Tier / Deployment Mode | TRUE Total Memory (Voice Engine Only) | Breakdown (`CPU RSS` + `GPU VRAM/GTT`) | 24/7 Wake CPU | What Fits Next to It |
| :--- | :---: | :--- | :---: | :--- |
| **Tier 1: Lean CPU-Only** (any 8 GB laptop / mini-PC) | **`~0.40 GiB`** | `396 to 420 MiB` CPU + **`0 MiB` GPU** | `~3 to 5%` of 1 core | `3 to 5 GiB` local 4B to 8B LLM |
| **Tier 2: Studio iGPU** (16 GB Ryzen mini-PC / Mac Mini) | **`~0.78 GiB`** (`~0.20 GiB` asleep) | `~210 MiB` CPU + `~570 MiB` GPU (`0 MiB` w/ `--idle-sleep-s 300`) | `~3 to 5%` of 1 core | `6 to 9 GiB` local 8B to 14B LLM |
| **Tier 3: Always-Hot Smart-Home Hub** (48 GB SER7 Radeon 780M) | **`1.05 GiB`** idle (`1.64 GiB` w/ lazy `OmniVoice` active) | `202.5 MiB` CPU + `870.6 MiB` GPU (`861.3 MiB` VRAM + `9.3 MiB` GTT); lazy `OmniVoice Q5_0` & `Whisper Turbo` take `0 MiB` idle | `~3 to 5%` of 1 core | External LLM accounted separately (e.g., `15.6 GiB` 35B MoE on `:8080`) |

---

## Dedicated Hugging Face GGUF Models (17 Repos)

Browse the full **[ArifiLabs: Local Voice AI (GGUF) Collection](https://huggingface.co/collections/ArifiLabs/local-voice-ai-gguf-6b1a2267c1ca6f3c94fb4723)** (17 dedicated repos, every standalone repo includes visual hero banners, SHA-256 checksums, upstream `base_model` links, and playable audio demos where applicable):

| Model | Standalone Hugging Face Repo | Task | License | Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **Overtone (48 kHz)** | **[ArifiLabs/Overtone-GGUF](https://huggingface.co/ArifiLabs/Overtone-GGUF)** | 48 kHz Studio Restorer | Apache-2.0 | **NEW in v0.7.0:** `35.2 MiB Q8_0` (`1.91x to 2.73x` RT Vulkan on `v1.2.8` fusions, `corr=1.000000`), `Base F16` & `Small F16`, full `0 to 24 kHz` stereo/mono air |
| **Breeze-TTS-2 (`arifi-q4hq`)** | **[ArifiLabs/Breeze-TTS-2-GGUF](https://huggingface.co/ArifiLabs/Breeze-TTS-2-GGUF)** | Theatrical Actor TTS | Breeze-NC\* | **NEW in v0.7.0:** `1.70 GiB arifi-q4hq` (`-763 MiB` GPU VRAM, `1.04x to 1.19x` RT), Dual-CFG acting, inline `(laugh)`/`(sigh)` + Apache-2.0 Mimi encoder |
| **Qwen3-TTS-12Hz (1.7B)** | **[ArifiLabs/Qwen3-TTS-12Hz-GGUF](https://huggingface.co/ArifiLabs/Qwen3-TTS-12Hz-GGUF)** | Commercial Streaming TTS | Apache-2.0 | **NEW in v0.7.0:** `1.42 GiB Q5_0+CP:Q4_K` (`2.18x` RT Vulkan, `512 ms` TTFA, 9 voices, 10 langs) + shared **`165 MiB Q8_0`** BigVGAN (`-18.1%` faster) |
| **VoxLock (`TSE_BSRNN`)** | **[ArifiLabs/VoxLock-GGUF](https://huggingface.co/ArifiLabs/VoxLock-GGUF)** | Target-Speaker Isolation | Apache-2.0 | **NEW in v0.7.0:** `27.0 MiB Q8_0` (`0 MiB` VRAM AVX-512, `3.63x to 4.13x` RT, `24 ms` causal, `+10.8 dB` SI-SDR, `0.00%` overlap WER) |
| **Nemotron-3-Diarization** | **[ArifiLabs/Nemotron-3-Diarization-GGUF](https://huggingface.co/ArifiLabs/Nemotron-3-Diarization-GGUF)** | 8-Speaker Diarizer | OpenMDW-1.1 | **NEW in v0.7.0:** `102.1 MiB Q8_0` (`360.7x` RT Vulkan / `139.9x` RT CPU, `10 ms` overlap-aware, AMI DER `9.03%`) |
| **k2-fsa OmniVoice (613M)** | **[ArifiLabs/OmniVoice-GGUF](https://huggingface.co/ArifiLabs/OmniVoice-GGUF)** | 600+-Lang & Voice Design TTS | Apache-2.0 | `413.5 MiB Q5_0` (`4.52x` RT Vulkan, `436 ms` clause-1 TTFA) + `Q8_0`, 600+ langs (FR/AR/RO/BS/HR/SR), zero-ref Voice Design + `[sigh]`, **live audio demos** |
| **LavaSR v2 (14.07M)** | **[ArifiLabs/LavaSR-v2-GGUF](https://huggingface.co/ArifiLabs/LavaSR-v2-GGUF)** | 48 kHz Speech Restorer | Apache-2.0 | `14.95 MiB Q8_0` (`310.9x` RT Vulkan / `153.8x` RT CPU, `0` VRAM), `F16` (`27.13 MiB`, `corr 0.99985`), **before/after demos** |
| **Srota-Turn (Stereo Duplex)** | **[ArifiLabs/Srota-Turn-GGUF](https://huggingface.co/ArifiLabs/Srota-Turn-GGUF)** | Full-Duplex Turn-Taking | Apache-2.0 | `#1` open-weight on Sesame `TurnBench v2` (`0.894` AUC), `123.3 MiB Q4_K` (`8.35 ms` / 80 ms tick Vulkan), `Q5_0`, `F16` |
| **Cohere Transcribe 2.0 Nano** | **[ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF](https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF)** | Fast Edge & Batch STT | Apache-2.0 | `273 MiB Q4_K` (`78.7x` RT batch CPU), `315 MiB Q5_0` (`177.4x` RT batch Vulkan / `56.4x` single-clip), `3.4%` WER over `-6 dB` fan |
| **Cohere Transcribe 2.0 (2B)** | **[ArifiLabs/Cohere-Transcribe-2.0-GGUF](https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-GGUF)** | Max-Accuracy STT | Apache-2.0 | `1.43 GiB Q5_0`, `57.7x` RT batch Vulkan, `6.5%` WER, `3.4%` custom name error, `14` langs, `10 ms` alignment |
| **Kokoro-82M** | **[ArifiLabs/Kokoro-82M-GGUF](https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF)** | Multilingual TTS | Apache-2.0 | `F16` + `162 MiB Q8_0`, `54` voices (`9` langs), `13.5x` RT, **live audio demos** |
| **Ceva-IP DPDFNet** | **[ArifiLabs/DPDFNet-GGUF](https://huggingface.co/ArifiLabs/DPDFNet-GGUF)** | Speech Denoiser | Apache-2.0 | 5 `Q8_0` 16/48 kHz models, Natural Mode v3 (`DNSMOS 3.28` / `3.41`), `0` VRAM, **before/after demos** |
| **WeSpeaker ResNet34-LM** | **[ArifiLabs/WeSpeaker-ResNet34-LM-GGUF](https://huggingface.co/ArifiLabs/WeSpeaker-ResNet34-LM-GGUF)** | Speaker ID & Diarize | Apache-2.0 | `12.7 MiB F16`, voice enrollment, Speaker Person Cards & `37.3x` RT diarization |
| **openWakeWord** | **[ArifiLabs/openWakeWord-GGUF](https://huggingface.co/ArifiLabs/openWakeWord-GGUF)** | 24/7 Wake Word | Apache-2.0 | `4.71 MiB` 5-wake bundle (`0` VRAM, `92.2%` hard recall, `17/17` meeting clips rejected, `0/81` TV false wakes) |
| **Silero VAD v5** | **[ArifiLabs/Silero-VAD-v5-GGUF](https://huggingface.co/ArifiLabs/Silero-VAD-v5-GGUF)** | Voice Activity | MIT | `1.18 MiB`, `0` VRAM, `1,819x` RT, Smart-EOS & style-aware barge-in |
| **Whisper Tiny** | **[ArifiLabs/Whisper-Tiny-GGUF](https://huggingface.co/ArifiLabs/Whisper-Tiny-GGUF)** | 99-Lang Fallback | MIT | `36.9 MiB Q5_0` for tiny 2 to 4 GB RAM machines |
| **Unified Bundle Pack** | **[ArifiLabs/llama-voice-gguf](https://huggingface.co/ArifiLabs/llama-voice-gguf)** | 1-Command Pack | MIT / Apache-2.0 | Powers `llama-voice-cli --download smart-home-pack` |

---

## Verified SER7 Benchmarks (`ArifiLabs llama.cpp v1.2.8-dev d17244659d`)

Every number below is measured on the exact same consumer iGPU mini-PC (**Beelink SER7**: AMD Ryzen 7 7840HS 8C/16T AVX-512 + AMD Radeon 780M RDNA3 iGPU, Mesa `26.3.2-1` RADV `wave64`, Linux x64, `0` AMDGPU resets):

| Engine / Workload | Hardware Target | Measured SER7 Speed / Latency | Quality / Parity |
| :--- | :--- | :--- | :--- |
| **Engine #22 `Overtone Base` 48 kHz Restorer (`35.2 MiB Q8_0`)** | Vulkan0 (`d17244659d`) | **`1.91x to 2.73x` RT** (`-30.8%` to `-33.6%` via 4 `v1.2.8` Vulkan fusions) | `corr=1.000000` vs PyTorch FP32, `WeSpeaker cos=1.0000`, stereo/mono 24-bit |
| **Engine #21 `Breeze-TTS-2` (`1.70 GiB arifi-q4hq`, Dual-CFG)** | Vulkan0 (`d17244659d`) | **`1.04x to 1.19x` RT** · `-763 MiB` GPU VRAM (`1,459 MiB` active, `0 MiB` idle) | Inline `(laugh)`/`(sigh)`, Dual-CFG acting + 48 kHz broadcast narrator EQ (`Breeze-NC`) |
| **Engine #20 `Qwen3-TTS-12Hz` (`1.42 GiB Q5_0+CP:Q4_K`)** | Vulkan0 (`d17244659d`) | **`2.18x to 2.24x` RT** · **`512.3 ms` Wyoming TTFA** · `103/103` K `SET_ROWS` fused | 9 voices, 10 langs, `--instruct`, Apache-2.0 commercial, `corr=0.999991` |
| **Cohere Transcribe 2.0 Nano (`Q5_0`, Batched `B=8` + Sparse CTC)** | Vulkan0 (`d17244659d`) | **`177.4x` RT** batch · **`18.9 ms`** sparse CTC align (**`-84.9%`**, `-35.5 MiB` RSS) | `100%` exact parity (`72/72` words), `AlignAtt` streaming `-37%` latency |
| **Cohere Transcribe 2.0 Nano (`Q4_K`, Batched `B=8`)** | Pure CPU AVX-512 (`0` VRAM) | **`924.0 ms`** for `72.8 s` (**`78.7x` RT**), single clip **`38.9x` RT** | `100%` exact parity, `7.0%` WER (`14` langs) |
| **Cohere Transcribe 2.0 (`2B Q5_0`, Batched `B=8`)** | Vulkan0 (`03557e8be7`) | **`1,261.8 ms`** for `72.8 s` (**`57.7x` RT**), `125 s` long clip **`49.3x` RT** | `6.5%` WER (tied `#1`), `3.4%` custom name error |
| **Engine #15 `LavaSR v2` 48 kHz Restorer (`14.95 MiB Q8_0`)** | Vulkan0 / CPU AVX-512 | **`9.65 ms` (`310.9x` RT)** Vulkan · **`19.50 ms` (`153.8x` RT, `0` VRAM)** CPU | `corr=0.99985` (F16), `0 dB` fan Bark-LSD `14.09 -> 9.95`, `DNSMOS 3.29` coupled |
| **Engine #16 `Srota-Turn` Stereo Duplex (`123.3 MiB Q4_K`)** | Vulkan0 / CPU AVX-512 | **`8.35 ms`** / 80 ms stream tick (`56.4 ms` / **`129x` RT** full) Vulkan · **`22.4 ms`** CPU | **`#1` open-weight on Sesame `TurnBench v2` (`0.894` AUC)**, `1.000` barge-in AUC, `4/4` pauses held |
| **Engine #17 `OmniVoice` (`413.5 MiB Q5_0`, 600+ langs)** | Vulkan0 (`d6f73bdccb`) | **`787.9 ms`** (`4.52x` RT), **`436 ms`** clause-1 TTFA, **`178 ms`** lazy wake | `0.0%` AR/RO WER, `DNSMOS 3.15 to 3.46`, full-step CFG speaker lock (`0.83 to 0.89` WeSpeaker cos) |
| **Engine #18 `Nemotron-3-Diarization` (`102.1 MiB Q8_0`)** | Vulkan0 / CPU AVX-512 | **`360.7x` RT** offline · **`28.0x` RT** streaming Vulkan · **`139.9x` RT** CPU (`0` VRAM) | 8 overlapping speakers at `10 ms`, AMI DER `9.03%` (`0.03%` confusion) |
| **Engine #19 `VoxLock` Target Isolation (`27.0 MiB Q8_0`)** | Pure CPU AVX-512 (`0` VRAM) | **`3.63x to 4.13x` RT** (`6.6 ms` / 24 ms chunk), `30 ms` enroll | `+9.3 to +10.8 dB` SI-SDR, `0.00%` WER on 0 dB 2-speaker overlap via `--wake-voxlock auto` |
| **Reverb-TTS (`Q8_0`, 12 steps, 7 EU langs + cloning)** | Vulkan0 (`d17244659d`) | **`279.1 ms`** (**`12.0x` RT**), `--lazy-reverb` `-311 MiB` idle VRAM (`HiggsDAC 53.8x` RT) | `cos=0.999985` vs PyTorch FP32, `0.0%` FR/ES/IT WER |
| **Kokoro-82M (`F16`, 54 voices, 9 langs)** | Vulkan0 (`d17244659d`) | **`259.3 ms`** total (**`13.5x` RT**), `160 ms` lazy load | `0.00%` EN/FR/ES WER, `DNSMOS 3.44 to 3.72` |
| **DPDFNet-8 Natural Mode v3 (`16 kHz` / `48 kHz`)** | Pure CPU AVX-512 (`0` VRAM) | **`35.8x` RT** (`16 kHz`) / **`19x to 35x` RT** (`48 kHz`) | `DNSMOS 1.08 -> 3.28` (`3.41` @ 10 dB), `Bark-LSD 11.78`, flat `+/-0.3 dB` tilt |
| **Cohere + WeSpeaker Meeting Diarization** | Vulkan0 | **`299.7 ms`** for `11.16 s` 2-speaker clip (**`37.3x` RT**) | `3/3` exact turns (`.SRT`/`.VTT`/`.JSON`) |
| **Silero VAD v5 & openWakeWord 3-Stage Shield** | Pure CPU SIMD (`0` VRAM) | **`1,819x` RT** VAD · **`137x` active / `553x` silence** wake | **`92.2%`** hard recall, **`17/17`** meeting clips rejected, **`0/81`** TV FA |
| **Kale-TTS Nano (`22.6 MiB`) & `llama-voice-dictate`** | Pure CPU SIMD / Vulkan0 | **`31.9 ms`** (**`118.5x` RT**) Kale · **`268 to 295 ms`** push-to-talk dictation | `0.00%` WER, `10` US/UK voices |
| **Native Verification Suite** | Linux + Windows + macOS | **`41/41` `ctest` PASS** (`0` warnings) | Native + portable `-march=x86-64-v3` (`0` `%zmm`) |

---

## Copy-Paste Launch Recipes

For full hardware recipes see **[`docs/RECIPES.md`](./docs/RECIPES.md)**, and for **Open-WebUI**, **Home Assistant Wyoming**, **OpenAI Realtime**, and **`llama.cpp` co-execution** see **[`docs/INTEGRATIONS.md`](./docs/INTEGRATIONS.md)**.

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

### 1. New in `v0.6.0`: `OmniVoice` (Voice Design + 600+ Langs), `LavaSR v2` 48 kHz Restore, Batched STT & Full-Duplex
```bash
# Zero-reference Voice Design (whisper, age, pitch, accent) + native [laughter]/[sigh] + 600+ languages (0 MiB idle when lazy!)
./build/llama-voice-cli --reverb models/omnivoice-q5_0.gguf --dac models/higgs-dac-decoder-f16.gguf \
  --voice design --instruct "male, low pitch, british accent, whisper" \
  --text "Listen closely. Every single word you are hearing runs locally on this computer, completely offline." \
  --out whisper.wav
./build/llama-voice-cli --reverb models/omnivoice-q5_0.gguf --dac models/higgs-dac-decoder-f16.gguf \
  --voice design --instruct "female, young adult, high pitch, british accent" \
  --text "[laughter] Wait until you hear this! You just describe the voice you want, and it speaks right on your machine!" \
  --out laugh.wav
./build/llama-voice-cli --reverb models/omnivoice-q5_0.gguf --dac models/higgs-dac-decoder-f16.gguf \
  --voice auto --lang bs --text "Dobar dan! Kako ste danas? Sve radi lokalno na vašem računaru, bez interneta." \
  --out bosnian.wav

# Coupled 48 kHz Denoise + LavaSR v2 Generative Studio Reconstruction (310.9x RT Vulkan / 153.8x RT CPU)
./build/llama-voice-cli --denoise models/dpdfnet8-48khz-hr-q8_0.gguf --denoise-natural \
  --restore models/lavasr-v2-q8_0.gguf --in noisy_48k.wav --out restored_48k.wav

# Batched Cohere STT via CLI (up to 177.4x RT Vulkan / 78.7x RT pure CPU) or HTTP SSE
./build/llama-voice-cli --cohere-asr models/cohere-transcribe-2.0-nano-q5_0.gguf --batch-size 8 --in clip1.wav --in clip2.wav --in clip3.wav
curl -sN http://127.0.0.1:10208/v1/batches/transcriptions -H "Accept: text/event-stream" -F "files=@clip1.wav" -F "files=@clip2.wav"

# Srota-Turn stereo full-duplex turn analysis + non-blocking async task delegation + Speaker Person Cards
curl -s http://127.0.0.1:10208/v1/turn/analyze -H "Content-Type: audio/wav" --data-binary @stereo_call.wav
curl -s http://127.0.0.1:10208/v1/realtime/tasks -H "Content-Type: application/json" -d '{"title":"Check server logs","announce_progress":true}'
curl -s http://127.0.0.1:10208/v1/audio/speakers/card -H "Content-Type: application/json" -d '{"name":"alex","display_name":"Alex","relationship":"lead engineer","preferred_language":"en"}'
```

### 2. Always-On Smart-Home Hub (Multi-Port Wyoming + Lazy `OmniVoice` + `Srota-Turn` + `LavaSR v2`)
```bash
# Single ~3.5 MB PID serving 5 ports with live-reloaded hotwords, pronunciations, and zero-VRAM lazy multilingual routing
./build/llama-voice-server \
  --reverb models/reverb-tts-q8_0.gguf --omnivoice models/omnivoice-q5_0.gguf --lazy-omnivoice \
  --dac models/higgs-dac-decoder-f16.gguf --clone-encoder models/higgs-codec-encoder-f16.gguf --voices-dir ./voices \
  --kale models/kale-nano.gguf --kokoro models/kokoro-82m-f16.gguf --lazy-kokoro \
  --cohere-asr models/cohere-transcribe-2.0-nano-q5_0.gguf --stt-lang auto \
  --lazy-whisper-stt models/whisper-large-v3-turbo-q5_0.gguf \
  --vad models/silero-vad-v5.gguf --srota-turn models/srota-turn-q4_k.gguf \
  --audio-filter-model models/dpdfnet8-q8_0.gguf --audio-filter-adaptive --restorer models/lavasr-v2-q8_0.gguf \
  --speaker-id models/wespeaker-resnet34-f16.gguf --speaker-dir ./speakers \
  --chatter-gate-model models/sidechat.gguf \
  --wake models/openwakeword.gguf --wake-denoise --wake-vad-spotter --wake-verify --wake-verify-strong \
  --pronunciations-file ./pronunciations.json --aec-res --beamform \
  --wyoming-bind kale=127.0.0.1:10206 --wyoming-bind reverb=127.0.0.1:10207 \
  --wyoming-bind stt=127.0.0.1:10301  --wyoming-bind wake=127.0.0.1:10400 \
  --http-port 10208 --idle-sleep-s 300
```

### 3. Zero-Python Local Quantization, Push-to-Talk Dictation & Full-Duplex LLM Bridge
```bash
# Quantize any supported GGUF natively without Python (q8_0, q6_k, q5_0, q5_k, q4_k, q4_0, f16)
./build/llama-voice-cli --quantize models/omnivoice-f16.gguf models/omnivoice-q5_0.gguf q5_0

# Pure C++20 global-hotkey push-to-talk dictation (268 to 295 ms, Linux/macOS/Windows)
./build/llama-voice-dictate --server http://127.0.0.1:10208 --hotkey toggle

# Full-duplex Voice-to-Voice assistant bridging /v1/realtime directly to local llama.cpp (--llm-url)
./build/llama-voice-server \
  --kokoro models/kokoro-82m-f16.gguf --cohere-asr models/cohere-transcribe-2.0-nano-q5_0.gguf \
  --vad models/silero-vad-v5.gguf --srota-turn models/srota-turn-q4_k.gguf \
  --speaker-id models/wespeaker-resnet34-f16.gguf --llm-url http://127.0.0.1:8080/v1 --llm-model default --http-port 8090
```

---

## Research Foundations & Open-Weight Papers

Every engine and algorithmic win in `llama-voice.cpp` is grounded in published peer-reviewed research or open-weight checkpoints, re-engineered natively in C++20 and `ggml`:

| Component in `llama-voice.cpp` | Paper / Upstream Open-Weight Source | Key Contribution Adopted |
| :--- | :--- | :--- |
| **Engine #22: `Overtone` 48 kHz** | [`mrfakename/overtone`](https://huggingface.co/mrfakename/overtone) (Apache-2.0) | Dual-scale Axial DiT flow-matching 48 kHz stereo/mono bandwidth extender & codec restorer (`35.2 MiB Q8_0`, `corr=1.000000`) |
| **Engine #21: `Breeze-TTS-2`** | [`BreezeBlue/Breeze-TTS-2`](https://huggingface.co/BreezeBlue/Breeze-TTS-2) (Apache-2.0 code & tokenizer; Breeze-NC weights) | T5Gemma2 + Qwen3 + Llama3 Depth Decoder expressive actor TTS with Dual-CFG Voice Direction, inline `(laugh)`/`(sigh)`, `.breeze.codes` caching, and causal streaming BigVGAN |
| **Engine #20: `Qwen3-TTS-12Hz`** | [`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) (Apache-2.0) | 28L Qwen3 Talker + single-submit 15-step CodePredictor + shared 12.5 Hz causal streaming BigVGAN (`512 ms` TTFA) |
| **Engine #19: `VoxLock`** | [`arbazsiddiqui/voxlock`](https://github.com/arbazsiddiqui/voxlock) (Apache-2.0) | 24 ms causal target-speaker voice extraction on pure CPU AVX-512 (`0 MiB` VRAM, `--wake-voxlock auto`) |
| **Engine #18: `Nemotron-3-Diarization`** | [`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization) (NVIDIA Open Model) | 8-speaker overlap-aware Sortformer diarizer (`360.7x` RT Vulkan / `139.9x` RT CPU) with streaming AOSC |
| **Engine #17: `OmniVoice` (600+ langs)** | [`k2-fsa/OmniVoice`](https://huggingface.co/k2-fsa/OmniVoice) (Apache-2.0) | 28-layer bidirectional masked-diffusion TTS with cross-lingual cloning, zero-ref Voice Design & `[laughter]`/`[sigh]` tags |
| **Delayed Prefix KV Cache** | [dKV-Cache (`arXiv:2505.15781`)](https://arxiv.org/abs/2505.15781) | Freezes bidirectional diffusion prefix K/V after 3 full warmup steps (`1.62x` faster, zero quality loss) |
| **Engine #16: `Srota-Turn`** | [`Suraj527/srota-turn`](https://huggingface.co/Suraj527/srota-turn) · [Sesame TurnBench v2](https://www.sesame.com/) (Apache-2.0) | Causal stereo user+assistant turn-taking (`#1` open-weight on TurnBench v2, `0.894` AUC) |
| **Engine #15: `LavaSR v2`** | [`YatharthS/LavaSR`](https://huggingface.co/YatharthS/LavaSR) · [Vocos (`arXiv:2306.00814`)](https://arxiv.org/abs/2306.00814) (Apache-2.0) | 48 kHz generative bandwidth extension + `FastLRMerge` Linkwitz-Riley crossover (`310.9x` RT Vulkan) |
| **Engine #14: `Cohere Transcribe 2.0`** | [`CohereLabs/cohere-transcribe-03-2026`](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) · [Conformer (`arXiv:2005.08100`)](https://arxiv.org/abs/2005.08100) | 14-language Conformer + Transformer ASR with 4D batched encoder (`177.4x` RT Vulkan) |
| **Streaming STT Frontier Stabilizer** | [LocalAgreement-2 (`arXiv:2307.14743`)](https://arxiv.org/abs/2307.14743) | 2-window consensus + 1-word frontier holdback with live amber revision telemetry |
| **Proactive Room-Quiet Turns** | [Proactive Voice Agents (`arXiv:2608.28630`)](https://arxiv.org/abs/2608.28630) | VAD-gated quiet-window spoken delivery for proactive alerts & async task delegation |
| **`MINE` / `dtANS` Entropy Study** | [MINE / dtANS-LLM (`arXiv:2611.09424`)](https://arxiv.org/abs/2611.09424) · [`docs/MINE-ENTROPY-STUDY.md`](./docs/MINE-ENTROPY-STUDY.md) | Empirical Shannon-limit audit across 7 voice GGUFs (proves stock Q4_K/Q5_0 hit `94 to 98.6%` entropy) |
| **Speech Enhancement (`DPDFNet`)** | [`Ceva-IP/DPDFNet`](https://github.com/Ceva-IP/DPDFNet) · [DNSMOS P.835 (`arXiv:2110.01763`)](https://arxiv.org/abs/2110.01763) | Dual-path deep filtering at 16/48 kHz (`0` VRAM) + ArifiLabs Natural Mode v3 anti-boom EQ |
| **TTS, Speaker ID, VAD & Wake** | [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) · [`wenet-e2e/wespeaker`](https://github.com/wenet-e2e/wespeaker) · [`snakers4/silero-vad`](https://github.com/snakers4/silero-vad) · [`dscripka/openWakeWord`](https://github.com/dscripka/openWakeWord) | Native C++20/ggml ports with zero Python/ONNX Runtime in the hot path |

---

## Building & Installing (Linux Vulkan/CUDA, Windows Vulkan/Scoop, macOS Metal/Homebrew, Docker & Home Assistant)

```bash
git clone https://github.com/ArifiLabs/llama-voice.cpp.git
cd llama-voice.cpp

# Linux / Windows (Vulkan GPU: AMD, Intel & NVIDIA):
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_VOICE_VULKAN=ON
# NVIDIA CUDA (optional native cuBLAS/CUDA build):
# cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_VOICE_CUDA=ON -DLLAMA_VOICE_VULKAN=OFF
# macOS Apple Silicon (Metal GPU, enabled automatically on Apple):
# cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_VOICE_METAL=ON

cmake --build build -j$(nproc)

# Run all 41 native parity, DSP, AEC, AGC, Beamformer, Dereverb, MMSE-LSA, Quantize, EOS, TurnController,
# Srota-Turn, LavaSR Restorer, Overtone 48 kHz, OmniVoice, Batched/Streaming Cohere, Nemotron Diarizer,
# VoxLock, Qwen3-TTS, Breeze-TTS-2, BargeInTracker, AsyncDelegator, SpeakerCard & Server suites
ctest --test-dir build --output-on-failure
```

- **Prebuilt Portable Tarball (`tools/package-release.sh`):** Builds a self-contained `-march=x86-64-v3` Linux Vulkan + CPU bundle with `$ORIGIN` RPATH and SHA-256 checksums; prebuilt Linux, Windows Vulkan, and macOS Apple Silicon archives ship on the [Releases page](https://github.com/ArifiLabs/llama-voice.cpp/releases).
- **Pre-Converted Open-License GGUFs:** Browse the **[ArifiLabs Local Voice AI (GGUF) Collection](https://huggingface.co/collections/ArifiLabs/local-voice-ai-gguf-6b1a2267c1ca6f3c94fb4723)** or pull a hardware tier directly via `llama-voice-cli --download tier1-cpu | tier2-allrounder | tier3-studio`.
- **Drop-In Integrations:** **[`docs/INTEGRATIONS.md`](./docs/INTEGRATIONS.md)** (Open-WebUI, Home Assistant Wyoming, OpenAI Realtime / Pipecat, `llama.cpp` co-execution) · **[`docs/RECIPES.md`](./docs/RECIPES.md)** · [`Dockerfile`](./Dockerfile) · **Home Assistant Add-on** ([`addon/`](./addon/DOCS.md)) · **Homebrew** · **Scoop** · **Arch AUR** ([`packaging/aur/PKGBUILD`](./packaging/aur/PKGBUILD)).

---

## Engineering Docs & Verified Receipts

- **[Latest Canonical Benchmark & Quality Facts (`docs/facts/v0.7.0.json`)](./docs/facts/v0.7.0.json)** · **[`CHANGELOG.md`](./CHANGELOG.md)** · **[Voice Production Playbook (`docs/VOICE-PRODUCTION-PLAYBOOK.md`)](./docs/VOICE-PRODUCTION-PLAYBOOK.md)** · **[AMD XDNA 2 NPU Sidecar Guide (`docs/NPU-XDNA2.md`)](./docs/NPU-XDNA2.md)** · **[`MINE` Entropy Study (`docs/MINE-ENTROPY-STUDY.md`)](./docs/MINE-ENTROPY-STUDY.md)** · **[Product Hub & Live A/B Lab (`arifilabs.com/llama-voice-cpp`)](https://arifilabs.com/llama-voice-cpp/)**
- *Historical receipts (`v0.1.0` to `v0.5.0`):*
  - **[`v0.5.0` Published Facts (`docs/facts/v0.5.0.json`)](./docs/facts/v0.5.0.json)** · **[R-031 `v0.4.3-rc16`](./docs/receipts/2026-12-08-v0.4.3-rc16-tree-beam-hotwords-vad-crop-report.md)** · **[R-030 `v0.4.3-rc15`](./docs/receipts/2026-12-07-v0.4.3-rc15-footprint-dpdf8-opt4-silence-wake-tts-report.md)** · **[R-029 `v0.4.3-rc14`](./docs/receipts/2026-12-07-v0.4.3-rc14-bf16-wake-lazy-ram-kwllr-report.md)** · **[R-028 `v0.4.3-rc13`](./docs/receipts/2026-12-07-v0.4.3-rc13-simd-mmse-llr-wake-report.md)** · **[R-027 `v0.4.3-rc12`](./docs/receipts/2026-12-07-v0.4.3-rc12-smart-eos-warmup-dereverb-wake-report.md)** · **[R-025 `v0.4.3-rc10`](./docs/receipts/2026-12-07-v0.4.3-rc10-vad-spotter-aec-res-beamformer-report.md)** · **[R-016 `v0.4.3-rc1`](./docs/receipts/2026-12-07-v0.4.3-rc1-wake-aec-quant-report.md)** · **[R-015 `v0.4.2`](./docs/receipts/2026-12-07-v0.4.2-dpdfnet-benchmark-report.md)** · **[R-012 `v0.4.0`](./docs/receipts/2026-12-06-v0.4.0-benchmark-report.md)**
- **[Turnkey Hardware-Agnostic Recipes & Profiles (`docs/RECIPES.md`)](./docs/RECIPES.md)** · **[Architecture Blueprint](./ARCHITECTURE.md)** · **[Tooling & Benchmarking Methodology](./docs/TOOLING-AND-METHODOLOGY.md)**

---

## License & Credits

MIT License (see [`LICENSE`](./LICENSE)). Built on top of [`ggml`](https://github.com/ggml-org/ggml) and ArifiLabs' portable `ggml-vulkan` RDNA3 optimizations from [`ArifiLabs/llama.cpp`](https://github.com/ArifiLabs/llama.cpp).
