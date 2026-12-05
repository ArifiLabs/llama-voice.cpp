# Phase 3 Receipt — Pure C++20 `Kale-TTS Nano`, `LFM3-Omni` Audio Bridge & Unified 4-Engine Server

- **Date:** 2026-12-05
- **Machine:** SER7 (AMD Ryzen 7 7840HS / Radeon 780M RDNA3, Mesa `RADV PHOENIX`, `wave64`, `KHR_coopmat_m1`, Linux x64)
- **Lane / Run:** `HQ-001` / `R-006`
- **Deliverables:**
  1. **Track 3A — `Kale-TTS Nano` Pure C++20 / `ggml-cpu` Engine** (zero ONNX Runtime, zero Python, zero Node/QuickJS/espeak)
  2. **Track 3B — `LFM3-Omni-2B` Audio Encoder Bridge** (`ggml-vulkan` / CPU, selective `117 MiB` weight loader directly from `mmproj-LFM3-Omni-2B-Q8_0.gguf`)
  3. **Unified 4-Engine `llama-voice-cli` (`627 KB`) & `llama-voice-server` (`711 KB`)** serving OpenAI HTTP (`:18208`) + Home Assistant Wyoming TCP (`:18207`)

---

## 1. Track 3A — `Kale-TTS Nano` (`tools/convert_kale_gguf.py` + `src/models/kale_tts.cpp`)

### Self-Contained Footprint
- **Converter:** `tools/convert_kale_gguf.py` uses a zero-dependency wire-format ONNX protobuf parser to pack the entire model into **one single `22.62 MiB` GGUF (`models/kale-nano.gguf`)**:
  - Neural trunk in `F16`/`F32` (6-iteration shared PL-BERT ALBERT, 6 BiLSTMs, F0/N & Decoder AdainResBlk1d stacks, 4-block ConvNeXt Vocos harmonic/noise iSTFT head).
  - All 10 voices (`kenzie`, `simone`, `amy`, `frankie`, `darlene`, `owen`, `toby`, `jack`, `earl`, `magnus`) packed at `208 bytes/voice` (stripping the unused `5.2 MiB` Kokoro style tables verified to multiply by `0.0`).
  - Complete embedded US (`en-us`) and UK (`en-gb`) English frontends: zero-allocation binary-search sorted CMUdict lexicons (`~5.4 MiB`) + neural `KG2P` BiGRU/Attention G2P fallback models (`~3.3 MiB`) + exact `kn_ipa` mapping.

### Numerical Parity vs ONNX Runtime (`tests/test_kale_tts.cpp`)
Verified stage-by-stage against golden intermediate tensors extracted from `kale-tts-1-nano.onnx`:

| Stage | Cosine Sim vs ORT | SNR (dB) | Status |
| :--- | :---: | :---: | :---: |
| `bert_out` (`[69, 192]`) | `1.000000` | `74.98 dB` | PASS |
| `durations` (`69` tokens, `T=158`) | Exact (`0 / 69` mismatches) | Exact | PASS |
| `f0` (`[316]`, clamped + unvoiced) | `1.000000` | `97.26 dB` | PASS |
| `n_pred` (`[316]`) | `1.000000` | `91.85 dB` | PASS |
| `asr` (`[192, 158]`) | `1.000000` | `80.24 dB` | PASS |
| `dec_out` (`[128, 316]`) | `1.000000` | `69.17 dB` | PASS |
| `head_out` (`[316, 1282]`) | `1.000000` | `77.81 dB` | PASS |
| `head_out_b` (`[316, 96]`) | `1.000000` | `80.16 dB` | PASS |
| `waveform` (`94,800` samples, injected noise) | `0.999608` | `31.06 dB` | PASS |
| Offline Round-Trip STT (`kenzie` short, `kenzie` 11.3s medium, `jack` GB short) | — | **`0.00% WER`** | PASS |

### Performance & Memory vs Python + ONNX Runtime Baseline (8 CPU Threads)

| Metric | Python + ONNX Runtime (+ Node FE) | Native C++20 / `ggml-cpu` (`llama-voice.cpp`) | Delta |
| :--- | :---: | :---: | :---: |
| Short utterance (`3.77–3.95 s`, US `kenzie` / UK `jack`) | `35.1 ms` (model only, excl. Node FE) | **`38.4–43.0 ms`** (`92–98× RT`, incl. `0.02 ms` C++ FE!) | Parity (~`100× RT` on Wyoming!) |
| Medium utterance (`11.29 s`, 2 sentences) | `91.8 ms` (model only) | **`119.4 ms`** (`94.6× RT`, incl. `0.06 ms` C++ FE) | Zero ORT/Node/Python |
| Peak RSS | `238.6 MB` (+ `~60 MB` Node) | **`80.3–113.2 MB`** (`69.0 MB` at load) | **`2.6–3.7×` smaller** |
| Runtime Dependencies | Python + `onnxruntime` + `numpy` + Node/QuickJS | **Zero** (one `627 KB` binary + `22.6 MiB` GGUF) | Self-contained |

---

## 2. Track 3B — `LFM3-Omni-2B` Audio Encoder Bridge (`src/models/omni_bridge.cpp`)

- **Selective Loader:** Reads ONLY the `117 MiB` audio encoder + `mm.a` multimodal projector tensors directly from `mmproj-LFM3-Omni-2B-Q8_0.gguf` (`483.33 MiB` total), skipping `366 MiB` of unused vision (`v.*`) and audio-generation (`a.gen.*`) weights.
- **Architecture Parity:** Exact port of `LFM3A` (`16 kHz` -> Slaney 128-bin log10-mel via unit-stride AVX-512 factored `25×16` RFFT -> 8× causal stride-2 conv downsampler -> 17-layer hybrid `SSM_CONV` + GQA-8/4 QK-Norm NeoX RoPE sliding-window `W=32` SwiGLU stack -> `mm.a` 2048-dim GELU-ERF projector).
- **Verified Gates (`tests/test_omni_bridge.cpp`):**
  - `Vulkan0` vs `CPU` numerical parity: **`cos = 0.999862`** (`[52 × 2048]`, `rms = 0.0520`).
  - Latency (`4.11 s` 24 kHz audio): **`17.42 ms`** GPU neural encode (`236× RT`), **`61.6 ms`** total including 24→16 kHz sinc resample + mel (`66.7× RT`).
  - `GGML_VK_PERF_LOGGER=1` confirmed `RMS_NORM_MUL_ROPE` (`24.9 us/layer`), `RMS_NORM_MUL` (`16.8 us/layer`), `SSM_CONV` (`14.4 us/layer`), and `MUL_MAT q8_0` (`1.4–2.04 TFLOPS` via `coopmat1-int8`).

---

## 3. Unified 4-Engine Server & Full Test Suite Scorecard

- **Binaries:** `build/llama-voice-cli` (`627 KB`), `build/llama-voice-server` (`711 KB`).
- **Full `ctest` suite:** **`8/8 (100%) PASS`** in `10.86 s`:
  `test_studio_fx`, `test_text_normalizer`, `test_ggml_vulkan`, `test_higgs_dac`, `test_reverb_tts`, `test_moonshine_stt`, `test_kale_tts`, `test_omni_bridge`.
- **Unified 4-Engine `llama-voice-server` E2E (`tests/test_server_e2e.py`, isolated ports `:18208` / `:18207`):**
  - Hosts `Reverb-TTS + HiggsDAC` (`Vulkan0`), `Kale-TTS Nano` (`CPU`, 10 voices), `Moonshine-STT` (shared `Vulkan0`), and `LFM3-Omni` (shared `Vulkan0`) simultaneously in **one `711 KB` process**.
  - **Cold load (all 4 engines + 13 voices):** **`353 ms`** (`470.8 MB` RSS at ready, `646.7 MB` peak after full multi-protocol workload — `4.8×` smaller than Python `Reverb-TTS` alone!).
  - **OpenAI HTTP (`/v1/models`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/embeddings`):**
    - Reverb WAV (`4.16 s`) -> Moonshine STT -> **`0.00% WER`**
    - Kale WAV (`3.77 s`, `voice=jack`) in **`46.6 ms`** (`80.9× RT`) -> Moonshine STT (`112.6 ms`) -> **`0.00% WER`**
    - LFM3-Omni `/v1/audio/embeddings` (JSON + raw `?format=f32`): `[52 × 2048]` in **`53.7 ms`** warm (`77.5× RT`)
  - **Wyoming TCP (`Describe`, `Synthesize`, `SynthesizeStart/Chunk/Stop`, `Transcribe`):**
    - Advertises all `13` voices (`Reverb` + `Kale`) + `Moonshine ASR`
    - Reverb one-shot (`4.16 s`): **`610.1 ms`** (`6.8× RT`)
    - Kale one-shot (`3.77 s`, `voice=jack`): **`37.7 ms`** (**`100.0× RT`**)
    - Wyoming ASR (`3.77 s`): **`109.3 ms`** (`34.5× RT`) -> **`0.00% WER`**
