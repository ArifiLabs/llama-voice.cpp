# R-007 — Verified 4-Engine A/B & Same-Binary ABBA Benchmark Report (`SER7`)

- **Date:** 2026-12-05
- **Hardware:** SER7 (AMD Ryzen 7 7840HS 8C/16T AVX-512 · AMD Radeon 780M iGPU, RDNA3, Mesa `RADV PHOENIX`, `wave64`, `KHR_coopmat_m1` · Unified DDR5 · Linux x64)
- **Test Discipline:** Quiet, settled SER7 (background voice services paused during measurement; GPU exclusivity lock via `scripts/gpu_lock.py`; isolated test ports `:18218` HTTP / `:18217` Wyoming; 3 runs median per case; `seed=42`; neutral voice-agnostic prompts & preset voices).
- **Binary Under Test:** Single unified C++20 `build/llama-voice-server` (`711 KB`) + `build/llama-voice-cli` (`627 KB`), zero Python / PyTorch / ONNX Runtime / Node.js / `ffmpeg` in the runtime hot path.
- **Raw Receipts:** `data/ab/ab_report.json`, `data/ab/abba_higgs_dac_fusion.json`, `data/ab/abba_reverb_kv.json` (git-ignored local listening WAV pairs in `data/ab/*.wav`).

---

## 1. Whole-Stack Voice Assistant Consolidation (Jarvis / Home Assistant)

Before pausing the live SER7 voice daemons for clean measurement, `systemctl --user show` reported the real production footprint of the legacy multi-runtime voice stack (`reverb-tts` + `kale-tts` + `stt`, excluding the LLM daemons):

| Metric | Legacy Multi-Daemon Voice Stack (Live SER7) | Unified `llama-voice-server` (All 4 Engines) | Delta / Improvement |
|---|---:|---:|---|
| **Process Count (TTS + Fast TTS + STT + Omni)** | 3–4 separate daemons (+ Node.js & `ffmpeg` child spawns) | **1 single process** (`711 KB` binary) | **Single zero-dep binary** |
| **Runtime Dependencies** | Python 3.12 + PyTorch + ONNX Runtime + Node.js + `ffmpeg` + `libtranscribe.so` | **C++20 + `ggml-vulkan` / `ggml-cpu`** | **Zero Python / Node / `ffmpeg`** |
| **Resident RAM (Idle / Ready)** | `3,267 MiB` (`3,070` Reverb + `162` Kale + `35` STT idle) | **`471.0 MB`** (all 4 engines + 13 voices loaded) | **`6.9×` smaller ready footprint** |
| **Peak RAM (Active Inference)** | **`3,591 MB`** (`2,939` Reverb + `477` Kale ORT + `176` STT ref) | **`706.2 MB`** (all 4 engines exercised) | **`5.08×` smaller peak RAM** |
| **Protocols Served Simultaneously** | Separate per-engine scripts/wrappers | **OpenAI HTTP** (`/v1/audio/*`) + **Home Assistant Wyoming TCP** | **Drop-in for HA, OpenWebUI, Jarvis** |
| **Idle VRAM Policy** | Permanently pinned (`3.07 GiB` Reverb resident) | **`--sleep-idle-seconds`** evicts GPU buffers & keeps `/health` `200` | **Zero VRAM contention with `llama.cpp`** |

---

## 2. Engine 1 — `Reverb-TTS` + `HiggsDAC` (`Vulkan0`) vs. Python PyTorch `bf16/int8` + `ffmpeg`

Same neutral preset voice (`en_male_narrator_1`), `seed=42`, same 3 prompts (short, medium, numbers/units), studio EQ/limiter active on both (zero-alloc native C++20 biquad/limiter vs `ffmpeg` pipe).

| Case | Audio | Python PyTorch `bf16/int8` + `ffmpeg` | `llama-voice.cpp` (`Vulkan0` `Q8_0`+`F16`) | Speedup | Latency Reduction | Round-Trip STT WER (Native vs Python) |
|---|---:|---:|---:|---:|---:|---|
| **Short (8-step fast)** | `4.16 s` | `1,525.4 ms` (`2.71× RT`) | **`611.8 ms` (`6.8× RT`)** | **`2.49×`** | **`-59.9%`** | **`0.00%`** vs `0.00%` (exact) |
| **Short (12-step studio)** | `4.11 s` | `1,873.1 ms` (`2.20× RT`) | **`753.5 ms` (`5.5× RT`)** | **`2.49×`** | **`-59.8%`** | **`0.00%`** vs `0.00%` (exact) |
| **Medium (8-step fast)** | `12.76 s` | `3,528.2 ms` (`3.62× RT`) | **`1,572.7 ms` (`8.1× RT`)** | **`2.24×`** | **`-55.4%`** | **Exact transcript match** vs Python (`0.00%` diff) |
| **Numbers/Units (8-step)** | `12.08 s` | `3,824.7 ms` (`3.78× RT`) | **`1,464.2 ms` (`8.3× RT`)** | **`2.61×`** | **`-61.7%`** | **`5.0%`** vs `15.0%` (**3× fewer errors**) |
| **Model Load Time** | — | `3,022.3 ms` | **`353 ms` cold / `1,661 ms` 4-engine ready** | **`8.5×` cold** | — | — |
| **Standalone Peak RSS** | — | `2,938.7 MB` (`3,070 MiB` systemd) | **`420.9 MB`** (`test_reverb_tts`) | **`6.98×` smaller** | — | — |

- **Numerical Parity Gates (`ctest`):**
  - BPE Tokenizer: **`39/39 TOKENS_EXACT`**
  - Transformer Step-0 Log-Probs vs PyTorch FP32: **`cos = 0.999979`**, `top1 = 86.2%`
  - `HiggsDAC` Vocoder vs PyTorch FP32 (`f32` GGUF): **`SNR = 65.00 dB`**, **`pearson_r = 1.000000`**, `rmse = 6.23e-5`
  - Note on `medium` prompt WER (`0.0714` identically on both native & Python): Moonshine STT formats spoken `"C plus plus"` as `"C++"`; native and Python Reverb produce the **exact same transcript word-for-word**. On `numbers`, Python's text normalizer misread `"780M"` as `"780 million"`, whereas native `llama-voice.cpp` pronounced `"780M"` cleanly.

---

## 3. Engine 2 — `Kale-TTS Nano` (Pure C++20 AVX-512) vs. Python + ONNX Runtime + Node.js

Single self-contained `models/kale-nano.gguf` (`22.62 MiB`, all 10 US/UK voices + embedded CMUdict lexicons + neural `KG2P` BiGRU) vs. Python + ONNX Runtime + Node.js `to_ids.mjs` frontend.

| Case | Audio | Legacy E2E (Node.js FE + ORT Model) | `llama-voice.cpp` E2E (C++ FE + AVX-512) | E2E Speedup | Native Speed | Round-Trip WER (Native vs ORT) |
|---|---:|---:|---:|---:|---:|---|
| **Short (US `kenzie`)** | `3.95 s` | `238.6 ms` (`200.7` Node + `37.9` ORT) | **`44.28 ms`** (`0.02 ms` C++ FE!) | **`5.39×`** | **`89.2× RT`** | **`0.00%`** vs `0.00%` |
| **Short (UK `jack`)** | `3.77 s` | — | **`39.96 ms`** | — | **`94.5× RT`** | **`0.00%`** |
| **Medium (US `kenzie`)** | `11.29 s` | `281.7 ms` (`187.9` Node + `93.9` ORT) | **`113.68 ms`** | **`2.48×`** | **`99.4× RT`** | **Exact match** vs ORT |
| **Numbers/Units (`kenzie`)** | `9.70 s` | `346.8 ms` (`259.2` Node + `87.6` ORT) | **`100.33 ms`** | **`3.46×`** | **`96.7× RT`** | **`15.0%`** vs `25.0%` |
| **Standalone Peak RSS** | — | `476.5 MB` (Python+ORT, excl. Node) | **`69 MB` load / `80–113 MB` peak** | **`4.2–6.9×` smaller** | — | — |

- **Numerical Parity Gates (`test_kale_tts`):** **`cos = 1.000000`** (`69–97 dB SNR`) across all 8 neural stages (`bert_out`, `durations 0/69`, `f0`, `n_pred`, `asr`, `dec_out`, `head_out`, `head_out_b`); full waveform **`cos = 0.999608`** (`31.06 dB SNR`).
- **A/B Quality Note:** On technical abbreviations (`"24 kHz"`, `"780M"`), Kale's lightweight G2P still occasionally drifts (`"24 keys"`). We will extend the built-in unit table in `TextNormalizer` in a quick follow-up while preserving `0.00%` WER on natural speech.

---

## 4. Engine 3 — `Moonshine` Streaming STT (`Vulkan0`) vs. Reference `libtranscribe.so` (`Vulkan0`)

Head-to-head on the exact same 6 generated WAV clips (including built-in C++20 Hann-windowed sinc resampling `24 kHz → 16 kHz` inside `llama-voice-server`).

| Clip | Audio | Ref `libtranscribe.so` (`Vulkan0`) | `llama-voice.cpp` (`Vulkan0`) | Speedup | Native Speed | Transcript Parity vs Ref |
|---|---:|---:|---:|---:|---:|---|
| `reverb_short` | `4.16 s` | `128.0 ms` (`32.5× RT`) | **`114.5 ms`** | **`1.12×`** | **`36.3× RT`** | **EXACT MATCH (`0.00%` WER)** |
| `reverb_medium` | `12.76 s` | `596.4 ms` (`21.4× RT`) | **`408.9 ms`** | **`1.46×`** | **`31.2× RT`** | **EXACT MATCH (`0.00%` WER)** |
| `reverb_numbers` | `12.08 s` | `586.7 ms` (`20.6× RT`) | **`396.9 ms`** | **`1.48×`** | **`30.4× RT`** | **EXACT MATCH (`0.00%` WER)** |
| `kale_short` | `3.95 s` | `133.1 ms` (`29.7× RT`) | **`112.6 ms`** | **`1.18×`** | **`35.1× RT`** | **EXACT MATCH (`0.00%` WER)** |
| `kale_medium` | `11.29 s` | `496.8 ms` (`22.7× RT`) | **`370.4 ms`** | **`1.34×`** | **`30.5× RT`** | **EXACT MATCH (`0.00%` WER)** |
| `kale_numbers` | `9.70 s` | `399.6 ms` (`24.3× RT`) | **`324.5 ms`** | **`1.23×`** | **`29.9× RT`** | **EXACT MATCH (`0.00%` WER)** |

- **Result:** **`6/6` exact character-for-character transcript match** (`0.00%` WER) while running **`1.12× – 1.48×` faster** than the reference Vulkan library, with zero separate process or Python/ctypes glue.

---

## 5. Engine 4 — `LFM3-Omni` Audio Encoder Bridge (`Vulkan0`)

Direct selective loader reading **`117 MiB`** of audio + multimodal projector tensors straight out of stock `mmproj-LFM3-Omni-2B-Q8_0.gguf` (`483 MiB`, skipping `366 MiB` of unused vision/gen weights — **`-75.8%` footprint**).

| Clip | Audio | Output Audio Tokens | GPU Encode (`Vulkan0`) | Total HTTP End-to-End | GPU Realtime Factor | CPU vs Vulkan Parity |
|---|---:|---:|---:|---:|---:|---|
| `reverb_short` | `4.16 s` | `52 × 2048` | **`15.0 ms`** | `51.5 ms` (`80.8× RT`) | **`278.1× RT`** | **`cos = 0.999862`** |
| `reverb_medium` | `12.76 s` | `160 × 2048` | **`45.2 ms`** | `157.7 ms` (`80.9× RT`) | **`282.5× RT`** | **`cos = 0.999862`** |

---

## 6. Controlled Same-Binary ABBA Proofs (`scripts/abba_bench.py`)

Each test runs `A → B → B → A` (2 full cycles = 8 runs after 1 warmup) on the **exact same binary** via environment kill-switches under `scripts/gpu_lock.py`:

| Optimization | Arm A (Off) | Arm B (On) | Delta | Strict Non-Overlapping? | Verdict |
|---|---:|---:|---:|---|---|
| **Reverb-TTS In-Place KV Cache** (`GGML_ARIFI_REVERB_KV_INPLACE=0` vs `1`, `fast_8step_medium`) | `1,777.4 ± 8.1 ms` (`1770.5–1788.5`) | **`1,746.9 ± 3.7 ms`** (`1744.0–1752.4`) | **`-1.72%`** (`-3.3%` process wall) | **YES** (`max B < min A`) | **WIN** |
| **HiggsDAC Vulkan Fusion** (`GGML_VK_DISABLE_FUSION=1` vs `0`, `f32` `test_higgs_dac`) | `253.9 ± 15.8 ms` (`244.9–277.5`) | **`247.2 ± 4.2 ms`** (`244.7–253.5`) | **`-2.62%`** (`3.8×` tighter σ) | No (1 outlier overlap) | **MARGINAL** |

---

## 7. Local A/B Blind-Listening WAV Pairs (`data/ab/`, Git-Ignored)

All neutral A/B listening clips are saved locally on SER7 for side-by-side playback before any public release:
- `data/ab/reverb_8step_short_{python,native}.wav` (`4.1 s`, `0.00%` WER)
- `data/ab/reverb_12step_short_{python,native}.wav` (`4.1 s`, studio preset, `0.00%` WER)
- `data/ab/reverb_8step_medium_{python,native}.wav` (`12.8 s`, exact transcript match)
- `data/ab/reverb_8step_numbers_{python,native}.wav` (`12.1–14.4 s`, native 3× lower WER)
- `data/ab/kale_short_ort.wav` vs `data/ab/kale_kenzie_short_native.wav` (`3.95 s`, `0.00%` WER)
- `data/ab/kale_medium_ort.wav` vs `data/ab/kale_kenzie_medium_native.wav` (`11.3 s`, exact match)
- `data/ab/kale_kenzie_numbers_native.wav` vs `data/ab/kale_numbers_ort.wav`
- `data/ab/kale_jack_short_native.wav` (`3.77 s`, UK voice, `0.00%` WER)
