# Receipt: Phase 1 End-to-End Native C++20/`ggml-vulkan` Reverb-TTS + HiggsDAC Engine & Server

- **Date:** 2026-12-05
- **Machine:** SER7 (`AMD Ryzen 7 7840HS` / `Radeon 780M Graphics`, Mesa `RADV PHOENIX`, `wave64`, `KHR_coopmat_m1`, UMA)
- **Lane / Run:** `HQ-001` / `R-003`
- **Live SER7 Voice Services:** Untouched (all server tests run on isolated ports `HTTP :18208` / `Wyoming :18207`)

---

## 1. Footprint & Binary Audit

| Artifact | Python Baseline (`Reverb-TTS` + `Higgs Codec`) | `llama-voice.cpp` Native C++20 / Vulkan | Improvement |
| :--- | ---: | ---: | :--- |
| Vocoder disk weights (`HiggsDAC`) | `768.28 MiB` (FP32 full codec) | **`42.67 MiB`** (`F16`) / **`85.24 MiB`** (`F32`) | **18.0×** (`F16`) / **9.0×** (`F32`) smaller |
| Acoustic LLM disk weights (`Reverb-TTS`) | `292.33 MiB` + tokenizer files | **`311.17 MiB`** (`Q8_0`, embedded 62k BPE) | Self-contained single GGUF |
| Combined runtime weights | `1,060.6 MiB` | **`353.84 MiB`** (`Q8_0` + `F16`) | **3.0×** smaller on disk |
| Native executable size | Python + PyTorch + HF + `ffmpeg` | **`253 KB`** CLI / **`336 KB`** HTTP+Wyoming server | Zero Python/PyTorch/`ffmpeg` |
| Startup model load time | `3,175 ms` | **`247 ms`** (shared Vulkan backend) | **12.9× faster** |
| Peak process RSS | `3,079 MB` (`bf16`) / `3,443 MB` (`fp32`) | **`425 MB`** ready / **`528 MB`** after 4 requests | **5.8×–7.2× smaller** |

---

## 2. Numerical, Acoustic & Intelligibility Parity Gates

All gates executed using built-in neutral preset voice `en_male_narrator_1` (`192` ref frames):

1. **BPE Tokenizer (`test_reverb_tts` Gate 1):** `PASS TOKENS_EXACT` (`39/39` exact token ID match vs HuggingFace `Qwen2Tokenizer`).
2. **`HiggsDAC` Vocoder vs PyTorch FP32 (`test_higgs_dac` on identical golden tokens, `F=109`, `104,640` samples):**
   - `higgs-dac-decoder-f32.gguf`: **`65.00 dB SNR`**, **`pearson_r = 1.000000`**, `rmse = 6.23e-5`, `max_abs = 8.83e-4`, `LSD = 0.31 dB`.
   - `higgs-dac-decoder-f16.gguf`: **`42.74 dB SNR`**, **`pearson_r = 0.999973`**, `rmse = 8.08e-4`, `max_abs = 1.27e-2`, `LSD = 1.36 dB`.
3. **`ReverbModel` Step-0 `log_probs` vs PyTorch FP32 (`test_reverb_tts` Gate 2, `2 × 109 × 1024`):**
   - `reverb-tts-q8_0.gguf`: **`cos = 0.999979`**, `rmse = 0.3225`, `top1 = 86.2%` (`188/218`).
   - `reverb-tts-f16.gguf`: **`cos = 0.999989`**, `rmse = 0.2405`, `top1 = 93.6%` (`204/218`).
4. **End-to-End Acoustic & Offline Round-Trip STT Intelligibility Check (Moonshine CPU, zero GPU/live-service touch):**
   - `native_fast_8step_short.wav` (`4.16 s`, `rms=0.0979`, `centroid=1942 Hz`): `"All systems are online and operating within normal parameters."` — **0.00% WER** (`9/9` words exact).
   - `native_studio_12step_short.wav` (`4.11 s`, `rms=0.1014`, `centroid=2079 Hz`): `"All systems are online and operating within normal parameters."` — **0.00% WER** (`9/9` words exact).
   - `native_fast_8step_medium.wav` (`14.64 s`, `rms=0.0975`, `centroid=2469 Hz`): **0.00% WER** (`30/30` words exact).
   - `native_studio_12step_medium.wav` (`14.52 s`, `rms=0.0962`, `centroid=2404 Hz`): **0.00% WER** (`30/30` words exact).

---

## 3. End-to-End Speed: Native C++20/`ggml-vulkan` (`Q8_0` + `F16` DAC) vs Python `bf16` CPU Baseline

| Workload | Audio (s) | Python `bf16` CPU (8 thr) | Native `llama-voice.cpp` (`Vulkan0`) | Speedup | Native RTF |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 8-step fast short (`F=109`, live Wyoming) | 4.16 | `1,566.8 ms` (`RTF 0.379`) | **`634.3 ms`** (warm server) | **2.47×** | **`0.152`** (`6.6×` RT) |
| 12-step studio short (`F=108`) | 4.11 | `1,888.8 ms` (`RTF 0.458`) | **`783.3 ms`** | **2.41×** | **`0.191`** (`5.2×` RT) |
| 8-step fast medium (`F=371`) | 14.64 | `4,384.6 ms` (`RTF 0.300`) | **`1,800.2 ms`** | **2.44×** | **`0.123`** (`8.1×` RT) |
| 12-step studio medium (`F=368`) | 14.52 | `5,210.0 ms` (`RTF 0.359`) | **`2,215.3 ms`** | **2.35×** | **`0.153`** (`6.6×` RT) |
| `HiggsDAC` vocoder alone (`4.36 s`) | 4.36 | `319.4 ms` | **`152.3 ms`** (`F16`) / **`179.8 ms`** (`F32`) | **2.10×** / **1.78×** | **`0.035`** (`28.6×` RT) |
| Studio FX DSP (`4.1 s` clip) | 4.12 | `36.7–62.6 ms` (`ffmpeg`) | **`0.67 ms`** (`StudioFxChain`) | **55×–93×** | `0.0002` |

---

## 4. Controlled ABBA Proof (`scripts/abba_bench.py`)

Same binary (`./build/test_higgs_dac --model models/higgs-dac-decoder-f16.gguf --iters 5`), 2 full `A → B → B → A` cycles (`8` runs), proving the `SNAKE MUL` graph fusion win after pre-shaping all 36 `Snake1D` alpha tensors as `[1, C]` leaf tensors:

- **Arm A (`GGML_VK_DISABLE_FUSION=1`):** `mean = 223.54 +/- 1.98 ms` (`min = 221.64`, `max = 226.32`)
- **Arm B (`GGML_VK_DISABLE_FUSION` unset, fused `SNAKE MUL`):** `mean = 152.25 +/- 2.51 ms` (`min = 150.60`, `max = 155.97`)
- **Delta:** **`-31.89%`** latency (**+46.8% throughput**), **strict non-overlapping `WIN`**.

---

## 5. Verification Commands Executed (`100% PASS`)

```bash
python3 scripts/gpu_lock.py --tag final-ctest -- ctest --test-dir build --output-on-failure
# 4/4 tests passed (test_studio_fx, test_ggml_vulkan, test_higgs_dac, test_reverb_tts) in 8.96 s

python3 scripts/gpu_lock.py --tag final-srv -- \
  python3 tests/test_server_e2e.py
# PASS: OpenAI HTTP (:18208 /health, /v1/models, /v1/audio/speech WAV & PCM) +
#       Wyoming TCP (:18207 Describe/Info, Synthesize, SynthesizeStart/Chunk/Stop/Stopped)
```
