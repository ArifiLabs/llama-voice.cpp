# Receipt: Phase 1 Kickoff — Tooling, Model Census, Python Baseline & `ggml-vulkan` Bring-Up

- **Date:** 2026-12-05
- **Machine:** SER7 (`AMD Ryzen 7 7840HS` / `Radeon 780M Graphics`, Mesa `RADV PHOENIX`, `wave64`, `KHR_coopmat_m1`, UMA)
- **Lane / Run:** `HQ-001` / `R-002`
- **ggml Reference:** ArifiLabs staged `arifi-v121-rc3-b98846ff51` (`libggml*.so`, zero ABI diff vs `products/llama.cpp/source/ggml/include`)

---

## 1. Starter Tooling Verified (`scripts/`)

All 5 scripts from `docs/TOOLING-AND-METHODOLOGY.md` are implemented and verified live on SER7:
- `scripts/gpu_lock.py` — atomic `GPU-BUSY-<tag>.marker` lock + AMD `sysfs` & `/proc/meminfo` snapshots
- `scripts/profile_vk.py` — `GGML_VK_PERF_LOGGER=1` parser sorted descending by total µs + GFLOPS/GB/s summary
- `scripts/abba_bench.py` — same-binary `A → B → B → A` env-switch harness
- `scripts/inspect_gguf.py` — GGUF & SafeTensors census (by dtype, module group, `wave64` K-alignment flags)
- `scripts/voice_sweep.py` — WAV parity (SNR dB, max-abs, RMSE, Pearson r, STFT LSD dB), token exact-match, and WER

---

## 2. Model Tensor Census (`scripts/inspect_gguf.py`)

### A. `Reverb-TTS` (`model/safetensors/int8/model.safetensors`)
- **Total:** `440` tensors, `297,525,603` params, **`292.33 MiB`** (`I8` per-channel symmetric + `F16` scales + `BF16` norms/heads)
- **RADV `wave64` alignment:** **`0` non-`wave64`-aligned `K` dims** across all 24 Qwen3 layers (`K ∈ {256, 768, 1024, 1536, 2048}`).
- **Runtime architecture findings:**
  - Student distilled CFG (`cfg.mode = "student"`): batch size `B = 1` per utterance (no 2× CFG batch doubling).
  - Bidirectional full attention over prefix (`[text, ref_audio]`, cached once in KV cache) and target (`F` frames); `polish_bias` adds a scalar bias to attention scores on reference-audio positions during the 2 polish passes.
  - Per-pass head slicing: `steps` main passes project only codebooks `0..1` (`2050 × 1024`), polish 1 projects `2..7` (`6150 × 1024`), polish 2 projects `4..7` (`4100 × 1024`).

### B. `Higgs Audio V2 Codec` (`higgs-codec/model.safetensors`)
- **Total raw file:** `527` tensors, `201,400,553` params, **`768.28 MiB` (FP32)**
- **Synthesis-unused modules (stripped for runtime vocoder bundle):**
  - `semantic_model.*` (HuBERT 12L): `360.00 MiB`
  - `acoustic_encoder.*`: `195.75 MiB`
  - `encoder_semantic.*` + `decoder_semantic.*` + `fc` + `fc1`: `125.52 MiB`
- **Synthesis-only decoder footprint:**
  - `acoustic_decoder.*`: **`77.20 MiB` FP32** (`~38.6 MiB` F16)
  - Pre-folded `quantizer.decode + fc2`: `8 × 1024 × 256` = **`8.00 MiB` FP32** (`4.00 MiB` F16) + `[256]` bias (collapses 8 codebook lookups + 8 linear projections + `fc2` into a single lookup-sum + bias with zero quality loss)
  - **Total stripped decoder bundle:** **`~85.2 MiB` FP32 (`~42.6 MiB` F16) — a 9.0×–18.0× footprint reduction** with zero quality loss.

---

## 3. Read-Only Python Baseline (`bench/profile_reverb_baseline.py`)

Measured read-only with the built-in neutral preset voice (`en_male_narrator_1`, `192` ref frames), `8` CPU threads, `seed=42`, without touching any live service:

| Variant / Utterance | Audio (s) | Prefix KV (ms) | Main Steps (ms) | Polish 2× (ms) | Higgs DAC (ms) | `ffmpeg` FX (ms) | Total (ms) | RTF | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` 8-step short (`F=109`) | 4.13 | 168.0 | 806.5 (100.8/step) | 206.6 | 319.4 | 62.6 | **1,566.8** | **0.379** | 3,079 |
| `bf16` 12-step short (`F=108`) | 4.12 | 146.1 | 1,173.2 (97.8/step) | 202.5 | 325.4 | 36.7 | **1,888.8** | **0.458** | 3,079 |
| `bf16` 8-step medium (`F=371`) | 14.64 | 195.0 | 2,318.8 (289.9/step) | 584.3 | 1,238.4 | 40.0 | **4,384.6** | **0.300** | 3,079 |
| `bf16` 12-step medium (`F=368`) | 14.51 | 200.6 | 3,226.9 (268.9/step) | 517.3 | 1,216.4 | 40.0 | **5,210.0** | **0.359** | 3,079 |
| `fp32` 8-step short (`F=109`) | 4.13 | 312.5 | 1,653.6 (206.7/step) | 431.3 | 328.0 | 37.8 | **2,767.4** | **0.670** | 3,443 |
| `fp32` 12-step short (`F=108`) | 4.12 | 365.1 | 2,297.7 (191.5/step) | 385.4 | 303.3 | 37.6 | **3,394.6** | **0.824** | 3,443 |

- **Model load (`bf16`):** `3,175 ms` (`2,210 MB` post-load RSS; `3,079 MB` peak RSS)
- **Reference speaker enrollment (`4.16 s` WAV -> `104` frames):** `634 ms` (`RTF 0.153`) under `bf16`, `488 ms` (`RTF 0.117`) under `fp32`.
- Golden FP32 reference tensors (`input_ids`, `ref_codes`, `gen_codes`, `quantized_acoustic`, `raw_audio`) and WAVs saved locally under git-ignored `data/golden/`.

---

## 4. `ggml-vulkan` CMake Bring-Up & Op Parity (`test_ggml_vulkan`)

Command:
```bash
python3 scripts/gpu_lock.py --tag vk-smoke -- ctest --test-dir build --output-on-failure -V
python3 scripts/profile_vk.py --tag vk-prof --top 20 -- ./build/test_ggml_vulkan
```

- **`ctest`:** `2/2` PASSED (`test_studio_fx`, `test_ggml_vulkan`).
- **Per-op parity (`Vulkan0` vs CPU FP32) & GPU kernel timing (`GGML_VK_PERF_LOGGER=1`):**

| Phase 1 Primitive | Parity vs Reference | Avg GPU Time (`GGML_VK_PERF_LOGGER`) | Notes |
| :--- | :--- | ---: | :--- |
| `MUL_MAT` (`F16×F32`, `2048×108×1024`) | `49.5 dB SNR`, `rmse=4.46e-3` | `331.8 µs` (`1.41 TFLOPS`) | Qwen3-24L FFN shape on `KHR_coopmat_m1` |
| `RMS_NORM + ROPE_EXT` (NeoX, `128×12×108`) | `108.5 dB SNR`, `max=8.58e-5` | `125.7 µs` | Auto-fused into `RMS_NORM_MUL_ROPE` |
| `FLASH_ATTN_EXT` (GQA 2:1, `q=128, kv=320` + bias) | `54.3 dB SNR`, `max=3.49e-4` | `255.5 µs` (`1.14 TFLOPS`) | Supports Reverb non-causal polish bias mask |
| `CONV_1D` dilated (`K=7, C=64, d=3, L=256`) | `71.2 dB SNR`, `max=8.72e-4` | `80.1 µs` (`34.1` im2col + `46.0` mm) | Higgs DAC residual unit |
| `CONV_TRANSPOSE_1D` (`128→64, K=4, s=2`) | `133.2 dB SNR`, `max=9.54e-7` | `699.4 µs` | Direct F32 Vulkan op |
| **`MUL_MAT + COL2IM_1D`** (`128→64, K=4, s=2`) | `71.1 dB SNR`, `max=5.88e-4` | **`160.5 µs`** (`39.4` mm + `121.1` col2im) | **4.36× faster** than `CONV_TRANSPOSE_1D` |
| **`Snake1D`** (`C=64, L=1024`) | `143.3 dB SNR`, `max=7.15e-7` | **`90.7 µs`** | Auto-fused into single `SNAKE MUL` shader |
