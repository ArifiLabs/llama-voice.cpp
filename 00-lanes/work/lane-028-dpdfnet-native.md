# L-028: Native C++20 SIMD `Ceva-IP/DPDFNet` Speech Enhancement Engine (8/16/48 kHz HR, 0 VRAM)

## Status
**DONE — Verified on Quiet SER7, Promoted to Live SER7 Default (`voice-unified.service`), Published to Hugging Face & GitHub `v0.4.2`**
- Built with zero compiler warnings (`-Wall -Wextra -Wpedantic`) linked against `arifi-v122-rc4`, **`21/21` GPU+CPU `ctest` PASS**, exact ORT parity across all 6 checkpoints (`131–134 dB` F32, `40.7–45.8 dB` Q8_0), **`4.74×–7.44×` faster than ONNX Runtime `1.32.0`** on 1 CPU thread (`0` VRAM) via **`Pack16` Broadcast-VNNI512** + `CHUNK=8` + exact polyphase FIR resampler (`137×` faster resampling).
- Coupled real-time `DPDFNet → Silero VAD → Moonshine` streaming + `DPDFNet`-assisted Stage-2 wake verification verified on isolated `:18125/:18131` servers: **`4.84×` faster RT-EOS (`67.8 ms` vs `328.3 ms`)**, **`-42.5%` lower AVG WER (`4.6%` vs `8.0%`)**, **`-226 MB` RAM**, **`+75%` noisy Stage-2 wake recoveries (`0%` false accepts)**. Full receipt: [`docs/receipts/2026-12-07-v0.4.2-dpdfnet-benchmark-report.md`](../../docs/receipts/2026-12-07-v0.4.2-dpdfnet-benchmark-report.md).
- Uploaded 4 Apache-2.0 `Q8_0` GGUFs to `angeloarifi/llama-voice-gguf` and wired into `llama-voice-cli --download` (FIPS-180-4 SHA-256 verified).

## Architecture & Engineering Highlights

1. **Zero-PyTorch, Zero-`onnx`-Package Converter (`tools/convert_dpdfnet_to_gguf.py`):**
   - Pure Python stdlib + NumPy ONNX protobuf parser supporting all 8 official Apache-2.0 `Ceva-IP/DPDFNet` streaming ONNX checkpoints (`8 kHz`, `16 kHz ERB+DF`, and `48 kHz HR Mag+DF`; `0`/`2`/`4`/`8` DPRNN blocks).
   - Offline exact algebraic fusion of `df_conv0.1` (`2× [32,1,3,3]`) + `df_conv0.2` (`[64,64,1,1] + b`) → single `[64,2,3,3]` conv (`4×` fewer MACs).
   - Canonicalizes all bidirectional DPRNN `intra_gru` and unidirectional `inter`/`emb`/`df` GRUCells into uniform `[z, r, n]` gate order with fused `bz = b_iz + b_hz`, `br = b_ir + b_hr`.
   - Selective GGML `Q8_0` quantization exclusively on large recurrent GRU & `GroupedLinear` matrices while keeping all convolutions, biases, LayerNorms, filterbanks, and EMA states in exact FP32:
     - `baseline-q8_0.gguf`: **`2.42 MiB`** (`3.60×` smaller than `8.72 MB` ONNX)
     - `dpdfnet2-q8_0.gguf`: **`2.79 MiB`** (`3.65×` smaller than `10.18 MB` ONNX)
     - `dpdfnet4-q8_0.gguf`: **`3.17 MiB`** (`3.67×` smaller than `11.63 MB` ONNX)
     - `dpdfnet8-q8_0.gguf`: **`3.91 MiB`** (`3.72×` smaller than `14.54 MB` ONNX)
     - `dpdfnet2_48khz_hr-q8_0.gguf`: **`3.08 MiB`** (`3.41×` smaller than `10.49 MB` ONNX)
     - `dpdfnet8_48khz_hr-q8_0.gguf`: **`4.19 MiB`** (`3.55×` smaller than `14.86 MB` ONNX)

2. **Pure C++20 SIMD Engine (`include/llama_voice/dpdfnet.hpp`, `src/models/dpdfnet.cpp`):**
   - **0 Bytes GPU VRAM**, zero Python, zero ONNX Runtime, isolated per-stream `State` (~200 KB) for full concurrent requests.
   - General mixed-radix Cooley-Tukey exact RFFT/IRFFT (`N = 160, 320, 960`) + Vorbis analysis/synthesis window (`w[n]^2 + w[n+hop]^2 == 1.0`), fixing upstream `infer_dpdfnet_onnx.py`'s 20 ms end-of-utterance tail clipping via full `2*n_fft` flush padding.
   - Zero-transpose channels-last `[F, 64]` layout, transposed `[3, 64]`/`[64, 64]` 4-bin AVX-512F outer-product convolutions, AVX-512F/AVX2 Cody-Waite degree-5 vectorized `exp`/`sigmoid`/`tanh` GRU gates (`< 2e-7` rel err), and vectorized `LayerNorm` & `df_convp`.
   - 512-bit AVX-512 VNNI (`_mm512_dpbusd_epi32`) 4×4 register-tiled GEMM with chunk-batched DPRNN (`T`-way `intra_gru.w_hh` reuse + batched `W_ih` across all 5 backbone GRUs) and zero heap allocations in the hot path.
   - Runtime kill-switches for same-binary ABBA proof: `GGML_ARIFI_DPDFNET_VNNI`, `GGML_ARIFI_DPDFNET_ROW_Q8`, `GGML_ARIFI_DPDFNET_CHUNK`, `GGML_ARIFI_DPDFNET_PROFILE`.

3. **Auto-Detection & Full-Band 48 kHz Integration (`src/cli/main.cpp`, `src/server/main.cpp`):**
   - `DpdfNetModel::is_dpdfnet_gguf(path)` auto-detects `"dpdfnet"` vs Inworld `"voice_isolator"` GGUFs.
   - CLI `--denoise <gguf>` supports `--blend` and `--attn-limit-db`, preserving native `48,000 Hz` output with `48 kHz HR` models (zero downsampling to 16 kHz).
   - Server `--audio-filter-model <gguf>` keeps DPDFNet permanently hot on CPU (`0` VRAM, never evicted or waking GPU under `--idle-sleep-s`), exposes `"dpdfnet"` in `/health` `loaded_engines`, and adds `POST /v1/audio/denoise` (WAV/FLAC/MP3/Opus/PCM, bit-identical to CLI `max_diff=0.000000`).

## Quality Parity Gate vs Official `Ceva-IP/DPDFNet` ONNX Runtime (Verified)

Measured on real speech mixed with `+5.0 dB` SNR broadband noise:

| Checkpoint | Precision / Mode | Size | SPEC SNR vs ORT | WAV Pearson `r` | SI-SNR Gain (Noisy → Clean) |
|---|---|---:|---:|---:|---|
| `dpdfnet2` (16 kHz) | `F32` (`T=1` & `T=8`) | `9.54 MiB` | **`133.48 dB`** | **`1.000000`** | ORT `12.87 dB` vs C++ **`12.87 dB`** (`-0.000 dB`) |
| `dpdfnet2` (16 kHz) | `Q8_0` per-block (`ROW_Q8=0`) | `2.79 MiB` | **`48.86 dB`** | **`0.999995`** | ORT `12.87 dB` vs C++ **`12.87 dB`** (`-0.009 dB`) |
| `dpdfnet2` (16 kHz) | `Q8_0` VNNI512 (`ROW_Q8=1`) | `2.79 MiB` | **`43.14 dB`** | **`0.999983`** | ORT `12.87 dB` vs C++ **`12.86 dB`** (`-0.010 dB`) |
| `baseline` (16 kHz) | `Q8_0` VNNI512 | `2.42 MiB` | **`44.78 dB`** | **`0.999988`** | ORT `12.74 dB` vs C++ **`12.74 dB`** (`-0.004 dB`) |
| `dpdfnet8` (16 kHz) | `Q8_0` VNNI512 | `3.91 MiB` | **`39.81 dB`** | **`0.999958`** | ORT `13.29 dB` vs C++ **`13.28 dB`** (`-0.008 dB`) |
| `dpdfnet2_48khz_hr` (48 kHz) | `F32` (`T=1` & `T=8`) | `9.83 MiB` | **`131.08 dB`** | **`1.000000`** | ORT `14.39 dB` vs C++ **`14.39 dB`** (`-0.000 dB`) |
| `dpdfnet2_48khz_hr` (48 kHz) | `Q8_0` VNNI512 | `3.08 MiB` | **`43.87 dB`** | **`0.999986`** | ORT `14.39 dB` vs C++ **`14.40 dB`** (`+0.008 dB`) |
| `dpdfnet8_48khz_hr` (48 kHz) | `Q8_0` VNNI512 | `4.19 MiB` | **`40.26 dB`** | **`0.999967`** | ORT `14.51 dB` vs C++ **`14.49 dB`** (`-0.017 dB`) |

- Full-tail causal streaming (20 ms chunks) vs offline batch parity across all 6 `Q8_0` checkpoints: **`r = 0.999987 – 0.999997` (`45.6 – 52.8 dB` SNR)**, **`63.0 – 87.7 dB`** white-noise attenuation.
- Isolated CPU server (`:18105`) `POST /v1/audio/denoise` 48 kHz WAV & FLAC verified (`+11.39 dB` SI-SNR on 48 kHz clip, `max_diff = 0.000000` vs CLI, `vram_mb = 0`).
- Pure-CPU `ctest` suite: **`11/11` PASS** (`test_dpdfnet` passed both with model weights and in no-weights CI mode).

## Next (When Concurrent SER7 Session Clears)
1. Run formal quiet-SER7 1-thread A/B & same-binary ABBA speed benchmarks vs official ONNX Runtime (directional concurrent-load runs already showed `3.4×–6.1×` over ORT-1T: `~199× RT` `baseline`, `~56× RT` `dpdfnet2`, `~29× RT` `dpdfnet2_48khz_hr`, `~17× RT` `dpdfnet8`, `~10× RT` `dpdfnet8_48khz_hr`).
2. Run full `21/21` GPU+CPU `ctest --test-dir build --output-on-failure`.
3. Optionally publish Apache-2.0 `dpdfnet2-q8_0.gguf` / `dpdfnet2-48khz-hr-q8_0.gguf` to `angeloarifi/llama-voice-gguf` + CLI `--download` presets upon user approval.
