# Lane L-029 — `v0.4.3-rc1`: Smart-Home Always-On Denoised Wake + Pre-Roll, Native C++20 Software AEC, Portable `DPDFNet` SIMD (`AVX2`/`NEON`/`RT-AVX512`), Native GGUF Quantizer & `Moonshine` / `Kokoro` / `Reverb` Acceleration

- **Status:** `READY (v0.4.3-rc1 — awaiting approval to promote & bump stable version)`
- **Date:** 2026-12-07
- **Receipt:** [2026-12-07-v0.4.3-rc1-wake-aec-quant-report.md](../../docs/receipts/2026-12-07-v0.4.3-rc1-wake-aec-quant-report.md)
- **Version Policy:** Stable version held at `v0.4.2` (no tag, no GitHub Release, no website/social publication, no live `voice-unified.service` restart until explicit promotion approval).

## Deliverables Verified (`23/23` ctest + Portable `x86-64-v3` + Isolated `:18178` E2E)

1. **Always-On Neural `DPDFNet` Dual-Path Wake + Peak-Settling + One-Breath Pre-Roll + Speaker Context**
   - `include/llama_voice/wakeword.hpp`, `src/models/wakeword.cpp`, `src/server/main.cpp`, `tests/test_wakeword.cpp`
   - Real-kitchen recall: `0 dB` fan **`12/30 → 22/30` (`+83.3%`)**, `+3 dB` fan **`16/30 → 23/30` (`+43.8%`)**, `-3 dB` fan **`21/30` (`70.0%`)**, real 15 s TV/room negatives **`0/11` (`0.0%` FA)**.
   - `--wake-preroll-ms` cross-correlation overlap dedup + `GET /v1/voice/context` & `--voice-context-file`.
2. **Native C++20 Software Acoustic Echo Cancellation (`AEC`, `0` VRAM)**
   - `include/llama_voice/aec.hpp`, `src/dsp/aec.cpp`, `tests/test_aec.cpp`, `src/cli/main.cpp`, `src/server/main.cpp`
   - `0`-sample GCC-PHAT delay lock (`0/42/185 ms`), **`23.09 dB`** steady-state ERLE at **`141.1× RT`**, double-talk barge-in `0.826 → 0.999` (`27.46 dB` post-barge ERLE), CLI `--aec`, HTTP `POST /v1/audio/aec` (`23.26 dB`), live Wyoming playback-tap ahead of Wake & STT.
3. **Portable `DPDFNet` `Pack16` SIMD (`AVX2-P16`, `NEON-SDOT-P16`, Runtime `AVX-512` Dispatch)**
   - `src/models/dpdfnet.cpp`
   - Portable `-march=x86-64-v3` release builds now achieve **`2.04×–2.23×`** speedup on AVX2-only CPUs (`CPU-AVX2-P16`) and **`2.22×–3.46×`** on AVX-512 CPUs via runtime dispatch (`CPU-AVX512-VNNI512-P16(RT)`), plus ARM64 `vdotq_s32` (`CPU-NEON-SDOT-P16`) for Apple Silicon / RPi 5.
4. **Native Zero-Python GGUF Quantizer + `Moonshine` Fused/Cached Streaming (`Q5_0`)**
   - `include/llama_voice/gguf_quantize.hpp`, `src/models/gguf_quantize.cpp`, `tests/test_gguf_quantize.cpp`, `src/models/moonshine_stt.cpp`
   - Single-graph fused streaming encoder (`17 → 1` Vulkan submit) + static-shape cached decoder + `Q5_0` (`282.1 → 199.9 MiB`, `-29.1%`): **`49.5 ms` short EOS (`1.43×`)**, **`203.5 ms` medium EOS (`1.29×`)**, `0.00%` golden WER, **`31.72%` vs `32.26%`** noisy smart-home AVG WER (beats `Q8_0`!).
5. **`Kokoro-82M` & `Reverb-TTS` Acceleration + Native Quantization**
   - `src/models/kokoro_tts.cpp`: F16 `GEMM + ggml_col2im_1d` upsampler (`-6.0 MiB` VRAM, `-45 ms` GPU) + tiled multi-threaded L2-resident F16 BiLSTM + parallel `tenc_lstm` → ABBA **`1.24×`** faster streaming (**`296.1 ms` sub-300 ms TTFA**, **`12.4× RT`**, `r = 0.999022`, `0.00%` Whisper WER); `--quantize` compacts Kokoro `216.0 → 162.2 MiB (q8_0)` / `153.8 MiB (q5_0)` (`0.00%` WER).
   - `Reverb-TTS`: native `--quantize` to `Q5_0` (`569.1 → 227.9 MiB`, `-60.0%`) speeds diffusion **`1.54×`** and total synthesis **`1.38×`** (`781.9 → 566.6 ms`, **`8.3× RT`**, `0.00%` STT WER, `0.893` WeSpeaker cosine; `Q5_K` `0.917` cosine at `7.5× RT`).
