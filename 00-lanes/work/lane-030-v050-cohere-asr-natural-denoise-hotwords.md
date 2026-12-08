# L-030: `v0.5.0-rc1` Engine #14 Native `Cohere Transcribe 2.0` (2B + Nano), Zero-Metallic `DPDFNet` Natural Mode, Cross-Engine Keyterm Shallow Fusion & Cached Conformer Wake LLR

## Status
**READY (`v0.5.0-rc1`, locally verified and committed on `main`; stable published release remains `v0.4.3` pending release approval)**

- Full benchmark & verification receipt: [`docs/receipts/2026-12-08-v0.5.0-rc1-cohere-asr-natural-denoise-name-bench.md`](../../docs/receipts/2026-12-08-v0.5.0-rc1-cohere-asr-natural-denoise-name-bench.md).
- Native build + Portable Release build (`-DLLAMA_VOICE_PORTABLE_RELEASE=ON`): **0 warnings**, stripped `llama-voice-cli` **`2.6 MB`**, `llama-voice-server` **`3.5 MB`**.
- Full CTest suite: **`29/29` (100% PASS in `12.08 s`)**; isolated `:18185` E2E verified; live SER7 `voice-unified.service` (`:10400`) untouched.

## Summary of Changes

1. **Zero-Metallic `DPDFNet` Natural Mode (`include/llama_voice/dpdfnet.hpp`, `src/models/dpdfnet.cpp`, `tests/test_dpdfnet.cpp`):**
   - Added Gauss-Markov neural+mic fusion, MMSE-shrinkage cancellation, 2D TF sparkle suppressor, and scale-invariant pink room-air floor (`0` extra FFT, `0` VRAM).
   - Real 48 kHz clean speech: SI-SDR `+33.32 -> +36.35 dB`, 2-8 kHz Band-SDR `+33.09 -> +38.31 dB`, MCD `5.15 -> 4.93 dB`.
   - Real 48 kHz kitchen fan: 2-8 kHz scoop `-2.09 -> -1.68 dB`, MCD `67.28 -> 66.28 dB`, silence `-84.8 -> -55.4 dBFS` natural pink room air.
   - Wired via CLI `--denoise-natural` / `--denoise-floor-db`, server `--audio-filter-natural` / `--audio-filter-floor-db`, and HTTP `POST /v1/audio/denoise?natural=true`.

2. **Engine #14: Native C++20/ggml `Cohere Transcribe 2.0` (`tools/convert_cohere_asr_to_gguf.py`, `include/llama_voice/cohere_asr.hpp`, `src/models/cohere_asr.cpp`, `tests/test_cohere_asr.cpp`):**
   - Zero-PyTorch offline GGUF converter supporting both Full 2B (`1,431 MiB` Q5_0) and Nano 450M (`315 MiB` Q5_0, `467 MiB` Q8_0, `872 MiB` F16) with exact `BatchNorm1d -> depthwise_conv` fold and FP32 Slaney mel (`3.72e-9` max abs diff vs transformers).
   - Native Vulkan0 + AVX-512 CPU inference with load-time weight fusion, precomputed `FastFft512`, persistent static-shape cached decoder graphs with dedicated `io_buf` (eliminating `ggml_gallocr` input aliasing), 14 languages + auto-detect, verbatim/clean dictation mode, 2-step 10 ms word timestamps, and `score_phrase_cached()` (`~5 ms`, `0` extra encoder runs, `0` extra VRAM).
   - Warm Nano Q5_0 speed (`6.14 s` audio): **`45.3x RT` (`135.5 ms`)** with 10 ms align (`56.8x RT` w/o align) and **`51.3x RT` (`119.7 ms`)** clean `beam=3` + hotwords on Radeon 780M Vulkan0; **`27.9-30.7x RT`** on AVX-512 CPU (vs `7.9-10.4x RT` PyTorch FP32).

3. **Unified Weighted Keyterm Shallow Fusion & General Phonetic Snap (`include/llama_voice/hotwords.hpp`, `whisper_stt.{hpp,cpp}`, `moonshine_stt.cpp`, `cohere_asr.cpp`, `src/cli/main.cpp`, `src/server/main.cpp`):**
   - Shared parser (CSV, JSON array, Voice Use weighted `vocabulary.json`) + 100% vocabulary-agnostic acoustic-phonetic keyterm snap (diacritics, international G2P, IPA feature DP, number expansion, strict stopword & common-word guards).
   - Extended `WhisperSttModel` with exact GPT-2 BPE `encode_phrase`, Tree-KV `beam=1..6` (with persistent `io_buf`), and Refund-on-Abort hotwords (`50.7x RT` Vulkan0).
   - Synced premature-beam-pruning protection across Cohere, Whisper, and Moonshine.
   - Official 120-clip `browser-use/voice-use` benchmark (`score.mjs`, `$0.00/hr`, `0` hallucinations on 185 distractors):
     - **Cohere-2.0-Full Q5_0 (`1.4 GiB`):** **Rank #8 overall** (`3.4%` name errors, down `10.2x` from `34.8%`), **`6.5%` WER (tied #1 lowest WER on entire leaderboard)**, `0.37 s` p50.
     - **Cohere-2.0-Nano Q5_0 (`315 MiB`):** **Rank #15 overall** (`6.4%` name errors, down `6.2x` from `39.4%`), **`7.1%` WER**, `0.17 s` p50.
     - **Moonshine-Streaming Q5_0 (`200 MiB`):** **Rank #17 overall** (`9.4%` name errors, down from `43.1%`).
     - **Whisper-Tiny F16 (`75 MiB`):** `27.3%` name errors (`0.15 s`, beats Apple Speech M4+contextual `33.9%`).

4. **Cached Conformer Wake LLR & Noisy Kitchen STT (`src/server/main.cpp`):**
   - Wired `CohereAsrModel::score_phrase_cached()` into Stage-2 wake verification with fluent-sentence blocking and broadband-noise masked-greeting keyword dominance.
   - 197-clip speaker-agnostic wake matrix (`--wake-verify-strong`, `0` enrolled owners): **`107/116 (92.2%)`** hard wakes vs Moonshine's `90/116 (77.6%)` (`fan_0dB 100%`, `fan_-3dB 90%`, `fan_-6dB 65%` vs `30%`), strict **`0/81 (0.00%)` FA**, `4/4` custom phrases, `2/2` self-voice hard-block.
   - Real kitchen fan noisy STT (`clean` to `-6 dB`): **`3.4%` noisy avg WER** (`0.0%` at `0 dB`, `8.1%` at `-6 dB`) vs Moonshine+DPDF8 `8.8%` (`13.5%` at `-6 dB`).
