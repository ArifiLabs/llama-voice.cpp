# L-032: Turnkey Hardware-Agnostic Profiles, Non-Redundant HF Hub, Natural Spoken Years & TTS Studio Mastering

- **Status:** DONE (Local `main`, published version held at `v0.4.3` per user directive)
- **Date:** 2026-12-08
- **Machine:** SER7 (AMD Ryzen 7 7840HS 8C/16T AVX-512 + AMD Radeon 780M RDNA3, Mesa RADV `wave64`, Linux x64)

## 1. Summary of Changes

### A. Non-Redundant Hugging Face Hub + 2-Command Hardware-Agnostic Recipes
- Uploaded ONLY the 4 purposeful, non-redundant Apache-2.0 GGUFs to `angeloarifi/llama-voice-gguf` (commit `ee48fe6f45befd735c8a9c749a4a3d3d1195d13a`, zero redundant F16/Q8_0 Cohere bloat) with verified SHA-256 checksums:
  - `cohere-transcribe-2.0-nano-q5_0.gguf` (`315.2 MiB`, Vulkan/CUDA/Metal GPU sweet spot)
  - `cohere-transcribe-2.0-nano-q4_k.gguf` (`273.4 MiB`, CPU-only / AVX-512 fast path)
  - `cohere-transcribe-2.0-q5_0.gguf` (`1.43 GiB`, highest-accuracy 2B offline dictation)
  - `dpdfnet8-q8_0.gguf` (`3.9 MiB`, 16 kHz natural room denoiser)
- Wired 1-command download packs in `include/llama_voice/model_hub.hpp` and `src/cli/main.cpp`:
  - `smart-home-pack`, `smart-home-cpu-pack`, `dictation-pack`, `dictation-lite-pack`, `starter-pack`.
- Added hardware-agnostic auto-thread detection (`clamp(hardware_concurrency / 2, 2, 8)`) to both `llama-voice-cli` and `llama-voice-server`, plus Pass-0 `--profile` presets (`smart-home`, `smart-home-cpu`, `dictation`, `voice-chat`, `studio-denoise`) in `src/server/main.cpp` (any explicit CLI flag still overrides the preset).
- Created `docs/RECIPES.md` (with honest hardware disclosure: measured SER7 numbers vs CI-verified Linux/Windows/macOS portable builds), updated `README.md`, `Dockerfile`, `Dockerfile.cuda`, `docker-compose.yml`, and `addon/{config.yaml,run.sh,DOCS.md}` (keeping release version at `0.4.3`).

### B. Natural Spoken-Prose Fix for Historical Years, Decades, Ranges, `T. rex` & Roman Numerals
- Fixed root causes behind the real-world dinosaur prompt bug where `"1800"` read as `"one thousand eight hundred"` and `"1800s"` fell through to unit `"s"` (`"one thousand eight hundred seconds"`):
  - Extended `speak_year()` in `src/models/text_normalizer.cpp` to `1000..2099` (`1800` -> `"eighteen hundred"`, `1842` -> `"eighteen forty two"`, `1805` -> `"eighteen oh five"`, `1776` -> `"seventeen seventy six"`, `1492` -> `"fourteen ninety two"`, `1066` -> `"ten sixty six"`).
  - Added 3-level context-aware year detection (`Never`, `ModernOnly`, `AnyHistorical`) so `"In 1800"`, `"around 1800"`, `"July 4, 1776"`, `"from 1800 to 1850"`, `"1800-1850"`, `"1939-1945"`, and `"c. 1200 BC"` speak as natural years, while `"1800 years ago"`, `"1,800 dollars"`, `"around 1800 species"`, and `"port 2048"` stay cardinal quantities.
  - Added full decade support (`1800s` -> `"eighteen hundreds"`, `1840s` -> `"eighteen forties"`, `1980s` -> `"nineteen eighties"`, `2000s` -> `"two thousands"`, `2020s` -> `"twenty twenties"`, `'80s`, `in the 90s`) while keeping `"30s"` -> `"thirty seconds"`.
  - Fixed Unicode en-dash between digits (`1939` + en-dash + `1945`) to emit hyphen range instead of comma pause.
  - Added `BC`/`BCE`/`AD`/`CE`/`DNA`/`RNA`/`MRI`, `c.`/`ca.` -> `"circa"`, `T. rex` / `T-Rex` / `E. coli` / `H. sapiens`, and context-aware Roman numerals (`World War II` -> `"World War two"`, `Chapter IV` -> `"Chapter four"`, `Henry VIII` -> `"Henry the eighth"`, `Queen Elizabeth II` -> `"Queen Elizabeth the second"`).
- Fixed mid-abbreviation sentence splitting in `include/llama_voice/stream_chunker.hpp` and `src/models/kale_tts.cpp` (`StreamChunker::is_abbreviation_dot` guards `Dr.`, `Mr.`, `Mrs.`, `Ms.`, `Prof.`, `St.`, `U.S.`, `U.K.`, `e.g.`, `i.e.`, `T. rex`, `J. K.`) and set `low_ttfa = (on_chunk != nullptr)` in `KokoroTtsModel::synthesize_stream` so full non-streaming WAV replies keep whole-sentence prosody intact.

### C. Upgraded TTS Audio Mastering & Click-Free Chunk Stitching
- Upgraded `StudioFxChain` (`include/llama_voice/studio_fx.hpp`, `src/dsp/studio_fx.cpp`):
  - Added gentle low-shelf vocal warmth (`160 Hz`, `+1.0 dB`), kept `75 Hz` HPF and `240 Hz` `-1.0 dB` de-mud, and added `6.5 kHz` `-1.8 dB` high-shelf de-harshing to tame neural iSTFTNet/Vocos/DAC upper-harmonic buzz without dulling `1-4 kHz` voice presence.
  - Replaced instantaneous hard peak division with a smooth two-stage `tanh` soft-knee ceiling limiter (`knee = 0.80 * ceiling`, strictly `<= 0.92` peak, zero flat-top clipping).
  - Added `StudioFxChain::apply_edge_fades` (`6 ms` / `8 ms` raised-cosine fades on every synthesized chunk) and `StudioFxChain::level_speech_rms` (peak-safe active-speech RMS leveling targeting `-18.4 dBFS`).
- Added punctuation-adaptive inter-chunk pauses (`180 ms` after `.`/`!`/`?`, `110 ms` after `;`/`:`, `55 ms` after `,`) in `kokoro_tts.cpp` and `kale_tts.cpp`, plus edge fades on multi-piece `reverb_tts.cpp`.
- Wired `studio_fx` default inheritance (enabled by default, overridden by `--no-fx` or `"studio_fx": false`) into HTTP `/v1/audio/speech`, Wyoming TTS (`src/server/main.cpp`), and CLI `--kokoro`/`--kale` (`src/cli/main.cpp`), while keeping library struct defaults at `false` so golden ONNX/PyTorch parity tests remain untouched.

## 2. Verification Receipts (SER7)

- **Native Test Suite:** `29/29` ctest PASS (`14.64 s`):
  - `test_text_normalizer`: `36/36` cases PASS (including dinosaur historical years, decades, ranges, `T. rex`, Roman numerals, cardinal guards).
  - `test_stream_chunker`: PASS (Wyoming guard, low-TTFA, sub-clause, Smart-EOS, abbreviation-safe splitting).
  - `test_studio_fx`: PASS (HPF, warmth, 240 Hz EQ, 6.5 kHz de-harsh, `tanh` soft-knee `<= 0.92`, edge fades, RMS leveling).
  - `test_kokoro_tts`, `test_kale_tts`, `test_reverb_tts`, `test_cohere_asr`: all PASS.
- **Portable Release Build:** `93/93` targets built cleanly with `-DLLAMA_VOICE_PORTABLE_RELEASE=ON` (`0` warnings, `3/3` updated portable suites PASS).
- **Live Acoustic Dinosaur & Mastering A/B Proof (`Kokoro-82M` + `Kale-Nano` -> `Cohere-2.0-Nano` STT):**
  - Prompt: `"In 1842, Dr. Richard Owen coined the term dinosaur after fossils were found around 1800 and studied throughout the early 1800s. From 1800-1850, T. rex relatives amazed scientists, even though non-avian dinosaurs died out 66 million years ago, long before 1800 years ago or World War II."`
  - `Kokoro af_heart`: RMS `-25.94 -> -21.51 dBFS` (`+4.43 dB`), active RMS `-23.35 -> -19.42 dBFS`, peak `0.859` (`0` clips), `6.5-11.5 kHz / 0.3-3.5 kHz` ratio `-11.62 -> -13.03 dB` (`-1.41 dB` less harshness), max silence-boundary jump `0.00003` (`0` clicks), **100% exact Cohere round-trip** (including `"around 1800"` vs `"1,800 years ago"`, `"early 1800s"`, `"1800 to 1850"`, `"Dr. Richard Owen"`, `"T Rex"`, `"World War II"`).
  - `Kokoro bm_george`: RMS `-24.86 -> -20.75 dBFS` (`+4.11 dB`), active RMS `-22.77 -> -18.97 dBFS`, peak `0.604` (`0` clips), harsh ratio `-12.37 -> -13.32 dB` (`-0.95 dB`), boundary jump `0.00003`, **100% exact Cohere round-trip**.
  - `Kale-Nano kenzie`: RMS `-22.17 -> -20.66 dBFS` (`+1.51 dB`), active RMS `-20.64 -> -19.24 dBFS`, peak `0.863` (`0` clips), harsh ratio `-19.21 -> -20.60 dB` (`-1.39 dB`), boundary jump `0.00003`, **100% exact Cohere round-trip**.
- **Live Isolated Server Profile E2E (ports `:18185..18189`, never touching `:10400`):**
  - `--profile smart-home`: `Vulkan0`, `kale=1`, `kokoro=1(lazy)`, `stt=1`, `isolator=1`, `vad=1`, `wake=1`, `64` voices, `273.7 MB` `VmRSS`, HTTP dinosaur TTS -> STT 100% exact.
  - `--profile smart-home-cpu`: `CPU`, `kale=1`, `kokoro=1(lazy)`, `Cohere-Nano Q4_K`, `286 ms` total boot+warmup, `425.1 MB` `VmRSS`, `70.66 ms` CPU TTS (`90.9x RT`), HTTP dinosaur TTS -> STT 100% exact.
  - `--profile dictation`: `Cohere-2.0 Full 2B`, HTTP dinosaur STT 100% exact (`T. rex`, `1800`, `1840s`, `1800 to 1850`).
