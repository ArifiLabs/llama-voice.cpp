# L-070: Far-Field / Off-Axis Wyoming ASR Timeout Drop Root Fix (`INC-033`)

- **Date:** 2026-12-12
- **Machine:** SER7 (Ryzen 7 7840HS / Radeon 780M RADV wave64, Linux x64)
- **Status:** DONE (LIVE on SER7 `voice-unified.service` `PID 2460459`, local `main`, no push/tag)

## Root Causes Verified

Replaying the live `INC-033` far-field/off-axis clip (`-26.3 dBFS` speech over `-26.8 dBFS` steady room fan/HVAC noise, ~`0.4 dB` raw SNR) exposed three interacting defects:

1. **Strict pre-speech threshold reset (`include/llama_voice/wyoming_eos.hpp`):** While `!in_command_`, `WyomingEosTracker` required 5 frames strictly `>= start_threshold` (`0.45`) and counted `0.27-0.44` speech continuation frames as silence (`++pre_reset_sil_`), resetting `pre_speech_chunks_` mid-sentence and forcing a `15.06 s` `kNoSpeechTimeout`.
2. **32 ms Silero VAD v5 phase cliff on low-SNR post-`DPDFNet-8` audio (`src/server/main.cpp`):** An 8-point `mod 512` phase sweep (`0, 64, 128, 192, 256, 320, 384, 448`) showed single-phase Silero VAD missed `7/8` (`87.5%`) phase offsets on both raw and `dpdf50` (`blend=0.50`, `--audio-filter-natural`). At `pad=192` (matching the exact `140 ms` = `2240`-sample wake pre-roll shift), `dpdf50` Silero VAD peaked at only `0.132`.
3. **Unconditional `force_no_speech` on `kNoSpeechTimeout` (`src/server/main.cpp`):** Passing `no_speech = (dec == kNoSpeechTimeout)` bypassed `finalize_wyoming_asr()`'s quiet-speech guard even when Silero VAD peaked at `0.669`, while naively removing it without a soft-frame count or timeout logprob guard risked decoding isolated 1-frame noise blips on 15 s room noise.

## Changes

- **`include/llama_voice/wyoming_eos.hpp`:** Implemented Schmitt-trigger pre-speech hysteresis using `pre_saw_start_` + soft onset accumulation (`>= continue_threshold`, capped at `min_speech_chunks - 2` before any `>= start_threshold` peak). Arming strictly requires both `>= 1` peak frame `>= 0.45` and `>= 5` sustained frames, preserving single-click, 4-frame transient, steady `0.38-0.42` hum, single-click-in-hum, and `L-068` wake-tail disarm behavior.
- **`src/server/main.cpp`:**
  - Added 4-phase (`0, +8, +16, +24 ms` / `128`-sample stride, `0` VRAM, `~72 us`/frame, kill-switch `GGML_ARIFI_ASR_VAD_DUAL=0`) Silero VAD evaluator `eval_asr_vad_frame` with bounded `<= 2.5x` quiet gain on a temporary post-`DPDFNet-8` VAD buffer (never mutating audio sent to STT).
  - Increased coupled VAD pre-roll from `320 ms` (`5120`) to `512 ms` (`8192` samples) to avoid clipping slow far-field consonants.
  - Tracked `asr_vad_soft_cnt` (`>= cont_thresh`), guarded `kNoSpeechTimeout` (`no_speech = (asr_vad_max_prob < 0.20f) || (asr_vad_speech_cnt < 3 && asr_vad_soft_cnt < 5)`), added a `server-vad:timeout` low-confidence hallucination guard (`lp < -0.45f`), and widened `--audio-filter-adaptive` raw-rescue trigger from `lp < -0.20f` to `lp < -0.14f`.
- **`tests/test_wyoming_eos.cpp`:** Added regression tests 14-17 (`INC-033` 3-peak + soft continuation after `140 ms` pre-roll, minimal 1-peak quiet speech, single-click / 4-frame transient / steady `0.38-0.42` hum immunity, and soft lead-in + single click inside steady hum).

## Verification Receipts

| Check | Result |
| :--- | :--- |
| `test_wyoming_eos` | `17/17 PASS` |
| Native `build/` `ctest` | `39/39 PASS` (`30.43 s`, `0` warnings) |
| Portable `build-portable/` (`-march=x86-64-v3`) `ctest` | `39/39 PASS` (`0` warnings, `0` `%zmm` in `main.cpp.o`) |
| 8-phase VAD matrix (`01_stt` vs 15 s `-26.7 dBFS` fan noise) | Single-phase `1/8` -> 4-phase `g=2.5` **`8/8` speech (`min_pk=0.559`)**, **`0/8` noise false-arms (`max_n45=1, max_n27=3`)** |
| Isolated Wyoming TCP `:18301`/`:18400` `INC-033` replay | `9/9` closed via `server-vad:smart-eos` in `1.95-2.42 s` (vs `15.06 s` timeout), `8/8` phase sweep PASS (`6/8` verbatim `"Turn off the closet."` `lp=-0.01..-0.06`), `16 s` pure room noise `0.3 ms` `vad:no-speech` `""` |
| `INC-030` wake Clips A, B, C regression | `3/3 PASS` |
| Live `voice-unified.service` (`PID 2460459`, `v1.2.6-dev`) | `check_jarvis_e2e.py` `11/11 PASS` (`0 failed, 0 warnings`, `:10400 ESTAB`, `wyoming_tts_ttfa=1080 ms`, `VmRSS=249.9 MiB`, `VRAM=822.7 MiB`, `GTT=416.7 MiB`, `0` AMDGPU resets) |
