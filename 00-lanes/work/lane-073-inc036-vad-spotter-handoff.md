# L-073: VAD-SPOTTER One-Breath Wake Handoff & Phonetic Wake Stripping Fix (`INC-036`)

- **Date:** 2026-12-12
- **Machine:** SER7 (Ryzen 7 7840HS / Radeon 780M RADV wave64, Linux x64)
- **Status:** DONE (LIVE on SER7 `voice-unified.service` `PID 3300677`, local `main`, no push/tag)

## Root Causes Verified

Replaying the live `INC-036` assist-debug pair (`232506432653781`: `00_wake-wake_word.openwakeword.wav` + `01_stt-stt.bark.wav`) reproduced the exact failure across chunk framings and exposed four interacting defects:

1. **Exact-only wake stripping broke phonetic one-breath detection (`include/llama_voice/stt_pipeline.hpp`):** `strip_leading_wake_phrase()` only matched exact `"jarvis"`, so when `verify_vad_spotter()` accepted `"Jervis turn off the"` via `matches_wake_phrase_stt_strict()`, `extract_one_breath_wake_handoff()` saw `post_wake_cmd == wake_stt_text` -> `has_post_wake_words = false` -> returned empty `{}`.
2. **LLR / opening-prefix VAD-SPOTTER hits lost the full burst buffer (`include/llama_voice/stt_pipeline.hpp`, `src/server/main.cpp`):** When `VAD-SPOTTER` accepted via LLR (`"Jeremy, stand up."`) or `try_opening_prefix_rescue()` (overwriting `out.stt_text` with a 1-2 word prefix), `extract_one_breath_wake_handoff()` again returned empty `{}`. `emit_vad_spotter_detection()` then fell back to chopping `vs_speech_raw` down to `380 ms` (+ ~`160 ms` in-flight tail = `540-604 ms`, `has_cmd=0`), discarding `"Jarvis, turn off the"` and causing a `15 s` `server-vad:timeout` -> `"Thank you."` / drop.
3. **Missing handoff on `audio-stop` `eos-flush` + unsafe short-prefix overwrite (`src/server/main.cpp`):** The `audio-stop` `VAD-SPOTTER` flush path duplicated detection without seeding `wake_handoff_pcm16`, and `pending_wake_handoff_text` adoption could overwrite a longer complete ASR decode (`"Turn off the kitchen."`) with a shorter mid-utterance `VAD-SPOTTER` prefix (`"Turn off the"`).
4. **Distant-mic vocative mishears inside prepended wake pre-roll (`include/llama_voice/stt_pipeline.hpp`):** When `asr_had_wake_preroll` decoded a full one-breath clip as `"Jerry, turn off the kitchen."` (`32 ms` framing), `"Jerry,"` remained in the final transcript.

## Changes

- **`include/llama_voice/stt_pipeline.hpp`:**
  - Extended `strip_leading_wake_phrase()` with strict phonetic wake variants (`jervis`, `jarves`, `jarvas`, `jarvus`, `charvis`, `darvis`, `garvis`, `arvis`, `hrvis`, `jarviss`, `jarvish`, `javis`), a wake-word-agnostic Levenshtein `<= 1` matcher guarded against common English command/room words, and an opt-in `from_wake_preroll` flag that strips distant-mic vocative mishears (`jerry`, `jeremy`, `travis`) ONLY when ASR audio begins with a prepended wake pre-roll and `>= 2` command words follow.
  - Updated `extract_one_breath_wake_handoff()` so `VAD-SPOTTER` preserves the full captured speech buffer (up to `4.0 s`) whenever either a leading exact/phonetic wake phrase is stripped leaving command words OR an LLR/opening-prefix burst has `>= 4` words (or `>= 3` words over `>= 1.25 s`) while not being a pure wake phrase (keeping pure `"Jarvis."`, `"Jervis."`, `"Hey Jarvis."`, and 2-word LLR pure-wake bursts empty).
- **`src/server/main.cpp`:**
  - Added `WakeVerifyResult::full_stt_text` to preserve uncropped full-burst transcripts across `try_opening_prefix_rescue()` and crop fallbacks.
  - Added `ServerState::wake_handoff_has_cmd` threaded through `begin_wake_handoff_capture`, `seed_wake_handoff_pcm16`, and `consume_wake_handoff_pcm16`.
  - Hoisted `emit_vad_spotter_detection()` to serve BOTH live chunk processing and `audio-stop` `eos-flush`, preserving the full `vs_speech_raw` buffer with `has_cmd=1` on one-breath detections and continuous `>= 36`-frame (`>= 1.15 s`) unbroken bursts, while storing only cleanly stripped command text as `verified_cmd_text` and guarding `pending_wake_handoff_text` adoption against overwriting longer decoded commands.
- **`tests/test_server_helpers.cpp`:** Added `INC-036` unit regressions covering phonetic/edit-dist-1 wake stripping, `from_wake_preroll` vocative gating, common-word non-stripping guards, and full-buffer vs pure-wake `extract_one_breath_wake_handoff` behavior.

## Verification Receipts

| Check | Result |
| :--- | :--- |
| `test_server_helpers` + `test_wyoming_eos` | `ALL PASS` (`17/17` EOS + all `INC-036` phonetic/vocative/handoff cases) |
| Native `build/` `ctest` | `40/40 PASS` (`0` warnings) |
| Portable `build-portable/` (`-march=x86-64-v3`) `ctest` | `40/40 PASS` (`0` warnings, `0` `%zmm` in `main.cpp.o` & `stt_pipeline.cpp.o`) |
| `INC-036` (`232506432653781`) before fix (isolated `:18400`/`:18301` 1.0x RT) | `VAD-SPOTTER DETECTED` -> `Prepended 604 ms (vad_frames=18, has_cmd=0)` -> `14.70 s` `server-vad:timeout` -> `""` |
| `INC-036` after fix (`32 ms` full `0..17.13 s` RT) | `Prepended 2424 ms (vad_frames=75, has_cmd=1)` -> **`"Turn off the kitchen."`** in **`1.06 s`** live ASR (`162.8 ms` decode, `spk=ahmed(0.39)`) |
| `INC-036` after fix (`20 ms` full `0..17.13 s` RT) | `Prepended 2440 ms (vad_frames=76, has_cmd=1)` -> **`"Turn off the kitchen."`** in **`1.06 s`** live ASR (`148.0 ms` decode) |
| `INC-036` after fix (`10 ms` tail `11..17.13 s` RT, exact live `stt=Jervis turn off the`) | `Prepended 2250 ms (vad_frames=70, has_cmd=1)` -> **`"Turn off the kitchen."`** via `smart-eos` in **`1.05 s`** live ASR (`149.9 ms` decode, `spk=ahmed(0.38)`) |
| `INC-033` (`205257773932088`) far-field ASR replay | Closed via `server-vad:smart-eos` in `2.02 s` (`2.85 s` RT paced, zero regression) |
| `INC-030` Clips A, B, C (`/v1/wake/verify`) | `3/3 PASS` |
| `INC-028` hard negative false-wake clips (`/v1/wake/verify`) | `3/3 REJECTED` (`0%` FA) |
| Live `voice-unified.service` (`PID 3300677`, `v1.2.6-dev`) | `status=ok`, `Vulkan0`, `:10400 ESTAB`, `omnivoice_loaded=true`, `tts_restorer_cutoff_hz=8500`, `cohere_alignatt=true`, `VmRSS=243.7 MiB`, `VRAM=1,008.9 MiB`, `GTT=230.2 MiB` |
