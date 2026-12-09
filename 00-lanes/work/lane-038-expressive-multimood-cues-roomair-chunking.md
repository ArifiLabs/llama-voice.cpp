# L-038: Expressive Multi-Mood Voices, Expressiveness Directives, Cue Splicing, Room-Air Crossfade Joins & Bounded Streaming Chunking

- **Status:** DONE (Local `main`, published version held at `v0.4.3` per user directive; ready for `v0.5.0` roll-up)
- **Date:** 2026-12-08 to 2026-12-09
- **Machine:** SER7 (AMD Ryzen 7 7840HS 8C/16T AVX-512 + AMD Radeon 780M RDNA3, Mesa RADV `wave64`, Linux x64)
- **Commits Rolled Up (`1ee0518`..`9daf757`):** `1ee0518`, `2763808`, `82a0c9e`, `8b7a8ab`, `af202ae`, `a658395`, `568a932`, `9daf757`

## 1. Summary of Changes (100% Voice-Agnostic Engine Features)

### A. Low-TTFA Forward-Scan & Bounded Follow-On Streaming TTS Chunking (`include/llama_voice/stream_chunker.hpp`, `src/server/main.cpp`, `tests/test_stream_chunker.cpp`)
- Switched `StreamChunker::pop_ready_clause(..., first_chunk=true)` to **forward-scan** from `min_pos` (`1ee0518`) so multi-sentence streaming bursts flush sentence 1 immediately for sub-second Wyoming TTFA (`~3,065 ms -> 615-652 ms`, regression test #8).
- Added bracket-aware splitting (`is_inside_brackets`, `spoken_char_count`) so inline directives like `[mood:warm]` or `[expr:expressive]` are never split mid-tag (test #9), and merged tiny orphan setup sentences (`< 36` spoken chars) into balanced opening clauses while breaking oversized sentences at natural comma/conjunction boundaries (test #10).
- Tightened follow-on streaming/one-shot limits (`next_sentence_min_chars = 90`, `max_oneshot_chars = 155`) and capped the `!first_chunk` backward scan at `max_oneshot_chars` (`9daf757`, test #11) so long multi-sentence bursts split cleanly at natural sentence boundaries without stretching Reverb-TTS duration or cutting any spoken words.
- Kept short directed one-shot previews (`<= 160` spoken chars) cohesive in one pass across both Wyoming and `/v1/realtime` (`main.cpp`).

### B. Multi-Mood Voice Routing, Inline Expressiveness & Nonverbal Cue Library (`include/llama_voice/voice_directives.hpp`, `src/server/main.cpp`, `tests/test_voice_directives.cpp`)
- Added zero-dependency `VoiceDirectives::parse_segments` supporting inline `[mood:<name>]` (and shorthands like `[warm]`, `[dry]`, `[dark]`, `[calm]`, `[manic]`), `[expr:steady|balanced|expressive]` (alias `[express:...]`), `[cue:<name>]` / shorthand cues (`[chuckle]`, `[laugh]`, `[hmm]`, `[sigh]`, etc.), and `[pause:<ms>]`, strictly preserving `PronunciationLexicon` `[word](/ipa/|respelling)` overrides because directives never immediately precede `(`.
- Added `<base>__<mood>.voice` sub-profile routing (`--voice speaker=speaker.voice --voice speaker__warm=speaker_warm.voice`) with automatic preset suffix matching (`_studio`, `_fast`, `_brisk`, `_mild`), hiding internal `__<mood>` sub-profiles from Wyoming/health voice lists while exposing `voice_moods` and `voice_cues` summaries on `GET /health`.
- Avoided double-slowing dedicated `<base>__<mood>.voice` sub-profiles (`matches_explicit_mood`, `8b7a8ab`), and added `expressive_speed_scale` + `expressive_position_temperature` (`9daf757`):
  - `steady`: locks to the base voice profile with calm uniform unmasking (`position_temperature = 3.5`).
  - `balanced` (default): uses dedicated mood sub-profiles at natural `1.00x` pace and standard `position_temperature`.
  - `expressive`: keeps dedicated mood sub-profiles and widens natural cadence/prosody contrast (`manic`/`playful` `1.04x`, `pos_temp = 6.2`; `dark`/`dramatic` `0.96x`, `pos_temp = 5.6`).
  - Both active mood and expressiveness persist cleanly across streaming chunks in Wyoming (`wyo_active_mood`, `wyo_active_expr`) and `/v1/realtime` (`rt_active_mood`, `rt_active_expr`).
- Added `VoiceCueLibrary` (`--cues-dir <dir>` loading `<dir>/<voice_base>/<cue>[_<n>].wav|flac|mp3|ogg`) with shuffled no-immediate-repeat bag selection (`82a0c9e`), `StudioFxChain` tonal matching + speech-proportional RMS leveling (`0.078` regular / `0.052` breathy, makeup gain capped at `+6 dB` to prevent amplifying room floor noise), native spoken `"Hmm... "` folding when `[hmm]` has no WAV file (`568a932`), and `--seed 0` per-utterance seed rotation (`2763808`).

### C. Zero-Vacuum Room-Air Crossfade Joiner, Natural Studio Cadence & Clean Logging (`include/llama_voice/studio_fx.hpp`, `src/dsp/studio_fx.cpp`, `src/models/reverb_tts.cpp`, `src/server/main.cpp`, `tests/test_studio_fx.cpp`)
- Added `StudioFxChain::join_with_room_air` (`a658395`, `test_studio_fx` #7): preserves natural decay tails (`65 ms`) and breath lead-ins (`28 ms`) and joins cues and multi-piece TTS segments using whisper-low matched pink room air (`-64` to `-76 dBFS`) plus equal-power cosine crossfades (eliminating dead-zero vacuum gaps and mid-speech clicks).
- Set `_studio` Reverb preset speed to `1.00f` (natural reference actor cadence), unified active speech RMS leveling to `0.105f` (`-19.6 dBFS`) across `synthesize_segments_locked` and `synthesize_locked`, routed Wyoming leading cues through `synthesize_segments_locked` instead of raw digital-zero splices (`568a932`), and removed the duplicate `item.log_line` print in `speak_clauses_pipelined` (`9daf757`).

### D. Organization Hugging Face Hub Update (`include/llama_voice/model_hub.hpp`, `src/cli/main.cpp`, `README.md`, `docs/RECIPES.md`)
- Updated default Hugging Face model repository references from `angeloarifi/llama-voice-gguf` to `ArifiLabs/llama-voice-gguf` (`82a0c9e`).

## 2. Verification Receipts (SER7)

- **Native Test Suite:** `30/30` `ctest` PASS (`8.64 s`, `0` compiler warnings):
  - `test_studio_fx` (7 cases including `join_with_room_air` zero-click crossfade).
  - `test_stream_chunker` (11 cases including #8 forward-scan burst, #9 bracket safety, #10 orphan balancing, #11 `<= 155`-char follow-on cap).
  - `test_voice_directives` (7 cases covering `[mood:...]`, `[expr:steady|balanced|expressive]`, `[cue:...]`, `[pause:ms]`, `[word](...)` pronunciation preservation, mood subprofile lookup, and shuffled non-repeating `VoiceCueLibrary` takes).
- **Portable `-DLLAMA_VOICE_PORTABLE_RELEASE=ON` Build:** Verified clean build (`0` warnings) and passing unit tests (`test_studio_fx`, `test_stream_chunker`, `test_voice_directives`).
- **Live SER7 `voice-unified.service` Verification:** Active `1-PID` Vulkan0 service running at `206.5 MiB` RSS, Wyoming TTFA `615 ms`, single-line Wyoming TTS logs, `0` AMDGPU resets.
