# L-031: `v0.5.0-rc2` Human Spoken-Prose TTS Verbalizer + Prosodic Initialism IPA, Cohere Fused Decoder FFN & Native `Q4_K`, Live Cohere Wyoming Streaming & Sophon-Inspired Realtime Pacing

## Status
**READY (`v0.5.0-rc2`, locally verified and committed on `main`; stable published release remains `v0.4.3` pending release approval)**

- Full benchmark & acoustic proof receipt: [`docs/receipts/2026-12-08-v0.5.0-rc2-spoken-prose-q4k-wyoming-realtime.md`](../../docs/receipts/2026-12-08-v0.5.0-rc2-spoken-prose-q4k-wyoming-realtime.md).
- Native build + Portable Release build (`-DLLAMA_VOICE_PORTABLE_RELEASE=ON`): **`0` warnings**; **`29/29` CTest PASS (`12.58 s`)**; live `:10400` service untouched.

## Summary of Changes

1. **Human Spoken-Prose Normalizer + Prosodic Initialism IPA (`src/models/text_normalizer.cpp`, `src/models/kokoro_tts.cpp`, `src/models/kale_tts.cpp`, `tests/test_text_normalizer.cpp`):**
   - Fixed broken acronym plurals (`"GPUs"` / `"APIs"` -> `"G P U's"` / `"A P I's"`, never `"G P us"` / `"uh P is"`), added exact 26-letter US/UK IPA alphabet tables + smooth secondary-to-primary stress initialism joining (`ˌeɪpˌiːˈaɪz`, `dʒˌiːpˌiːjˈuːz`), and eliminated schwa `ɐ` misreads on letter `A`.
   - Added full structured-text grammar: 100+ acronyms + phonotactic unseen initialism fallback, dotted abbreviations, times with AM/PM, ISO/US/month-day dates, context-aware years & `St.`, signed `+`/`-`/`~`, `#` ranks, comparisons, ranges, fractions, ratios, currencies with `k`/`M`/`B` & `/hr`, semver RC tags, IPv4, phones, URLs, emails, LLM Markdown stripping, parenthetical comma pauses, and Romance (`es`/`fr`/`it`/`pt`) number normalization wired into Kokoro.
   - Live acoustic round-trip proof (`Kokoro-82M` -> `Cohere-2.0-Nano`): **`6/6` gnarly real-world sentences transcribed cleanly** vs severe mispronunciations/dropped numbers in `v0.5.0-rc1`.

2. **Cohere Speed & Footprint Upgrades (`include/llama_voice/cohere_asr.hpp`, `src/models/cohere_asr.cpp`, `src/models/gguf_quantize.cpp`, `src/cli/main.cpp`):**
   - Load-time fused decoder `ffn_gu_w` (`-7%` warm greedy decode, `-28%` cached LLR `5.85 -> 4.21 ms`, `0` extra VRAM, bit-exact).
   - Fixed-width single cached beam graph (`dec_beam_cache[beam_w]`, cutting beam GPU scratch ~3x).
   - Optional `load_align` / `--stt-no-align` (skips alignment head weights when timestamps are unused; auto-applied in `llama-voice-cli`).
   - Cohere-aware native `Q4_K` quantization in `llama-voice-cli --quantize`: `cohere-transcribe-2.0-nano-q4_k.gguf` (`273.4 MiB`, `-68.7%` vs F16, `+32%` faster AVX-512 CPU `39.5x RT`, **`7.0%` WER** beating `Q5_0`'s `7.1%` on the official 120-clip Voice Use benchmark with `0` hallucinations).

3. **Live Cohere Wyoming Streaming + Sophon-Inspired Realtime Thought/Audio Pacing (`include/llama_voice/llm_client.hpp`, `src/server/main.cpp`, `tests/test_websocket.cpp`):**
   - Wired `CohereAsrModel` into Wyoming `stt_stream_*` + Semantic Smart-EOS (verified live on isolated Wyoming TCP `:18184`).
   - Added SSE `reasoning_content` extraction + streaming `<think>...</think>` filter emitting `response.thought.delta` events without voicing internal thoughts, plus `--realtime-lead-ms` (`1200 ms` default) audio-paced clause synthesis for instant barge-in.
