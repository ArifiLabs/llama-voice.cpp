# Voice, Persona & Multilingual Production Playbook

Canonical, ear-verified operational guide for choosing TTS engines, languages, post-processing, voice cloning pipelines, and persona recipes in `llama-voice.cpp`. Read this before modifying any voice profile, routing rule, or mastering chain so proven recipes never drift.

## 1. Engine & Use-Case Matrix

| Use Case | Primary Engine | Verified Config | Do Not Use / Avoid |
| :--- | :--- | :--- | :--- |
| **English theatrical acting & inline cues** (`(chuckle)`, `(sigh)`, `(clears throat)`) | `Breeze-TTS-2` Dual-CFG | `arifi-q4hq` + `Q8_0` BigVGAN (`1.44 GiB` GPU, `~1.14x RT`, `0` underruns), `studio_fx=false`, pure untouched BigVGAN | Do not stack `StudioFxChain` EQ/compressor or default `LavaSR v2` on Breeze (blurs acting dynamics). Do not route FR/AR/BCS/RO to Breeze (trained on EN/ZH only; produces foreign accents or garbles). |
| **Multilingual cloning (600+ langs: FR, AR, BS/HR/SR, RO, ES, DE) & mid-sentence code-switching (e.g. Franglish)** | `OmniVoice Q5_0` | `16` steps, full CFG `cfg_cutoff=1.0`, `prefix_freeze=3` (`~308 MiB` VRAM, `3.1x to 3.6x RT`) | Do not cut below `16` steps or `cfg_cutoff < 1.0` (drops fine CB 2..7 actor timbre). Do not drop below `Q5_0`. |
| **Foreign-accented English acting with Breeze cues** (e.g. Parisian French narrator doing `(chuckle)` / `(sigh)` in English) | **2-Stage Bridge:** `OmniVoice` -> `Breeze-TTS-2` -> `Overtone 48 kHz` | Stage 1: generate one clean 8 to 10 s English clip of the cloned `.voice` with `OmniVoice Q5_0` (`--lang en`). Stage 2: pass that EN bridge WAV + exact EN transcript as `--ref-wav` / `--ref-text` into `Breeze-TTS-2` Dual-CFG (`--guidance-ref 2.1 --guidance-ins 1.6`). Stage 3: finish with `Overtone Base Q8_0` (`--wav-format pcm24`). | Feeding raw non-English ref audio + non-English `--ref-text` directly into Breeze English synthesis produces slower, heavier, less energetic delivery (`17s` vs `13.7s`). |
| **48 kHz studio / social / podcast mastering** | `Overtone Base Q8_0` (Engine #22) | `35.2 MiB` GGUF, `--wav-format pcm24`, `2` steps (`WeSpeaker` lock `0.9991 to 0.9999`, `<10 kHz` corr `0.9995+`). Add `--overtone-pause-gate` (and optionally `DPDFNet-8 48k HR Natural` first) on noisy or vintage tape refs. | Do not use `overtone-small` for studio finals (too weak on `12 to 24 kHz`). |
| **Low-latency live 48 kHz voice upsampling / mic rescue** | `LavaSR v2 Q8_0` | `14.6 MiB`, `310x RT`. Use `--tts-restore-cutoff-hz 8500` on `>= 22 kHz` TTS so `0 to 8.5 kHz` actor timbre stays untouched; keep `4000 Hz` for `8/16 kHz` mics. | Never use `4 kHz` crossover on `24 kHz` cloned voices (shifts actor timbre). Keep OFF by default on Breeze (`GGML_ARIFI_BREEZE_RESTORE=0`). |
| **Ultra-fast smart-home fallback (`*_fast`)** | `Reverb-TTS Q8_0` | `12` steps, `speed=1.00`, EN/FR/DE/ES/IT/PL/PT (`~8x to 12x RT`, `--lazy-reverb` saves `311 MiB` idle VRAM). | Fast and reliable, but flatter acting than `OmniVoice` or `Breeze-TTS-2`; do not use for showcase posts or cinema narration. |
| **Preset expressive multilingual / streaming text-in** | `Qwen3-TTS-12Hz` | `Q5_0+CP:Q4_K` + `Q8_0` BigVGAN (`~2.0x RT` Vulkan, `--instruct`, `--text-stream`). | CustomVoice preset speakers only (no zero-shot ref cloning in CustomVoice checkpoint). |
| **Zero-VRAM / pure-CPU / ultra-low latency** | `Kokoro-82M` / `Kale-TTS Nano` | `Kokoro` (54 voices, EN/FR/ES/IT/PT, `10x to 19x RT`) or `Kale-Nano` (`15 to 22 MiB`, `115x RT` CPU). | Non-cloned preset voices; keep `StudioFxChain` enabled here. |

## 2. Reference Extraction & Voice Cloning SOP

Follow this exact checklist whenever creating or refreshing a persona from video, reel, podcast, or film clips:

1. **Strip music and room noise on pure CPU (`0 MB` VRAM):**
   Run `DPDFNet-8 48 kHz HR Natural Mode` at full blend:
   `llama-voice-cli --denoise models/dpdfnet8-48khz-hr-q8_0.gguf --denoise-natural --blend 1.0 --in raw_48k.wav --out clean_48k.wav`
   Partial blends (such as `0.88`) allow low synth hum or bass beds to leak between sentences, which `OmniVoice` and `Breeze-TTS-2` will imitate.
2. **Locate clean single-speaker spans with timestamps:**
   Run CPU `Cohere Transcribe 2.0 Nano Q4_K` with `--timestamps --response-format srt --lang <xx>` to find clean sentence boundaries with zero overlapping voices, radio clips, or sound effects.
3. **Cut distinct mood windows (`7 to 13 s` each):**
   Aim for 3 to 4 complementary moods when source material allows: `base` (neutral/signature delivery), `dry` (crisp witty/matter-of-fact), `dark` (dramatic/brooding), and `sarc` or `manic` (expressive/heightened).
4. **Normalize and clean edges strictly:**
   - Active speech RMS: `-19.5 to -20.5 dBFS`, peak `<= 0.90`.
   - Raised-cosine fades: `25 to 30 ms` head, `45 to 55 ms` tail, plus `25 to 35 ms` digital-zero padding (`head50 < 10`, `tail50 < 2`). Dirty ref edges cause `OmniVoice` to hallucinate `250 to 480 ms` of opening hiss/breath.
   - Keep both `48 kHz` master and clean Kaiser-decimated `24 kHz` ref WAVs.
5. **Ear-verify every trimmed ref BEFORE cloning:**
   Listen to every ref WAV before running `HiggsCodecEncoder` or `Breeze-TTS-2` to catch clipped words, stray crosstalk, or residual music.
6. **Enroll profiles for the target engines:**
   - `.voice` (`HiggsCodecEncoder`, exact native `--clone-text` and `--lang <xx>`) for `OmniVoice` and `Reverb-TTS`.
   - Matching `*-ref.wav` + `.breeze.codes` for `Breeze-TTS-2` (and an `OmniVoice` EN-bridge WAV if the source speaker is non-English and you want Breeze English acting).
7. **Prevent Breeze ref-text collision:**
   Never start a `Breeze-TTS-2` target script with the exact same opening phrase as `--ref-text` (can cause attention slip at frame 0).

## 3. Verified Persona Recipes

| Persona Archetype | Primary Live / Showcase Path | Locked Acting & CFG Defaults |
| :--- | :--- | :--- |
| **British AI Butler (`jarvis`)** | EN acting/cues: `Breeze-TTS-2` (`ref=2.3, ins=1.5`, pure untouched); EN/multilingual general: `OmniVoice Q5_0` (16-step) | Warm British RP wit; keep `jarvis.expr.json` expressive override intact. |
| **Chaotic Cinema Villain (`joker`)** | EN cues: `Breeze-TTS-2` (`ref=2.3, ins=1.5`, non-shouting gravelly rasp); general: `OmniVoice Q5_0` | Clean-edge refs (`head50 <= 7`, `tail50 = 0`); preserve cinematic decay tail (`180 ms` smooth raised-cosine fade). |
| **Calm Clinical Computer (`hal9000`)** | EN cues: `Breeze-TTS-2` (**locked `ref=2.5, ins=1.0`** for steady monotone across multi-sentence turns); vintage 1968 ref cleanup: `DPDFNet-8 Natural -> Overtone + --overtone-pause-gate` | Do not raise `ins` above `1.0` (causes sentence-to-sentence delivery drift). |
| **1940s Hardboiled Detective (`noir`)** | EN cues: `Breeze-TTS-2` (`ref=2.3, ins=1.5`); general: `OmniVoice Q5_0` | Smoky low-register cadence, clean refs. |
| **Cold Inevitable Agent (`smith`)** | EN cues: `Breeze-TTS-2` (**locked `ref=1.9, ins=1.6`**); general: `OmniVoice Q5_0`; cohesive Breeze cap up to `240` chars | Close-mic studio refs (`-20.5 dBFS`, spotless edges). |
| **French Documentary Baritone (`dimitri`)** | Pure FR & mid-sentence Franglish: **`OmniVoice Q5_0` (16-step) + `Overtone Base Q8_0` 48 kHz (`pcm24`)**; EN acting with `(chuckle)`/`(sigh)`: **2-Stage EN Bridge -> `Breeze-TTS-2` (`ref=2.1, ins=1.6`) -> `Overtone Base Q8_0` 48 kHz** | Never route French text to `Breeze-TTS-2`. Avoid `Reverb-TTS fast` for showcase posts. |

## 4. Pronunciation, Directives & Non-Breeze Hygiene

- **3-Slot Pronunciation Lexicon (`pronunciation.hpp`, `/v1/pronunciations`):**
  Format: `word = /IPA/ | latin_say [| native_script]`
  - IPA engines (`Kokoro`, `Kale`): use `/IPA/`.
  - Script-aware multilingual engines (`OmniVoice`): use `native_script` when present (for clean inline code-switching).
  - Latin-only / EN-ZH engines (`Breeze-TTS-2`, `Reverb-TTS`, `Qwen3-TTS`): stay on `latin_say` (`allow_native_script=false` on Breeze for multi-seed stability).
- **Ordering invariant:** Always run `resolve_target_language()` strictly BEFORE `apply_text_respellings()` so inline foreign words never hijack sentence language detection.
- **Stage-cue hygiene:** All non-Breeze engines (`Reverb`, `OmniVoice`, `Kale`, `Kokoro`, `Qwen3-TTS`) MUST strip Breeze parenthetical cues (`(chuckle)`, `(sigh)`, `(clears throat)`, etc.) via `VoiceDirectives::strip_breeze_parenthetical_cues()`, without touching `[word](...)` pronunciation markup.

## 5. Mandatory Verification Gate Before Promoting Any Voice Change

1. **Speaker identity lock:** Measure `WeSpeaker` cosine vs the cleaned studio reference (`>= 0.74`, target `0.80+`).
2. **Intelligibility check:** Run CPU `Cohere Transcribe 2.0 Nano Q4_K` (`--lang <xx>`) and confirm near-`0%` WER.
3. **Human/model ear check:** Always listen to generated WAVs before presenting or promoting them.
4. **No silent live regressions:** Never alter a live persona's weights, refs, prompts, or post-FX chain without an A/B check against its previous approved take and `check_jarvis_e2e.py` `11/11 PASS`.
