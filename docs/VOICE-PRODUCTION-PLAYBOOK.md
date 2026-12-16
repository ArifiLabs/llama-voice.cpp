# Voice, Persona, Video Upload & Multilingual Production Playbook

Canonical, ear-verified operational guide for choosing TTS engines, languages, video/social narration pipelines, post-processing, voice cloning SOPs, and locked persona recipes in `llama-voice.cpp`. Read this before modifying any voice profile, routing rule, or mastering chain so proven recipes never drift.

## 1. Engine & Use-Case Matrix

| Use Case | Primary Engine | Verified Config | Do Not Use / Avoid |
| :--- | :--- | :--- | :--- |
| **English theatrical acting & inline cues** (`(chuckle)`, `(sigh)`, `(clears throat)`) | `Breeze-TTS-2` Dual-CFG | `arifi-q4hq` + `Q8_0` BigVGAN (`1.44 GiB` GPU, `~1.14x RT`, `0` underruns), `studio_fx=false`, pure untouched BigVGAN | Do not stack `StudioFxChain` EQ/compressor or default `LavaSR v2` on Breeze (blurs acting dynamics). Do not route FR/AR/BCS/RO to Breeze (trained on EN/ZH only; `is_breeze_supported_lang()` now blocks `fr` so French never falls into Breeze). |
| **Multilingual cloning (600+ langs: FR, AR, BS/HR/SR, RO, ES, DE) & mid-sentence code-switching (e.g. Franglish)** | `OmniVoice Q5_0` | `16` steps, full CFG `cfg_cutoff=1.0`, `prefix_freeze=3` (`~308 MiB` VRAM, `3.1x to 3.6x RT`) | Do not cut below `16` steps or `cfg_cutoff < 1.0` (drops fine CB 2..7 actor timbre). Do not drop below `Q5_0`. |
| **Foreign-accented English acting with Breeze cues** (e.g. Parisian French narrator doing `(chuckle)` / `(sigh)` in English) | **2-Stage Bridge:** `OmniVoice` -> `Breeze-TTS-2` -> `Overtone 48 kHz` | Stage 1: generate one clean 8 to 10 s English clip of the cloned `.voice` with `OmniVoice Q5_0` (`--lang en`). Stage 2: pass that EN bridge WAV + exact EN transcript as `--ref-wav` / `--ref-text` into `Breeze-TTS-2` Dual-CFG (`--guidance-ref 2.1 --guidance-ins 1.6`). Stage 3: finish with `Overtone Base Q8_0` (`--wav-format pcm24`). | Feeding raw non-English ref audio + non-English `--ref-text` directly into Breeze English synthesis produces slower, heavier, less energetic delivery (`17.0s` vs `13.7s`). |
| **48 kHz studio / video / podcast mastering (24 kHz -> true 48 kHz)** | `Overtone Base Q8_0` (Engine #22) | `35.2 MiB` GGUF, `--wav-format pcm24`, `2` steps (`WeSpeaker` lock `0.9991 to 0.9999`, `<10 kHz` corr `0.9995+`). Restores genuine `12 to 24 kHz` studio air without changing voice identity. Add `--overtone-pause-gate` (and optionally `DPDFNet-8 48k HR Natural` first) on noisy or vintage tape refs. | Do not use `overtone-small` for studio finals (too weak on `12 to 24 kHz`). |
| **Low-latency live 48 kHz voice upsampling / mic rescue** | `LavaSR v2 Q8_0` | `14.6 MiB`, `310x RT`. Use `--tts-restore-cutoff-hz 8500` on `>= 22 kHz` TTS so `0 to 8.5 kHz` actor timbre stays untouched; keep `4000 Hz` for `8/16 kHz` mics. | Never use `4 kHz` crossover on `24 kHz` cloned voices (shifts actor timbre). Keep OFF by default on Breeze (`GGML_ARIFI_BREEZE_RESTORE=0`). |
| **Ultra-fast smart-home fallback (`*_fast`)** | `Reverb-TTS Q8_0` | `12` steps, `speed=1.00`, EN/FR/DE/ES/IT/PL/PT (`~8x to 12x RT`, `--lazy-reverb` saves `311 MiB` idle VRAM). | Fast and reliable, but flatter and cheaper sounding than `OmniVoice` or `Breeze-TTS-2`; never use for YouTube/social uploads or cinema narration. |
| **Preset expressive multilingual / streaming text-in** | `Qwen3-TTS-12Hz` | `Q5_0+CP:Q4_K` + `Q8_0` BigVGAN (`~2.0x RT` Vulkan, `--instruct`, `--text-stream`). | CustomVoice preset speakers only (no zero-shot ref cloning in CustomVoice checkpoint). |
| **Zero-VRAM / pure-CPU / crisp tech narrator presets** | `Kokoro-82M` / `Kale-TTS Nano` | `Kokoro` (54 voices, EN/FR/ES/IT/PT, `10x to 19x RT`, `StudioFxChain` ON) or `Kale-Nano` (`15 to 22 MiB`, `115x RT` CPU). | Non-cloned preset voices; `Kokoro` shines for crisp, fast, consistent technical release videos. |

## 2. Video Upload, YouTube & Social Reel Production Recipes

These are the exact verified pipelines used for launch videos, 9:16 Remotion reels, and Hugging Face / web audio demos:

| Channel / Format | Approved Voice & Engine | Mastering & Mix Chain | QA Gate |
| :--- | :--- | :--- | :--- |
| **9:16 Short-Form Tech Reels (EN)** (Remotion / Reels / Shorts / X) | `Kokoro-82M` **`af_bella`** (`speed=1.15`, crisp energetic US female host; alternates: `af_heart`, `af_nova`) via `POST /v1/audio/speech` | **Recommended upgrade:** run `Overtone Base Q8_0` (`"overtone": true` or `--overtone ... --wav-format pcm24`) to restore real `12 to 24 kHz` air BEFORE `ffmpeg` two-pass **EBU R128 `-14 LUFS`, `TP=-1.5 dB`, `LRA=11`, `alimiter=0.92`** (`48 kHz`). Mix `-27 dB` ambient pad + timed SFX underneath. | `Cohere STT` verbatim check + `tools/audit-audio-quality.py` (`DNSMOS P.835`) + ear check. |
| **16:9 Launch Videos & Proof Reels (EN)** (YouTube / HF Space / Website) | `Kokoro-82M` **`af_heart`** (US female) and **`bm_george`** (crisp UK male studio narrator) + live A/B proof clips (`DPDFNet-8` -> `Overtone`/`LavaSR`, `OmniVoice Voice Design`, 5-lang `OmniVoice`) | `Overtone Base Q8_0` (`48 kHz`) -> `-18 dBFS` RMS / `-14 LUFS` EBU R128 normalization, `0.25 to 0.35 s` beat gaps, `35 ms` crossfades on raw-vs-cleaned A/B switches. | `DNSMOS SIG/BAK/OVRL` PASS + `0.00%` STT WER + zero clipped peaks (`<= 0.92`). |
| **French & Franglish Social Reels / Posts** (`dimitri`) | Pure FR & mid-sentence Franglish: **`OmniVoice Q5_0` (16-step)** (`dimitri`, `dimitri__dry`, `dimitri__sarc`, `dimitri__dark`). French-accented EN with `(chuckle)`/`(sigh)`: **2-Stage EN Bridge -> `Breeze-TTS-2` (`ref=2.1, ins=1.6`)** | Always finish with **`Overtone Base Q8_0` (`48 kHz`, `pcm24`)** -> two-pass **EBU R128 `-14 LUFS`, `TP=-1.5 dB`**. Never ship raw `Reverb-TTS fast` or `Breeze` on French text. | `WeSpeaker cos >= 0.74` (`0.80+` target) + CPU `Cohere FR/EN` exact ASR + ear check. |

- **Pronunciation consistency across reels & live voice:** Maintain technical product terms (`Qwen`, `Vulkan`, `RDNA3`, `RADV`, `iGPU`, `VRAM`, `XDNA`, `SER7`, `Kokoro`, `Cohere`, `DPDFNet`, `LavaSR`, `Srota`, `ecobee`) in the shared `pronunciations.json` lexicon (`--pronunciations-file`) instead of ad-hoc phonetic typos in per-video scripts.

## 3. Reference Extraction & Voice Cloning SOP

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
   - Matching `*-ref.wav` + `*-ref.txt` + `.breeze.codes` for `Breeze-TTS-2` (and an `OmniVoice` EN-bridge WAV if the source speaker is non-English and you want Breeze English acting).
7. **Prevent Breeze ref-text collision:**
   Never start a `Breeze-TTS-2` target script with the exact same opening phrase as `--ref-text` (can cause attention slip at frame 0).

## 4. Verified Persona Inventory & Audit Status

| Persona | Live Routing & Locked Defaults | Ref & Sidecar Audit Status | Open Polish Items |
| :--- | :--- | :--- | :--- |
| **`jarvis`** (British AI butler) | EN cues: `Breeze-TTS-2` (`ref=2.3, ins=1.5`, untouched BigVGAN); general/multilingual: `OmniVoice Q5_0` (16-step); `jarvis.expr.json` (`steady=3.8, balanced=4.9, expressive=4.85, speed=0.96..1.05`) | `jarvis-ref.wav` (`3.98s`, `head50=10.9, tail50=0.0`, `.breeze.codes`), `jarvis__dry` (`head50=3.3, tail50=0.0`) clean. | `jarvis__warm` (`tail50=45.3`) and `jarvis__calm` (`head50=25.0, tail50=21.0`) still carry mild original edges; optional edge-clean with A/B check. |
| **`joker`** (Chaotic cinema villain) | EN cues: `Breeze-TTS-2` (`ref=2.3, ins=1.5`, non-shouting gravelly rasp); general: `OmniVoice Q5_0`; `cues/joker/` (`chuckle_1/2`, `laugh_1/2`) for non-Breeze cue splicing; `180 ms` smooth cinema tail fade | All 4 refs (`base`, `dry`, `dark`, `manic`) edge-cleaned (`head50=1.7..7.2, tail50=0.0`) with rebuilt `.voice` + 2 `.breeze.codes`. | Spotless; keep locked. |
| **`hal9000`** (Calm clinical computer) | EN cues: `Breeze-TTS-2` (**locked `ref=2.5, ins=1.0`** in `actor_router.hpp` for steady monotone across multi-sentence turns); general: `OmniVoice Q5_0` | All 4 refs + `.breeze.codes` present. | **Actionable ref cleanup:** `hal9000-ref.wav` has `head50=876.4, tail50=91.1` (1968 tape hiss + abrupt onset), and `calm`/`dark`/`warm` have `head50=52.9..67.8`. Proven fix: `DPDFNet-8 48k HR Natural -> Overtone Base Q8_0 --overtone-pause-gate` + edge trim (A/B before replacing live). |
| **`noir`** (1940s hardboiled detective) | EN cues: `Breeze-TTS-2` (`ref=2.3, ins=1.5`, smoky low-register deadpan); general: `OmniVoice Q5_0` | All 4 refs (`base`, `calm`, `dark`, `dry`) clean (`head50=0.2..9.2, tail50=1.6..6.8`) + `.breeze.codes`. | Spotless; keep locked. |
| **`smith`** (Cold inevitable agent) | EN cues: `Breeze-TTS-2` (**locked `ref=1.9, ins=1.6`** in `actor_router.hpp`, cohesive cap `240` chars); general: `OmniVoice Q5_0` | All 4 close-mic studio refs (`base`, `dry`, `dark`, `manic`) spotless (`head50=0.0, tail50=0.0`) + `.breeze.codes`. | Spotless; keep locked. |
| **`dimitri`** (French documentary concierge, **LIVE**) | Pure FR & Franglish: **`OmniVoice Q5_0` (16-step)** (`dimitri`, `__dry`, `__dark`, `__sarc`); EN acting w/ cues: **auto `-breeze-ref.wav` 2-Stage EN Bridge -> `Breeze-TTS-2` (locked `ref=2.1, ins=1.6`)** | 4 spotless FR studio refs (`head50=0.0, tail50=0.0`) + `.voice` profiles + `dimitri-breeze-ref.wav` + `.breeze.codes` (0 ms ref encode). | Live in `voice-unified.service` + HA (`dimitri`, Parisian indigo UI & LED). |
| **`atlas`** (Deep documentary narrator, **LIVE**) | All EN turns (`--breeze-voices atlas`): **`Breeze-TTS-2` (`arifi-q4hq`, `calmbaritone` soulful prompt, locked `ref=1.45, ins=2.40`) + native `LavaSR v2` (`8.5 kHz -> 48 kHz`) + `StudioFxConfig::broadcast_narrator` EQ/2:1 dynamics**; fast/non-EN fallback: `OmniVoice Q5_0` (`atlas`, `__calm`, `__dry`, `__dark`) | Exact raw `anchor_calm_baritone.wav` installed as `atlas-breeze-ref.wav` + `atlas-ref.wav` (`head50=0.0, tail50=0.0`) + `.breeze.codes` (0 ms ref encode) + `atlas.voice` (`WeSpeaker cos=0.8251`). Zero vocal cues (no `(sigh)`). | Live in `voice-unified.service` + HA (`atlas`, deep cinema teal UI & LED). |
| **`af_bella` / `af_heart` / `bm_george`** (Video upload hosts) | `Kokoro-82M` (`af_bella @ 1.15x` for 9:16 tech reels, `af_heart`/`bm_george` for 16:9 launch videos) + `Overtone Base Q8_0` 48 kHz + EBU R128 `-14 LUFS` | Built-in `kokoro-82m-f16.gguf` presets (`DNSMOS SIG 3.56 to 3.72 / BAK 4.14 to 4.20`). | Wire `"overtone": true` into `video-studio` scripts for genuine `12 to 24 kHz` air. |

## 5. Pronunciation, Directives & Non-Breeze Hygiene

- **3-Slot Pronunciation Lexicon (`pronunciation.hpp`, `/v1/pronunciations`):**
  Format: `word = /IPA/ | latin_say [| native_script]`
  - IPA engines (`Kokoro`, `Kale`): use `/IPA/`.
  - Script-aware multilingual engines (`OmniVoice`): use `native_script` when present (for clean inline code-switching).
  - Latin-only / EN-ZH engines (`Breeze-TTS-2`, `Reverb-TTS`, `Qwen3-TTS`): stay on `latin_say` (`allow_native_script=false` on Breeze for multi-seed stability).
- **Ordering invariant:** Always run `resolve_target_language()` strictly BEFORE `apply_text_respellings()` so inline foreign words never hijack sentence language detection.
- **Stage-cue hygiene:** All non-Breeze engines (`Reverb`, `OmniVoice`, `Kale`, `Kokoro`, `Qwen3-TTS`) MUST strip Breeze parenthetical cues (`(chuckle)`, `(sigh)`, `(clears throat)`, etc.) via `VoiceDirectives::strip_breeze_parenthetical_cues()`, without touching `[word](...)` pronunciation markup.
- **Breeze language guard (`actor_router.hpp`):** `is_breeze_supported_lang()` strictly allows `en` and `zh` (plus empty/`auto`), blocking `fr`, `ar`, `bs`, `hr`, `sr`, `ro`, etc., so non-English turns always route to `OmniVoice`.

## 6. Mandatory Verification Gate Before Promoting Any Voice Change

1. **Speaker identity lock:** Measure `WeSpeaker` cosine vs the cleaned studio reference (`>= 0.74`, target `0.80+`).
2. **Intelligibility check:** Run CPU `Cohere Transcribe 2.0 Nano Q4_K` (`--lang <xx>`) and confirm near-`0%` WER.
3. **Human/model ear check:** Always listen to generated WAVs before presenting or promoting them.
4. **No silent live regressions:** Never alter a live persona's weights, refs, prompts, or post-FX chain without an A/B check against its previous approved take and `check_jarvis_e2e.py` `11/11 PASS`.
