"""Verified v2.2 Hugging Face specs (Part 2: Stages 5-6, Multi-Stage Omni, and Unified Bundle Hub, 12 repos)."""

SPECS_PART2 = [
    # ==================== STAGE 5: TEXT-TO-SPEECH & CODEC ====================
    {
        "repo_id": "ArifiLabs/OmniVoice-GGUF",
        "logo_key": "k2-fsa",
        "orig_label": "k2-fsa/OmniVoice",
        "lic_badge": "Apache-2.0",
        "lic_kind": "open",
        "stages": [5],
        "role_eyebrow": "PIPELINE ROLE: STAGE 5 OF 6 (600+-LANGUAGE VOICE-CLONING TTS)",
        "title": "k2-fsa OmniVoice (GGUF)",
        "subtitle": "600+ languages, zero-shot voice cloning, Voice Design & [sigh] at 4.52x RT",
        "pills": ["4.52x RT Vulkan", "413 MiB Q5_0", "600+ Languages", "Apache-2.0"],
        "dl_cmd": "llama-voice-cli --download omnivoice-pack",
        "tags": ["gguf", "tts", "text-to-speech", "voice-cloning", "omnivoice", "multilingual", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) (`Apache-2.0`), a 613M non-autoregressive masked-diffusion TTS covering **600+ languages** (including French, Arabic, Bosnian, Serbian, Croatian, Romanian), zero-ref Voice Design, and inline `[sigh]`.\n\n"
            "**What we built:** `Q5_0` (`413.5 MiB`) and `Q8_0` (`626.6 MiB`) native C++20 / `ggml-vulkan` GGUFs hitting **`4.52x` real-time** (`436 ms` clause-1 TTFA, `~308 MiB` active VRAM) and sharing the `42.7 MiB` [ArifiLabs/Higgs-Audio-V2-Codec-GGUF](https://huggingface.co/ArifiLabs/Higgs-Audio-V2-Codec-GGUF) vocoder."
        ),
        "story": {
            "headline": "From PyTorch 600-Lang Diffusion to 4.52x RT Zero-Python Vulkan TTS",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan)",
            "before_title": "k2-fsa/OmniVoice (PyTorch)",
            "before_sub": "613M 600+-language masked-diffusion TTS",
            "before_runtime": "Python + PyTorch + Higgs Audio V2 Codec",
            "before_metric_lbl": "RAW FP16 / PYTHON COST",
            "before_metric_val": "~1.3 GB weights + PyTorch VRAM overhead",
            "before_pains": [
                "Heavy Python + PyTorch dependency chain",
                "Slow first-audio latency on long sentences",
                "Default cfg_cutoff=0.55 caused timbre drift",
            ],
            "built_title": "Fused ggml-vulkan Q5_0 Engine",
            "steps": [
                ("1. Lossless Q5_0 (413.5 MiB) & Q8_0", "3x smaller than FP16 with zero timbre loss"),
                ("2. Clause-1 Streaming + Prefix Freeze=3", "436 ms TTFA and 4.52x RT on Radeon 780M"),
                ("3. Fixed Speaker Likeness (cfg_cutoff=1.0)", "Raised cloned WeSpeaker cosine 0.626 -> 0.827"),
                ("4. Shared 42.7 MiB HiggsDAC Vocoder", "One command (--download omnivoice-pack) ready"),
            ],
            "after_metric_lbl": "VERIFIED SER7 VULKAN SPEED",
            "after_metric_val": "4.52x RT  ·  436 ms Clause-1 TTFA",
            "after_metric_sub": "~308 MiB active VRAM | 0 MiB idle (--lazy-omnivoice)",
            "after_footprint": "413.5 MiB Q5_0 + 42.7 MiB HiggsDAC",
            "after_parity": "WeSpeaker likeness cos = 0.827 | 600+ langs",
            "after_wins": [
                "Zero-ref Voice Design + native FR/AR/BS/SR/RO",
                "4.52x RT Vulkan with 414 MiB compact Q5_0 weights",
            ],
            "ruled_out": [
                ("Tested steps < 12, cfg_stride >= 2, prefix_freeze < 3, and Q4_K / Q4_0:",
                 "All caused audible pronunciation or timbre drift. Locked Q5_0 + 16-step studio."),
                ("4 kHz phone-band LavaSR crossover erased 4-12 kHz actor harmonics:",
                 "Raised TTS restore cutoff to 8.5 kHz (or finish with Overtone / AP-BWE 24k->48k)."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  docs/VOICE-PRODUCTION-PLAYBOOK.md",
            "picker": [
                ("Pick OmniVoice:", "600+ languages, zero-shot cloning, Voice Design (414 MiB)."),
                ("Pick Breeze-TTS-2:", "Theatrical English acting with inline (laugh)/(sigh) cues."),
                ("Pick Qwen3-TTS-12Hz:", "Streaming TTS with --instruct emotion across 10 languages."),
            ],
        },
        "file_notes": {
            "omnivoice-q5_0.gguf": "**Recommended default** (`413.5 MiB`, `4.52x RT` Vulkan, `436 ms` TTFA, zero quality loss)",
            "omnivoice-q8_0.gguf": "Near-FP16 reference quality (`626.6 MiB`)",
        },
        "quickstart_bash": """# 1. Download OmniVoice Q5_0 + required 42.7 MiB HiggsDAC vocoder in one command (zero Python)
llama-voice-cli --download omnivoice-pack --models-dir models

# 2. Synthesize with zero-reference Voice Design or a .voice clone
llama-voice-cli --omnivoice models/omnivoice-q5_0.gguf --dac models/higgs-dac-decoder-f16.gguf \\
  --voice auto --text "Bonjour tout le monde, zero Python local synthesis." --out out.wav""",
        "boundaries_md": (
            "- **Required companion vocoder:** needs `higgs-dac-decoder-f16.gguf` (`42.7 MiB`) from [ArifiLabs/Higgs-Audio-V2-Codec-GGUF](https://huggingface.co/ArifiLabs/Higgs-Audio-V2-Codec-GGUF) (bundled automatically by `--download omnivoice-pack`).\n"
            "- **Pick `OmniVoice-GGUF`** for multilingual cloning (600+ languages), regional Voice Design, and fast `4.52x RT` generation.\n"
            "- **Pick `Breeze-TTS-2-GGUF`** for the richest theatrical English acting with inline `(laugh)` / `(sigh)` cues."
        ),
        "upstream_md": "[k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) (k2-fsa / Next-Gen Kaldi)",
        "license_md": "Apache-2.0 (paired HiggsDAC vocoder uses Boson Higgs Audio 2 Community License)",
        "runtime_ref": "tools/convert_omnivoice_to_gguf.py, src/models/reverb_tts.cpp",
    },
    {
        "repo_id": "ArifiLabs/Breeze-TTS-2-GGUF",
        "logo_key": "BreezeBlue",
        "orig_label": "BreezeBlue/Breeze-TTS-2",
        "lic_badge": "Breeze-NC",
        "lic_kind": "nc",
        "stages": [5],
        "role_eyebrow": "PIPELINE ROLE: STAGE 5 OF 6 (THEATRICAL ACTOR TTS)",
        "title": "Breeze-TTS-2 (GGUF)",
        "subtitle": "Theatrical Dual-CFG voice acting, (laugh)/(sigh) cues & zero-shot cloning",
        "pills": ["1.14x RT Vulkan", "1.70 GiB arifi-q4hq", "-763 MiB VRAM", "Breeze-NC*"],
        "dl_cmd": "llama-voice-cli --download actor-tts-pack",
        "tags": ["gguf", "tts", "text-to-speech", "voice-cloning", "expressive-tts", "breeze-tts-2", "llama-voice.cpp"],
        "license_note": "Inference runtime in `llama-voice.cpp` is licensed `MITNC-1.0`; upstream `BreezeBlue/Breeze-TTS-2` model weights are licensed `Breeze-NC` and the 12 Hz encoder/decoder are `Apache-2.0`.",
        "intro_md": (
            "**Original model:** [BreezeBlue/Breeze-TTS-2](https://huggingface.co/BreezeBlue/Breeze-TTS-2) (`Breeze-NC`), a 3B expressive actor TTS supporting Dual-CFG (`--guidance-ref` + `--guidance-ins`), inline `(laugh)` / `(sigh)` cues, Voice Design, and zero-shot voice cloning.\n\n"
            "**What we built:** Our tuned **`arifi-q4hq`** mixed-quant recipe (`1.70 GiB`, `q4_k` backbone + `q8_0` acoustic head) with zero-copy `mmap` text-embedding offload (`-763 MiB` GPU VRAM), `.breeze.codes` `0 ms` ref caching, and shared `Q8_0` 12 Hz BigVGAN (`1.04x to 1.19x RT` on Radeon 780M)."
        ),
        "story": {
            "headline": "From 6 GB PyTorch 3B Actor Model to 1.46 GiB GPU Mixed-Quant Engine",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan)",
            "before_title": "BreezeBlue/Breeze-TTS-2",
            "before_sub": "3B expressive Dual-CFG actor TTS + Mimi",
            "before_runtime": "Python + PyTorch + ~6 GB BF16 weights",
            "before_metric_lbl": "RAW GPU FOOTPRINT",
            "before_metric_val": "~6+ GB VRAM + slow Python ref encoding",
            "before_pains": [
                "Huge text embedding table eats 763 MiB GPU VRAM",
                "Re-encoding reference WAV wastes time every turn",
                "Stacked FX/LavaSR over-processed BigVGAN output",
            ],
            "built_title": "arifi-q4hq Mixed-Quant + Zero-Copy",
            "steps": [
                ("1. Tuned arifi-q4hq Recipe (1.70 GiB)", "q4_k backbone + q8_0 acoustic head (0 quality loss)"),
                ("2. Zero-Copy mmap Text-Embedding Offload", "Cuts active GPU VRAM by -763 MiB (1,459 MiB GPU)"),
                ("3. .breeze.codes 0 ms Ref Cache + KV Prefix", "Instant zero-shot voice cloning across turns"),
                ("4. Shared 165 MiB Q8_0 12 Hz BigVGAN", "-18.1% faster vocoder + clean raw BigVGAN default"),
            ],
            "after_metric_lbl": "VERIFIED SER7 VULKAN SPEED",
            "after_metric_val": "1.04x to 1.19x RT  (1,459 MiB GPU)",
            "after_metric_sub": "-763 MiB GPU VRAM | 0 MiB idle (lazy loaded)",
            "after_footprint": "1.70 GiB arifi-q4hq  ·  0 MiB idle VRAM",
            "after_parity": "WeSpeaker actor likeness cos = 0.8238",
            "after_wins": [
                "Natural (laugh)/(sigh) + Dual-CFG acting control",
                "Audiobook --batch-chapters + 24/32-bit WAV ready",
            ],
            "ruled_out": [
                ("Tested 6 alternate quants (iq4_xs, ddq3k, lean, compact, ddq40, DD_CFG 10/12):",
                 "All scored slower or lower WeSpeaker actor likeness than arifi-q4hq (0.8238)."),
                ("Defaulting StudioFxChain + LavaSR v2 on Breeze made voices sound over-pumped:",
                 "Turned off by default (9afb08d); finish cleanly with Overtone or AP-BWE 24k->48k."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  tests/test_breeze_tts.cpp",
            "picker": [
                ("Pick Breeze-TTS-2:", "Theatrical acting, videos, audiobooks, inline (laugh)/(sigh)."),
                ("Pick Qwen3-TTS-12Hz:", "Sub-second 512 ms streaming TTS + --instruct across 10 langs."),
                ("Pick OmniVoice:", "600+ languages, regional accents & fast 4.52x RT cloning."),
            ],
        },
        "file_notes": {
            "breeze-tts-2-arifi-q4hq.gguf": "**Recommended actor default** (`1.70 GiB`, `-763 MiB` GPU VRAM, `1.14x RT`, `cos=0.8238`, Breeze-NC)",
            "breeze-tts-2-encoder-12hz-f16.gguf": "Apache-2.0 12 Hz Mimi speech encoder for zero-shot `.breeze.codes` voice cloning",
        },
        "quickstart_bash": """# 1. Download Breeze-TTS-2 + shared Q8_0 12 Hz BigVGAN + encoder (zero Python)
llama-voice-cli --download actor-tts-pack --models-dir models

# 2. Synthesize theatrical speech with Dual-CFG acting and inline cues
llama-voice-cli --breeze-tts models/breeze-tts-2-arifi-q4hq.gguf \\
  --breeze-dec models/qwen3-tts-decoder-12hz-q8_0.gguf \\
  --instruct "Warm late-night cinema narrator, wry humor" \\
  --text "(sigh) Everything runs locally now. Zero cloud APIs." --out out.wav""",
        "boundaries_md": (
            "- **Pick `Breeze-TTS-2-GGUF`** for the richest theatrical English acting, videos, inline `(laugh)`/`(sigh)`, and audiobook narration (finish with `Overtone Base 48 kHz`).\n"
            "- **Pick `Qwen3-TTS-12Hz-GGUF`** when you need sub-second streaming (`512 ms` TTFA) across 10 languages.\n"
            "- **Pick `OmniVoice-GGUF`** for French, Spanish, Bosnian, Arabic, and 600+ languages."
        ),
        "upstream_md": "[BreezeBlue/Breeze-TTS-2](https://huggingface.co/BreezeBlue/Breeze-TTS-2) (BreezeBlue)",
        "license_md": "Breeze-NC (upstream weights); 12 Hz encoder/decoder Apache-2.0; `llama-voice.cpp` runtime MITNC-1.0",
        "runtime_ref": "tools/convert_breeze_tts_to_gguf.py, src/models/breeze_tts.cpp",
    },
    {
        "repo_id": "ArifiLabs/Qwen3-TTS-12Hz-GGUF",
        "logo_key": "Qwen",
        "orig_label": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "lic_badge": "Apache-2.0",
        "lic_kind": "open",
        "stages": [5],
        "role_eyebrow": "PIPELINE ROLE: STAGE 5 OF 6 (STREAMING EXPRESSIVE TTS)",
        "title": "Qwen3-TTS-12Hz 1.7B (GGUF)",
        "subtitle": "Streaming 12 Hz expressive TTS (9 voices, 10 langs, --instruct, 512 ms TTFA)",
        "pills": ["2.18x RT Vulkan", "1.42 GiB Q5+CP4K", "512 ms TTFA", "Apache-2.0"],
        "dl_cmd": "llama-voice-cli --download qwen3-tts-pack",
        "tags": ["gguf", "tts", "text-to-speech", "qwen3-tts", "streaming-tts", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) (`Apache-2.0`), Alibaba Qwen's 1.7B expressive 12 Hz codec TTS with 9 studio voices, 10 languages, and natural-language `--instruct` style control.\n\n"
            "**What we built:** Mixed-quant **`Q5_0 + Code-Predictor Q4_K`** (`1.42 GiB`), shared `165 MiB` `Q8_0` BigVGAN vocoder (`-18.1%` faster), and our **stateful `CodecStream`** (`3.6x to 6.3x` faster streaming chunks) hitting **`2.18x` real-time** and **`512 ms` TTFA** on consumer Vulkan."
        ),
        "story": {
            "headline": "From 4 GB PyTorch Qwen3-TTS to 512 ms TTFA Stateful Vulkan Engine",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan)",
            "before_title": "Qwen3-TTS-12Hz-1.7B (PyTorch)",
            "before_sub": "1.7B Talker + 16-codebook CP + 12 Hz BigVGAN",
            "before_runtime": "Python + PyTorch + Transformers + FlashAttn",
            "before_metric_lbl": "RAW PYTHON / RE-DECODE COST",
            "before_metric_val": "~4.2 GB VRAM + stateless chunk re-decode",
            "before_pains": [
                "Stateless BigVGAN re-decodes overlap every chunk",
                "BF16 weights + PyTorch eat 4+ GB VRAM",
                "No bidirectional LLM text-stream integration",
            ],
            "built_title": "Stateful CodecStream + Mixed Quant",
            "steps": [
                ("1. Q5_0 Talker + Q4_K Code Predictor", "1.42 GiB total (3x smaller, crisp expressiveness)"),
                ("2. Shared Q8_0 12 Hz BigVGAN (165 MiB)", "-18.1% faster vocoder shared with Breeze-TTS-2"),
                ("3. Stateful Streaming CodecStream", "3.6x-6.3x faster incremental chunk decode"),
                ("4. Bidirectional Text-Stream + --instruct", "512 ms TTFA and 2.18x RT on Radeon 780M"),
            ],
            "after_metric_lbl": "VERIFIED SER7 STREAMING SPEED",
            "after_metric_val": "2.18x RT  ·  512 ms TTFA",
            "after_metric_sub": "Stateful CodecStream 3.6x-6.3x faster chunks",
            "after_footprint": "1.42 GiB Talker + 165 MiB Q8_0 BigVGAN",
            "after_parity": "9 CustomVoice speakers · 10 langs · Apache-2.0",
            "after_wins": [
                "Sub-second 512 ms streaming TTFA with stateful CodecStream",
                "Natural --instruct emotion & style prompts across 10 langs",
            ],
            "ruled_out": [
                ("Stateless sliding-window BigVGAN decoding for live streaming:",
                 "Wasted 3-6x GPU compute re-decoding context. Replaced with exact stateful CodecStream."),
                ("Using FP16 BigVGAN (315 MiB) when Q8_0 (165 MiB) gave identical audio:",
                 "Q8_0 cut vocoder VRAM in half and ran 18.1% faster with zero audible loss."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  tests/test_qwen3_tts.cpp",
            "picker": [
                ("Pick Qwen3-TTS-12Hz:", "512 ms streaming TTS + --instruct across 10 languages."),
                ("Pick Breeze-TTS-2:", "Theatrical voice cloning + inline (laugh)/(sigh) acting."),
                ("Pick Kokoro-82M:", "Ultra-light 162 MiB CPU/iGPU TTS (22.8x RT, 54 voices)."),
            ],
        },
        "file_notes": {
            "qwen3-tts-1b7-customvoice-q5_0-cp4k.gguf": "**Recommended default** (`1.42 GiB`, `2.18x RT` Vulkan, `512 ms` TTFA, 9 voices, 10 langs)",
            "qwen3-tts-decoder-12hz-q8_0.gguf": "**Recommended shared 12 Hz BigVGAN vocoder** (`165 MiB`, `-18.1%` faster, shared with Breeze-TTS-2)",
            "qwen3-tts-decoder-12hz-f16.gguf": "Full FP16 12 Hz BigVGAN reference vocoder (`315 MiB`)",
        },
        "quickstart_bash": """# 1. Download Qwen3-TTS 1.7B + Q8_0 12 Hz BigVGAN vocoder (zero Python, Apache-2.0)
llama-voice-cli --download qwen3-tts-pack --models-dir models

# 2. Synthesize expressive speech with natural-language --instruct control
llama-voice-cli --qwen3-tts models/qwen3-tts-1b7-customvoice-q5_0-cp4k.gguf \\
  --qwen3-dec models/qwen3-tts-decoder-12hz-q8_0.gguf \\
  --voice ryan --instruct "Warm, confident tech presenter" \\
  --text "Local streaming voice AI with zero Python dependencies." --out out.wav""",
        "boundaries_md": (
            "- **Pick `Qwen3-TTS-12Hz-GGUF`** for expressive streaming synthesis with `--instruct` control and `512 ms` TTFA across 10 languages.\n"
            "- **Pick `OmniVoice-GGUF`** if you need zero-shot cloning across 600+ languages in a 3.4x smaller file."
        ),
        "upstream_md": "[Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) (Alibaba Qwen)",
        "license_md": "Apache-2.0",
        "runtime_ref": "tools/convert_qwen3_tts_to_gguf.py, src/models/qwen3_tts.cpp",
    },
    {
        "repo_id": "ArifiLabs/Kokoro-82M-GGUF",
        "logo_key": "hexgrad",
        "orig_label": "hexgrad/Kokoro-82M",
        "lic_badge": "Apache-2.0",
        "lic_kind": "open",
        "stages": [5],
        "role_eyebrow": "PIPELINE ROLE: STAGE 5 OF 6 (FAST MULTILINGUAL TTS · 54 VOICES)",
        "title": "Kokoro-82M (GGUF)",
        "subtitle": "54 built-in voices across 9 languages in one 162 MiB GGUF at 13.5x RT",
        "pills": ["13.5x RT Vulkan", "162 MiB Q8_0", "54 Voices · 9 Langs", "Apache-2.0"],
        "dl_cmd": "llama-voice-cli --download kokoro-82m",
        "tags": ["gguf", "tts", "text-to-speech", "kokoro", "kokoro-82m", "multilingual", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (`Apache-2.0`), the beloved 82M StyleTTS2/ISTFTNet multilingual TTS normally requiring Python, PyTorch, `espeak-ng`, and separate `.pt` voice packs.\n\n"
            "**What we built:** All 54 voices, weights, and English US/GB CMUdict + neural KG2P front-end packed into **one self-contained GGUF** (`162 MiB` `Q8_0` or `F16`) running at **`13.5x` real-time** with zero Python and zero `espeak-ng`."
        ),
        "story": {
            "headline": "From Python + espeak-ng + 54 Files to One 162 MiB 13.5x RT GGUF",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan + CPU)",
            "before_title": "hexgrad/Kokoro-82M (PyTorch)",
            "before_sub": "82M StyleTTS2 + 54 voice packs + espeak-ng",
            "before_runtime": "Python + PyTorch + espeak-ng + misaki G2P",
            "before_metric_lbl": "SETUP & RUNTIME FRICTION",
            "before_metric_val": "55+ files + native espeak-ng + Python venv",
            "before_pains": [
                "espeak-ng binary & GPL/packaging headaches",
                "Separate .pt voice files scattered on disk",
                "Raw numbers/units ('72 deg', 'API') misread",
            ],
            "built_title": "Self-Contained C++20 Kokoro GGUF",
            "steps": [
                ("1. All 54 Voices + CMUdict + KG2P Inside", "One single GGUF file, zero espeak-ng needed"),
                ("2. Built-In C++20 TextNormalizer", "Speaks years, units, APIs & abbreviations right"),
                ("3. Native ggml-vulkan & Pure-CPU Fast Path", "13.5x RT Vulkan; runs cleanly on 8 GB CPU rigs"),
                ("4. Real-Time StudioFxChain + Streaming", "Crisp technical narration & smart-home replies"),
            ],
            "after_metric_lbl": "VERIFIED SER7 SPEED",
            "after_metric_val": "13.5x RT  ·  54 Voices · 9 Langs",
            "after_metric_sub": "Zero Python · Zero espeak-ng · 1 self-contained file",
            "after_footprint": "162 MiB Q8_0 / 192 MiB F16",
            "after_parity": "Apache-2.0 · Tier 1 CPU & Tier 2 All-Rounder default",
            "after_wins": [
                "Crisp, consistent voices for videos & smart homes",
                "3-slot PronunciationLexicon fixes domain terms",
            ],
            "ruled_out": [
                ("Relying on external espeak-ng subprocesses for phoneme conversion:",
                 "Eliminated completely via embedded CMUdict + neural KG2P + multi-lang rules."),
                ("Using Kokoro when custom zero-shot voice cloning is required:",
                 "Kokoro uses 54 fixed voices; switch to OmniVoice or Breeze-TTS-2 for cloning."),
            ],
            "receipt_ref": "Receipts: docs/VOICE-PRODUCTION-PLAYBOOK.md  ·  tests/test_kokoro_tts.cpp",
            "picker": [
                ("Pick Kokoro-82M:", "Fastest everyday multi-voice TTS (Tier 1 CPU & Tier 2)."),
                ("Pick Kale-TTS-Nano:", "Tiny 22.6 MiB 118.5x RT pure-CPU edge English TTS."),
                ("Pick OmniVoice:", "Zero-shot voice cloning & 600+ languages (413 MiB)."),
            ],
        },
        "file_notes": {
            "kokoro-82m-q8_0.gguf": "**Recommended compact default** (`162 MiB`, all 54 voices + CMUdict + KG2P, Apache-2.0)",
            "kokoro-82m-f16.gguf": "Full FP16 reference (`192 MiB`, all 54 voices + CMUdict + KG2P, `13.5x RT`)",
        },
        "quickstart_bash": """# 1. Download verified Kokoro-82M all-in-one GGUF (zero Python, zero espeak-ng)
llama-voice-cli --download kokoro-82m --models-dir models

# 2. Synthesize 24 kHz speech with any of the 54 built-in voices
llama-voice-cli --kokoro models/kokoro-82m-f16.gguf --voice af_heart \\
  --text "Fifty four built-in voices in one self-contained GGUF." --out out.wav""",
        "boundaries_md": (
            "- **Pick `Kokoro-82M-GGUF`** for fast (`22.8x RT`), compact (`162 MiB`) multi-voice TTS on any laptop or smart-home hub (`54` preset voices, `9` languages, spoken code/math).\n"
            "- **Pick `OmniVoice-GGUF` or `Breeze-TTS-2-GGUF`** when you need custom zero-shot voice cloning."
        ),
        "upstream_md": "[hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (hexgrad)",
        "license_md": "Apache-2.0",
        "runtime_ref": "tools/convert_kokoro_to_gguf.py, src/models/kokoro_tts.cpp",
    },
    {
        "repo_id": "ArifiLabs/Kale-TTS-1-Nano-GGUF",
        "logo_key": "KaleComputer",
        "orig_label": "KaleComputer/kale-tts-1-nano",
        "lic_badge": "Apache-2.0",
        "lic_kind": "open",
        "stages": [5],
        "role_eyebrow": "PIPELINE ROLE: STAGE 5 OF 6 (ULTRA-FAST 23 MB PURE-CPU TTS)",
        "title": "Kale-TTS-1-Nano (GGUF)",
        "subtitle": "22.6 MiB all-in-one 118.5x RT pure-CPU TTS (10 US/UK voices + KG2P)",
        "pills": ["118.5x RT CPU", "22.6 MiB GGUF", "0 MiB VRAM", "Apache-2.0"],
        "dl_cmd": "llama-voice-cli --download kale-nano",
        "tags": ["gguf", "tts", "text-to-speech", "kale-tts", "edge-tts", "cpu-tts", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [KaleComputer/kale-tts-1-nano](https://huggingface.co/KaleComputer/kale-tts-1-nano) (`Apache-2.0`), an ultra-compact English neural TTS shipped as an ONNX graph plus separate Node.js G2P scripts (`to_ids.mjs`) and voice tensors.\n\n"
            "**What we built:** A **zero-Node.js, zero-ONNX-Runtime, single `22.6 MiB` GGUF** embedding all weights, 10 US/UK voices, CMUdict lexicons, and the neural KG2P BiGRU running at **`118.5x` real-time on pure CPU** (`cos = 0.9996` waveform parity)."
        ),
        "story": {
            "headline": "From Python + ONNX + Node.js Stack to One 22.6 MiB 118.5x RT GGUF",
            "hw_tag": "Verified on Beelink SER7 (Ryzen 7 7840HS · 0 MiB VRAM)",
            "before_title": "KaleComputer/kale-tts-1-nano",
            "before_sub": "15 MB ONNX TTS + Node.js G2P + 10 voices",
            "before_runtime": "Python + ONNX Runtime + Node.js (to_ids.mjs)",
            "before_metric_lbl": "MULTI-RUNTIME BLOAT",
            "before_metric_val": "3 runtimes (Py + ORT + Node) for 15 MB TTS",
            "before_pains": [
                "Needs Node.js just to convert text to phonemes",
                "ONNX Runtime + Python add ~350+ MB RAM",
                "Separate voice files & lexicon tables on disk",
            ],
            "built_title": "Single-File C++20 Edge TTS",
            "steps": [
                ("1. Wire-Format ONNX -> Single GGUF", "Packs model + 10 voices + CMUdict + KG2P in 22.6 MiB"),
                ("2. Eliminated Node.js & ONNX Runtime", "Native C++20 US/GB lexicon + neural KG2P BiGRU"),
                ("3. Pure-CPU AVX-512 / AVX2 Fast Path", "118.5x RT pure CPU with 0 MiB GPU VRAM"),
                ("4. Exact 8-Stage Numerical Verification", "Stage cos = 1.000000 | waveform cos = 0.999608"),
            ],
            "after_metric_lbl": "PURE CPU SPEED",
            "after_metric_val": "118.5x RT Pure CPU  (0 MiB VRAM)",
            "after_metric_sub": "Synthesizes 4 s speech in ~34 ms on CPU",
            "after_footprint": "22.6 MiB Single GGUF  ·  0 MiB VRAM",
            "after_parity": "Waveform cos = 0.999608 vs ONNX Runtime",
            "after_wins": [
                "Instant sub-40 ms spoken alerts & voice feedback",
                "100% Apache-2.0 including dizione lexicon tables",
            ],
            "ruled_out": [
                ("Raw technical units ('24 kHz', '780M') tripped Kale's lightweight G2P:",
                 "Handled upstream in C++20 TextNormalizer while preserving 0.00% WER."),
                ("Using Kale-Nano for cinema narration or non-English languages:",
                 "Kale is English-only edge TTS; use Kokoro-82M or OmniVoice for richer voices."),
            ],
            "receipt_ref": "Receipts: docs/receipts/2026-12-05-ab-benchmark-report.md  ·  tests/test_kale_tts.cpp",
            "picker": [
                ("Pick Kale-TTS-Nano:", "Instant 22.6 MiB pure-CPU alerts, edge SBCs, 0 VRAM."),
                ("Pick Kokoro-82M:", "Richer studio voices & 9 languages (162 MiB, 54 voices)."),
                ("Pick OmniVoice:", "Custom voice cloning & 600+ languages (413 MiB)."),
            ],
        },
        "file_notes": {
            "kale-nano.gguf": "**Single self-contained GGUF** (`22.6 MiB`, 10 US/UK voices + CMUdict + KG2P, `118.5x RT` CPU, Apache-2.0)",
        },
        "quickstart_bash": """# 1. Download verified Kale-TTS-1-Nano all-in-one GGUF (zero Python, zero Node.js)
llama-voice-cli --download kale-nano --models-dir models

# 2. Synthesize instant 24 kHz speech on pure CPU (0 MiB VRAM)
llama-voice-cli --kale models/kale-nano.gguf --voice kenzie \\
  --text "Instant local speech synthesis in twenty two megabytes." --out out.wav""",
        "boundaries_md": (
            "- **Pick `Kale-TTS-1-Nano-GGUF`** for the tiniest (`22.6 MiB`) and fastest (`118.5x RT`) pure-CPU English TTS with zero GPU usage.\n"
            "- **Pick `Kokoro-82M-GGUF`** for noticeably fuller vocal richness and 9 languages."
        ),
        "upstream_md": "[KaleComputer/kale-tts-1-nano](https://huggingface.co/KaleComputer/kale-tts-1-nano) (Kale Computer)",
        "license_md": "Apache-2.0 (including embedded `dizione` lexicon tables; full [`LICENSE`](./LICENSE) included)",
        "runtime_ref": "tools/convert_kale_gguf.py, src/models/kale_tts.cpp",
    },
    {
        "repo_id": "ArifiLabs/Reverb-TTS-GGUF",
        "logo_key": "software-mansion",
        "orig_label": "software-mansion/Reverb-TTS",
        "lic_badge": "CC-BY-NC",
        "lic_kind": "nc",
        "stages": [5],
        "role_eyebrow": "PIPELINE ROLE: STAGE 5 OF 6 (FAST MASKED-DIFFUSION VOICE TTS)",
        "title": "Reverb-TTS (GGUF)",
        "subtitle": "Fast 12x RT Vulkan multilingual voice-cloning TTS sharing HiggsDAC (0 idle VRAM)",
        "pills": ["12.0x RT Vulkan", "311 MiB Q8_0", "Zero-Shot Clone", "CC-BY-NC-4.0"],
        "dl_cmd": "llama-voice-cli --download reverb-pack",
        "tags": ["gguf", "tts", "text-to-speech", "voice-cloning", "masked-diffusion", "reverb-tts", "llama-voice.cpp"],
        "license_note": "Inference runtime in `llama-voice.cpp` is licensed `MITNC-1.0`; upstream `software-mansion/Reverb-TTS` weights are licensed **CC-BY-NC-4.0**.",
        "intro_md": (
            "**Original model:** [software-mansion/Reverb-TTS](https://huggingface.co/software-mansion/Reverb-TTS) (`CC-BY-NC-4.0`), a 24-layer Qwen3 masked-diffusion voice-cloning TTS generating 8 Higgs Audio V2 codebooks across EN/FR/DE/ES/IT/PL/PT.\n\n"
            "**What we built:** `Q8_0` (`311.2 MiB`), `Q5_0` (`227.9 MiB`), and `F16` (`569.1 MiB`) native C++20 / `ggml-vulkan` GGUFs with in-place KV cache + fused `ROPE+SET_ROWS` hitting **`12.0x` real-time on Vulkan**, `--lazy-reverb` `0 MiB` idle VRAM, and exact `0.00%` WER vs Python."
        ),
        "story": {
            "headline": "From Python Reverb-TTS Daemon to 12.0x RT Lazy-VRAM Vulkan Engine",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan)",
            "before_title": "software-mansion/Reverb-TTS",
            "before_sub": "24L Qwen3 masked-diffusion 8-codebook TTS",
            "before_runtime": "Python + PyTorch + ffmpeg + Higgs DAC",
            "before_metric_lbl": "LEGACY DAEMON FOOTPRINT",
            "before_metric_val": "~3.2 GiB stack RAM + slow Python FX",
            "before_pains": [
                "Separate Python service + ffmpeg post-FX lag",
                "Re-allocated KV cache every diffusion step",
                "Held 311 MiB VRAM idle 24/7 when unused",
            ],
            "built_title": "In-Place KV + Fused Vulkan TTS",
            "steps": [
                ("1. Q8_0 (311M) / Q5_0 (228M) / F16 GGUFs", "39/39 exact Qwen2 BPE token parity vs HF"),
                ("2. In-Place Prefix KV + Fused ROPE+SET_ROWS", "12.0x RT Vulkan (8-12 steps), 0.00% WER"),
                ("3. Shared 42.7 MiB HiggsDAC Vocoder", "Zero duplicate vocoder VRAM beside OmniVoice"),
                ("4. Lazy Eviction (--lazy-reverb)", "Saves 311 MiB idle VRAM on smart-home hubs"),
            ],
            "after_metric_lbl": "VERIFIED SER7 VULKAN SPEED",
            "after_metric_val": "12.0x RT Vulkan  (0.00% WER)",
            "after_metric_sub": "7.0x smaller active RAM vs legacy multi-daemon stack",
            "after_footprint": "311.2 MiB Q8_0  ·  0 MiB idle (--lazy-reverb)",
            "after_parity": "39/39 exact tokens | 3x lower number WER via C++ norm",
            "after_wins": [
                "Ultra-snappy smart-home voice-cloned responses",
                "Runs cleanly alongside OmniVoice on 1 vocoder",
            ],
            "ruled_out": [
                ("Using Reverb-TTS fast preset for cinema narration or social video reels:",
                 "Sounds flatter than OmniVoice/Breeze; keep Reverb as a 12x RT fast fallback."),
                ("Choosing Reverb-TTS over OmniVoice for multilingual cloning:",
                 "OmniVoice supports 600+ languages vs 7 and delivers richer timbre on the same HiggsDAC vocoder."),
            ],
            "receipt_ref": "Receipts: docs/receipts/2026-12-05-ab-benchmark-report.md  ·  tests/test_reverb_tts.cpp",
            "picker": [
                ("Pick Reverb-TTS:", "Fast 12x RT legacy fallback for existing .voice profiles."),
                ("Pick OmniVoice:", "600+ langs & noticeably richer vocal timbre (4.5x RT)."),
                ("Pick Breeze-TTS-2:", "Theatrical cinema narration & (laugh)/(sigh) acting."),
            ],
        },
        "file_notes": {
            "reverb-tts-q8_0.gguf": "**Recommended default** (`311.2 MiB`, `12.0x RT` Vulkan, `0 MiB` idle w/ `--lazy-reverb`, CC-BY-NC-4.0)",
            "reverb-tts-q5_0.gguf": "Compact `Q5_0` quantization (`227.9 MiB`)",
            "reverb-tts-f16.gguf": "Full FP16 reference weights (`569.1 MiB`)",
        },
        "quickstart_bash": """# 1. Download Reverb-TTS Q8_0 + shared 42.7 MiB HiggsDAC vocoder (zero Python)
llama-voice-cli --download reverb-pack --models-dir models

# 2. Synthesize fast cloned speech with a .voice profile
llama-voice-cli --reverb models/reverb-tts-q8_0.gguf --dac models/higgs-dac-decoder-f16.gguf \\
  --voice speaker.voice --text "Fast local masked-diffusion speech." --out out.wav""",
        "boundaries_md": (
            "- **Required companion vocoder:** needs `higgs-dac-decoder-f16.gguf` from [ArifiLabs/Higgs-Audio-V2-Codec-GGUF](https://huggingface.co/ArifiLabs/Higgs-Audio-V2-Codec-GGUF) (included in `--download reverb-pack`).\n"
            "- **Pick `Reverb-TTS-GGUF`** only when you specifically need a fast `12x RT` legacy fallback for existing `.voice` profiles.\n"
            "- **Pick `OmniVoice-GGUF`** for noticeably richer vocal timbre and 600+ languages on the same shared HiggsDAC vocoder."
        ),
        "upstream_md": "[software-mansion/Reverb-TTS](https://huggingface.co/software-mansion/Reverb-TTS) (Software Mansion)",
        "license_md": "CC-BY-NC-4.0 (upstream weights); `llama-voice.cpp` runtime MITNC-1.0",
        "runtime_ref": "tools/convert_reverb_gguf.py, src/models/reverb_tts.cpp",
    },
    {
        "repo_id": "ArifiLabs/Higgs-Audio-V2-Codec-GGUF",
        "logo_key": "bosonai",
        "orig_label": "bosonai/higgs-audio-v2-tokenizer",
        "lic_badge": "Boson-Comm",
        "lic_kind": "nc",
        "stages": [5],
        "role_eyebrow": "PIPELINE ROLE: STAGE 5 OF 6 (SHARED 24 KHZ DAC VOCODER + ENCODER)",
        "title": "Higgs Audio V2 Codec (GGUF)",
        "subtitle": "Required 42.7 MiB 24 kHz DAC vocoder (282x RT) + HuBERT .voice cloner",
        "pills": ["282.5x RT Vulkan", "42.7 MiB F16 DAC", "cos = 0.99986", "Boson Community"],
        "dl_cmd": "llama-voice-cli --download higgs-dac",
        "tags": ["gguf", "audio-codec", "vocoder", "dac", "higgs-audio", "omnivoice", "reverb-tts", "llama-voice.cpp"],
        "license_note": "Distributed under the **Boson Higgs Audio 2 Community License Agreement** (based on Meta Llama 3 Community License; full [`LICENSE`](./LICENSE) included in this repo). Built with Meta Llama 3.",
        "intro_md": (
            "**Original model:** [bosonai/higgs-audio-v2-tokenizer](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer) (Boson AI), an 8-codebook 24 kHz neural audio codec pairing a DAC acoustic encoder/decoder with a 16 kHz HuBERT semantic encoder.\n\n"
            "**What we built:** A stripped synthesis-only **`42.7 MiB` `F16` DAC decoder** (`282.5x` real-time on Vulkan, `cos = 0.99986` vs F32) shared by both `OmniVoice` and `Reverb-TTS`, plus the companion `higgs-codec-encoder-f16.gguf` for zero-Python `.voice` cloning."
        ),
        "story": {
            "headline": "From Full PyTorch Tokenizer to Stripped 42.7 MiB 282x RT Vulkan Vocoder",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan)",
            "before_title": "higgs-audio-v2-tokenizer",
            "before_sub": "Combined DAC + HuBERT semantic RVQ codec",
            "before_runtime": "Python + PyTorch + full encoder/decoder",
            "before_metric_lbl": "UNSTRIPPED SYNTHESIS COST",
            "before_metric_val": "~700+ MB loaded just to decode audio",
            "before_pains": [
                "Loads 317 MiB HuBERT encoder during TTS playback",
                "OmniVoice & Reverb-TTS duplicated vocoder RAM",
                "Creating .voice clones required Python scripts",
            ],
            "built_title": "Split Stripped Synthesis + Cloning",
            "steps": [
                ("1. Stripped 42.7 MiB F16 DAC Decoder", "Drops encoder weights for lean runtime playback"),
                ("2. Fused ggml-vulkan ConvTranspose1d", "282.5x RT Vulkan (12.8 s audio decoded in 45 ms)"),
                ("3. Standalone HuBERT + DAC Encoder GGUF", "Zero-Python CLI encoding of WAV -> .voice"),
                ("4. Shared Across OmniVoice & Reverb-TTS", "Load once in server, serve both TTS engines"),
            ],
            "after_metric_lbl": "VERIFIED SER7 VULKAN DECODE",
            "after_metric_val": "282.5x RT Vulkan  (15 ms for 4.2 s)",
            "after_metric_sub": "3.5x faster than PyTorch GPU baseline (80.9x RT)",
            "after_footprint": "42.7 MiB F16 DAC  ·  316.5 MiB optional encoder",
            "after_parity": "F16 vs F32 waveform cos = 0.999862",
            "after_wins": [
                "Unlocks out-of-the-box OmniVoice & Reverb-TTS",
                "Zero-Python .voice profile creation via CLI",
            ],
            "ruled_out": [
                ("Shipping the full encoder+decoder bundle together for runtime playback:",
                 "Splitting saved 316 MiB RAM on every server that uses pre-encoded .voice files."),
                ("Running F32 DAC (85.2 MiB) by default on consumer iGPUs:",
                 "F16 halves memory and matches F32 at cos = 0.999862 (F32 kept here for parity)."),
            ],
            "receipt_ref": "Receipts: docs/receipts/2026-12-05-ab-benchmark-report.md  ·  tests/test_higgs_dac.cpp",
            "picker": [
                ("Pick higgs-dac (F16):", "Required 42.7 MiB vocoder for OmniVoice & Reverb-TTS."),
                ("Pick higgs-encoder:", "Optional 317 MiB encoder to create new .voice clones."),
                ("Pick qwen3-tts-decoder:", "12 Hz BigVGAN vocoder for Qwen3-TTS & Breeze-TTS-2."),
            ],
        },
        "file_notes": {
            "higgs-dac-decoder-f16.gguf": "**Recommended default vocoder** (`42.7 MiB`, `282.5x RT` Vulkan, `cos=0.99986`, required by OmniVoice & Reverb-TTS)",
            "higgs-dac-decoder-f32.gguf": "Bit-exact FP32 reference vocoder (`85.2 MiB`)",
            "higgs-codec-encoder-f16.gguf": "DAC acoustic + 16 kHz HuBERT encoder (`316.5 MiB`) for zero-Python `.voice` cloning",
        },
        "quickstart_bash": """# 1. Download the shared 42.7 MiB HiggsDAC vocoder (or omnivoice-pack to get both)
llama-voice-cli --download higgs-dac --models-dir models

# 2. Optional: download the codec encoder to clone any clean 5-15 s speaker clip into .voice
llama-voice-cli --download higgs-encoder --models-dir models""",
        "boundaries_md": (
            "- **Pair with `OmniVoice-GGUF` or `Reverb-TTS-GGUF`:** both share this exact `42.7 MiB` vocoder with zero duplicate VRAM.\n"
            "- **Not used by `Qwen3-TTS` or `Breeze-TTS-2`:** those share `qwen3-tts-decoder-12hz-q8_0.gguf` (`165 MiB` BigVGAN) instead."
        ),
        "upstream_md": "[bosonai/higgs-audio-v2-tokenizer](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer) (Boson AI USA, Inc.)",
        "license_md": "Boson Higgs Audio 2 Community License (based on Meta Llama 3; [`LICENSE`](./LICENSE) included)",
        "runtime_ref": "tools/convert_reverb_gguf.py, tools/convert_higgs_encoder_gguf.py, src/models/higgs_dac.cpp",
    },
    # ==================== STAGE 6: 48 KHZ STUDIO RESTORATION ====================
    {
        "repo_id": "ArifiLabs/AP-BWE-GGUF",
        "logo_key": None,
        "emblem": ("AP", "#34d399"),
        "orig_label": "yxlu-0102/AP-BWE",
        "lic_badge": "MIT",
        "lic_kind": "open",
        "stages": [6],
        "role_eyebrow": "PIPELINE ROLE: STAGE 6 OF 6 (48 KHZ SPEECH BANDWIDTH EXTENSION)",
        "title": "AP-BWE 48 kHz (GGUF)",
        "subtitle": "Deterministic zero-hiss amplitude + phase 48 kHz restorer (26-34x RT, MIT)",
        "pills": ["26-34x RT Vulkan", "33.8 MiB Q8_0", "Mono + Stereo", "MIT License"],
        "dl_cmd": "llama-voice-cli --download ap-bwe-24k",
        "tags": ["gguf", "bandwidth-extension", "super-resolution", "ap-bwe", "48khz", "speech-enhancement", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [yxlu-0102/AP-BWE](https://github.com/yxlu-0102/AP-BWE) (`MIT`), a dual-path ConvNeXt v2 amplitude + phase bandwidth extender that cleanly restores narrowband 8/16/24 kHz speech to full `48 kHz` without diffusion hiss.\n\n"
            "**What we built:** All 3 rate-matched checkpoints (`8k->48k`, `16k->48k`, `24k->48k`) in `33.8 MiB` `Q8_0` GGUFs running in pure C++20 / `ggml-vulkan` at **`26x to 34x` real-time** (`corr = 0.9998`), supporting both mono TTS and independent-channel stereo audio."
        ),
        "story": {
            "headline": "From PyTorch Audio BWE Research to 34x RT Zero-Hiss 48 kHz Vulkan",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan)",
            "before_title": "yxlu-0102/AP-BWE (PyTorch)",
            "before_sub": "Amplitude + Phase ConvNeXt v2 speech BWE",
            "before_runtime": "Python + PyTorch + torchaudio STFT",
            "before_metric_lbl": "DIFFUSION BWE PAIN POINT",
            "before_metric_val": "Slow (~2x RT) + synthetic sizzle risk",
            "before_pains": [
                "24 kHz TTS lacks crisp 12-24 kHz studio air",
                "Generative restorers can hallucinate breath/hiss",
                "Wrong rate checkpoint causes harsh 8-12 kHz spike",
            ],
            "built_title": "Rate-Matched C++20 ConvNeXt v2",
            "steps": [
                ("1. Zero-PyTorch Converter (3 Rates)", "8k->48k, 16k->48k, and 24k->48k in 33.8 MiB Q8_0"),
                ("2. Native Amplitude + Wrapped Phase Graph", "Exact ISTFT reconstruction (corr = 0.9998)"),
                ("3. 26x-34x RT Vulkan + Stereo Support", "Restores 10 s stereo audio in ~0.6 s on iGPU"),
                ("4. Matched Checkpoint Selection", "Clean Nyquist handoff for 24 kHz TTS vs 16 kHz mics"),
            ],
            "after_metric_lbl": "VERIFIED SER7 VULKAN SPEED",
            "after_metric_val": "26x to 34x RT Vulkan  (33.8 MiB)",
            "after_metric_sub": "12x faster than generative Overtone · Zero diffusion hiss",
            "after_footprint": "33.8 MiB Q8_0  ·  0 MiB idle (lazy load)",
            "after_parity": "Q8_0 vs FP32 corr = 0.9998 | MIT License",
            "after_wins": [
                "Won #1 deterministic speech BWE over FlashSR",
                "Independent L/R stereo processing built in",
            ],
            "ruled_out": [
                ("Applying 16k->48k checkpoint to 24 kHz TTS spiked 8-12 kHz (-18.6 -> -0.5 dB):",
                 "Always match checkpoint to source rate (use ap-bwe-24k for 24 kHz TTS!)."),
                ("Evaluated FlashSR 48 kHz side-by-side against AP-BWE, Overtone & LavaSR v2:",
                 "FlashSR had a noticeably worse artifact floor and was dropped."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  tests/test_ap_bwe.cpp",
            "picker": [
                ("Pick AP-BWE-GGUF:", "Crisp, faithful, zero-hiss 48 kHz restoration at 30x RT (MIT)."),
                ("Pick Overtone-GGUF:", "Richer generative 0-24 kHz studio air on cinema TTS (2.7x RT)."),
                ("Pick LavaSR-v2-GGUF:", "Ultra-fast 311x RT / 15 MiB live smart-home 48 kHz polish."),
            ],
        },
        "file_notes": {
            "ap-bwe-24k-48k-q8_0.gguf": "**Recommended for 24 kHz TTS** (Kokoro, OmniVoice, Qwen3-TTS, Breeze-TTS-2, Reverb-TTS)",
            "ap-bwe-16k-48k-q8_0.gguf": "**Recommended for 16 kHz mics / STT / video calls**",
            "ap-bwe-8k-48k-q8_0.gguf": "**Recommended for 8 kHz phone / radio / VoIP recordings**",
        },
        "quickstart_bash": """# 1. Download the rate matching your source audio (24k for TTS, 16k for mics, 8k for phone)
llama-voice-cli --download ap-bwe-24k --models-dir models

# 2. Upsample 24 kHz speech to crisp 48 kHz WAV in pure C++20 (mono or stereo)
llama-voice-cli --ap-bwe models/ap-bwe-24k-48k-q8_0.gguf --in tts_24k.wav --out studio_48k.wav""",
        "boundaries_md": (
            "- **Always match the checkpoint to your source sample rate:** `ap-bwe-24k` for 24 kHz TTS, `ap-bwe-16k` for 16 kHz mics, `ap-bwe-8k` for 8 kHz telephony (using `16k` on 24 kHz audio spikes 8-12 kHz harshness).\n"
            "- **Pick `AP-BWE-GGUF`** for deterministic zero-hiss fidelity (`26-34x RT`, MIT); **pick `Overtone-GGUF`** when you want warmer generative studio sheen on cinema voices."
        ),
        "upstream_md": "[yxlu-0102/AP-BWE](https://github.com/yxlu-0102/AP-BWE) (Ye-Xin Lu et al.)",
        "license_md": "MIT",
        "runtime_ref": "tools/convert_ap_bwe_to_gguf.py, src/models/ap_bwe.cpp",
    },
    {
        "repo_id": "ArifiLabs/Overtone-GGUF",
        "logo_key": None,
        "emblem": ("OT", "#fb923c"),
        "orig_label": "mrfakename/overtone",
        "lic_badge": "Apache-2.0",
        "lic_kind": "open",
        "stages": [6],
        "role_eyebrow": "PIPELINE ROLE: STAGE 6 OF 6 (48 KHZ GENERATIVE STUDIO MASTERING)",
        "title": "Overtone 48 kHz (GGUF)",
        "subtitle": "Full 0 to 24 kHz generative studio air & audio mastering at 1.91-2.73x RT",
        "pills": ["2.73x RT Vulkan", "35.2 MiB Q8_0", "corr = 1.000000", "Apache-2.0"],
        "dl_cmd": "llama-voice-cli --download overtone-base",
        "tags": ["gguf", "audio-restoration", "super-resolution", "overtone", "48khz", "mastering", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [mrfakename/overtone](https://huggingface.co/mrfakename/overtone) (`Apache-2.0`), a generative 48 kHz studio audio restoration model that reconstructs full `0 to 24 kHz` stereo/mono harmonic air.\n\n"
            "**What we built:** `Base Q8_0` (`35.2 MiB`), `Base F16`, and `Small F16` native C++20 / `ggml-vulkan` GGUFs accelerated by **`-30.8%`** via 4 custom Vulkan kernel fusions (`1.91x to 2.73x RT` on SER7, `corr = 1.000000`) plus `--overtone-pause-gate` silence protection."
        ),
        "story": {
            "headline": "From PyTorch Generative Restorer to 2.73x RT Fused Vulkan Mastering",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan)",
            "before_title": "mrfakename/overtone (PyTorch)",
            "before_sub": "Generative 48 kHz stereo/mono studio restorer",
            "before_runtime": "Python + PyTorch + CUDA/CPU inference",
            "before_metric_lbl": "UNFUSED BASELINE COST",
            "before_metric_val": "~1.3x RT unfused + noise pump in silences",
            "before_pains": [
                "Slow on consumer iGPUs without Vulkan fusions",
                "Generative models can breathe noise into pauses",
                "Heavy Python + PyTorch setup for post-mastering",
            ],
            "built_title": "4-Fusion Vulkan + Pause-Gated Engine",
            "steps": [
                ("1. Compact 35.2 MiB Q8_0 + F16 Models", "Base Q8_0 hits corr = 1.000000 vs FP16"),
                ("2. 4 Custom Vulkan Kernel Fusions", "-30.8% latency: 1.91x to 2.73x RT on 780M iGPU"),
                ("3. --overtone-pause-gate Protection", "Keeps silent gaps studio-black with zero pump"),
                ("4. Native 24/32-bit WAV Cinema Export", "Pairs with Breeze-TTS-2 & OmniVoice reels"),
            ],
            "after_metric_lbl": "VERIFIED SER7 VULKAN SPEED",
            "after_metric_val": "1.91x to 2.73x RT  (-30.8% Fused)",
            "after_metric_sub": "35.2 MiB Q8_0 | 0 MiB idle (lazy load)",
            "after_footprint": "35.2 MiB Q8_0  ·  Mono + Stereo 48 kHz",
            "after_parity": "Q8_0 vs F16 corr = 1.000000 | Apache-2.0",
            "after_wins": [
                "Rebuilds full 0-24 kHz cinema air on TTS voices",
                "Ships in Tier 3 Studio & --download overtone-pack",
            ],
            "ruled_out": [
                ("Running Overtone unconditionally on live low-latency smart-home replies:",
                 "At 2.7x RT it adds ~0.4-1 s latency; use LavaSR v2 (311x RT) for live replies."),
                ("Running Overtone without pause gating on clips with quiet gaps:",
                 "Added --overtone-pause-gate so silent gaps never lift room hiss."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  tests/test_overtone.cpp",
            "picker": [
                ("Pick Overtone-GGUF:", "Cinema voiceovers, reels & audiobooks needing 0-24 kHz air."),
                ("Pick AP-BWE-GGUF:", "12x faster (30x RT) zero-hiss deterministic 48 kHz speech BWE."),
                ("Pick LavaSR-v2-GGUF:", "311x RT real-time 48 kHz polish for live voice assistants."),
            ],
        },
        "file_notes": {
            "overtone-base-q8_0.gguf": "**Recommended studio default** (`35.2 MiB`, `1.91-2.73x RT` Vulkan, `corr = 1.000000`, Apache-2.0)",
            "overtone-base-f16.gguf": "Full FP16 Base reference (`65.2 MiB`)",
            "overtone-small-f16.gguf": "Faster Small variant FP16 (`31.8 MiB`)",
        },
        "quickstart_bash": """# 1. Download Overtone Base Q8_0 + 48 kHz DPDFNet studio pack (zero Python)
llama-voice-cli --download overtone-pack --models-dir models

# 2. Master a 24 kHz TTS voiceover to 48 kHz 24-bit studio WAV
llama-voice-cli --overtone models/overtone-base-q8_0.gguf --overtone-pause-gate \\
  --in voice_24k.wav --out master_48k.wav --pcm24""",
        "boundaries_md": (
            "- **Pick `Overtone-GGUF`** for offline studio mastering, social reels, and audiobooks where warm `0 to 24 kHz` air matters most.\n"
            "- **Pick `AP-BWE-GGUF`** for `12x` faster deterministic zero-hiss restoration, or **`LavaSR-v2-GGUF`** (`311x RT`) for live voice-assistant streaming."
        ),
        "upstream_md": "[mrfakename/overtone](https://huggingface.co/mrfakename/overtone) (mrfakename)",
        "license_md": "Apache-2.0",
        "runtime_ref": "tools/convert_overtone_to_gguf.py, src/models/overtone.cpp",
    },
    {
        "repo_id": "ArifiLabs/LavaSR-v2-GGUF",
        "logo_key": None,
        "emblem": ("LS", "#38bdf8"),
        "orig_label": "YatharthS/LavaSR",
        "lic_badge": "Apache-2.0",
        "lic_kind": "open",
        "stages": [6],
        "role_eyebrow": "PIPELINE ROLE: STAGE 6 OF 6 (ULTRA-FAST 311x RT 48 KHZ RESTORER)",
        "title": "LavaSR v2 (GGUF)",
        "subtitle": "14.95 MiB real-time 48 kHz speech restorer at 311x RT Vulkan / 154x RT CPU",
        "pills": ["310.9x RT Vulkan", "153.8x RT CPU", "14.95 MiB Q8_0", "Apache-2.0"],
        "dl_cmd": "llama-voice-cli --download lavasr-v2",
        "tags": ["gguf", "super-resolution", "bandwidth-extension", "lavasr", "48khz", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [YatharthS/LavaSR](https://huggingface.co/YatharthS/LavaSR) (`Apache-2.0`), an ultra-compact 14.07M neural 48 kHz speech bandwidth restorer.\n\n"
            "**What we built:** `Q8_0` (`14.95 MiB`) and `F16` (`27.13 MiB`, `corr = 0.99985`) native C++20 / `ggml` GGUFs hitting **`310.9x` real-time on Vulkan** and **`153.8x` real-time on pure CPU** (`0 MiB` VRAM), with our `8.5 kHz` `--tts-restore-cutoff-hz` preserving cloned speaker timbre."
        ),
        "story": {
            "headline": "From PyTorch Audio Upsampler to 311x RT Instant 48 kHz Live Polish",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan + AVX-512)",
            "before_title": "YatharthS/LavaSR v2 (PyTorch)",
            "before_sub": "14.07M ultra-fast 48 kHz Vocos restorer",
            "before_runtime": "Python + PyTorch + librosa/torchaudio",
            "before_metric_lbl": "RAW 4 KHZ CROSSOVER FLAW",
            "before_metric_val": "Erased 4-12 kHz timbre on 24 kHz TTS",
            "before_pains": [
                "Default 4 kHz phone crossover hurt cloned voices",
                "Separate Python step adds latency to live TTS",
                "Scratch-shrink UAF risk if unbound on GPU",
            ],
            "built_title": "Instant 15 MiB ggml-vulkan / CPU",
            "steps": [
                ("1. Tiny 14.95 MiB Q8_0 + 27 MiB F16", "Q8_0 corr = 0.9978 | F16 corr = 0.99985"),
                ("2. 310.9x RT Vulkan / 153.8x RT CPU", "Restores 3 s of 48 kHz speech in ~9.6 ms"),
                ("3. 8.5 kHz Studio Crossover for 24 kHz TTS", "Keeps 0-8.5 kHz actor voice untouched (cos 0.83)"),
                ("4. Verified GPU Scratch-Rebind Safety", "Zero crashes across idle sleep & scratch shrink"),
            ],
            "after_metric_lbl": "VERIFIED SER7 SPEED",
            "after_metric_val": "310.9x RT Vulkan  ·  153.8x RT CPU",
            "after_metric_sub": "Adds < 10 ms to a 3 s live voice-assistant reply",
            "after_footprint": "14.95 MiB Q8_0  ·  0 MiB VRAM on CPU",
            "after_parity": "F16 corr = 0.99985 | Q8_0 corr = 0.9978",
            "after_wins": [
                "Instant live 48 kHz polish in Tier 2 All-Rounder",
                "Pairs right after DPDFNet-8 on noisy mics",
            ],
            "ruled_out": [
                ("Stacking LavaSR v2 by default on Breeze-TTS-2 BigVGAN output:",
                 "Made theatrical Breeze voices sound over-processed; gated to opt-in for Breeze."),
                ("Using 4 kHz phone crossover on 24 kHz cloned TTS voices:",
                 "Dropped OmniVoice WeSpeaker cosine to 0.626; 8.5 kHz crossover restored 0.827."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  tests/test_speech_restorer.cpp",
            "picker": [
                ("Pick LavaSR-v2-GGUF:", "Real-time live TTS & smart-home 48 kHz polish (< 10 ms)."),
                ("Pick AP-BWE-GGUF:", "Higher-fidelity deterministic zero-hiss restoration (30x RT)."),
                ("Pick Overtone-GGUF:", "Full generative 0-24 kHz studio air for cinema reels."),
            ],
        },
        "file_notes": {
            "lavasr-v2-q8_0.gguf": "**Recommended live default** (`14.95 MiB`, `310.9x RT` Vulkan / `153.8x RT` CPU, `0 MiB` VRAM)",
            "lavasr-v2-f16.gguf": "Near-lossless FP16 reference (`27.13 MiB`, `corr = 0.99985`)",
        },
        "quickstart_bash": """# 1. Download verified LavaSR v2 Q8_0 GGUF (zero Python)
llama-voice-cli --download lavasr-v2 --models-dir models

# 2. Polish 24 kHz speech to 48 kHz in ~10 ms (preserving 0-8.5 kHz speaker timbre)
llama-voice-cli --restore models/lavasr-v2-q8_0.gguf --tts-restore-cutoff-hz 8500 --in tts_24k.wav --out out_48k.wav""",
        "boundaries_md": (
            "- **Pick `LavaSR-v2-GGUF`** for live low-latency smart-home / voice-chat 48 kHz polish (`14.95 MiB`, `< 10 ms`, `311x RT`).\n"
            "- **Pick `AP-BWE-GGUF`** or **`Overtone-GGUF`** for offline studio mastering where maximum fidelity beats sub-10 ms speed."
        ),
        "upstream_md": "[YatharthS/LavaSR](https://huggingface.co/YatharthS/LavaSR) (Yatharth Sharma)",
        "license_md": "Apache-2.0",
        "runtime_ref": "tools/convert_lavasr_to_gguf.py, src/models/speech_restorer.cpp",
    },
    # ==================== MULTI-STAGE: FULL-DUPLEX OMNI ====================
    {
        "repo_id": "ArifiLabs/EdgeIn-Omni-2B-GGUF",
        "logo_key": "EdgeInstant",
        "orig_label": "EdgeInstant/EdgeIn-Omni-2B",
        "lic_badge": "CC-BY-NC-SA",
        "lic_kind": "nc",
        "stages": [2, 3, 5],
        "role_eyebrow": "PIPELINE ROLE: MULTI-STAGE (2. TURN + 3. STT + 5. TTS ALL-IN-ONE DUPLEX)",
        "title": "EdgeIn-Omni-2B (GGUF)",
        "subtitle": "End-to-end 4-file full-duplex voice model: 70.9 ms TTFA, 3.95x RT in 1.63 GiB",
        "pills": ["70.9 ms TTFA", "3.95x RT Vulkan", "1.63 GiB 4-Pack", "CC-BY-NC-SA"],
        "dl_cmd": "llama-voice-cli --download edgein-pack",
        "tags": ["gguf", "full-duplex", "speech-to-speech", "omni", "edgein-omni", "llama-voice.cpp"],
        "license_note": "Inference runtime in `llama-voice.cpp` is licensed `MITNC-1.0`; upstream `EdgeInstant/EdgeIn-Omni-2B` weights are licensed **CC-BY-NC-SA-4.0**.",
        "intro_md": (
            "**Original model:** [EdgeInstant/EdgeIn-Omni-2B](https://huggingface.co/EdgeInstant/EdgeIn-Omni-2B) (`CC-BY-NC-SA-4.0`), a 2B full-duplex speech-to-speech model combining an Audio Encoder, Qwen-based Thinker, 160 ms neural `StateHead`/`DecisionHead` duplex controller, Talker, and 12.5 Hz codec decoder.\n\n"
            "**What we built:** A complete 4-GGUF pure C++20 / `ggml-vulkan` bundle (`1.63 GiB` total) hitting **`70.9 ms` TTFA** and **`3.95x` real-time**, wired into `/v1/realtime/edgein` Duplex Talk with open-air echo guard, hybrid cloned-voice proxy, and local agent tool routing."
        ),
        "story": {
            "headline": "From PyTorch Omni Research to 70.9 ms TTFA Full-Duplex C++20 Calls",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan)",
            "before_title": "EdgeInstant/EdgeIn-Omni-2B",
            "before_sub": "2B full-duplex listen + think + speak omni",
            "before_runtime": "Python + PyTorch + ~5 GB BF16 weights",
            "before_metric_lbl": "RAW OMNI LIMITATIONS",
            "before_metric_val": "~5 GB VRAM · Fixed built-in voice · No tools",
            "before_pains": [
                "Bilingual Talker read English digits in Mandarin",
                "Open-air room speakers caused barge-in loops",
                "Fixed built-in voice & no smart-home/web tools",
            ],
            "built_title": "4-GGUF Hybrid Duplex Talk Engine",
            "steps": [
                ("1. 4 Modular GGUFs (1.63 GiB Total)", "Thinker Q4_K + Audio/Duplex Q5_0 + Decoder Q8_0"),
                ("2. Stateful 12.5 Hz CodecStream (70.9 ms)", "3.95x RT Vulkan streaming speech output"),
                ("3. English Digit Norm + Open-Air Echo Guard", "CPU DPDFNet-8 + WeSpeaker owner barge-in"),
                ("4. Hybrid Custom Voices + --agent-sock", "Routes complex queries to 35B LLM + web/HA tools"),
            ],
            "after_metric_lbl": "VERIFIED SER7 DUPLEX SPEED",
            "after_metric_val": "70.9 ms TTFA  ·  3.95x RT Vulkan",
            "after_metric_sub": "160 ms neural turn tick | GPU yields during 35B think",
            "after_footprint": "1.63 GiB Total (4 GGUFs)  ·  Zero Python",
            "after_parity": "Full Duplex Talk Web UI (/tab=duplex) built in",
            "after_wins": [
                "Talk naturally, interrupt mid-sentence, backchannel",
                "Hybrid mode lets you swap in any cloned voice",
            ],
            "ruled_out": [
                ("Routing live Duplex voices through offline 3B Breeze-TTS-2 caused 21-29 s hangs:",
                 "Fixed: live hybrid Duplex routes strictly to hot OmniVoice / fast voices (~0.5-1.2 s)."),
                ("Running 6 Hz GPU StateHead ticks during external 35B LLM think thrashed Vulkan:",
                 "Yielded Vulkan0 while waiting on external agent; restored full 35B tok/s."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  tests/test_edgein_omni.cpp",
            "picker": [
                ("Pick EdgeIn-Omni-2B:", "Live interruptible full-duplex voice calls (70.9 ms TTFA)."),
                ("Pick SAVA + Cohere + TTS:", "Modular pipeline with any custom LLM, cloning & smart home."),
                ("Pick Srota-Turn:", "Legacy stereo turn-taking on top of any external LLM."),
            ],
        },
        "file_notes": {
            "edgein-omni-2b-thinker-q4_k.gguf": "**Part 1/4** `Q4_K` multimodal Thinker LLM (`1.00 GiB`)",
            "edgein-omni-2b-audio-q5_0.gguf": "**Part 2/4** `Q5_0` streaming audio encoder (`261.3 MiB`)",
            "edgein-omni-2b-duplex-q5_0.gguf": "**Part 3/4** `Q5_0` Talker + 160 ms `StateHead`/`DecisionHead` (`191.1 MiB`)",
            "edgein-omni-2b-decoder-12hz-q8_0.gguf": "**Part 4/4** `Q8_0` stateful 12.5 Hz -> 24 kHz `CodecStream` decoder (`191.0 MiB`)",
        },
        "quickstart_bash": """# 1. Download all 4 verified EdgeIn-Omni-2B GGUFs in one command (zero Python)
llama-voice-cli --download edgein-pack --models-dir models/EdgeIn-Omni-2B

# 2. Launch the interactive Duplex Talk Web UI (open http://127.0.0.1:10208/?tab=duplex)
llama-voice-server --edgein-dir models/EdgeIn-Omni-2B --http-port 10208""",
        "boundaries_md": (
            "- **Pick `EdgeIn-Omni-2B-GGUF`** for ultra-snappy (`70.9 ms` TTFA) natural full-duplex calls with mid-sentence barge-in and backchannel awareness.\n"
            "- **For complex reasoning or tool calls:** wire `--agent-sock` / `--llm-url` in hybrid `Auto` mode, or use our modular pipeline (`SAVA` + `Cohere Nano` + `OmniVoice` / `Breeze-TTS-2`)."
        ),
        "upstream_md": "[EdgeInstant/EdgeIn-Omni-2B](https://huggingface.co/EdgeInstant/EdgeIn-Omni-2B) (EdgeInstant)",
        "license_md": "CC-BY-NC-SA-4.0 (upstream weights); `llama-voice.cpp` runtime MITNC-1.0",
        "runtime_ref": "tools/convert_edgein_omni_to_gguf.py, src/models/edgein_omni.cpp",
    },
    # ==================== ALL 6 STAGES: OFFICIAL TURNKEY BUNDLE HUB ====================
    {
        "repo_id": "ArifiLabs/llama-voice-gguf",
        "logo_key": "ArifiLabs",
        "orig_tag": "OFFICIAL",
        "orig_label": "ArifiLabs/llama-voice.cpp",
        "lic_badge": "MIT/Apache",
        "lic_kind": "open",
        "stages": [1, 2, 3, 4, 5, 6],
        "role_eyebrow": "ALL 6 PIPELINE STAGES: OFFICIAL TURNKEY GGUF PACK & MODEL DIRECTORY",
        "title": "llama-voice.cpp GGUF Hub",
        "subtitle": "1-command SHA-256-verified turnkey voice packs + complete 25-repo catalog",
        "pills": ["25 Voice Engines", "Zero Python", "3 Hardware Tiers", "MIT / Apache-2.0"],
        "dl_cmd": "llama-voice-cli --download balanced",
        "tags": ["gguf", "voice-ai", "tts", "stt", "vad", "diarization", "wyoming", "llama-voice.cpp"],
        "intro_md": (
            "**What this repo is:** The official 1-command turnkey download bundle backing `llama-voice-cli --download lite` / `balanced` / `studio` for **[ArifiLabs/llama-voice.cpp](https://github.com/ArifiLabs/llama-voice.cpp)**, plus the master index to all **25 standalone GGUF voice repos** organized by pipeline stage.\n\n"
            "**Don't download all 25 models!** Pick one starter pack below (`lite` 485 MiB CPU-only, `balanced` 834 MiB smart home & cloning, or `studio` 986 MiB 8-speaker meetings & 48 kHz), and let `llama-voice-cli --download <pack>` pull only the exact SHA-256-verified GGUFs you need with **zero Python**."
        ),
        "story": {
            "headline": "Replacing 4 to 6 Python Voice Daemons With One 3.5 MB C++20 Binary",
            "hw_tag": "Verified on Ryzen 7 7840HS + Radeon 780M Vulkan",
            "before_title": "Legacy Multi-Daemon Voice Stack",
            "before_sub": "Separate STT + TTS + Wake + VAD + Denoise",
            "before_runtime": "Python + PyTorch + ONNX + Node.js + ffmpeg",
            "before_metric_lbl": "TYPICAL LOCAL STACK RAM",
            "before_metric_val": "3.2 to 8.0+ GiB RAM/VRAM across 5 procs",
            "before_pains": [
                "4 to 6 fragile Python venvs & Docker containers",
                "Duplicate GPU contexts & IPC serialization lag",
                "Broken dependencies after every OS update",
            ],
            "built_title": "Unified Native C++20 / ggml Engine",
            "steps": [
                ("1. 25 Neural Engines + 5 Zero-VRAM DSPs", "Full 6-stage pipeline inside one 3.5 MB binary"),
                ("2. 4 Turnkey Presets (lite / balanced / studio / duplex)", "Starts at ~0.5 GiB CPU RAM, scales cleanly to GPU"),
                ("3. Pure C++20 SHA-256 HF Auto-Downloader", "Zero Python, verified checksums, lazy 0 idle VRAM"),
                ("4. OpenAI + Wyoming + WebRTC + MCP APIs", "Drop-in for smart home, Open-WebUI & agents"),
            ],
            "after_metric_lbl": "MEASURED VOICE-LAYER FOOTPRINT",
            "after_metric_val": "~0.5 GiB (lite)  ·  0.6 to 1.5 GiB (balanced)",
            "after_metric_sub": "Idle sleep releases GPU weights (0 MiB GPU idle)",
            "after_footprint": "1 Binary (~3.5 MB) · 26 Verified HF Repos",
            "after_parity": "Vulkan + CUDA + Metal + AVX-512 / AVX2 / NEON",
            "after_wins": [
                "One command downloads & verifies your whole preset",
                "Every standalone repo links upstream Model Tree",
            ],
            "ruled_out": [
                ("Loading all 25 engines at once into VRAM:",
                 "Unnecessary bloat. Heavy studio/fallback models lazy-load (0 MiB idle VRAM)."),
                ("Hiding GPU weights behind CPU-only VmRSS memory claims:",
                 "We always report TRUE Total Memory = Host CPU RSS + GPU VRAM + GPU GTT."),
            ],
            "receipt_ref": "Full benchmarks & receipts: github.com/ArifiLabs/llama-voice.cpp",
            "picker": [
                ("Pick lite (485 MiB):", "CPU-only laptops, voice typing & 0 MiB GPU."),
                ("Pick balanced (834 MiB):", "Smart home, 600+ lang cloning & Bluetooth AEC."),
                ("Pick studio (986 MiB):", "8-speaker meetings, VoxLock & 48 kHz restore."),
            ],
        },
        "extra_md": """## Which Model Should I Pick?

| Job | Recommended Stack | Why |
| :--- | :--- | :--- |
| **Videos, podcasts & English acting** | **`Breeze-TTS-2`** + **`Overtone Base 48 kHz`** | Most natural human phrasing, inline `(laugh)`/`(sigh)`, and `12 to 24 kHz` studio air |
| **Voice cloning, French, Bosnian & 600+ languages** | **`OmniVoice Q5_0`** + **`Overtone Base 48 kHz`** | Compact `414 MiB` (`~4x RT`), clones any speaker from 5 s or generates regional accents |
| **Live smart home & daily voice typing** | **`DPDFNet-8`** (`0 GPU`) + **`Cohere 2.0 Nano`** + **`LavaSR v2` / `AP-BWE`** | Sub-200 ms live replies without fighting a local text LLM (`Whisper Turbo` for 99-lang fallback) |
| **CPU-only laptops & instant alerts** | **`Kokoro-82M`** (`22.8x RT`) or **`Kale Nano`** (`22.6 MiB`, `91x CPU`) | Zero GPU required, instant turnaround for spoken math/code and 8 GB machines |

## Complete 25-Model Catalog by Pipeline Stage

Browse the full **[ArifiLabs Local Voice AI (GGUF) Collection](https://huggingface.co/collections/ArifiLabs/local-voice-ai-gguf-6b1a2267c1ca6f3c94fb4723)** or jump straight to the stage you need:

| Stage | Model Repo | Role | License |
| :---: | :--- | :--- | :--- |
| **1. Clean** | [ArifiLabs/DPDFNet-GGUF](https://huggingface.co/ArifiLabs/DPDFNet-GGUF) | 5 causal 16/48 kHz denoisers + Natural Mode v3 (`0` VRAM) | Apache-2.0 |
| **1. Clean** | [ArifiLabs/VoxLock-GGUF](https://huggingface.co/ArifiLabs/VoxLock-GGUF) | 24 ms target-speaker extraction in overlap (`0` VRAM) | Apache-2.0 |
| **2. Turn** | [ArifiLabs/SAVA-GGUF](https://huggingface.co/ArifiLabs/SAVA-GGUF) | Unified 25.5M VAD + 4-horizon EOT (`29.3x RT` 1-core CPU) | Apache-2.0 |
| **2. Turn** | [ArifiLabs/Silero-VAD-v5-GGUF](https://huggingface.co/ArifiLabs/Silero-VAD-v5-GGUF) | Ultra-tiny `1.18 MiB` voice activity gate (`1,819x RT`) | MIT |
| **2. Turn** | [ArifiLabs/Srota-Turn-GGUF](https://huggingface.co/ArifiLabs/Srota-Turn-GGUF) | Stereo full-duplex user + AI turn-taking (`8.35 ms`) | Apache-2.0 |
| **2. Turn** | [ArifiLabs/openWakeWord-GGUF](https://huggingface.co/ArifiLabs/openWakeWord-GGUF) | `4.71 MiB` 5-wake 24/7 hands-free trigger (`~3%` CPU) | Apache-2.0 |
| **2. Turn** | [ArifiLabs/Sidechat-GGUF](https://huggingface.co/ArifiLabs/Sidechat-GGUF) | `37.3 MiB` ambient room/TV chatter classifier (`0` VRAM) | BSD-2-Clause |
| **3. STT** | [ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF](https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF) | Daily default 14-lang STT (`177x RT` Vulkan / `79x RT` CPU) | Apache-2.0 |
| **3. STT** | [ArifiLabs/Cohere-Transcribe-2.0-GGUF](https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-GGUF) | Flagship 2B max-accuracy 14-lang dictation STT (`57.7x RT`) | Apache-2.0 |
| **3. STT** | [ArifiLabs/Whisper-Large-v3-Turbo-GGUF](https://huggingface.co/ArifiLabs/Whisper-Large-v3-Turbo-GGUF) | `582 MiB` lazy 99-language fallback (`0` idle VRAM) | MIT |
| **3. STT** | [ArifiLabs/Whisper-Tiny-GGUF](https://huggingface.co/ArifiLabs/Whisper-Tiny-GGUF) | `36.9 MiB` 99-lang starter STT for 2-4 GB edge devices | MIT |
| **3. STT** | [ArifiLabs/Moonshine-Streaming-Medium-GGUF](https://huggingface.co/ArifiLabs/Moonshine-Streaming-Medium-GGUF) | `200-282 MiB` English streaming Conformer (`36x RT` Vulkan) | MIT |
| **4. ID** | [ArifiLabs/WeSpeaker-ResNet34-LM-GGUF](https://huggingface.co/ArifiLabs/WeSpeaker-ResNet34-LM-GGUF) | `#1` speaker VoicePrint (`0.00%` EER, `12.7 MiB`, `0` VRAM) | Apache-2.0 |
| **4. ID** | [ArifiLabs/Nemotron-3-Diarization-GGUF](https://huggingface.co/ArifiLabs/Nemotron-3-Diarization-GGUF) | 8-speaker overlap diarizer (`360.7x RT` Vulkan / `140x` CPU) | OpenMDW-1.1 |
| **5. TTS** | [ArifiLabs/OmniVoice-GGUF](https://huggingface.co/ArifiLabs/OmniVoice-GGUF) | 600+ langs, zero-shot cloning & Voice Design (`4.52x RT`) | Apache-2.0 |
| **5. TTS** | [ArifiLabs/Qwen3-TTS-12Hz-GGUF](https://huggingface.co/ArifiLabs/Qwen3-TTS-12Hz-GGUF) | Streaming 12 Hz TTS with `--instruct` (`512 ms` TTFA) | Apache-2.0 |
| **5. TTS** | [ArifiLabs/Breeze-TTS-2-GGUF](https://huggingface.co/ArifiLabs/Breeze-TTS-2-GGUF) | Theatrical Dual-CFG actor TTS + `(laugh)`/`(sigh)` | Breeze-NC* |
| **5. TTS** | [ArifiLabs/Kokoro-82M-GGUF](https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF) | `162 MiB` 54-voice 9-lang all-in-one TTS (`22.8x RT`) | Apache-2.0 |
| **5. TTS** | [ArifiLabs/Kale-TTS-1-Nano-GGUF](https://huggingface.co/ArifiLabs/Kale-TTS-1-Nano-GGUF) | `22.6 MiB` pure-CPU edge English TTS (`118.5x RT`, `0` VRAM) | Apache-2.0 |
| **5. TTS** | [ArifiLabs/Reverb-TTS-GGUF](https://huggingface.co/ArifiLabs/Reverb-TTS-GGUF) | Fast `12x RT` masked-diffusion multilingual voice cloning | CC-BY-NC-4.0 |
| **5. Codec** | [ArifiLabs/Higgs-Audio-V2-Codec-GGUF](https://huggingface.co/ArifiLabs/Higgs-Audio-V2-Codec-GGUF) | Required `42.7 MiB` 24 kHz DAC vocoder + HuBERT cloner | Boson-Comm |
| **6. 48k** | [ArifiLabs/AP-BWE-GGUF](https://huggingface.co/ArifiLabs/AP-BWE-GGUF) | Zero-hiss deterministic 8k/16k/24k -> 48 kHz BWE (`30x RT`) | MIT |
| **6. 48k** | [ArifiLabs/Overtone-GGUF](https://huggingface.co/ArifiLabs/Overtone-GGUF) | Studio `0-24 kHz` mastering for TTS, videos & muffled clips (`2.73x RT`) | Apache-2.0 |
| **6. 48k** | [ArifiLabs/LavaSR-v2-GGUF](https://huggingface.co/ArifiLabs/LavaSR-v2-GGUF) | `14.95 MiB` real-time 48 kHz live polish (`311x RT` Vulkan) | Apache-2.0 |
| **Omni** | [ArifiLabs/EdgeIn-Omni-2B-GGUF](https://huggingface.co/ArifiLabs/EdgeIn-Omni-2B-GGUF) | All-in-one 2B full-duplex voice model (`70.9 ms` TTFA) | CC-BY-NC-SA |
| **Space** | [ArifiLabs/llama-voice-showcase](https://huggingface.co/spaces/ArifiLabs/llama-voice-showcase) | Interactive 4-Room Showcase & Live Audio Comparator | MITNC-1.0 |""",
        "file_notes": {
            "cohere-transcribe-2.0-nano-q4_k.gguf": "Tier 1 CPU default STT (`273 MiB`, `78.7x RT` batch CPU)",
            "cohere-transcribe-2.0-nano-q5_0.gguf": "Tier 2 iGPU default STT (`315 MiB`, `177.4x RT` batch Vulkan)",
            "cohere-transcribe-2.0-q5_0.gguf": "Flagship 2B dictation STT (`57.7x RT` Vulkan)",
            "dpdfnet-baseline-q8_0.gguf": "Ultra-light 16 kHz CPU denoiser",
            "dpdfnet2-q8_0.gguf": "Compact 16 kHz CPU denoiser (`starter-pack`)",
            "dpdfnet8-q8_0.gguf": "Default 16 kHz ASR denoiser (`tier1-cpu` / `tier2-allrounder`)",
            "dpdfnet2-48khz-hr-q8_0.gguf": "Compact 48 kHz studio denoiser",
            "dpdfnet8-48khz-hr-q8_0.gguf": "Default 48 kHz studio denoiser (`dictation-pack` / `overtone-pack`)",
            "kokoro-82m-f16.gguf": "54-voice 9-lang all-in-one TTS (`tier1-cpu` / `tier2-allrounder`)",
            "openwakeword.gguf": "24/7 5-wake hands-free bundle (`4.71 MiB`, `0` VRAM)",
            "silero-vad-v5.gguf": "Ultra-tiny `1.18 MiB` VAD (`1,819x RT` CPU)",
            "wespeaker-resnet34-f16.gguf": "`#1` VoicePrint Speaker-ID (`12.7 MiB`, `0.00%` EER)",
            "whisper-tiny-q5_0.gguf": "`36.9 MiB` 99-lang starter STT (`starter-pack`)",
            "whisper-tiny-q8_0.gguf": "Whisper Tiny `Q8_0` (`42.8 MiB`)",
            "whisper-tiny-f16.gguf": "Whisper Tiny `F16` reference (`75.4 MiB`)",
        },
        "quickstart_bash": """# 1. Pull your starter pack directly from Hugging Face (SHA-256 verified, zero Python)
llama-voice-cli --download balanced --models-dir models
#    (CPU-only laptop? --download lite | 8-speaker studio? --download studio | Full-duplex? --download duplex-edgein)

# 2. Launch the unified OpenAI + Wyoming + Web Console server (unloads GPU weights when idle)
llama-voice-server --profile balanced --models-dir models --idle-sleep-s 300""",
        "boundaries_md": (
            "- **Want one turnkey command?** Use `--download lite` (485 MiB, CPU-only), `--download balanced` (834 MiB, smart home & cloning), `--download studio` (986 MiB, 8-speaker meetings & 48 kHz), or `--download duplex-edgein` (1.65 GiB live interruptible calls).\n"
            "- **Want deep benchmarks, before/after audio clips, and model cards?** Open any standalone repo from the 25-model stage table above or compare all engines live at [arifilabs.com/llama-voice-cpp/benchmarks.html](https://arifilabs.com/llama-voice-cpp/benchmarks.html)."
        ),
        "upstream_md": "[ArifiLabs/llama-voice.cpp](https://github.com/ArifiLabs/llama-voice.cpp) (all original model creators credited in each standalone repo)",
        "license_md": "MIT / Apache-2.0 (bundle files; standalone model repos carry their upstream license; `llama-voice.cpp` runtime MITNC-1.0)",
        "runtime_ref": "include/llama_voice/model_hub.hpp, src/cli/main.cpp",
    },
]
