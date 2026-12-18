"""Verified v2.2 Hugging Face specs (Part 1: Stages 1-4 = Audio Clean, VAD & Turn, STT, Speaker ID, 14 repos)."""

SPECS_PART1 = [
    # ==================== STAGE 1: AUDIO CLEAN ====================
    {
        "repo_id": "ArifiLabs/DPDFNet-GGUF",
        "logo_key": "Ceva-IP",
        "orig_label": "Ceva-IP/DPDFNet",
        "lic_badge": "Apache-2.0",
        "lic_kind": "open",
        "stages": [1],
        "role_eyebrow": "PIPELINE ROLE: STAGE 1 OF 6 (REAL-TIME SPEECH DENOISING)",
        "title": "Ceva-IP DPDFNet (GGUF)",
        "subtitle": "5 causal 16/48 kHz speech denoisers + Natural Mode v3 at 0 MiB VRAM",
        "pills": ["75-83x RT CPU", "5 Q8_0 Models", "0 MiB VRAM", "DNSMOS 3.28/3.41"],
        "dl_cmd": "llama-voice-cli --download dpdfnet8",
        "tags": ["gguf", "speech-enhancement", "denoiser", "dpdfnet", "ceva", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [Ceva-IP/DPDFNet](https://huggingface.co/Ceva-IP/DPDFNet) (`Apache-2.0`), an ultra-compact causal ERB + deep-filtering speech denoiser shipped as ONNX weights requiring Python and ONNX Runtime.\n\n"
            "**What we built:** All 5 `Q8_0` 16 kHz and 48 kHz checkpoints compiled into one pure C++20 AVX-512 VNNI / AVX2 / NEON engine inside `llama-voice.cpp`, plus causal 10 ms per-frame adaptive STFT attenuation (`0 / 3.5 / 6.0 dB` for ASR) and our physics-based **Natural Mode v3** post-filter."
        ),
        "story": {
            "headline": "From ONNX Sidecar to 83x RT Adaptive Zero-VRAM Denoiser",
            "hw_tag": "Verified on Beelink SER7 (Ryzen 7 7840HS · 0 MiB VRAM)",
            "before_title": "Ceva-IP/DPDFNet (ONNX)",
            "before_sub": "5 causal ERB + deep-filtering checkpoints",
            "before_runtime": "Python + ONNX Runtime + scipy/soundfile",
            "before_metric_lbl": "LEGACY HARD-WET ASR RISK",
            "before_metric_val": "60.8% far-field WER (wet mask)",
            "before_pains": [
                "Separate ONNX daemon eating ~350+ MB RAM",
                "100% hard-wet masking erases soft /f/ /t/ /s/",
                "Clean rooms get metallic artifacts or hum",
            ],
            "built_title": "Adaptive C++20 STFT Engine",
            "steps": [
                ("1. Native Q8_0 GGUF Bundle (5 Models)", "Baseline, DPDFNet-2 & -8 in 16 kHz + 48 kHz HR"),
                ("2. AVX-512 VNNI / AVX2 / NEON Kernels", "75-83x RT pure CPU, ~150-360 KB stream state"),
                ("3. Per-Frame 10 ms Adaptive ASR Floor", "0 dB clean, 3.5 dB far-field, 6.0 dB harsh noise"),
                ("4. Natural Mode v3 Studio Post-Filter", "Gauss-Markov transparency + 2D anti-metallic damp"),
            ],
            "after_metric_lbl": "CPU SPEED & WER RECOVERY",
            "after_metric_val": "83.1x RT CPU  ·  60.8% -> 25.5% WER",
            "after_metric_sub": "Far-field WER -35.3% | 0 dB fan 59.1% -> 22.6%",
            "after_footprint": "1.6 to 3.4 MiB RAM  ·  0 MiB GPU VRAM",
            "after_parity": "Stream vs batch r = 0.999990 | DNSMOS 3.28 / 3.41",
            "after_wins": [
                "Mid-sentence noise WER drops 18.9% -> 11.7%",
                "48 kHz studio cleans +5 dB fan without dulling",
            ],
            "ruled_out": [
                ("STFT attenuation > 6 dB on ASR degraded WER monotonically:",
                 "21.5% (6 dB) -> 24.7% (9 dB) -> 30.1% (12 dB) -> 59.1% (wet). Capped at 6 dB."),
                ("Always-on WPE dereverb before DPDFNet amplified broadband fan noise:",
                 "Harsh fan WER jumped 22.6% -> 52.7%. WPE stays opt-in for echo-only rooms."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  tests/test_dpdfnet.cpp",
            "picker": [
                ("Pick DPDFNet-GGUF:", "Stationary noise, fans, HVAC, shower, and clean 48 kHz mics."),
                ("Pick VoxLock-GGUF:", "Competing human speakers, TV dialogue, or crowd overlap."),
                ("Pick AP-BWE / Overtone:", "Restoring 48 kHz studio air AFTER denoising."),
            ],
        },
        "file_notes": {
            "dpdfnet-baseline-q8_0.gguf": "Ultra-light 16 kHz denoiser for low-power edge CPUs",
            "dpdfnet2-q8_0.gguf": "Compact 16 kHz real-time denoiser (0 MiB VRAM)",
            "dpdfnet8-q8_0.gguf": "**Recommended default** 16 kHz ASR & live voice denoiser (83x RT CPU)",
            "dpdfnet2-48khz-hr-q8_0.gguf": "Compact 48 kHz full-band studio denoiser",
            "dpdfnet8-48khz-hr-q8_0.gguf": "**Recommended studio** 48 kHz HR denoiser (pairs with Natural Mode v3)",
        },
        "quickstart_bash": """# 1. Download verified DPDFNet-8 16 kHz (or dpdfnet8-48khz-hr for 48 kHz studio)
llama-voice-cli --download dpdfnet8 --models-dir models

# 2. Clean a noisy recording with Natural Mode v3 (zero Python, 0 MiB VRAM)
llama-voice-cli --denoise models/dpdfnet8-48khz-hr-q8_0.gguf --denoise-natural --in noisy.wav --out clean.wav""",
        "boundaries_md": (
            "- **Use `DPDFNet-GGUF` for:** fans, kitchen hoods, HVAC, road/shower noise, and always-on 24/7 mic cleanup at `0 MiB` VRAM.\n"
            "- **Pair with `VoxLock-GGUF` when:** another human voice or TV is talking at the same time (stationary denoisers keep all human voices by design).\n"
            "- **Tip for ASR:** enable `--audio-filter-adaptive` so clean rooms stay at `0 dB` dry pass-through and far-field consonants never get over-suppressed."
        ),
        "upstream_md": "[Ceva-IP/DPDFNet](https://huggingface.co/Ceva-IP/DPDFNet) (Ceva IP)",
        "license_md": "Apache-2.0",
        "runtime_ref": "tools/convert_dpdfnet_to_gguf.py, src/models/dpdfnet.cpp",
    },
    {
        "repo_id": "ArifiLabs/VoxLock-GGUF",
        "logo_key": None,
        "emblem": ("VL", "#38bdf8"),
        "orig_label": "arbazsiddiqui/voxlock",
        "lic_badge": "Apache-2.0",
        "lic_kind": "open",
        "stages": [1],
        "role_eyebrow": "PIPELINE ROLE: STAGE 1 OF 6 (TARGET-SPEAKER EXTRACTION)",
        "title": "VoxLock TSE (GGUF)",
        "subtitle": "24 ms causal target-speaker extractor that locks onto one voice in overlap",
        "pills": ["3.6-4.1x RT CPU", "27.0 MiB Q8_0", "0 MiB VRAM", "+10.8 dB SI-SDR"],
        "dl_cmd": "llama-voice-cli --download voxlock",
        "tags": ["gguf", "target-speaker-extraction", "speech-separation", "voxlock", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [arbazsiddiqui/voxlock](https://huggingface.co/arbazsiddiqui/voxlock) (`TSE_BSRNN`, `Apache-2.0`), a 24 ms causal band-split RNN that isolates one enrolled target speaker out of competing voices or TV audio.\n\n"
            "**What we built:** A pure C++20 `Q8_0` (`27.0 MiB`) and `F16` (`51.9 MiB`) native runtime running entirely on CPU (`0 MiB` GPU VRAM) at `3.63x to 4.13x RT`, wired into `--wake-voxlock auto` so clean single-speaker turns pay `0 ms` overhead."
        ),
        "story": {
            "headline": "From PyTorch TSE Research Repo to 0-VRAM Overlap Isolation",
            "hw_tag": "Verified on Beelink SER7 (Ryzen 7 7840HS · 0 MiB VRAM)",
            "before_title": "arbazsiddiqui/voxlock",
            "before_sub": "Causal 24 ms TSE_BSRNN speaker extractor",
            "before_runtime": "Python + PyTorch + separate speaker encoder",
            "before_metric_lbl": "OVERLAPPING SPEECH ASR PAIN",
            "before_metric_val": "18.3% -> 100% WER under TV/voices",
            "before_pains": [
                "Standard denoisers keep competing TV/voices",
                "Running TSE on every clip wastes CPU on clean turns",
                "15 s timeout broke extraction on long room overlap",
            ],
            "built_title": "Lazy Speaker-Locked C++20 TSE",
            "steps": [
                ("1. Native Q8_0 (27 MiB) + F16 (52 MiB)", "Exact band-split RNN + enrollment cache"),
                ("2. Pure CPU AVX-512 / AVX2 Runtime", "3.63x to 4.13x RT with 0 MiB GPU VRAM"),
                ("3. Auto-Gate (--wake-voxlock auto)", "0 ms cost on clean single-speaker owner turns"),
                ("4. Windowed Overlap Isolation + VAD Trim", "Isolates 12-20 s overlapped turns cleanly"),
            ],
            "after_metric_lbl": "ISOLATION QUALITY & SPEED",
            "after_metric_val": "+9.3 to +10.8 dB SI-SDR (4.1x RT)",
            "after_metric_sub": "Competing-talker WER cut 18.3% -> 1.1% (0% overlap)",
            "after_footprint": "27.0 MiB Q8_0  ·  0 MiB GPU VRAM",
            "after_parity": "24 ms causal latency | Zero Python runtime",
            "after_wins": [
                "Isolates waking speaker from loud TV or 2nd talker",
                "Zero overhead when speaker already matches cleanly",
            ],
            "ruled_out": [
                ("Running VoxLock on single-speaker far-field reverb or 0 dB fan hurt WER:",
                 "Single-speaker far-field hit 111-123% WER. Gated off when same_verified_owner."),
                ("Hard 15 s wake expiry broke extraction when room speech pinned VAD to 30 s:",
                 "Fixed by snapshotting target enrollment at ASR audio-start + 12-20 s windowing."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md (INC-050)  ·  tests/test_voxlock.cpp",
            "picker": [
                ("Pick VoxLock-GGUF:", "Competing human speakers, TV dialogue, or family overlap."),
                ("Pick DPDFNet-GGUF:", "Single-speaker fans, HVAC, shower, or ambient room noise."),
                ("Pick Nemotron-Diar:", "Multi-speaker meeting transcripts (who spoke when)."),
            ],
        },
        "file_notes": {
            "voxlock-q8_0.gguf": "**Recommended default** (`3.63-4.13x RT` CPU, `0 MiB` VRAM, `+10.8 dB` SI-SDR)",
            "voxlock-f16.gguf": "Full FP16 reference weights",
        },
        "quickstart_bash": """# 1. Download verified VoxLock Q8_0 (zero Python)
llama-voice-cli --download voxlock --models-dir models

# 2. Extract one target speaker from a mixed recording
llama-voice-cli --voxlock models/voxlock-q8_0.gguf --ref-wav target.wav --in mixed.wav --out isolated.wav""",
        "boundaries_md": (
            "- **Use `VoxLock-GGUF` for:** isolating one person when a TV, video, or second person is speaking over them (`18.3% -> 1.1%` competing-talker WER).\n"
            "- **Do NOT force `always` on single-speaker far-field reverb or fan noise:** use `--wake-voxlock auto` alongside `DPDFNet-GGUF` so single-speaker noise stays on DPDFNet and VoxLock only fires on real overlap."
        ),
        "upstream_md": "[arbazsiddiqui/voxlock](https://huggingface.co/arbazsiddiqui/voxlock)",
        "license_md": "Apache-2.0",
        "runtime_ref": "tools/convert_voxlock_to_gguf.py, src/models/voxlock.cpp",
    },
    # ==================== STAGE 2: VAD & TURN ====================
    {
        "repo_id": "ArifiLabs/SAVA-GGUF",
        "logo_key": "inworld",
        "orig_label": "inworld/sava",
        "lic_badge": "Apache-2.0",
        "lic_kind": "open",
        "stages": [2],
        "role_eyebrow": "PIPELINE ROLE: STAGE 2 OF 6 (SPEECH DETECTION & TURN-TAKING)",
        "title": "Inworld SAVA (GGUF)",
        "subtitle": "Noise-proof voice detection + 4-horizon end-of-turn on 1 CPU core",
        "pills": ["29.3x RT (1 CPU Core)", "26.4 MiB Q8_0", "0 MiB VRAM", "11.4x vs PyTorch"],
        "dl_cmd": "llama-voice-cli --download sava",
        "tags": ["gguf", "sava", "vad", "voice-activity-detection", "end-of-turn", "mamba2", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [inworld/sava](https://huggingface.co/inworld/sava) (`Apache-2.0`), a 25.5M streaming Mamba-2 + sliding-window XSA RoPE GQA model that predicts both speech activity and 4-horizon end-of-turn (`0 / 200 / 400 / 800 ms`) every 40 ms.\n\n"
            "**What we built:** A zero-PyTorch GGUF converter (`Q8_0` 26.4 MiB + lossless `F16` 48.8 MiB) and lock-free single-core C++20 streaming runtime running **11.4x faster than 4-thread PyTorch** at `0 MiB` GPU VRAM, wired directly into Wyoming EOS and revocable eager-draft turn control."
        ),
        "story": {
            "headline": "From PyTorch Sidecar to 29.3x RT Single-Core C++20",
            "hw_tag": "Verified on Beelink SER7 (Ryzen 7 7840HS · 0 MiB VRAM)",
            "before_title": "inworld/sava (PyTorch)",
            "before_sub": "25.5M Mamba-2 + XSA GQA model",
            "before_runtime": "Python + PyTorch + separate daemon",
            "before_metric_lbl": "CPU SPEED (4 THREADS)",
            "before_metric_val": "15.38 ms / 40 ms  (2.6x RT)",
            "before_pains": [
                "~1.1+ GB Python + PyTorch RSS",
                "Silero VAD drops to 52% in 0 dB fan",
                "Fixed timers stall 850 to 1,800 ms",
            ],
            "built_title": "Native C++20 Rewrite",
            "steps": [
                ("1. Pure-Python Offline GGUF Converter", "Packs Q8_0 (26.4 MiB) + lossless F16 (48.8 MiB)"),
                ("2. 1-Row Sequential AVX-512 VNNI / AVX2", "Lock-free Mamba-2 + sliding XSA GQA per stream"),
                ("3. Exact 128-Bin Causal Slaney Log-Mel", "40 ms step emits VAD + 0/200/400/800 ms EOT"),
                ("4. Direct Wyoming + HTTP Turn Controller", "Revocable 3-stage eager-draft + instant EOS"),
            ],
            "after_metric_lbl": "1-CORE CPU SPEED (Q8_0)",
            "after_metric_val": "1.35 ms / 40 ms  (29.3x RT)",
            "after_metric_sub": "11.4x faster than 4-thread PyTorch",
            "after_footprint": "26.4 MiB RAM  ·  0 MiB GPU VRAM",
            "after_parity": "Q8_0 corr = 0.99998  |  F16 = 1.000000",
            "after_wins": [
                "88.2% speech held under 0 dB fan (Silero 52%)",
                "-770 ms faster turn close (224 ms silence)",
            ],
            "ruled_out": [
                ("4-row matvec tiling sounded faster on paper, but slowed Zen 4 F16 from",
                 "1.68 ms to 2.85 ms via prefetcher contention. Kept 1-row sequential VNNI."),
                ("Live Wyoming 32 ms chunks initially reset the 40 ms ring buffer (512 < 640).",
                 "Caught on real kitchen replay, fixed with explicit init state + unit test."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  tests/test_sava.cpp",
            "picker": [
                ("Pick SAVA-GGUF:", "Noisy rooms (fans, water, TV) + natural pause-aware EOT."),
                ("Pick Silero-VAD-v5:", "Ultra-tiny 1.2 MiB binary where EOT is not needed."),
                ("Pick Srota-Turn:", "Stereo user + AI barge-in detection on full-duplex calls."),
            ],
        },
        "file_notes": {
            "sava-q8_0.gguf": "**Recommended default** (`1.35 ms / 40 ms` = `29.3x RT` 1-core AVX-512, `corr = 0.99998`)",
            "sava-f16.gguf": "Full FP16 bit-exact reference (`1.72 ms / 40 ms`, `corr = 1.000000`, `max_err = 0.00000`)",
        },
        "quickstart_bash": """# 1. Download verified SAVA Q8_0 GGUF (zero Python)
llama-voice-cli --download sava --models-dir models

# 2. Enable unified SAVA VAD + instant prosodic EOT on the live server (0 MiB VRAM)
llama-voice-server --sava models/sava-q8_0.gguf --vad models/silero-vad-v5.gguf --stt models/cohere-transcribe-2.0-nano-q5_0.gguf""",
        "boundaries_md": (
            "- **Pick `SAVA-GGUF`** for noisy smart-home rooms (fans, running water, hum) and fast natural end-of-turn (`224 ms` live close without cutting off mid-thought pauses).\n"
            "- **Pick `Silero-VAD-v5-GGUF`** if you only need a `1.2 MiB` speech gate without prosodic end-of-turn.\n"
            "- **Pick `Srota-Turn-GGUF`** if you need stereo two-channel user + AI barge-in scoring on full-duplex calls."
        ),
        "upstream_md": "[inworld/sava](https://huggingface.co/inworld/sava) / [inworld-ai/sava](https://github.com/inworld-ai/sava) (Inworld AI)",
        "license_md": "Apache-2.0",
        "runtime_ref": "tools/convert_sava_to_gguf.py, src/models/sava.cpp",
    },
    {
        "repo_id": "ArifiLabs/Silero-VAD-v5-GGUF",
        "logo_key": "snakers4",
        "orig_label": "snakers4/silero-vad",
        "lic_badge": "MIT",
        "lic_kind": "open",
        "stages": [2],
        "role_eyebrow": "PIPELINE ROLE: STAGE 2 OF 6 (ULTRA-LIGHT VOICE ACTIVITY)",
        "title": "Silero VAD v5 (GGUF)",
        "subtitle": "1.18 MiB pure-C++20 voice activity detector running at 1,819x RT (0 VRAM)",
        "pills": ["1,819x RT CPU", "1.18 MiB GGUF", "0 MiB VRAM", "MIT License"],
        "dl_cmd": "llama-voice-cli --download silero-vad",
        "tags": ["gguf", "vad", "voice-activity-detection", "silero-vad", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [snakers4/silero-vad](https://github.com/snakers4/silero-vad) (`MIT`), the industry-standard tiny speech detector normally run via PyTorch TorchScript or ONNX Runtime.\n\n"
            "**What we built:** A single `1.18 MiB` GGUF executed in pure C++20 with zero external runtime dependencies at **`1,819x` real-time on CPU** (`0 MiB` GPU VRAM), paired with Schmitt-trigger speech-preserving trim bounds."
        ),
        "story": {
            "headline": "From TorchScript / ONNX Runtime to 1,819x RT 1.2 MiB C++20",
            "hw_tag": "Verified on Beelink SER7 (Ryzen 7 7840HS · 0 MiB VRAM)",
            "before_title": "snakers4/silero-vad (ONNX/PT)",
            "before_sub": "Lightweight 32 ms frame LSTM speech gate",
            "before_runtime": "Python + PyTorch or ONNX Runtime",
            "before_metric_lbl": "RUNTIME OVERHEAD",
            "before_metric_val": "~120-400 MB runtime for 1.8 MB model",
            "before_pains": [
                "Heavy runtime just to run a tiny LSTM",
                "Hard threshold clips soft far-field tails",
                "No built-in prosodic end-of-turn signal",
            ],
            "built_title": "Zero-Dependency C++20 VAD",
            "steps": [
                ("1. Compact 1.18 MiB GGUF Export", "STFT convs + encoder + LSTM packed cleanly"),
                ("2. Lock-Free Per-Stream C++20 State", "1,819x RT CPU with negligible RAM footprint"),
                ("3. Schmitt-Trigger Continuation Trim", "Protects soft far-field onsets and word tails"),
                ("4. Always-On Wake + Wyoming Server VAD", "Drives VAD-SPOTTER, silence trim & EOS timers"),
            ],
            "after_metric_lbl": "PURE CPU SPEED",
            "after_metric_val": "1,819x RT  (0.017 ms / 32 ms)",
            "after_metric_sub": "Zero PyTorch · Zero ONNX Runtime · Zero VRAM",
            "after_footprint": "1.18 MiB GGUF  ·  0 MiB GPU VRAM",
            "after_parity": "Exact 512-sample (32 ms) Silero v5 parity",
            "after_wins": [
                "Ships in Tier 1 (8 GB laptop) at almost zero RAM",
                "Powers dual clean+raw VAD wake spotter 24/7",
            ],
            "ruled_out": [
                ("Alone under 0 dB harsh fan noise or 60 Hz hum, Silero drops to 52% speech:",
                 "Paired with SAVA-GGUF (88.2% in 0 dB fan) or DPDFNet for noisy rooms."),
                ("Aggressive tail trimming clipped soft final syllables on far-field commands:",
                 "Added 512 ms Schmitt-trigger hangover hysteresis in compute_vad_speech_trim_bounds."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md (INC-038)  ·  tests/test_silero_vad.cpp",
            "picker": [
                ("Pick Silero-VAD-v5:", "Ultra-tiny 1.2 MiB speech gate & Tier 1 CPU setups."),
                ("Pick SAVA-GGUF:", "Noisy rooms (fans/hum) + neural 4-horizon end-of-turn."),
                ("Pick Srota-Turn:", "Full-duplex stereo user + AI turn-taking."),
            ],
        },
        "file_notes": {
            "silero-vad-v5.gguf": "**Single GGUF** (`1.18 MiB`, `1,819x RT` CPU, `0 MiB` VRAM, MIT)",
        },
        "quickstart_bash": """# 1. Download verified Silero VAD v5 GGUF (zero Python)
llama-voice-cli --download silero-vad --models-dir models

# 2. Run server-side VAD on the unified voice server
llama-voice-server --vad models/silero-vad-v5.gguf --stt models/cohere-transcribe-2.0-nano-q5_0.gguf""",
        "boundaries_md": (
            "- **Pick `Silero-VAD-v5-GGUF`** whenever footprint matters most (`1.18 MiB`, `1,819x RT`, MIT).\n"
            "- **Add `SAVA-GGUF`** alongside it for loud fan/water noise immunity and instant `224 ms` prosodic turn-closing."
        ),
        "upstream_md": "[snakers4/silero-vad](https://github.com/snakers4/silero-vad) (Silero Team)",
        "license_md": "MIT",
        "runtime_ref": "tools/convert_silero_vad_to_gguf.py, src/models/silero_vad.cpp",
    },
    {
        "repo_id": "ArifiLabs/Srota-Turn-GGUF",
        "logo_key": None,
        "emblem": ("ST", "#c084fc"),
        "orig_label": "Suraj527/srota-turn",
        "lic_badge": "Apache-2.0",
        "lic_kind": "open",
        "stages": [2],
        "role_eyebrow": "PIPELINE ROLE: STAGE 2 OF 6 (STEREO FULL-DUPLEX TURN-TAKING)",
        "title": "Srota-Turn (GGUF)",
        "subtitle": "#1 open-weight stereo full-duplex turn detector (8.35 ms/tick, 0.894 AUC)",
        "pills": ["8.35 ms / 80 ms Tick", "123 MiB Q4_K", "TurnBench 0.894 AUC", "Apache-2.0"],
        "dl_cmd": "llama-voice-cli --download srota-turn",
        "tags": ["gguf", "turn-detection", "full-duplex", "srota-turn", "end-of-turn", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [Suraj527/srota-turn](https://huggingface.co/Suraj527/srota-turn) (`Apache-2.0`), the `#1` open-weight stereo full-duplex turn-taking model on Sesame `TurnBench v2` (`0.894` AUC) modeling both user mic and AI playback channels jointly.\n\n"
            "**What we built:** Pure C++20 `Q4_K` (`123.3 MiB`), `Q5_0` (`146.9 MiB`), and `F16` (`477 MiB`) GGUFs with cached causal streaming (`8.35 ms / 80 ms` tick on Vulkan, or `0 MiB` VRAM on CPU via `--aux-cpu`) wired into `/v1/realtime` and Wyoming EOS."
        ),
        "story": {
            "headline": "From PyTorch Duplex Model to 8.35 ms Causal C++20 Streaming",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan / CPU)",
            "before_title": "Suraj527/srota-turn (PyTorch)",
            "before_sub": "Stereo user + AI full-duplex turn model",
            "before_runtime": "Python + PyTorch + full-window recompute",
            "before_metric_lbl": "NAIVE FULL-WINDOW COST",
            "before_metric_val": "Full-window recompute every 80 ms",
            "before_pains": [
                "Recomputing full stereo audio window wastes GPU",
                "Mono VAD cannot tell user barge-in from backchannel",
                "Hard 850-1,800 ms silence timers feel robotic",
            ],
            "built_title": "Cached Stereo C++20 Turn Engine",
            "steps": [
                ("1. Multi-Quant GGUFs (Q4_K / Q5_0 / F16)", "Shrinks 477 MiB F16 down to 123.3 MiB Q4_K"),
                ("2. Incremental 80 ms Streaming Cache", "8.35 ms / 80 ms tick on Vulkan (or 0 VRAM CPU)"),
                ("3. Stereo User + AI Barge-In Scoring", "Separates real interruptions from 'uh-huh'"),
                ("4. Wired to /v1/realtime & Wyoming EOS", "Closes commands ~500-1,450 ms faster than timers"),
            ],
            "after_metric_lbl": "STREAMING TICK LATENCY",
            "after_metric_val": "8.35 ms / 80 ms tick (9.6x RT)",
            "after_metric_sub": "#1 open-weight TurnBench v2 (0.894 AUC)",
            "after_footprint": "123.3 MiB Q4_K  ·  0 MiB VRAM w/ --aux-cpu",
            "after_parity": "Exact causal streaming vs full-window verified",
            "after_wins": [
                "Natural interruptions & backchannels on voice chat",
                "Runs cleanly on CPU beside 35B LLM with 0 VRAM",
            ],
            "ruled_out": [
                ("Running GPU Srota-Turn in parallel with 4 heavy Vulkan tests hit contention:",
                 "Serial parity passes 100%, and --aux-cpu isolates it at 0 MiB VRAM."),
                ("For single-channel smart-home mic without AI playback channel:",
                 "Inworld SAVA (26.4 MiB) is 4.7x smaller and faster on mono mic EOT."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  tests/test_srota_turn.cpp",
            "picker": [
                ("Pick Srota-Turn:", "Two-way stereo user + AI full-duplex calls (/v1/realtime)."),
                ("Pick SAVA-GGUF:", "Mono mic VAD + 4-horizon EOT in 26.4 MiB at 29.3x RT."),
                ("Pick EdgeIn-Omni-2B:", "All-in-one neural full-duplex voice conversation model."),
            ],
        },
        "file_notes": {
            "srota-turn-q4_k.gguf": "**Recommended default** (`123.3 MiB`, `8.35 ms` / 80 ms tick Vulkan, `0 MiB` VRAM w/ `--aux-cpu`)",
            "srota-turn-q5_0.gguf": "Higher-precision `Q5_0` quantization (`146.9 MiB`)",
            "srota-turn-f16.gguf": "Full FP16 unquantized reference (`477.0 MiB`)",
        },
        "quickstart_bash": """# 1. Download verified Srota-Turn Q4_K GGUF (zero Python)
llama-voice-cli --download srota-turn --models-dir models

# 2. Enable stereo neural turn-taking on /v1/realtime & Wyoming (0 MiB VRAM with --aux-cpu)
llama-voice-server --srota-turn models/srota-turn-q4_k.gguf --aux-cpu --stt models/cohere-transcribe-2.0-nano-q5_0.gguf""",
        "boundaries_md": (
            "- **Pick `Srota-Turn-GGUF`** when you have both user mic and assistant playback audio (WebSocket `/v1/realtime`, phone/voice-chat barge-in vs backchannel).\n"
            "- **Pick `SAVA-GGUF`** for single-channel mic VAD + fast EOT in one `26.4 MiB` CPU model."
        ),
        "upstream_md": "[Suraj527/srota-turn](https://huggingface.co/Suraj527/srota-turn)",
        "license_md": "Apache-2.0",
        "runtime_ref": "tools/convert_srota_turn_to_gguf.py, src/models/srota_turn.cpp",
    },
    {
        "repo_id": "ArifiLabs/openWakeWord-GGUF",
        "logo_key": None,
        "emblem": ("OWW", "#fb923c"),
        "orig_label": "dscripka/openWakeWord",
        "lic_badge": "Apache-2.0",
        "lic_kind": "open",
        "stages": [2],
        "role_eyebrow": "PIPELINE ROLE: STAGE 2 OF 6 (24/7 ALWAYS-ON WAKE WORD)",
        "title": "openWakeWord 5-Wake (GGUF)",
        "subtitle": "4.71 MiB 5-wake bundle (Hey Jarvis, Alexa, Mycroft, Rhasspy) at 3% CPU",
        "pills": ["~3-5% of 1 Core", "4.71 MiB Bundle", "0 MiB VRAM", "0/81 TV False Wakes"],
        "dl_cmd": "llama-voice-cli --download openwakeword",
        "tags": ["gguf", "wake-word", "keyword-spotting", "openwakeword", "wyoming", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [dscripka/openWakeWord](https://github.com/dscripka/openWakeWord) (`Apache-2.0`), an open-source wake-word pipeline (melspectrogram + Google speech embedding + 5 wake classifiers) normally run in Python + ONNX Runtime.\n\n"
            "**What we built:** All 3 pipeline stages and all 5 built-in wake words packed into **one `4.71 MiB` GGUF** running 24/7 in pure C++20 at `~3 to 5%` of 1 CPU core (`0 MiB` GPU VRAM), backed by Stage-2 phonetic verification and `VAD-SPOTTER`."
        ),
        "story": {
            "headline": "From Python Wake Daemon to 4.7 MiB 0-VRAM Always-On Engine",
            "hw_tag": "Verified on Beelink SER7 (Ryzen 7 7840HS · 0 MiB VRAM)",
            "before_title": "dscripka/openWakeWord (ONNX)",
            "before_sub": "Mel + Embedding + 5 wake classifiers",
            "before_runtime": "Python + ONNX Runtime + wyoming-oww",
            "before_metric_lbl": "RAW STAGE-1 FALSE WAKE PAIN",
            "before_metric_val": "TV / podcasts trigger weak wakes",
            "before_pains": [
                "Separate Python wake daemon + IPC hop",
                "Raw OWW alone misses quiet/accented speech",
                "TV dialogue & homophones cause phantom wakes",
            ],
            "built_title": "2-Stage Verified C++20 Wake",
            "steps": [
                ("1. Single 4.71 MiB Self-Contained GGUF", "Mel + embedding + 5 wake heads in one file"),
                ("2. Always-On Pure-CPU Streaming Loop", "~3-5% of 1 CPU core, 0 MiB GPU VRAM 24/7"),
                ("3. Stage-2 Phonetic + Owner Verification", "Rejects TV/self-echo while rescuing near-misses"),
                ("4. Lossless One-Breath Wake-to-ASR Handoff", "Preserves 'Jarvis, turn on...' with zero clip"),
            ],
            "after_metric_lbl": "HARD RECALL & FALSE-WAKE GATE",
            "after_metric_val": "92.2% Recall · 0/81 TV False Wakes",
            "after_metric_sub": "17/17 meeting clips rejected cleanly",
            "after_footprint": "4.71 MiB GGUF  ·  0 MiB GPU VRAM",
            "after_parity": "5 wakes: hey_jarvis, alexa, hey_mycroft, hey_rhasspy, timer",
            "after_wins": [
                "Direct Wyoming :10400 protocol for Home Assistant",
                "Pairs with DPDFNet dual-path in noisy kitchens",
            ],
            "ruled_out": [
                ("Blindly trusting weak owner wakes (< 0.62) without Stage-2 STT check:",
                 "Let room/call homophones slip through (INC-028). Weak wakes require Stage-2."),
                ("Running only denoised audio into wake spotter missed soft far-field hits:",
                 "Dual clean+raw branch keeps recall high in both quiet and noisy rooms."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md (INC-028/054)  ·  tests/test_wakeword.cpp",
            "picker": [
                ("Pick openWakeWord:", "24/7 hands-free smart-home wake trigger (Wyoming :10400)."),
                ("Pick Sidechat-GGUF:", "Ambient room chatter gate after wake / follow-ups."),
                ("Pick SAVA-GGUF:", "Post-wake speech detection & instant turn closing."),
            ],
        },
        "file_notes": {
            "openwakeword.gguf": "**Single 5-wake bundle** (`4.71 MiB`: `hey_jarvis`, `alexa`, `hey_mycroft`, `hey_rhasspy`, `timer`)",
        },
        "quickstart_bash": """# 1. Download verified openWakeWord 5-wake GGUF (zero Python)
llama-voice-cli --download openwakeword --models-dir models

# 2. Launch 24/7 Wyoming wake + ASR server for Home Assistant
llama-voice-server --wake models/openwakeword.gguf --vad models/silero-vad-v5.gguf --stt models/cohere-transcribe-2.0-nano-q5_0.gguf""",
        "boundaries_md": (
            "- **Pick `openWakeWord-GGUF`** for ultra-low-power 24/7 wake detection (`~3-5%` of 1 core, `0 MiB` VRAM).\n"
            "- **Pair with `--wake-verify` + `WeSpeaker` + `DPDFNet`** for noisy rooms and near-zero TV/podcast false wakes."
        ),
        "upstream_md": "[dscripka/openWakeWord](https://github.com/dscripka/openWakeWord) (David Scripka)",
        "license_md": "Apache-2.0",
        "runtime_ref": "tools/convert_openwakeword_to_gguf.py, src/models/wakeword.cpp",
    },
    {
        "repo_id": "ArifiLabs/Sidechat-GGUF",
        "logo_key": "pipecat-ai",
        "orig_label": "pipecat-ai/sidechat",
        "lic_badge": "BSD-2",
        "lic_kind": "open",
        "stages": [2],
        "role_eyebrow": "PIPELINE ROLE: STAGE 2 OF 6 (AMBIENT CHATTER & INTENT GATE)",
        "title": "Pipecat Sidechat (GGUF)",
        "subtitle": "37.3 MiB Ettin-32M classifier that drops room chatter before waking your LLM",
        "pills": ["~12-15 ms CPU", "37.3 MiB GGUF", "0 MiB VRAM", "BSD-2-Clause"],
        "dl_cmd": "llama-voice-cli --download sidechat",
        "tags": ["gguf", "sidechat", "voice-assistant", "chatter-gate", "ettin", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [pipecat-ai/sidechat](https://huggingface.co/pipecat-ai/sidechat) (`side-r9tt-ettin-32m-s1`, `BSD-2-Clause`), a compact Ettin-32M classifier trained to distinguish commands addressed to a voice assistant from side conversations and TV dialogue.\n\n"
            "**What we built:** A single `37.3 MiB` native C++20 GGUF running in `~12 to 15 ms` on CPU (`0 MiB` GPU VRAM), supporting multi-turn conversation history for zero-wake follow-ups and Stage-2 clean-owner wake coordination."
        ),
        "story": {
            "headline": "From Python Transformers Filter to 12 ms Zero-VRAM C++20 Gate",
            "hw_tag": "Verified on Beelink SER7 (Ryzen 7 7840HS · 0 MiB VRAM)",
            "before_title": "pipecat-ai/sidechat (PyTorch)",
            "before_sub": "Ettin-32M addressed vs side-chatter model",
            "before_runtime": "Python + PyTorch + HuggingFace Transformers",
            "before_metric_lbl": "WITHOUT A CHATTER GATE",
            "before_metric_val": "TV & room chatter fires your 35B LLM",
            "before_pains": [
                "Follow-up windows reply to TV or family talk",
                "Python Transformers sidecar eats ~600+ MB RAM",
                "Keyword rules fail on natural conversational replies",
            ],
            "built_title": "Multi-Turn C++20 ChatterGate",
            "steps": [
                ("1. Native 37.3 MiB Ettin-32M GGUF", "Packs encoder + BPE tokenizer in one file"),
                ("2. 12-15 ms Pure-CPU Inference", "Zero GPU VRAM, fail-open safety design"),
                ("3. Multi-Turn Follow-Up Context", "Uses recent assistant reply to judge 'make it 71'"),
                ("4. Stage-2 Owner Bypass (INC-054)", "Never drops clean Stage-2 confirmed owner speech"),
            ],
            "after_metric_lbl": "CPU LATENCY & SEPARATION",
            "after_metric_val": "12 to 15 ms CPU  ·  resp 0.99 vs 0.0002",
            "after_metric_sub": "Direct replies pass (0.999) | Side/TV drops (0.0002)",
            "after_footprint": "37.3 MiB GGUF  ·  0 MiB GPU VRAM",
            "after_parity": "Multi-turn history + barge-in aware",
            "after_wins": [
                "Silently drops YouTube outros & room side-talk",
                "Powers natural zero-wake conversational follow-ups",
            ],
            "ruled_out": [
                ("Running Sidechat after stripping 'Jarvis' dropped casual owner remarks (INC-054):",
                 "Fixed: Stage-2 literal STT + owner + pb=0 + clean SNR bypasses drop cleanly."),
                ("Running Sidechat alone on no-wake cont=1 allowed non-owner Arabic/TV recitation:",
                 "Fixed: 90 s speaker-lock gate runs BEFORE Sidechat on cont=1 follow-ups (INC-050)."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md (INC-054)  ·  tests/test_sidechat.cpp",
            "picker": [
                ("Pick Sidechat-GGUF:", "Blocking TV/room chatter in smart-home & follow-up windows."),
                ("Pick openWakeWord:", "Always-on audio wake trigger before STT runs."),
                ("Pick SAVA-GGUF:", "Acoustic + prosodic VAD and turn-end detection."),
            ],
        },
        "file_notes": {
            "sidechat.gguf": "**Single GGUF** (`37.3 MiB`, `~12-15 ms` CPU, `0 MiB` VRAM, BSD-2-Clause)",
        },
        "quickstart_bash": """# 1. Download verified Sidechat GGUF (zero Python)
llama-voice-cli --download sidechat --models-dir models

# 2. Enable ambient chatter gating on the unified voice server
llama-voice-server --chatter-gate-model models/sidechat.gguf --stt models/cohere-transcribe-2.0-nano-q5_0.gguf""",
        "boundaries_md": (
            "- **Pick `Sidechat-GGUF`** for hands-free assistants in living rooms with TVs, YouTube, or multiple people talking.\n"
            "- **Pair with `WeSpeaker` speaker-lock** on follow-up windows so non-owner background speech cannot fool text-only scoring."
        ),
        "upstream_md": "[pipecat-ai/sidechat](https://huggingface.co/pipecat-ai/sidechat) (Daily / Pipecat)",
        "license_md": "BSD-2-Clause (Ettin encoder backbone MIT)",
        "runtime_ref": "tools/convert_sidechat_to_gguf.py, src/models/sidechat.cpp, src/models/stt_pipeline.cpp",
    },
    # ==================== STAGE 3: SPEECH-TO-TEXT ====================
    {
        "repo_id": "ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF",
        "logo_key": "CohereLabs",
        "orig_label": "CohereLabs/cohere-transcribe-2.0-nano",
        "lic_badge": "Apache-2.0",
        "lic_kind": "open",
        "stages": [3],
        "role_eyebrow": "PIPELINE ROLE: STAGE 3 OF 6 (FAST MULTILINGUAL SPEECH-TO-TEXT)",
        "title": "Cohere Transcribe 2.0 Nano (GGUF)",
        "subtitle": "Our daily default 14-language STT: 177x RT Vulkan, 79x RT CPU, AlignAtt streaming",
        "pills": ["177.4x RT Vulkan", "315 MiB Q5_0", "14 Languages", "Apache-2.0"],
        "dl_cmd": "llama-voice-cli --download cohere-nano",
        "tags": ["gguf", "stt", "asr", "speech-to-text", "cohere-transcribe", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (`Apache-2.0`), a fast 14-language Conformer + Transformer ASR model shipped in PyTorch / safetensors.\n\n"
            "**What we built:** `Q4_K` (`273 MiB`), `Q5_0` (`315 MiB`), and `F16` (`896 MiB`) native C++20 / `ggml` GGUFs with zero-training **AlignAtt streaming** (`-37%` latency), **sparse CTC word alignment** (`-84.9%` align time, `-35.5 MiB` RSS), and native dynamic batching (`177.4x RT` Vulkan / `78.7x RT` CPU)."
        ),
        "story": {
            "headline": "From PyTorch Conformer to 177x RT Vulkan / 79x RT CPU Streaming STT",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan + AVX-512)",
            "before_title": "Cohere Transcribe 2.0 Nano",
            "before_sub": "14-lang Conformer encoder + seq2seq decoder",
            "before_runtime": "Python + PyTorch + NeMo/Transformers",
            "before_metric_lbl": "TYPICAL EDGE STACK COST",
            "before_metric_val": "~1.8-3.0 GB RAM + Python startup lag",
            "before_pains": [
                "Heavy Python ASR service separate from TTS/VAD",
                "Dense CTC word alignment wastes 35+ MiB RSS",
                "Batch-only decoding stalls streaming voice chat",
            ],
            "built_title": "Fused ggml-vulkan + AlignAtt STT",
            "steps": [
                ("1. Q4_K (273 MiB) & Q5_0 (315 MiB) GGUFs", "3.3x smaller than F16 with verbatim accuracy"),
                ("2. Zero-Training AlignAtt Streaming", "Streams partials live with -37% latency"),
                ("3. Sparse CTC Word Alignment", "-84.9% align compute and -35.5 MiB RSS"),
                ("4. Batched GPU + Clean Adaptive Front-End", "177.4x RT batch Vulkan / 78.7x RT pure CPU"),
            ],
            "after_metric_lbl": "VERIFIED SER7 THROUGHPUT",
            "after_metric_val": "177.4x RT Vulkan  ·  78.7x RT CPU",
            "after_metric_sub": "56.4x RT single-clip Vulkan (~44-62 ms live turn)",
            "after_footprint": "273 MiB Q4_K (CPU) / 315 MiB Q5_0 (GPU)",
            "after_parity": "3.4% WER over -6 dB fan | 14 languages",
            "after_wins": [
                "Default daily driver in Tier 1 & Tier 2 packs",
                "Native hotword biasing + forced-prefix wake rescue",
            ],
            "ruled_out": [
                ("Re-running Cohere raw rescue on 0 dB clean pass-through rolled OOV dice:",
                 "Fixed via per-frame attenuation gate (-65 ms latency, protects OOV words)."),
                ("Escalating clean OOV English/Arabic phrases to Whisper Large-v3-Turbo:",
                 "Whisper was 8-12x slower (770-1,188 ms) and spelled 'Surat Al-Kahf' worse."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  tests/test_cohere_asr.cpp",
            "picker": [
                ("Pick Cohere 2.0 Nano:", "Best all-around daily STT (smart home, dictation, voice chat)."),
                ("Pick Cohere 2.0 Full:", "Max-accuracy 2B studio/meeting transcription (1.43 GiB)."),
                ("Pick Whisper Turbo:", "Languages outside Cohere's 14 (e.g. Bosnian, Romanian)."),
            ],
        },
        "file_notes": {
            "cohere-transcribe-2.0-nano-q5_0.gguf": "**Recommended default (GPU / iGPU)** (`315 MiB`, `177.4x RT` batch / `56.4x RT` single Vulkan)",
            "cohere-transcribe-2.0-nano-q4_k.gguf": "**Recommended CPU-only** (`273 MiB`, `78.7x RT` batch / `39.5x RT` single pure CPU)",
            "cohere-transcribe-2.0-nano-f16.gguf": "Full FP16 reference weights (`896 MiB`)",
        },
        "quickstart_bash": """# 1. Download verified Cohere Transcribe 2.0 Nano Q5_0 (or cohere-nano-q4 for CPU-only)
llama-voice-cli --download cohere-nano --models-dir models

# 2. Transcribe any WAV/FLAC/MP3 in pure C++20 (14 languages, zero Python)
llama-voice-cli --stt models/cohere-transcribe-2.0-nano-q5_0.gguf --in audio.wav --lang en""",
        "boundaries_md": (
            "- **Pick `Cohere-Transcribe-2.0-Nano-GGUF`** for almost every real-time task (Tier 1 CPU `Q4_K` or Tier 2 iGPU `Q5_0`).\n"
            "- **Pick `Cohere-Transcribe-2.0-GGUF` (2B)** for maximum offline dictation / meeting accuracy.\n"
            "- **Add `--lazy-whisper-stt` (`Whisper-Large-v3-Turbo-GGUF`)** only for languages outside Cohere's 14 supported languages (`0 MiB` idle VRAM)."
        ),
        "upstream_md": "[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Cohere Labs)",
        "license_md": "Apache-2.0",
        "runtime_ref": "tools/convert_cohere_asr_to_gguf.py, src/models/cohere_asr.cpp",
    },
    {
        "repo_id": "ArifiLabs/Cohere-Transcribe-2.0-GGUF",
        "logo_key": "CohereLabs",
        "orig_label": "CohereLabs/cohere-transcribe-2.0",
        "lic_badge": "Apache-2.0",
        "lic_kind": "open",
        "stages": [3],
        "role_eyebrow": "PIPELINE ROLE: STAGE 3 OF 6 (MAX-ACCURACY 2B SPEECH-TO-TEXT)",
        "title": "Cohere Transcribe 2.0 (GGUF)",
        "subtitle": "Flagship 2B 14-language studio & dictation STT at 57.7x RT batched Vulkan",
        "pills": ["57.7x RT Vulkan", "1.43 GiB Q5_0", "6.5% WER · 14 Langs", "Apache-2.0"],
        "dl_cmd": "llama-voice-cli --download cohere-full",
        "tags": ["gguf", "stt", "asr", "speech-to-text", "cohere-transcribe", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (`Apache-2.0`), Cohere Labs' flagship 2B-parameter 14-language ASR model.\n\n"
            "**What we built:** A `1.43 GiB` `Q5_0` native C++20 / `ggml-vulkan` GGUF delivering **`57.7x` real-time batched transcription**, `10 ms` sparse CTC word timestamps, and `3.4%` custom-name error with zero Python runtime."
        ),
        "story": {
            "headline": "From 4 GB PyTorch 2B Checkpoint to 1.43 GiB 57.7x RT Vulkan",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan)",
            "before_title": "Cohere Transcribe 2.0 (2B)",
            "before_sub": "Flagship 2B 14-language Conformer ASR",
            "before_runtime": "Python + PyTorch + ~4 GB FP16 weights",
            "before_metric_lbl": "RAW FP16 FOOTPRINT",
            "before_metric_val": "~4.0 GB weights + PyTorch overhead",
            "before_pains": [
                "Too large to sit beside local LLMs in FP16",
                "Slow startup and heavy Python runtime",
                "High custom-noun error without hotword bias",
            ],
            "built_title": "Quantized Q5_0 Vulkan + Hotwords",
            "steps": [
                ("1. Precision Q5_0 GGUF (1.43 GiB)", "Cuts weight footprint ~2.8x with zero WER drift"),
                ("2. Fused ggml-vulkan Conformer + Batching", "57.7x RT batched throughput on consumer iGPU"),
                ("3. Sparse CTC 10 ms Word Timestamps", "Fast word-level alignment for meetings & subs"),
                ("4. Native Hotword Biasing & Dictation", "3.4% custom name error with zero fine-tuning"),
            ],
            "after_metric_lbl": "BATCHED VULKAN THROUGHPUT",
            "after_metric_val": "57.7x RT  ·  6.5% WER",
            "after_metric_sub": "3.4% custom-name error | 10 ms word alignment",
            "after_footprint": "1.43 GiB Q5_0  ·  0 MiB idle w/ lazy unload",
            "after_parity": "14 languages · Punctuation + casing native",
            "after_wins": [
                "Flagship engine inside --download dictation-pack",
                "Pairs with Nemotron-3-Diarization for meetings",
            ],
            "ruled_out": [
                ("Keeping 2B permanently resident on 24/7 smart-home hubs:",
                 "Nano Q5_0 (315 MiB) is 4.5x smaller & 3x faster; save 2B for dictation/meetings."),
                ("Aggressive Q4 quantization on 2B Conformer encoder attention:",
                 "Q5_0 preserves full punctuation & rare proper-noun accuracy cleanly."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  tests/test_cohere_asr.cpp",
            "picker": [
                ("Pick Cohere 2.0 Full:", "Offline dictation, podcasts, and long meeting accuracy."),
                ("Pick Cohere 2.0 Nano:", "24/7 low-RAM smart home & live streaming (315 MiB)."),
                ("Pick Whisper Turbo:", "99-language coverage beyond Cohere's 14 languages."),
            ],
        },
        "file_notes": {
            "cohere-transcribe-2.0-q5_0.gguf": "**Recommended flagship 2B** (`1.43 GiB`, `57.7x RT` batch Vulkan, `6.5%` WER, `14` languages)",
        },
        "quickstart_bash": """# 1. Download verified Cohere Transcribe 2.0 2B Q5_0 (zero Python)
llama-voice-cli --download cohere-full --models-dir models

# 2. Transcribe with word-level timestamps in pure C++20
llama-voice-cli --stt models/cohere-transcribe-2.0-q5_0.gguf --in meeting.wav --word-timestamps""",
        "boundaries_md": (
            "- **Pick `Cohere-Transcribe-2.0-GGUF` (2B)** for desktop dictation (`--download dictation-pack`) and highest-accuracy meeting transcripts.\n"
            "- **Pick `Cohere-Transcribe-2.0-Nano-GGUF`** for always-on smart-home servers or 8-16 GB laptops."
        ),
        "upstream_md": "[CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Cohere Labs)",
        "license_md": "Apache-2.0",
        "runtime_ref": "tools/convert_cohere_asr_to_gguf.py, src/models/cohere_asr.cpp",
    },
    {
        "repo_id": "ArifiLabs/Whisper-Large-v3-Turbo-GGUF",
        "logo_key": "openai",
        "orig_label": "openai/whisper-large-v3-turbo",
        "lic_badge": "MIT",
        "lic_kind": "open",
        "stages": [3],
        "role_eyebrow": "PIPELINE ROLE: STAGE 3 OF 6 (99-LANGUAGE FALLBACK STT)",
        "title": "Whisper Large-v3-Turbo (GGUF)",
        "subtitle": "582 MiB Q5_0 99-language fallback ASR with 0 MiB idle VRAM lazy-loading",
        "pills": ["99 Languages", "582 MiB Q5_0", "0 MiB Idle (Lazy)", "MIT License"],
        "dl_cmd": "llama-voice-cli --download whisper-large-v3-turbo",
        "tags": ["gguf", "stt", "asr", "whisper", "whisper-large-v3-turbo", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (`MIT`), OpenAI's pruned 4-decoder-layer 809M multilingual ASR covering 99 languages.\n\n"
            "**What we built:** A single `582 MiB` `Q5_0` native GGUF wired into `llama-voice-server --lazy-whisper-stt` so it consumes **`0 MiB` idle VRAM** and auto-loads on demand ONLY when a request asks for a language outside Cohere's 14."
        ),
        "story": {
            "headline": "From 1.6 GB PyTorch Model to 0-VRAM-Idle 99-Language Fallback",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan)",
            "before_title": "openai/whisper-large-v3-turbo",
            "before_sub": "809M 99-language encoder-decoder ASR",
            "before_runtime": "Python + PyTorch / faster-whisper daemon",
            "before_metric_lbl": "ALWAYS-RESIDENT FOOTPRINT",
            "before_metric_val": "~1.6-2.5 GB VRAM/RAM idle forever",
            "before_pains": [
                "Wastes 1.6+ GB VRAM when 95% of turns are EN/FR",
                "Slower on short commands than Conformer CTC",
                "Running two separate STT daemons complicates ops",
            ],
            "built_title": "Lazy-Loaded ggml-vulkan Fallback",
            "steps": [
                ("1. Compact Q5_0 GGUF (581.8 MiB)", "2.8x smaller than FP16 with full 99-lang vocab"),
                ("2. Shared ggml-vulkan Context", "Runs inside the exact same binary as Cohere/TTS"),
                ("3. On-Demand --lazy-whisper-stt Routing", "0 MiB idle VRAM; auto-evicts after idle timeout"),
                ("4. Automatic Language Fallback", "Triggers only for Bosnian, Romanian, Hindi, etc."),
            ],
            "after_metric_lbl": "IDLE MEMORY & COVERAGE",
            "after_metric_val": "0 MiB Idle  ·  99 Languages",
            "after_metric_sub": "Active: 582 MiB Q5_0 (3.6-5.5x RT Vulkan on short clips)",
            "after_footprint": "581.8 MiB disk  ·  0 MiB idle VRAM",
            "after_parity": "Full 128-mel v3 Turbo encoder + 4-layer decoder",
            "after_wins": [
                "Unlocks 85 extra languages with zero idle RAM tax",
                "Cleanly pairs with Cohere Nano as primary STT",
            ],
            "ruled_out": [
                ("Escalating clean English/Arabic OOV phrases from Cohere to Whisper Turbo:",
                 "Tested on real 'Surat Al-Kahf' clip: Whisper took 770-1,188 ms and gave worse spelling."),
                ("Running Whisper Turbo as primary 24/7 smart-home STT:",
                 "Cohere Nano is 10x faster (56x vs 5.5x RT) on short voice commands."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  tests/test_whisper_stt.cpp",
            "picker": [
                ("Pick Whisper Turbo:", "99-language fallback (Bosnian, Romanian, Urdu, etc.)."),
                ("Pick Cohere 2.0 Nano:", "Primary fast STT for EN/FR/ES/DE/AR/ZH/JA (14 langs)."),
                ("Pick Whisper Tiny:", "Ultra-constrained 2-4 GB RAM machines (37 MiB)."),
            ],
        },
        "file_notes": {
            "whisper-large-v3-turbo-q5_0.gguf": "**Recommended lazy 99-language fallback** (`581.8 MiB`, `0 MiB` idle VRAM via `--lazy-whisper-stt`)",
        },
        "quickstart_bash": """# 1. Download verified Whisper Large-v3-Turbo Q5_0 GGUF (zero Python)
llama-voice-cli --download whisper-large-v3-turbo --models-dir models

# 2. Wire as 0-VRAM-idle 99-language fallback alongside Cohere Nano
llama-voice-server --stt models/cohere-transcribe-2.0-nano-q5_0.gguf --lazy-whisper-stt models/whisper-large-v3-turbo-q5_0.gguf""",
        "boundaries_md": (
            "- **Pick `Whisper-Large-v3-Turbo-GGUF`** via `--lazy-whisper-stt` for 99-language coverage at `0 MiB` idle VRAM.\n"
            "- **Keep `Cohere-Transcribe-2.0-Nano-GGUF`** as your primary STT for the 14 major languages (up to 10x lower latency on short commands)."
        ),
        "upstream_md": "[openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (OpenAI)",
        "license_md": "MIT",
        "runtime_ref": "src/models/whisper_stt.cpp",
    },
    {
        "repo_id": "ArifiLabs/Whisper-Tiny-GGUF",
        "logo_key": "openai",
        "orig_label": "openai/whisper-tiny",
        "lic_badge": "MIT",
        "lic_kind": "open",
        "stages": [3],
        "role_eyebrow": "PIPELINE ROLE: STAGE 3 OF 6 (ULTRA-TINY 99-LANGUAGE STT)",
        "title": "Whisper Tiny (GGUF)",
        "subtitle": "36.9 MiB Q5_0 99-language starter STT for 2 to 4 GB RAM edge machines",
        "pills": ["36.9 MiB Q5_0", "99 Languages", "0 MiB VRAM CPU", "MIT License"],
        "dl_cmd": "llama-voice-cli --download whisper-tiny-q5_0",
        "tags": ["gguf", "stt", "asr", "whisper", "whisper-tiny", "edge", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny) (`MIT`), OpenAI's smallest 39M multilingual Whisper checkpoint.\n\n"
            "**What we built:** `Q5_0` (`36.9 MiB`), `Q8_0` (`42.8 MiB`), and `F16` (`75.4 MiB`) native C++20 GGUFs powering `--download starter-pack` for tiny 2 to 4 GB SBCs, VMs, and CI smoke testing with zero Python."
        ),
        "story": {
            "headline": "From PyTorch Whisper Tiny to 36.9 MiB Zero-Dependency Edge STT",
            "hw_tag": "Verified on Beelink SER7 (CPU + Vulkan)",
            "before_title": "openai/whisper-tiny (PyTorch)",
            "before_sub": "39M 99-language encoder-decoder ASR",
            "before_runtime": "Python + PyTorch + ffmpeg subprocess",
            "before_metric_lbl": "PYTHON RUNTIME TAX",
            "before_metric_val": "~500+ MB Python/PyTorch for a 75 MB model",
            "before_pains": [
                "Runtime dependencies 8x larger than the model",
                "Requires ffmpeg installed for audio decoding",
                "Poor fit for minimal Docker or SBC targets",
            ],
            "built_title": "Native C++20 Whisper GGUF",
            "steps": [
                ("1. 3 Quants: Q5_0 (37M) / Q8_0 / F16", "Fits easily inside 2-4 GB edge devices"),
                ("2. Built-In C++20 WAV/FLAC/MP3 Loader", "Zero ffmpeg, zero Python, zero PyTorch"),
                ("3. Shared Vulkan / CUDA / Metal / CPU", "Runs anywhere llama-voice.cpp compiles"),
                ("4. Included in --download starter-pack", "Complete 275 MiB 99-lang voice starter"),
            ],
            "after_metric_lbl": "TINY FOOTPRINT",
            "after_metric_val": "36.9 MiB Q5_0  ·  99 Languages",
            "after_metric_sub": "Zero Python · Zero ffmpeg · Instant startup",
            "after_footprint": "36.9 MiB Q5_0  ·  0 MiB GPU VRAM on CPU",
            "after_parity": "Exact 80-mel Whisper Tiny encoder + decoder",
            "after_wins": [
                "Smallest 99-language STT in our catalog",
                "Ideal for Raspberry Pi / tiny CI / starter packs",
            ],
            "ruled_out": [
                ("Using Whisper Tiny for noisy far-field smart-home commands:",
                 "39M struggles with reverb & proper nouns; upgrade to Cohere Nano when RAM >= 8 GB."),
                ("Running F16 on tiny devices when Q5_0 matches quality at half the RAM:",
                 "Q5_0 (36.9 MiB) is the default in starter-pack; F16 kept for reference."),
            ],
            "receipt_ref": "Receipts: tests/test_whisper_stt.cpp  ·  include/llama_voice/model_hub.hpp",
            "picker": [
                ("Pick Whisper Tiny:", "Ultra-tiny 2-4 GB RAM devices, CI, or quick smoke tests."),
                ("Pick Cohere 2.0 Nano:", "Much higher accuracy & speed on 8+ GB machines (273 MiB)."),
                ("Pick Whisper Turbo:", "Accurate 99-language fallback (582 MiB lazy-loaded)."),
            ],
        },
        "file_notes": {
            "whisper-tiny-q5_0.gguf": "**Recommended tiny default** (`36.9 MiB`, 99 languages, ships in `starter-pack`)",
            "whisper-tiny-q8_0.gguf": "Balanced `Q8_0` quantization (`42.8 MiB`)",
            "whisper-tiny-f16.gguf": "Full FP16 reference weights (`75.3 MiB`)",
        },
        "quickstart_bash": """# 1. Download verified Whisper Tiny Q5_0 GGUF (zero Python)
llama-voice-cli --download whisper-tiny-q5_0 --models-dir models

# 2. Transcribe audio directly on CPU with zero ffmpeg
llama-voice-cli --whisper models/whisper-tiny-q5_0.gguf --in audio.wav""",
        "boundaries_md": (
            "- **Pick `Whisper-Tiny-GGUF`** for ultra-small 2 to 4 GB machines or instant starter testing (`36.9 MiB`).\n"
            "- **Step up to `Cohere-Transcribe-2.0-Nano-GGUF`** (`273 MiB`) or **`Whisper-Large-v3-Turbo-GGUF`** (`582 MiB`) for real production accuracy."
        ),
        "upstream_md": "[openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny) (OpenAI)",
        "license_md": "MIT",
        "runtime_ref": "src/models/whisper_stt.cpp",
    },
    {
        "repo_id": "ArifiLabs/Moonshine-Streaming-Medium-GGUF",
        "logo_key": "moonshine-ai",
        "orig_label": "moonshine-ai/moonshine-streaming-medium",
        "lic_badge": "MIT",
        "lic_kind": "open",
        "stages": [3],
        "role_eyebrow": "PIPELINE ROLE: STAGE 3 OF 6 (STREAMING CONFORMER STT)",
        "title": "Moonshine Streaming Medium (GGUF)",
        "subtitle": "266M English streaming Conformer STT at 30 to 36x RT Vulkan (MIT)",
        "pills": ["36.3x RT Vulkan", "200 MiB Q5_0", "0.00% WER Delta", "MIT License"],
        "dl_cmd": "llama-voice-cli --download moonshine",
        "tags": ["gguf", "stt", "asr", "moonshine", "streaming-asr", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [moonshine-ai/moonshine-streaming-medium](https://huggingface.co/moonshine-ai/moonshine-streaming-medium) (`MIT`), a 266M English sliding-window Conformer encoder + partial-RoPE Transformer decoder.\n\n"
            "**What we built:** Native C++20 / `ggml-vulkan` `Q8_0` (`282.1 MiB`) and compact `Q5_0` (`199.9 MiB`) GGUFs running **1.12x to 1.48x faster** than the reference C++ baseline (`30.4x to 36.3x RT` on SER7 Vulkan) with exact `0.00%` WER parity."
        ),
        "story": {
            "headline": "From Standalone Moonshine Engine to 36.3x RT Unified Vulkan STT",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan)",
            "before_title": "moonshine-streaming-medium",
            "before_sub": "266M sliding-window Conformer + 14L decoder",
            "before_runtime": "Standalone C++/Python Moonshine runtime",
            "before_metric_lbl": "REFERENCE VULKAN SPEED",
            "before_metric_val": "20.6x to 32.5x RT (separate process)",
            "before_pains": [
                "Separate STT process duplicates Vulkan context",
                "Partial RoPE 32/64 & swapped SwiGLU ops",
                "Q8_0-only weights take 282 MiB on edge rigs",
            ],
            "built_title": "Unified Native ggml-vulkan STT",
            "steps": [
                ("1. Native Partial-RoPE + SwiGLU Graph", "Zero-copy shared Vulkan0 context with TTS/VAD"),
                ("2. Added Compact Q5_0 Quant (199.9 MiB)", "29% smaller footprint alongside Q8_0 (282 MiB)"),
                ("3. Embedded 32,768-Token BPE Vocab", "Self-contained single GGUF with byte fallback"),
                ("4. Verified 6-Clip Parity vs Reference", "Exact character-for-character 0.00% WER match"),
            ],
            "after_metric_lbl": "UNIFIED VULKAN SPEED",
            "after_metric_val": "30.4x to 36.3x RT Vulkan",
            "after_metric_sub": "1.12x to 1.48x faster than reference C++ baseline",
            "after_footprint": "199.9 MiB Q5_0 / 282.1 MiB Q8_0",
            "after_parity": "0.00% WER delta across 6 test utterances",
            "after_wins": [
                "MIT-licensed English streaming ASR in 200 MiB",
                "Zero extra GPU context overhead beside TTS",
            ],
            "ruled_out": [
                ("Using Moonshine for multilingual (FR/AR/ES) or noisy far-field rooms:",
                 "Moonshine is English-only; Cohere Nano Q5_0 is faster (56-177x RT) & 14-lang."),
                ("Running separate Moonshine + TTS daemons on UMA iGPUs:",
                 "Sharing one Vulkan0 context saved >1.5 GiB RSS across the full voice stack."),
            ],
            "receipt_ref": "Receipts: docs/receipts/2026-12-05-ab-benchmark-report.md  ·  tests/test_moonshine_stt.cpp",
            "picker": [
                ("Pick Moonshine:", "MIT-licensed lightweight English-only streaming STT."),
                ("Pick Cohere 2.0 Nano:", "Faster (56-177x RT), 14 languages, better noise robustness."),
                ("Pick Whisper Turbo:", "99-language lazy fallback for unsupported languages."),
            ],
        },
        "file_notes": {
            "moonshine-streaming-medium-q8_0.gguf": "**Recommended accuracy** (`282.1 MiB`, `30.4-36.3x RT` Vulkan, `0.00%` WER parity)",
            "moonshine-streaming-medium-q5_0.gguf": "Compact `Q5_0` quantization (`199.9 MiB`, `-29%` footprint)",
        },
        "quickstart_bash": """# 1. Download verified Moonshine Streaming Medium GGUF (zero Python)
llama-voice-cli --download moonshine --models-dir models

# 2. Transcribe English audio directly in pure C++20
llama-voice-cli --stt models/moonshine-streaming-medium-q8_0.gguf --in audio.wav""",
        "boundaries_md": (
            "- **Pick `Moonshine-Streaming-Medium-GGUF`** if you specifically want an MIT-licensed English streaming Conformer (`200-282 MiB`).\n"
            "- **Pick `Cohere-Transcribe-2.0-Nano-GGUF`** for higher speed (`56-177x RT`), 14 languages, and stronger far-field noise robustness."
        ),
        "upstream_md": "[moonshine-ai/moonshine-streaming-medium](https://huggingface.co/moonshine-ai/moonshine-streaming-medium) (Useful Sensors / Moonshine AI)",
        "license_md": "MIT",
        "runtime_ref": "src/models/moonshine_stt.cpp",
    },
    # ==================== STAGE 4: SPEAKER ID & DIARIZATION ====================
    {
        "repo_id": "ArifiLabs/WeSpeaker-ResNet34-LM-GGUF",
        "logo_key": "Wespeaker",
        "orig_label": "Wespeaker/wespeaker-voxceleb-resnet34-LM",
        "lic_badge": "Apache-2.0",
        "lic_kind": "open",
        "stages": [4],
        "role_eyebrow": "PIPELINE ROLE: STAGE 4 OF 6 (SPEAKER VOICEPRINT & IDENTITY)",
        "title": "WeSpeaker ResNet34-LM (GGUF)",
        "subtitle": "#1 in our 7-model far-field voiceprint benchmark: 0.00% EER in 12.7 MiB",
        "pills": ["37.3x RT CPU", "12.7 MiB F16", "0.00% EER (61+61)", "0 MiB VRAM"],
        "dl_cmd": "llama-voice-cli --download wespeaker",
        "tags": ["gguf", "speaker-recognition", "speaker-verification", "voiceprint", "wespeaker", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [Wespeaker/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) (`Apache-2.0`), WeNet's ResNet34-LM 256-dim speaker embedding network.\n\n"
            "**What we built:** A `12.7 MiB` `F16` native C++20 GGUF (`37.3x RT` pure CPU, `0 MiB` GPU VRAM) that ranked **#1 out of 7 tested speaker models** (`0.00%` EER, `1.0000` AUC on 122 real far-field house clips), upgraded with triple-guarded Adaptive VoicePrints, auto-guest clustering, and per-speaker memory."
        ),
        "story": {
            "headline": "From PyTorch Speaker Encoder to #1 0.00% EER VoicePrint Engine",
            "hw_tag": "Verified on Beelink SER7 (122 real house clips · 0 MiB VRAM)",
            "before_title": "WeSpeaker ResNet34-LM",
            "before_sub": "256-dim VoxCeleb speaker embedding CNN",
            "before_runtime": "Python + PyTorch / ONNX + kaldi fbank",
            "before_metric_lbl": "STATIC 1-CLIP ENROLLMENT LIMIT",
            "before_metric_val": "Drifts across distance, room echo & moods",
            "before_pains": [
                "Static 1-clip centroids struggle in far-field rooms",
                "Cannot distinguish household members vs guests",
                "TTS playback can self-trigger open-air mics",
            ],
            "built_title": "Adaptive C++20 VoicePrint System",
            "steps": [
                ("1. Compact 12.7 MiB F16 GGUF", "Exact 80-bin Kaldi Fbank + ResNet34-LM in C++20"),
                ("2. 37.3x RT Pure-CPU Execution", "0 MiB GPU VRAM; runs on wake + every turn"),
                ("3. Triple-Guarded Multi-Centroid Adapt", "Learns near/far-field safely without poison"),
                ("4. Self-Voice Block + Guest Claim/Merge", "Blocks *_self TTS echo + tracks speaker memory"),
            ],
            "after_metric_lbl": "7-MODEL REAL HOUSE BENCHMARK",
            "after_metric_val": "0.00% EER  ·  1.0000 AUC  (Rank #1)",
            "after_metric_sub": "Beat CAM++, ERes2NetV2 & 4 others (gap 0.354)",
            "after_footprint": "12.7 MiB F16  ·  0 MiB GPU VRAM",
            "after_parity": "37.3x RT pure CPU | Persistent Person Cards",
            "after_wins": [
                "Blocks TTS self-echo on open-air speakers",
                "Powers Speaker-Leave tail trim & Voice ID UI",
            ],
            "ruled_out": [
                ("Tested 6 challenger speaker models (CAM++, ERes2NetV2, etc.) on 122 clips:",
                 "Native WeSpeaker ResNet34-LM beat every single one (EER 0.00%, AUC 1.000)."),
                ("Unconditional centroid EMA drift under background overlap:",
                 "Guarded with SNR >= 14 dB + margin + high-confidence gates before adapting."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  tests/test_speaker_voiceprint.cpp",
            "picker": [
                ("Pick WeSpeaker:", "Who is talking (owner/family/guest ID) + self-echo block."),
                ("Pick Nemotron-Diar:", "Multi-speaker overlapping timelines (up to 8 speakers)."),
                ("Pick VoxLock-GGUF:", "Separating one target speaker's audio out of overlap."),
            ],
        },
        "file_notes": {
            "wespeaker-resnet34-f16.gguf": "**Single F16 GGUF** (`12.7 MiB`, `37.3x RT` CPU, `0 MiB` VRAM, `#1` in 7-model far-field benchmark)",
        },
        "quickstart_bash": """# 1. Download verified WeSpeaker ResNet34-LM GGUF (zero Python)
llama-voice-cli --download wespeaker --models-dir models

# 2. Enable enrolled VoicePrints, self-echo blocking & Speaker Person Cards on the server
llama-voice-server --speaker-id models/wespeaker-resnet34-f16.gguf --speaker-dir ./speakers --speaker-id-cpu""",
        "boundaries_md": (
            "- **Pick `WeSpeaker-ResNet34-LM-GGUF`** for fast speaker identification, household VoicePrint cards, and blocking TTS self-echo at `0 MiB` VRAM.\n"
            "- **Combine with `Nemotron-3-Diarization-GGUF`** for overlapping 8-speaker meeting timelines with named speaker labels."
        ),
        "upstream_md": "[Wespeaker/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) (WeNet / WeSpeaker)",
        "license_md": "Apache-2.0",
        "runtime_ref": "tools/convert_wespeaker_to_gguf.py, src/models/speaker_id.cpp",
    },
    {
        "repo_id": "ArifiLabs/Nemotron-3-Diarization-GGUF",
        "logo_key": "nvidia",
        "orig_label": "nvidia/Nemotron-3-Diarization",
        "lic_badge": "OpenMDW-1.1",
        "lic_kind": "open",
        "stages": [4],
        "role_eyebrow": "PIPELINE ROLE: STAGE 4 OF 6 (8-SPEAKER OVERLAP DIARIZATION)",
        "title": "Nemotron-3-Diarization (GGUF)",
        "subtitle": "8-speaker overlap-aware streaming diarizer at 360.7x RT Vulkan / 140x RT CPU",
        "pills": ["360.7x RT Vulkan", "139.9x RT CPU", "102 MiB Q8_0", "8 Overlap Speakers"],
        "dl_cmd": "llama-voice-cli --download nemotron-diarizer",
        "tags": ["gguf", "speaker-diarization", "diarization", "nemotron", "nvidia", "llama-voice.cpp"],
        "intro_md": (
            "**Original model:** [nvidia/Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (`OpenMDW-1.1`), NVIDIA's streaming Arrival-Order Speaker Cache (AOSC) diarizer handling up to 8 simultaneous overlapping speakers at 10 ms resolution.\n\n"
            "**What we built:** A single `102.1 MiB` `Q8_0` native C++20 / `ggml` GGUF running at **`360.7x` real-time on Vulkan** (`139.9x RT` pure CPU at `0 MiB` VRAM), hitting `9.03%` AMI DER and powering both batch meeting transcripts and our live streaming WebSocket diarizer UI."
        ),
        "story": {
            "headline": "From NVIDIA NeMo Stack to 360.7x RT Native C++20 Diarization",
            "hw_tag": "Verified on Beelink SER7 (Radeon 780M Vulkan + AVX-512)",
            "before_title": "nvidia/Nemotron-3-Diarization",
            "before_sub": "Streaming AOSC 8-speaker overlap diarizer",
            "before_runtime": "Python + PyTorch + NVIDIA NeMo toolkit",
            "before_metric_lbl": "DEPLOYMENT COMPLEXITY",
            "before_metric_val": "Multi-GB NeMo + CUDA Python stack",
            "before_pains": [
                "NeMo dependency tree is huge and Linux-heavy",
                "Offline clustering misses simultaneous overlap",
                "Hard to pair live with STT + named VoicePrints",
            ],
            "built_title": "Native ggml AOSC Diarizer",
            "steps": [
                ("1. Compact 102.1 MiB Q8_0 GGUF", "Full Conformer + AOSC streaming head in 1 file"),
                ("2. 360.7x RT Vulkan / 139.9x RT CPU", "Diarizes a 60-min meeting in ~10 seconds"),
                ("3. Live WebSocket + Named Attribution", "Pairs with Cohere STT + WeSpeaker Person Cards"),
                ("4. 10 ms Overlap-Aware Resolution", "Tracks up to 8 speakers talking over each other"),
            ],
            "after_metric_lbl": "VERIFIED SER7 SPEED & DER",
            "after_metric_val": "360.7x RT Vulkan  ·  139.9x RT CPU",
            "after_metric_sub": "AMI DER 9.03% | 8 overlapping speakers @ 10 ms",
            "after_footprint": "102.1 MiB Q8_0  ·  0 MiB VRAM w/ --aux-cpu",
            "after_parity": "Exact AOSC causal state parity vs NeMo",
            "after_wins": [
                "Powers Live Diarize WebSocket & 6-tab Web UI",
                "Zero NeMo, zero PyTorch, works on AMD/CPU/Metal",
            ],
            "ruled_out": [
                ("Pyannote-style offline clustering alone for live meetings:",
                 "Cannot stream real-time overlap cleanly; Nemotron AOSC streams natively."),
                ("Forcing GPU VRAM on always-on smart-home servers:",
                 "At 139.9x RT on pure CPU, --aux-cpu keeps 0 MiB VRAM with instant speed."),
            ],
            "receipt_ref": "Receipts: docs/ENGINEERING-LEDGER.md  ·  tests/test_nemotron_diarizer.cpp",
            "picker": [
                ("Pick Nemotron-Diar:", "Meeting transcripts, live multi-speaker streams (up to 8)."),
                ("Pick WeSpeaker:", "Naming enrolled household/team speakers via VoicePrints."),
                ("Pick VoxLock-GGUF:", "Separating one speaker's clean audio track out of mix."),
            ],
        },
        "file_notes": {
            "Nemotron-3-Diarization.q8_0.gguf": "**Single Q8_0 GGUF** (`102.1 MiB`, `360.7x RT` Vulkan / `139.9x RT` CPU, `8` overlapping speakers)",
        },
        "quickstart_bash": """# 1. Download verified Nemotron-3-Diarization Q8_0 GGUF (zero Python)
llama-voice-cli --download nemotron-diarizer --models-dir models

# 2. Diarize and transcribe a multi-speaker meeting natively
llama-voice-cli --diarize models/Nemotron-3-Diarization.q8_0.gguf --stt models/cohere-transcribe-2.0-nano-q5_0.gguf --in meeting.wav""",
        "boundaries_md": (
            "- **Pick `Nemotron-3-Diarization-GGUF`** for overlapping meeting/podcast diarization (`360.7x RT` Vulkan, `139.9x RT` CPU, `0 MiB` VRAM with `--aux-cpu`).\n"
            "- **Add `WeSpeaker-ResNet34-LM-GGUF`** to automatically replace `SPEAKER_0` with enrolled human names."
        ),
        "upstream_md": "[nvidia/Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (NVIDIA)",
        "license_md": "NVIDIA OpenMDW-1.1",
        "runtime_ref": "tools/convert_nemotron_diarizer_to_gguf.py, src/models/nemotron_diarizer.cpp",
    },
]
