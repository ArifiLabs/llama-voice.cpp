# llama-voice.cpp Turnkey Recipes & Hardware Guide

This guide gives you exact **2-command setups** that reproduce our benchmarked voice quality without memorizing 20+ CLI flags and without needing an AI assistant to configure anything.

Every core model referenced below is **MIT or Apache-2.0 licensed** (optional non-commercial actor packs like Breeze-TTS-2 are clearly labeled), pre-converted to GGUF, checksum-verified (FIPS-180-4 SHA-256), and organized into 6 stage collections across 26 repos at [`huggingface.co/ArifiLabs/collections`](https://huggingface.co/ArifiLabs/collections).

---

## 1. Pick One Preset (`Lite`, `Balanced`, or `Studio`)

`llama-voice.cpp` auto-detects your GPU backend (**Vulkan** on AMD/Intel/NVIDIA Linux & Windows, **Metal** on Apple Silicon macOS, or **CUDA** when built with `-DLLAMA_VOICE_CUDA=ON`), falls back cleanly to **CPU** when no GPU is present, and auto-tunes default CPU threads from your core count (`--threads` overrides it).

Every preset installs and launches in **2 commands** with zero manual flag tuning:

```bash
# Replace <preset> with: lite | balanced | studio
llama-voice-cli --download <preset> --models-dir models
llama-voice-server --profile <preset> --models-dir models
```

### Hardware & Footprint Matrix (Fresh `v0.7.3` Receipts)

| Preset | Recommended Machine | Download Size (License) | Measured Boot RSS | Active Boot GPU (VRAM/GTT) | Idle GPU VRAM | Dynamic Vocoder (`--vocoder-backend`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`lite`** | **8 GB RAM, CPU-only** (any laptop, mini-PC, VPS, Docker without GPU) | `~342 MiB` (MIT / Apache-2.0) | `503 MiB` | `0 MiB` (CPU-only) | `0 MiB` | CPU (`0 MiB` GPU touched) |
| **`balanced`** | **16 GB RAM + GPU / iGPU** (daily smart-home + voice chat alongside local LLMs) | `~867 MiB` (MIT / Apache-2.0 / Boson-Comm) | `303 MiB` | `342 MiB` | `0 MiB` (`--idle-sleep-s 300`) | `auto` (GPU idle; dynamic CPU offload when local LLM `/slots` or `RTF >= 0.65` busy) |
| **`studio`** | **32 GB+ RAM + GPU / iGPU** (600+ lang cloning, acting, 48 kHz mastering, 8-speaker diarization) | `~2.86 GiB` (Commercial-safe; optional Breeze-TTS-2 NC add-on) | `437 MiB` | `692 MiB` | `0 MiB` (`--idle-sleep-s 300`) | `auto` (GPU idle; dynamic CPU offload under GPU contention) |

### Plain-English Capability Matrix (Included Hot vs Optional / Lazy)

| Capability | `lite` (`--profile lite`) | `balanced` (`--profile balanced`) | `studio` (`--profile studio`) |
| :--- | :--- | :--- | :--- |
| **Speech-to-Text (STT)** | `Cohere 2.0 Nano Q4_K` (CPU) | `Cohere 2.0 Nano Q5_0` (GPU, `64.5x RT`) | `Cohere 2.0 Nano Q5_0` (GPU) + **lazy** `Whisper-large-v3-turbo` (99 langs, `0 MiB` idle) |
| **Text-to-Speech (TTS)** | `Kale-TTS Nano` (10 EN voices, `90.9x RT` CPU) + optional lazy `Kokoro-82M` | **Lazy** `Kokoro-82M` (54 voices, `22.8x RT`) + **lazy** `OmniVoice` (600+ langs) + `Kale-TTS Nano` | **Hot** `OmniVoice` + shared `HiggsDAC` (`723 ms` first audio) + **lazy** `Kokoro-82M`, `Qwen3-TTS-12Hz`, optional `Breeze-TTS-2` (`0 MiB` idle) |
| **Zero-Shot Voice Cloning** | Optional (`--omnivoice` + `--dac`) | Included (**lazy** `OmniVoice` + `HiggsDAC`, pass `.voice` or `--voices-dir`) | Full zero-Python cloning (**lazy** `Higgs Codec Encoder` + hot `OmniVoice`) |
| **Room Cleanup, Wake & AEC** | Included hot: `DPDFNet-8` natural/adaptive, `Silero VAD v5`, `openWakeWord` Stage-2 verified, `WeSpeaker`, BT/loopback AEC + RES | Included hot: everything in `lite` + `SAVA` EOT + `VoxLock` competing-voice isolation (`auto`) + optional `Sidechat` | Included hot: everything in `balanced` |
| **48 kHz Mastering & Diarization** | Not loaded (0 extra RAM) | `LavaSR v2` 48 kHz mastering (GPU, `15 MiB`) | `LavaSR v2` + **lazy** `AP-BWE` + **lazy** `Overtone` + **CPU** `Nemotron-3-Diarizer` (8 speakers) |
| **Protocols** | OpenAI HTTP, Wyoming, MCP, Realtime WS, Web Console | OpenAI HTTP, Wyoming, MCP, Realtime WS, Web Console | OpenAI HTTP, Wyoming, MCP, Realtime WS, Web Console |

> **Hardware Note:** Latency and memory figures above are freshly measured by `tools/release_scorecard.py` and frozen in `docs/facts/scorecard-v0.7.3.json` on an AMD Ryzen 7 7840HS / Radeon 780M (Linux x64, Mesa RADV). Portable releases compile with `-march=x86-64-v3` (Linux/Windows, `0` AVX-512 `%zmm` instructions) and `arm64` Metal (macOS), and CUDA Docker builds target `sm_75..sm_90`. Legacy task profiles (`smart-home`, `smart-home-cpu`, `dictation`, `voice-chat`, `studio-denoise`) remain fully supported below.

---

## 2. Copy-Paste 2-Command Recipes

### Recipe A: Smart Home & Home Assistant Wyoming (`92.2%` Hard Wake, `0%` False Alarms, `3.4%` Kitchen WER)

Loads Cohere Transcribe 2.0 Nano, Kokoro-82M (54 voices), 16 kHz DPDFNet8 (zero-metallic natural mode), Silero VAD v5, openWakeWord, WeSpeaker voice biometrics, and all tuned Stage-2 wake verification + Wyoming Semantic Smart-EOS defaults in one flag:

```bash
# Step 1: Download verified MIT/Apache-2.0 models (~552 MiB; use smart-home-cpu-pack on CPU-only boxes)
llama-voice-cli --download smart-home-pack --models-dir models

# Step 2: Launch Web Voice Console (:18208) + Home Assistant Wyoming (:18207)
llama-voice-server --profile smart-home --models-dir models --speaker-dir ./speakers --idle-sleep-s 300
```

- Open `http://127.0.0.1:18208/` to enroll household voices, test voices, and inspect wake telemetry.
- In Home Assistant: **Settings -> Devices & Services -> Add Integration -> Wyoming Protocol**, point to `<host>:18207`.
- **Custom wake phrases** (no training required): append `--wake-phrases "hey atlas,hey computer"`.
- **Smart-home device/room hotwords** (live-reloaded when file changes, zero restart): create `hotwords.txt` (one term per line, optional `:weight`) and append `--stt-beam-size 3 --stt-hotwords-file hotwords.txt`.

---

### Recipe B: Max-Accuracy Local Dictation with Custom Names & 10 ms Word Timestamps (`$0/hr`)

Loads Cohere Transcribe 2.0 Full 2B (`1.43 GiB`, Rank #8 overall on the 120-clip Voice Use benchmark, tied #1 `6.5%` WER) with `beam=3`, clean dictation mode, and 10 ms word timestamps:

```bash
# Step 1: Download Full 2B (~1.43 GiB), or use dictation-lite-pack (~319 MiB) for faster Nano
llama-voice-cli --download dictation-pack --models-dir models

# Step 2: Launch OpenAI-compatible HTTP dictation server (:18208)
llama-voice-server --profile dictation --models-dir models
```

Transcribe with per-request custom names, acronyms, or a Voice Use `vocabulary.json` file:

```bash
# Via HTTP (OpenAI-compatible /v1/audio/transcriptions):
curl -s http://127.0.0.1:18208/v1/audio/transcriptions \
  -F "file=@recording.wav" \
  -F "response_format=verbose_json" \
  -F "dictation_mode=clean" \
  -F "word_timestamps=true" \
  -F "keyterms=Niamh,Tinybird,ClickHouse Cloud,PostHog,Wojciech"

# Or one-shot CLI (auto-skips alignment head weights when timestamps aren't requested):
llama-voice-cli --stt models/cohere-transcribe-2.0-q5_0.gguf \
  --clean --stt-beam-size 3 --stt-hotwords-file vocabulary.json \
  --in recording.wav
```

---

### Recipe C: Zero-Metallic 48 kHz Studio Speech Denoising (`0` VRAM)

Removes kitchen fans, HVAC hum, keyboard clicks, and room hiss without metallic/robotic pumping or vacuum silence drops:

```bash
# Step 1: Download 48 kHz HR DPDFNet8 (4.2 MiB)
llama-voice-cli --download dpdfnet8-48khz-hr --models-dir models

# Step 2a: One-shot CLI file denoise (preserves full 48 kHz; WAV/FLAC/MP3/Opus input)
llama-voice-cli --denoise models/dpdfnet8-48khz-hr-q8_0.gguf \
  --denoise-natural --denoise-floor-db -58 \
  --in noisy_48k.wav --out studio_clean_48k.wav

# Step 2b: Or run as a lightweight HTTP denoise service (:18208, 0 VRAM)
llama-voice-server --profile studio-denoise --models-dir models
curl -s "http://127.0.0.1:18208/v1/audio/denoise?natural=true&floor_db=-58" \
  -F "file=@noisy_48k.wav" -o studio_clean_48k.wav
```

---

### Recipe D: Full-Duplex Realtime Voice Chat with Any Local `llama.cpp` LLM (Reasoning Safe)

Bridges `/v1/realtime` WebSocket directly to a local `llama-server` (`Qwen3`, `Gemma`, `DeepSeek`, `Llama`, etc.). Internal `reasoning_content` / `<think>...</think>` blocks are automatically stripped from spoken TTS and streamed to clients as `response.thought.delta`, while TTS clauses pace cleanly at `1.2 s` ahead of playback for instant barge-in:

```bash
# Step 1: Download voice models (if not already downloaded)
llama-voice-cli --download smart-home-pack --models-dir models

# Step 2: Launch voice-chat server pointed at your local llama.cpp server
llama-voice-server --profile voice-chat --models-dir models \
  --llm-url http://127.0.0.1:8080/v1 --llm-model default \
  --realtime-lead-ms 1200 --http-port 18208
```

Open `http://127.0.0.1:18208/` and use the **Live Voice Chat** tab (includes barge-in and spoken-prose normalization for numbers, dates, acronyms, currencies, and Markdown).

---

### Recipe E: Docker & Home Assistant Add-on (Zero Manual Flags)

- **Docker Compose:** Set `LLAMA_VOICE_PROFILE` (`smart-home`, `smart-home-cpu`, `dictation`, `voice-chat`, or `starter`) in `docker-compose.yml` and run `docker compose up -d`. The container downloads only the matching verified pack into `/data/models` on first start.
- **Home Assistant Add-on:** Select `profile` (`smart-home`, `smart-home-cpu`, or `starter`) in the Add-on Configuration UI and start it.

---

### Recipe F: Multi-Mood Cloned Voices, Expressiveness Control & Nonverbal Audio Cues

For cloned `Reverb-TTS` voices, register optional mood sub-profiles using the `<base>__<mood>` naming convention and point `--cues-dir` to a folder of clean 24 kHz audio takes (`<cues_dir>/<voice_base>/<cue>[_<n>].wav`):

```bash
llama-voice-server \
  --reverb models/reverb-tts-q8_0.gguf --dac models/higgs-dac-decoder-f16.gguf \
  --voice narrator=voices/narrator.voice \
  --voice narrator__warm=voices/narrator_warm.voice \
  --voice narrator__dramatic=voices/narrator_dramatic.voice \
  --cues-dir ./cues --seed 0 --http-port 18208
```

Then drive delivery inline over HTTP `/v1/audio/speech`, `/v1/realtime`, or Wyoming TTS (directives are stripped cleanly on engines that do not use them and never interfere with `[word](/ipa/)` pronunciation overrides):

```bash
curl -s http://127.0.0.1:18208/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"reverb-tts","voice":"narrator_studio","input":"[expr:expressive] [chuckle] [mood:warm] Good evening. Everything is calibrated and ready."}' \
  -o reply.wav
```

- **Inline directives:** `[mood:<name>]` (or `[mood:default]` reset), `[expr:steady|balanced|expressive]`, `[chuckle]` / `[laugh]` / `[hmm]` / `[cue:<name>]`, and `[pause:300]`.
- **Smooth studio joins:** Loaded cues pass through `StudioFxChain` (`+6 dB` max gain cap), shuffle without back-to-back repeats, and blend into speech via `StudioFxChain::join_with_room_air` equal-power crossfades; unbacked `[hmm]` folds natively into spoken `"Hmm... "`.
- **Inspect live capabilities:** `GET /health` reports `voice_moods` and `voice_cues` maps while keeping `__<mood>` sub-profiles out of standard voice pickers.

---

### Recipe G: Multi-Person Smart Home & Zero GPU Contention (`--wake-voxlock auto --aux-cpu`)

When guests or family members are talking in the same room as your voice assistant, pair Engine #19 `VoxLock` (`27 MiB`, `0 MiB` VRAM CPU AVX-512) with `--aux-cpu` so auxiliary engines never touch GPU VRAM or stall behind GPU TTS:

```bash
# Download auxiliary multi-speaker stack (~252 MiB)
llama-voice-cli --download multi-speaker-pack --models-dir models

# Launch smart-home hub with speaker-locked multi-person isolation and zero-VRAM aux engines:
llama-voice-server --profile smart-home --models-dir models \
  --voxlock models/voxlock-q8_0.gguf --wake-voxlock auto \
  --srota-turn models/srota-turn-q4_k.gguf \
  --diarizer models/Nemotron-3-Diarization.q8_0.gguf \
  --aux-cpu --wake-preroll-ms 600
```

- Single-speaker commands skip `VoxLock` automatically (`0 ms` overhead).
- On overlapping 2-speaker speech (`0 dB` SNR), `VoxLock` locks onto the wake speaker (using `--voxlock-target` for household members or ephemeral wake-voice enrollment for any guest) and recovers the target command verbatim.
- Inspect the last 32 live wake and Wyoming ASR turns anytime at `GET /v1/wake/recent` and `GET /v1/wake/stats` (or in the Web Voice Console Lab tab).

---

### Recipe H: Expressive Actor TTS Streaming (`Breeze-TTS-2` + `Qwen3-TTS-12Hz`) & AMD iGPU Co-Execution

Run natural-language directed voices (`whisper`, `excited`, `gritty noir`, `chilling calm`) and inline `(laugh)` / `(sigh)` / `(clears throat)` with sub-second causal BigVGAN streaming TTFA (`512 ms` on `Qwen3-TTS-12Hz`, `810 ms` on `Breeze-TTS-2`) and `0 MiB` idle VRAM:

```bash
# Download expressive actor packs (lazy-loaded on demand, 0 MiB idle):
llama-voice-cli --download qwen3-tts-pack --models-dir models
llama-voice-cli --download actor-tts-pack --models-dir models

# Launch with hybrid actor auto-routing (default Vulkan UMA placement co-exists cleanly alongside :8080 LLM):
llama-voice-server --profile smart-home --models-dir models \
  --voices-dir ./voices \
  --breeze-tts models/breeze-tts-2-q4_k.gguf --breeze-dec models/qwen3-tts-decoder-12hz-f16.gguf \
  --breeze-actor-auto \
  --qwen3-tts models/qwen3-tts-1b7-customvoice-q5_0-cp4k.gguf --qwen3-dec models/qwen3-tts-decoder-12hz-f16.gguf
```

- Pre-caching `<persona>-ref.wav.breeze.codes` (`~3 to 8 KB`/persona) cuts reference encoding from `~400 to 630 ms` down to **`0.0 ms`** and works even without loading the `107 MiB` Mimi encoder.

---

### Recipe I (`v0.7.1`): Hardware-Tiered 2-Command Packs (`tier1-cpu`, `tier2-allrounder`, `tier3-studio`)

Pick the pack that matches your RAM budget alongside your OS and local LLM (`llama-voice-cli --list-models` lists every preset and license):

```bash
# Tier 1: CPU-Only Voice (485 MiB disk, ~0.40 GiB live RAM, 0 MiB GPU touched)
llama-voice-cli --download tier1-cpu --models-dir models
llama-voice-server --profile smart-home-cpu --models-dir models

# Tier 2: Daily All-Rounder (834 MiB disk, ~0.93 GiB active, 0 MiB GPU when asleep)
llama-voice-cli --download tier2-allrounder --models-dir models
llama-voice-server --profile smart-home --models-dir models --idle-sleep-s 300

# Tier 3: 48 kHz Studio + 8-Speaker Diarization (Apache-2.0 / NVIDIA-Open commercial-safe)
llama-voice-cli --download tier3-studio --models-dir models
llama-voice-server --profile smart-home --models-dir models --idle-sleep-s 300
```

---

### Recipe J (`v0.7.1`): Host Speaker Loopback AEC + Inworld SAVA Neural EOT + Custom Wake Head (`0 MiB` GPU)

Cancel desktop YouTube, music, or TTS speaker output directly out of your room mic, replace fixed silence timers with neural prosodic turn-taking (`-770 ms` faster close), and load tiny `616 KiB` custom wake heads (`0 MiB` VRAM):

```bash
llama-voice-server --profile smart-home --models-dir models \
  --aec --aec-res --aec-loopback auto \
  --audio-filter-adaptive \
  --sava models/sava-q8_0.gguf \
  --wake-extra models/hey_nova.gguf \
  --idle-sleep-s 300
```

- Verify live echo cancellation and delay lock anytime at `GET /v1/aec/status` (`loopback_connected`, `detected_delay_ms`, `erle_recent_db`).
- Train your own custom `616 KiB` wake classifier head in ~11 s with pure NumPy (`tools/train_wakeword.py`) and load it via `--wake-extra`.

---

### Recipe K (`v0.7.1`): Full-Duplex Live Two-Way Calls (`EdgeIn-Omni-2B`, `70.9 ms` TTFA)

Run interruptible two-way voice calls in one unified `1.63 GiB` model (plus optional `--tts-proxy-url` to route replies through any cloned voice):

```bash
llama-voice-server --edgein-dir ./models/edgein-omni-2b --port 8080
# Open http://127.0.0.1:8080/?tab=duplex in your browser (or connect via WS GET /v1/realtime/edgein)
```

---

### Recipe L (`v0.7.1`): 48 kHz Studio Audio Restoration (`AP-BWE`, `Overtone`, `LavaSR v2`), Live Diarize & Native `POST /mcp`

- **Zero-hiss deterministic 48 kHz restoration (MIT `AP-BWE`, `26-34x RT` Vulkan / `4-10x RT` CPU):**
  ```bash
  llama-voice-cli --ap-bwe models/ap-bwe-24k-48k-q8_0.gguf --ap-bwe-cutoff-hz -1 --ap-bwe-pause-gate --in clip.wav --out clip_48k.wav
  ```
- **Generative 48 kHz intercom/muffled rescue (Apache-2.0 `Overtone Base`, `+42.9 dB >8 kHz`):**
  ```bash
  llama-voice-cli --overtone models/overtone-base-q8_0.gguf --overtone-pause-gate --in muffled.wav --out restored_48k.wav
  ```
- **Live 8-speaker streaming transcription (`GET /v1/audio/diarize/stream`):** Open `http://127.0.0.1:8080/?tab=diar` for live speaker timelines, auto-guest discovery (`guest_NNN`), inline rename, and 1-click SRT/VTT export.
- **Native AI Coding Agent MCP (`POST /mcp`):** Built into `llama-voice-server` automatically (`tools/list`, `synthesize_speech`, `transcribe_audio`, `denoise_audio`).

---

### Recipe M (`v0.7.2`): 360-Degree Multi-Mic Beamforming, Fixed TV Nulling & Physical DOA Ignore Cone (`0 MiB` GPU)

Track speakers anywhere around a circular 4-to-8 mic array with zero 180-degree ambiguity, place an instant `18.91 dB` spatial null on a fixed TV or fan direction, or reject false wakes from a TV cone in `0 ms` over HTTP (`POST /v1/audio/doa`) for Wi-Fi voice satellites:

```bash
# USB multi-mic array: 360-deg auto-steer + instant LCMV spatial null on TV at 45 deg + 0 ms ignore cone
llama-voice-server --profile smart-home --models-dir models \
  --beamform --beamform-auto-steer --beamform-null-angle 45 \
  --ignore-doa-range 25:65 --doa-max-age-ms 3000

# Wi-Fi satellite (e.g. ReSpeaker XVF3800): bridge live angle into the 0 ms ignore-cone gate
curl -X POST http://127.0.0.1:10208/v1/audio/doa \
  -H "Content-Type: application/json" \
  -d '{"doa_deg": 42, "source": "respeaker_xvf3800"}'
curl -s http://127.0.0.1:10208/v1/audio/doa
```

- Repeatable `--ignore-doa-range <min:max>` supports 360-degree wrap-around (for example `345:15`) and drops TV-cone wake, follow-up, and VAD-spotter triggers before Stage-2 STT or speaker ID run (kill-switch `GGML_ARIFI_DOA_GATE=0`).
- Live `doa_deg`, `doa_age_ms`, `doa_source`, and `doa_ignored` are also published in `voice_context.json` and `GET /health`.

---

## 3. Overriding Profile Defaults & Useful Flags

Every `--profile` sets sensible defaults first, and **any explicit CLI flag overrides it**:

- `--cpu` : Force CPU execution even if Vulkan/CUDA/Metal is available.
- `--device <N>` : Pick a specific Vulkan/CUDA GPU index (default `0`).
- `--threads <N>` : Override auto-detected CPU thread count.
- `--idle-sleep-s <sec>` : Unload GPU weights to `0` VRAM after `N` idle seconds (default `0` = stay hot; use `300` for shared-GPU desktops).
- `--stt-no-align` : Skip loading the 10 ms alignment head (`~14-55 MiB` VRAM saved when timestamps are not needed).
- `--stt-hotwords-file <path>` : Live `mtime`-reloaded CSV, newline (`term:weight`), JSON array, or Voice Use `vocabulary.json`.
- `--default-voice <id>` : Choose any of Kokoro's 54 voices (`af_heart`, `af_bella`, `am_adam`, `bm_george`, `ef_dora`, `ff_siwis`, etc.).
- `--cues-dir <dir>` : Optional folder of per-voice nonverbal audio cues (`<dir>/<voice>/<cue>[_<n>].wav`) matched via `StudioFxChain` and room-air crossfades.
- `--seed <int>` : Reverb-TTS sampler seed (`42` deterministic default; `0` rotates per utterance for natural prosody variation).

---

## 4. Reproducing Our Benchmarks & Converting Custom Models

- **All native parity & DSP tests (`47/47`):** `ctest --test-dir build --output-on-failure`
- **Zero-Python local quantization:** `llama-voice-cli --quantize <in.gguf> <out.gguf> <q8_0|q6_k|q5_0|q5_k|q4_k|q4_0|f16>` (or role-aware `--quantize-recipe attn=q6_k,head=q8_0`)
- **Offline model converters:** Every converter used to create the Hugging Face packs is in [`tools/`](../tools/) (e.g. `tools/convert_cohere_asr_to_gguf.py`, `tools/convert_dpdfnet_to_gguf.py`, `tools/convert_kokoro_to_gguf.py`).
- **Full benchmark receipts:** [`docs/receipts/`](./receipts/) contains exact numbers, methodology, and before/after tables for every release candidate.
