# llama-voice.cpp Home Assistant Add-on

Run a complete, zero-Python local voice assistant stack inside Home Assistant:

- **Wyoming TTS** (`tcp://<host>:10207`): Kokoro-82M with 54 studio voices across 9 languages + spoken-prose normalizer
- **Wyoming STT** (`tcp://<host>:10207`): Cohere Transcribe 2.0 Nano (14 languages, noisy kitchen STT + Semantic Smart-EOS) or Whisper Tiny (`starter` profile, 99 languages)
- **Wyoming Wake Word** (`tcp://<host>:10207`): openWakeWord + DPDFNet8 natural denoise + Stage-2 cached Conformer wake verification
- **Voice ID Web Console** (Home Assistant Sidebar Ingress / `http://<host>:10208/`): Enroll family members via the 5-step Guided Voice Training wizard, test live voice chat with Silero VAD v5 barge-in, and try all 54 TTS voices.

## Picking a Profile

- `smart-home` (default): Best for mini PCs / GPU hosts (`>= 8 GB` RAM). Downloads `smart-home-pack` (`~552 MiB`, Cohere Nano Q5_0 + Kokoro + DPDFNet8 + Silero VAD + openWakeWord + WeSpeaker).
- `smart-home-cpu`: Best for CPU-only / no-GPU hosts (N100, older laptops). Uses `cohere-nano-q4` (`~510 MiB` pack, `+32%` faster on CPU).
- `starter`: Smallest footprint (`~275 MiB`, Whisper Tiny Q5_0 + DPDFNet2 + Kokoro) for 2-4 GB RAM machines or 99-language fallback.

## Setup in Home Assistant

1. Add `https://github.com/ArifiLabs/llama-voice.cpp` as a custom Add-on repository in **Settings -> Add-ons -> Add-on Store -> Repositories**.
2. Pick your `profile` in Configuration and start **llama-voice.cpp Unified Voice AI**. On first launch it downloads the verified MIT/Apache-2.0 pack into `/share/llama-voice/models`.
3. In **Settings -> Devices & Services -> Add Integration -> Wyoming Protocol**, add host `local-llama-voice-cpp` (or your HA host IP) on port `10207`.
4. Open the **Voice AI** sidebar panel to enroll household voices via the Guided Voice Enrollment Wizard.
