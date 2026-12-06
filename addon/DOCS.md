# llama-voice.cpp Home Assistant Add-on

Run a complete, zero-Python local voice assistant stack inside Home Assistant:

- **Wyoming TTS** (`tcp://<host>:10207`): Kokoro-82M with 54 studio voices across 9 languages
- **Wyoming STT** (`tcp://<host>:10207`): OpenAI Whisper Tiny (99 languages)
- **Wyoming Wake Word** (`tcp://<host>:10207`): native openWakeWord (`hey_jarvis`, `alexa`, `hey_mycroft`, `hey_rhasspy`)
- **Voice ID Web Console** (Home Assistant Sidebar Ingress / `http://<host>:10208/`): Enroll family members via the 5-step Guided Voice Training wizard, test live voice chat with Silero VAD v5 barge-in, and try all 54 TTS voices.

## Setup in Home Assistant

1. Add `https://github.com/ArifiLabs/llama-voice.cpp` as a custom Add-on repository in **Settings -> Add-ons -> Add-on Store -> Repositories**.
2. Install & start **llama-voice.cpp Unified Voice AI**. On first launch it downloads the verified MIT/Apache-2.0 starter pack (~272 MiB) into `/share/llama-voice/models`.
3. In **Settings -> Devices & Services -> Add Integration -> Wyoming Protocol**, add host `local-llama-voice-cpp` (or your HA host IP) on port `10207`.
4. Open the **Voice AI** sidebar panel to enroll household voices via the Guided Voice Enrollment Wizard!
