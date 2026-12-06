# llama-voice.cpp Board

| ID | Type | Title | Status | Machine | File |
| :--- | :--- | :--- | :--- | :--- | :--- |
| HQ-001 | HQ | Project bootstrap & Phases 1–3 unified C++20/ggml-vulkan & CPU voice engine (Reverb-TTS, HiggsDAC, Moonshine-STT, Kale-Nano, LFM3-Omni) | DONE (Published `v0.1.0` LIVE) | SER7 | [hq-001.md](hq/hq-001.md) |
| L-001..L-004 | Work | Post-`v0.1.0` `main` iterations (low-TTFA streaming, UTF-8 JSON & technical normalizer, native STFT blend & STT pipeline, 5th engine native C++20 `openWakeWord` GGUF, Windows x64 portability; version held at `v0.1.0`) | DONE | SER7 | [RUNS.md](runs/RUNS.md) |
| L-005..L-010 | Work | Zero-Python full-stack completion on `main` (native C++20 `Sidechat` GGUF chatter gate, multi-port `--wyoming-bind`, incremental streaming `Moonshine` STT + GPU `argmax`, ABBA-proven Reverb GPU sampler + dual-bucket warmup, native C++20 Higgs voice cloner `--clone-wav`, OpenAI `/v1/realtime` WebSocket, Linux/Windows CI matrix) | DONE | SER7 | [RUNS.md](runs/RUNS.md) |
| L-011..L-013 | Work | `v0.2.0` Release Track: native C++20/ggml streaming `Inworld Voice Isolator` (`realtime.gguf`) + GPU-only idle-sleep & 1-PID live SER7 consolidation (`465 MiB` active RAM), ABBA-proven `HiggsDAC` FP32 LC-GEMM (`-14.4 ms`, `65 dB` exact) + producer-consumer pipelined clause streaming (`550 ms` TTFA), native C++20/ggml `OpenAI Whisper` STT (99 languages, `51× RT` Vulkan0) + automated Linux/Windows `v0.2.0` release | DONE (Published `v0.2.0`) | SER7 | [RUNS.md](runs/RUNS.md) |
