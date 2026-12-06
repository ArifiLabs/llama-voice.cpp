# llama-voice.cpp Runs

| Run | Date | Machine | Lane | Task | Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| R-001 | 2026-12-05 | SER7 | HQ-001 | Initial repo creation, private GitHub remote, mascot assets, StudioFx DSP baseline | DONE |
| R-002 | 2026-12-05 | SER7 | HQ-001 | Starter scripts (`scripts/`), safetensors census, read-only Reverb-TTS baseline profile, `ggml-vulkan` CMake wiring + op parity tests (`2/2` PASS) | DONE |
| R-003 | 2026-12-05 | SER7 | HQ-001 | End-to-end Phase 1 native C++20/`ggml-vulkan` Reverb-TTS + HiggsDAC + BPE + CLI + OpenAI/Wyoming server (`4/4` ctest, `0.00%` WER, `2.5×` speedup, `6–7×` RSS reduction) | DONE |
| R-004 | 2026-12-05 | SER7 | HQ-001 | Phase 1.5 optimization & polish: pure C++20 `TextNormalizer`, unified in-place KV cache (`GGML_ARIFI_REVERB_KV_INPLACE`), idle-sleep VRAM unload/reload (`5/5` ctest) | DONE |
| R-005 | 2026-12-05 | SER7 | HQ-001 | Phase 2 native C++20/`ggml-vulkan` Moonshine Streaming STT + sinc resampler & VAD + unified OpenAI `/v1/audio/transcriptions` & Wyoming ASR (`6/6` ctest, `47.8× RT`, `0.00%` WER) | DONE |
| R-006 | 2026-12-05 | SER7 | HQ-001 | Phase 3 native C++20/`ggml-cpu` Kale-TTS Nano (`22.6 MiB` self-contained GGUF, `100× RT`, `0.00%` WER) + `LFM3-Omni-2B` selective `117 MiB` audio encoder bridge (`cos=0.999862`) + unified 4-engine CLI (`627 KB`) & server (`711 KB`, `8/8` ctest + full HTTP/Wyoming E2E PASS) | DONE |
| R-007 | 2026-12-05 | SER7 | HQ-001 | Quiet-SER7 4-engine A/B + same-binary ABBA proof (`2.24–2.61×` Reverb Vulkan, `2.48–5.39×` Kale E2E, `1.12–1.48×` Moonshine `6/6` exact, `280× RT` LFM3-Omni, `6.9×` smaller ready RAM, `ABBA InPlaceKV` strict WIN), Sister Llama website lens + `/llama-voice-cpp/` page + sibling-style `README.md` & visual scorecards | DONE |
| R-008 | 2026-12-05 | SER7 | L-001..L-004 | Official `v0.1.0` launch live across GitHub, `arifilabs.com/news`, X Article/Post, YouTube & LinkedIn; landed `main` iterations (version held at `v0.1.0`): Wyoming double-speak fix, `41 ms` low-TTFA clause streaming, UTF-8 `\uXXXX` JSON & technical normalizer, native STFT phase-preserving blend + `RoomNoiseFilter` + streaming STT pipeline, 5th engine native C++20 `openWakeWord` (`4.71 MiB` GGUF, `50× RT`, `3.4×` faster than TFLite, `≤ 9e-6` exact parity, `39 MB` RAM), and Windows x64 Winsock2/MSVC portability (`11/11` ctest + 5-engine E2E PASS) | DONE |
