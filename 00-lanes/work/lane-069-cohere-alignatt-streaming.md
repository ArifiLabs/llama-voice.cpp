# Lane L-069: Native Cohere Transcribe 2.0 AlignAtt Streaming & OmniVoice Streaming Follow-On Chunk Cap

- **Date:** 2026-12-12
- **Machine:** SER7 (AMD Ryzen 7 7840HS / Radeon 780M RDNA3, Mesa RADV `wave64`, `arifi-v126-dev-d6f73bdccb`)
- **Status:** DONE (LIVE on SER7 `voice-unified.service` `PID 2268822`, held locally on `main`, no tag/push)

## Summary

### 1. Native Zero-Training Cohere Transcribe 2.0 `AlignAtt` + `0.32 s` Silence-Padded Streaming
Inspired by Papi et al. (AlignAtt) and Junseok Oh's Apache-2.0 `transcribe2-streaming`, implemented natively in C++20/ggml (`include/llama_voice/cohere_asr.hpp`, `src/models/cohere_asr.cpp`):

- **Zero extra weights / zero training:** Runs on existing `Cohere Transcribe 2.0 Nano` (`316 MiB` `Q5_0`) and `Full 2B` (`1.4 GiB` `Q5_0`) GGUF checkpoints.
- **Bit-exact cross-attention side branch:** Keeps `ggml_flash_attn_ext` untouched on every layer and all offline/batch calls; adds a lightweight `B=1` side branch (`ggml_mul_mat(kc, cqp)` + `ggml_soft_max_ext`) only on selected alignment layers and averages the chosen heads on-device into a single `[enc_cap]` `F32` tensor (`1.5 KB` readback).
  - Nano (4 decoder layers): all 8 heads of layer `L-2` (layer 2).
  - Full 2B (8 decoder layers): tuned top-6 heads `{(3,5), (6,3), (5,5), (4,4), (4,3), (7,0)}`.
- **Static-shape bucketed forced-prefix KV prefill:** Splits `prompt + committed` (`M` tokens) into bucketed FlashAttention prefill `[0..M-2]` (`B=8/16/32/64/...`) plus `B=1` AlignAtt loop starting at `feed[M-1]`. Verified 100% verbatim token parity against offline greedy `transcribe()`.
- **Empirical Frame-0 Attention Sink Fix (`sink_s = 0.08 s` vs upstream `0.64 s`):** Cross-attention traces on both Nano and 2B showed Cohere's true attention sink sits strictly at frame `0` (`a[1..7] = 0.00` on every later token). Upstream's `0.64 s` (8-frame) sink masked frames `1..7` where early-onset/VAD-trimmed speech begins, stalling first-word commit by `2.0 to 3.0 s`. Tightening the sink to `0.08 s` (1 frame) cut first-word commit from `2.0-4.0 s` down to `1.00 s` across every English and French clip on both Nano and 2B with `0.00%` WER.
- **Defenses:** `0.32 s` trailing silence pad on non-final steps (Kale clip WER `3.85% -> 0.00%`), causal `-80 dBFS` digital-silence open gate (eliminating Nano silence hallucinations), UTF-8 multi-byte safe tail trimming, and `30 s` word-boundary window sliding (`429/429` chars preserved across 4 slides).
- **Wired everywhere:**
  - `/v1/realtime` WebSocket (`--stt-stream-latency low|balanced|accurate`, `--no-cohere-alignatt` kill-switch, `session.update` override, `/health` telemetry, Moonshine fallback preserved).
  - Wyoming Smart-EOS partial peeks (`trailing_pad_s = 0.32f`; final Wyoming commands stay full offline decode).
  - `llama-voice-cli --stream` and standalone `llama-voice-dictate --stream`.

### 2. OmniVoice Streaming Follow-On Chunk Cap (Home Lane Request)
- Added `StreamChunker::byte_offset_for_spoken_chars()` and `find_oversized_clause_cut()` in `include/llama_voice/stream_chunker.hpp`, invoked by both `pop_ready_clause()` and `split_for_synthesis()` whenever spoken characters exceed `max_oneshot_chars` (`155`), keeping `[...]` inline directives intact and falling back from comma/semicolon/colon to conjunctions and whitespace.
- Added a belt-and-suspenders streaming guard + drain loop in `handle_wyoming_client()` (`src/server/main.cpp`) routing any `> 155` spoken-char chunk through `speak_clauses_pipelined(split_for_synthesis(...))`.
- Added 268-char streaming delta-burst + single-burst regression tests in `tests/test_stream_chunker.cpp`.

## Verification & Benchmarks (SER7)

### CLI / Engine AlignAtt Matrix (Vulkan0, `pad=0.32`, `sink=0.08`)
| Clip | Model | Preset | First Commit | Mean Step | Max Step | Speed | WER vs Offline |
|---|---|---|---:|---:|---:|---:|---:|
| `en_medium_14.7s` (14.68 s) | Nano Q5_0 | low / balanced / accurate | 1.00 / 1.00 / 2.00 s | 70.4 / 70.5 / 70.5 ms | 114.1 / 113.1 / 116.1 ms | 7.2x RT | 0.00% |
| `en_kale_med` (11.27 s) | Nano Q5_0 | low / balanced / accurate | 1.00 / 1.00 / 1.50 s | 60.4 / 59.4 / 59.3 ms | 93.0 / 94.6 / 97.1 ms | 8.5x-8.6x RT | 0.00% (pad=0: 3.85%) |
| `en_jarvis_hero` (5.62 s) | Nano Q5_0 | low / balanced / accurate | 1.00 / 1.00 / 2.00 s | 40.5 / 39.8 / 40.7 ms | 55.9 / 55.4 / 59.6 ms | 12.6x-12.8x RT | 0.00% |
| `fr_sample` (4.20 s) | Nano Q5_0 | low / balanced / accurate | 1.00 / 1.00 / 1.50 s | 35.5 / 35.6 / 35.5 ms | 43.6 / 45.5 / 56.9 ms | 14.7x-14.8x RT | 0.00% |
| `en_medium_14.7s` (14.68 s) | Full 2B Q5_0 | low / balanced / accurate | 1.00 / 1.00 / 2.00 s | 208.2 / 161.8 / 207.9 ms | 344.0 / 258.8 / 348.5 ms | 2.4x-3.1x RT | 0.00% |
| `tiled_30.4s` (4 slides) | Nano / 2B Vulkan0 | balanced | - | - | - | 11.6x / 4.8x RT | 429/429 chars |
| `en_medium_14.7s` / `30.4s` | Nano Q5_0 CPU | balanced | - | - | - | 2.76x / 4.21x RT | 0.00% / 429/429 |

### Isolated `/v1/realtime` WebSocket A/B (`:18197`, 14.68 s speech)
- Legacy LocalAgreement-2 (`--no-cohere-alignatt`): `3,902 ms` wall, `31` deltas, `8` revisions, `final_mono = false`.
- Native AlignAtt `balanced`: `2,568 ms` wall (`-34.2%`, `1.52x` faster), `26` deltas, `0` revisions, `mono = true`, `final_mono = true`, `0.00%` WER.
- Native AlignAtt `low`: `2,452 ms` wall (`-37.2%`, `1.59x` faster), `27` deltas, `0` revisions, `mono = true`, `final_mono = true`, `0.00%` WER.

### Build, Tests & Live SER7 Gate
- Native `ctest`: **39/39 PASS** (`31.52 s`, `0` warnings).
- Portable `-march=x86-64-v3` `ctest`: **39/39 PASS** (`31.64 s`, `0` warnings, `0` `%zmm`).
- Live SER7 `voice-unified.service` (`PID 2268822`, `arifi-v126-dev-d6f73bdccb`, `cohere_alignatt: true`, Cinema Voices + `LavaSR v2 8500 Hz` intact):
  - Live Wyoming `:10207` 268-char single-sentence follow-on stream: split cleanly into `59 + 139 + 126` chars (`873.8 ms`, `1,560.9 ms`, `1,222.9 ms`, `RTF 0.20-0.31`, zero pauses, zero scratch spikes).
  - Live `:10208` 2-turn `/v1/realtime` WS stream: `mode=alignatt`, `6 + 8` deltas, `0` revisions, `mono=True`, `final_mono=True`.
  - `check_jarvis_e2e.py`: **11/11 PASS** (`0 failed, 0 warnings`, `:10400 ESTAB`, `wyoming_tts_ttfa=972 ms`, `0` AMDGPU resets).
  - Honest `fdinfo`: `VmRSS=264.0 MiB`, `VmHWM=281.0 MiB`, `drm-vram=715.5 MiB`, `drm-gtt=698.9 MiB`.
