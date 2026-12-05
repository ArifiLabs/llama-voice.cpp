# Phase 2 Receipt — Native C++20 / `ggml-vulkan` Moonshine Streaming STT & Unified TTS+STT Server

- **Date:** 2026-12-05
- **Machine:** SER7 (AMD Ryzen 7 7840HS / Radeon 780M RDNA3, Mesa `RADV PHOENIX`, `wave64`, `KHR_coopmat_m1`, Linux x64)
- **Lane / Run:** `HQ-001` / `R-005`
- **Model Under Test:** `Moonshine Streaming Medium` (`model.gguf`, `280.55 MiB`, `Q8_0` weights, 14-layer sliding-window Conformer/Transformer encoder + 14-layer autoregressive decoder with partial RoPE `32/64` & swapped SwiGLU)

---

## 1. Deliverables Implemented

1. **Native DSP Front-End (`include/llama_voice/vad.hpp`, `src/dsp/vad.cpp`):**
   - Pure C++20 Hann-windowed sinc resampler (`resample_sinc`) converting arbitrary input sample rates (e.g., 24 kHz / 44.1 kHz / 48 kHz) to 16 kHz mono with zero external dependencies (`ffmpeg` / `scipy` / `soxr` eliminated).
   - Pure C++20 adaptive energy + zero-crossing-rate `VoiceActivityDetector` splitting long audio into speech-framed segments with padding & max-segment caps.
2. **WAV Reader (`include/llama_voice/wav_io.hpp`):**
   - Added `decode_wav_bytes()` and `read_wav_file()` supporting PCM16 and IEEE Float32 WAV files (mono/multi-channel downmix to mono float32).
3. **Native Moonshine Streaming STT Engine (`include/llama_voice/moonshine_stt.hpp`, `src/models/moonshine_stt.cpp`):**
   - Direct GGUF loader reading `moonshine.*` hyperparameters, embedded 32,768-token SentencePiece/BPE vocabulary (with `<0xXX>` byte fallback), and `Q8_0` / `F16` / `F32` weights.
   - Shares the existing `ggml_backend_t` (`Vulkan0`) with `ReverbPipeline` when both TTS and STT run in the same `llama-voice-server` process (single Vulkan device context, zero duplicate pipeline cache).
   - Encoder: 5 ms frames (`frame_len=80`), per-frame CMVN, `asinh(frame * exp(alpha))`, causal strided `conv1`/`conv2` (`4×` downsampling -> 20 ms frames), 14-layer bidirectional sliding-window attention (`[16,4]` / `[16,0]`) with GELU FFN.
   - Decoder: 14-layer causal self-attention with Normal partial RoPE (`rotary_dim=32`, `mode=0`) + persistent pre-projected cross-attention KV cache + `ggml_swiglu_swapped` FFN + `LM head` greedy decoding.
   - Supports `unload()` + transparent reload on `--idle-sleep-s`.
4. **Unified CLI & Server (`src/cli/main.cpp`, `src/server/main.cpp`):**
   - `llama-voice-cli --stt <moonshine.gguf> --in <audio.wav>` (supports `--cpu`, `--device`, `--threads`).
   - `llama-voice-server --stt <moonshine.gguf>` adds:
     - **OpenAI HTTP:** `POST /v1/audio/transcriptions` (parses `multipart/form-data` `"file"` uploads AND raw WAV/PCM16 bodies; returns `{"text": "..."}` + `X-Transcribe-Ms`).
     - **Home Assistant Wyoming TCP:** advertises both `tts` and `asr` programs in `Describe`; implements full `transcribe` -> `audio-start` -> `audio-chunk` -> `audio-stop` -> `transcript` flow.

---

## 2. Quality & Parity Gates

Verified via `build/test_moonshine_stt` on both `Vulkan0` and `--cpu` backends, and compared character-for-character against the reference `transcribe_cpp` (`libtranscribe.so`) baseline on two utterances (`4.11 s` short and `14.52 s` medium):

| Utterance | Duration | Backend | Encode | Decode | Total | Speedup vs RT | WER vs Reference |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `native_studio_12step_short.wav` | `4.11 s` | `Vulkan0` | `33.5 ms` | `52.6 ms` (`10 tok`) | **`86.1 ms`** | **`47.8× RT`** (`RTF 0.0209`) | **`0.00%`** (exact match) |
| `native_studio_12step_medium.wav` | `14.52 s` | `Vulkan0` | `118.5 ms` | `246.2 ms` (`44 tok`) | **`364.7 ms`** | **`39.8× RT`** (`RTF 0.0251`) | **`0.00%`** (exact match) |
| `native_studio_12step_short.wav` | `4.11 s` | `CPU` | `94.3 ms` | `70.3 ms` (`10 tok`) | `164.6 ms` | `25.0× RT` (`RTF 0.0401`) | **`0.00%`** (exact match) |
| `native_studio_12step_medium.wav` | `14.52 s` | `CPU` | `378.1 ms` | `332.0 ms` (`44 tok`) | `710.1 ms` | `20.4× RT` (`RTF 0.0489`) | **`0.00%`** (exact match) |

- **Exact parity across backends:** `Vulkan0` output matches `CPU` output and reference `libtranscribe.so` output character-for-character (`0.00%` WER).
- **Full `ctest` suite:** `6/6` tests PASS (`test_studio_fx`, `test_text_normalizer`, `test_ggml_vulkan`, `test_higgs_dac`, `test_reverb_tts`, `test_moonshine_stt`) in `10.06 s`.

---

## 3. Unified TTS + STT Server E2E Verification (`tests/test_server_e2e.py`)

Both `Reverb-TTS` (`Q8_0`) + `HiggsDAC` (`F16`) **and** `Moonshine-STT` (`Q8_0`) loaded together in a single `llama-voice-server` process on isolated test ports (`HTTP :18208`, `Wyoming :18207`, zero disturbance to live Jarvis services):

- **Cold load time (TTS + DAC + STT):** `301 ms` (`peak_rss=438.1 MB` at ready, `558.7 MB` peak after full TTS+STT round-trip).
- **OpenAI HTTP round-trip (`/v1/audio/speech` -> `/v1/audio/transcriptions`):**
  - TTS (`narrator_fast`, `4.16 s`): `739.5 ms` (`RTF=0.1778`)
  - STT (first call including lazy Vulkan pipeline compile): `384.1 ms` -> exact transcript (`0.00%` WER).
- **Wyoming TCP round-trip (`synthesize` -> `transcribe`):**
  - Wyoming TTS (`4.16 s`): `613.6 ms` (`RTF=0.1475`)
  - Wyoming ASR (`4.16 s`, warm): **`119.7 ms`** (`RTF=0.0288`, **`34.8× RT`**) -> exact transcript (`0.00%` WER).

---

## 4. `GGML_VK_PERF_LOGGER=1` Operator Profile (`test_moonshine_stt`)

Captured via `scripts/profile_vk.py -- ./build/test_moonshine_stt ...` (total accounted GPU time: `510.06 ms` across 83 unique ops covering both utterances):

- **Top decode ops (bandwidth-bound `Q8_0` mat-vec at `~60–67 GFLOPS`):**
  1. `MUL_MAT_VEC q8_0 m=5120 n=1 k=640` (`18.0%`, `98.1 us/call`)
  2. `MUL_MAT_VEC q8_0 m=640 n=1 k=640` (`10.2%`, `13.9 us/call`)
  3. `MUL_MAT_VEC q8_0 m=640 n=1 k=2560` (`9.1%`, `49.3 us/call`)
  4. `MUL_MAT_VEC q8_0 m=32768 n=1 k=640` (`8.5%`, `649.5 us/call`)
  5. `FLASH_ATTN_EXT` cross-attention (`6.8%`, `55.0 us/call`)
- **Top encoder ops (compute-bound `coopmat1-int8` MMQ & FA at `2.3–4.25 TFLOPS`):**
  - `MUL_MAT q8_0 m=3072 n=726 k=768`: `2.52 TFLOPS` (`1.36 ms/layer`)
  - `MUL_MAT q8_0 m=768 n=726 k=3072`: `3.04 TFLOPS` (`1.13 ms/layer`)
  - `FLASH_ATTN_EXT` (`n=726`): `4.25 TFLOPS` (`0.32 ms/layer`)
