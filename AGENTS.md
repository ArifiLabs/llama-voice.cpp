# llama-voice.cpp — Agent & Build Machine Rules

**Sister project to `ArifiLabs/llama.cpp`.**
Local-first, pure C++20 + `ggml-vulkan` unified voice/audio AI inference engine (TTS, STT, voice cloning, streaming DSP, OpenAI + Home Assistant Wyoming servers) built and verified on **SER7** (AMD Ryzen 7 7840HS / Radeon 780M RDNA3, Mesa RADV `wave64`, Linux x64).

## Core Directives

1. **Local-first build & verification** on consumer AMD iGPU + AVX-512 hardware (no paid cloud CI required).
2. **GitHub hygiene & security:** Never commit tokens, credentials, personal voice recordings, private hostnames/paths, or raw `.gguf`/`.safetensors`/`.wav` model weights into git.
3. **Four Non-Negotiable Pillars:** **Performance** (native `ggml-vulkan` + AVX2/AVX-512 CPU fast-paths), **Quality** (strict numerical/audio parity), **Broad Model & Voice Compatibility** (100% voice-agnostic, model-agnostic — any speaker/voice clone, any supported TTS/STT/codec/omni architecture), and **Smallest Footprint** (lean C++20 binary, zero Python/PyTorch/ffmpeg in the hot path, `mmap` weights, stripped decoder-only synthesis bundles, shared scratch buffers, idle-sleep VRAM release). Python is strictly for offline model conversion (`tools/convert-*.py`) and verification harnesses.
4. **Isolated test safety:** Benchmark and verify servers on isolated test ports (`:18100+`) first; never disturb running local voice services without explicit approval.
5. **Parallel builds:** Use `sccache` and parallel CMake/Ninja builds (`-j$(nproc)`).
6. **Upstream currency & frontier radar:** Regularly check upstream source repositories and companion engines (e.g., `ArifiLabs/llama.cpp`, `ggml-org/ggml`, `Ceva-IP/DPDFNet`, `hexgrad/Kokoro`, `snakers4/silero-vad`, `usefulsensors/moonshine`, `wenet-e2e/wespeaker`, `dscripka/openWakeWord`, `openai/whisper`, and community optimization repos) for new algorithmic tricks, quantization/fusion techniques, checkpoints, and features — even when we rewrite everything natively in C++20/ggml, evaluate and adopt every verified win.

## Build Environment

- **Compiler / Build:** C++20 (`g++` / `clang++`), CMake + Ninja
- **Reference `ggml` / `ggml-vulkan` source:** Sibling `../llama.cpp/source/ggml` (or `-DLLAMA_VOICE_GGML_DIR=/path/to/ggml`), optional prebuilt libs via `-DLLAMA_VOICE_GGML_LIB_DIR=...`
- **Reference Models (read-only offline inputs for conversion & parity testing via `$LLAMA_VOICE_DATA_DIR`):**
  - `Reverb-TTS` (24-layer Qwen3-based masked-diffusion TTS, 8 audio codebooks)
  - `Higgs Audio V2 Codec` (24 kHz DAC decoder + HuBERT semantic encoder)
  - `Kale-TTS Nano` (15 MB ONNX + 10 US/UK voices + CMUdict + neural KG2P)
  - `Moonshine STT` (283 MB GGUF on Vulkan)
  - `LFM3-Omni-2B` (stock `mmproj` GGUF, selective `117 MiB` audio loader)

## HQ, Lanes & Commits

Start every session at `00-lanes/BOARD.md`, then check `docs/ENGINEERING-LEDGER.md` (as-is state, incident/regression post-mortems, rejected experiments with numbers, frontier paper radar, open gaps, and 4-gate review workflow) and the active HQ file in `00-lanes/hq/`, and follow `docs/TOOLING-AND-METHODOLOGY.md` (GGML Vulkan perf profiling, `RADV_DEBUG=shaders`, `GGML_ARIFI_*` kill-switches, ABBA proof, voice parity gates, GPU exclusivity lock, receipts) and `docs/VOICE-PRODUCTION-PLAYBOOK.md` (canonical engine/language routing matrix, 2-stage EN acting bridge, reference extraction SOP, mastering rules, and locked persona recipes).
- HQ lanes: `HQ-NNN` (`00-lanes/hq/hq-NNN.md`)
- Work lanes: `L-NNN` (`00-lanes/work/lane-NNN-<topic>.md`)
- Runs: `R-NNN` (`00-lanes/runs/RUNS.md`)
- Commit prefixes: `HQ-NNN: ...` or `L-NNN: ...` (always explicit pathspec commits `git commit -- <paths>`)
