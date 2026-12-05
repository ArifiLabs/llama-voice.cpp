# llama-voice.cpp Architecture Plan

## 1. Core Pillars: Speed, Quality, Model/Voice Compatibility, Smallest Footprint

`llama-voice.cpp` is a **general-purpose, local-first audio & voice inference engine** — the audio counterpart to `ArifiLabs/llama.cpp`. It is completely neutral to speaker identity, persona, or model family: users can plug in any supported TTS, zero-shot voice-cloning, STT, codec, or omni-audio model and synthesize or transcribe **any voice** (custom reference recordings, built-in voices, or multi-speaker prompts) with four non-negotiable engineering goals:

1. **Performance:** Native `ggml-vulkan` GPU execution + AVX2/AVX-512 CPU fast-paths, cached speaker conditioning, zero subprocesses.
2. **Quality:** Bit-accurate / perceptual parity against reference implementations, full-precision accumulation where audio fidelity demands it, clean configurable studio DSP.
3. **Compatibility:** Clean pluggable model registry & GGUF schema across TTS, zero-shot voice cloning, neural codecs, STT, and omni-audio architectures, plus OpenAI HTTP and Home Assistant Wyoming protocols.
4. **Smallest Footprint:** Single lean C++20 binary, zero Python/PyTorch/CUDA/container bloat, `mmap` weight loading, stripped decoder-only runtime bundles, shared `ggml` scratch buffers, and idle-sleep VRAM release.

---

## 2. First Architecture Family: Masked-Diffusion / Flow-Matching Audio LLMs + Neural Codecs (`Reverb-TTS` / `OmniVoice` + `Higgs Audio V2` DAC)

### A. Acoustic Token Generator (`ReverbModel` / `omnivoice` class)
- **Backbone:** Pruned 24-layer `Qwen3ForCausalLM`
  - `hidden_size = 1024`, `intermediate_size = 2048` (SwiGLU `silu`), `rms_norm_eps = 1e-6`, `rope_theta = 1,000,000`
  - `num_attention_heads = 12`, `num_key_value_heads = 6`, `head_dim = 128` (GQA 2:1, QK-Norm)
  - `vocab_size = 62035`, `embedding_rank = 256` (factorized low-rank token embedding)
  - `num_audio_codebook = 8`, `audio_vocab_size = 1025` (`audio_mask_id = 1024`)
  - Quantization: `int8` per-channel symmetric weights (~293 MB)
- **Sampling & Voice Cloning:**
  - Arbitrary zero-shot reference audio + transcript conditioning (`--ref-wav` / `--ref-text` or pre-encoded `.voice` prompt cache for any speaker).
  - Configurable step count (`8`–`16+` steps), classifier-free guidance (`guidance_scale`), polish bias/guidance, speech speed, and optional DSP chain.
- **Key `llama-voice.cpp` Speedups over Python/PyTorch CPU:**
  1. Run all transformer layers natively on **`ggml-vulkan`** (with Q8_0 / FP16 weights & FlashAttention).
  2. **Pre-compute & cache reference speaker prompt KV/tokens** per voice profile (zero repeated encoding per utterance, instant switching across any number of custom voices).
  3. **Zero-copy GPU→vocoder handoff** and streaming sentence/clause chunking with minimal time-to-first-audio (TTFA).

### B. Neural Audio Vocoder (`HiggsAudioV2TokenizerModel` / DAC class)
- **Decoder (decoder-only at synthesis time; encoder runs on-demand when enrolling a new reference voice):**
  - `model_type = dac`, `sample_rate = 24000`, `hop_length = 960`, `n_codebooks = 9` (`codebook_size = 1024`, `codebook_dim = 8` / `64`)
  - `decoder_hidden_size = 1024`, `upsampling_ratios = [8, 5, 4, 2, 3]` (product `= 960` samples/frame = `40 ms`/frame = `25 Hz`)
- **Key `llama-voice.cpp` Speedups:**
  - Strip HuBERT + DAC encoder from runtime synthesis bundles (keep encoder as an optional voice-enrollment module for cloning any new speaker WAV).
  - Fuse `ConvTranspose1d` + `Snake1D` activation (`x + (1/alpha) * sin^2(alpha * x)`) on `ggml-vulkan` / SIMD CPU.

### C. Configurable In-Process Studio DSP (`src/dsp/`)
Optional, zero-allocation C++20 post-processing chain (replacing external `ffmpeg` subprocesses):
1. 2nd-order Butterworth **High-pass filter** (configurable cutoff, default `75 Hz`)
2. **Peaking Parametric EQ** (configurable frequency/Q/gain)
3. **Soft-Knee Peak Limiter** (configurable ceiling, zero clipping)
4. Click-free crossfade & `PCM16` / `WAV` framing in `< 0.1 ms` per utterance.

---

## 3. Multi-Model Engine Roadmap

- **Phase 1:**
  1. Stage-level profiling & parity harness for `Reverb-TTS` + `Higgs Audio V2` DAC.
  2. Native `src/dsp/` (`StudioFxChain` + resampler + WAV/PCM) with parity tests.
  3. `tools/convert_reverb_gguf.py` converting `ReverbModel` + `HiggsAudioV2` DAC (+ arbitrary voice profile encoder) to `.gguf`.
  4. C++20 + `ggml-vulkan` `ReverbModel` + `HiggsDAC` runtime with multi-voice prompt caching, numerical parity tests, and streaming **OpenAI `/v1/audio/speech`** + **Wyoming TCP** server.
- **Phase 2:** Native streaming STT (`Moonshine`, `Whisper`, `Inworld` continuous encoder + VAD/AEC) under `/v1/audio/transcriptions` + Wyoming ASR.
- **Phase 3:** Pinned AVX2/AVX-512 CPU fast-paths for ultra-tiny models (`Kale-TTS Nano`, `Kokoro`, etc.) and shared-context omni-audio bridges (`LFM3-Omni`, etc.).
