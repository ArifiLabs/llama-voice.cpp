<p align="center">
  <img src="./docs/assets/arifi-llamavoice-hero.png" alt="ArifiLabs llama-voice.cpp v0.4.3 - Unified Native C++20 Voice AI Engine" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama-voice.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama-voice.cpp?color=ff7a00&label=Release" alt="Release v0.4.3" /></a>
  <img src="https://img.shields.io/badge/Binary-3.3%20MB%20Server%20%C2%B7%202.4%20MB%20CLI-10b981" alt="3.3 MB Server / 2.4 MB CLI stripped" />
  <img src="https://img.shields.io/badge/Engines-13%20Neural%20%2B%205%20DSP-f97316" alt="13 Neural + 5 DSP Engines" />
  <img src="https://img.shields.io/badge/Backends-Vulkan%20%2B%20CUDA%20%2B%20Metal%20%2B%20AVX--512-0ea5e9" alt="Vulkan + CUDA + Metal + AVX-512" />
  <a href="https://github.com/ArifiLabs/llama-voice.cpp/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/ArifiLabs/llama-voice.cpp/ci.yml?label=CI" alt="CI Linux + Windows Vulkan + macOS Metal" /></a>
  <img src="https://img.shields.io/badge/Tests-28%2F28%20ctest%20%C2%B7%200.00%25%20WER-22c55e" alt="28/28 ctest · 0.00% WER" />
</p>

---

## The 10-Second Version

Running a private local voice assistant (Home Assistant, a Jarvis-style home setup, or an offline voice app) usually means babysitting **4 to 6 separate Python, PyTorch, ONNX Runtime, Node.js, and `ffmpeg` daemons** eating **`3.3 to 3.6 GiB` of RAM** forever, or paying per-minute cloud voice APIs.

**`llama-voice.cpp` replaces the entire voice stack with ONE `3.3 MB` pure C++20 server binary (`2.4 MB` CLI, stripped)**: **zero Python, zero PyTorch, zero ONNX Runtime, zero Node.js, zero `ffmpeg`, and zero subprocesses** in the hot path, built on the same portable **`ggml-vulkan` / `ggml-cuda` / `ggml-metal`** and **AVX-512/AVX2/NEON** foundation as sister project [`ArifiLabs/llama.cpp`](https://github.com/ArifiLabs/llama.cpp).

- **13 Native Neural AI Engines + 5 Zero-VRAM Acoustic DSP Engines** in one single-PID daemon: TTS (`Kokoro-82M` 54 voices, `Reverb-TTS` voice cloning, `Kale-TTS Nano` 118.5x RT), STT (`Moonshine` Tree-KV Beam + Dynamic Hotwords, 99-language `Whisper`), Speech Enhancement (`Ceva-IP DPDFNet` 8/16/48 kHz HR, `Inworld Voice Isolator`), `Silero VAD v5/v6.3` (`1,819x RT`), `Wespeaker` Guided Voice ID & Diarization, `openWakeWord` (`553x RT` silence), multi-turn `Sidechat`, `LFM3-Omni`, plus native **AEC-RES (40 dB)**, **Multi-Mic GSC Beamformer (24.8 dB)**, **Online WPE Dereverb (8.8 dB)**, **MMSE-LSA (654x RT)**, **Speech-Gated AGC**, and a **Zero-Python GGUF Quantizer (`--quantize`)**.
- **Built-In 5-Tab Web Voice Console (`GET /`) + OpenAI HTTP/WS + Multi-Port Home Assistant Wyoming**: Pull pre-converted MIT/Apache-2.0 GGUFs directly from [Hugging Face](https://huggingface.co/angeloarifi/llama-voice-gguf) via `--download starter-pack` (pure C++20 SHA-256), enroll family Voice IDs, clone voices in 1 click, chat live with barge-in, and inspect real-time wake/AEC/denoise telemetry in your browser.
- **Radically Transparent Footprint**: Full 8-engine always-hot smart-home hub runs at **`163 to 191 MiB` steady Host RAM (`VmRSS`)** with only **`29 to 52 MiB` private anonymous RAM (`PssAnon`/`RssAnon`)**, **`91 to 99 MiB` shared GPU scratch** across all 5 GPU engines, and **`~3 to 5%` of 1 CPU core** for 24/7 wake + denoising. With `--idle-sleep-s`, GPU VRAM drops cleanly to **`0 MB`** while CPU engines stay hot 24/7 (`~130 to 160 MiB` Host `VmRSS`, `~25 MiB` anon).

---

## What's New in `v0.4.3` (Major Release)

1. **Root RAM & GPU Scratch Reduction (`-88.6%` Private Anon RAM):** Added `mallopt(128 KB)` heap discipline, cross-platform RAII `mmap` for read-only CPU weights (`Sidechat`, `Kale-Nano`, `openWakeWord`), `--lazy-kokoro` metadata-only indexing (`0` idle RAM/VRAM for 54 voices), and ONE shared serialized GPU `ggml_gallocr_t` (`90.7 to 99.1 MiB` flat across all 5 GPU engines). Steady Host RAM (`VmRSS`) dropped from `447.5 MiB` (`v0.4.2`) to **`163.0 MiB` boot / `187 to 191 MiB` live streaming** (`29.3 MiB` boot / `52 MiB` live private anon RAM; startup peak `VmHWM` cut from `654 to 922 MiB` down to `521 to 522 MiB`).
2. **Zero-KV-Copy Moonshine Tree-KV Beam Search & Dynamic Hotword Shallow Fusion (`-28.6%` Noisy Domain WER, `0` Hardcoded Words):** Prefix-shared Tree-KV beam search (`--stt-beam-size 1..6`, `0` extra VRAM) paired with exact refund-on-abort Prefix-Trie shallow fusion (`--stt-hotwords`, `--stt-hotwords-file` with live `mtime` auto-reload, HTTP `hotwords`/`prompt`). Cuts `-3/-6 dB` kitchen-fan domain WER from `26.34%` greedy -> `24.73%` pure beam -> **`18.82%` with dynamic hotwords (`-7.52%` abs / `-28.6%` relative)** with **`0/9` negative hallucinations**.
3. **5 New Zero-VRAM Native Acoustic DSP Engines:** Software **AEC + 257-bin Spectral RES** (`40.0 dB` nonlinear Bluetooth ERLE, online `0 to 1000 ms` GCC-PHAT auto-delay & live drift re-lock), **Multi-Mic GSC Beamformer + DOA** (`24.8 dB` 4-mic / `22.4 dB` 2-mic off-axis TV suppression at `511 to 989x RT`), **Online RLS-WPE Dereverberation** (`274x RT`, `8.8 dB` tail drop), **Martin + Ephraim-Malah `MMSE-LSA`** (`654x RT`, `11.6 dB` fan drop), and **Speech-Gated AGC** (`32,479x RT`).
4. **`97/116` (`83.6%`) Speaker-Agnostic Hard Wakes with `0/81` (`0.00%`) False Accepts:** Dual-path `DPDFNet8` + `AGC`, Stage-1B VAD phonetic spotter (arbitrary untrained custom wake phrases), keyword-protected cached GPU Neyman-Pearson LLR, `15/12 dB` STFT floor recovery, Silero-VAD fallback crop (`40%` recall even at `-6 dB` kitchen fan!), `--wake-verify-strong` (`0/30` TV, `0/24` noisy TV, `0/13` std homophones, `0/14` noisy homophones, `2/2` self-voice hard-block), peak-settle one-breath handoff fix, and Smart Zero-Wake Follow-Up Mode (`--wake-followup-s`).
5. **Major SIMD & GPU Kernel Speedups Across Every Engine:**
   - **`Silero VAD v5 & v6.3`:** **`8.18x` faster** (`207x -> 1,819x RT`, `0.018 ms/chunk`, exact 5-decimal parity) + `.safetensors` `v6.3` converter.
   - **`openWakeWord`:** Hardware `AVX-512 BF16` + O(1) circular audio ring + exact silence-embedding cache (**`553x RT` silence**, **`137x RT` active**, `-44.3%` dual-branch CPU).
   - **`DPDFNet8 OPT4` + Portable SIMD:** **`35.3x RT`** (`+26%` over `v0.4.2`, `r=0.999998`, `54.8 dB`) + `AVX2-P16` / `NEON-SDOT` / runtime `AVX-512` dispatch + `--audio-filter-adaptive` (`-10.5%` WER @ `-6 dB` fan).
   - **Wyoming Native Server-Side VAD + Semantic Smart-EOS:** Advertises `requires_external_vad: false` (eliminating premature client cutoffs) and uses non-destructive `Moonshine::stream_peek()` to cut complete turn latency by **`-342 to -351 ms`** (`~915 -> 551 to 584 ms`) while patiently waiting on mid-sentence pauses.
   - **TTS, Cloning & Quantizer:** `Reverb-TTS` load-time fused `QKV` + `Gate+Up` (`399.8 ms` short, `#0` cold stall `610 -> 301 ms`), exact FIR-halo streaming `HiggsDAC` (`67.87 dB` F32 / `45.35 dB` F16, **`-394 to -439 ms` HTTP streaming TTFA**), `Kokoro-82M` algebraic bias folding (**`14.6x RT`, `257 ms` TTFA**), `Kale-TTS Nano` **`118.5x RT` (`31.9 ms`)**, `Whisper` fused QKV (**`70x RT` short / `290x RT` long**), `Wespeaker` F16 LC-GEMM (**`98.2x RT`**), `Higgs Encoder` **`16.7x` SIMD RVQ** + 1-click Browser Voice Cloning (`0` idle VRAM), and native zero-Python `--quantize`.

<p align="center">
  <img src="./docs/assets/arifi-llamavoice-x-card.png" alt="ArifiLabs llama-voice.cpp v0.4.3 Verified Evolution and Scorecard" width="100%" />
</p>

---

## Release Evolution: From Beginning to `v0.4.3` (Quiet SER7 Receipts)

Every number below is measured on the exact same machine (**Beelink SER7**: AMD Ryzen 7 7840HS 8C/16T AVX-512 + AMD Radeon 780M RDNA3 iGPU, Mesa RADV `wave64`, Linux x64):

| Metric | Beginning (Legacy Stack: 4-5 Python/PyTorch/ORT/Node/`ffmpeg` Daemons) | First Release (`v0.1.0`) | Previous Release (`v0.4.2`) | Current Release (`v0.4.3`) | Net Improvement |
|---|---|---|---|---|---|
| **Processes & Runtime** | 4-5 daemons + Python + Node + `ffmpeg` | 1 PID (`711 KB`, 4 engines) | 1 PID (`2.4 MB`, 13 engines) | **1 PID (`3.3 MB` srv / `2.4 MB` CLI, 13 neural + 5 DSP)** | Zero Python, zero subprocesses |
| **Always-Hot Host RAM (`VmRSS`)** | `3,267 MiB` ready (`3,591 MiB` peak) | `471 MiB` (`706 MiB` peak) | `447.5 MiB` (`654-922 MiB` peak) | **`163 MiB` boot / `187-191 MiB` live (`521 MiB` peak)** | **`17 to 20x` less Host RAM vs legacy (`-58%` vs `v0.4.2`)** |
| **Private Anon Host RAM (`PssAnon`)** | `~3,000+ MiB` | `~350 MiB` | `~256 MiB` | **`29.3 MiB` boot / `52 MiB` live** | **`-88.6%` private anon RAM vs `rc13`** |
| **GPU VRAM & Shared Scratch** | `3.07 GiB` pinned forever | `0 MB` idle (`--idle-sleep-s`) | `~300-400 MiB` separate scratch (`0 MB` idle) | **`90.7-99.1 MiB` shared scratch (`0 MB` idle)** | **`3 to 4x` less scratch VRAM, `0 MB` idle VRAM** |
| **24/7 Always-On Wake CPU (1 Core)** | `~15-20%` (TFLite + Python) | N/A | `~9.0-9.7%` (with neural wake) | **`~3 to 5%`** (`DPDFNet8 OPT4` + `OWW` silence cache) | **`~2x` lower 24/7 CPU vs `v0.4.2`** |
| **Silero VAD Speed (`0` GPU VRAM)** | Python ORT | N/A | `207-211x RT` (`v5`, `0.151 ms`) | **`1,810-1,819x RT` (`v5` & `v6.3`, `0.018 ms`)** | **`8.18x` faster vs `v0.4.2`** |
| **openWakeWord Speed (`0` GPU VRAM)** | `14.7x RT` (Python TFLite) | N/A | `50x RT` (`1.6 ms/chunk`) | **`137x RT` active (`BF16`) / `553x RT` silence** | **`2.7x` active / `11x` silence vs `v0.4.2`** |
| **DPDFNet8 16 kHz (`0` GPU VRAM)** | `4.2x RT` (ORT 1.32.0 1T) | N/A | `27.8x RT` (`6.74x` vs ORT) | **`35.0-35.4x RT`** (`OPT4`, `r=0.999998`) | **`8.4x` vs ORT (`+26%` vs `v0.4.2`)** |
| **Hard Speaker-Agnostic Wakes (116)** | Stage-1 only (heavy fan drop) | N/A | `~42%` (`37/88` pre-AGC) | **`97/116 (83.6%)`, `40%` @ `-6 dB` fan, `0/81` FA** | **`+26%` rel vs `rc12`, strict `0.00%` FA** |
| **Noisy STT WER (`-3/-6 dB` Fan)** | `26.3%` raw / `26.34%` greedy | N/A | `4.6%` mild / `26.3%` `-6 dB` raw | **`15.8%` adaptive (`-6 dB`) / `18.82%` hotword beam** | **`-10.5%` abs adaptive / `-28.6%` rel hotword beam** |
| **Moonshine EOS & Wyoming Turn** | `128-596 ms` batch + `800 ms` VAD | `113-409 ms` | `63.7-67.8 ms` EOS (`~915 ms` turn) | **`49.1 ms` EOS + `551-584 ms` Smart-EOS turn** | **`-342 to -351 ms` faster turn-taking** |
| **Reverb-TTS + HiggsDAC Cloning** | `1,525 ms` (`2.7x RT`), `1,840 ms` TTFA | `612 ms` (`6.8x RT`) | `612 ms` (`323 ms` prog / `943 ms` long) | **`399.8 ms` short**, **`503-548 ms` FIR-halo TTFA** | **`3.8x` faster vs PyTorch (`-439 ms` stream TTFA)** |
| **Kokoro-82M TTS (54 Voices)** | `603 ms` ORT CPU (EN-only) | N/A | `286 ms` (`10.1x RT`, `373 ms` TTFA) | **`14.1-14.6x RT`, `257-270 ms` TTFA**, `--lazy-kokoro` | **`+40%` faster, `-103 ms` TTFA vs `v0.4.2`** |
| **Kale-TTS Nano (`0` GPU VRAM)** | `238.6 ms` (ORT + Node.js) | `44.3 ms` (`89x RT`) | `40.0-44.3 ms` (`89-99x RT`) | **`31.9-34.7 ms` (`113-118.5x RT`)** | **`7.5x` faster vs ORT+Node (`1.28x` vs `v0.4.2`)** |
| **Whisper STT (`Q5_0` / `Q8_0` Long)** | Python PyTorch | N/A | `57.4 ms` (`59x RT`) / `145.7 ms` (`239x`) | **`48.5-49.6 ms` (`70x RT`) / `120.1 ms` (`290x`)** | **`1.16-1.24x` faster vs `v0.4.2`, `0.00%` WER** |
| **Wespeaker Speaker ID** | Python ORT | N/A | `48.5-51.0 ms` (`69x RT`) | **`31.9-38.9 ms` (`98.2x RT`)** | **`1.44-1.60x` faster vs `v0.4.2`** |
| **Native Verification Suite** | None | `8/8` ctest | `21/21` ctest | **`28/28` ctest** (Linux + Windows + macOS) | 100% green across 3 OSes |

---

## Transparent Memory, VRAM, CPU & Binary Footprint

We never conflate **GPU VRAM** with **Host CPU RAM (`VmRSS`)** or **Private Anonymous RAM (`PssAnon`/`RssAnon`)**. Here are exact Linux `/proc/<pid>/status` and Vulkan measurements on SER7 (`v0.4.3`, stripped binaries: **`3.3 MB` server**, **`2.4 MB` CLI**):

| Deployment Mode / Component | GPU VRAM | Steady Host RAM (`VmRSS`) | Private Anon RAM (`PssAnon`/`RssAnon`) | Startup Peak (`VmHWM`) | 24/7 Idle Wake CPU | Notes |
|---|---:|---:|---:|---:|---:|---|
| **CPU-Only / Always-On Engines** (`DPDFNet8`, `Silero VAD v5/v6.3`, `openWakeWord`, `AEC`, `Beamformer`, `Dereverb`, `MMSE-LSA`, `AGC`, `Kale-TTS`) | **`0 MB`** | **`~35-75 MiB`** (includes `mmap` GGUFs) | **`~15-30 MiB`** | `~85-120 MiB` | **`~3-5%` of 1 core** | Never allocates GPU VRAM; leaves 100% of GPU memory for your local LLM. |
| **Unified Server (`--idle-sleep-s 300`, Idle)** | **`0 MB`** | **`~130-160 MiB`** | **`~25-30 MiB`** | `~522 MiB` (brief boot) | **`~3-5%` of 1 core** | GPU weights evict to `0 MB` VRAM after idle timeout; read-only `mmap` GGUFs and driver libs remain in clean `VmRSS`; per-engine lazy GPU wake takes `196 ms`. |
| **Full 8-Engine Smart-Home Hub (`--idle-sleep-s 0 --lazy-kokoro`, Always-Hot)** | **`~0.9-1.0 GB`** (`91-99 MiB` shared scratch) | **`163 MiB` boot / `187-191 MiB` live** | **`29.3 MiB` boot / `52 MiB` live** | **`521-522 MiB`** | **`~3-5%` of 1 core** | Keeps `Reverb Q8_0`, `HiggsDAC F16`, `Moonshine Q5_0`, and `WeSpeaker F16` hot on GPU sharing ONE `gallocr` scratch buffer; all 54 Kokoro voices stay indexed at `0 MB` idle RAM/VRAM until requested. |

---

## Complete Feature & Capabilities Matrix (`v0.4.3`)

### 13 Native Neural Audio Engines (Zero Python, Zero ORT, Zero `ffmpeg`)

| Role | Engine / Architecture | Compute Target | Verified SER7 Speed & Quality | Key Capabilities |
|---|---|---|---|---|
| **Multilingual Studio TTS** | **`Kokoro-82M`** (`216 MiB` F16 / `154 MiB` Q5_0) | Vulkan / CUDA / Metal / CPU | **`14.1-14.6x RT`**, **`257-270 ms` TTFA**, `0.00%` EN/FR/ES WER | 54 voices (9 langs), pure C++20 EN/FR/ES/IT/PT-BR G2P, clause streaming, `--lazy-kokoro` (`0` idle RAM/VRAM). |
| **Studio Voice Cloning TTS** | **`Reverb-TTS`** (24L Qwen3, `Q8_0`/`Q5_0`/`F16`) | Vulkan / CUDA / Metal / CPU | **`399.8 ms` short** (fused QKV), `#0` cold `301 ms`, `0.00%` WER | Zero-shot multi-speaker voice cloning, 3-bucket warmup, in-place KV cache, GPU sampler, exact early-stop. |
| **24 kHz Neural Vocoder** | **`Higgs Audio V2 DAC`** (`F32`/`F16`) | Vulkan / CUDA / Metal / CPU | **`33.3x RT`** (`F16`), **`-439 ms` streaming TTFA** | Zero-transpose LC-GEMM + exact FIR-halo chunked streaming (`67.87 dB` F32 / `45.35 dB` F16, zero clicks). |
| **Native Voice Cloner** | **`Higgs Audio V2 Encoder`** (`316 MiB` F16) | Vulkan / CUDA / Metal / CPU | **`904.6 ms`** (9.44 s ref), **`16.7x` SIMD RVQ** | Zero-Python WAV -> `.voice` enrollment, auto-STT, live HTTP & 1-click browser cloning (`0` idle VRAM). |
| **Instant Smart-Home TTS** | **`Kale-TTS Nano`** (`22.6 MiB` single GGUF) | CPU AVX-512/AVX2/NEON (`0` VRAM) | **`31.9-34.7 ms` (`113-118.5x RT`)**, `0.00%` WER | 10 US/UK voices + CMUdict + neural KG2P in 1 file; `18.5 ms` WS TTFA; never touches GPU VRAM. |
| **Streaming Domain STT** | **`Moonshine Streaming`** (`Q5_0` `200 MiB` / `Q8_0`) | Vulkan / CUDA / Metal / CPU | **`49.1 ms` short EOS**, **`-28.6%` noisy domain WER** | Fused streaming encoder, cached decoder, **Tree-KV Beam Search**, **Refund-on-Abort Hotwords** (live `mtime` reload), cached GPU LLR. |
| **99-Language & Long STT** | **`OpenAI Whisper`** (`F16`/`Q8_0`/`Q5_0`) | Vulkan / CUDA / Metal / CPU | **`48.5 ms` Q5 (`70x RT`)**, **`120.1 ms` long (`290x RT`)** | Fused QKV, mixed-radix `400=16x5x5` FFT, `>30 s` VAD chunking, SRT/VTT/verbose_json, `0.00%` WER. |
| **48 kHz / 16 kHz Denoiser** | **`Ceva-IP DPDFNet`** (`2.4-4.2 MiB` Apache-2.0) | CPU Pack16 VNNI512/AVX2/NEON (`0` VRAM) | **`184x` / `76x` / `35.3x RT`** (`7.44x` vs ORT) | 8/16/48 kHz HR studio audio, `131-134 dB` F32 parity, `--audio-filter-adaptive` (`-10.5%` WER @ `-6 dB`), `POST /v1/audio/denoise`. |
| **O(1) Streaming Denoiser** | **`Inworld Voice Isolator v1`** (`realtime.gguf`) | Vulkan / CUDA / Metal / CPU | **`93.1 ms` O(1) EOS**, `r=1.000000`, `169.3 dB` SNR | Incremental CoopMat1 streaming noise suppressor, `36.1x` lower latency than legacy worker. |
| **Neural Voice Activity** | **`Silero VAD v5 & v6.3`** (`1.18 MiB`) | CPU SIMD (`0` VRAM) | **`1,819x RT` (`0.018 ms/chunk`)**, exact 5-dec parity | Zero noise false barge-in, powers Wyoming server-side VAD (`requires_external_vad: false`) & Smart-EOS. |
| **Speaker ID & Diarization** | **`Wespeaker ResNet34-LM`** (`12.7 MiB` F16) | Vulkan / CUDA / Metal / CPU | **`31.9-38.9 ms` (`98.2x RT`)**, `cos=0.999994` | 5-step Guided Voice Enrollment, impostor margin gate, diarization (`?diarize=true`), TTS self-voice hard-block. |
| **Always-On Wake Word** | **`openWakeWord`** (`4.71 MiB` GGUF) | CPU AVX-512 BF16/AVX2/NEON (`0` VRAM) | **`137x RT` active / `553x RT` silence** | O(1) circular ring, exact silence cache, dual-path `DPDFNet8` + `AGC`, custom untrained phrases, **`97/116` hard wakes & `0/81` FA**. |
| **Chatter-Gate & Omni** | **`Sidechat`** (`37.3 MiB`) + **`LFM3-Omni`** (`117 MiB`) | CPU (`0` VRAM) + GPU | **`12.9 ms`** multi-turn gate · **`15.0 ms` (`280x RT`)** omni | Multi-turn conversational follow-up filtering (`resp=0.9999` vs `0.0002` side chatter) + selective audio-only `mmproj` loader. |

### 5 Native Zero-VRAM Acoustic DSP Engines + Native Tooling & Protocols

| Capability | Details & Verified SER7 Numbers |
|---|---|
| **Software AEC + Spectral RES** | Partitioned-block frequency-domain NLMS (`PBFDAF`) with dual shadow/main filters, online `0-1000 ms` `GCC-PHAT` bulk-delay auto-lock & live BT drift re-lock, 257-bin Coherence/Wiener `AEC-RES` (**`40.0 dB` nonlinear ERLE**, barge-in `corr=0.944`), unified HTTP/WS/Wyoming playback tap (`POST /v1/audio/aec`, `GET /v1/aec/status`). |
| **Multi-Mic GSC Beamformer** | Pure C++20 Steered Delay-and-Sum + Griffiths-Jim Blocking Matrix + Complex NLMS GSC (`2-8` ch linear/circular) + 4x GCC-PHAT DOA (`0.0-3.7 deg`): **`24.8 dB`** 4-mic / **`22.4 dB`** 2-mic off-axis TV suppression at **`511-989x RT`** (`POST /v1/audio/beamform`, live multi-ch Wyoming). |
| **Online RLS-WPE Dereverb** | Causal 257-bin STFT Online RLS-WPE + Lebart Wiener tail suppressor (**`274.4x RT`**, `0` GPU VRAM, **`6.64-8.82 dB`** `RT60=0.70 s` late-tail drop, `0.00e+00` streaming parity, `POST /v1/audio/dereverb`). |
| **Pure-Physics `MMSE-LSA`** | Martin Minimum Statistics + Ephraim-Malah log-spectral amplitude suppressor (**`654.4x RT`**, `0` GPU VRAM, **`11.63 dB`** stationary fan drop, `-42 dBFS` whisper `corr=0.99991`, `POST /v1/audio/mmse`). |
| **Speech-Gated AGC** | Causal dB-domain post-`DPDFNet` AGC (**`32,479x RT`**, `0` GPU VRAM, `+15 dB` far-field speech lift with strict `0.00 dB` silence floor). |
| **Native Zero-Python `--quantize`** | Quantizes GGUFs locally (`q8_0`, `q6_k`, `q5_0`, `q5_k`, `q4_k`, `q4_0`, `f16`) with automatic K-quant fallback and lossless voice-table compaction (`Reverb -60%`, `Moonshine -29%`, `Kokoro -29%`). |
| **Zero-Dep Audio Codecs** | Pure C++20 RFC 9639 lossless FLAC encoder (`2.36x`, `max_err=0`), FLAC/MP3/Ogg-Opus/WAV decode & encode (`0.00%` Whisper round-trip WER, zero `ffmpeg`). |
| **Embedded 5-Tab Web Console (`GET /`)** | Single-file zero-dependency UI: (1) 5-Step Guided Voice ID Training, (2) Live Full-Duplex Voice Chat with `Smart-EOS` & `--llm-url` SSE bridge, (3) 69+ Voice TTS Studio & 1-Click Live Voice Cloning, (4) Transcribe & Diarize, (5) Denoise / AEC / Live Wake Diagnostics Lab. |
| **Protocols & Zero-Wake Follow-Up** | OpenAI HTTP (`/v1/audio/*`), RFC 6455 `/v1/realtime` WebSocket (`210.3 ms` V2V TTFA), repeatable Multi-Port Home Assistant Wyoming (`--wyoming-bind`), Native Server-Side VAD + Semantic Smart-EOS (`-351 ms`), Smart Zero-Wake Follow-Up (`--wake-followup-s`), atomic `GET /v1/voice/context`. |

---

## Meet the Llama Siblings (Brain + Voice on One Mini-PC)

<p align="center">
  <img src="./docs/assets/llama-siblings-duo.png" alt="ArifiLabs Brother Llama (llama.cpp) and Sister Llama (llama-voice.cpp)" width="420" />
</p>

- **Brother Llama ([`ArifiLabs/llama.cpp`](https://github.com/ArifiLabs/llama.cpp))** is the **thinking brain**, running 4B to 763B LLMs up to 1M context on portable Vulkan.
- **Sister Llama (`ArifiLabs/llama-voice.cpp`)** is the **ears and voice**, hosting 13 neural engines + 5 zero-VRAM acoustic DSP engines + a 5-tab Web Voice Console in one `3.3 MB` binary.
- Together, they turn a single consumer AMD mini-PC (like a Radeon 780M / 890M box) into a completely private, zero-cloud Jarvis or Home Assistant hub sharing tuned `ggml-vulkan` kernels and polite GPU memory management.

---

## Us vs. Legacy & Cloud Voice Stacks

| Alternative | Typical Cost / Pain Point | `ArifiLabs/llama-voice.cpp v0.4.3` |
|---|---|---|
| **Python + PyTorch TTS + `ffmpeg`** | `~3.0 GiB` RAM, `1.5-3.8 s` latency, spawns `ffmpeg` per call, `3 s` startup | **`163-191 MiB` unified hub `VmRSS`**, **`399.8 ms` Reverb / `257 ms` Kokoro TTFA (54 voices)**, **`0.7 ms`** in-process DSP |
| **ONNX Runtime + Node.js Fast TTS** | `~477 MiB` RAM + `200 ms` Node.js subprocess overhead per sentence | **`~35-75 MiB` CPU-only (`0 MB` GPU VRAM)**, **`31.9-34.7 ms`** E2E (**`7.5x` faster**), **`18.5 ms` WS TTFA**, `22.6 MiB` GGUF |
| **Multi-Container Home Assistant Stacks** | 4-5 containers (`Piper`/`Kokoro` + `Whisper` + `openWakeWord` + `Sidechat` + denoiser) = `3.3-3.6 GiB` RAM | **1 PID (`3.3 MB` binary)** + 5-Tab Web Console + **AEC/Beamformer/Dereverb + `97/116` wake (`0/81` FA)** at **`163-191 MiB` `VmRSS`** (`29-52 MiB` anon, `0 MB` idle GPU VRAM) |
| **Cloud Voice APIs** *(ElevenLabs, OpenAI, Deepgram)* | Per-character/minute billing, `300-900 ms` network round-trip, household audio leaves home | **`$0` forever**, `32 ms` CPU / `210 ms` V2V TTFA, **99-lang Whisper + Moonshine Tree-KV Beam + Voice ID**, **100% offline & private** |

---

## Copy-Paste Launch Recipes

For full hardware-agnostic recipes across CPU-only boxes (N100, Raspberry Pi 5, laptops), AMD/Intel Vulkan mini-PCs, Apple Silicon Metal Macs, and NVIDIA CUDA GPUs, see **[`docs/RECIPES.md`](./docs/RECIPES.md)**.

### 0. Zero-Python 2-Command Quickstart (Download Pack + Built-In `--profile`)
```bash
# 1. Pull non-redundant MIT/Apache-2.0 GGUFs directly from Hugging Face (SHA-256 verified, zero Python!)
./build/llama-voice-cli --download smart-home-pack --models-dir models
#    (CPU-only / no-GPU box? Use: --download smart-home-cpu-pack)
#    (Offline dictation / meetings? Use: --download dictation-pack or dictation-lite-pack)

# 2. Launch with one built-in profile (auto-detects CPU threads + tuned defaults; any flag can still be overridden)
./build/llama-voice-server --profile smart-home --models-dir models
#    Other built-in profiles: --profile smart-home-cpu | dictation | voice-chat | studio-denoise

# 3. Open http://127.0.0.1:10208/ in your browser, or run via Docker Compose:
LLAMA_VOICE_PROFILE=smart-home docker compose up -d
```

### 0b. Custom Explicit Flags (Starter Pack + Manual Overrides)
```bash
./build/llama-voice-cli --download starter-pack --models-dir models
./build/llama-voice-server \
  --kokoro models/kokoro-82m-f16.gguf --lazy-kokoro \
  --stt models/whisper-tiny-q5_0.gguf \
  --vad models/silero-vad-v5.gguf \
  --audio-filter-model models/dpdfnet2-q8_0.gguf --audio-filter-adaptive \
  --speaker-id models/wespeaker-resnet34-f16.gguf --speaker-dir ./speakers \
  --wake models/openwakeword.gguf --wake-denoise --wake-verify --wake-verify-strong \
  --aec-res \
  --http-port 10208 --wyoming-port 10207 --idle-sleep-s 300
```

### 1. Always-On Smart-Home Hub (Multi-Port Wyoming + Dynamic Hotword Beam + Adaptive Denoise + Follow-Up)
```bash
# Single 3.3 MB PID serving 5 ports with live-reloaded domain hotwords (0 hardcoded words in engine!)
./build/llama-voice-server \
  --reverb models/reverb-tts-q8_0.gguf --dac models/higgs-dac-decoder-f16.gguf \
  --clone-encoder models/higgs-codec-encoder-f16.gguf --voices-dir ./voices \
  --kale models/kale-nano.gguf --kokoro models/kokoro-82m-f16.gguf --lazy-kokoro \
  --stt /path/to/moonshine-q5_0.gguf --stt-beam-size 3 --stt-hotwords-file ./hotwords.txt \
  --vad models/silero-vad-v5.gguf \
  --audio-filter-model models/dpdfnet8-q8_0.gguf --audio-filter-adaptive \
  --speaker-id models/wespeaker-resnet34-f16.gguf --speaker-dir ./speakers \
  --chatter-gate-model models/sidechat.gguf \
  --wake models/openwakeword.gguf --wake-denoise --wake-vad-spotter --wake-verify --wake-verify-strong \
  --wake-followup-s 7.0 --wake-preroll-ms 600 --aec-res --beamform \
  --wyoming-bind kale=127.0.0.1:10206 --wyoming-bind reverb=127.0.0.1:10207 \
  --wyoming-bind stt=127.0.0.1:10301  --wyoming-bind wake=127.0.0.1:10400 \
  --http-port 10208 --idle-sleep-s 300
```

### 2. Zero-Python Local Quantization, 48 kHz Denoise, AEC, Beamforming & Dereverb (CLI & HTTP)
```bash
# Quantize any supported GGUF natively without Python (q8_0, q6_k, q5_0, q5_k, q4_k, q4_0, f16)
./build/llama-voice-cli --quantize models/reverb-tts-f16.gguf models/reverb-tts-q5_0.gguf q5_0

# Moonshine Tree-KV Beam + Dynamic Hotwords via CLI or HTTP
./build/llama-voice-cli --stt models/moonshine-q5_0.gguf --stt-beam-size 3 --stt-hotwords "ecobee,chandelier,Dyson" --in mic.wav
curl -s http://127.0.0.1:10208/v1/audio/transcriptions -F "file=@mic.wav" -F "hotwords=ecobee,chandelier,Dyson"

# Denoise 48 kHz studio audio at 0 MB GPU VRAM (35.3x RT CPU)
./build/llama-voice-cli --download dpdfnet2-48khz-hr --models-dir models
./build/llama-voice-cli --denoise models/dpdfnet2-48khz-hr-q8_0.gguf --in noisy_48k.wav --out clean_48k.flac --attn-limit-db 12.0

# Zero-VRAM Acoustic DSP HTTP endpoints (AEC, Multi-Mic Beamformer, Online WPE Dereverb, MMSE-LSA)
curl -s "http://127.0.0.1:10208/v1/audio/beamform?angle=0&spacing_mm=50" -H "Content-Type: audio/wav" --data-binary @array4ch.wav -o clean.wav
curl -s "http://127.0.0.1:10208/v1/audio/dereverb?rt60=0.7"             -H "Content-Type: audio/wav" --data-binary @echo_room.wav -o dry.wav
```

### 3. Instant CPU TTS (`Kale-Nano` 118.5x RT), Multilingual `Kokoro-82M` (54 Voices), `Whisper` & Full-Duplex LLM Bridge
```bash
# Instant CPU TTS (32 ms, 0 MB GPU VRAM)
./build/llama-voice-cli --kale models/kale-nano.gguf --voice jack --text "All systems are online." --out reply.wav

# Multilingual Kokoro-82M (54 voices, EN/FR/ES/IT/PT-BR pure C++20 G2P)
./build/llama-voice-cli --kokoro models/kokoro-82m-f16.gguf --voice af_heart --text "Hello from Kokoro." --out reply.flac

# Long-form Whisper (>30s VAD-chunked, WAV/FLAC/MP3/Opus input) + Speaker Diarization
./build/llama-voice-cli --whisper models/whisper-tiny-q5_0.gguf --speaker-id models/wespeaker-resnet34-f16.gguf --diarize --srt --in meeting.flac

# Full-duplex Voice-to-Voice assistant bridging /v1/realtime directly to local llama.cpp (--llm-url)
./build/llama-voice-server \
  --kokoro models/kokoro-82m-f16.gguf --stt models/whisper-tiny-q5_0.gguf --vad models/silero-vad-v5.gguf \
  --speaker-id models/wespeaker-resnet34-f16.gguf --llm-url http://127.0.0.1:8080/v1 --llm-model default --http-port 8090
```

---

## Building & Installing (Linux Vulkan/CUDA, Windows Vulkan/Scoop, macOS Metal/Homebrew, Docker & Home Assistant)

```bash
git clone https://github.com/ArifiLabs/llama-voice.cpp.git
cd llama-voice.cpp

# Linux / Windows (Vulkan GPU - AMD, Intel & NVIDIA):
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_VOICE_VULKAN=ON
# NVIDIA CUDA (optional native cuBLAS/CUDA build):
# cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_VOICE_CUDA=ON -DLLAMA_VOICE_VULKAN=OFF
# macOS Apple Silicon (Metal GPU - enabled automatically on Apple):
# cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_VOICE_METAL=ON

cmake --build build -j$(nproc)

# Run all 28 native parity, DSP, AEC, AGC, Beamformer, Dereverb, MMSE-LSA, Quantize, EOS, Codec, TTS, STT, VAD, SpeakerID, Wake & WS suites
ctest --test-dir build --output-on-failure
```

- **Prebuilt Binaries:** **Linux x64 Vulkan** `.tar.gz`, **Windows x64 Vulkan** `.zip`, and **macOS `arm64` Apple Silicon Metal** `.tar.gz` on the [Releases page](https://github.com/ArifiLabs/llama-voice.cpp/releases).
- **Pre-Converted Open-License GGUFs:** [`huggingface.co/angeloarifi/llama-voice-gguf`](https://huggingface.co/angeloarifi/llama-voice-gguf) (`llama-voice-cli --download starter-pack`).
- **Turnkey Packages:** [`Dockerfile`](./Dockerfile) / [`Dockerfile.cuda`](./Dockerfile.cuda) / [`docker-compose.yml`](./docker-compose.yml) · **Home Assistant Add-on** ([`addon/`](./addon/DOCS.md)) · **Homebrew** ([`packaging/homebrew/llama-voice.rb`](./packaging/homebrew/llama-voice.rb)) · **Scoop** ([`packaging/scoop/llama-voice.json`](./packaging/scoop/llama-voice.json)). See [`CHANGELOG.md`](./CHANGELOG.md) for full release notes.

---

## Engineering Docs & Verified Receipts

- **[R-031 `v0.4.3-rc16`: Tree-KV Beam Search, Refund-on-Abort Dynamic Hotwords (`-28.6%` WER) & Silero-VAD Wake Crop (`97/116`, `0/81` FA)](./docs/receipts/2026-12-08-v0.4.3-rc16-tree-beam-hotwords-vad-crop-report.md)**
- **[R-030 `v0.4.3-rc15`: `-88.6%` Anon RAM & Shared GPU Scratch, `DPDFNet8 OPT4` (`35.3x RT`), `openWakeWord` Silence Cache, `--audio-filter-adaptive` & FIR-Halo Streaming `HiggsDAC`](./docs/receipts/2026-12-07-v0.4.3-rc15-footprint-dpdf8-opt4-silence-wake-tts-report.md)**
- **[R-029 `v0.4.3-rc14`: `AVX-512 BF16` `openWakeWord`, `DPDFNet8 OPT3`, `--lazy-kokoro` & Keyword-Protected LLR](./docs/receipts/2026-12-07-v0.4.3-rc14-bf16-wake-lazy-ram-kwllr-report.md)**
- **[R-028 `v0.4.3-rc13`: `Silero VAD` `8.18x` (`1,819x RT`), `DPDFNet8 OPT2`, Pure-Physics `MMSE-LSA` & Cached GPU LLR](./docs/receipts/2026-12-07-v0.4.3-rc13-simd-mmse-llr-wake-report.md)**
- **[R-027 `v0.4.3-rc12`: Wyoming Adaptive Semantic Smart-EOS (`-351 ms`), Moonshine Warmup & Online WPE Dereverb](./docs/receipts/2026-12-07-v0.4.3-rc12-smart-eos-warmup-dereverb-wake-report.md)**
- **[R-025 `v0.4.3-rc10`: Stage-1B Custom Wake Phrases, `AEC-RES` (`40 dB`) & Multi-Mic GSC Beamformer (`24.8 dB`)](./docs/receipts/2026-12-07-v0.4.3-rc10-vad-spotter-aec-res-beamformer-report.md)**
- **[R-016 `v0.4.3-rc1`: Always-On `DPDFNet` Wake, Software `AEC`, Portable `Pack16` SIMD & Native `--quantize`](./docs/receipts/2026-12-07-v0.4.3-rc1-wake-aec-quant-report.md)**
- **[R-015 `v0.4.2`: Native `Ceva-IP/DPDFNet` 8/16/48 kHz HR & Coupled Streaming Report](./docs/receipts/2026-12-07-v0.4.2-dpdfnet-benchmark-report.md)**
- **[R-012 `v0.4.0` Report](./docs/receipts/2026-12-06-v0.4.0-benchmark-report.md)** · **[R-011 `v0.3.0` Report](./docs/receipts/2026-12-06-v0.3.0-benchmark-report.md)** · **[R-008..R-010 `v0.2.0` Report](./docs/receipts/2026-12-06-v0.2.0-benchmark-report.md)** · **[R-007 `v0.1.0` Baseline A/B Report](./docs/receipts/2026-12-05-ab-benchmark-report.md)**
- **[Turnkey Hardware-Agnostic Recipes & Profiles (`docs/RECIPES.md`)](./docs/RECIPES.md)** · **[Architecture Blueprint](./ARCHITECTURE.md)** · **[Tooling & Benchmarking Methodology](./docs/TOOLING-AND-METHODOLOGY.md)**

---

## License & Credits

MIT License (see [`LICENSE`](./LICENSE)). Built on top of [`ggml`](https://github.com/ggml-org/ggml) and ArifiLabs' portable `ggml-vulkan` RDNA3 optimizations from [`ArifiLabs/llama.cpp`](https://github.com/ArifiLabs/llama.cpp).
