#!/usr/bin/env python3
"""Deploy the ArifiLabs/llama-voice-showcase interactive Hugging Face Space (v0.7.0).

100% free HF Static Space serving an interactive dark-theme 48 kHz Audio A/B Listening Studio
(v0.7.0 Showcase Voices, Overtone 48 kHz Before/After, DPDFNet Natural Mode v3, Kokoro-82M),
3 Recommended Hardware Tiers Calculator (honest fdinfo CPU + GPU memory), all five 1600x900
v0.7.0 visual diagrams, and all 17 ArifiLabs/*-GGUF repository cards.

Run with huggingface-hub installed:
  python3 tools/deploy-hf-space.py
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path
from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent
SPACE_ID = "ArifiLabs/llama-voice-showcase"
COLLECTION_SLUG = "ArifiLabs/local-voice-ai-gguf-6b1a2267c1ca6f3c94fb4723"
V070_ASSETS = REPO_ROOT / "docs" / "assets" / "v070"
R2_BASE = "https://media.arifilabs.com/releases/2026-12-16-llamavoice-v0.7.0"

STATIC_README = """---
title: ArifiLabs llama-voice.cpp v0.7.0 Interactive Showcase
emoji: 🎙️
colorFrom: yellow
colorTo: gray
sdk: static
license: mit
pinned: true
short_description: 22 C++20/ggml voice AI engines, 48 kHz demos & 3 tiers
models:
  - ArifiLabs/Overtone-GGUF
  - ArifiLabs/VoxLock-GGUF
  - ArifiLabs/Nemotron-3-Diarization-GGUF
  - ArifiLabs/Qwen3-TTS-12Hz-GGUF
  - ArifiLabs/Breeze-TTS-2-GGUF
  - ArifiLabs/OmniVoice-GGUF
  - ArifiLabs/LavaSR-v2-GGUF
  - ArifiLabs/Srota-Turn-GGUF
  - ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF
  - ArifiLabs/Cohere-Transcribe-2.0-GGUF
  - ArifiLabs/Kokoro-82M-GGUF
  - ArifiLabs/DPDFNet-GGUF
  - ArifiLabs/WeSpeaker-ResNet34-LM-GGUF
  - ArifiLabs/Silero-VAD-v5-GGUF
  - ArifiLabs/openWakeWord-GGUF
  - ArifiLabs/Whisper-Tiny-GGUF
  - ArifiLabs/llama-voice-gguf
---

# ArifiLabs `llama-voice.cpp` v0.7.0 Interactive Showcase

Interactive showcase for **[ArifiLabs/llama-voice.cpp v0.7.0](https://github.com/ArifiLabs/llama-voice.cpp/releases/tag/v0.7.0)**: 22 native C++20/ggml neural audio engines plus 5 zero-VRAM acoustic DSP stages in one binary, organized into 3 hardware tiers, pinned to `ArifiLabs/llama.cpp v1.2.8-b13176`, with zero Python in the runtime hot path.
"""

STATIC_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ArifiLabs llama-voice.cpp v0.7.0 | Interactive Local Voice AI Showcase</title>
<style>
:root{--bg:#090c12;--card:#111622;--card2:#171d2c;--bdr:#243045;--txt:#f1f5f9;--mut:#94a3b8;--acc:#ff7a00;--acc2:#ffb347;--ok:#4ade80;--sky:#38bdf8;--pur:#c084fc;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;--sans:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font-family:var(--sans);line-height:1.5}
.wrap{max-width:1180px;margin:0 auto;padding:20px 18px 64px}
.hero{border-radius:16px;overflow:hidden;border:1px solid var(--bdr);margin-bottom:22px;background:#0b0f17}
.hero img{width:100%;display:block}
.hero-bar{padding:14px 20px;display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;background:var(--card)}
.btn{display:inline-block;background:var(--acc);color:#090c12;text-decoration:none;font-weight:700;padding:8px 15px;border-radius:9px;font-size:13px;border:none;cursor:pointer}
.btn:hover{background:var(--acc2)}
.btn.sec{background:var(--card2);color:var(--txt);border:1px solid var(--bdr)}
.btn.sec:hover{border-color:var(--acc)}
h2{margin:28px 0 8px;font-size:21px;letter-spacing:-.01em}
.sub{color:var(--mut);font-size:13.5px;margin:0 0 14px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
@media(max-width:860px){.grid2,.grid3{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--bdr);border-radius:14px;padding:18px}
.card h3{margin:0 0 6px;font-size:16px;color:var(--acc2)}
.pill{display:inline-block;font-family:var(--mono);font-size:11px;padding:3px 9px;border-radius:99px;border:1px solid var(--bdr);background:var(--bg);color:var(--mut);margin:0 6px 6px 0}
.pill.ok{color:var(--ok);border-color:rgba(74,222,128,.4)}
.pill.sky{color:var(--sky);border-color:rgba(56,189,248,.4)}
.pill.acc{color:var(--acc2);border-color:rgba(255,158,68,.45)}
.pill.pur{color:var(--pur);border-color:rgba(192,132,252,.45)}
.ab-row{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}
.ab-btn{flex:1;min-width:110px;padding:8px 10px;border-radius:10px;border:1px solid var(--bdr);background:var(--bg);color:var(--mut);font-weight:700;font-size:12.5px;cursor:pointer;transition:.15s}
.ab-btn.on{background:rgba(255,122,0,.16);color:var(--acc2);border-color:var(--acc)}
audio{width:100%;margin-top:8px}
.tier-tabs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
.tier-btn{padding:9px 14px;border-radius:10px;border:1px solid var(--bdr);background:var(--card2);color:var(--mut);font-weight:700;font-size:13px;cursor:pointer}
.tier-btn.on{background:rgba(74,222,128,.14);color:var(--ok);border-color:var(--ok)}
pre{background:#070a10;border:1px solid var(--bdr);border-radius:10px;padding:13px;font-family:var(--mono);font-size:12px;overflow-x:auto;color:#e2e8f0;margin:10px 0 0;white-space:pre-wrap}
.stat-big{font-family:var(--mono);font-size:24px;font-weight:800;color:var(--ok);margin:4px 0}
.diag-tabs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
.diag-box{border-radius:14px;overflow:hidden;border:1px solid var(--bdr);background:#0b0f17}
.diag-box img{width:100%;display:block}
.repo-card{display:block;text-decoration:none;color:inherit;background:var(--card);border:1px solid var(--bdr);border-radius:12px;padding:14px;transition:.15s}
.repo-card:hover{border-color:var(--acc);transform:translateY(-1px)}
.repo-card b{color:var(--txt);font-size:13.5px;display:block;margin-bottom:4px}
.repo-card span{color:var(--mut);font-size:12px;display:block}
.tag-new{display:inline-block;font-family:var(--mono);font-size:10px;padding:1px 6px;border-radius:6px;background:rgba(255,122,0,.2);color:var(--acc2);margin-left:5px;vertical-align:middle}
footer{margin-top:34px;padding-top:16px;border-top:1px solid var(--bdr);color:var(--mut);font-size:12px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <img src="assets/hero-banner.png" alt="ArifiLabs llama-voice.cpp v0.7.0 Release">
    <div class="hero-bar">
      <div>
        <span class="pill ok">v0.7.0 LIVE</span>
        <span class="pill acc">22 Neural + 5 DSP Engines</span>
        <span class="pill sky">41/41 Native &amp; Portable CTest</span>
        <span class="pill pur">Pinned llama.cpp v1.2.8-b13176</span>
        <span class="pill">Zero Python Runtime</span>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <a class="btn" href="https://huggingface.co/collections/ArifiLabs/local-voice-ai-gguf-6b1a2267c1ca6f3c94fb4723" target="_blank">All 17 GGUF Repos</a>
        <a class="btn sec" href="https://github.com/ArifiLabs/llama-voice.cpp/releases/tag/v0.7.0" target="_blank">GitHub v0.7.0</a>
        <a class="btn sec" href="https://arifilabs.com/llama-voice-cpp/" target="_blank">arifilabs.com</a>
      </div>
    </div>
  </div>

  <h2>1. Live 48 kHz Audio A/B Studio (Real Native C++20 Output)</h2>
  <p class="sub">Every clip below was rendered or restored locally by the shipped <code>v0.7.0</code> C++20 binary on a Beelink SER7 (AMD Radeon 780M iGPU) with zero Python, zero PyTorch, and zero cloud calls.</p>

  <div class="grid2">
    <div class="card">
      <h3>v0.7.0 Showcase Voices (48 kHz Studio, Acting &amp; 600+ Langs)</h3>
      <p class="sub">Hear Breeze-TTS-2 Dual-CFG acting + inline cues, OmniVoice Franglish, and Apache-2.0 Qwen3-TTS-12Hz streaming.</p>
      <div class="ab-row" id="v070Btns">
        <button class="ab-btn on" data-src="__AUDIO_01__" data-note="Atlas (13.8s, DNSMOS 3.13): Breeze-TTS-2 arifi-q4hq + Q8_0 BigVGAN + native LavaSR v2 48 kHz + StudioFxConfig::broadcast_narrator.">Atlas (Narrator)</button>
        <button class="ab-btn" data-src="__AUDIO_02__" data-note="Joker (12.2s, DNSMOS SIG 3.54): Breeze-TTS-2 arifi-q4hq Dual-CFG with inline (chuckle) cue and Q8_0 BigVGAN.">Joker (Acting)</button>
        <button class="ab-btn" data-src="__AUDIO_03__" data-note="Dimitri (13.0s, DNSMOS 3.41): OmniVoice Q5_0 (600+ languages, 16-step studio Franglish) + native LavaSR v2 48 kHz.">Dimitri (FR/EN)</button>
        <button class="ab-btn" data-src="__AUDIO_04__" data-note="Ryan (12.2s, DNSMOS 3.31): Engine #20 Qwen3-TTS-12Hz 1.7B (Apache-2.0, 2.18x RT Vulkan) + Overtone 48 kHz.">Qwen3-TTS (A2.0)</button>
      </div>
      <div id="v070Note" class="sub" style="margin:6px 0 4px">Atlas (13.8s, DNSMOS 3.13): Breeze-TTS-2 arifi-q4hq + Q8_0 BigVGAN + native LavaSR v2 48 kHz + StudioFxConfig::broadcast_narrator.</div>
      <audio id="v070Player" controls src="__AUDIO_01__"></audio>
    </div>

    <div class="card">
      <h3>Engine #22: Overtone Base Q8_0 48 kHz Restorer (35.2 MiB, Apache-2.0)</h3>
      <p class="sub">2-step flow-matching bandwidth extension running at 1.91x to 2.73x RT on Vulkan (-30.82% on v1.2.8 fused shaders, corr=1.000000 vs PyTorch FP32).</p>
      <div class="ab-row" id="ovtBtns">
        <button class="ab-btn on" data-src="__AUDIO_05A__" data-note="Before (11.2s): Kokoro-82M af_bella degraded to muffled 10 kHz / 3.6 kHz narrowband intercom (>8 kHz energy = -77.3 dB).">1. Before (Muffled 3.6 kHz)</button>
        <button class="ab-btn" data-src="__AUDIO_05B__" data-note="After (11.2s): Restored locally with Overtone Base Q8_0 (--overtone-pause-gate, 1.76x RT Vulkan; >8 kHz energy = -34.4 dB, +42.9 dB restored studio air).">2. After (Overtone 48 kHz)</button>
      </div>
      <div id="ovtNote" class="sub" style="margin:6px 0 4px">Before (11.2s): Kokoro-82M af_bella degraded to muffled 10 kHz / 3.6 kHz narrowband intercom (&gt;8 kHz energy = -77.3 dB).</div>
      <audio id="ovtPlayer" controls src="__AUDIO_05A__"></audio>
    </div>

    <div class="card">
      <h3>DPDFNet-8 48 kHz HR Natural Mode v3 (4.2 MiB, 0 MiB VRAM)</h3>
      <p class="sub">Switch live between roaring +5 dB kitchen fan audio, standard neural masking, and Natural Mode v3 (19x RT CPU).</p>
      <div class="ab-row" id="dpdfBtns">
        <button class="ab-btn on" data-src="https://huggingface.co/ArifiLabs/DPDFNet-GGUF/resolve/main/samples/01_noisy_fan_48khz_5db.wav" data-note="Raw 48 kHz mic input buried in +5 dB broadband kitchen fan &amp; 120 Hz motor hum (DNSMOS OVRL 1.19).">1. Raw Noisy (+5 dB)</button>
        <button class="ab-btn" data-src="https://huggingface.co/ArifiLabs/DPDFNet-GGUF/resolve/main/samples/02_dpdfnet8_48khz_standard.wav" data-note="Standard DPDFNet-8 48 kHz HR Q8_0 mask (4.2 MiB, 0 VRAM): strips fan cleanly with slight high-band rolloff.">2. Standard Mask</button>
        <button class="ab-btn" data-src="https://huggingface.co/ArifiLabs/DPDFNet-GGUF/resolve/main/samples/03_dpdfnet8_48khz_natural_v3.wav" data-note="Natural Mode v3 (--denoise-natural): DNSMOS SIG 3.36 / BAK 4.21 / OVRL 3.18, Bark-LSD 11.78, +/-0.3 dB flat tilt.">3. Natural Mode v3</button>
      </div>
      <div id="dpdfNote" class="sub" style="margin:6px 0 4px">Raw 48 kHz mic input buried in +5 dB broadband kitchen fan &amp; 120 Hz motor hum (DNSMOS OVRL 1.19).</div>
      <audio id="dpdfPlayer" controls src="https://huggingface.co/ArifiLabs/DPDFNet-GGUF/resolve/main/samples/01_noisy_fan_48khz_5db.wav"></audio>
    </div>

    <div class="card">
      <h3>Kokoro-82M Multilingual TTS (54 Voices, 9 Languages, 19x RT)</h3>
      <p class="sub">Pure C++20 spoken-prose normalization ("2026", "prefill", "API", "72 degree") and Romance G2P with zero espeak or Python.</p>
      <div class="ab-row" id="kokoroBtns">
        <button class="ab-btn on" data-src="https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF/resolve/main/samples/af_heart_spoken_prose.wav" data-note="US English (af_heart): tests 2026, prefill, API endpoints, and 72 degree spoken-prose normalization.">US: af_heart</button>
        <button class="ab-btn" data-src="https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF/resolve/main/samples/bm_george_studio.wav" data-note="UK English (bm_george): crisp British studio voice on Vulkan0.">UK: bm_george</button>
        <button class="ab-btn" data-src="https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF/resolve/main/samples/ef_dora_spanish.wav" data-note="Native Spanish (ef_dora): pure C++20 Romance G2P with zero external phonemizers.">ES: ef_dora</button>
      </div>
      <div id="kokoroNote" class="sub" style="margin:6px 0 4px">US English (af_heart): tests 2026, prefill, API endpoints, and 72 degree spoken-prose normalization.</div>
      <audio id="kokoroPlayer" controls src="https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF/resolve/main/samples/af_heart_spoken_prose.wav"></audio>
    </div>
  </div>

  <h2>2. Three Recommended Hardware Tiers (Honest Linux <code>fdinfo</code> Memory)</h2>
  <p class="sub">You never have to load all 22 engines at once. Pick your tier and pull verified GGUFs in one command. Every memory figure reports TRUE total (Host CPU RSS + GPU VRAM + GPU GTT).</p>

  <div class="card">
    <div class="tier-tabs" id="tierTabs">
      <button class="tier-btn on" data-tier="t1">Tier 1: Lightweight CPU (0 VRAM)</button>
      <button class="tier-btn" data-tier="t2">Tier 2: Daily All-Rounder (0.93 GiB)</button>
      <button class="tier-btn" data-tier="t3c">Tier 3: Cinema Studio (Commercial)</button>
      <button class="tier-btn" data-tier="t3a">Tier 3: Cinema Actor (Personal/Research)</button>
    </div>
    <div class="grid2">
      <div>
        <div class="sub" id="tierLabel" style="margin-bottom:2px"></div>
        <div class="stat-big" id="tierMem"></div>
        <div id="tierBreak" class="sub"></div>
        <div id="tierEng" class="pill sky"></div>
      </div>
      <div>
        <div style="display:flex;justify-content:space-between;align-items:center">
          <span class="sub" style="margin:0">1-Command Download &amp; Launch</span>
          <button class="btn sec" id="btnCopyCmd" style="padding:5px 10px;font-size:12px">Copy</button>
        </div>
        <pre id="tierCmd"></pre>
      </div>
    </div>
  </div>

  <h2>3. v0.7.0 Architecture, Benchmarks &amp; Hardware Tiers (1600x900)</h2>
  <p class="sub">Inspect the full 22-engine architecture, verified SER7 Vulkan benchmarks, Studio + MCP workflow, and 3-tier memory breakdown.</p>

  <div class="diag-tabs" id="diagTabs">
    <button class="ab-btn on" style="flex:0 0 auto" data-img="assets/01-v070-architecture-overview.png">1. 22-Engine Architecture</button>
    <button class="ab-btn" style="flex:0 0 auto" data-img="assets/02-v070-benchmark-scorecard.png">2. SER7 Benchmark Scorecard</button>
    <button class="ab-btn" style="flex:0 0 auto" data-img="assets/03-v070-studio-and-mcp.png">3. Studio Mastering &amp; MCP</button>
    <button class="ab-btn" style="flex:0 0 auto" data-img="assets/04-v070-three-hardware-tiers.png">4. Three Hardware Tiers</button>
    <button class="ab-btn" style="flex:0 0 auto" data-img="assets/05-v070-release-hero.png">5. Release Summary</button>
  </div>
  <div class="diag-box">
    <img id="diagImg" src="assets/01-v070-architecture-overview.png" alt="llama-voice.cpp v0.7.0 architecture diagram">
  </div>

  <h2>4. All 17 Dedicated ArifiLabs GGUF Repositories (25/25 CLI Presets Verified)</h2>
  <p class="sub">Every model is SHA-256 verified via <code>llama-voice-cli --download &lt;preset&gt;</code>.</p>
  <div class="grid3">
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Overtone-GGUF" target="_blank"><b>Overtone-GGUF <span class="tag-new">NEW</span></b><span>35.2 MiB Q8_0 (Apache-2.0): 48 kHz generative restorer, 1.91x to 2.73x RT Vulkan, corr=1.000000</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/VoxLock-GGUF" target="_blank"><b>VoxLock-GGUF <span class="tag-new">NEW</span></b><span>27.0 MiB Q8_0 (Apache-2.0): 0 MiB VRAM 24 ms causal target-speaker isolation, +10.8 dB SI-SDR</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Nemotron-3-Diarization-GGUF" target="_blank"><b>Nemotron-3-Diarization-GGUF <span class="tag-new">NEW</span></b><span>102.1 MiB Q8_0 (OpenMDW-1.1): 8 overlapping speakers at 10 ms, 360.7x RT Vulkan / 139.9x RT CPU</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Qwen3-TTS-12Hz-GGUF" target="_blank"><b>Qwen3-TTS-12Hz-GGUF <span class="tag-new">NEW</span></b><span>1.42 GiB Q5_0+CP:Q4_K + 165 MiB Q8_0 BigVGAN (Apache-2.0): 2.18x RT Vulkan, 512 ms TTFA</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Breeze-TTS-2-GGUF" target="_blank"><b>Breeze-TTS-2-GGUF <span class="tag-new">NEW</span></b><span>1.70 GiB arifi-q4hq (Breeze-NC) + Mimi 12.5 Hz encoder (Apache-2.0): Dual-CFG acting &amp; inline cues</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/OmniVoice-GGUF" target="_blank"><b>OmniVoice-GGUF</b><span>414 MiB Q5_0 (Apache-2.0): 600+ language zero-shot TTS &amp; Voice Design, 4.5x RT Vulkan</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/LavaSR-v2-GGUF" target="_blank"><b>LavaSR-v2-GGUF</b><span>14.6 MiB Q8_0 (Apache-2.0): 310.9x RT Vulkan / 41x RT CPU 48 kHz speech bandwidth restorer</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Srota-Turn-GGUF" target="_blank"><b>Srota-Turn-GGUF</b><span>124 MiB Q4_K (Apache-2.0): 8.35 ms causal stereo full-duplex turn &amp; backchannel detector</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF" target="_blank"><b>Cohere-Transcribe-2.0-Nano-GGUF</b><span>273 MiB Q4_K / 315 MiB Q5_0 (Apache-2.0): 177.4x RT B=8 Vulkan, AlignAtt streaming, sparse CTC -84.9%</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-GGUF" target="_blank"><b>Cohere-Transcribe-2.0-GGUF</b><span>1.43 GiB Q5_0 (Apache-2.0): max-accuracy 14-language dictation (6.5% WER, 3.4% name error)</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF" target="_blank"><b>Kokoro-82M-GGUF</b><span>217 MiB F16 / 162 MiB Q8_0 (Apache-2.0): 54 voices across 9 languages, 19x RT Vulkan</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/DPDFNet-GGUF" target="_blank"><b>DPDFNet-GGUF</b><span>2.4 to 4.2 MiB Q8_0 (Apache-2.0): all five 16 kHz &amp; 48 kHz HR denoisers with Natural Mode v3 (0 VRAM)</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/WeSpeaker-ResNet34-LM-GGUF" target="_blank"><b>WeSpeaker-ResNet34-LM-GGUF</b><span>12.7 MiB F16 (Apache-2.0): speaker biometrics, Person Cards &amp; multi-speaker diarization</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/openWakeWord-GGUF" target="_blank"><b>openWakeWord-GGUF</b><span>4.71 MiB (Apache-2.0): 5-wake bundle with dual-phase 40 ms detection &amp; LLR confirmation</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Silero-VAD-v5-GGUF" target="_blank"><b>Silero-VAD-v5-GGUF</b><span>1.18 MiB (MIT): 1,819x RT neural VAD powering Smart-EOS &amp; style-aware barge-in</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Whisper-Tiny-GGUF" target="_blank"><b>Whisper-Tiny-GGUF</b><span>36.9 MiB Q5_0 (MIT): 99-language STT fallback for tiny 2 to 4 GB edge devices</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/llama-voice-gguf" target="_blank"><b>llama-voice-gguf (Unified Hub)</b><span>Legacy turnkey pack &amp; shared fixtures powering 1-command CLI downloads</span></a>
  </div>

  <footer>
    <span>Built by Arifi Labs on consumer AMD Radeon 780M iGPU hardware (SER7). Zero cloud lock-in.</span>
    <span>MITNC-1.0 Engine | Commercial-safe MIT/Apache-2.0 Packs (Breeze-TTS-2 weights Breeze-NC)</span>
  </footer>
</div>
<script>
function bindAudioGroup(btnBoxId, noteId, playerId) {
  const box = document.getElementById(btnBoxId);
  const note = document.getElementById(noteId);
  const pl = document.getElementById(playerId);
  box.querySelectorAll('button').forEach(b => b.onclick = () => {
    box.querySelectorAll('button').forEach(x => x.classList.remove('on'));
    b.classList.add('on');
    note.textContent = b.dataset.note;
    pl.src = b.dataset.src;
    pl.play().catch(() => {});
  });
}
bindAudioGroup('v070Btns', 'v070Note', 'v070Player');
bindAudioGroup('ovtBtns', 'ovtNote', 'ovtPlayer');
bindAudioGroup('dpdfBtns', 'dpdfNote', 'dpdfPlayer');
bindAudioGroup('kokoroBtns', 'kokoroNote', 'kokoroPlayer');

const tiers = {
  t1: {
    label: 'Tier 1: Lightweight CPU-Only (Any 8 GB laptop, mini-PC, or ARM box)',
    mem: '0.40 GiB TRUE total (0 MiB VRAM)',
    brk: '510 MiB disk download. Runs 100% on CPU with 0 MiB GPU VRAM so your full GPU stays free for a local LLM. Commercial-safe MIT / Apache-2.0.',
    eng: 'Cohere Nano Q4_K (39.5x to 78.7x RT CPU) + Kokoro-82M + Kale-Nano + DPDFNet-8 + Silero VAD + openWakeWord + WeSpeaker',
    cmd: 'llama-voice-cli --download tier1-cpu --models-dir models\nllama-voice-server --profile smart-home-cpu --models-dir models'
  },
  t2: {
    label: 'Tier 2: Daily All-Rounder (16+ GB iGPU mini-PC, Mac Mini, or desktop GPU)',
    mem: '0.93 GiB TRUE total (692.5 MiB GPU + 260 MiB CPU aux)',
    brk: '717 MiB disk download. Auxiliary engines pinned to CPU (--aux-cpu) for zero LLM contention, with 600+ language OmniVoice and full-duplex Srota-Turn. Commercial-safe MIT / Apache-2.0.',
    eng: 'Cohere Q5_0 (AlignAtt + sparse CTC -84.9%) + OmniVoice Q5_0 (600+ langs) + LavaSR v2 48 kHz + VoxLock (0 VRAM) + Srota-Turn (8.35 ms)',
    cmd: 'llama-voice-cli --download tier2-allrounder --models-dir models\nllama-voice-server --profile smart-home --aux-cpu --models-dir models'
  },
  t3c: {
    label: 'Tier 3: Cinema Studio Commercial (32+ GB UMA mini-PC or 8+ GB VRAM GPU)',
    mem: '0 MiB GPU idle (lazy-loaded on demand)',
    brk: '2.6 GiB disk download. Commercial-safe Apache-2.0 / OpenMDW-1.1 studio stack with 48 kHz Overtone, Qwen3-TTS-12Hz streaming (512 ms TTFA), Nemotron 8-speaker diarization, POST /mcp, and 24/32-bit WAV export.',
    eng: 'Overtone Base Q8_0 (35.2 MiB, 2.73x RT) + Qwen3-TTS-12Hz 1.7B (2.18x RT) + Shared Q8_0 BigVGAN + Nemotron-3-Diarization (360.7x RT)',
    cmd: 'llama-voice-cli --download tier3-studio --models-dir models\nllama-voice-cli --qwen3-tts models/qwen3-tts-1b7-customvoice-q5_0-cp4k.gguf --voice ryan --text "Hello studio." --out out.wav'
  },
  t3a: {
    label: 'Tier 3: Cinema Actor Personal/Research (32+ GB UMA or 8+ GB VRAM GPU)',
    mem: '0 MiB GPU idle (1.46 GiB hot Dual-CFG)',
    brk: '1.9 GiB disk download. Theatrical Dual-CFG acting with inline (laugh)/(chuckle)/(sigh) cues, zero-Python Mimi voice cloning, and broadcast narrator 48 kHz mastering. Weights under Breeze-NC (non-commercial).',
    eng: 'Breeze-TTS-2 arifi-q4hq (1.70 GiB, -762.7 MiB saved vs Q8_0) + Shared Q8_0 12 Hz BigVGAN + Mimi 12.5 Hz Encoder (Apache-2.0)',
    cmd: 'llama-voice-cli --download tier3-actor --models-dir models\nllama-voice-cli --breeze-tts models/breeze-tts-2-arifi-q4hq.gguf --text "(chuckle) Pure C++20, zero Python." --out act.wav'
  }
};
function setTier(k) {
  const t = tiers[k];
  document.getElementById('tierLabel').textContent = t.label;
  document.getElementById('tierMem').textContent = t.mem;
  document.getElementById('tierBreak').textContent = t.brk;
  document.getElementById('tierEng').textContent = t.eng;
  document.getElementById('tierCmd').textContent = t.cmd;
}
document.querySelectorAll('#tierTabs button').forEach(b => b.onclick = () => {
  document.querySelectorAll('#tierTabs button').forEach(x => x.classList.remove('on'));
  b.classList.add('on');
  setTier(b.dataset.tier);
});
setTier('t1');
document.getElementById('btnCopyCmd').onclick = () => {
  navigator.clipboard.writeText(document.getElementById('tierCmd').textContent).catch(() => {});
  const b = document.getElementById('btnCopyCmd');
  b.textContent = 'Copied!';
  setTimeout(() => { b.textContent = 'Copy'; }, 1200);
};
document.querySelectorAll('#diagTabs button').forEach(b => b.onclick = () => {
  document.querySelectorAll('#diagTabs button').forEach(x => x.classList.remove('on'));
  b.classList.add('on');
  document.getElementById('diagImg').src = b.dataset.img;
});
</script>
</body>
</html>
"""


def stage_static_space(dst: Path, auditions_dir: Path | None = None) -> None:
    assert "\u2014" not in STATIC_HTML and "\u2013" not in STATIC_HTML
    assert "\u2014" not in STATIC_README and "\u2013" not in STATIC_README

    assets = dst / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for png in sorted(V070_ASSETS.glob("0*-v070-*.png")):
        shutil.copy2(png, assets / png.name)
    hero_src = V070_ASSETS / "05-v070-release-hero.png"
    assert hero_src.exists(), f"Missing {hero_src}"
    shutil.copy2(hero_src, assets / "hero-banner.png")

    wav_map = {
        "__AUDIO_01__": "01_atlas_cloud_roast_48k.wav",
        "__AUDIO_02__": "02_joker_venv_roast_48k.wav",
        "__AUDIO_03__": "03_dimitri_franglish_datacenter_48k.wav",
        "__AUDIO_04__": "04_qwen3_tts_three_tiers_48k.wav",
        "__AUDIO_05A__": "05a_overtone_before_muffled_48k.wav",
        "__AUDIO_05B__": "05b_overtone_after_restored_48k.wav",
    }

    html = STATIC_HTML
    samples = dst / "samples"
    for token, fname in wav_map.items():
        if auditions_dir is not None and (auditions_dir / fname).is_file():
            samples.mkdir(parents=True, exist_ok=True)
            shutil.copy2(auditions_dir / fname, samples / fname)
            html = html.replace(token, f"samples/{fname}")
        else:
            html = html.replace(token, f"{R2_BASE}/{fname}")

    (dst / "README.md").write_text(STATIC_README, encoding="utf-8")
    (dst / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--auditions-dir", type=Path, default=None,
                    help="Optional local folder with v0.7.0 showcase WAVs to embed directly in the Space")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="lv_hf_space_") as tmp:
        stage = Path(tmp)
        stage_static_space(stage, args.auditions_dir)
        files = sorted(p.relative_to(stage) for p in stage.rglob("*") if p.is_file())
        print(f"Staged {len(files)} files for static Space {SPACE_ID}:")
        for f in files:
            print(f"  {f}")
        if args.dry_run:
            return

        api = HfApi()
        api.create_repo(repo_id=SPACE_ID, repo_type="space", space_sdk="static", exist_ok=True, private=False)
        info = api.upload_folder(
            repo_id=SPACE_ID,
            repo_type="space",
            folder_path=str(stage),
            commit_message="Upgrade ArifiLabs llama-voice.cpp interactive showcase Space to v0.7.0 (22 engines, 3 tiers, 48 kHz demos, 17 HF repos)",
            delete_patterns=["*"],
        )
        print(f"Uploaded Space: {info.commit_url}")
        try:
            api.add_collection_item(
                collection_slug=COLLECTION_SLUG,
                item_id=SPACE_ID,
                item_type="space",
                note="v0.7.0 interactive 48 kHz audio A/B studio, 3 hardware tiers calculator & 1600x900 visual diagrams.",
                exists_ok=True,
            )
            print(f"Verified {SPACE_ID} in collection {COLLECTION_SLUG}")
        except Exception as e:
            print(f"Note: collection add skipped ({e})")
        rt = api.get_space_runtime(SPACE_ID)
        print(f"Space runtime stage: {rt.stage} | URL: https://huggingface.co/spaces/{SPACE_ID}")


if __name__ == "__main__":
    main()
