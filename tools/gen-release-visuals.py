#!/usr/bin/env python3
"""Generate publication-grade 16:9 SVG workflow diagrams from docs/facts/<version>.json.

Zero-drift workflow: update verified numbers in docs/facts/v0.5.0.json and re-run this script
to regenerate all SVG flow maps (and optional 1280x720 PNGs via rsvg-convert).
"""

import argparse
import json
import os
import shutil
import subprocess
from xml.sax.saxutils import escape

FONT = "DejaVu Sans, Inter, system-ui, sans-serif"
MONO = "DejaVu Sans Mono, monospace"

DEFS = """  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0a0e17"/>
      <stop offset="100%" stop-color="#101726"/>
    </linearGradient>
    <linearGradient id="accentGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#ff7a00"/>
      <stop offset="100%" stop-color="#ffb347"/>
    </linearGradient>
    <marker id="arrowAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#ff9e44"/>
    </marker>
    <marker id="arrowGreen" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#4ade80"/>
    </marker>
    <marker id="arrowRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#f87171"/>
    </marker>
    <filter id="cardShadow" x="-5%" y="-5%" width="110%" height="115%">
      <feDropShadow dx="0" dy="6" stdDeviation="8" flood-color="#000000" flood-opacity="0.35"/>
    </filter>
  </defs>"""


def svg_wrap(title, subtitle, body, footer_left, footer_right):
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720">
{DEFS}
  <rect width="1280" height="720" fill="url(#bgGrad)"/>
  <rect x="0" y="0" width="1280" height="5" fill="url(#accentGrad)"/>

  <!-- Header -->
  <rect x="44" y="26" width="256" height="28" rx="14" fill="#ff7a00" fill-opacity="0.16" stroke="#ff7a00" stroke-opacity="0.45"/>
  <text x="172" y="45" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="700" fill="#ffb347">ARIFILABS · LLAMA-VOICE.CPP</text>
  <text x="44" y="90" font-family="{FONT}" font-size="30" font-weight="700" fill="#f8fafc">{escape(title)}</text>
  <text x="44" y="118" font-family="{FONT}" font-size="15.5" fill="#94a3b8">{escape(subtitle)}</text>

{body}

  <!-- Footer -->
  <line x1="44" y1="668" x2="1236" y2="668" stroke="#1e293b" stroke-width="1.5"/>
  <text x="44" y="696" font-family="{FONT}" font-size="12.5" fill="#94a3b8">{escape(footer_left)}</text>
  <text x="1236" y="696" text-anchor="end" font-family="{MONO}" font-size="12" fill="#64748b">{escape(footer_right)}</text>
</svg>
"""


def pill(x, y, w, text, fg, bg, fs=11.0):
    return (
        f'  <rect x="{x}" y="{y}" width="{w}" height="26" rx="13" fill="{bg}" fill-opacity="0.16" stroke="{fg}" stroke-opacity="0.45"/>\n'
        f'  <text x="{x + w/2}" y="{y + 17}" text-anchor="middle" font-family="{MONO}" font-size="{fs}" font-weight="700" fill="{fg}">{escape(text)}</text>\n'
    )


def build_diagrams(facts, facts_rel):
    B = facts["benchmarks"]
    FP = facts["footprint"]

    # 1. End-to-End Voice Pipeline Flow
    stages = [
        ("1", "Fan & Echo Eraser", "AEC + DPDFNet Natural",
         ["Strips loud fan noise and", "speaker echo without", "metallic underwater sound."],
         "0 MiB VRAM · 35x real-time", "#38bdf8"),
        ("2", "Smart Room Ear", "Silero VAD + Turn Ctrl",
         ["Ignores TV & brief coughs,", "catches wake at -6 dB, and", "FIFO-buffers real barge-in."],
         f"{B['wake_hard_recall_pct']}% recall · {B['wake_false_accepts']}/{B['wake_false_accept_total']} FA", "#a78bfa"),
        ("3", "Speech + Hotwords", "Cohere 2.0 + Fusion",
         ["Understands your family", "names and smart devices", "locally with zero cloud."],
         f"{B['cohere_nano_q5_0_vulkan_v125_speed_realtime']}x GPU · {B['cohere_nano_q4_k_cpu_speed_realtime']}x CPU", "#ff9e44"),
        ("4", "Who Is Speaking?", "WeSpeaker Biometrics",
         ["Knows owner vs guest,", "blocks its own playback,", "and tags speaker turns."],
         f"12.7 MiB · {B['diarization_speed_realtime']}x real-time", "#f472b6"),
        ("5", "Human Voice Reply", "Mood + IPA + Studio FX",
         ["Speaks years, formulas,", "and custom names cleanly", "with room-air crossfades."],
         f"0 LLM tok · {FP['voice_hot_true_total_gib']:.2f} GiB total", "#4ade80"),
    ]
    b1 = [
        '  <rect x="44" y="148" width="1192" height="66" rx="14" fill="#131c2e" stroke="#2a3a58" stroke-width="1.5" filter="url(#cardShadow)"/>',
        '  <circle cx="82" cy="181" r="18" fill="#ff7a00" fill-opacity="0.2" stroke="#ff7a00" stroke-width="2"/>',
        f'  <text x="82" y="186" text-anchor="middle" font-family="{FONT}" font-size="13.5" font-weight="700" fill="#ffb347">MIC</text>',
        f'  <text x="116" y="176" font-family="{FONT}" font-size="16" font-weight="700" fill="#f8fafc">Noisy Living Room Input: "Hey Assistant, check ecobee and read the 1865 CO2 prefill log."</text>',
        f'  <text x="116" y="198" font-family="{FONT}" font-size="13.5" fill="#94a3b8">Background TV playing + kitchen fan humming at -6 dB SNR -&gt; enters one single local C++20 binary</text>',
        '  <line x1="154" y1="214" x2="154" y2="246" stroke="#ff9e44" stroke-width="2.5" marker-end="url(#arrowAmber)"/>',
    ]
    cw, gap, x0, y0, ch = 222, 20, 44, 254, 290
    for i, (num, title, eng, lines, stat, col) in enumerate(stages):
        x = x0 + i * (cw + gap)
        b1.append(f'  <rect x="{x}" y="{y0}" width="{cw}" height="{ch}" rx="14" fill="#121826" stroke="{col}" stroke-opacity="0.55" stroke-width="1.6" filter="url(#cardShadow)"/>')
        b1.append(f'  <rect x="{x}" y="{y0}" width="{cw}" height="6" rx="3" fill="{col}"/>')
        b1.append(f'  <circle cx="{x + 26}" cy="{y0 + 34}" r="13" fill="{col}" fill-opacity="0.2" stroke="{col}"/>')
        b1.append(f'  <text x="{x + 26}" y="{y0 + 39}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{col}">{num}</text>')
        b1.append(f'  <text x="{x + 46}" y="{y0 + 39}" font-family="{FONT}" font-size="14.2" font-weight="700" fill="#f8fafc">{escape(title)}</text>')
        b1.append(f'  <text x="{x + 16}" y="{y0 + 70}" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{col}">{escape(eng)}</text>')
        b1.append(f'  <line x1="{x + 16}" y1="{y0 + 84}" x2="{x + cw - 16}" y2="{y0 + 84}" stroke="#1e293b" stroke-width="1"/>')
        for li, ln in enumerate(lines):
            b1.append(f'  <text x="{x + 16}" y="{y0 + 114 + li * 24}" font-family="{FONT}" font-size="13.2" fill="#cbd5e1">{escape(ln)}</text>')
        b1.append(pill(x + 10, y0 + ch - 46, cw - 20, stat, col, col, fs=10.2))
        if i < len(stages) - 1:
            ay = y0 + ch / 2
            b1.append(f'  <line x1="{x + cw + 2}" y1="{ay}" x2="{x + cw + gap - 4}" y2="{ay}" stroke="#ff9e44" stroke-width="2.4" marker-end="url(#arrowAmber)"/>')
    b1.extend([
        '  <line x1="1125" y1="544" x2="1125" y2="574" stroke="#4ade80" stroke-width="2.5" marker-end="url(#arrowGreen)"/>',
        '  <rect x="44" y="582" width="1192" height="66" rx="14" fill="#0f231c" stroke="#22c55e" stroke-opacity="0.55" stroke-width="1.5"/>',
        '  <circle cx="82" cy="615" r="18" fill="#22c55e" fill-opacity="0.2" stroke="#4ade80" stroke-width="2"/>',
        f'  <text x="82" y="620" text-anchor="middle" font-family="{FONT}" font-size="13" font-weight="700" fill="#4ade80">OUT</text>',
        f'  <text x="116" y="610" font-family="{FONT}" font-size="16" font-weight="700" fill="#ecfdf5">Natural Local Reply in Under 0.5 Seconds: Crisp voice, zero cloud latency, zero API cost</text>',
        f'  <text x="116" y="632" font-family="{FONT}" font-size="13.5" fill="#86efac">{facts["summary"]["engines_total"]} native C++20 engines · ~0.40 GiB CPU-only or {FP["voice_hot_true_total_gib"]:.2f} GiB TRUE total (CPU + GPU) for 8 hot engines · 0 Python</text>',
    ])
    svg1 = svg_wrap(
        "How One Spoken Command Flows Through llama-voice.cpp",
        "From noisy room microphone to natural studio reply on a single consumer AMD Radeon 780M mini-PC",
        "\n".join(b1),
        "Every stage runs natively in C++20 on CPU SIMD or ggml-vulkan. Lazy engines auto-unload to 0 MB VRAM when idle.",
        f"Source: {facts_rel} | SER7 7840HS / 780M",
    )

    # 2. Spoken-Prose & Custom Pronunciation Before/After Flow
    b2 = [
        '  <rect x="76" y="144" width="1160" height="64" rx="14" fill="#131c2e" stroke="#38bdf8" stroke-opacity="0.55" stroke-width="1.5"/>',
        f'  <text x="100" y="169" font-family="{MONO}" font-size="12" font-weight="700" fill="#38bdf8">RAW TEXT FROM AI / APP</text>',
        f'  <text x="100" y="195" font-family="{FONT}" font-size="16.8" font-weight="700" fill="#f8fafc">"In 1865, Dr. Smith read the CO2 prefill log on ecobee at 1080p for $10-$20."</text>',
        '  <line x1="200" y1="208" x2="200" y2="236" stroke="#f87171" stroke-width="2.4" marker-end="url(#arrowRed)"/>',
        '  <path d="M 76 176 L 52 176 L 52 530 L 70 530" fill="none" stroke="#4ade80" stroke-width="2.6" marker-end="url(#arrowGreen)"/>',
        '  <rect x="76" y="244" width="1160" height="128" rx="14" fill="#231217" stroke="#f87171" stroke-opacity="0.55" stroke-width="1.5"/>',
        f'  <text x="100" y="274" font-family="{FONT}" font-size="15" font-weight="700" fill="#fca5a5">TYPICAL LOCAL TTS (Generic single-pass phonemizer)</text>',
        f'  <text x="100" y="304" font-family="{FONT}" font-size="15.2" fill="#fecaca">"In one thousand eight hundred sixty five, drive smith reed the co-two preh-fil log on ekerby at ten eighty p for ten minus twenty..."</text>',
    ]
    for txt, fx, fw in [
        ("1865 -> robotic digit read", 100, 224),
        ("Dr. -> split or 'drive'", 336, 184),
        ("read -> wrong tense", 532, 178),
        ("prefill -> 'preh-fil'", 722, 174),
        ("ecobee -> 'ekerby'", 908, 168),
    ]:
        b2.append(pill(fx, 326, fw, txt, "#fca5a5", "#ef4444", fs=11.0))

    b2.append('  <rect x="76" y="402" width="1160" height="248" rx="14" fill="#0f1f1a" stroke="#22c55e" stroke-opacity="0.55" stroke-width="1.5"/>')
    b2.append(f'  <text x="100" y="432" font-family="{FONT}" font-size="15" font-weight="700" fill="#86efac">LLAMA-VOICE.CPP 4-STAGE HUMAN SPEECH PIPELINE (0 LLM context tokens, &lt; 0.1 milliseconds overhead)</text>')

    pstages = [
        ("1. Spoken Verbalizer", "#38bdf8", [
            "1865 -> eighteen sixty five",
            "Dr. -> Doctor (no false break)",
            "CO2 -> C O two · 1080p -> ten eighty P",
            "$10-$20 -> ten to twenty dollars",
        ]),
        ("2. Homographs & Prefixes", "#a78bfa", [
            "Context sees 'In 1865' (past):",
            "read -> /red/ (not /reed/)",
            "OOV prefix split before G2P:",
            "prefill -> pree-FILL (/pɹˌiːfˈɪl/)",
        ]),
        ("3. Custom Lexicon + IPA", "#ff9e44", [
            "Live --pronunciations-file or",
            "inline [ecobee](/ˈiːkoʊbiː/|eeko-bee)",
            "Exact IPA on Kokoro & Kale,",
            "respelling on Reverb, 0 VRAM",
        ]),
        ("4. Studio Audio Mastering", "#4ade80", [
            "Warmth + 6.5 kHz de-harsh",
            "Smooth tanh soft-knee limiter",
            "Click-free raised-cosine fades",
            "Dead edge silence trimmed",
        ]),
    ]
    pw, pgap, px0, py0, ph = 266, 16, 100, 450, 132
    for i, (pt, pc, plines) in enumerate(pstages):
        px = px0 + i * (pw + pgap)
        b2.append(f'  <rect x="{px}" y="{py0}" width="{pw}" height="{ph}" rx="10" fill="#121826" stroke="{pc}" stroke-opacity="0.5" stroke-width="1.3"/>')
        b2.append(f'  <text x="{px + 12}" y="{py0 + 25}" font-family="{FONT}" font-size="13.5" font-weight="700" fill="{pc}">{escape(pt)}</text>')
        for li, pln in enumerate(plines):
            b2.append(f'  <text x="{px + 12}" y="{py0 + 49 + li * 20}" font-family="{FONT}" font-size="11.4" fill="#cbd5e1">{escape(pln)}</text>')
        if i < len(pstages) - 1:
            b2.append(f'  <line x1="{px + pw + 2}" y1="{py0 + ph/2}" x2="{px + pw + pgap - 3}" y2="{py0 + ph/2}" stroke="#4ade80" stroke-width="2" marker-end="url(#arrowGreen)"/>')
    b2.append('  <rect x="100" y="598" width="1112" height="38" rx="8" fill="#14532d" fill-opacity="0.45" stroke="#4ade80" stroke-opacity="0.45"/>')
    b2.append(f'  <text x="656" y="622" text-anchor="middle" font-family="{FONT}" font-size="13.5" font-weight="700" fill="#ecfdf5">HEARD OUTPUT: "In eighteen sixty five, Doctor Smith red the C O two pree-fill log on eeko-bee at ten eighty P for ten to twenty dollars."</text>')
    svg2 = svg_wrap(
        "Why Most Local TTS Sounds Robotic (And How We Fixed It)",
        "Fixing pronunciation in C++ before synthesis keeps your LLM prompt lean and works across Kokoro-82M, Kale-Nano, and Reverb-TTS",
        "\n".join(b2),
        "Works automatically with live file reload, REST API (/v1/pronunciations), and inline [word](/ipa/|say) tags.",
        f"Source: {facts_rel} | 0 LLM context tokens",
    )

    # 3. Single-Binary Footprint vs Python Stack
    b3 = [
        '  <rect x="44" y="146" width="560" height="496" rx="16" fill="#1a1219" stroke="#f87171" stroke-opacity="0.5" stroke-width="1.6" filter="url(#cardShadow)"/>',
        f'  <text x="72" y="182" font-family="{FONT}" font-size="19" font-weight="700" fill="#fca5a5">Typical Local Python Voice Stack</text>',
        f'  <text x="72" y="206" font-family="{FONT}" font-size="13.5" fill="#94a3b8">Separate servers, duplicated runtimes, VRAM pinned 24/7</text>',
    ]
    for i, (t, d) in enumerate([
        ("PyTorch + CUDA / ROCm + Python Runtimes", "1,500 to 2,500 MB baseline overhead"),
        ("Whisper / STT Server Process", "1,000 to 2,200 MB RAM + VRAM"),
        ("TTS Server Process (Kokoro / XTTS / Piper)", "800 to 2,000 MB RAM + VRAM"),
        ("PyAnnote Speaker Diarization Process", "700 to 1,200 MB RAM + VRAM"),
        ("Separate Denoiser + Wake Word + VAD Scripts", "400 to 800 MB RAM + glue latency"),
    ]):
        by = 228 + i * 64
        b3.append(f'  <rect x="72" y="{by}" width="504" height="52" rx="10" fill="#2a1820" stroke="#ef4444" stroke-opacity="0.4"/>')
        b3.append(f'  <text x="90" y="{by + 23}" font-family="{FONT}" font-size="14" font-weight="700" fill="#fecaca">{escape(t)}</text>')
        b3.append(f'  <text x="90" y="{by + 42}" font-family="{MONO}" font-size="11.5" fill="#fca5a5">{escape(d)}</text>')

    b3.extend([
        '  <rect x="72" y="558" width="504" height="62" rx="10" fill="#7f1d1d" fill-opacity="0.45" stroke="#f87171" stroke-opacity="0.5"/>',
        f'  <text x="324" y="584" text-anchor="middle" font-family="{FONT}" font-size="16.5" font-weight="700" fill="#fef2f2">Total: 4,000 to 8,000+ MB RAM &amp; VRAM</text>',
        f'  <text x="324" y="606" text-anchor="middle" font-family="{FONT}" font-size="12.5" fill="#fca5a5">5+ processes · slow cold starts · crowds out local LLMs</text>',
        '  <circle cx="640" cy="394" r="24" fill="#1e293b" stroke="#ff9e44" stroke-width="2"/>',
        f'  <text x="640" y="400" text-anchor="middle" font-family="{FONT}" font-size="14" font-weight="700" fill="#ffb347">VS</text>',
        '  <rect x="676" y="146" width="560" height="496" rx="16" fill="#0f1c1d" stroke="#22c55e" stroke-opacity="0.6" stroke-width="1.8" filter="url(#cardShadow)"/>',
        f'  <text x="704" y="182" font-family="{FONT}" font-size="19" font-weight="700" fill="#86efac">llama-voice.cpp (1 Native C++20 Binary)</text>',
        f'  <text x="704" y="206" font-family="{FONT}" font-size="13.5" fill="#94a3b8">{facts["summary"]["engines_total"]} engines orchestrated on one AMD Radeon 780M iGPU mini-PC</text>',
        '  <rect x="704" y="228" width="504" height="128" rx="12" fill="#12212e" stroke="#38bdf8" stroke-opacity="0.5"/>',
        f'  <text x="722" y="254" font-family="{FONT}" font-size="14.5" font-weight="700" fill="#7dd3fc">Always-Hot CPU SIMD Engines (0 MB VRAM, 24/7)</text>',
        f'  <text x="722" y="278" font-family="{FONT}" font-size="12.6" fill="#cbd5e1">DPDFNet Natural Denoiser · Software AEC + Beamformer · Silero VAD v5</text>',
        f'  <text x="722" y="300" font-family="{FONT}" font-size="12.6" fill="#cbd5e1">openWakeWord (AVX-512 BF16) · Sidechat Chatter Gate · Kale-Nano TTS</text>',
        pill(722, 316, 468, "mmap read-only weights · ~3 to 5% of 1 CPU core", "#38bdf8", "#38bdf8", fs=11.0),
        '  <rect x="704" y="372" width="504" height="164" rx="12" fill="#1f1810" stroke="#ff9e44" stroke-opacity="0.55"/>',
        f'  <text x="722" y="398" font-family="{FONT}" font-size="14.5" font-weight="700" fill="#fdba74">Shared GPU Pool (Auto-Shrinking {FP["shared_gpu_scratch_steady_mib"]:.1f} MiB Scratch)</text>',
        f'  <text x="722" y="422" font-family="{FONT}" font-size="12.6" fill="#e2e8f0">Hot GPU weights + scratch: ~{FP["voice_hot_gpu_total_mib"]} MiB (Reverb + Cohere + WeSpeaker)</text>',
        f'  <text x="722" y="444" font-family="{FONT}" font-size="12.6" fill="#e2e8f0">Auto-shrinks scratch after long-clip spikes (up to 752 MiB reclaimed)</text>',
        f'  <text x="722" y="468" font-family="{FONT}" font-size="12.6" font-weight="700" fill="#ffb347">Kokoro-82M (54 voices): lazy-loaded on demand in 160 ms,</text>',
        f'  <text x="722" y="488" font-family="{FONT}" font-size="12.6" fill="#fed7aa">and --idle-sleep-s drops GPU memory to 0 MiB when asleep.</text>',
        pill(722, 500, 468, "Honest total: CPU RSS + GPU VRAM + GPU GTT measured via fdinfo", "#ffb347", "#ff7a00", fs=10.3),
        '  <rect x="704" y="558" width="504" height="62" rx="10" fill="#14532d" fill-opacity="0.55" stroke="#4ade80" stroke-opacity="0.6"/>',
        f'  <text x="956" y="584" text-anchor="middle" font-family="{FONT}" font-size="14.0" font-weight="700" fill="#ecfdf5">TRUE Total: ~0.40 GiB CPU-Only · {FP["voice_hot_true_total_gib"]:.2f} GiB 8-Engine Hot</text>',
        f'  <text x="956" y="606" text-anchor="middle" font-family="{FONT}" font-size="11.6" fill="#86efac">({FP["voice_hot_cpu_rss_mib"]} MiB CPU + {FP["voice_hot_gpu_total_mib"]} MiB GPU) · external LLMs accounted separately</text>',
    ])
    svg3 = svg_wrap(
        "Honest Memory Footprint: Voice Engine vs Python Stack",
        "TRUE total memory (CPU RSS + GPU VRAM + GPU GTT) measured via Linux fdinfo, never hiding GPU weights",
        "\n".join(b3),
        f"Voice engine alone is 0.40 to {FP['voice_hot_true_total_gib']:.2f} GiB total, leaving your 8 GB, 16 GB, or 48 GB machine free for local LLMs.",
        f"Source: {facts_rel} | 0 Python in hot path",
    )

    # 4. Meeting Diarization Flow
    b4 = [
        '  <rect x="44" y="164" width="248" height="390" rx="14" fill="#121826" stroke="#38bdf8" stroke-opacity="0.55" stroke-width="1.5" filter="url(#cardShadow)"/>',
        f'  <text x="64" y="198" font-family="{FONT}" font-size="16" font-weight="700" fill="#7dd3fc">Multi-Speaker Audio</text>',
        f'  <text x="64" y="220" font-family="{MONO}" font-size="12" fill="#94a3b8">WAV / FLAC / MP3 / Opus</text>',
    ]
    for ybase, col, hs in [
        (256, "#38bdf8", [14, 28, 42, 34, 52, 26, 44, 38, 20, 30, 18]),
        (360, "#f472b6", [16, 36, 48, 30, 44, 54, 28, 40, 22, 18]),
        (456, "#38bdf8", [18, 40, 32, 50, 36, 46, 24, 34, 16]),
    ]:
        for idx, h in enumerate(hs):
            b4.append(f'  <rect x="{68 + idx * 18}" y="{ybase - h/2}" width="10" height="{h}" rx="4" fill="{col}" fill-opacity="0.8"/>')
    b4.extend([
        f'  <text x="68" y="308" font-family="{MONO}" font-size="11" fill="#64748b">--- 0.7s pause ---</text>',
        f'  <text x="68" y="410" font-family="{MONO}" font-size="11" fill="#64748b">--- 0.7s pause ---</text>',
        pill(64, 510, 208, "11.16 sec · 2 speakers", "#38bdf8", "#38bdf8", fs=11.0),
        '  <line x1="292" y1="290" x2="348" y2="256" stroke="#ff9e44" stroke-width="2.4" marker-end="url(#arrowAmber)"/>',
        '  <line x1="292" y1="430" x2="348" y2="462" stroke="#f472b6" stroke-width="2.4" marker-end="url(#arrowAmber)"/>',
        '  <rect x="356" y="164" width="356" height="176" rx="14" fill="#17141f" stroke="#ff9e44" stroke-opacity="0.6" stroke-width="1.6" filter="url(#cardShadow)"/>',
        f'  <text x="378" y="198" font-family="{FONT}" font-size="16" font-weight="700" fill="#ffb347">1. Cohere Transcribe 2.0</text>',
        f'  <text x="378" y="224" font-family="{FONT}" font-size="13.5" fill="#e2e8f0">Transcribes speech + groups turns using</text>',
        f'  <text x="378" y="246" font-family="{FONT}" font-size="13.5" fill="#e2e8f0">10 ms sub-word alignment (or zero-VRAM</text>',
        f'  <text x="378" y="268" font-family="{FONT}" font-size="13.5" fill="#e2e8f0">RMS pause splitting when --stt-no-align).</text>',
        pill(378, 294, 312, "Auto-chunks >35s · 14 languages", "#ffb347", "#ff7a00", fs=11.0),
        '  <rect x="356" y="378" width="356" height="176" rx="14" fill="#1c1322" stroke="#f472b6" stroke-opacity="0.6" stroke-width="1.6" filter="url(#cardShadow)"/>',
        f'  <text x="378" y="412" font-family="{FONT}" font-size="16" font-weight="700" fill="#f9a8d4">2. WeSpeaker ResNet34-LM</text>',
        f'  <text x="378" y="438" font-family="{FONT}" font-size="13.5" fill="#e2e8f0">Extracts 256-dim voiceprint per turn:</text>',
        f'  <text x="378" y="460" font-family="{FONT}" font-size="13.5" fill="#e2e8f0">matches enrolled speakers by name, or</text>',
        f'  <text x="378" y="482" font-family="{FONT}" font-size="13.5" fill="#e2e8f0">clusters Speaker 1 / Speaker 2 live.</text>',
        pill(378, 508, 312, "12.7 MB GGUF · merges same-speaker", "#f9a8d4", "#ec4899", fs=11.0),
        '  <line x1="712" y1="256" x2="768" y2="320" stroke="#4ade80" stroke-width="2.4" marker-end="url(#arrowGreen)"/>',
        '  <line x1="712" y1="462" x2="768" y2="400" stroke="#4ade80" stroke-width="2.4" marker-end="url(#arrowGreen)"/>',
        '  <rect x="776" y="164" width="460" height="390" rx="14" fill="#0f1f1a" stroke="#22c55e" stroke-opacity="0.6" stroke-width="1.6" filter="url(#cardShadow)"/>',
        f'  <text x="798" y="198" font-family="{FONT}" font-size="16" font-weight="700" fill="#86efac">3. Labeled Turns &amp; Subtitles</text>',
        f'  <text x="798" y="220" font-family="{MONO}" font-size="11.5" fill="#4ade80">Wall time: {B["diarization_11s_clip_total_ms"]} milliseconds ({B["diarization_speed_realtime"]}x real-time)</text>',
    ])
    for idx, (ts, spk, l1, l2, col, bg) in enumerate([
        ("0.01s -> 3.59s", "George (0.87)", "Good morning. How is the kitchen", "thermostat looking today?", "#38bdf8", "#0c2233"),
        ("4.32s -> 7.61s", "Heart (0.69)", "Everything looks great. The living", "room is 72 degrees.", "#f472b6", "#2a1224"),
        ("8.35s -> 11.10s", "George (0.83)", "Wonderful. Please keep the", "hallway lights dimmed.", "#38bdf8", "#0c2233"),
    ]):
        ty = 238 + idx * 82
        b4.append(f'  <rect x="798" y="{ty}" width="416" height="72" rx="10" fill="{bg}" stroke="{col}" stroke-opacity="0.55"/>')
        b4.append(f'  <text x="814" y="{ty + 21}" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{col}">[{escape(ts)}] {escape(spk)}</text>')
        b4.append(f'  <text x="814" y="{ty + 42}" font-family="{FONT}" font-size="13" fill="#f1f5f9">{escape(l1)}</text>')
        b4.append(f'  <text x="814" y="{ty + 60}" font-family="{FONT}" font-size="13" fill="#f1f5f9">{escape(l2)}</text>')
    b4.extend([
        pill(798, 498, 96, ".SRT", "#4ade80", "#22c55e", fs=11.0),
        pill(904, 498, 96, ".VTT", "#4ade80", "#22c55e", fs=11.0),
        pill(1010, 498, 96, ".JSON", "#4ade80", "#22c55e", fs=11.0),
        pill(1116, 498, 98, "Web UI", "#ffb347", "#ff7a00", fs=11.0),
        '  <rect x="44" y="582" width="1192" height="62" rx="12" fill="#131c2e" stroke="#26324a"/>',
        f'  <text x="640" y="610" text-anchor="middle" font-family="{FONT}" font-size="15.2" font-weight="700" fill="#f8fafc">Same pipeline works via CLI (--diarize --response-format srt), OpenAI HTTP (?diarize=true), and 1-click Web Console Download</text>',
        f'  <text x="640" y="631" text-anchor="middle" font-family="{FONT}" font-size="13" fill="#94a3b8">Verified 3/3 turns exact in both unsupervised clustering and enrolled speaker mode · 0 cloud uploads</text>',
    ])
    svg4 = svg_wrap(
        "Multi-Speaker Transcription & Subtitles in 0.3 Seconds Locally",
        "Cohere Transcribe 2.0 + WeSpeaker ResNet34-LM turn any multi-speaker recording into labeled subtitles",
        "\n".join(b4),
        "Zero cloud fees, zero Python, and works even on low-VRAM servers running --stt-no-align.",
        f"Source: {facts_rel} | {B['diarization_speed_realtime']}x real-time on SER7",
    )

    return [
        ("01-voice-pipeline-flow.svg", svg1),
        ("02-spoken-prose-before-after.svg", svg2),
        ("03-single-binary-footprint.svg", svg3),
        ("04-meeting-diarization-flow.svg", svg4),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="docs/facts/v0.5.0.json")
    ap.add_argument("--out-dir", default="docs/assets/v050")
    ap.add_argument("--png-dir", default="", help="Optional directory to also render 1600x900 PNGs via rsvg-convert")
    ap.add_argument("--png-width", type=int, default=1600)
    ap.add_argument("--png-height", type=int, default=900)
    args = ap.parse_args()

    with open(args.facts, "r", encoding="utf-8") as f:
        facts = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    if args.png_dir:
        os.makedirs(args.png_dir, exist_ok=True)

    rsvg = shutil.which("rsvg-convert") if args.png_dir else None
    for name, content in build_diagrams(facts, args.facts):
        if "\u2014" in content or "\u2013" in content:
            raise RuntimeError(f"Disallowed em/en dash found in {name}")
        svg_path = os.path.join(args.out_dir, name)
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Wrote {svg_path} ({len(content)} bytes)")
        if args.png_dir and rsvg:
            png_path = os.path.join(args.png_dir, name.replace(".svg", ".png"))
            subprocess.run([rsvg, "-w", str(args.png_width), "-h", str(args.png_height), svg_path, "-o", png_path], check=True)
            print(f"Rendered {png_path} ({args.png_width}x{args.png_height})")


if __name__ == "__main__":
    main()
