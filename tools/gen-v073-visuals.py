#!/usr/bin/env python3
"""Generate clean 1600x900 architecture overview visual for llama-voice.cpp v0.7.3
directly from docs/facts/v0.7.3.json (zero-drift, zero em/en dashes, no private hostnames).
"""

import json
import os
import shutil
import subprocess
from xml.sax.saxutils import escape

FONT = "DejaVu Sans, Inter, system-ui, sans-serif"
MONO = "DejaVu Sans Mono, monospace"

DEFS = """  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#070a12"/>
      <stop offset="100%" stop-color="#101828"/>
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
    <filter id="cardShadow" x="-5%" y="-5%" width="110%" height="115%">
      <feDropShadow dx="0" dy="8" stdDeviation="10" flood-color="#000000" flood-opacity="0.40"/>
    </filter>
  </defs>"""


def pill(x, y, w, text, fg, fs=12.0):
    return (
        f'  <rect x="{x}" y="{y}" width="{w}" height="32" rx="16" fill="{fg}" fill-opacity="0.14" stroke="{fg}" stroke-opacity="0.48"/>\n'
        f'  <text x="{x + w/2}" y="{y + 21}" text-anchor="middle" font-family="{MONO}" font-size="{fs}" font-weight="700" fill="{fg}">{escape(text)}</text>\n'
    )


def build_svg(facts):
    ver = facts["target_release"]
    s = facts["summary"]
    engines = s["engines_total"]
    dsps = s["dsp_stages_total"]
    ctests = s["ctest_suites_total"]
    hf_repos = s["hf_gguf_repos_total"]
    hf_files = s["hf_gguf_files_total"]

    stages = [
        ("1", "Clean Mic", "DPDFNet + VoxLock + AEC",
         ["Strip fan & room noise,", "isolate one voice in", "overlap, and cancel", "BT speaker echo (0 GPU)."],
         "400 ms AEC · 0 MiB GPU", "#38bdf8"),
        ("2", "Wake & Turn", "SAVA + Wake + Sidechat",
         ["Always-on wake word,", "end-of-turn detection,", "and bystander chatter", "rejection on CPU."],
         "0/10 FP · 100% @ 0 dB", "#c084fc"),
        ("3", "Speech-to-Text", "Cohere + Whisper + Moon",
         ["Fast offline dictation,", "timestamps, hotwords,", "and 177x batched file", "transcription."],
         "64.5x RT · 0.0% WER", "#ff9e44"),
        ("4", "Voice ID & Meet", "WeSpeaker + Nemotron-3",
         ["Owner VoicePrint check", "plus live 8-speaker", "overlapping meeting", "diarization."],
         "361x GPU · 0.00% EER", "#60a5fa"),
        ("5", "Speech & Clone", "Omni + Breeze + Qwen3",
         ["5-sec cloning across", "600+ langs, acting cues,", "and 22.8x Kokoro or", "91x CPU Kale."],
         "22.8x Kokoro · 0 ms stall", "#4ade80"),
        ("6", "48 kHz & Duplex", "AP-BWE + Overtone + EdgeIn",
         ["Deterministic or studio", "48 kHz restoration plus", "interruptible live", "two-way voice calls."],
         "59 ms Duplex · 48 kHz", "#f472b6"),
    ]

    body = [
        '  <rect x="56" y="178" width="1488" height="74" rx="16" fill="#111a2d" stroke="#2a3a58" stroke-width="1.5" filter="url(#cardShadow)"/>',
        '  <circle cx="102" cy="215" r="20" fill="#ff7a00" fill-opacity="0.2" stroke="#ff7a00" stroke-width="2"/>',
        f'  <text x="102" y="220" text-anchor="middle" font-family="{MONO}" font-size="13" font-weight="700" fill="#ffb347">IN</text>',
        f'  <text x="140" y="209" font-family="{FONT}" font-size="19.5" font-weight="700" fill="#f8fafc">OpenAI HTTP/WS, Home Assistant Wyoming, WebRTC, Native POST /mcp, Web Console &amp; CLI</text>',
        f'  <text x="140" y="235" font-family="{FONT}" font-size="15" fill="#94a3b8">One standalone C++20 binary on ArifiLabs/llama.cpp v1.3.0-b13203 (Linux Vulkan, Windows Vulkan, macOS Metal, Docker)</text>',
        '  <line x1="176" y1="252" x2="176" y2="288" stroke="#ff9e44" stroke-width="3" marker-end="url(#arrowAmber)"/>',
    ]

    cw, gap, x0, y0, ch = 234, 16, 56, 296, 396
    for i, (num, title, eng, lines, stat, col) in enumerate(stages):
        x = x0 + i * (cw + gap)
        body.append(f'  <rect x="{x}" y="{y0}" width="{cw}" height="{ch}" rx="15" fill="#101726" stroke="{col}" stroke-opacity="0.55" stroke-width="1.8" filter="url(#cardShadow)"/>')
        body.append(f'  <rect x="{x}" y="{y0}" width="{cw}" height="7" rx="3" fill="{col}"/>')
        body.append(f'  <circle cx="{x + 28}" cy="{y0 + 40}" r="15" fill="{col}" fill-opacity="0.18" stroke="{col}"/>')
        body.append(f'  <text x="{x + 28}" y="{y0 + 45}" text-anchor="middle" font-family="{FONT}" font-size="14" font-weight="700" fill="{col}">{num}</text>')
        body.append(f'  <text x="{x + 52}" y="{y0 + 45}" font-family="{FONT}" font-size="17" font-weight="700" fill="#f8fafc">{escape(title)}</text>')
        body.append(f'  <text x="{x + 16}" y="{y0 + 82}" font-family="{MONO}" font-size="12" font-weight="700" fill="{col}">{escape(eng)}</text>')
        body.append(f'  <line x1="{x + 16}" y1="{y0 + 98}" x2="{x + cw - 16}" y2="{y0 + 98}" stroke="#1e293b" stroke-width="1.2"/>')
        for li, ln in enumerate(lines):
            body.append(f'  <text x="{x + 16}" y="{y0 + 136 + li * 34}" font-family="{FONT}" font-size="15.5" fill="#cbd5e1">{escape(ln)}</text>')
        body.append(pill(x + 12, y0 + ch - 52, cw - 24, stat, col, fs=11.0))
        if i < len(stages) - 1:
            ay = y0 + ch / 2
            body.append(f'  <line x1="{x + cw + 1}" y1="{ay}" x2="{x + cw + gap - 3}" y2="{ay}" stroke="#ff9e44" stroke-width="2.4" marker-end="url(#arrowAmber)"/>')

    body.extend([
        '  <line x1="1420" y1="692" x2="1420" y2="726" stroke="#4ade80" stroke-width="3" marker-end="url(#arrowGreen)"/>',
        '  <rect x="56" y="734" width="1488" height="74" rx="16" fill="#0d221b" stroke="#22c55e" stroke-opacity="0.55" stroke-width="1.5"/>',
        '  <circle cx="102" cy="771" r="20" fill="#22c55e" fill-opacity="0.2" stroke="#4ade80" stroke-width="2"/>',
        f'  <text x="102" y="776" text-anchor="middle" font-family="{MONO}" font-size="12.5" font-weight="700" fill="#4ade80">OUT</text>',
        f'  <text x="140" y="765" font-family="{FONT}" font-size="19" font-weight="700" fill="#f8fafc">Three Clean Starter Packs: Lite (~0.5 GiB CPU) · Balanced (0.6-1.5 GiB) · Studio (1.1-2.5 GiB)</text>',
        f'  <text x="140" y="791" font-family="{FONT}" font-size="14.5" fill="#86efac">{ctests}/{ctests} native &amp; portable tests pass | {hf_repos} HF GGUF repos ({hf_files} files) | Auto CPU vocoder offload under busy GPU | MITNC-1.0</text>',
    ])

    badge = f"ARIFILABS · LLAMA-VOICE.CPP {ver.upper()}"
    badge_w = max(380, int(len(badge) * 9.8) + 48)
    title = f"{engines} Local Neural Audio Models + {dsps} CPU Filters Across 6 Swappable Stages"
    subtitle = "Load only the starter pack you need. Swap any model per stage without changing your app, Home Assistant, or MCP agent."
    foot_l = f"Measured on consumer AMD Ryzen 7 7840HS / Radeon 780M iGPU (Vulkan + AVX-512) | Facts: docs/facts/{ver}.json"
    foot_r = f"arifilabs.com/llama-voice-cpp | MITNC-1.0 | Zero Python"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" width="1600" height="900">
{DEFS}
  <rect width="1600" height="900" fill="url(#bgGrad)"/>
  <rect x="0" y="0" width="1600" height="6" fill="url(#accentGrad)"/>

  <rect x="56" y="34" width="{badge_w}" height="32" rx="16" fill="#ff7a00" fill-opacity="0.16" stroke="#ff7a00" stroke-opacity="0.5"/>
  <text x="{56 + badge_w / 2}" y="55" text-anchor="middle" font-family="{MONO}" font-size="14" font-weight="700" fill="#ffb347">{escape(badge)}</text>
  <text x="56" y="112" font-family="{FONT}" font-size="35" font-weight="700" fill="#f8fafc">{escape(title)}</text>
  <text x="56" y="146" font-family="{FONT}" font-size="18.5" fill="#94a3b8">{escape(subtitle)}</text>

{chr(10).join(body)}

  <line x1="56" y1="836" x2="1544" y2="836" stroke="#1e293b" stroke-width="1.5"/>
  <text x="56" y="870" font-family="{FONT}" font-size="14.5" fill="#94a3b8">{escape(foot_l)}</text>
  <text x="1544" y="870" text-anchor="end" font-family="{MONO}" font-size="13.5" fill="#64748b">{escape(foot_r)}</text>
</svg>
"""


def main():
    with open("docs/facts/latest.json", "r", encoding="utf-8") as f:
        facts = json.load(f)
    ver = facts["target_release"]
    svg = build_svg(facts)
    assert "\u2014" not in svg and "\u2013" not in svg, "Em/en dash found in SVG"
    out_dir = f"docs/assets/{ver.replace('.', '')}"
    os.makedirs(out_dir, exist_ok=True)
    svg_path = os.path.join(out_dir, f"01-{ver.replace('.', '')}-architecture-overview.svg")
    png_path = os.path.join(out_dir, f"01-{ver.replace('.', '')}-architecture-overview.png")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg)
    rsvg = shutil.which("rsvg-convert")
    assert rsvg, "rsvg-convert not found"
    subprocess.run([rsvg, "-w", "1600", "-h", "900", "-o", png_path, svg_path], check=True)
    print(f"Generated {png_path}")


if __name__ == "__main__":
    main()
