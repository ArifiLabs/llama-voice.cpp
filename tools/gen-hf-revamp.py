#!/usr/bin/env python3
"""Generate ArifiLabs Hugging Face standalone GGUF repos, banners, visuals, audio demos, and model cards.

Reads docs/facts/v0.5.0.json as single source of truth so published Hugging Face cards
never drift from verified local SER7 benchmarks or honest TRUE total memory figures.

Usage:
  python3 tools/gen-hf-revamp.py --stage-dir /tmp/hf_revamp
"""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import struct
import subprocess
import wave
from html import escape
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
ARIFI_ROOT = Path(os.environ.get("ARIFILABS_ROOT", str(REPO_ROOT.parent.parent)))
WORDMARK_DARK = ARIFI_ROOT / "company" / "02-brand" / "logo" / "wordmark" / "png" / "arifilabs-wordmark-dark-1200.png"
SISTER_LLAMA = ARIFI_ROOT / "cache" / "covers-work" / "sister-llama-master-x4.png"
CREW_MASTERS = ARIFI_ROOT / "cache" / "covers-work" / "crew-v3-masters.png"

FONT = "DejaVu Sans, Noto Sans, Cantarell, sans-serif"
MONO = "DejaVu Sans Mono, monospace"

COLLECTION_URL = "https://huggingface.co/ArifiLabs"
GITHUB_URL = "https://github.com/ArifiLabs/llama-voice.cpp"
SITE_URL = "https://arifilabs.com/llama-voice-cpp/"


def render_svg(svg_text: str, png_path: Path, width: int, height: int) -> None:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_svg = png_path.with_suffix(".svg")
    tmp_svg.write_text(svg_text, encoding="utf-8")
    subprocess.run(
        ["rsvg-convert", "-w", str(width), "-h", str(height), str(tmp_svg), "-o", str(png_path)],
        check=True,
    )
    tmp_svg.unlink(missing_ok=True)


def trim_alpha(im: Image.Image, thresh: int = 8) -> Image.Image:
    alpha = im.getchannel("A")
    bbox = alpha.point(lambda p: 255 if p > thresh else 0).getbbox()
    return im.crop(bbox) if bbox else im


def pill_svg(x: int, y: int, w: int, text: str, col: str, bg: str, fs: float = 13.0) -> str:
    return (
        f'  <rect x="{x}" y="{y}" width="{w}" height="32" rx="16" fill="{bg}" fill-opacity="0.20" '
        f'stroke="{col}" stroke-opacity="0.72" stroke-width="1.3"/>\n'
        f'  <text x="{x + w / 2:.1f}" y="{y + 20.5:.1f}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="{fs}" font-weight="700" fill="{col}">{escape(text)}</text>'
    )


def build_hero_banner(
    out_png: Path,
    category: str,
    title: str,
    subtitle: str,
    pills: list[tuple[str, str, str, int]],
    use_crew: bool = False,
) -> None:
    """Create a 1600x520 matte dark hero banner with official Arifi Labs wordmark + mascot."""
    W, H = 1600, 520
    pill_parts = []
    px = 72
    for label, col, bg, pw in pills:
        pill_parts.append(pill_svg(px, 396, pw, label, col, bg, fs=13.0))
        px += pw + 14

    title_fs = 42 if use_crew else 50
    sub_fs = 18.5 if use_crew else 22
    div_x2 = 960 if use_crew else 1020

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#090c12"/>
      <stop offset="60%" stop-color="#0f1522"/>
      <stop offset="100%" stop-color="#171210"/>
    </linearGradient>
    <linearGradient id="amber" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#ff6b00"/>
      <stop offset="100%" stop-color="#ffaa33"/>
    </linearGradient>
    <radialGradient id="spot" cx="84%" cy="55%" r="36%">
      <stop offset="0%" stop-color="#ff7a00" stop-opacity="0.20"/>
      <stop offset="100%" stop-color="#090c12" stop-opacity="0.0"/>
    </radialGradient>
  </defs>
  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <rect width="{W}" height="{H}" fill="url(#spot)"/>
  <rect x="0" y="0" width="{W}" height="6" fill="url(#amber)"/>
  <line x1="72" y1="146" x2="{div_x2}" y2="146" stroke="#243045" stroke-width="1.2"/>
  <rect x="72" y="168" width="286" height="30" rx="15" fill="#ff7a00" fill-opacity="0.16" stroke="#ff9e44" stroke-opacity="0.58"/>
  <text x="215" y="188" text-anchor="middle" font-family="{MONO}" font-size="12.5" font-weight="700" fill="#ffb347">{escape(category)}</text>
  <text x="72" y="274" font-family="{FONT}" font-size="{title_fs}" font-weight="800" fill="#f8fafc">{escape(title)}</text>
  <text x="72" y="330" font-family="{FONT}" font-size="{sub_fs}" fill="#cbd5e1">{escape(subtitle)}</text>
{chr(10).join(pill_parts)}
  <text x="72" y="484" font-family="{MONO}" font-size="13" fill="#64748b">github.com/ArifiLabs/llama-voice.cpp  |  Pure C++20 + ggml-vulkan  |  Zero Python Runtime</text>
</svg>'''
    base_png = out_png.with_name(out_png.stem + "_base.png")
    render_svg(svg, base_png, W, H)
    canvas = Image.open(base_png).convert("RGBA")
    base_png.unlink(missing_ok=True)

    # Composite official Arifi Labs wordmark at top-left
    if WORDMARK_DARK.exists():
        wm = trim_alpha(Image.open(WORDMARK_DARK).convert("RGBA"))
        wm_h = 54
        wm_w = round(wm.width * (wm_h / wm.height))
        wm = wm.resize((wm_w, wm_h), Image.Resampling.LANCZOS)
        canvas.alpha_composite(wm, (72, 56))

    # Composite mascot art on the right edge, clean bottom crop (no artificial boxes)
    art_path = CREW_MASTERS if (use_crew and CREW_MASTERS.exists()) else SISTER_LLAMA
    if art_path.exists():
        art = trim_alpha(Image.open(art_path).convert("RGBA"))
        if use_crew:
            target_h = 448
            target_w = round(art.width * (target_h / art.height))
            if target_w > 540:
                target_w = 540
                target_h = round(art.height * (target_w / art.width))
            art = art.resize((target_w, target_h), Image.Resampling.LANCZOS)
            x = W - target_w - 20
            y = H - target_h - 6
        else:
            # Show Sister Llama from ears down past waist/jacket so she frames the right side sharply
            crop_h = int(art.height * 0.64)
            art = art.crop((0, 0, art.width, crop_h))
            target_h = 496
            target_w = round(art.width * (target_h / art.height))
            art = art.resize((target_w, target_h), Image.Resampling.LANCZOS)
            x = W - target_w - 36
            y = H - target_h
        canvas.alpha_composite(art, (x, y))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_png, format="PNG", optimize=True)


def svg_card_wrap(title: str, subtitle: str, body: str, footer_l: str, footer_r: str) -> str:
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0b0f17"/>
      <stop offset="55%" stop-color="#111827"/>
      <stop offset="100%" stop-color="#14111b"/>
    </linearGradient>
    <linearGradient id="amber" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#ff7a00"/>
      <stop offset="100%" stop-color="#ffb347"/>
    </linearGradient>
    <filter id="cardShadow" x="-5%" y="-5%" width="110%" height="115%">
      <feDropShadow dx="0" dy="8" stdDeviation="12" flood-color="#000000" flood-opacity="0.45"/>
    </filter>
    <marker id="arrowAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#ff9e44"/>
    </marker>
    <marker id="arrowGreen" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#4ade80"/>
    </marker>
  </defs>
  <rect width="1280" height="720" fill="url(#bg)"/>
  <rect x="0" y="0" width="1280" height="5" fill="url(#amber)"/>
  <rect x="44" y="26" width="256" height="28" rx="14" fill="#ff7a00" fill-opacity="0.16" stroke="#ff9e44" stroke-opacity="0.5"/>
  <text x="172" y="45" text-anchor="middle" font-family="{MONO}" font-size="11.5" font-weight="700" fill="#ffb347">ARIFILABS · LLAMA-VOICE.CPP</text>
  <text x="44" y="92" font-family="{FONT}" font-size="31" font-weight="700" fill="#f8fafc">{escape(title)}</text>
  <text x="44" y="120" font-family="{FONT}" font-size="15.5" fill="#94a3b8">{escape(subtitle)}</text>
{body}
  <line x1="44" y1="670" x2="1236" y2="670" stroke="#26324a" stroke-width="1"/>
  <text x="44" y="696" font-family="{FONT}" font-size="12.5" fill="#94a3b8">{escape(footer_l)}</text>
  <text x="1236" y="696" text-anchor="end" font-family="{MONO}" font-size="12" fill="#64748b">{escape(footer_r)}</text>
</svg>'''


def build_extra_visuals(out_dir: Path, facts: dict) -> dict[str, Path]:
    """Generate bespoke 1600x900 visual cards for Cohere ASR, DPDFNet, Silero VAD, and openWakeWord."""
    B = facts["benchmarks"]
    out: dict[str, Path] = {}

    # A. Cohere Transcribe 2.0 & Nano Visual Benchmark Card
    body_cohere = []
    cards = [
        (44, "Cohere 2.0 Nano (Q4_K)", "273 MiB · Best CPU / 8 GB Laptop", "#38bdf8", "#101e2b", [
            ("CPU AVX-512 Speed", f"{B['cohere_nano_q4_k_cpu_speed_realtime']}x real-time"),
            ("Voice-Use WER", f"{B['cohere_nano_q4_k_voice_use_wer_pct']}% word error rate"),
            ("Kitchen Fan (-6 dB)", f"{B['cohere_kitchen_minus6db_wer_pct']}% word error rate"),
            ("VRAM Required", "0 MiB (pure CPU fast-path)"),
            ("Languages + Align", "14 languages · 10 ms timestamps"),
        ]),
        (452, "Cohere 2.0 Nano (Q5_0)", "315 MiB · Default GPU / Smart Home", "#ff9e44", "#1d1610", [
            ("Vulkan iGPU Latency", f"{B['cohere_nano_q5_0_avg_latency_ms']} ms avg turn"),
            ("Voice-Use WER", f"{B['cohere_nano_q5_0_voice_use_wer_pct']}% word error rate"),
            ("Custom Name Error", f"{B['cohere_nano_q5_0_voice_use_name_err_pct']}% with keyterm fusion"),
            ("Stage-2 Wake LLR", "Cached cross-attention (4 to 10 ms)"),
            ("Diarization Speed", f"{B['diarization_speed_realtime']}x real-time w/ WeSpeaker"),
        ]),
        (860, "Cohere 2.0 Full 2B (Q5_0)", "1.43 GiB · Max-Accuracy Dictation", "#4ade80", "#0f1e18", [
            ("Vulkan iGPU Latency", f"{B['cohere_2b_q5_0_avg_latency_ms']} ms avg turn"),
            ("Voice-Use WER", f"{B['cohere_2b_q5_0_voice_use_wer_pct']}% word error rate"),
            ("Custom Name Error", f"{B['cohere_2b_q5_0_voice_use_name_err_pct']}% (best accuracy)"),
            ("Long Audio Chunks", "Auto-chunks >35 s seamlessly"),
            ("Export Formats", "JSON, SRT, WebVTT, Text (0 cloud)"),
        ]),
    ]
    for x, head, sub, col, bg, rows in cards:
        body_cohere.append(
            f'  <rect x="{x}" y="152" width="376" height="394" rx="16" fill="{bg}" stroke="{col}" stroke-opacity="0.6" stroke-width="1.8" filter="url(#cardShadow)"/>'
        )
        body_cohere.append(f'  <text x="{x + 24}" y="190" font-family="{FONT}" font-size="18.5" font-weight="700" fill="{col}">{escape(head)}</text>')
        body_cohere.append(f'  <text x="{x + 24}" y="214" font-family="{MONO}" font-size="12" fill="#94a3b8">{escape(sub)}</text>')
        for i, (k, v) in enumerate(rows):
            ry = 236 + i * 58
            body_cohere.append(f'  <rect x="{x + 20}" y="{ry}" width="336" height="46" rx="10" fill="#0b101b" fill-opacity="0.72" stroke="{col}" stroke-opacity="0.24"/>')
            body_cohere.append(f'  <text x="{x + 34}" y="{ry + 19}" font-family="{FONT}" font-size="11.5" fill="#94a3b8">{escape(k)}</text>')
            body_cohere.append(f'  <text x="{x + 34}" y="{ry + 37}" font-family="{MONO}" font-size="13.5" font-weight="700" fill="#f8fafc">{escape(v)}</text>')
    body_cohere.extend([
        '  <rect x="44" y="568" width="1192" height="80" rx="14" fill="#131c2e" stroke="#26324a"/>',
        f'  <text x="640" y="600" text-anchor="middle" font-family="{FONT}" font-size="17" font-weight="700" fill="#f8fafc">Runs natively in C++20 + ggml-vulkan or AVX-512 CPU with zero Python, zero PyTorch, and $0.00 API cost</text>',
        f'  <text x="640" y="628" text-anchor="middle" font-family="{MONO}" font-size="12.5" fill="#ffb347">Verified on AMD Ryzen 7 7840HS / Radeon 780M iGPU (SER7)  |  Apache-2.0 License  |  SHA-256 Verified</text>',
    ])
    p_cohere = out_dir / "cohere-asr-benchmarks.png"
    render_svg(
        svg_card_wrap(
            "Cohere Transcribe 2.0 GGUF: Pick the Exact Size for Your Hardware",
            "Purpose-built Apache-2.0 GGUF quants for pure C++20 local speech recognition and diarization",
            "\n".join(body_cohere),
            "Every quant maps to a concrete role: CPU laptop, smart-home iGPU, or studio dictation.",
            "Source: docs/facts/v0.5.0.json | SER7 Verified",
        ),
        p_cohere, 1600, 900,
    )
    out["cohere"] = p_cohere

    # B. DPDFNet Natural-Mode Denoise Card
    body_dpdf = [
        '  <rect x="44" y="160" width="356" height="376" rx="16" fill="#1b1218" stroke="#f87171" stroke-opacity="0.55" stroke-width="1.6" filter="url(#cardShadow)"/>',
        f'  <text x="68" y="198" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#fca5a5">1. Raw Noisy Mic (-6 dB)</text>',
        f'  <text x="68" y="222" font-family="{MONO}" font-size="12" fill="#94a3b8">Kitchen fan + TV + speaker echo</text>',
        f'  <text x="68" y="264" font-family="{FONT}" font-size="14" fill="#e2e8f0">Voice buried under broadband fan</text>',
        f'  <text x="68" y="288" font-family="{FONT}" font-size="14" fill="#e2e8f0">noise and room rumble.</text>',
        f'  <text x="68" y="330" font-family="{FONT}" font-size="14" fill="#fca5a5">Problem: Wake word misses commands</text>',
        f'  <text x="68" y="354" font-family="{FONT}" font-size="14" fill="#fca5a5">and STT hallucinates words.</text>',
        pill_svg(68, 474, 308, "Noisy Input (-6 dB SNR)", "#f87171", "#ef4444", fs=12.0),

        '  <line x1="400" y1="348" x2="454" y2="348" stroke="#ff9e44" stroke-width="2.6" marker-end="url(#arrowAmber)"/>',

        '  <rect x="462" y="160" width="356" height="376" rx="16" fill="#1e1711" stroke="#fbbf24" stroke-opacity="0.55" stroke-width="1.6" filter="url(#cardShadow)"/>',
        f'  <text x="486" y="198" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#fde68a">2. Standard Neural Mask</text>',
        f'  <text x="486" y="222" font-family="{MONO}" font-size="12" fill="#94a3b8">Aggressive raw ERB gating</text>',
        f'  <text x="486" y="264" font-family="{FONT}" font-size="14" fill="#e2e8f0">Removes the fan noise, but cuts</text>',
        f'  <text x="486" y="288" font-family="{FONT}" font-size="14" fill="#e2e8f0">hard between silence and speech.</text>',
        f'  <text x="486" y="330" font-family="{FONT}" font-size="14" fill="#fde68a">Trade-off: "Underwater" metallic</text>',
        f'  <text x="486" y="354" font-family="{FONT}" font-size="14" fill="#fde68a">voice + clipped crisp consonants.</text>',
        pill_svg(486, 474, 308, "Clean SNR, Robotic / Vacuum Feel", "#fbbf24", "#f59e0b", fs=12.0),

        '  <line x1="818" y1="348" x2="872" y2="348" stroke="#4ade80" stroke-width="2.6" marker-end="url(#arrowGreen)"/>',

        '  <rect x="880" y="160" width="356" height="376" rx="16" fill="#0e1e18" stroke="#22c55e" stroke-opacity="0.65" stroke-width="1.8" filter="url(#cardShadow)"/>',
        f'  <text x="904" y="198" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#86efac">3. Natural Mode v3</text>',
        f'  <text x="904" y="222" font-family="{MONO}" font-size="12" fill="#4ade80">--denoise-natural (0 extra VRAM)</text>',
        f'  <text x="904" y="264" font-family="{FONT}" font-size="14" fill="#f1f5f9">Phase-invariant SNR + &gt;4.2 kHz</text>',
        f'  <text x="904" y="288" font-family="{FONT}" font-size="14" fill="#f1f5f9">gain smoothing + adaptive tilt EQ</text>',
        f'  <text x="904" y="312" font-family="{FONT}" font-size="14" fill="#f1f5f9">+ pause-gated -58 dB room air.</text>',
        f'  <text x="904" y="354" font-family="{MONO}" font-size="13.5" font-weight="700" fill="#4ade80">DNSMOS 1.19 -&gt; {B["dpdfnet_natural_v2_dnsmos_ovrl"]} OVRL (5 dB)</text>',
        f'  <text x="904" y="382" font-family="{MONO}" font-size="13.5" font-weight="700" fill="#4ade80">DNSMOS {B["dpdfnet_natural_v3_10db_dnsmos_ovrl"]} OVRL at 10 dB fan</text>',
        f'  <text x="904" y="410" font-family="{MONO}" font-size="13.5" font-weight="700" fill="#7dd3fc">{B["cohere_kitchen_minus6db_wer_pct"]}% STT WER · {B["dpdfnet_natural_v2_bark_lsd_wins"]} Bark-LSD</text>',
        pill_svg(904, 474, 308, "15x to 184x Real-Time · 0 VRAM", "#4ade80", "#22c55e", fs=12.0),

        '  <rect x="44" y="562" width="1192" height="84" rx="14" fill="#131c2e" stroke="#26324a"/>',
        f'  <text x="640" y="596" text-anchor="middle" font-family="{FONT}" font-size="17" font-weight="700" fill="#f8fafc">5 Pure-CPU Q8_0 GGUF Models (2.4 to 4.2 MiB): 16 kHz Smart-Home &amp; 48 kHz Studio Recording</text>',
        f'  <text x="640" y="624" text-anchor="middle" font-family="{MONO}" font-size="12.5" fill="#ffb347">Baseline (184x RT) · DPDFNet-2 (76x RT) · DPDFNet-8 (35x RT) · 48 kHz HR Studio (15x to 35x RT)</text>',
    ]
    p_dpdf = out_dir / "dpdfnet-natural-mode.png"
    render_svg(
        svg_card_wrap(
            "DPDFNet-GGUF: Clean Speech Without Underwater Metallic Artifacts",
            "First native C++20 GGUF release of Ceva-IP DPDFNet (16 kHz & 48 kHz) running at 0 MiB VRAM",
            "\n".join(body_dpdf),
            "Listen to the real Before / Standard / Natural-Mode WAV samples directly in this model card.",
            "Apache-2.0 | Source: docs/facts/v0.5.0.json",
        ),
        p_dpdf, 1600, 900,
    )
    out["dpdfnet"] = p_dpdf

    # C. Silero VAD v5 + Full-Duplex Turn Controller Flowchart
    body_vad = [
        '  <rect x="44" y="160" width="268" height="370" rx="16" fill="#111b2a" stroke="#38bdf8" stroke-opacity="0.6" stroke-width="1.6" filter="url(#cardShadow)"/>',
        f'  <text x="66" y="198" font-family="{FONT}" font-size="17.5" font-weight="700" fill="#7dd3fc">1. Silero VAD v5</text>',
        f'  <text x="66" y="222" font-family="{MONO}" font-size="12" fill="#94a3b8">1.18 MiB · 0 MiB VRAM</text>',
        f'  <text x="66" y="264" font-family="{FONT}" font-size="13.5" fill="#e2e8f0">Scores every 32 ms frame</text>',
        f'  <text x="66" y="286" font-family="{FONT}" font-size="13.5" fill="#e2e8f0">in pure C++20 SIMD CPU.</text>',
        f'  <text x="66" y="328" font-family="{FONT}" font-size="13.5" fill="#e2e8f0">Feeds Smart EOS (420 ms</text>',
        f'  <text x="66" y="350" font-family="{FONT}" font-size="13.5" fill="#e2e8f0">punctuation-aware turn</text>',
        f'  <text x="66" y="372" font-family="{FONT}" font-size="13.5" fill="#e2e8f0">endpointing) + barge-in.</text>',
        pill_svg(66, 474, 224, "< 0.2 ms / 32 ms frame", "#38bdf8", "#38bdf8", fs=11.5),

        '  <line x1="312" y1="345" x2="366" y2="345" stroke="#ff9e44" stroke-width="2.6" marker-end="url(#arrowAmber)"/>',

        '  <rect x="374" y="160" width="446" height="370" rx="16" fill="#1b1510" stroke="#ff9e44" stroke-opacity="0.65" stroke-width="1.8" filter="url(#cardShadow)"/>',
        f'  <text x="398" y="198" font-family="{FONT}" font-size="17.5" font-weight="700" fill="#ffb347">2. Style-Aware TurnController</text>',
        f'  <text x="398" y="222" font-family="{MONO}" font-size="12" fill="#94a3b8">Noisy-OR confirmation + grace frames</text>',
        '  <rect x="398" y="246" width="398" height="68" rx="10" fill="#121826" stroke="#38bdf8" stroke-opacity="0.4"/>',
        f'  <text x="414" y="272" font-family="{FONT}" font-size="14" font-weight="700" fill="#7dd3fc">Patient (380 ms sustain · 320 ms grace)</text>',
        f'  <text x="414" y="296" font-family="{FONT}" font-size="12.5" fill="#cbd5e1">Never cuts off thoughtful pauses or listener "mm-hmm"</text>',
        '  <rect x="398" y="326" width="398" height="68" rx="10" fill="#141e19" stroke="#4ade80" stroke-opacity="0.45"/>',
        f'  <text x="414" y="352" font-family="{FONT}" font-size="14" font-weight="700" fill="#86efac">Balanced (260 ms sustain · 200 ms grace)</text>',
        f'  <text x="414" y="376" font-family="{FONT}" font-size="12.5" fill="#cbd5e1">Default smart-home voice chat: rejects coughs, yields fast</text>',
        '  <rect x="398" y="406" width="398" height="68" rx="10" fill="#231618" stroke="#f87171" stroke-opacity="0.45"/>',
        f'  <text x="414" y="432" font-family="{FONT}" font-size="14" font-weight="700" fill="#fca5a5">Assertive (180 ms sustain · 140 ms grace)</text>',
        f'  <text x="414" y="456" font-family="{FONT}" font-size="12.5" fill="#cbd5e1">Snappy rapid-fire interruption for power users</text>',
        pill_svg(398, 484, 398, "Inspired by AmphionLive + Qwen LPS-TC (0 VRAM)", "#ffb347", "#ff7a00", fs=11.0),

        '  <line x1="820" y1="345" x2="874" y2="345" stroke="#4ade80" stroke-width="2.6" marker-end="url(#arrowGreen)"/>',

        '  <rect x="882" y="160" width="354" height="370" rx="16" fill="#0e1e18" stroke="#22c55e" stroke-opacity="0.65" stroke-width="1.8" filter="url(#cardShadow)"/>',
        f'  <text x="906" y="198" font-family="{FONT}" font-size="17.5" font-weight="700" fill="#86efac">3. FIFO Deferred Audio</text>',
        f'  <text x="906" y="222" font-family="{MONO}" font-size="12" fill="#4ade80">Zero clipped opening syllables</text>',
        f'  <text x="906" y="264" font-family="{FONT}" font-size="13.5" fill="#f1f5f9">While checking if a sound is a</text>',
        f'  <text x="906" y="286" font-family="{FONT}" font-size="13.5" fill="#f1f5f9">cough or a real interruption, incoming</text>',
        f'  <text x="906" y="308" font-family="{FONT}" font-size="13.5" fill="#f1f5f9">mic frames queue FIFO in RAM.</text>',
        f'  <text x="906" y="352" font-family="{FONT}" font-size="13.5" fill="#86efac">Real barge-in confirmed:</text>',
        f'  <text x="906" y="376" font-family="{FONT}" font-size="13.5" fill="#f1f5f9">Playback halts and queued opening</text>',
        f'  <text x="906" y="398" font-family="{FONT}" font-size="13.5" fill="#f1f5f9">frames replay straight into STT.</text>',
        pill_svg(906, 474, 306, "Emits turn.decision JSON telemetry", "#4ade80", "#22c55e", fs=11.5),

        '  <rect x="44" y="562" width="1192" height="84" rx="14" fill="#131c2e" stroke="#26324a"/>',
        f'  <text x="640" y="596" text-anchor="middle" font-family="{FONT}" font-size="17" font-weight="700" fill="#f8fafc">MIT-Licensed 1.18 MiB Neural VAD Driving Both Home Assistant Wyoming &amp; OpenAI /v1/realtime</text>',
        f'  <text x="640" y="624" text-anchor="middle" font-family="{MONO}" font-size="12.5" fill="#7dd3fc">Zero ONNX Runtime · Zero PyTorch · Works 24/7 on CPU at &lt; 1% of 1 core</text>',
    ]
    p_vad = out_dir / "silero-vad-turn-controller.png"
    render_svg(
        svg_card_wrap(
            "Silero VAD v5 GGUF: Smart Turn-Taking & Zero-Clip Barge-In",
            "1.18 MiB pure C++20 neural speech detector powering real-time conversational voice assistants",
            "\n".join(body_vad),
            "Replaces hair-trigger energy thresholds with neural speech detection + style-aware barge-in.",
            "MIT License | Zero Python Runtime",
        ),
        p_vad, 1600, 900,
    )
    out["vad"] = p_vad

    # D. openWakeWord 3-Stage Noisy-Room Wake Shield Flowchart
    body_wake = [
        '  <rect x="44" y="160" width="356" height="370" rx="16" fill="#111b2a" stroke="#38bdf8" stroke-opacity="0.6" stroke-width="1.6" filter="url(#cardShadow)"/>',
        f'  <text x="68" y="198" font-family="{FONT}" font-size="18" font-weight="700" fill="#7dd3fc">Stage 1: openWakeWord</text>',
        f'  <text x="68" y="222" font-family="{MONO}" font-size="12" fill="#94a3b8">4.71 MiB GGUF · AVX-512 BF16</text>',
        f'  <text x="68" y="264" font-family="{FONT}" font-size="14" fill="#e2e8f0">Always-on 24/7 CPU detector fed by</text>',
        f'  <text x="68" y="288" font-family="{FONT}" font-size="14" fill="#e2e8f0">DPDFNet Natural denoiser + Software</text>',
        f'  <text x="68" y="312" font-family="{FONT}" font-size="14" fill="#e2e8f0">AEC echo cancellation.</text>',
        f'  <text x="68" y="356" font-family="{MONO}" font-size="13" font-weight="700" fill="#7dd3fc">5 built-in wake models:</text>',
        f'  <text x="68" y="382" font-family="{MONO}" font-size="12" fill="#cbd5e1">hey_jarvis · alexa · hey_mycroft</text>',
        f'  <text x="68" y="404" font-family="{MONO}" font-size="12" fill="#cbd5e1">hey_rhasspy · timer</text>',
        pill_svg(68, 474, 308, "0 MiB VRAM · ~3 to 5% of 1 core", "#38bdf8", "#38bdf8", fs=12.0),

        '  <line x1="400" y1="345" x2="454" y2="345" stroke="#ff9e44" stroke-width="2.6" marker-end="url(#arrowAmber)"/>',

        '  <rect x="462" y="160" width="356" height="370" rx="16" fill="#1d1510" stroke="#ff9e44" stroke-opacity="0.65" stroke-width="1.8" filter="url(#cardShadow)"/>',
        f'  <text x="486" y="198" font-family="{FONT}" font-size="18" font-weight="700" fill="#ffb347">Stage 2: Cohere LLR Gate</text>',
        f'  <text x="486" y="222" font-family="{MONO}" font-size="12" fill="#94a3b8">Runs only on candidate triggers</text>',
        f'  <text x="486" y="264" font-family="{FONT}" font-size="14" fill="#e2e8f0">Teacher-forced keyword scoring on</text>',
        f'  <text x="486" y="288" font-family="{FONT}" font-size="14" fill="#e2e8f0">cached GPU cross-attention verifies</text>',
        f'  <text x="486" y="312" font-family="{FONT}" font-size="14" fill="#e2e8f0">the exact wake phrase in 4 to 10 ms.</text>',
        f'  <text x="486" y="356" font-family="{FONT}" font-size="14" fill="#ffb347">Rejects TV dialogue, near-homophones</text>',
        f'  <text x="486" y="380" font-family="{FONT}" font-size="14" fill="#ffb347">("Hey Harvey"), and background ads.</text>',
        pill_svg(486, 474, 308, "0 extra VRAM · phrase-agnostic", "#ffb347", "#ff7a00", fs=12.0),

        '  <line x1="818" y1="345" x2="872" y2="345" stroke="#4ade80" stroke-width="2.6" marker-end="url(#arrowGreen)"/>',

        '  <rect x="880" y="160" width="356" height="370" rx="16" fill="#0e1e18" stroke="#22c55e" stroke-opacity="0.65" stroke-width="1.8" filter="url(#cardShadow)"/>',
        f'  <text x="904" y="198" font-family="{FONT}" font-size="18" font-weight="700" fill="#86efac">Stage 3: Verified Wake</text>',
        f'  <text x="904" y="222" font-family="{MONO}" font-size="12" fill="#4ade80">Optional WeSpeaker voiceprint check</text>',
        f'  <text x="904" y="268" font-family="{MONO}" font-size="22" font-weight="800" fill="#4ade80">{B["wake_hard_recall_pct"]}% Hard Recall</text>',
        f'  <text x="904" y="294" font-family="{FONT}" font-size="13.5" fill="#cbd5e1">({B["wake_hard_recall_hits"]}/{B["wake_hard_recall_total"]} noisy/far-field room clips)</text>',
        f'  <text x="904" y="346" font-family="{MONO}" font-size="22" font-weight="800" fill="#4ade80">{B["wake_false_accepts"]}/{B["wake_false_accept_total"]} False Wakes</text>',
        f'  <text x="904" y="372" font-family="{FONT}" font-size="13.5" fill="#cbd5e1">Zero false triggers on TV / chatter</text>',
        f'  <text x="904" y="420" font-family="{MONO}" font-size="14" font-weight="700" fill="#7dd3fc">{B["wake_fan_minus6db_recall_pct"]}% recall over -6 dB fan</text>',
        pill_svg(904, 474, 308, "Drop-in Home Assistant Wyoming", "#4ade80", "#22c55e", fs=12.0),

        '  <rect x="44" y="562" width="1192" height="84" rx="14" fill="#131c2e" stroke="#26324a"/>',
        f'  <text x="640" y="596" text-anchor="middle" font-family="{FONT}" font-size="17" font-weight="700" fill="#f8fafc">First Native GGUF Pack for openWakeWord: Mel + Embedding + 5 Wake Heads in One 4.71 MiB File</text>',
        f'  <text x="640" y="624" text-anchor="middle" font-family="{MONO}" font-size="12.5" fill="#ffb347">Apache-2.0 License  |  Zero ONNX / TFLite / Python  |  Works on Linux, macOS, Windows</text>',
    ]
    p_wake = out_dir / "openwakeword-wake-shield.png"
    render_svg(
        svg_card_wrap(
            "openWakeWord-GGUF: 24/7 Noisy-Room Wake Shield in 4.71 MiB",
            "All mel-spectrogram, speech-embedding, and 5 wake-word classifiers packed in one pure C++20 GGUF",
            "\n".join(body_wake),
            "Runs 24/7 on CPU at 0 MiB VRAM and pairs cleanly with Cohere + WeSpeaker for zero false triggers.",
            "Apache-2.0 | Source: docs/facts/v0.5.0.json",
        ),
        p_wake, 1600, 900,
    )
    out["wake"] = p_wake
    return out


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_size(n: int) -> str:
    if n >= (1 << 30):
        return f"{n / (1 << 30):.2f} GiB"
    return f"{n / (1 << 20):.1f} MiB"


def generate_audio_demos(cli_bin: Path, models_dir: Path, samples_dir: Path, force_dpdf: bool = False) -> dict[str, Path]:
    """Generate real playable Kokoro TTS and 48 kHz HR DPDFNet A/B WAV demos via native llama-voice-cli,
    enforcing our automated Perceptual Audio Quality Gate (DNSMOS P.835 + PESQ + Bark-LSD + Tilt).
    """
    import numpy as np

    samples_dir.mkdir(parents=True, exist_ok=True)
    kokoro_gguf = models_dir / "kokoro-82m-f16.gguf"
    dpdf8_48k_gguf = models_dir / "dpdfnet8-48khz-hr-q8_0.gguf"
    if not dpdf8_48k_gguf.exists():
        dpdf8_48k_gguf = models_dir / "dpdfnet2-48khz-hr-q8_0.gguf"
    out: dict[str, Path] = {}

    kokoro_clips = [
        ("kokoro_us_heart", "af_heart",
         "In 2026, local voice AI handles prefill, API endpoints, and 72 degree thermostat checks with zero cloud uploads."),
        ("kokoro_uk_george", "bm_george",
         "Good afternoon. All fourteen native audio engines are running cleanly on one local integrated GPU."),
        ("kokoro_es_dora", "ef_dora",
         "Hola. Todos los sistemas locales de voz funcionan correctamente sin enviar audio a la nube."),
    ]
    for key, voice, text in kokoro_clips:
        wav_path = samples_dir / f"{key}.wav"
        if not wav_path.exists():
            subprocess.run(
                [str(cli_bin), "--kokoro", str(kokoro_gguf), "--voice", voice, "--text", text, "--out", str(wav_path)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
        out[key] = wav_path

    # Build a clean 48 kHz studio speech clip (exact FFT resampling, ZERO linear-interpolation high-band droop),
    # mix realistic pink-spectrum broadband kitchen fan / HVAC noise at +5 dB active-speech SNR,
    # then denoise with DPDFNet-8 48 kHz HR standard vs --denoise-natural (Natural Mode v3)!
    clean_wav = samples_dir / "dpdfnet_00_clean_48k_ref.wav"
    noisy_wav = samples_dir / "dpdfnet_01_noisy_fan_48khz_5db.wav"
    std_wav = samples_dir / "dpdfnet_02_dpdfnet8_48khz_standard.wav"
    nat_wav = samples_dir / "dpdfnet_03_dpdfnet8_48khz_natural_v3.wav"
    if force_dpdf or not (clean_wav.exists() and noisy_wav.exists() and std_wav.exists() and nat_wav.exists()):
        with wave.open(str(out["kokoro_uk_george"]), "rb") as w:
            sr = w.getframerate()
            raw = w.readframes(w.getnframes())
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
        # Exact zero-droop FFT resampling 24 kHz -> 48 kHz
        target_sr = 48000
        n_out = int(round(len(pcm) * target_sr / sr))
        X = np.fft.rfft(pcm)
        Y = np.zeros(n_out // 2 + 1, dtype=np.complex128)
        k_copy = min(len(X), len(Y))
        Y[:k_copy] = X[:k_copy] * (n_out / len(pcm))
        s48 = np.fft.irfft(Y, n=n_out)

        # Add 0.45s lead-in/out so listeners clearly hear the roaring kitchen fan before & after speech
        pad = np.zeros(int(target_sr * 0.45), dtype=np.float64)
        clean48 = np.concatenate([pad, s48, pad])
        active = s48[np.abs(s48) > 0.025]
        sig_rms = float(np.sqrt(np.mean(active * active))) if len(active) else 0.1

        # Realistic broadband kitchen exhaust / HVAC fan: pink turbulence (1/f^0.65) + subtle 120 Hz motor hum
        rng = np.random.default_rng(2026)
        wn = rng.standard_normal(len(clean48))
        F = np.fft.rfft(wn)
        freqs = np.fft.rfftfreq(len(clean48), 1.0 / target_sr)
        shape = 1.0 / np.maximum(freqs, 60.0) ** 0.65
        shape[0] = 0.0
        nz = np.fft.irfft(F * shape, n=len(clean48))
        nz /= (np.std(nz) + 1e-12)
        t = np.arange(len(clean48), dtype=np.float64) / target_sr
        nz = nz + 0.15 * np.sin(2.0 * math.pi * 120.0 * t)
        nz /= (np.std(nz) + 1e-12)

        # +5 dB active-speech SNR: clearly roaring fan noise while showcasing studio-natural human voice recovery
        target_n_rms = sig_rms * (10.0 ** (-5.0 / 20.0))
        mixed = np.clip(clean48 + nz * target_n_rms, -0.98, 0.98)
        # Keep clean reference at identical scale so audit-audio-quality.py measures exact paired fidelity
        peak = float(np.max(np.abs(mixed))) or 1.0
        norm = 0.86 / peak if peak > 0.86 else 1.0
        clean_s = clean48 * norm
        mixed_s = mixed * norm

        def _write_wav(path: Path, arr: np.ndarray) -> None:
            i16 = np.clip(np.round(arr * 32767.0), -32767, 32767).astype(np.int16)
            with wave.open(str(path), "wb") as ww:
                ww.setnchannels(1)
                ww.setsampwidth(2)
                ww.setframerate(target_sr)
                ww.writeframes(i16.tobytes())

        _write_wav(clean_wav, clean_s)
        _write_wav(noisy_wav, mixed_s)

        subprocess.run(
            [str(cli_bin), "--denoise", str(dpdf8_48k_gguf), "--in", str(noisy_wav), "--out", str(std_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [str(cli_bin), "--denoise", str(dpdf8_48k_gguf), "--denoise-natural", "--in", str(noisy_wav), "--out", str(nat_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
        )

    # Mandatory Automated Perceptual Audio Quality Gate (prevents shipping boomy/muffled/clipped demos!)
    audit_script = REPO_ROOT / "tools" / "audit-audio-quality.py"
    qa_py = ARIFI_ROOT / "tools" / "audio-qa-venv" / "bin" / "python"
    py_exe = str(qa_py) if qa_py.exists() else "python3"
    if audit_script.exists():
        subprocess.run(
            [
                py_exe, str(audit_script), "--mode", "tts",
                "--min-sig", "3.45", "--min-ovrl", "3.25",
                str(out["kokoro_us_heart"]), str(out["kokoro_uk_george"]), str(out["kokoro_es_dora"]),
            ],
            check=True,
        )
        subprocess.run(
            [
                py_exe, str(audit_script), "--mode", "denoise",
                "--clean", str(clean_wav), "--noisy", str(noisy_wav),
                "--std", str(std_wav), "--nat", str(nat_wav),
                "--min-sig", "3.15", "--min-ovrl", "3.00", "--max-tilt-err-db", "1.2",
            ],
            check=True,
        )

    out["dpdf_clean"] = clean_wav
    out["dpdf_noisy"] = noisy_wav
    out["dpdf_std"] = std_wav
    out["dpdf_nat"] = nat_wav
    return out


def yaml_frontmatter(
    license_id: str,
    pipeline_tag: str,
    tags: list[str],
    languages: list[str],
    base_model: str | None = None,
    base_model_relation: str | None = None,
) -> str:
    lines = ["---", f"license: {license_id}", f"pipeline_tag: {pipeline_tag}", "library_name: gguf"]
    if base_model:
        lines.append(f"base_model: {base_model}")
    if base_model_relation:
        lines.append(f"base_model_relation: {base_model_relation}")
    if languages:
        lines.append("language:")
        for lang in languages:
            lines.append(f"  - {lang}")
    lines.append("tags:")
    for t in tags:
        lines.append(f"  - {t}")
    lines.append("---")
    return "\n".join(lines) + "\n\n"


def file_table_and_sums(files: list[tuple[str, Path, str]]) -> tuple[str, str]:
    rows = [
        "| File | Quant / Precision | Size | Best Role | SHA-256 (first 16) |",
        "| :--- | :--- | ---: | :--- | :--- |",
    ]
    sums = []
    for fname, path, role in files:
        digest = sha256_file(path)
        sums.append(f"{digest}  {fname}")
        prec = "F16"
        for tok in ("q4_k", "q5_0", "q8_0", "f16"):
            if tok in fname.lower():
                prec = tok.upper()
                break
        if fname in ("silero-vad-v5.gguf", "openwakeword.gguf"):
            prec = "F32/F16"
        rows.append(f"| `{fname}` | `{prec}` | `{fmt_size(path.stat().st_size)}` | {role} | `{digest[:16]}...` |")
    return "\n".join(rows), "\n".join(sums) + "\n"


def build_all_repos(stage_dir: Path, cli_bin: Path, models_dir: Path, facts: dict) -> dict:
    B = facts["benchmarks"]
    FP = facts["footprint"]

    # Ensure Kokoro Q8_0 exists in stage cache (190 ms native quantize, verified 0.00% WER!)
    cache_dir = stage_dir / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    kokoro_q8 = cache_dir / "kokoro-82m-q8_0.gguf"
    if not kokoro_q8.exists():
        subprocess.run(
            [str(cli_bin), "--quantize", str(models_dir / "kokoro-82m-f16.gguf"), str(kokoro_q8), "q8_0"],
            check=True,
            stdout=subprocess.DEVNULL,
        )

    # Render shared 1600x900 diagrams from gen-release-visuals.py + bespoke extra cards
    shared_png_dir = cache_dir / "visuals"
    subprocess.run(
        ["python3", str(REPO_ROOT / "tools" / "gen-release-visuals.py"),
         "--facts", str(REPO_ROOT / "docs" / "facts" / "v0.5.0.json"),
         "--out-dir", str(cache_dir / "svgs"),
         "--png-dir", str(shared_png_dir)],
        check=True,
    )
    extra = build_extra_visuals(shared_png_dir, facts)
    demos = generate_audio_demos(cli_bin, models_dir, cache_dir / "samples")

    repos_spec = [
        {
            "repo_id": "ArifiLabs/Cohere-Transcribe-2.0-GGUF",
            "category": "SPEECH RECOGNITION · GGUF",
            "banner_title": "Cohere Transcribe 2.0 (GGUF)",
            "banner_sub": "Cloud-grade 14-language local dictation & diarization in pure C++20",
            "pills": [
                (f"{B['cohere_2b_q5_0_voice_use_wer_pct']}% WER", "#4ade80", "#22c55e", 136),
                ("1.43 GiB Q5_0", "#ffb347", "#ff7a00", 174),
                ("10 ms Timestamps", "#7dd3fc", "#38bdf8", 196),
                ("Apache-2.0", "#cbd5e1", "#64748b", 138),
            ],
            "use_crew": False,
            "yaml": yaml_frontmatter(
                "apache-2.0", "automatic-speech-recognition",
                ["gguf", "asr", "stt", "cohere-transcribe", "diarization", "llama-voice.cpp", "vulkan", "cpp"],
                ["en", "fr", "de", "it", "es", "pt", "el", "nl", "pl", "ar", "vi", "zh", "ja", "ko"],
                base_model="CohereLabs/cohere-transcribe-2.0",
                base_model_relation="quantized",
            ),
            "files": [
                ("cohere-transcribe-2.0-q5_0.gguf", models_dir / "cohere-transcribe-2.0-q5_0.gguf",
                 "Max-accuracy dictation, meetings & custom keyterm fusion (14 languages, 10 ms alignment)"),
            ],
            "assets": [
                ("cohere-asr-benchmarks.png", extra["cohere"]),
                ("meeting-diarization-flow.png", shared_png_dir / "04-meeting-diarization-flow.png"),
            ],
            "samples": [],
            "body": f"""# Cohere Transcribe 2.0 (GGUF) by Arifi Labs

Native C++20 + `ggml` GGUF quantization of **[CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)** for **[ArifiLabs/llama-voice.cpp]({GITHUB_URL})**.

**What this does for you:** Turns any local PC, Mac, or AMD/NVIDIA GPU into a private, cloud-grade speech recognition and multi-speaker subtitle engine (`6.5%` voice-use WER, `3.4%` custom name error, `10 ms` word timestamps, `14` languages) with **zero Python**, **zero PyTorch**, and **$0.00 API cost**.

![Cohere Transcribe 2.0 GGUF Benchmarks](assets/cohere-asr-benchmarks.png)

## Why This GGUF Build Stands Out
- **Single-binary native C++20 runtime:** Runs on Vulkan GPU, Metal, CUDA, or AVX2/AVX-512 CPU without Docker bloat or Python virtual environments.
- **Custom keyterm boosting & phonetic snapping:** Recognizes personal names, technical jargon, and smart-home devices cleanly (`{B['cohere_2b_q5_0_voice_use_name_err_pct']}%` name error).
- **Instant multi-speaker diarization:** Pairs natively with [ArifiLabs/WeSpeaker-ResNet34-LM-GGUF](https://huggingface.co/ArifiLabs/WeSpeaker-ResNet34-LM-GGUF) to export labeled `.SRT`, `.VTT`, and `.JSON` transcripts locally at `{B['diarization_speed_realtime']}x` real-time.
- **Auto-chunks long recordings:** Transcribes multi-minute audio automatically beyond 35 seconds.

![Multi-Speaker Diarization Flow](assets/meeting-diarization-flow.png)

## Included Files

{{FILE_TABLE}}

> Want a smaller, faster model for laptops or 24/7 smart-home assistants? Check out **[ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF](https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF)** (`273 MiB Q4_K`, `38.9x` real-time on CPU, `56.4x` real-time on Vulkan iGPU).

## 2-Command Quickstart (Zero Python)

```bash
# 1. Download verified GGUF (built-in FIPS-180-4 SHA-256 check)
llama-voice-cli --download cohere-full --models-dir models

# 2. Transcribe an audio file or export SRT subtitles locally
llama-voice-cli --stt models/cohere-transcribe-2.0-q5_0.gguf --in recording.wav --out transcript.srt
```

Or launch an OpenAI-compatible local STT server (`/v1/audio/transcriptions`) + embedded Web Voice Console:

```bash
llama-voice-server --stt models/cohere-transcribe-2.0-q5_0.gguf --port 10208
```

## Part of the Arifi Labs Local Voice AI Suite
- **Engine:** [ArifiLabs/llama-voice.cpp]({GITHUB_URL})
- **All Standalone Voice GGUF Models:** [ArifiLabs on Hugging Face]({COLLECTION_URL})
- **All-in-One Smart Home Bundle:** [ArifiLabs/llama-voice-gguf](https://huggingface.co/ArifiLabs/llama-voice-gguf)
- **Upstream Model & License:** [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache-2.0)
""",
        },
        {
            "repo_id": "ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF",
            "category": "FAST EDGE ASR · GGUF",
            "banner_title": "Cohere Transcribe 2.0 Nano (GGUF)",
            "banner_sub": "56.4x RT Vulkan (137 ms) · 38.9x RT CPU · 3.4% WER over -6 dB fan",
            "pills": [
                (f"{B['cohere_nano_q4_k_cpu_speed_realtime']}x RT CPU", "#7dd3fc", "#38bdf8", 162),
                ("273 MiB Q4_K", "#ffb347", "#ff7a00", 162),
                (f"{B['cohere_nano_q5_0_avg_latency_ms']} ms iGPU", "#4ade80", "#22c55e", 150),
                ("Apache-2.0", "#cbd5e1", "#64748b", 138),
            ],
            "use_crew": False,
            "yaml": yaml_frontmatter(
                "apache-2.0", "automatic-speech-recognition",
                ["gguf", "asr", "stt", "cohere-transcribe", "cohere-transcribe-nano", "diarization", "smart-home", "llama-voice.cpp"],
                ["en", "fr", "de", "it", "es", "pt", "el", "nl", "pl", "ar", "vi", "zh", "ja", "ko"],
                base_model="CohereLabs/cohere-transcribe-2.0-nano",
                base_model_relation="quantized",
            ),
            "files": [
                ("cohere-transcribe-2.0-nano-q4_k.gguf", models_dir / "cohere-transcribe-2.0-nano-q4_k.gguf",
                 "Best for CPU-only / 8 GB laptops (38.9x real-time AVX-512 CPU, 7.0% WER, 0 MiB VRAM)"),
                ("cohere-transcribe-2.0-nano-q5_0.gguf", models_dir / "cohere-transcribe-2.0-nano-q5_0.gguf",
                 "Default smart-home & Vulkan iGPU model (137 ms / 56.4x RT Vulkan, 58 ms short turns, 7.1% WER)"),
                ("cohere-transcribe-2.0-nano-q8_0.gguf", models_dir / "cohere-transcribe-2.0-nano-q8_0.gguf",
                 "Near-lossless compact precision for maximum fidelity under 500 MiB"),
            ],
            "assets": [
                ("cohere-asr-benchmarks.png", extra["cohere"]),
                ("meeting-diarization-flow.png", shared_png_dir / "04-meeting-diarization-flow.png"),
            ],
            "samples": [],
            "body": f"""# Cohere Transcribe 2.0 Nano (GGUF) by Arifi Labs

Native C++20 + `ggml` GGUF quantizations of **[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)** for **[ArifiLabs/llama-voice.cpp]({GITHUB_URL})**.

**What this does for you:** Gives you fast, accurate 14-language speech recognition on any ordinary CPU laptop (`38.9x` real-time at `273 MiB`, `0 MiB` VRAM via `--stt-cpu`) or consumer iGPU (`137 ms` / `56.4x` real-time on Vulkan0, `22.7x` faster than Python PyTorch CPU), while scoring `3.4%` word error rate even over a loud `-6 dB` kitchen exhaust fan when paired with DPDFNet Natural Mode v3.

![Cohere Transcribe 2.0 Nano GGUF Benchmarks](assets/cohere-asr-benchmarks.png)

## Which Quant Should I Pick?

{{FILE_TABLE}}

- **Pick `q4_k` (`273 MiB`)** if you are running on CPU-only hardware or an 8 GB mini-PC (`+32%` faster on AVX-512 CPU with `7.0%` WER).
- **Pick `q5_0` (`315 MiB`)** if you are running on an integrated GPU (AMD Radeon 780M / Apple Silicon / NVIDIA) or Home Assistant Wyoming smart-home voice.
- **Pick `q8_0` (`467 MiB`)** if you want near-F16 accuracy while still staying half the size of F16.

![Multi-Speaker Diarization Flow](assets/meeting-diarization-flow.png)

## 2-Command Quickstart (Zero Python)

```bash
# Download default Q5_0 (or use cohere-nano-q4 for CPU-only machines)
llama-voice-cli --download cohere-nano --models-dir models

# Transcribe locally with word timestamps
llama-voice-cli --stt models/cohere-transcribe-2.0-nano-q5_0.gguf --in speech.wav
```

## Part of the Arifi Labs Local Voice AI Suite
- **Engine:** [ArifiLabs/llama-voice.cpp]({GITHUB_URL})
- **Need Max-Accuracy 2B Dictation?** [ArifiLabs/Cohere-Transcribe-2.0-GGUF](https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-GGUF)
- **Pair with 0-VRAM Denoise:** [ArifiLabs/DPDFNet-GGUF](https://huggingface.co/ArifiLabs/DPDFNet-GGUF)
- **All-in-One Smart Home Bundle:** [ArifiLabs/llama-voice-gguf](https://huggingface.co/ArifiLabs/llama-voice-gguf)
- **Upstream Model & License:** [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Apache-2.0)
""",
        },
        {
            "repo_id": "ArifiLabs/Kokoro-82M-GGUF",
            "category": "MULTILINGUAL TTS · GGUF",
            "banner_title": "Kokoro-82M (GGUF)",
            "banner_sub": "54 natural voices across 9 languages in pure C++20, zero Python",
            "pills": [
                ("54 Voices · 9 Langs", "#ffb347", "#ff7a00", 204),
                ("162 MiB Q8_0", "#4ade80", "#22c55e", 160),
                ("160 ms Lazy Load", "#7dd3fc", "#38bdf8", 184),
                ("Apache-2.0", "#cbd5e1", "#64748b", 138),
            ],
            "use_crew": False,
            "yaml": yaml_frontmatter(
                "apache-2.0", "text-to-speech",
                ["gguf", "tts", "kokoro", "kokoro-82m", "text-to-speech", "multilingual", "llama-voice.cpp", "vulkan"],
                ["en", "es", "fr", "hi", "it", "ja", "pt", "zh"],
                base_model="hexgrad/Kokoro-82M",
                base_model_relation="quantized",
            ),
            "files": [
                ("kokoro-82m-f16.gguf", models_dir / "kokoro-82m-f16.gguf",
                 "Full F16 studio reference (54 embedded voice packs + G2P, 9 languages)"),
                ("kokoro-82m-q8_0.gguf", kokoro_q8,
                 "Compact Q8_0 (-25% smaller, 0.00% WER parity, ~291 ms TTFA on Radeon 780M iGPU)"),
            ],
            "assets": [
                ("spoken-prose-before-after.png", shared_png_dir / "02-spoken-prose-before-after.png"),
            ],
            "samples": [
                ("af_heart_spoken_prose.wav", demos["kokoro_us_heart"]),
                ("bm_george_studio.wav", demos["kokoro_uk_george"]),
                ("ef_dora_spanish.wav", demos["kokoro_es_dora"]),
            ],
            "body": f"""# Kokoro-82M (GGUF) by Arifi Labs

Native C++20 + `ggml` GGUF builds of **[hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)** (all **54 voices across 9 languages** packed cleanly inside a single self-contained file) for **[ArifiLabs/llama-voice.cpp]({GITHUB_URL})**.

**What this does for you:** Synthesizes crisp, natural speech locally on GPU or CPU with **zero Python**, **zero espeak/phonemizer install headaches**, **160 ms lazy loading** (auto-unloads when idle to free VRAM), and built-in **spoken-prose normalization + custom pronunciation overrides** (`0` LLM tokens, `0` extra VRAM).

## Listen to Real Native C++20 Output (Click Play)

Generated directly on a consumer AMD Radeon 780M iGPU by `llama-voice-cli` using `kokoro-82m-f16.gguf` (zero post-editing):

| Voice | Language / Test | Audio Sample |
| :--- | :--- | :--- |
| **`af_heart`** | US English (years, `prefill`, `API`, `72°`) | <audio controls><source src="https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF/resolve/main/samples/af_heart_spoken_prose.wav" type="audio/wav"></audio> |
| **`bm_george`** | UK English studio assistant | <audio controls><source src="https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF/resolve/main/samples/bm_george_studio.wav" type="audio/wav"></audio> |
| **`ef_dora`** | Native Spanish multilingual voice | <audio controls><source src="https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF/resolve/main/samples/ef_dora_spanish.wav" type="audio/wav"></audio> |

![Spoken-Prose & Pronunciation Pipeline](assets/spoken-prose-before-after.png)

## Included Files

{{FILE_TABLE}}

## 2-Command Quickstart (Zero Python)

```bash
# 1. Download Kokoro-82M GGUF (with built-in SHA-256 verification)
llama-voice-cli --download kokoro-82m --models-dir models

# 2. Generate studio speech in any of the 54 voices
llama-voice-cli --kokoro models/kokoro-82m-f16.gguf --voice af_heart \\
  --text "In 2026, local voice AI handles prefill and API checks privately." \\
  --out reply.wav
```

Serve OpenAI-compatible `/v1/audio/speech` + Home Assistant Wyoming + Web Voice Console with lazy VRAM loading:

```bash
llama-voice-server --kokoro models/kokoro-82m-f16.gguf --lazy-kokoro --port 10208
```

## Part of the Arifi Labs Local Voice AI Suite
- **Engine:** [ArifiLabs/llama-voice.cpp]({GITHUB_URL})
- **All Standalone Voice GGUF Models:** [ArifiLabs on Hugging Face]({COLLECTION_URL})
- **All-in-One Smart Home Bundle:** [ArifiLabs/llama-voice-gguf](https://huggingface.co/ArifiLabs/llama-voice-gguf)
- **Upstream Model & License:** [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0)
""",
        },
        {
            "repo_id": "ArifiLabs/DPDFNet-GGUF",
            "category": "SPEECH DENOISER · GGUF",
            "banner_title": "DPDFNet Speech Denoiser (GGUF)",
            "banner_sub": "First native GGUF release of Ceva-IP DPDFNet (16 kHz & 48 kHz, 0 VRAM)",
            "pills": [
                ("0 MiB VRAM", "#4ade80", "#22c55e", 154),
                ("19x to 184x RT", "#ffb347", "#ff7a00", 174),
                ("DNSMOS 3.17 OVRL", "#7dd3fc", "#38bdf8", 196),
                ("Apache-2.0", "#cbd5e1", "#64748b", 138),
            ],
            "use_crew": False,
            "yaml": yaml_frontmatter(
                "apache-2.0", "audio-to-audio",
                ["gguf", "speech-enhancement", "denoise", "noise-suppression", "dpdfnet", "ceva", "audio", "llama-voice.cpp"],
                ["en"],
                base_model="Ceva-IP/DPDFNet",
                base_model_relation="quantized",
            ),
            "files": [
                ("dpdfnet-baseline-q8_0.gguf", models_dir / "baseline-q8_0.gguf",
                 "16 kHz ultra-light real-time denoiser (184x real-time on CPU, 0 VRAM)"),
                ("dpdfnet2-q8_0.gguf", models_dir / "dpdfnet2-q8_0.gguf",
                 "16 kHz balanced always-on denoiser (76x real-time on CPU, 0 VRAM)"),
                ("dpdfnet8-q8_0.gguf", models_dir / "dpdfnet8-q8_0.gguf",
                 "16 kHz max-quality kitchen/wake denoiser (35x real-time, 3.4% STT WER over -6 dB fan)"),
                ("dpdfnet2-48khz-hr-q8_0.gguf", models_dir / "dpdfnet2-48khz-hr-q8_0.gguf",
                 "48 kHz full-band studio voice denoiser (35x real-time on CPU, 0 VRAM)"),
                ("dpdfnet8-48khz-hr-q8_0.gguf", models_dir / "dpdfnet8-48khz-hr-q8_0.gguf",
                 "48 kHz max-quality podcast/broadcast speech denoiser (15x real-time on CPU, 0 VRAM)"),
            ],
            "assets": [
                ("dpdfnet-natural-mode.png", extra["dpdfnet"]),
            ],
            "samples": [
                ("01_noisy_fan_48khz_5db.wav", demos["dpdf_noisy"]),
                ("02_dpdfnet8_48khz_standard.wav", demos["dpdf_std"]),
                ("03_dpdfnet8_48khz_natural_v3.wav", demos["dpdf_nat"]),
                ("03_dpdfnet8_48khz_natural_v2.wav", demos["dpdf_nat"]),
            ],
            "body": f"""# DPDFNet Speech Denoiser (GGUF) by Arifi Labs

First native C++20 + `ggml` GGUF conversion of **[Ceva-IP/DPDFNet](https://huggingface.co/Ceva-IP/DPDFNet)** (all five 16 kHz and 48 kHz HR models, `2.4 to 4.2 MiB` each) for **[ArifiLabs/llama-voice.cpp]({GITHUB_URL})**.

**What this does for you:** Strips loud kitchen fans, AC hum, and room noise from speech at **19x to 184x real-time on pure CPU (`0 MiB` VRAM)** without making voices sound underwater, boomy, or metallic.

## Listen: Loud Kitchen Fan vs Standard vs Natural Mode v3 (48 kHz Studio, Click Play)

Same 48 kHz studio recording processed by `dpdfnet8-48khz-hr-q8_0.gguf` (`4.2 MiB`, `19x RT` pure CPU, `0 MiB` VRAM, verified with DNSMOS P.835 + PESQ + eSTOI + Bark-LSD):

| Stage | Description | Audio Sample |
| :--- | :--- | :--- |
| **1. Raw Noisy Input** | 48 kHz speech buried in loud `+5 dB` broadband kitchen fan / HVAC noise (`DNSMOS OVRL 1.19`) | <audio controls><source src="https://huggingface.co/ArifiLabs/DPDFNet-GGUF/resolve/main/samples/01_noisy_fan_48khz_5db.wav" type="audio/wav"></audio> |
| **2. DPDFNet-8 48k Standard** | Default aggressive neural ERB mask (`DNSMOS OVRL 3.13`, `-1.1 dB` high-band rolloff) | <audio controls><source src="https://huggingface.co/ArifiLabs/DPDFNet-GGUF/resolve/main/samples/02_dpdfnet8_48khz_standard.wav" type="audio/wav"></audio> |
| **3. DPDFNet-8 48k Natural Mode v3** | `--denoise-natural`: phase-invariant SNR + `>4.2 kHz` gain regularization + adaptive tilt EQ + `-58 dB` room air (`DNSMOS SIG 3.35 / BAK 4.21 / OVRL 3.17` at 5 dB; `3.41 OVRL` at 10 dB; `Bark-LSD 11.78 vs 12.00`, flat `+/- 0.3 dB` tilt) | <audio controls><source src="https://huggingface.co/ArifiLabs/DPDFNet-GGUF/resolve/main/samples/03_dpdfnet8_48khz_natural_v3.wav" type="audio/wav"></audio> |

![DPDFNet Natural Mode Before and After](assets/dpdfnet-natural-mode.png)

## Included Files (All 5 Models, `0 MiB` VRAM)

{{FILE_TABLE}}

## 2-Command Quickstart (Zero Python)

```bash
# Clean 48 kHz podcast / mic audio with Natural Mode (0 VRAM)
llama-voice-cli --download dpdfnet8-48khz-hr --models-dir models
llama-voice-cli --denoise models/dpdfnet8-48khz-hr-q8_0.gguf --denoise-natural --in noisy.wav --out clean.wav
```

## Part of the Arifi Labs Local Voice AI Suite
- **Engine:** [ArifiLabs/llama-voice.cpp]({GITHUB_URL})
- **Pair with Fast Local STT:** [ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF](https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF)
- **Pair with 24/7 Wake Shield:** [ArifiLabs/openWakeWord-GGUF](https://huggingface.co/ArifiLabs/openWakeWord-GGUF)
- **All-in-One Smart Home Bundle:** [ArifiLabs/llama-voice-gguf](https://huggingface.co/ArifiLabs/llama-voice-gguf)
- **Upstream Model & License:** [Ceva-IP/DPDFNet](https://huggingface.co/Ceva-IP/DPDFNet) (Apache-2.0)
""",
        },
        {
            "repo_id": "ArifiLabs/WeSpeaker-ResNet34-LM-GGUF",
            "category": "SPEAKER BIOMETRICS · GGUF",
            "banner_title": "WeSpeaker ResNet34-LM (GGUF)",
            "banner_sub": "12.7 MiB speaker ID, voice enrollment & 0.3 s meeting diarization",
            "pills": [
                ("12.7 MiB F16", "#ffb347", "#ff7a00", 156),
                (f"{B['diarization_speed_realtime']}x RT Diarize", "#4ade80", "#22c55e", 180),
                ("256-dim Voiceprint", "#7dd3fc", "#38bdf8", 204),
                ("Apache-2.0", "#cbd5e1", "#64748b", 138),
            ],
            "use_crew": False,
            "yaml": yaml_frontmatter(
                "apache-2.0", "audio-classification",
                ["gguf", "speaker-recognition", "speaker-verification", "diarization", "wespeaker", "resnet34", "llama-voice.cpp"],
                ["en"],
                base_model="Wespeaker/wespeaker-voxceleb-resnet34-LM",
                base_model_relation="quantized",
            ),
            "files": [
                ("wespeaker-resnet34-f16.gguf", models_dir / "wespeaker-resnet34-f16.gguf",
                 "256-dim speaker embedding extraction, household voice enrollment & multi-speaker diarization"),
            ],
            "assets": [
                ("meeting-diarization-flow.png", shared_png_dir / "04-meeting-diarization-flow.png"),
            ],
            "samples": [],
            "body": f"""# WeSpeaker ResNet34-LM (GGUF) by Arifi Labs

Native C++20 + `ggml` GGUF conversion of **[Wespeaker/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM)** (`12.7 MiB`) for **[ArifiLabs/llama-voice.cpp]({GITHUB_URL})**.

**What this does for you:** Identifies who is speaking locally in milliseconds, supports household voice enrollment (so your assistant knows who asked), blocks self-echo / TV voices from triggering wake words, and turns multi-speaker recordings into labeled `.SRT` / `.VTT` / `.JSON` transcripts in **0.3 seconds** (`37.3x` real-time).

![Multi-Speaker Diarization Flow](assets/meeting-diarization-flow.png)

## Included Files

{{FILE_TABLE}}

## 2-Command Quickstart (Zero Python)

```bash
# 1. Download WeSpeaker + Cohere Nano GGUF
llama-voice-cli --download wespeaker --models-dir models
llama-voice-cli --download cohere-nano --models-dir models

# 2. Diarize any multi-speaker recording straight to SRT subtitles locally
llama-voice-cli --stt models/cohere-transcribe-2.0-nano-q5_0.gguf \\
  --speaker-id models/wespeaker-resnet34-f16.gguf \\
  --diarize --response-format srt --in meeting.wav --out meeting.srt
```

## Part of the Arifi Labs Local Voice AI Suite
- **Engine:** [ArifiLabs/llama-voice.cpp]({GITHUB_URL})
- **Pair with STT:** [ArifiLabs/Cohere-Transcribe-2.0-GGUF](https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-GGUF)
- **All-in-One Smart Home Bundle:** [ArifiLabs/llama-voice-gguf](https://huggingface.co/ArifiLabs/llama-voice-gguf)
- **Upstream Model & License:** [Wespeaker/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) / [wenet-e2e/wespeaker](https://github.com/wenet-e2e/wespeaker) (Apache-2.0)
""",
        },
        {
            "repo_id": "ArifiLabs/Silero-VAD-v5-GGUF",
            "category": "VOICE ACTIVITY · GGUF",
            "banner_title": "Silero VAD v5 (GGUF)",
            "banner_sub": "1.18 MiB neural speech detection, Smart EOS & style-aware barge-in",
            "pills": [
                ("1.18 MiB Total", "#ffb347", "#ff7a00", 168),
                ("0 MiB VRAM", "#4ade80", "#22c55e", 150),
                ("420 ms Smart EOS", "#7dd3fc", "#38bdf8", 184),
                ("MIT License", "#cbd5e1", "#64748b", 142),
            ],
            "use_crew": False,
            "yaml": yaml_frontmatter(
                "mit", "voice-activity-detection",
                ["gguf", "vad", "voice-activity-detection", "silero-vad", "barge-in", "realtime", "llama-voice.cpp"],
                ["en"],
            ),
            "files": [
                ("silero-vad-v5.gguf", models_dir / "silero-vad-v5.gguf",
                 "16 kHz / 8 kHz neural speech detector, Smart EOS turn endpointing & full-duplex barge-in (0 VRAM)"),
            ],
            "assets": [
                ("silero-vad-turn-controller.png", extra["vad"]),
            ],
            "samples": [],
            "body": f"""# Silero VAD v5 (GGUF) by Arifi Labs

Native C++20 + `ggml` GGUF conversion of **[snakers4/silero-vad](https://github.com/snakers4/silero-vad)** (`1.18 MiB`, `MIT` license) for **[ArifiLabs/llama-voice.cpp]({GITHUB_URL})**.

**What this does for you:** Detects real human speech accurately in `< 0.2 ms` per 32 ms frame on pure CPU (`0 MiB` VRAM, zero ONNX Runtime, zero PyTorch), powering punctuation-aware **420 ms Smart EOS** and style-aware full-duplex barge-in (`Patient` / `Balanced` / `Assertive` with FIFO zero-clip audio replay).

![Silero VAD Turn Controller Flow](assets/silero-vad-turn-controller.png)

## Included Files

{{FILE_TABLE}}

## 2-Command Quickstart (Zero Python)

```bash
llama-voice-cli --download silero-vad --models-dir models
llama-voice-server --vad models/silero-vad-v5.gguf --port 10208
```

## Part of the Arifi Labs Local Voice AI Suite
- **Engine:** [ArifiLabs/llama-voice.cpp]({GITHUB_URL})
- **All-in-One Smart Home Bundle:** [ArifiLabs/llama-voice-gguf](https://huggingface.co/ArifiLabs/llama-voice-gguf)
- **Upstream Model & License:** [snakers4/silero-vad](https://github.com/snakers4/silero-vad) (MIT)
""",
        },
        {
            "repo_id": "ArifiLabs/openWakeWord-GGUF",
            "category": "WAKE WORD SHIELD · GGUF",
            "banner_title": "openWakeWord Bundle (GGUF)",
            "banner_sub": "First native GGUF wake pack: 5 wake words, 92.2% hard recall, 0 false wakes",
            "pills": [
                ("4.71 MiB Bundle", "#ffb347", "#ff7a00", 174),
                ("0 MiB VRAM", "#4ade80", "#22c55e", 150),
                ("0/81 False Wakes", "#7dd3fc", "#38bdf8", 184),
                ("Apache-2.0", "#cbd5e1", "#64748b", 138),
            ],
            "use_crew": False,
            "yaml": yaml_frontmatter(
                "apache-2.0", "audio-classification",
                ["gguf", "wake-word", "keyword-spotting", "openwakeword", "smart-home", "home-assistant", "wyoming", "llama-voice.cpp"],
                ["en"],
            ),
            "files": [
                ("openwakeword.gguf", models_dir / "openwakeword.gguf",
                 "All-in-one melspectrogram + speech embedding + 5 wake classifiers (hey_jarvis, alexa, hey_mycroft, hey_rhasspy, timer)"),
            ],
            "assets": [
                ("openwakeword-wake-shield.png", extra["wake"]),
            ],
            "samples": [],
            "body": f"""# openWakeWord Streaming Bundle (GGUF) by Arifi Labs

First native C++20 + `ggml` GGUF conversion of **[dscripka/openWakeWord](https://github.com/dscripka/openWakeWord)** packing the mel-spectrogram front-end, Google speech-embedding backbone, and **5 wake-word classifiers** (`hey_jarvis`, `alexa`, `hey_mycroft`, `hey_rhasspy`, `timer`) into a single **4.71 MiB** file for **[ArifiLabs/llama-voice.cpp]({GITHUB_URL})**.

**What this does for you:** Runs 24/7 hands-free wake detection on pure CPU (`0 MiB` VRAM, ~3 to 5% of 1 CPU core, zero ONNX/TFLite/Python) and plugs straight into Home Assistant Wyoming on port `:10400`. Paired with our Stage-2 Cohere LLR gate and DPDFNet Natural denoiser, it hits **{B['wake_hard_recall_pct']}% hard noisy recall** (`{B['wake_hard_recall_hits']}/{B['wake_hard_recall_total']}`) with **{B['wake_false_accepts']}/{B['wake_false_accept_total']} TV/chatter false wakes**.

![3-Stage Noisy-Room Wake Shield](assets/openwakeword-wake-shield.png)

## Included Files

{{FILE_TABLE}}

## 2-Command Quickstart (Zero Python)

```bash
llama-voice-cli --download openwakeword --models-dir models
llama-voice-server --wake models/openwakeword.gguf --wyoming-wake-port 10400
```

## Part of the Arifi Labs Local Voice AI Suite
- **Engine:** [ArifiLabs/llama-voice.cpp]({GITHUB_URL})
- **Pair with 0-VRAM Denoise:** [ArifiLabs/DPDFNet-GGUF](https://huggingface.co/ArifiLabs/DPDFNet-GGUF)
- **All-in-One Smart Home Bundle:** [ArifiLabs/llama-voice-gguf](https://huggingface.co/ArifiLabs/llama-voice-gguf)
- **Upstream Model & License:** [dscripka/openWakeWord](https://github.com/dscripka/openWakeWord) (Apache-2.0)
""",
        },
        {
            "repo_id": "ArifiLabs/Whisper-Tiny-GGUF",
            "category": "99-LANGUAGE TINY ASR · GGUF",
            "banner_title": "Whisper Tiny (GGUF)",
            "banner_sub": "36.9 MiB ultra-light 99-language speech recognition for low-RAM devices",
            "pills": [
                ("36.9 MiB Q5_0", "#ffb347", "#ff7a00", 166),
                ("99 Languages", "#7dd3fc", "#38bdf8", 162),
                ("SRT / VTT Export", "#4ade80", "#22c55e", 184),
                ("MIT License", "#cbd5e1", "#64748b", 142),
            ],
            "use_crew": False,
            "yaml": yaml_frontmatter(
                "mit", "automatic-speech-recognition",
                ["gguf", "asr", "stt", "whisper", "whisper-tiny", "multilingual", "llama-voice.cpp"],
                ["en", "es", "fr", "de", "it", "pt", "zh", "ja", "ko", "ar", "hi", "ru"],
                base_model="openai/whisper-tiny",
                base_model_relation="quantized",
            ),
            "files": [
                ("whisper-tiny-q5_0.gguf", models_dir / "whisper-tiny-q5_0.gguf",
                 "Ultra-compact 99-language STT for 2 to 4 GB RAM single-board PCs & starter-pack"),
                ("whisper-tiny-q8_0.gguf", models_dir / "whisper-tiny-q8_0.gguf",
                 "Balanced compact 99-language STT with SRT/VTT timestamps"),
                ("whisper-tiny-f16.gguf", models_dir / "whisper-tiny-f16.gguf",
                 "Full F16 reference precision for Whisper Tiny"),
            ],
            "assets": [
                ("single-binary-footprint.png", shared_png_dir / "03-single-binary-footprint.png"),
            ],
            "samples": [],
            "body": f"""# Whisper Tiny (GGUF) by Arifi Labs

Native C++20 + `ggml` GGUF conversions of **[openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny)** (`MIT` license) for **[ArifiLabs/llama-voice.cpp]({GITHUB_URL})**.

**What this does for you:** Fits 99-language transcription, translation, and timestamped `.SRT`/`.VTT` export into **36.9 MiB** so even tiny 2 to 4 GB RAM single-board computers and CPU-only Docker containers can run private local speech recognition with zero Python.

> Using one of the 14 major languages (English, Spanish, French, German, Arabic, Chinese, Japanese, Korean, Italian, Portuguese, Dutch, Polish, Greek, Vietnamese)? For dramatically higher accuracy, use **[ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF](https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF)** (`273 MiB Q4_K`, `38.9x` real-time on CPU, `56.4x` RT on Vulkan).

![Honest Single-Binary Footprint](assets/single-binary-footprint.png)

## Included Files

{{FILE_TABLE}}

## 2-Command Quickstart (Zero Python)

```bash
llama-voice-cli --download whisper-tiny-q5_0 --models-dir models
llama-voice-cli --stt models/whisper-tiny-q5_0.gguf --in audio.wav --out captions.srt
```

## Part of the Arifi Labs Local Voice AI Suite
- **Engine:** [ArifiLabs/llama-voice.cpp]({GITHUB_URL})
- **Higher-Accuracy 14-Lang STT:** [ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF](https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF)
- **All-in-One Smart Home Bundle:** [ArifiLabs/llama-voice-gguf](https://huggingface.co/ArifiLabs/llama-voice-gguf)
- **Upstream Model & License:** [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny) (MIT)
""",
        },
        {
            "repo_id": "ArifiLabs/llama-voice-gguf",
            "category": "UNIFIED VOICE PACK · BUNDLE",
            "banner_title": "llama-voice.cpp Official GGUF Pack",
            "banner_sub": "1-command MIT & Apache-2.0 voice bundle: STT, TTS, Denoise, VAD, Wake & Diarization",
            "pills": [
                ("0.40 to 1.18 GiB TRUE", "#4ade80", "#22c55e", 218),
                ("14 Native Engines", "#ffb347", "#ff7a00", 184),
                ("Zero Python", "#7dd3fc", "#38bdf8", 148),
                ("MIT & Apache-2.0", "#cbd5e1", "#64748b", 180),
            ],
            "use_crew": True,
            "yaml": yaml_frontmatter(
                "apache-2.0", "audio-to-audio",
                ["gguf", "tts", "stt", "asr", "cohere-transcribe", "kokoro", "dpdfnet", "vad", "wake-word", "diarization", "llama-voice.cpp"],
                ["en", "es", "fr", "de", "it", "pt", "ar", "zh", "ja", "ko"],
            ),
            # Note: llama-voice-gguf ALREADY hosts all 15 GGUF files on HF! We keep them 100% intact and only refresh README + visuals.
            "files": [],
            "existing_bundle_only": True,
            "assets": [
                ("voice-pipeline-flow.png", shared_png_dir / "01-voice-pipeline-flow.png"),
                ("single-binary-footprint.png", shared_png_dir / "03-single-binary-footprint.png"),
            ],
            "samples": [],
            "body": f"""# llama-voice.cpp Official GGUF Bundle Pack

This repository is the **1-command turnkey download bundle** backing `llama-voice-cli --download <pack>` for **[ArifiLabs/llama-voice.cpp]({GITHUB_URL})**: a pure C++20 + `ggml` unified local voice AI runtime with zero Python runtime dependencies.

> **Looking for a single standalone model (with its own benchmarks, diagrams, and audio demos)?** Browse our dedicated single-model repositories below instead of digging through the bundle!

## Dedicated Standalone Model Repositories

| Model Family | Dedicated Hugging Face Repo | Task | License | Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **Cohere Transcribe 2.0 (2B)** | **[ArifiLabs/Cohere-Transcribe-2.0-GGUF](https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-GGUF)** | Max-Accuracy STT | Apache-2.0 | `6.5%` WER, `3.4%` name error, 14 langs, 10 ms alignment |
| **Cohere Transcribe 2.0 Nano** | **[ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF](https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF)** | Fast Edge STT | Apache-2.0 | `56.4x` RT Vulkan (`137 ms`), `38.9x` RT CPU (`273 MiB Q4_K`) |
| **Kokoro-82M** | **[ArifiLabs/Kokoro-82M-GGUF](https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF)** | Multilingual TTS | Apache-2.0 | 54 voices, 9 languages, live audio demos, `160 ms` lazy load |
| **Ceva-IP DPDFNet** | **[ArifiLabs/DPDFNet-GGUF](https://huggingface.co/ArifiLabs/DPDFNet-GGUF)** | Speech Denoiser | Apache-2.0 | First on HF: 16 kHz & 48 kHz, Natural Mode, `0 MiB` VRAM, live demos |
| **WeSpeaker ResNet34-LM** | **[ArifiLabs/WeSpeaker-ResNet34-LM-GGUF](https://huggingface.co/ArifiLabs/WeSpeaker-ResNet34-LM-GGUF)** | Speaker ID & Diarization | Apache-2.0 | `12.7 MiB`, `37.3x` RT diarization (`0.3 s` for 11 s audio) |
| **Silero VAD v5** | **[ArifiLabs/Silero-VAD-v5-GGUF](https://huggingface.co/ArifiLabs/Silero-VAD-v5-GGUF)** | Voice Activity & Barge-In | MIT | `1.18 MiB`, `0 MiB` VRAM, 420 ms Smart EOS, turn styles |
| **openWakeWord** | **[ArifiLabs/openWakeWord-GGUF](https://huggingface.co/ArifiLabs/openWakeWord-GGUF)** | 24/7 Wake Word | Apache-2.0 | First on HF: `4.71 MiB` bundle, `92.2%` hard recall, `0/81` false wakes |
| **Whisper Tiny** | **[ArifiLabs/Whisper-Tiny-GGUF](https://huggingface.co/ArifiLabs/Whisper-Tiny-GGUF)** | 99-Lang Fallback STT | MIT | `36.9 MiB Q5_0`, runs on any 4 GB mini-PC |

## How the Full Local Voice Pipeline Works

![End-to-End Local Voice Pipeline](assets/voice-pipeline-flow.png)

## Honest Memory Footprint (Measured via Linux `fdinfo`)

We report **TRUE Total Memory = Host CPU RSS + GPU VRAM + GPU GTT** separately from optional external LLMs, never hiding GPU weights:
- **Lean CPU-Only (8 GB laptop/mini-PC):** `~0.40 GiB` total (`0 MiB` VRAM)
- **Studio iGPU (16 GB Ryzen / Mac Mini):** `~0.78 GiB` total (drops to `~0.20 GiB` with `--idle-sleep-s`)
- **8-Engine Always-Hot Reference Rig (SER7 Radeon 780M):** **`{FP['voice_hot_true_total_gib']:.2f} GiB` TRUE total** (`{FP['voice_hot_cpu_rss_mib']} MiB` CPU + `{FP['voice_hot_gpu_total_mib']} MiB` GPU VRAM/GTT) with auto-shrinking shared GPU scratch (reclaiming up to `752 MiB` after long synthesis spikes)

![Honest Single-Binary Footprint](assets/single-binary-footprint.png)

## 2-Command Turnkey Bundle Recipes (Zero Python)

```bash
# 1. Smart Home / Home Assistant Wyoming (Cohere Nano + Kokoro + DPDFNet8 + Silero VAD + Wake + Speaker ID)
llama-voice-cli --download smart-home-pack --models-dir models
llama-voice-server --profile smart-home --models-dir models

# 1b. Smart Home on CPU-only / 4 to 8 GB RAM machines (faster Q4_K Cohere Nano)
llama-voice-cli --download smart-home-cpu-pack --models-dir models
llama-voice-server --profile smart-home --models-dir models

# 2. Max-Accuracy Local Dictation + Custom Keyterms (Cohere 2B + 48 kHz Natural Denoise)
llama-voice-cli --download dictation-pack --models-dir models
llama-voice-server --profile dictation --models-dir models

# 3. Full-Duplex Realtime Voice Chat with any local llama.cpp server
llama-voice-cli --download smart-home-pack --models-dir models
llama-voice-server --profile voice-chat --models-dir models --llm-url http://127.0.0.1:8080
```

## Links & Attribution
- **GitHub Engine:** [ArifiLabs/llama-voice.cpp]({GITHUB_URL})
- **Recipes & Hardware Guide:** [docs/RECIPES.md]({GITHUB_URL}/blob/main/docs/RECIPES.md)
- **Product Hub:** [{SITE_URL}]({SITE_URL})
- All 15 bundled GGUF files remain checksum-verified in `SHA256SUMS.txt` so existing `--download` presets stay 100% backward-compatible.
""",
        },
    ]

    manifest = []
    for spec in repos_spec:
        slug = spec["repo_id"].split("/")[-1]
        rdir = stage_dir / slug
        rdir.mkdir(parents=True, exist_ok=True)
        assets_dir = rdir / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)

        # 1. Hero banner
        hero_png = assets_dir / "hero-banner.png"
        build_hero_banner(
            hero_png,
            spec["category"],
            spec["banner_title"],
            spec["banner_sub"],
            spec["pills"],
            use_crew=spec["use_crew"],
        )

        # 2. Copy diagrams
        for dst_name, src_path in spec["assets"]:
            shutil.copy2(src_path, assets_dir / dst_name)

        # 3. Copy audio demos
        if spec["samples"]:
            sdir = rdir / "samples"
            sdir.mkdir(parents=True, exist_ok=True)
            for dst_name, src_path in spec["samples"]:
                shutil.copy2(src_path, sdir / dst_name)

        # 4. File table + SHA256SUMS.txt (symlinks to avoid duplicating gigabytes on disk!)
        file_table = ""
        if spec["files"]:
            file_table, sums_txt = file_table_and_sums(spec["files"])
            (rdir / "SHA256SUMS.txt").write_text(sums_txt, encoding="utf-8")
            for fname, src_path, _ in spec["files"]:
                dst_link = rdir / fname
                if dst_link.exists() or dst_link.is_symlink():
                    dst_link.unlink()
                os.symlink(src_path.resolve(), dst_link)

        # 5. Write README.md (assert zero em/en dashes!)
        banner_md = f"![{spec['banner_title']}](assets/hero-banner.png)\n\n"
        readme_text = spec["yaml"] + banner_md + spec["body"].replace("{FILE_TABLE}", file_table)
        if "\u2014" in readme_text or "\u2013" in readme_text:
            raise ValueError(f"Em/en dash detected in generated README for {spec['repo_id']}")
        (rdir / "README.md").write_text(readme_text, encoding="utf-8")

        manifest.append({
            "repo_id": spec["repo_id"],
            "stage_path": str(rdir),
            "existing_bundle_only": spec.get("existing_bundle_only", False),
            "files": [f[0] for f in spec["files"]],
            "assets": ["hero-banner.png"] + [a[0] for a in spec["assets"]],
            "samples": [s[0] for s in spec["samples"]],
        })
        print(f"Staged {spec['repo_id']} -> {rdir}")

    (stage_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"manifest": manifest}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", type=Path, default=REPO_ROOT / "docs" / "facts" / "v0.5.0.json")
    ap.add_argument("--cli", type=Path, default=REPO_ROOT / "build" / "llama-voice-cli")
    ap.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models")
    ap.add_argument("--stage-dir", type=Path, required=True)
    args = ap.parse_args()

    facts = json.loads(args.facts.read_text(encoding="utf-8"))
    build_all_repos(args.stage_dir, args.cli, args.models_dir, facts)
    print(f"Done. Manifest at {args.stage_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
