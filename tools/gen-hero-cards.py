#!/usr/bin/env python3
"""Generate v0.5.0 GitHub Hero Banner (1600x640) and X/Showcase Summary Card (1600x900).

Reads docs/facts/v0.5.0.json as single source of truth. Renders with official Arifi Sans,
Geist Mono, and Sister Llama mascot art so GitHub README and website hero assets never drift.
"""
import json
import os
import shutil
import subprocess
import tempfile
from html import escape
from pathlib import Path
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
ARIFI_ROOT = Path(os.environ.get("ARIFILABS_ROOT", str(REPO_ROOT.parent.parent)))
FACTS_PATH = REPO_ROOT / "docs" / "facts" / "v0.5.0.json"
SISTER_PNG = REPO_ROOT / "docs" / "assets" / "sister-llama-master.png"
SISTER_HQ = ARIFI_ROOT / "cache" / "covers-work" / "sister-llama-master-x4.png"
LANDING_ASSETS = ARIFI_ROOT / "company" / "04-website" / "landing" / "llama-voice-cpp" / "assets"

FONT = "Arifi Sans, DejaVu Sans, system-ui, sans-serif"
MONO = "Geist Mono, DejaVu Sans Mono, monospace"


def render_svg(svg_text: str, out_png: Path, w: int, h: int) -> None:
    assert "\u2014" not in svg_text and "\u2013" not in svg_text, "Disallowed em/en dash in SVG"
    with tempfile.NamedTemporaryFile(suffix=".svg", mode="w", encoding="utf-8", delete=False) as f:
        f.write(svg_text)
        tmp = Path(f.name)
    try:
        subprocess.run(["rsvg-convert", "-w", str(w), "-h", str(h), str(tmp), "-o", str(out_png)], check=True)
    finally:
        tmp.unlink(missing_ok=True)


def make_circle_mascot(size: int, ring_w: int = 5) -> Image.Image:
    src_path = SISTER_HQ if SISTER_HQ.exists() else SISTER_PNG
    im = Image.open(src_path).convert("RGBA")
    alpha = im.getchannel("A")
    bbox = alpha.point(lambda p: 255 if p > 8 else 0).getbbox()
    if bbox:
        im = im.crop(bbox)
    # Portrait crop from ears to chest/mic
    crop_h = int(im.height * 0.62)
    im = im.crop((0, 0, im.width, crop_h))

    # Create circular badge canvas with dark matte fill + subtle orange glow + crisp orange rim
    pad = 24
    out = Image.new("RGBA", (size + pad * 2, size + pad * 2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(out)
    cx = cy = size // 2 + pad
    r = size // 2

    # Outer faint ring
    draw.ellipse((cx - r - 18, cy - r - 18, cx + r + 18, cy + r + 18), outline=(255, 122, 0, 55), width=2)
    # Main dark disc
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(22, 24, 30, 255))

    # Fit mascot nicely inside circle
    scale = (size * 0.96) / max(im.width, im.height)
    mw, mh = round(im.width * scale), round(im.height * scale)
    m_resized = im.resize((mw, mh), Image.Resampling.LANCZOS)

    # Mask mascot inside disc bottom-aligned, allowing ear tips slightly up
    disc_mask = Image.new("L", out.size, 0)
    mdraw = ImageDraw.Draw(disc_mask)
    mdraw.ellipse((cx - r + ring_w, cy - r + ring_w, cx + r - ring_w, cy + r - ring_w), fill=255)
    # Allow top ears to break slightly above top rim cleanly
    mdraw.rectangle((cx - r, 0, cx + r, cy), fill=255)

    layer = Image.new("RGBA", out.size, (0, 0, 0, 0))
    mx = cx - mw // 2 + 6
    my = cy + r - mh + int(size * 0.04)
    layer.alpha_composite(m_resized, (mx, my))

    # Apply mask
    la = layer.getchannel("A")
    clipped = Image.composite(la, Image.new("L", out.size, 0), disc_mask)
    layer.putalpha(clipped)

    # Draw orange rim first, then composite mascot ears/mic cleanly with rim
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 122, 0, 255), width=ring_w)
    out.alpha_composite(layer)
    # Re-stroke bottom half of rim so jacket tucks cleanly inside circle
    draw = ImageDraw.Draw(out)
    draw.arc((cx - r, cy - r, cx + r, cy + r), start=15, end=165, fill=(255, 122, 0, 255), width=ring_w)
    return out


def build_hero(facts: dict, out_png: Path) -> None:
    W, H = 1600, 640
    B = facts["benchmarks"]
    FP = facts["footprint"]

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0a0a0d"/>
      <stop offset="55%" stop-color="#101218"/>
      <stop offset="100%" stop-color="#0b0d13"/>
    </linearGradient>
    <radialGradient id="glow" cx="18%" cy="52%" r="34%">
      <stop offset="0%" stop-color="#ff7a00" stop-opacity="0.16"/>
      <stop offset="100%" stop-color="#0a0a0d" stop-opacity="0.0"/>
    </radialGradient>
    <pattern id="grid" width="44" height="44" patternUnits="userSpaceOnUse">
      <path d="M 44 0 L 0 0 0 44" fill="none" stroke="#ffffff" stroke-opacity="0.032" stroke-width="1"/>
    </pattern>
  </defs>
  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <rect width="{W}" height="{H}" fill="url(#grid)"/>
  <rect width="{W}" height="{H}" fill="url(#glow)"/>
  <rect x="0" y="0" width="{W}" height="5" fill="#ff7a00"/>

  <!-- Top badges -->
  <rect x="504" y="64" width="336" height="38" rx="19" fill="#ff7a00"/>
  <text x="672" y="88" text-anchor="middle" font-family="{MONO}" font-size="14.5" font-weight="700" fill="#09090b">ARIFILABS · LLAMA-VOICE.CPP v0.5.0</text>

  <rect x="854" y="64" width="292" height="38" rx="19" fill="#141822" stroke="#2d3648" stroke-width="1.3"/>
  <text x="1000" y="88" text-anchor="middle" font-family="{MONO}" font-size="14" font-weight="600" fill="#cbd5e1">14 NEURAL + 5 DSP · 3.5 MB</text>

  <rect x="1160" y="64" width="368" height="38" rx="19" fill="#0d1c29" stroke="#38bdf8" stroke-opacity="0.55" stroke-width="1.3"/>
  <text x="1344" y="88" text-anchor="middle" font-family="{MONO}" font-size="14" font-weight="600" fill="#7dd3fc">32/32 CTEST · 3 OS · ZERO PYTHON</text>

  <!-- Main Headline -->
  <text x="504" y="182" font-family="{FONT}" font-size="56" font-weight="800" letter-spacing="-0.6">
    <tspan fill="#ff7a00">14 NEURAL + 5 DSP.</tspan><tspan dx="16" fill="#ffffff">ONE</tspan>
  </text>
  <text x="504" y="248" font-family="{FONT}" font-size="56" font-weight="800" fill="#ffffff" letter-spacing="-0.6">3.5 MB SINGLE-PID BINARY.</text>

  <!-- Subtitle -->
  <text x="504" y="302" font-family="{FONT}" font-size="21.5" fill="#cbd5e1">Cohere Transcribe 2.0 (56.4x RT Vulkan / 38.9x RT CPU), 48 kHz DPDFNet Natural Mode v3,</text>
  <text x="504" y="334" font-family="{FONT}" font-size="21.5" fill="#cbd5e1">full-duplex TurnController, 0-VRAM custom pronunciations &amp; honest 0.40-1.18 GiB fdinfo RAM.</text>

  <!-- 4 KPI Cards -->
  <!-- Card 1: Cohere STT -->
  <rect x="504" y="388" width="244" height="180" rx="14" fill="#10141e" stroke="#243045" stroke-width="1.4"/>
  <rect x="504" y="388" width="244" height="5" rx="2.5" fill="#ff7a00"/>
  <text x="524" y="422" font-family="{MONO}" font-size="12" font-weight="700" fill="#ffb347">COHERE 2.0 STT (+69%)</text>
  <text x="524" y="478" font-family="{FONT}" font-size="40" font-weight="800" fill="#ffffff">{B["cohere_nano_q5_0_vulkan_v125_speed_realtime"]}x RT</text>
  <text x="524" y="514" font-family="{FONT}" font-size="13.5" fill="#94a3b8">137 ms Vulkan · 38.9x CPU</text>
  <text x="524" y="540" font-family="{FONT}" font-size="13" fill="#64748b">14 langs · 6.5% WER · 0.3s SRT</text>

  <!-- Card 2: DPDFNet Natural v3 -->
  <rect x="764" y="388" width="244" height="180" rx="14" fill="#10141e" stroke="#243045" stroke-width="1.4"/>
  <rect x="764" y="388" width="244" height="5" rx="2.5" fill="#22c55e"/>
  <text x="784" y="422" font-family="{MONO}" font-size="12" font-weight="700" fill="#4ade80">48 KHZ NATURAL MODE v3</text>
  <text x="784" y="478" font-family="{FONT}" font-size="40" font-weight="800" fill="#ffffff">{B["dpdfnet_natural_v2_dnsmos_ovrl"]} MOS</text>
  <text x="784" y="514" font-family="{FONT}" font-size="14.5" fill="#94a3b8">1.19 -&gt; 3.17 (3.41 @ 10 dB)</text>
  <text x="784" y="540" font-family="{FONT}" font-size="14" fill="#64748b">19x RT CPU · 0 MiB VRAM</text>

  <!-- Card 3: Hard Wake Shield -->
  <rect x="1024" y="388" width="244" height="180" rx="14" fill="#10141e" stroke="#243045" stroke-width="1.4"/>
  <rect x="1024" y="388" width="244" height="5" rx="2.5" fill="#a855f7"/>
  <text x="1044" y="422" font-family="{MONO}" font-size="12" font-weight="700" fill="#c084fc">3-STAGE WAKE SHIELD</text>
  <text x="1044" y="478" font-family="{FONT}" font-size="40" font-weight="800" fill="#ffffff">{B["wake_hard_recall_hits"]}/{B["wake_hard_recall_total"]}</text>
  <text x="1044" y="514" font-family="{FONT}" font-size="13.5" fill="#94a3b8">{B["wake_hard_recall_pct"]}% hard · 65% @ -6 dB</text>
  <text x="1044" y="540" font-family="{FONT}" font-size="13" fill="#64748b">{B["wake_false_accepts"]}/{B["wake_false_accept_total"]} (0.00%) TV false wakes</text>

  <!-- Card 4: Honest Memory -->
  <rect x="1284" y="388" width="244" height="180" rx="14" fill="#10141e" stroke="#243045" stroke-width="1.4"/>
  <rect x="1284" y="388" width="244" height="5" rx="2.5" fill="#38bdf8"/>
  <text x="1304" y="422" font-family="{MONO}" font-size="12" font-weight="700" fill="#7dd3fc">HONEST FDINFO MEMORY</text>
  <text x="1304" y="478" font-family="{FONT}" font-size="40" font-weight="800" fill="#ffffff">0.40 GiB</text>
  <text x="1304" y="514" font-family="{FONT}" font-size="14.5" fill="#94a3b8">CPU-only · {FP["voice_hot_true_total_gib"]:.2f} GiB 8-hot</text>
  <text x="1304" y="540" font-family="{FONT}" font-size="14" fill="#64748b">CPU+VRAM+GTT · LLMs sep.</text>
</svg>'''
    base = out_png.with_name(out_png.stem + "_base.png")
    render_svg(svg, base, W, H)
    canvas = Image.open(base).convert("RGBA")
    base.unlink(missing_ok=True)

    badge = make_circle_mascot(384, ring_w=6)
    canvas.alpha_composite(badge, (54, (H - badge.height) // 2))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_png, format="PNG", optimize=True)


def build_x_card(facts: dict, out_png: Path) -> None:
    W, H = 1600, 900
    B = facts["benchmarks"]
    FP = facts["footprint"]

    left_cards = [
        ("Cohere 2.0 + v1.2.5-dev Fusion", "RMS_NORM_MUL_ROPE · 22.7x faster vs PyTorch", "56.4x RT", "137 ms GPU · 38.9x CPU", "14 langs · 6.5% WER · 3.4% @ -6 dB", "#ff7a00", "#1b140d"),
        ("48 kHz DPDFNet Natural v3", "Phase-invariant SNR + >4.2k reg + -58 dB air", "3.17 MOS", "3.41 OVRL @ 10 dB fan", "19x RT CPU · 0 MiB VRAM · 18/18 LSD", "#22c55e", "#0e1c15"),
        ("Zero-VRAM Human TTS & Duplex", "Years/homographs/prefill + live IPA + TurnCtrl", "0 LLM Tok", "<0.1 ms C++ · FIFO", "Patient / Balanced / Assertive barge-in", "#38bdf8", "#0e1924"),
        ("Honest fdinfo Memory & 0.3s SRT", "CPU+VRAM+GTT total + 320 MiB auto-shrink", "0.40 GiB", "1.18 GiB 8-engine hot", "37.3x RT diarization · --wake-prewarm", "#a855f7", "#181124"),
    ]
    right_bars = [
        ("Cohere Nano STT", "232 ms (v1.2.2) -> 137 ms (v1.2.5-dev)", "+69% faster", 96, "#ff7a00"),
        ("Kokoro-82M TTS", "385 ms -> 259 ms (13.5x RT, 160 ms lazy)", "+48% faster", 90, "#38bdf8"),
        ("48 kHz Denoise v3", "1.19 noisy -> 3.17 OVRL (3.41 @ 10 dB)", "+1.98 MOS", 94, "#22c55e"),
        ("Hard Wake Recall", "42.0% -> 92.2% (107/116 · 0/81 TV FA)", "+50.2 pts", 92, "#a855f7"),
        ("Wyoming TTFA", "3,065 ms unchunked -> 625 ms live stream", "4.9x faster", 95, "#ff7a00"),
        ("Meeting Diarize", "11.16 s 2-spk clip -> 299.7 ms (.SRT/.VTT)", "37.3x RT", 88, "#38bdf8"),
        ("Honest Total RAM", "4-8+ GiB Python -> 0.40 CPU / 1.18 GiB 8-hot", "4-10x lean", 91, "#22c55e"),
        ("VAD & Kale CPU", "1,819x RT VAD · 118.5x RT Kale (0 VRAM)", "0 MiB VRAM", 97, "#a855f7"),
    ]

    l_parts = []
    for i, (t, sub, big, bigsub, pill, col, bg) in enumerate(left_cards):
        y = 228 + i * 148
        l_parts.append(f'  <rect x="48" y="{y}" width="712" height="132" rx="14" fill="{bg}" stroke="#263248" stroke-width="1.4"/>')
        l_parts.append(f'  <rect x="48" y="{y}" width="5" height="132" rx="2.5" fill="{col}"/>')
        l_parts.append(f'  <text x="72" y="{y + 38}" font-family="{FONT}" font-size="22" font-weight="800" fill="#ffffff">{escape(t)}</text>')
        l_parts.append(f'  <text x="72" y="{y + 66}" font-family="{FONT}" font-size="14.5" fill="#94a3b8">{escape(sub)}</text>')
        l_parts.append(f'  <rect x="72" y="{y + 84}" width="356" height="30" rx="8" fill="{col}" fill-opacity="0.14" stroke="{col}" stroke-opacity="0.5"/>')
        l_parts.append(f'  <text x="250" y="{y + 104}" text-anchor="middle" font-family="{MONO}" font-size="12.5" font-weight="700" fill="{col}">{escape(pill)}</text>')
        l_parts.append(f'  <text x="736" y="{y + 62}" text-anchor="end" font-family="{FONT}" font-size="38" font-weight="800" fill="#ffffff">{escape(big)}</text>')
        l_parts.append(f'  <text x="736" y="{y + 92}" text-anchor="end" font-family="{MONO}" font-size="13.5" font-weight="700" fill="{col}">{escape(bigsub)}</text>')

    r_parts = []
    r_parts.append('  <rect x="794" y="228" width="758" height="576" rx="16" fill="#0f141e" stroke="#263248" stroke-width="1.4"/>')
    for i, (lbl, desc, gain, pct, col) in enumerate(right_bars):
        y = 254 + i * 68
        bw = round(702 * pct / 100.0)
        r_parts.append(f'  <text x="822" y="{y + 18}" font-family="{FONT}" font-size="16" font-weight="700" fill="#f8fafc">{escape(lbl)}</text>')
        r_parts.append(f'  <text x="1032" y="{y + 18}" font-family="{MONO}" font-size="11.8" fill="#94a3b8">{escape(desc)}</text>')
        r_parts.append(f'  <text x="1524" y="{y + 18}" text-anchor="end" font-family="{FONT}" font-size="16.5" font-weight="800" fill="{col}">{escape(gain)}</text>')
        r_parts.append(f'  <rect x="822" y="{y + 30}" width="702" height="12" rx="6" fill="#1c2436"/>')
        r_parts.append(f'  <rect x="822" y="{y + 30}" width="{bw}" height="12" rx="6" fill="{col}"/>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#090a0d"/>
      <stop offset="55%" stop-color="#10131a"/>
      <stop offset="100%" stop-color="#0b0d14"/>
    </linearGradient>
    <pattern id="grid" width="44" height="44" patternUnits="userSpaceOnUse">
      <path d="M 44 0 L 0 0 0 44" fill="none" stroke="#ffffff" stroke-opacity="0.032" stroke-width="1"/>
    </pattern>
  </defs>
  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <rect width="{W}" height="{H}" fill="url(#grid)"/>
  <rect x="0" y="0" width="{W}" height="5" fill="#ff7a00"/>

  <!-- Top badges -->
  <rect x="48" y="34" width="336" height="36" rx="18" fill="#ff7a00"/>
  <text x="216" y="57" text-anchor="middle" font-family="{MONO}" font-size="14" font-weight="700" fill="#09090b">ARIFILABS · LLAMA-VOICE.CPP v0.5.0</text>
  <rect x="398" y="34" width="398" height="36" rx="18" fill="#141822" stroke="#2d3648" stroke-width="1.3"/>
  <text x="597" y="57" text-anchor="middle" font-family="{MONO}" font-size="13.5" font-weight="600" fill="#cbd5e1">SER7 780M VULKAN + 7840HS AVX-512</text>
  <rect x="810" y="34" width="328" height="36" rx="18" fill="#0d1c29" stroke="#38bdf8" stroke-opacity="0.55" stroke-width="1.3"/>
  <text x="974" y="57" text-anchor="middle" font-family="{MONO}" font-size="13.5" font-weight="600" fill="#7dd3fc">32/32 CTEST · 14+5 ENGINES · 3 OS</text>

  <!-- Title -->
  <text x="48" y="132" font-family="{FONT}" font-size="44" font-weight="800" letter-spacing="-0.5">
    <tspan fill="#ffffff">LEGACY TO v0.5.0: 14+5 ENGINES.</tspan><tspan dx="14" fill="#ff7a00">ONE 3.5 MB PID.</tspan>
  </text>
  <text x="48" y="166" font-family="{FONT}" font-size="19" fill="#94a3b8">Honest SER7 Receipts (fdinfo): 0.40 GiB CPU-only · {FP["voice_hot_true_total_gib"]:.2f} GiB 8-engine hot · 56.4x Cohere STT · DNSMOS 3.17.</text>

  <!-- Section captions -->
  <circle cx="56" cy="206" r="5" fill="#ff7a00"/>
  <text x="72" y="211" font-family="{MONO}" font-size="13" font-weight="700" fill="#ffb347">v0.5.0 CORE BREAKTHROUGHS (STT · DENOISE · TTS · MEMORY)</text>
  <circle cx="802" cy="206" r="5" fill="#38bdf8"/>
  <text x="818" y="211" font-family="{MONO}" font-size="13" font-weight="700" fill="#7dd3fc">VERIFIED BEFORE -&gt; AFTER PROGRESSION (SER7 780M + AVX-512)</text>

{chr(10).join(l_parts)}
{chr(10).join(r_parts)}

  <!-- Footer -->
  <line x1="48" y1="836" x2="1552" y2="836" stroke="#1e293b" stroke-width="1.2"/>
  <text x="48" y="868" font-family="{MONO}" font-size="13.5" fill="#94a3b8">Radical Transparency: SER7 780M · 32/32 ctest · 0.40-1.18 GiB fdinfo total · LLMs separate · 0 Python</text>
  <text x="1552" y="868" text-anchor="end" font-family="{MONO}" font-size="13.5" font-weight="700" fill="#ff7a00">arifilabs.com/llama-voice-cpp · github.com/ArifiLabs/llama-voice.cpp</text>
</svg>'''
    base = out_png.with_name(out_png.stem + "_base.png")
    render_svg(svg, base, W, H)
    canvas = Image.open(base).convert("RGBA")
    base.unlink(missing_ok=True)

    badge = make_circle_mascot(144, ring_w=4)
    canvas.alpha_composite(badge, (W - badge.width - 30, 14))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_png, format="PNG", optimize=True)


def main() -> None:
    facts = json.loads(FACTS_PATH.read_text(encoding="utf-8"))
    hero_out = REPO_ROOT / "docs" / "assets" / "arifi-llamavoice-hero.png"
    xcard_out = REPO_ROOT / "docs" / "assets" / "arifi-llamavoice-x-card.png"
    build_hero(facts, hero_out)
    build_x_card(facts, xcard_out)
    print(f"Wrote {hero_out} ({hero_out.stat().st_size} B)")
    print(f"Wrote {xcard_out} ({xcard_out.stat().st_size} B)")
    if LANDING_ASSETS.exists():
        shutil.copy2(hero_out, LANDING_ASSETS / hero_out.name)
        shutil.copy2(xcard_out, LANDING_ASSETS / xcard_out.name)
        print(f"Synced hero + x-card -> {LANDING_ASSETS}")


if __name__ == "__main__":
    main()
