#!/usr/bin/env python3
"""Reusable v2.2 ArifiLabs Hugging Face renderer:
1. Hero Banner (1600x560): Arifi Labs | llama-voice.cpp x ORIGINAL + 6-stage pipeline locator
   + inline upstream logo/emblem + title/subtitle + 4 metric pills + CLI download bar + Sister Llama.
2. Before vs After Engineering Story Card (1600x820): Original -> 4 Steps -> Verified Result
   + Honest Receipts (What We Tested & Ruled Out) + Honest Sibling Model Picker.
3. Clean 5-block Markdown README preserving existing playable audio demos and exact YAML/SHA-256.
"""

from __future__ import annotations

import json
import os
import subprocess
from html import escape
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # readme-only mode does not require Pillow
    Image = ImageDraw = ImageFont = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
ARIFI_ROOT = Path(os.environ.get("ARIFI_ROOT") or Path(__file__).resolve().parents[4])
WORDMARK_DARK = ARIFI_ROOT / "company" / "02-brand" / "logo" / "wordmark" / "png" / "arifilabs-wordmark-dark-1200.png"
SISTER_LLAMA = ARIFI_ROOT / "cache" / "covers-work" / "sister-llama-master-x4.png"
ARIFI_ICON = ARIFI_ROOT / "company" / "02-brand" / "logo" / "mark" / "png" / "favicon-512.png"

FONT = "DejaVu Sans, Noto Sans, Cantarell, sans-serif"
MONO = "DejaVu Sans Mono, monospace"

_FONT_FILES = {
    (False, False): "/usr/share/fonts/TTF/DejaVuSans.ttf",
    (False, True): "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    (True, False): "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    (True, True): "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
}
_FONT_CACHE: dict[tuple[bool, bool, int], ImageFont.FreeTypeFont] = {}


def measure_px(text: str, fs: float, mono: bool = False, bold: bool = False) -> float:
    """Measure rendered SVG glyph width using exact system DejaVu TTF metrics + 4% Pango safety margin."""
    key = (mono, bold, max(10, int(round(fs * 10))))
    font = _FONT_CACHE.get(key)
    if font is None:
        font = ImageFont.truetype(_FONT_FILES[(mono, bold)], key[2])
        _FONT_CACHE[key] = font
    return (font.getlength(text) / 10.0) * 1.04


def fit_fs(
    text: str,
    max_px: float,
    base_fs: float,
    min_fs: float = 9.5,
    mono: bool = False,
    bold: bool = False,
) -> float:
    """Shrink font size cleanly only when a string would exceed its card width budget."""
    w = measure_px(text, base_fs, mono=mono, bold=bold)
    if w <= max_px:
        return base_fs
    scaled = base_fs * (max_px / max(1.0, w))
    fs = max(min_fs, round(scaled * 2.0) / 2.0)
    while fs > min_fs and measure_px(text, fs, mono=mono, bold=bold) > max_px:
        fs = round(fs - 0.3, 1)
    return max(min_fs, fs)

STAGES_META = [
    ("1. Audio Clean", 142),
    ("2. VAD & Turn", 156),
    ("3. Speech-to-Text", 168),
    ("4. Speaker ID", 140),
    ("5. Text-to-Speech", 170),
    ("6. 48 kHz Studio", 156),
]


def render_svg(svg_text: str, png_path: Path, width: int, height: int) -> None:
    assert "\u2014" not in svg_text and "\u2013" not in svg_text, f"Em/en dash found in SVG for {png_path}"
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


def make_monogram_emblem(code: str, accent: str, size: int, radius: int) -> Image.Image:
    """Render a crisp Arifi-styled vector emblem for solo-author or placeholder upstream avatars."""
    fs = int(size * (0.36 if len(code) <= 2 else 0.28))
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">
  <defs>
    <linearGradient id="mb" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#111a2e"/>
      <stop offset="100%" stop-color="#0a101d"/>
    </linearGradient>
  </defs>
  <rect width="{size}" height="{size}" rx="{radius}" fill="url(#mb)"/>
  <circle cx="{size*0.5:.1f}" cy="{size*0.5:.1f}" r="{size*0.38:.1f}" fill="{accent}" fill-opacity="0.14" stroke="{accent}" stroke-opacity="0.45" stroke-width="{max(1.2, size*0.018):.1f}"/>
  <text x="{size*0.5:.1f}" y="{size*0.56:.1f}" text-anchor="middle" font-family="{MONO}" font-size="{fs}" font-weight="800" fill="#f8fafc">{escape(code)}</text>
</svg>'''
    tmp = Path("/tmp/_monogram_tmp.png")
    render_svg(svg, tmp, size, size)
    im = Image.open(tmp).convert("RGBA")
    tmp.unlink(missing_ok=True)
    return im


def make_rounded_logo(logo_path: Path, size: int, radius: int = 18, invert_dark_alpha: bool = True) -> Image.Image:
    """Universally frame any upstream org avatar (transparent white, black-alpha, or opaque square)."""
    im = Image.open(logo_path).convert("RGBA")
    alpha = im.getchannel("A")
    a_min, _ = alpha.getextrema()
    has_transparency = a_min < 240

    if has_transparency:
        trimmed = trim_alpha(im, thresh=10)
        px = [p for p in trimmed.get_flattened_data() if p[3] > 30]
        lum = sum(0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2] for p in px) / max(1, len(px))
        if lum < 90 and invert_dark_alpha:
            # Pure dark transparent glyph (like OpenAI / BreezeBlue): invert to crisp white on dark glass
            r, g, b, a = trimmed.split()
            r = r.point(lambda v: 255 - v)
            g = g.point(lambda v: 255 - v)
            b = b.point(lambda v: 255 - v)
            trimmed = Image.merge("RGBA", (r, g, b, a))
            bg_col = (14, 22, 38, 240)
        elif lum >= 130:
            bg_col = (14, 22, 38, 240)
        else:
            bg_col = (241, 245, 249, 245)
        pad = int(size * 0.16)
        inner = max(8, size - 2 * pad)
        scale = min(inner / max(1, trimmed.width), inner / max(1, trimmed.height))
        rw = max(1, round(trimmed.width * scale))
        rh = max(1, round(trimmed.height * scale))
        resized = trimmed.resize((rw, rh), Image.Resampling.LANCZOS)
        tile = Image.new("RGBA", (size, size), bg_col)
        tile.alpha_composite(resized, ((size - rw) // 2, (size - rh) // 2))
    else:
        side = min(im.width, im.height)
        left = (im.width - side) // 2
        top = (im.height - side) // 2
        sq = im.crop((left, top, left + side, top + side))
        tile = sq.resize((size, size), Image.Resampling.LANCZOS)

    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((0, 0, size - 1, size - 1), radius=radius, fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(tile, (0, 0), mask)
    return out


def pill_svg(x: int, y: int, w: int, h: int, text: str, col: str, bg: str, fs: float = 13.0) -> str:
    rx = h // 2
    return (
        f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{bg}" fill-opacity="0.18" '
        f'stroke="{col}" stroke-opacity="0.72" stroke-width="1.3"/>\n'
        f'  <text x="{x + w / 2:.1f}" y="{y + h * 0.63:.1f}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="{fs}" font-weight="700" fill="{col}">{escape(text)}</text>'
    )


def auto_pill_w(text: str, fs: float = 13.0, pad: int = 34) -> int:
    return max(108, int(round(len(text) * (fs * 0.61) + pad)))


def build_hero_v22(spec: dict, logo_img_path: Path | None, out_png: Path) -> None:
    W, H = 1600, 560
    active_stages = set(spec["stages"])  # 1-based stage indices, e.g. {2} or {2,3,5} or {1,2,3,4,5,6}

    ribbon_parts = []
    rx = 68
    ry = 172
    rh = 38
    gap = 18
    for idx, (label, sw) in enumerate(STAGES_META, start=1):
        active = idx in active_stages
        if active:
            ribbon_parts.append(
                f'  <rect x="{rx}" y="{ry}" width="{sw}" height="{rh}" rx="10" fill="url(#amber)" filter="url(#glow)"/>\n'
                f'  <circle cx="{rx + 16}" cy="{ry + rh/2:.1f}" r="4.0" fill="#090c12"/>\n'
                f'  <text x="{rx + sw/2 + 6:.1f}" y="{ry + 24:.1f}" text-anchor="middle" font-family="{FONT}" '
                f'font-size="13.2" font-weight="800" fill="#090c12">{escape(label)}</text>'
            )
        else:
            ribbon_parts.append(
                f'  <rect x="{rx}" y="{ry}" width="{sw}" height="{rh}" rx="10" fill="#131b2b" '
                f'stroke="#25324a" stroke-width="1.2"/>\n'
                f'  <text x="{rx + sw/2:.1f}" y="{ry + 24:.1f}" text-anchor="middle" font-family="{FONT}" '
                f'font-size="12.5" font-weight="600" fill="#64748b">{escape(label)}</text>'
            )
        if idx < len(STAGES_META):
            ax1 = rx + sw + 3
            ax2 = rx + sw + gap - 4
            ay = ry + rh / 2
            next_active = (idx + 1) in active_stages
            col = "#ff9e44" if (active or next_active) else "#334155"
            ribbon_parts.append(
                f'  <line x1="{ax1}" y1="{ay:.1f}" x2="{ax2}" y2="{ay:.1f}" stroke="{col}" stroke-width="1.6"/>\n'
                f'  <polygon points="{ax2},{ay-3.5:.1f} {ax2+5},{ay:.1f} {ax2},{ay+3.5:.1f}" fill="{col}"/>'
            )
        rx += sw + gap

    # Dynamic pixel-exact sizing for top ORIGINAL pill so long repo handles never clip!
    orig_tag = spec.get("orig_tag", "ORIGINAL")
    orig_label = spec["orig_label"]
    lic_badge = spec["lic_badge"]
    orig_pill_x = 590
    orig_tag_x = orig_pill_x + 42
    orig_tag_w = measure_px(orig_tag, 11.5, mono=True, bold=True)
    orig_name_x = int(round(orig_tag_x + orig_tag_w + 10))
    lic_w = max(66, int(round(measure_px(lic_badge, 10.6, mono=True, bold=True) + 22)))
    max_orig_text_w = max(140.0, 1126.0 - orig_name_x - 12.0 - lic_w - 10.0)
    orig_fs = fit_fs(orig_label, max_orig_text_w, base_fs=14.2, min_fs=9.6, mono=True, bold=True)
    orig_text_w = measure_px(orig_label, orig_fs, mono=True, bold=True)
    lic_x = int(round(orig_name_x + orig_text_w + 12))
    orig_pill_w = int(round((lic_x + lic_w + 10) - orig_pill_x))

    lic_col = "#34d399" if spec.get("lic_kind", "open") == "open" else "#fbbf24"
    lic_bg = "#059669" if spec.get("lic_kind", "open") == "open" else "#b45309"

    # Metric pills (uniform pixel-exact sizing, never overflowing past x=1100)
    palette = [
        ("#38bdf8", "#0284c7"),
        ("#fb923c", "#ea580c"),
        ("#c084fc", "#7e22ce"),
        ("#34d399", "#059669"),
    ]
    pills_list = spec["pills"][:4]
    pill_fs = 12.8
    pill_pad = 30
    pill_gap = 12
    while pill_fs > 10.2:
        widths = [max(100, int(round(measure_px(lbl, pill_fs, mono=True, bold=True) + pill_pad))) for lbl in pills_list]
        if sum(widths) + pill_gap * (len(widths) - 1) <= 1032:
            break
        pill_fs = round(pill_fs - 0.4, 1)
        pill_pad = max(20, pill_pad - 2)
    widths = [max(96, int(round(measure_px(lbl, pill_fs, mono=True, bold=True) + pill_pad))) for lbl in pills_list]
    pill_parts = []
    px = 68
    for i, (label, pw) in enumerate(zip(pills_list, widths)):
        col, bg = palette[i % len(palette)]
        pill_parts.append(pill_svg(px, 404, pw, 34, label, col, bg, fs=pill_fs))
        px += pw + pill_gap

    title = spec["title"]
    subtitle = spec["subtitle"]
    title_fs = fit_fs(title, 898.0, base_fs=48.0, min_fs=30.0, bold=True)
    sub_fs = fit_fs(subtitle, 898.0, base_fs=21.0, min_fs=13.5)

    dl_cmd = spec["dl_cmd"]
    dl_fs = fit_fs(dl_cmd, 470.0, base_fs=13.0, min_fs=10.8, mono=True)
    dl_w = max(290, int(round(measure_px(dl_cmd, dl_fs, mono=True) + 48)))
    footer_x = 68 + dl_w + 18
    footer_txt = "Zero Python  |  Pure C++20  |  arifilabs.com/llama-voice-cpp"
    footer_fs = fit_fs(footer_txt, max(220.0, 1110.0 - footer_x), base_fs=12.6, min_fs=9.8, mono=True)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#080b11"/>
      <stop offset="56%" stop-color="#0e1422"/>
      <stop offset="100%" stop-color="#17110d"/>
    </linearGradient>
    <linearGradient id="amber" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#ff6b00"/>
      <stop offset="100%" stop-color="#ffaa33"/>
    </linearGradient>
    <radialGradient id="spot" cx="84%" cy="54%" r="36%">
      <stop offset="0%" stop-color="#ff7a00" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="#080b11" stop-opacity="0.0"/>
    </radialGradient>
    <radialGradient id="logoSpot" cx="10%" cy="56%" r="16%">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#080b11" stop-opacity="0.0"/>
    </radialGradient>
    <filter id="glow" x="-15%" y="-30%" width="130%" height="180%">
      <feDropShadow dx="0" dy="0" stdDeviation="8" flood-color="#ff7a00" flood-opacity="0.45"/>
    </filter>
    <filter id="cardShadow" x="-10%" y="-10%" width="120%" height="125%">
      <feDropShadow dx="0" dy="8" stdDeviation="12" flood-color="#000000" flood-opacity="0.45"/>
    </filter>
  </defs>

  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <rect width="{W}" height="{H}" fill="url(#spot)"/>
  <rect width="{W}" height="{H}" fill="url(#logoSpot)"/>
  <rect x="0" y="0" width="{W}" height="6" fill="url(#amber)"/>

  <!-- Top Co-Brand Lockup -->
  <line x1="316" y1="54" x2="316" y2="96" stroke="#2c3a54" stroke-width="1.6"/>
  <rect x="336" y="54" width="206" height="40" rx="10" fill="#ff7a00" fill-opacity="0.14" stroke="#ff9e44" stroke-opacity="0.65" stroke-width="1.3"/>
  <circle cx="356" cy="74" r="5" fill="#ff7a00"/>
  <text x="447" y="79" text-anchor="middle" font-family="{MONO}" font-size="16" font-weight="700" fill="#f8fafc">llama-voice.cpp</text>

  <text x="566" y="81" text-anchor="middle" font-family="{FONT}" font-size="22" font-weight="700" fill="#64748b">x</text>

  <rect x="{orig_pill_x}" y="54" width="{orig_pill_w}" height="40" rx="10" fill="#131c2e" stroke="#334155" stroke-width="1.3"/>
  <text x="{orig_tag_x}" y="79" font-family="{MONO}" font-size="11.5" font-weight="700" fill="#94a3b8">{escape(spec.get("orig_tag", "ORIGINAL"))}</text>
  <text x="{orig_name_x}" y="79" font-family="{MONO}" font-size="{orig_fs}" font-weight="700" fill="#38bdf8">{escape(orig_label)}</text>
  <rect x="{lic_x}" y="62" width="{lic_w}" height="24" rx="12" fill="{lic_bg}" fill-opacity="0.22" stroke="{lic_col}" stroke-opacity="0.62"/>
  <text x="{lic_x + lic_w/2:.1f}" y="78" text-anchor="middle" font-family="{MONO}" font-size="10.8" font-weight="700" fill="{lic_col}">{escape(lic_badge)}</text>

  <line x1="68" y1="120" x2="1096" y2="120" stroke="#1e293b" stroke-width="1.2"/>

  <!-- Voice Pipeline Stage Locator -->
  <text x="68" y="156" font-family="{MONO}" font-size="11.5" font-weight="700" fill="#94a3b8" letter-spacing="1.1">{escape(spec["role_eyebrow"])}</text>
{chr(10).join(ribbon_parts)}

  <!-- Inline Upstream Logo Block + Title & Subtitle -->
  <g filter="url(#cardShadow)">
    <rect x="68" y="250" width="112" height="112" rx="22" fill="#0e1626" stroke="#38bdf8" stroke-opacity="0.55" stroke-width="1.5"/>
  </g>
  <text x="202" y="303" font-family="{FONT}" font-size="{title_fs}" font-weight="800" fill="#f8fafc">{escape(title)}</text>
  <text x="202" y="346" font-family="{FONT}" font-size="{sub_fs}" fill="#cbd5e1">{escape(subtitle)}</text>

  <!-- Proof Pills -->
{chr(10).join(pill_parts)}

  <!-- Quickstart + Brand Footer -->
  <rect x="68" y="476" width="{dl_w}" height="34" rx="8" fill="#0f172a" stroke="#334155" stroke-width="1.1"/>
  <text x="84" y="498" font-family="{MONO}" font-size="{dl_fs}" fill="#ffb347">$</text>
  <text x="102" y="498" font-family="{MONO}" font-size="{dl_fs}" fill="#e2e8f0">{escape(dl_cmd)}</text>
  <text x="{footer_x}" y="498" font-family="{MONO}" font-size="{footer_fs}" fill="#64748b">{escape(footer_txt)}</text>
</svg>'''

    base_png = out_png.with_name(out_png.stem + "_base.png")
    render_svg(svg, base_png, W, H)
    canvas = Image.open(base_png).convert("RGBA")
    base_png.unlink(missing_ok=True)

    # 1. Arifi Labs wordmark
    if WORDMARK_DARK.exists():
        wm = trim_alpha(Image.open(WORDMARK_DARK).convert("RGBA"))
        wm_h = 46
        wm_w = round(wm.width * (wm_h / wm.height))
        wm = wm.resize((wm_w, wm_h), Image.Resampling.LANCZOS)
        canvas.alpha_composite(wm, (68, 52))

    # 2. Upstream logo or monogram emblem (mini header icon + inline 108x108 hero block)
    if logo_img_path is not None and logo_img_path.exists():
        mini = make_rounded_logo(logo_img_path, 26, radius=6)
        big = make_rounded_logo(logo_img_path, 108, radius=20)
    else:
        code, accent = spec.get("emblem", ("LV", "#ff7a00"))
        mini = make_monogram_emblem(code, accent, 26, radius=6)
        big = make_monogram_emblem(code, accent, 108, radius=20)
    canvas.alpha_composite(mini, (orig_pill_x + 10, 61))
    canvas.alpha_composite(big, (70, 252))

    # 3. Sister Llama right edge
    if SISTER_LLAMA.exists():
        art = trim_alpha(Image.open(SISTER_LLAMA).convert("RGBA"))
        crop_h = int(art.height * 0.64)
        art = art.crop((0, 0, art.width, crop_h))
        target_h = 532
        target_w = round(art.width * (target_h / art.height))
        art = art.resize((target_w, target_h), Image.Resampling.LANCZOS)
        x = W - target_w - 22
        y = H - target_h
        canvas.alpha_composite(art, (x, y))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_png, format="PNG", optimize=True)


def build_story_v22(spec: dict, out_png: Path) -> None:
    W, H = 1600, 820
    s = spec["story"]

    # Render 4 center steps (box inner text budget: 370 px)
    step_colors = ["#ffb347", "#38bdf8", "#c084fc", "#34d399"]
    step_parts = []
    for i, (st_title, st_desc) in enumerate(s["steps"][:4]):
        y0 = 284 + i * 64
        col = step_colors[i % len(step_colors)]
        t_fs = fit_fs(st_title, 370.0, base_fs=12.8, min_fs=9.8, mono=True, bold=True)
        d_fs = fit_fs(st_desc, 370.0, base_fs=13.2, min_fs=10.0)
        step_parts.append(
            f'  <rect x="600" y="{y0}" width="400" height="54" rx="10" fill="#1c2233" stroke="#334155"/>\n'
            f'  <text x="616" y="{y0 + 22}" font-family="{MONO}" font-size="{t_fs}" font-weight="700" fill="{col}">{escape(st_title)}</text>\n'
            f'  <text x="616" y="{y0 + 42}" font-family="{FONT}" font-size="{d_fs}" fill="#cbd5e1">{escape(st_desc)}</text>'
        )

    # Render Before bullets (3, inner budget: 404 px)
    before_bullets = []
    for i, b in enumerate(s["before_pains"][:3]):
        line = f"• {b}"
        b_fs = fit_fs(line, 404.0, base_fs=14.5, min_fs=10.5)
        before_bullets.append(
            f'  <text x="80" y="{454 + i * 26}" font-family="{FONT}" font-size="{b_fs}" fill="#cbd5e1">{escape(line)}</text>'
        )

    # Render After bullets (2, inner budget: 404 px)
    after_bullets = []
    for i, b in enumerate(s["after_wins"][:2]):
        line = f"• {b}"
        a_fs = fit_fs(line, 404.0, base_fs=14.5, min_fs=10.5)
        after_bullets.append(
            f'  <text x="1120" y="{494 + i * 26}" font-family="{FONT}" font-size="{a_fs}" fill="#e2e8f0">{escape(line)}</text>'
        )

    # Render Bottom-Left Honest Receipts (2 items x 2 lines, inner budget: 682 / 668 px)
    rec_parts = []
    for i, (l1, l2) in enumerate(s["ruled_out"][:2]):
        y1 = 644 + i * 58
        t1 = f"• {l1}"
        f1 = fit_fs(t1, 682.0, base_fs=14.5, min_fs=10.8)
        f2 = fit_fs(l2, 668.0, base_fs=14.2, min_fs=10.6)
        rec_parts.append(
            f'  <text x="82" y="{y1}" font-family="{FONT}" font-size="{f1}" fill="#e2e8f0">{escape(t1)}</text>\n'
            f'  <text x="96" y="{y1 + 21}" font-family="{FONT}" font-size="{f2}" fill="#cbd5e1">{escape(l2)}</text>'
        )

    # Render Bottom-Right Model Picker (3 aligned rows, auto-gapped so label & desc never touch or clip!)
    picker_rows = s["picker"][:3]
    max_lbl_px = max((measure_px(lbl, 14.6, bold=True) for lbl, _ in picker_rows), default=160.0)
    desc_x = int(round(max(1038.0, min(1108.0, 842.0 + max_lbl_px + 18.0))))
    max_lbl_budget = float(desc_x - 842 - 14)
    max_desc_budget = float(1526 - desc_x)
    pick_parts = []
    for i, (lbl, desc) in enumerate(picker_rows):
        yp = 646 + i * 38
        lcol = "#4ade80" if i == 0 else "#cbd5e1"
        dcol = "#e2e8f0" if i == 0 else "#cbd5e1"
        lfs = fit_fs(lbl, max_lbl_budget, base_fs=14.6, min_fs=10.8, bold=True)
        dfs = fit_fs(desc, max_desc_budget, base_fs=14.4, min_fs=10.6)
        pick_parts.append(
            f'  <text x="842" y="{yp}" font-family="{FONT}" font-size="{lfs}" font-weight="700" fill="{lcol}">{escape(lbl)}</text>\n'
            f'  <text x="{desc_x}" y="{yp}" font-family="{FONT}" font-size="{dfs}" fill="{dcol}">{escape(desc)}</text>'
        )

    # Pixel-exact header + column card font sizing (404 px budget per column)
    hw_tag = s["hw_tag"]
    hw_w = measure_px(hw_tag, 12.8, mono=True)
    hl_fs = fit_fs(s["headline"], max(620.0, 1544.0 - hw_w - 28.0 - 56.0), base_fs=31.0, min_fs=21.0, bold=True)

    b_title_fs = fit_fs(s["before_title"], 404.0, base_fs=21.0, min_fs=14.0, bold=True)
    b_sub_fs = fit_fs(s["before_sub"], 404.0, base_fs=14.0, min_fs=10.5)
    b_rt_fs = fit_fs(s["before_runtime"], 404.0, base_fs=15.5, min_fs=11.0)
    b_val_fs = fit_fs(s["before_metric_val"], 404.0, base_fs=19.5, min_fs=12.5, bold=True)

    built_title_fs = fit_fs(s["built_title"], 404.0, base_fs=21.0, min_fs=14.0, bold=True)

    a_repo_fs = fit_fs(spec["repo_id"], 404.0, base_fs=20.5, min_fs=13.0, bold=True)
    a_val_fs = fit_fs(s["after_metric_val"], 404.0, base_fs=21.0, min_fs=13.0, bold=True)
    a_sub_fs = fit_fs(s["after_metric_sub"], 404.0, base_fs=12.5, min_fs=9.8, mono=True)
    a_fp_fs = fit_fs(s["after_footprint"], 404.0, base_fs=15.5, min_fs=11.0, bold=True)
    a_par_fs = fit_fs(s["after_parity"], 404.0, base_fs=12.8, min_fs=9.8, mono=True)

    rec_ref_fs = fit_fs(s["receipt_ref"], 682.0, base_fs=12.0, min_fs=9.6, mono=True)
    browse_footer = "Browse all 26 voice GGUFs: huggingface.co/ArifiLabs  |  arifilabs.com/llama-voice-cpp"
    browse_fs = fit_fs(browse_footer, 682.0, base_fs=12.0, min_fs=9.6, mono=True)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#080c13"/>
      <stop offset="55%" stop-color="#0f1726"/>
      <stop offset="100%" stop-color="#131018"/>
    </linearGradient>
    <linearGradient id="amber" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#ff6b00"/>
      <stop offset="100%" stop-color="#ffaa33"/>
    </linearGradient>
    <filter id="shadow" x="-5%" y="-5%" width="110%" height="115%">
      <feDropShadow dx="0" dy="8" stdDeviation="12" flood-color="#000000" flood-opacity="0.42"/>
    </filter>
  </defs>

  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <rect x="0" y="0" width="{W}" height="6" fill="url(#amber)"/>

  <!-- Header -->
  <text x="56" y="54" font-family="{MONO}" font-size="12.5" font-weight="700" fill="#ffb347" letter-spacing="1.2">ENGINEERING STORY: BEFORE VS AFTER</text>
  <text x="56" y="92" font-family="{FONT}" font-size="{hl_fs}" font-weight="800" fill="#f8fafc">{escape(s["headline"])}</text>
  <text x="1544" y="90" text-anchor="end" font-family="{MONO}" font-size="12.8" fill="#94a3b8">{escape(hw_tag)}</text>
  <line x1="56" y1="112" x2="1544" y2="112" stroke="#1e293b" stroke-width="1.2"/>

  <!-- COLUMN 1: BEFORE -->
  <g filter="url(#shadow)">
    <rect x="56" y="136" width="448" height="414" rx="16" fill="#101726" stroke="#475569" stroke-width="1.4"/>
  </g>
  <rect x="80" y="160" width="214" height="28" rx="14" fill="#ef4444" fill-opacity="0.16" stroke="#f87171" stroke-opacity="0.65"/>
  <text x="187" y="179" text-anchor="middle" font-family="{MONO}" font-size="12" font-weight="700" fill="#fca5a5">BEFORE · ORIGINAL STACK</text>
  <text x="80" y="220" font-family="{FONT}" font-size="{b_title_fs}" font-weight="800" fill="#f8fafc">{escape(s["before_title"])}</text>
  <text x="80" y="246" font-family="{FONT}" font-size="{b_sub_fs}" fill="#94a3b8">{escape(s["before_sub"])}</text>
  <line x1="80" y1="266" x2="480" y2="266" stroke="#1e293b" stroke-width="1.2"/>

  <text x="80" y="298" font-family="{MONO}" font-size="12" font-weight="700" fill="#94a3b8">ORIGINAL RUNTIME</text>
  <text x="80" y="322" font-family="{FONT}" font-size="{b_rt_fs}" fill="#e2e8f0">{escape(s["before_runtime"])}</text>

  <text x="80" y="362" font-family="{MONO}" font-size="12" font-weight="700" fill="#94a3b8">{escape(s["before_metric_lbl"])}</text>
  <text x="80" y="388" font-family="{FONT}" font-size="{b_val_fs}" font-weight="800" fill="#fca5a5">{escape(s["before_metric_val"])}</text>

  <text x="80" y="428" font-family="{MONO}" font-size="12" font-weight="700" fill="#94a3b8">TYPICAL PRODUCTION PAIN</text>
{chr(10).join(before_bullets)}

  <!-- Arrow 1 -> 2 -->
  <line x1="514" y1="343" x2="558" y2="343" stroke="#ff9e44" stroke-width="3"/>
  <polygon points="556,334 572,343 556,352" fill="#ff9e44"/>

  <!-- COLUMN 2: WHAT WE BUILT -->
  <g filter="url(#shadow)">
    <rect x="576" y="136" width="448" height="414" rx="16" fill="#141724" stroke="#ff7a00" stroke-width="1.8"/>
  </g>
  <rect x="600" y="160" width="234" height="28" rx="14" fill="#ff7a00" fill-opacity="0.18" stroke="#ffb347" stroke-opacity="0.72"/>
  <text x="717" y="179" text-anchor="middle" font-family="{MONO}" font-size="12" font-weight="700" fill="#ffb347">WHAT WE BUILT · 4 STEPS</text>
  <text x="600" y="220" font-family="{FONT}" font-size="{built_title_fs}" font-weight="800" fill="#f8fafc">{escape(s["built_title"])}</text>
  <text x="600" y="246" font-family="{FONT}" font-size="14" fill="#94a3b8">Zero Python · Zero PyTorch · Zero ONNX</text>
  <line x1="600" y1="266" x2="1000" y2="266" stroke="#2a2433" stroke-width="1.2"/>
{chr(10).join(step_parts)}

  <!-- Arrow 2 -> 3 -->
  <line x1="1034" y1="343" x2="1078" y2="343" stroke="#34d399" stroke-width="3"/>
  <polygon points="1076,334 1092,343 1076,352" fill="#34d399"/>

  <!-- COLUMN 3: AFTER -->
  <g filter="url(#shadow)">
    <rect x="1096" y="136" width="448" height="414" rx="16" fill="#0d1b1e" stroke="#22c55e" stroke-width="1.8"/>
  </g>
  <rect x="1120" y="160" width="224" height="28" rx="14" fill="#22c55e" fill-opacity="0.18" stroke="#4ade80" stroke-opacity="0.72"/>
  <text x="1232" y="179" text-anchor="middle" font-family="{MONO}" font-size="12" font-weight="700" fill="#4ade80">AFTER · VERIFIED RESULT</text>
  <text x="1120" y="220" font-family="{FONT}" font-size="{a_repo_fs}" font-weight="800" fill="#f8fafc">{escape(spec["repo_id"])}</text>
  <text x="1120" y="246" font-family="{FONT}" font-size="14" fill="#86efac">Inside one 3.5 MB C++20 binary</text>
  <line x1="1120" y1="266" x2="1520" y2="266" stroke="#1b3a34" stroke-width="1.2"/>

  <text x="1120" y="298" font-family="{MONO}" font-size="12" font-weight="700" fill="#86efac">{escape(s["after_metric_lbl"])}</text>
  <text x="1120" y="326" font-family="{FONT}" font-size="{a_val_fs}" font-weight="800" fill="#4ade80">{escape(s["after_metric_val"])}</text>
  <text x="1120" y="348" font-family="{MONO}" font-size="{a_sub_fs}" fill="#cbd5e1">{escape(s["after_metric_sub"])}</text>

  <text x="1120" y="384" font-family="{MONO}" font-size="12" font-weight="700" fill="#86efac">FOOTPRINT &amp; PARITY</text>
  <text x="1120" y="408" font-family="{FONT}" font-size="{a_fp_fs}" font-weight="700" fill="#f8fafc">{escape(s["after_footprint"])}</text>
  <text x="1120" y="432" font-family="{MONO}" font-size="{a_par_fs}" fill="#cbd5e1">{escape(s["after_parity"])}</text>

  <text x="1120" y="468" font-family="{MONO}" font-size="12" font-weight="700" fill="#86efac">REAL-WORLD WIN (RADEON 780M)</text>
{chr(10).join(after_bullets)}

  <!-- BOTTOM HONEST ENGINEERING STRIP -->
  <g filter="url(#shadow)">
    <rect x="56" y="576" width="728" height="200" rx="14" fill="#131622" stroke="#f59e0b" stroke-opacity="0.55" stroke-width="1.3"/>
  </g>
  <text x="82" y="610" font-family="{MONO}" font-size="12.5" font-weight="700" fill="#fbbf24" letter-spacing="0.8">WHAT WE TESTED &amp; RULED OUT (HONEST RECEIPTS)</text>
{chr(10).join(rec_parts)}
  <text x="82" y="756" font-family="{MONO}" font-size="{rec_ref_fs}" fill="#94a3b8">{escape(s["receipt_ref"])}</text>

  <g filter="url(#shadow)">
    <rect x="816" y="576" width="728" height="200" rx="14" fill="#0f1726" stroke="#38bdf8" stroke-opacity="0.55" stroke-width="1.3"/>
  </g>
  <text x="842" y="610" font-family="{MONO}" font-size="12.5" font-weight="700" fill="#38bdf8" letter-spacing="0.8">WHICH MODEL SHOULD YOU PICK? (HONEST BOUNDARIES)</text>
{chr(10).join(pick_parts)}
  <text x="842" y="756" font-family="{MONO}" font-size="{browse_fs}" fill="#94a3b8">{escape(browse_footer)}</text>
</svg>'''
    render_svg(svg, out_png, W, H)


def human_size(nbytes: int) -> str:
    if nbytes >= 1024 * 1024 * 1024:
        return f"{nbytes / (1024**3):.2f} GiB"
    return f"{nbytes / (1024**2):.1f} MiB"


def overlay_catalog_truth(spec: dict, catalog: dict, scorecard: dict, hf_repos_total: int = 26) -> dict:
    """Overlay live measured release version, speed, and links from docs/product/ without wiping curated prose."""
    out = dict(spec)
    ver = catalog["current_release"]
    ctest_total = scorecard["agnosticism_and_tests"]["ctest_total"]
    eng_total = scorecard["engines_total"]
    dsp_total = scorecard["dsp_stages_total"]

    cat_by_repo = {
        it["hf_repo"]: it
        for st in catalog.get("stages", [])
        for it in st.get("items", [])
        if it.get("hf_repo")
    }
    matched = cat_by_repo.get(spec["repo_id"])
    out["current_release"] = ver
    out["engines_total"] = eng_total
    out["dsp_total"] = dsp_total
    out["ctest_total"] = ctest_total
    out["hf_repos_total"] = hf_repos_total
    out["runtime_ref"] = f"{ver} ({ctest_total}/{ctest_total} tests, MITNC-1.0 runtime)"
    if matched:
        out["live_verified"] = matched.get("verified_release") or ver
        out["live_speed"] = matched.get("speed_v073") or matched.get("speed", "")
        out["live_delta"] = matched.get("delta_v073", "")
        out["live_size"] = matched.get("size", "")
        out["live_best_for"] = matched.get("best_for", "")
        out["live_cmd"] = matched.get("cmd", "")
    return out


def build_readme_v22(spec: dict, inv_item: dict, preserved_audio_block: str = "") -> str:
    # Build YAML frontmatter preserving exact upstream weight license + base_model + pipeline_tag
    yl = ["---"]
    lic = inv_item.get("license") or spec.get("license_yaml", "apache-2.0")
    yl.append(f"license: {lic}")
    if inv_item.get("license_name"):
        yl.append(f"license_name: {inv_item['license_name']}")
    if inv_item.get("license_link"):
        yl.append(f"license_link: {inv_item['license_link']}")
    bm = inv_item.get("base_model") or ""
    if bm:
        yl.append(f"base_model: {bm}")
        yl.append("base_model_relation: quantized")
    pt = inv_item.get("pipeline_tag") or spec.get("pipeline_tag", "")
    if pt:
        yl.append(f"pipeline_tag: {pt}")
    yl.append("library_name: gguf")
    if spec.get("languages"):
        yl.append("language:")
        for lg in spec["languages"]:
            yl.append(f"  - {lg}")
    yl.append("tags:")
    for t in spec.get("tags", ["gguf", "llama-voice.cpp"]):
        yl.append(f"  - {t}")
    yl.append("---")
    yaml_hdr = "\n".join(yl) + "\n\n"

    # Build Files table from LIVE HF inventory so sizes & filenames are 100% exact!
    role_map = spec.get("file_notes", {})
    rows = [
        "| File | Size | Role / Recommended Use |",
        "| :--- | :---: | :--- |",
    ]
    sums_lines = []
    for g in sorted(inv_item.get("ggufs", []), key=lambda x: x["filename"]):
        fn = g["filename"]
        sz = human_size(int(g["size_bytes"]))
        note = role_map.get(fn, "Verified GGUF weights for `llama-voice.cpp`")
        rows.append(f"| **`{fn}`** | `{sz}` | {note} |")
        if g.get("sha256"):
            sums_lines.append(f"{g['sha256']}  {fn}")

    files_md = "\n".join(rows)
    sums_md = "\n".join(sums_lines)

    audio_sec = ""
    if preserved_audio_block.strip():
        audio_sec = "\n" + preserved_audio_block.strip() + "\n"

    extra_sec = ""
    if spec.get("extra_md"):
        extra_sec = "\n" + spec["extra_md"].strip() + "\n"

    license_notice = ""
    if spec.get("license_note"):
        license_notice = f"\n> **License note:** {spec['license_note']}\n"

    ver = spec.get("current_release", "v0.7.3")
    hf_repos_total = spec.get("hf_repos_total", 26)
    verified_strip = ""
    if spec.get("live_speed"):
        delta_txt = f" ({spec['live_delta']})" if spec.get("live_delta") else ""
        verified_strip = (
            f"\n> **Verified on `llama-voice.cpp {spec.get('live_verified', ver)}`:** "
            f"`{spec['live_speed']}`{delta_txt} · `{spec.get('live_size', '')}` · "
            f"[Hear & compare live against all {spec.get('engines_total', 25)} models]"
            f"(https://arifilabs.com/llama-voice-cpp/benchmarks.html)\n"
        )

    h1_title = spec["title"] if "llama-voice.cpp" in spec["title"] else f"{spec['title']} for `llama-voice.cpp`"

    md = f"""{yaml_hdr}![{spec['title']} Hero Banner](assets/hero-banner.png)

# {h1_title}

{spec['intro_md']}
{verified_strip}{license_notice}
![Before vs After Engineering Story](assets/before-after-story.png)
{audio_sec}{extra_sec}
## Files in This Repository

{files_md}

## 2-Command Quickstart (Zero Python)

```bash
{spec['quickstart_bash'].strip()}
```

## Honest Boundaries & Sibling Models

{spec['boundaries_md'].strip()}

<details>
<summary>SHA-256 Checksums (<code>SHA256SUMS.txt</code>)</summary>

```text
{sums_md}
```

</details>

## Attribution & Links

- **Original Upstream:** {spec['upstream_md']}
- **Model Weights License:** {spec['license_md']} *(Arifi Labs runtime & conversion scripts: `MITNC-1.0`)*
- **Native C++20 Runtime:** [ArifiLabs/llama-voice.cpp](https://github.com/ArifiLabs/llama-voice.cpp/releases/tag/{ver}) (`{spec['runtime_ref']}`)
- **Side-by-Side Live Audio Comparator:** [arifilabs.com/llama-voice-cpp/benchmarks.html](https://arifilabs.com/llama-voice-cpp/benchmarks.html)
- **Interactive HF Showcase Space:** [ArifiLabs/llama-voice-showcase](https://huggingface.co/spaces/ArifiLabs/llama-voice-showcase)
- **All {hf_repos_total} Voice GGUFs:** [ArifiLabs Local Voice AI (GGUF) Collection](https://huggingface.co/collections/ArifiLabs/local-voice-ai-gguf-6b1a2267c1ca6f3c94fb4723)
- **Product Hub:** [arifilabs.com/llama-voice-cpp](https://arifilabs.com/llama-voice-cpp/)
"""
    assert "\u2014" not in md and "\u2013" not in md, f"Em/en dash detected in README for {spec['repo_id']}"
    assert "claude" not in md.lower(), f"Disallowed 'Claude' reference detected in README for {spec['repo_id']}"
    return md
