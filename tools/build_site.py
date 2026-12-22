#!/usr/bin/env python3
"""Unified 4-Room Product Website + AI Exports Generator for ArifiLabs/llama-voice.cpp.

Generates the complete human-first product site and machine-readable AI files strictly from
docs/product/{catalog.json, releases.json, scorecards/vX.Y.Z.json}:
  - index.html (Overview)
  - get-started.html (Get Started, Hardware Matrix, Playbooks, Web Console)
  - benchmarks.html (Models & Benchmarks, Base vs. Now, 53-Route Capabilities Ledger)
  - releases.html (Historical Charts & Version Comparator)
  - capabilities.html (Canonical redirect to benchmarks.html)
  - llms.txt & capabilities.json (Machine-readable AI agent guides)
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "docs" / "product"
TPL_TEXT = (ROOT / "tools" / "site_templates" / "index.template.html").read_text(encoding="utf-8")


def extract_between(text: str, start_marker: str, end_marker: str) -> str:
    i = text.index(start_marker)
    j = text.index(end_marker, i) + len(end_marker)
    return text[i:j]


LOCKUP_SVG = extract_between(TPL_TEXT, '<svg class="lockup"', "</svg>")
SOCIAL_NAV = extract_between(TPL_TEXT, '<nav class="sf-socials"', "</nav>")
MAIL_LINK = extract_between(TPL_TEXT, '<a href="mailto:angelo.arifi@arifilabs.com">', "</a>")


def build_overview_html(catalog: dict, scorecard: dict, releases: dict) -> str:
    ver = catalog["current_release"]
    ver_slug = ver.lstrip("v").replace(".", "")
    eng_total = scorecard["engines_total"]
    dsp_total = scorecard["dsp_stages_total"]
    s = catalog["summary"]
    wf0_img = catalog["workflows"][0]["visual"]
    wf0_alt = catalog["workflows"][0]["name"]
    aud0_img = catalog["audio_categories"][0]["clips"][0]["art"]
    aud0_alt = catalog["audio_categories"][0]["clips"][0]["title"]
    overview_cat = {
        "current_release": catalog["current_release"],
        "links": catalog["links"],
        "downloads": catalog["downloads"],
        "summary": catalog["summary"],
        "hero_demo": catalog["hero_demo"],
        "workflows": catalog["workflows"],
        "audio_categories": catalog["audio_categories"],
        "presets": catalog["presets"],
    }
    payload = {
        "catalog": overview_cat,
        "scorecard": {
            "release": scorecard["release"],
            "ctest_total": scorecard["agnosticism_and_tests"]["ctest_total"],
            "engines_verified_count": scorecard["engines_verified_count"],
            "engines_total": scorecard["engines_total"],
            "dsp_stages_total": scorecard["dsp_stages_total"],
        },
        "release_count": len(releases["releases"]),
    }
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    ld_json = json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "SoftwareApplication",
            "name": "llama-voice.cpp",
            "applicationCategory": "DeveloperApplication",
            "operatingSystem": "Linux, Windows, macOS",
            "softwareVersion": ver,
            "license": "https://arifilabs.com/LICENSE-MITNC.txt",
            "url": catalog["links"]["website"],
            "codeRepository": catalog["links"]["github"],
            "description": s["hero_sub"],
        },
        ensure_ascii=False,
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>llama-voice.cpp {ver} | Local C++20 Voice AI Engine by Arifi Labs</title>
<meta name="description" content="{s['hero_sub']}">
<link rel="canonical" href="{catalog['links']['website']}">
<link rel="alternate" type="text/plain" title="LLMs.txt" href="/llms.txt">
<meta name="theme-color" content="#0a0b0f">
<meta name="color-scheme" content="dark">
<meta property="og:site_name" content="Arifi Labs">
<meta property="og:type" content="website">
<meta property="og:title" content="llama-voice.cpp {ver} | Local C++20 Voice AI Engine">
<meta property="og:description" content="{s['hero_sub']}">
<meta property="og:url" content="{catalog['links']['website']}">
<meta property="og:image" content="https://arifilabs.com/assets/og-llamavoice.jpg?v={ver_slug}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:site" content="@ArifiLabs">
<script type="application/ld+json">{ld_json}</script>
<style>
@font-face {{
  font-family: "Arifi Sans";
  src: url("../assets/ArifiSans.woff2") format("woff2");
  font-weight: 300 800;
  font-style: normal;
  font-display: swap;
}}
@font-face {{
  font-family: "Geist Mono";
  src: url("../assets/GeistMono.woff2") format("woff2");
  font-weight: 400 700;
  font-style: normal;
  font-display: swap;
}}

:root {{
  color-scheme: dark;
  --bg: #0a0b0f;
  --surface: #11131a;
  --surface-2: #161923;
  --surface-3: #0d0f15;
  --line: #202534;
  --line-strong: #2e354a;
  --ink: #f4f6fa;
  --text: #ced6e4;
  --muted: #a1abc0;
  --dim: #909cb4;
  --accent: #f07d22;
  --accent-hi: #ff9442;
  --accent-soft: rgba(240, 125, 34, 0.13);
  --accent-border: rgba(240, 125, 34, 0.45);
  --ok: #3cc67a;
  --ok-soft: rgba(60, 198, 122, 0.12);
  --ease-out: cubic-bezier(0.16, 1, 0.3, 1);
  --sans: "Arifi Sans", system-ui, -apple-system, sans-serif;
  --mono: "Geist Mono", ui-monospace, monospace;
}}

*, *::before, *::after {{ box-sizing: border-box; }}
html {{
  scroll-behavior: smooth;
  background: var(--bg);
  overflow-x: clip;
}}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font: 400 15.5px/1.6 var(--sans);
  -webkit-font-smoothing: antialiased;
  overflow-x: clip;
  max-width: 100%;
}}
::selection {{ background: rgba(240, 125, 34, 0.28); color: #ffffff; }}
a {{ color: inherit; text-decoration: none; }}
button {{ font: inherit; color: inherit; background: none; border: 0; cursor: pointer; }}
img {{ max-width: 100%; display: block; }}
:focus-visible {{
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}}

.wrap {{
  max-width: 1140px;
  width: 100%;
  margin: 0 auto;
  padding: 0 24px;
}}
.mono {{ font-family: var(--mono); font-variant-numeric: tabular-nums; }}
.num {{ font-variant-numeric: tabular-nums; }}

/* === TOP CHROME === */
.topnav {{
  position: sticky;
  top: 0;
  z-index: 60;
  background: rgba(10, 11, 15, 0.9);
  backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--line);
}}
.topnav-in {{
  max-width: 1140px;
  margin: 0 auto;
  padding: 0 24px;
  height: 58px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}}
.lockup {{ height: 22px; width: auto; display: block; }}
.nav-links {{
  display: flex;
  align-items: center;
  gap: 24px;
  font-size: 14px;
  font-weight: 500;
  color: var(--muted);
}}
.nav-links a:hover {{ color: var(--ink); }}
.nav-links a.active {{ color: var(--accent); font-weight: 700; }}

.subnav {{
  position: sticky;
  top: 58px;
  z-index: 50;
  background: rgba(13, 15, 21, 0.92);
  backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--line);
  padding: 6px 0;
}}
.subnav-in {{
  max-width: 1140px;
  margin: 0 auto;
  padding: 0 24px;
  min-height: 40px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}}
.room-links {{
  display: flex;
  align-items: center;
  gap: 6px;
  overflow-x: auto;
  scrollbar-width: none;
  -webkit-overflow-scrolling: touch;
  min-width: 0;
}}
.room-links::-webkit-scrollbar {{ display: none; }}
.room-link {{
  padding: 7px 14px;
  border-radius: 8px;
  border: 1px solid transparent;
  font-size: 13.5px;
  font-weight: 600;
  color: var(--muted);
  white-space: nowrap;
  transition: color 160ms ease, background-color 160ms ease, border-color 160ms ease;
}}
.room-link:hover {{ color: var(--ink); background: rgba(255, 255, 255, 0.04); }}
.room-link.active {{
  color: var(--ink);
  background: var(--accent-soft);
  border: 1px solid var(--accent-border);
}}
.rm-short {{ display: none; }}
.subnav-meta {{
  display: flex;
  align-items: center;
  gap: 10px;
  flex-shrink: 0;
}}
.rel-badge {{
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 10px;
  border-radius: 999px;
  background: var(--surface);
  border: 1px solid var(--line-strong);
  font: 600 12px/1 var(--mono);
  color: var(--ink);
  white-space: nowrap;
  transition: border-color 150ms ease;
}}
.rel-badge:hover {{ border-color: var(--accent); }}
.rel-dot {{
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--ok);
  flex-shrink: 0;
}}

/* === SECTIONS & TYPOGRAPHY === */
section.band {{
  padding: 72px 0;
  border-top: 1px solid #161a25;
  scroll-margin-top: 116px;
}}
section.band.hero-band {{
  border-top: 0;
  padding: 36px 0 44px;
}}
h1 {{
  margin: 14px 0 16px;
  font-size: clamp(36px, 5vw, 56px);
  line-height: 1.05;
  font-weight: 800;
  letter-spacing: -0.035em;
  color: var(--ink);
  text-wrap: balance;
}}
h2 {{
  margin: 0 0 10px;
  font-size: clamp(26px, 3.2vw, 36px);
  line-height: 1.12;
  font-weight: 800;
  letter-spacing: -0.028em;
  color: var(--ink);
  text-wrap: balance;
}}
.lead {{
  margin: 0 0 26px;
  font-size: 17px;
  line-height: 1.55;
  color: var(--text);
  max-width: 54ch;
}}
.sec-sub {{
  margin: 0 0 28px;
  font-size: 15.5px;
  color: var(--muted);
  max-width: 64ch;
}}

/* === 1. HERO === */
.hero-grid {{
  display: grid;
  grid-template-columns: minmax(0, 1.25fr) minmax(0, 0.75fr);
  gap: 36px;
  align-items: center;
}}
.hero-meta-row {{
  display: inline-flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}}
.hero-ver {{
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 11px;
  border-radius: 999px;
  background: var(--ok-soft);
  border: 1px solid rgba(60, 198, 122, 0.35);
  color: #8ce5b4;
  font: 700 12px/1 var(--mono);
}}
.hero-spec {{
  font-size: 13px;
  font-weight: 600;
  color: var(--muted);
}}
.hero-actions {{
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 26px;
}}
.btn {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  padding: 12px 20px;
  border-radius: 10px;
  font-size: 14.5px;
  font-weight: 700;
  transition: transform 160ms var(--ease-out), background-color 160ms ease, border-color 160ms ease;
}}
.btn:hover {{ transform: translateY(-1px); }}
.btn-primary {{
  background: var(--accent);
  color: #0a0b0f;
}}
.btn-primary:hover {{ background: var(--accent-hi); }}
.btn-secondary {{
  background: var(--surface);
  color: var(--ink);
  border: 1px solid var(--line-strong);
}}
.btn-secondary:hover {{ border-color: var(--accent); }}
.btn svg {{ width: 16px; height: 16px; flex-shrink: 0; }}

/* Instant Hero Voice Preview */
.hero-player {{
  background: var(--surface);
  border: 1px solid var(--line-strong);
  border-radius: 14px;
  padding: 14px 16px;
  display: flex;
  align-items: center;
  gap: 14px;
  max-width: 590px;
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.32);
}}
.orb-btn {{
  width: 44px;
  height: 44px;
  border-radius: 50%;
  background: var(--accent);
  color: #0a0b0f;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  transition: transform 150ms var(--ease-out), background-color 150ms ease;
}}
.orb-btn:hover {{ transform: scale(1.04); background: var(--accent-hi); }}
.orb-btn svg {{ width: 18px; height: 18px; fill: currentColor; }}
.hp-mid {{ flex: 1; min-width: 0; }}
.hp-top {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 8px;
}}
.hp-title {{
  font-size: 13.5px;
  font-weight: 700;
  color: var(--ink);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.hp-time {{
  font: 600 12px/1 var(--mono);
  color: var(--muted);
  flex-shrink: 0;
}}
.wf-strip {{
  display: flex;
  align-items: flex-end;
  gap: 3px;
  height: 28px;
  cursor: pointer;
}}
.wf-b {{
  flex: 1;
  min-height: 4px;
  border-radius: 99px;
  background: #2c3448;
  transition: height 70ms linear, background-color 140ms ease;
}}
.wf-b.lit {{ background: var(--accent); }}
.hp-switch {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 8px 12px;
  border-radius: 9px;
  background: var(--surface-2);
  border: 1px solid var(--line-strong);
  font-size: 12px;
  font-weight: 700;
  color: var(--ink);
  white-space: nowrap;
  flex-shrink: 0;
  transition: border-color 150ms ease, background-color 150ms ease, color 150ms ease, transform 150ms var(--ease-out);
}}
.hp-switch svg {{ width: 13px; height: 13px; color: var(--accent); flex-shrink: 0; }}
.hp-switch:hover {{ border-color: var(--accent); background: var(--accent-soft); transform: translateY(-1px); }}
.hp-switch.on {{ border-color: var(--accent-border); background: var(--accent-soft); color: var(--ink); }}

.hero-visual {{
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  position: relative;
}}
.hero-visual img.mascot {{
  height: auto;
  max-height: 455px;
  width: auto;
  max-width: 100%;
  filter: drop-shadow(0 22px 34px rgba(0, 0, 0, 0.55));
}}
.hero-foot-strip {{
  margin-top: 32px;
  padding-top: 22px;
  border-top: 1px solid var(--line);
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 16px 20px;
}}
.hf-item {{
  display: flex;
  flex-direction: column;
  gap: 4px;
}}
@media (max-width: 860px) {{
  .hero-foot-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
.hf-val {{
  font: 700 16px/1 var(--mono);
  color: var(--ink);
}}
.hf-val.hi {{ color: var(--accent); }}
.hf-lbl {{
  font-size: 13.5px;
  color: var(--muted);
}}

/* === 2. SIX EVERYDAY WORKFLOWS (FRAMED SEGMENTED ICON TOOLBAR) === */
.wf-tabs {{
  display: flex;
  flex-wrap: wrap;
  align-items: stretch;
  gap: 6px;
  padding: 6px;
  border-radius: 14px;
  background: var(--surface-3);
  border: 1px solid var(--line-strong);
  margin-bottom: 30px;
}}
.wf-tab {{
  flex: 1 1 auto;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  padding: 10px 13px;
  border-radius: 9px;
  font-size: 13.5px;
  font-weight: 700;
  color: var(--text);
  background: var(--surface);
  border: 1px solid var(--line);
  white-space: nowrap;
  transition: background-color 120ms ease, border-color 120ms ease, transform 120ms var(--ease-out);
}}
.wf-tab svg {{ width: 15px; height: 15px; flex-shrink: 0; opacity: 0.85; }}
.wf-tab:hover {{
  color: var(--ink);
  background: var(--surface-2);
  border-color: var(--line-strong);
  transform: translateY(-1px);
}}
.wf-tab.active {{
  color: #0a0b0f;
  background: var(--accent);
  border-color: var(--accent);
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
}}
.wf-tab.active svg {{ opacity: 1; }}

.wf-stage {{
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr);
  gap: 40px;
  align-items: start;
}}
.wf-detail {{
  display: flex;
  flex-direction: column;
  gap: 18px;
  min-width: 0;
}}
.wf-detail h3 {{
  margin: 0 0 8px;
  font-size: 26px;
  font-weight: 800;
  letter-spacing: -0.025em;
  color: var(--ink);
  line-height: 1.15;
}}
.wf-detail p.wf-desc {{
  margin: 0;
  font-size: 15px;
  line-height: 1.55;
  color: var(--text);
}}
.signal-flow {{
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  font: 600 12.5px/1.4 var(--mono);
  color: var(--muted);
}}
.sf-step {{ color: var(--text); }}
.sf-step.end {{ color: var(--ok); }}
.sf-sep {{ color: var(--dim); }}

.cmd-card {{
  background: var(--surface);
  border: 1px solid var(--line-strong);
  border-radius: 12px;
  padding: 14px 16px;
}}
.cmd-top {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 10px;
  font-size: 12px;
  font-weight: 600;
  color: var(--muted);
}}
.copy-btn {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 5px 10px;
  border-radius: 7px;
  font-size: 12px;
  font-weight: 700;
  color: var(--text);
  background: var(--surface-2);
  border: 1px solid var(--line-strong);
  transition: color 140ms ease, background-color 140ms ease, border-color 140ms ease;
}}
.copy-btn svg {{ width: 13px; height: 13px; flex-shrink: 0; }}
.copy-btn:hover {{ color: var(--ink); border-color: var(--accent); background: var(--accent-soft); }}
.copy-btn.copied {{ color: #7ce8ad; border-color: rgba(60, 198, 122, 0.48); background: var(--ok-soft); }}
.cmd-lines {{
  margin: 0;
  font: 500 12.5px/1.7 var(--mono);
  color: #e4eaf5;
  white-space: pre;
  overflow-x: auto;
  scrollbar-width: thin;
}}
.cmd-lines .prmt {{ color: var(--accent); user-select: none; }}
.then-line {{
  margin: 0;
  font-size: 14px;
  line-height: 1.55;
  color: var(--muted);
}}
.then-line strong {{ color: var(--ink); }}

.wf-media {{
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-width: 0;
}}
.wf-frame {{
  border-radius: 14px;
  overflow: hidden;
  border: 1px solid var(--line-strong);
  background: #090b10;
  position: relative;
  aspect-ratio: 16 / 9;
}}
.wf-frame img {{
  width: 100%;
  height: 100%;
  object-fit: cover;
  object-position: left top;
  display: block;
}}
.wf-deck {{
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 11px 14px;
  border-radius: 12px;
  background: var(--surface);
  border: 1px solid var(--line-strong);
}}
.wf-deck-mid {{
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 7px;
}}
.wf-deck-top {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px 10px;
  flex-wrap: wrap;
}}
.wf-ab-pills {{
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}}
.wf-deck-meta {{
  display: inline-flex;
  align-items: center;
  gap: 10px;
  flex-shrink: 0;
  margin-left: auto;
}}
.wf-ab-p {{
  padding: 5px 9px;
  border-radius: 7px;
  background: var(--surface-2);
  border: 1px solid var(--line-strong);
  font-size: 12px;
  font-weight: 700;
  color: var(--muted);
  white-space: nowrap;
  transition: all 140ms ease;
}}
.wf-ab-p:hover {{ color: var(--ink); border-color: var(--accent); }}
.wf-ab-p.active {{ background: var(--accent); border-color: var(--accent); color: #0a0b0f; }}
.wf-single-lbl {{
  font-size: 13px;
  font-weight: 700;
  color: var(--ink);
}}
.wf-time {{
  font: 600 11.5px/1 var(--mono);
  color: var(--muted);
  flex-shrink: 0;
}}
.wf-prog-track {{
  height: 18px;
  display: flex;
  align-items: center;
  cursor: pointer;
  position: relative;
  touch-action: none;
}}
.wf-prog-track::before {{
  content: "";
  position: absolute;
  left: 0;
  right: 0;
  height: 6px;
  border-radius: 999px;
  background: #1d2232;
}}
.wf-prog-fill {{
  position: relative;
  height: 6px;
  width: 0%;
  border-radius: 999px;
  background: var(--accent);
  transition: width 50ms linear;
  pointer-events: none;
}}
.wf-prog-fill::after {{
  content: "";
  position: absolute;
  right: -5px;
  top: 50%;
  width: 11px;
  height: 11px;
  border-radius: 50%;
  background: var(--ink);
  border: 2px solid var(--accent);
  transform: translateY(-50%);
  opacity: 0.9;
}}
.wf-play-dot {{
  width: 40px;
  height: 40px;
  border-radius: 50%;
  background: var(--accent);
  color: #0a0b0f;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  transition: transform 140ms var(--ease-out), background-color 140ms ease;
}}
.wf-play-dot:hover {{ transform: scale(1.04); background: var(--accent-hi); }}
.wf-play-dot svg {{ width: 16px; height: 16px; fill: currentColor; }}

.wf-proof {{
  background: var(--surface-3);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 13px 15px;
  display: flex;
  flex-direction: column;
  gap: 9px;
}}
.wf-proof-hdr {{
  font: 600 11.5px/1.35 var(--mono);
  color: var(--muted);
}}
.wf-badge {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  align-self: flex-start;
  padding: 3px 8px;
  border-radius: 6px;
  font: 700 11px/1.2 var(--mono);
  letter-spacing: 0.02em;
}}
.wf-badge.warn {{ background: rgba(255, 110, 90, 0.14); color: #ff9c8e; border: 1px solid rgba(255, 110, 90, 0.35); }}
.wf-badge.ok {{ background: var(--ok-soft); color: #7ce8ad; border: 1px solid rgba(60, 198, 122, 0.35); }}
.wf-badge.neutral {{ background: rgba(255, 255, 255, 0.06); color: var(--text); border: 1px solid var(--line-strong); }}
.wf-hint {{
  margin: 0;
  font-size: 13px;
  line-height: 1.45;
  color: var(--muted);
}}
.wf-quote-box {{
  font-size: 13.5px;
  line-height: 1.5;
  color: var(--ink);
  padding-top: 6px;
  border-top: 1px solid var(--line);
}}
.wf-quote-box small {{
  display: block;
  font: 600 11px/1.3 var(--mono);
  color: var(--dim);
  margin-bottom: 3px;
  text-transform: uppercase;
}}
.tr-list {{
  display: flex;
  flex-direction: column;
  gap: 6px;
}}
.tr-row {{
  width: 100%;
  text-align: left;
  display: grid;
  grid-template-columns: 38px auto minmax(0, 1fr);
  gap: 8px;
  align-items: baseline;
  padding: 7px 9px;
  border-radius: 8px;
  border: 1px solid transparent;
  background: rgba(255, 255, 255, 0.02);
  transition: background-color 140ms ease, border-color 140ms ease;
}}
.tr-row:hover {{ background: rgba(255, 255, 255, 0.05); }}
.tr-row.active {{
  background: var(--accent-soft);
  border-color: var(--accent-border);
}}
.tr-ts {{
  font: 600 11.5px/1.3 var(--mono);
  color: var(--dim);
}}
.tr-spk {{
  font: 700 11.5px/1.2 var(--mono);
  padding: 2px 6px;
  border-radius: 5px;
  white-space: nowrap;
}}
.tr-spk.s1 {{ background: rgba(240, 125, 34, 0.18); color: #ffab66; }}
.tr-spk.s2 {{ background: rgba(90, 155, 240, 0.18); color: #8ec1ff; }}
.tr-spk.s3 {{ background: rgba(60, 198, 122, 0.18); color: #7ce8ad; }}
.tr-txt {{
  font-size: 13.5px;
  line-height: 1.45;
  color: var(--text);
}}
.tr-row.active .tr-txt {{ color: var(--ink); }}
.tw-wrap {{
  font-size: 14.5px;
  line-height: 1.65;
  color: var(--muted);
}}
.tw {{
  display: inline;
  cursor: pointer;
  border-radius: 4px;
  padding: 1px 2px;
  transition: color 90ms ease, background-color 90ms ease;
}}
.tw:hover {{ color: var(--ink); }}
.tw.done {{ color: var(--ink); }}
.tw.now {{ background: var(--accent); color: #0a0b0f; font-weight: 700; }}
.text-link {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 14px;
  font-weight: 700;
  color: var(--accent);
}}
.text-link:hover {{ color: var(--accent-hi); }}

/* === 3. AUDIO SHOWCASE + LIVE BEFORE/AFTER === */
.audio-shell {{
  display: grid;
  grid-template-columns: 248px minmax(0, 1fr);
  gap: 20px;
  align-items: start;
}}
.cat-rail {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 10px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}}
.cat-btn {{
  width: 100%;
  text-align: left;
  padding: 11px 12px;
  border-radius: 10px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 13.5px;
  font-weight: 600;
  color: var(--text);
  background: rgba(255, 255, 255, 0.02);
  border: 1px solid var(--line);
  transition: all 150ms ease;
}}
.cat-btn:hover {{ color: var(--ink); background: var(--surface-2); border-color: var(--line-strong); }}
.cat-btn.active {{
  color: var(--ink);
  background: var(--accent-soft);
  border-color: var(--accent);
}}
.cat-btn small {{
  font: 600 11.5px/1 var(--mono);
  color: var(--dim);
  flex-shrink: 0;
}}
.cat-btn.active small {{ color: var(--accent); }}

.aud-main {{
  display: flex;
  flex-direction: column;
  gap: 14px;
  min-width: 0;
}}
.aud-stage {{
  background: var(--surface);
  border: 1px solid var(--line-strong);
  border-radius: 16px;
  overflow: hidden;
  display: grid;
  grid-template-columns: minmax(0, 300px) minmax(0, 1fr);
  min-height: 318px;
}}
.aud-art {{
  position: relative;
  background: #090b10;
  min-height: 220px;
}}
.aud-art img {{
  width: 100%;
  height: 100%;
  object-fit: cover;
}}
.aud-body {{
  padding: 20px 22px;
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-width: 0;
}}
.aud-body h3 {{
  margin: 0;
  font-size: 20px;
  font-weight: 800;
  color: var(--ink);
  line-height: 1.25;
}}
.aud-hook {{
  margin: 0;
  font-size: 14px;
  color: var(--muted);
  line-height: 1.5;
}}
.sync-bar {{
  display: flex;
  flex-direction: column;
  gap: 7px;
}}
.sync-head {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}}
.sync-lbl {{
  font: 700 11px/1 var(--mono);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--dim);
}}
.sync-pills {{
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}}
.sync-pill {{
  padding: 5px 10px;
  border-radius: 8px;
  background: var(--surface-2);
  border: 1px solid var(--line-strong);
  font-size: 12px;
  font-weight: 700;
  white-space: nowrap;
  color: var(--text);
  transition: all 140ms ease;
}}
.sync-pill:hover {{ color: var(--ink); border-color: var(--accent); }}
.sync-pill.active {{
  background: var(--accent);
  border-color: var(--accent);
  color: #0a0b0f;
}}
.sync-hint {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font: 600 11.5px/1 var(--mono);
  color: #7ce8ad;
}}

.deck {{
  margin-top: auto;
  background: var(--surface-3);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 12px 14px;
  display: flex;
  align-items: center;
  gap: 14px;
}}
.deck-mid {{ flex: 1; min-width: 0; }}
.deck-top {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 8px;
  font-size: 12.5px;
  color: var(--text);
}}
.deck-top strong {{
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}}
.deck-top .mono {{
  white-space: nowrap;
  flex-shrink: 0;
  color: var(--muted);
  font-size: 12px;
}}
.deck-quote {{
  margin-top: 7px;
  font-size: 12.5px;
  font-style: italic;
  color: var(--muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}

.clip-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 10px;
}}
.clip-grid.visual-grid {{
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
}}
.clip-grid.compact-2 {{
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}}
.clip-grid.compact-3 {{
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
}}
.clip-card {{
  text-align: left;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  transition: border-color 150ms ease, transform 150ms var(--ease-out);
}}
.clip-card:hover {{ border-color: var(--line-strong); transform: translateY(-1px); }}
.clip-card.active {{ border-color: var(--accent); background: #161310; }}
.cc-thumb {{
  aspect-ratio: 16 / 9;
  position: relative;
  overflow: hidden;
  background: #090b10;
}}
.cc-thumb img {{ width: 100%; height: 100%; object-fit: cover; }}
.cc-dur {{
  position: absolute;
  right: 7px;
  bottom: 7px;
  padding: 3px 6px;
  border-radius: 5px;
  background: rgba(10, 11, 15, 0.86);
  font: 700 11px/1 var(--mono);
  color: var(--ink);
}}
.cc-txt {{
  padding: 10px 11px;
}}
.cc-txt strong {{
  display: block;
  font-size: 13px;
  font-weight: 700;
  color: var(--ink);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.cc-txt span {{
  display: block;
  font-size: 12px;
  color: var(--muted);
  margin-top: 2px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}

/* === 4. BUILT ON LLAMA.CPP (CLEAN 3-COL EDITORIAL) === */
.eng-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 18px;
}}
.eng-card {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 22px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}}
.eng-head {{
  display: flex;
  align-items: flex-start;
  gap: 10px;
}}
.eng-head svg {{
  width: 19px;
  height: 19px;
  color: var(--accent);
  flex-shrink: 0;
  margin-top: 2px;
}}
.eng-card h3 {{
  margin: 0;
  font-size: 18px;
  font-weight: 800;
  line-height: 1.25;
  color: var(--ink);
}}
.eng-card p {{
  margin: 0;
  font-size: 14px;
  line-height: 1.55;
  color: var(--muted);
}}
.eng-links {{
  margin-top: auto;
  padding-top: 8px;
  display: flex;
  align-items: center;
  gap: 16px;
  flex-wrap: wrap;
}}

/* === 5. DIRECT DOWNLOAD & CLEAN PRESETS === */
.dl-grid {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 24px;
}}
.dl-card {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 14px 15px;
  border-radius: 13px;
  background: var(--surface);
  border: 1px solid var(--line-strong);
  transition: border-color 150ms ease, transform 150ms var(--ease-out);
  min-width: 0;
}}
.dl-card:hover {{ border-color: var(--accent); transform: translateY(-1px); }}
.dl-left {{ display: flex; align-items: center; gap: 11px; min-width: 0; }}
.dl-os {{
  width: 34px;
  height: 34px;
  border-radius: 9px;
  background: var(--surface-2);
  border: 1px solid var(--line);
  color: var(--ink);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}}
.dl-os svg {{ display: block; width: 20px; height: 20px; }}
.dl-txt {{ min-width: 0; }}
.dl-txt strong {{ display: block; font-size: 13.5px; font-weight: 700; color: var(--ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.dl-txt span {{ display: block; font-size: 11.5px; color: var(--muted); margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.dl-ic {{
  width: 30px;
  height: 30px;
  border-radius: 8px;
  background: var(--accent-soft);
  border: 1px solid var(--accent-border);
  color: var(--accent);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}}
.dl-ic svg {{ display: block; width: 15px; height: 15px; }}

.preset-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 16px;
  margin-bottom: 18px;
}}
.p-card {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 14px;
  min-width: 0;
}}
.p-card.feat {{ border-color: var(--accent-border); background: linear-gradient(180deg, rgba(240,125,34,0.06), var(--surface) 44%); }}
.p-head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
.p-head h3 {{ margin: 0; font-size: 19px; font-weight: 800; color: var(--ink); display: flex; align-items: baseline; gap: 8px; min-width: 0; }}
.p-role {{ font-size: 12.5px; font-weight: 600; color: var(--accent); }}
.p-disk {{ font: 700 12px/1 var(--mono); color: var(--muted); white-space: nowrap; }}
.p-sub {{ margin: 0; font-size: 13.5px; line-height: 1.5; color: var(--muted); }}
.p-specs {{
  display: flex;
  flex-direction: column;
  gap: 7px;
  padding: 11px 12px;
  border-radius: 10px;
  background: var(--surface-3);
  border: 1px solid var(--line);
  font-size: 12.5px;
  min-width: 0;
}}
.p-spec-row {{ display: flex; align-items: baseline; justify-content: space-between; gap: 10px; flex-wrap: wrap; }}
.p-spec-row span {{ color: var(--dim); }}
.p-spec-row b {{ color: var(--ink); font-family: var(--mono); font-size: 12px; text-align: right; }}
.p-cmd {{
  margin-top: auto;
  background: #090b10;
  border: 1px solid var(--line-strong);
  border-radius: 10px;
  padding: 11px 12px;
  min-width: 0;
}}
.p-cmd-top {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 11.5px;
  color: var(--dim);
  margin-bottom: 6px;
}}
.p-cmd pre {{
  margin: 0;
  font: 500 11.5px/1.65 var(--mono);
  color: #e4eaf5;
  white-space: pre;
  overflow-x: auto;
  scrollbar-width: thin;
}}

.honest-note {{
  background: rgba(240, 125, 34, 0.06);
  border: 1px solid rgba(240, 125, 34, 0.34);
  border-radius: 12px;
  padding: 15px 18px;
  font-size: 13.5px;
  line-height: 1.55;
  color: var(--text);
}}
.honest-note strong {{ color: var(--ink); }}
.dl-foot {{
  margin-top: 14px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
  font-size: 13.5px;
  color: var(--muted);
}}
.dl-foot code {{ font: 600 12px/1 var(--mono); color: var(--text); background: var(--surface); padding: 2px 6px; border-radius: 5px; border: 1px solid var(--line); }}

/* === FOOTER === */
.site-footer {{
  border-top: 1px solid var(--line);
  padding: 32px 24px 40px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 16px;
  color: var(--muted);
  font-size: 13px;
  text-align: center;
}}
.sf-note {{
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8px 18px;
}}
.sf-note a {{ color: var(--ink); }}
.sf-note a:hover {{ color: var(--accent); }}
.sf-socials {{
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8px;
}}
.sf-pill {{
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 8px 14px;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.14);
  background: rgba(255, 255, 255, 0.05);
  color: var(--ink);
  font-size: 13px;
  font-weight: 500;
  transition: border-color 150ms ease, color 150ms ease;
}}
.sf-pill:hover {{ border-color: var(--accent); color: var(--accent); }}
.sf-meta {{
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8px 18px;
}}
.sf-meta a {{ display: inline-flex; align-items: center; gap: 6px; }}
.sf-meta a:hover {{ color: var(--accent); }}

/* === RESPONSIVE (ZERO HORIZONTAL OR CARD OVERFLOW AT ANY WIDTH) === */
@media (max-width: 1040px) {{
  .dl-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .eng-grid, .preset-grid {{ grid-template-columns: 1fr; }}
}}
@media (max-width: 780px) {{
  .hero-grid {{ grid-template-columns: 1fr; gap: 24px; }}
  .hero-visual {{ order: 1; }}
  .hero-visual img.mascot {{ max-height: 250px; }}
  .wf-stage {{ grid-template-columns: 1fr; gap: 24px; }}
  .audio-shell {{ grid-template-columns: 1fr; }}
  .cat-rail {{
    flex-direction: row;
    overflow-x: auto;
    scrollbar-width: none;
    padding: 8px;
  }}
  .cat-rail::-webkit-scrollbar {{ display: none; }}
  .cat-btn {{ width: auto; white-space: nowrap; flex-shrink: 0; }}
  .aud-stage {{ grid-template-columns: 1fr; min-height: 0; }}
  .aud-art {{ min-height: 0; aspect-ratio: 16 / 9; }}
}}

@media (max-width: 680px) {{
  .rm-full {{ display: none; }}
  .rm-short {{ display: inline; }}
  .wrap, .topnav-in, .subnav-in {{ padding: 0 14px; }}
  .topnav-in {{ gap: 8px; height: 52px; }}
  .subnav {{ top: 52px; padding: 5px 0; }}
  .subnav-in {{ min-height: 36px; }}
  .lockup {{ height: 16px; flex-shrink: 0; }}
  section.band {{ padding: 44px 0; scroll-margin-top: 102px; }}
  section.band.hero-band {{ padding: 22px 0 36px; }}
  .nav-links {{ gap: 9px; font-size: 11.5px; flex-shrink: 0; }}
  .nav-links a {{ white-space: nowrap; }}
  .room-links {{ gap: 3px; width: 100%; justify-content: space-between; }}
  .room-link {{ padding: 5px 7px; font-size: 11.5px; }}
  .subnav-meta {{ display: none; }}
  .hero-player {{ flex-wrap: wrap; }}
  .hp-title {{ white-space: normal; line-height: 1.25; }}
  .hp-switch {{ width: 100%; text-align: center; }}
  .wf-tabs {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }}
  .wf-tab {{ padding: 9px 8px; font-size: 12.5px; }}
  .aud-body {{ padding: 16px; }}
  .clip-grid, .clip-grid.visual-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .clip-grid.compact-2, .clip-grid.compact-3 {{ grid-template-columns: 1fr; }}
  .dl-grid {{ grid-template-columns: 1fr; }}
}}

.clip-card.compact {{
  padding: 11px 13px;
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 10px;
  border-color: var(--line-strong);
}}
.clip-card.compact .cc-play {{
  width: 28px;
  height: 28px;
  border-radius: 50%;
  background: var(--surface-2);
  border: 1px solid var(--line-strong);
  color: var(--text);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  transition: background-color 140ms ease, color 140ms ease, border-color 140ms ease;
}}
.clip-card.compact .cc-play svg {{ width: 11px; height: 11px; fill: currentColor; }}
.clip-card.compact.active .cc-play {{
  background: var(--accent);
  border-color: var(--accent);
  color: #0a0b0f;
}}
.clip-card.compact .cc-txt {{ padding: 0; flex: 1; min-width: 0; }}
.clip-card.compact .cc-txt strong,
.clip-card.compact .cc-txt span {{
  white-space: normal;
  overflow: visible;
  text-overflow: clip;
  line-height: 1.3;
}}
.clip-card.compact .cc-dur-inline {{
  font: 600 11.5px/1 var(--mono);
  color: var(--muted);
  flex-shrink: 0;
  margin-left: auto;
}}
.btt-btn {{
  position: fixed;
  right: 22px;
  bottom: 24px;
  z-index: 90;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 9px 14px;
  border-radius: 999px;
  background: rgba(17, 19, 26, 0.92);
  border: 1px solid var(--line-strong);
  color: var(--ink);
  font: 700 12.5px/1 var(--sans);
  box-shadow: 0 10px 26px rgba(0, 0, 0, 0.45);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  opacity: 0;
  pointer-events: none;
  transform: translateY(10px);
  transition: opacity 180ms ease, transform 180ms ease, border-color 140ms ease, color 140ms ease;
}}
.btt-btn.show {{ opacity: 1; pointer-events: auto; transform: translateY(0); }}
.btt-btn:hover {{ border-color: var(--accent); color: var(--accent); }}
.btt-btn svg {{ width: 14px; height: 14px; flex-shrink: 0; }}
@media (max-width: 680px) {{ .btt-btn {{ right: 14px; bottom: 16px; padding: 8px 12px; }} }}

@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }}
}}
</style>
</head>
<body>

<header class="topnav">
  <div class="topnav-in">
    <a href="../">{LOCKUP_SVG}</a>
    <nav class="nav-links" aria-label="Arifi Labs sites">
      <a href="../">Home</a>
      <a href="../llama-cpp/">llama.cpp</a>
      <a class="active" href="./">llama-voice.cpp</a>
      <a href="../news/">News</a>
    </nav>
  </div>
</header>

<div class="subnav">
  <div class="subnav-in">
    <nav class="room-links" aria-label="llama-voice.cpp sections">
      <a class="room-link active" href="index.html">Overview</a>
      <a class="room-link" href="get-started.html">Get Started</a>
      <a class="room-link" href="benchmarks.html"><span class="rm-full">Models &amp; Benchmarks</span><span class="rm-short">Benchmarks</span></a>
      <a class="room-link" href="releases.html">Releases</a>
    </nav>
    <div class="subnav-meta">
      <a class="rel-badge" href="{catalog['links']['github']}/releases/tag/{ver}" target="_blank" rel="noopener">
        <span class="rel-dot"></span><span id="nav-ver">Download {ver}</span>
      </a>
    </div>
  </div>
</div>

<main>
  <!-- HERO -->
  <section class="band hero-band">
    <div class="wrap">
      <div class="hero-grid">
        <div>
          <div class="hero-meta-row">
            <span class="hero-spec"><a href="{catalog['links']['github']}/blob/main/LICENSE" target="_blank" rel="noopener" style="text-decoration:underline;text-underline-offset:3px" title="MITNC-1.0 License: standard MIT for everyone except Anthropic; corporate teams can contact Arifi Labs.">MITNC-1.0 License</a> &middot; Linux, Windows, macOS &middot; Free &amp; offline</span>
          </div>
          <h1 id="hero-h1">{s['hero_headline']}</h1>
          <p class="lead" id="hero-sub">{s['hero_sub']}</p>

          <div class="hero-actions">
            <a class="btn btn-primary" href="#download">
              <span>Download {ver}</span>
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>
            </a>
            <a class="btn btn-secondary" href="#listen">
              <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="7 5 19 12 7 19 7 5"/></svg>
              <span>Hear Live Demos</span>
            </a>
          </div>

          <div class="hero-player" id="hero-player">
            <button type="button" class="orb-btn" id="hp-play" aria-label="Play voice demo"></button>
            <div class="hp-mid">
              <div class="hp-top">
                <span class="hp-title" id="hp-title"></span>
                <span class="hp-time" id="hp-time">0:13</span>
              </div>
              <div class="wf-strip" id="hp-wf" aria-label="Audio waveform"></div>
            </div>
            <button type="button" class="hp-switch" id="hp-alt">Clean Noisy Mic</button>
          </div>
        </div>

        <div class="hero-visual">
          <img class="mascot" src="../assets/mascot-sister-llama.webp?v=ada60db5" alt="llama-voice.cpp Sister Llama mascot" width="350" height="440">
        </div>
      </div>

      <div class="hero-foot-strip" id="hero-strip"></div>
    </div>
  </section>

  <!-- SIX REAL WORKFLOWS -->
  <section class="band" id="workflows">
    <div class="wrap">
      <h2>Six everyday ways to use it.</h2>
      <p class="sec-sub">Pick a task below to hear what it does and grab the launch command.</p>

      <div class="wf-tabs" id="wf-tabs" role="tablist"></div>

      <div class="wf-stage" id="wf-stage">
        <div class="wf-detail">
          <div>
            <h3 id="wf-title"></h3>
            <p class="wf-desc" id="wf-desc"></p>
          </div>
          <div class="signal-flow" id="wf-flow"></div>
          <div class="cmd-card">
            <div class="cmd-top">
              <span>2-command launch</span>
              <button type="button" class="copy-btn" id="wf-copy"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg><span>Copy</span></button>
            </div>
            <pre class="cmd-lines" id="wf-cmds"></pre>
          </div>
          <p class="then-line" id="wf-then"></p>
          <div>
            <a class="text-link" href="get-started.html">
              <span>Full setup guide</span>
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>
            </a>
          </div>
        </div>
        <div class="wf-media">
          <div class="wf-frame" id="wf-frame">
            <img id="wf-img" src="{wf0_img}" alt="{wf0_alt}">
          </div>
          <div class="wf-deck" id="wf-deck">
            <button type="button" class="wf-play-dot" id="wf-sample" aria-label="Play workflow sample"></button>
            <div class="wf-deck-mid">
              <div class="wf-deck-top">
                <div class="wf-ab-pills" id="wf-ab-pills"></div>
                <span class="wf-deck-meta"><span class="sync-hint" id="wf-sync-hint" style="display:none"><span class="rel-dot"></span>Live sync</span><span class="wf-time" id="wf-time">0:00</span></span>
              </div>
              <div class="wf-prog-track" id="wf-prog-track" aria-label="Seek workflow audio">
                <div class="wf-prog-fill" id="wf-prog-fill"></div>
              </div>
            </div>
          </div>
          <div class="wf-proof" id="wf-proof"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- HEAR REAL C++20 OUTPUT -->
  <section class="band" id="listen">
    <div class="wrap">
      <h2>Hear what it actually sounds like.</h2>
      <p class="sec-sub">Languages and regional accents, character acting, studio banter, noisy fan cleanup, and muffled intercom rescue. On Live A/B tracks, click mid-playback to switch at the exact same second.</p>

      <div class="audio-shell">
        <div class="cat-rail" id="aud-cats" role="tablist"></div>
        <div class="aud-main">
          <div class="aud-stage">
            <div class="aud-art"><img id="aud-img" src="{aud0_img}" alt="{aud0_alt}"></div>
            <div class="aud-body">
              <h3 id="aud-title"></h3>
              <p class="aud-hook" id="aud-hook"></p>
              <div class="sync-bar" id="aud-sync"></div>
              <div class="deck">
                <button type="button" class="orb-btn" id="aud-play" aria-label="Play audio sample"></button>
                <div class="deck-mid">
                  <div class="deck-top">
                    <strong id="aud-label"></strong>
                    <span class="mono" id="aud-time">0:00</span>
                  </div>
                  <div class="wf-strip" id="aud-wf"></div>
                  <div class="deck-quote" id="aud-quote"></div>
                </div>
              </div>
            </div>
          </div>
          <div class="clip-grid" id="aud-clips"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- BUILT ON ARIFILABS/LLAMA.CPP (VULKAN + CPU TUNED) -->
  <section class="band" id="engine">
    <div class="wrap">
      <h2>Why it runs fast on everyday hardware.</h2>
      <p class="sec-sub">Sister project to our custom-tuned <a class="text-link" href="../llama-cpp/">ArifiLabs/llama.cpp</a> fork, sharing the same low-level GPU and CPU optimizations without CUDA lock-in.</p>

      <div class="eng-grid">
        <div class="eng-card">
          <div class="eng-head">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>
            <h3>Every llama.cpp speedup boosts voice too</h3>
          </div>
          <p>Both projects share our tuned Vulkan GPU and CPU backends (plus Apple Metal on macOS). When we speed up text models on AMD, NVIDIA, or Intel, speech models get faster automatically.</p>
          <div class="eng-links">
            <a class="text-link" href="../llama-cpp/">See ArifiLabs/llama.cpp &rarr;</a>
          </div>
        </div>
        <div class="eng-card">
          <div class="eng-head">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>
            <h3>Keeps your GPU free for your local LLM</h3>
          </div>
          <p>Always-on mic cleanup, echo cancellation, and wake words stay on CPU. Heavy speech synthesis shifts to CPU automatically whenever your GPU is busy generating LLM tokens.</p>
          <div class="eng-links">
            <a class="text-link" href="get-started.html#hardware">Hardware &amp; Mic Guide &rarr;</a>
          </div>
        </div>
        <div class="eng-card">
          <div class="eng-head">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>
            <h3>Real audio and real numbers</h3>
          </div>
          <p>All {eng_total} models and {dsp_total} audio filters are tested on {ver} with automated audio quality checks, zero busy-GPU streaming stalls, and side-by-side comparisons.</p>
          <div class="eng-links">
            <a class="text-link" href="benchmarks.html">Models &amp; Benchmarks &rarr;</a>
            <a class="text-link" href="releases.html">Release History &rarr;</a>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- DOWNLOAD & HONEST PRESETS -->
  <section class="band" id="download">
    <div class="wrap">
      <h2>Download {ver} and try it in minutes.</h2>
      <p class="sec-sub">Pick your operating system, choose a starter pack for what you want to do, and run.</p>

      <div class="dl-grid" id="dl-grid"></div>
      <div class="preset-grid" id="preset-grid"></div>

      <div class="honest-note">
        <strong>Real memory note:</strong> The numbers above are <strong>only llama-voice.cpp</strong> and vary with whichever models are loaded. Idle sleep (<code>--idle-sleep-s</code>) unloads GPU weights when quiet while the background server still uses ~0.3 to 0.5 GiB of CPU RAM. On a box also running OS + Home Assistant + an 8B to 35B local LLM, <strong>total system memory is typically 12 to 28+ GB</strong>.
      </div>

      <div class="dl-foot">
        <span>Want interruptible two-way voice calls? Use <code>--download duplex-edgein</code> + <code>--profile duplex</code> (1.65 GiB disk, ~2.2 GiB active).</span>
        <a class="text-link" href="get-started.html">All setup guides &amp; Web Console tour &rarr;</a>
      </div>
    </div>
  </section>
</main>

<footer class="site-footer">
  <div class="sf-note">
    <span>Arifi Labs &middot; llama-voice.cpp {ver}</span>
    <a href="{catalog['links']['github']}/blob/main/LICENSE" target="_blank" rel="noopener" style="color:var(--accent)">MITNC-1.0 License</a>
    <span>(MIT for everyone except Anthropic; corporate teams can contact Arifi Labs)</span>
    <a href="get-started.html">Get Started</a>
    <a href="benchmarks.html">Models &amp; Benchmarks</a>
    <a href="releases.html">Releases</a>
    <a href="{catalog['links']['github']}/releases" target="_blank" rel="noopener">GitHub Releases</a>
    <a href="{catalog['links']['hf_collection']}" target="_blank" rel="noopener">HF GGUF Collections</a>
    <a href="llms.txt">AI Guide (llms.txt)</a>
    <a href="capabilities.json">capabilities.json</a>
  </div>
  {SOCIAL_NAV}
  <div class="sf-meta">
    <a href="/privacy/">Privacy</a>
    <a href="/terms/">Terms</a>
    {MAIL_LINK}
  </div>
</footer>

<button type="button" class="btt-btn" id="btt-btn" aria-label="Back to top"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg><span>Top</span></button>
<script>
window.__LV_DATA__ = {payload_json};
(function() {{
  const DATA = window.__LV_DATA__;
  const CAT = DATA.catalog;
  const SC = DATA.scorecard;
  const VER = CAT.current_release;
  const SVG_PLAY = '<svg viewBox="0 0 24 24" aria-hidden="true"><polygon points="7 5 19 12 7 19 7 5"/></svg>';
  const SVG_PAUSE = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>';
  const REST = [24,48,34,72,92,62,40,84,96,52,38,76,88,60,44,94,68,50,82,64,36,74,90,56,42,68,84,48,34,62,78,44];

  const esc = (s) => String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  const SVG_COPY = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  const SVG_CHECK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>';
  const SVG_SWAP = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m16 3 4 4-4 4"/><path d="M20 7H4"/><path d="m8 21-4-4 4-4"/><path d="M4 17h16"/></svg>';
  const WF_ICONS = {{
    "dictation": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>',
    "smart-home": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m3 10 9-7 9 7v11a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1Z"/></svg>',
    "voice-cloning": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12h2"/><path d="M6 8v8"/><path d="M10 4v16"/><path d="M14 7v10"/><path d="M18 9v6"/><path d="M22 12h-2"/></svg>',
    "meeting-notes": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "voice-chat": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "api-mcp": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>'
  }};

  function copyText(txt, btn) {{
    const flash = () => {{
      if (!btn) return;
      const prev = btn.dataset.origHtml || btn.innerHTML;
      btn.dataset.origHtml = prev;
      btn.innerHTML = SVG_CHECK + '<span>Copied</span>';
      btn.classList.add("copied");
      clearTimeout(btn._t);
      btn._t = setTimeout(() => {{ btn.innerHTML = prev; btn.classList.remove("copied"); }}, 1800);
    }};
    const fallback = () => {{
      try {{
        const ta = document.createElement("textarea");
        ta.value = txt; ta.style.position = "fixed"; ta.style.opacity = "0";
        document.body.appendChild(ta); ta.select(); document.execCommand("copy"); document.body.removeChild(ta);
      }} catch (_) {{}}
    }};
    flash();
    try {{
      if (navigator.clipboard && navigator.clipboard.writeText) {{
        const pr = navigator.clipboard.writeText(txt);
        if (pr && pr.catch) pr.catch(fallback);
      }} else {{ fallback(); }}
    }} catch (_) {{ fallback(); }}
  }}
  (function initBackToTop() {{
    const btt = document.getElementById("btt-btn");
    if (!btt) return;
    const onScroll = () => btt.classList.toggle("show", window.scrollY > 420);
    window.addEventListener("scroll", onScroll, {{ passive: true }});
    onScroll();
    btt.addEventListener("click", () => window.scrollTo({{ top: 0, behavior: "smooth" }}));
  }})();

  function fmtTime(sec) {{
    if (!isFinite(sec) || sec < 0) return "0:00";
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return m + ":" + (s < 10 ? "0" : "") + s;
  }}
  function fmtDur(sec) {{
    if (!isFinite(sec) || sec <= 0) return "0:00";
    const total = Math.round(sec);
    const m = Math.floor(total / 60);
    const s = total % 60;
    return m + ":" + (s < 10 ? "0" : "") + s;
  }}

  // === SHARED AUDIO ENGINE (HTML5 single-track + Sample-Locked Parallel Web Audio A/B Mixer) ===
  const audio = new Audio();
  audio.preload = "metadata";
  let activeUrl = "";
  let activeSlot = ""; // "hero" | "wf" | "deck"
  let audioCtx = null, analyser = null, freqBins = null, rafId = 0;
  let pendingSeekHandler = null;
  const abBufCache = new Map();
  let abState = null; // {{ slot, key, urls, activeIdx, playing, duration, startCtxTime, offset, nodes, gen }}
  let abGen = 0;

  function ensureAnalyser() {{
    if (audioCtx) return;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    try {{
      audioCtx = new AC();
      const src = audioCtx.createMediaElementSource(audio);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 128;
      freqBins = new Uint8Array(analyser.frequencyBinCount);
      src.connect(analyser);
      analyser.connect(audioCtx.destination);
    }} catch (_) {{}}
  }}

  function loadAbBuf(url) {{
    ensureAnalyser();
    if (!audioCtx) return Promise.reject(new Error("no-webaudio"));
    if (abBufCache.has(url)) return abBufCache.get(url);
    const p = fetch(url)
      .then(r => {{ if (!r.ok) throw new Error("http-" + r.status); return r.arrayBuffer(); }})
      .then(buf => audioCtx.decodeAudioData(buf))
      .catch(err => {{ abBufCache.delete(url); throw err; }});
    abBufCache.set(url, p);
    return p;
  }}
  function preloadAbGroup(urls) {{
    if (!urls || urls.length < 2) return;
    try {{ urls.forEach(u => loadAbBuf(u).catch(() => {{}})); }} catch (_) {{}}
  }}
  function getAbTime() {{
    if (!abState) return 0;
    if (!abState.playing || !audioCtx) return abState.offset || 0;
    const elapsed = Math.max(0, audioCtx.currentTime - abState.startCtxTime);
    return Math.min(abState.duration || 0, (abState.offset || 0) + elapsed);
  }}
  function stopAbNodes() {{
    if (!abState || !abState.nodes) return;
    abState.nodes.forEach(n => {{
      try {{ n.src.onended = null; n.src.stop(); }} catch (_) {{}}
      try {{ n.src.disconnect(); n.gain.disconnect(); }} catch (_) {{}}
    }});
    abState.nodes = [];
  }}
  function pauseAb(resetOffset) {{
    if (!abState) return;
    const cur = resetOffset ? 0 : getAbTime();
    stopAbNodes();
    abState.playing = false;
    abState.offset = cur;
    abGen++;
    syncAudioUi();
  }}
  function clearAb() {{
    if (!abState) return;
    stopAbNodes();
    abState = null;
    abGen++;
  }}
  function switchAbStem(newIdx) {{
    if (!abState || !abState.playing || !audioCtx || !abState.nodes.length) return false;
    const now = audioCtx.currentTime;
    abState.nodes.forEach((n, i) => {{
      const g = n.gain.gain;
      g.cancelScheduledValues(now);
      g.setValueAtTime(g.value, now);
      g.linearRampToValueAtTime(i === newIdx ? 1.0 : 0.0, now + 0.015);
    }});
    abState.activeIdx = newIdx;
    activeUrl = abState.urls[newIdx];
    syncAudioUi();
    return true;
  }}
  function playAbGroup(urls, activeIdx, slot, startOffset, seekRatio) {{
    ensureAnalyser();
    if (!audioCtx) {{
      playTrack(urls[activeIdx], slot, false, typeof startOffset === "number" ? startOffset : null, seekRatio);
      return;
    }}
    if (!audio.paused) audio.pause();
    const key = urls.join("|");
    const sameGroup = abState && abState.slot === slot && abState.key === key;
    const hasExplicitSeek = typeof startOffset === "number" && isFinite(startOffset);
    const hasRatioSeek = typeof seekRatio === "number" && isFinite(seekRatio);
    // Toggle pause when clicking main play button on the already-playing group & stem
    if (sameGroup && abState.playing && abState.activeIdx === activeIdx && !hasExplicitSeek && !hasRatioSeek) {{
      pauseAb(false);
      return;
    }}
    // Instant zero-gap 15 ms crossfade if already playing this synced group!
    if (sameGroup && abState.playing && !hasExplicitSeek && !hasRatioSeek && switchAbStem(activeIdx)) {{
      return;
    }}
    const resumeOff = hasExplicitSeek ? startOffset : (sameGroup && !hasRatioSeek ? getAbTime() : 0);
    stopAbNodes();
    const myGen = ++abGen;
    activeSlot = slot;
    activeUrl = urls[activeIdx];
    abState = {{
      slot, key, urls: urls.slice(), activeIdx,
      playing: true, duration: (sameGroup && abState ? abState.duration : 0),
      startCtxTime: audioCtx.currentTime, offset: resumeOff, nodes: [], gen: myGen
    }};
    if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {{}});
    syncAudioUi();
    Promise.all(urls.map(u => loadAbBuf(u))).then(bufs => {{
      if (!abState || abState.gen !== myGen) return;
      const dur = Math.max(...bufs.map(b => b.duration || 0));
      let off = hasRatioSeek ? (seekRatio * dur) : resumeOff;
      if (!isFinite(off) || off < 0 || off >= dur - 0.06) off = 0;
      const t0 = audioCtx.currentTime + 0.008;
      const dest = analyser || audioCtx.destination;
      const nodes = bufs.map((buf, i) => {{
        const src = audioCtx.createBufferSource();
        src.buffer = buf;
        const gain = audioCtx.createGain();
        gain.gain.setValueAtTime(i === abState.activeIdx ? 1.0 : 0.0, t0);
        src.connect(gain);
        gain.connect(dest);
        src.start(t0, Math.min(off, Math.max(0, buf.duration - 0.02)));
        return {{ src, gain }};
      }});
      abState.duration = dur;
      abState.offset = off;
      abState.startCtxTime = t0;
      abState.nodes = nodes;
      if (nodes[0]) {{
        nodes[0].src.onended = () => {{
          if (!abState || abState.gen !== myGen || !abState.playing) return;
          if (getAbTime() >= dur - 0.12) {{
            stopAbNodes();
            abState.playing = false;
            abState.offset = 0;
            syncAudioUi();
          }}
        }};
      }}
      syncAudioUi();
    }}).catch(() => {{
      if (abState && abState.gen === myGen) {{
        clearAb();
        playTrack(urls[activeIdx], slot, false, hasExplicitSeek ? startOffset : null, seekRatio);
      }}
    }});
  }}

  function makeBars(container, count, getUrl, slotName) {{
    container.innerHTML = Array.from({{ length: count }}, (_, i) =>
      '<span class="wf-b" style="height:' + REST[i % REST.length] + '%"></span>'
    ).join("");
    const seekFromEvent = (e) => {{
      const r = container.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width)));
      if (slotName === "deck") {{
        const cat = CAT.audio_categories[audCatIdx];
        if (cat && cat.sync_ab && cat.clips.length > 1) {{
          playAbGroup(cat.clips.map(c => c.url), audClipIdx, "deck", null, ratio);
          return;
        }}
      }}
      const url = getUrl ? getUrl() : activeUrl;
      if (!url) return;
      if (activeSlot === slotName && activeUrl === url && audio.duration && isFinite(audio.duration)) {{
        audio.currentTime = Math.min(ratio * audio.duration, Math.max(0, audio.duration - 0.05));
        if (audio.paused) audio.play().then(syncAudioUi).catch(syncAudioUi);
      }} else {{
        playTrack(url, slotName, false, null, ratio);
      }}
    }};
    let dragging = false;
    container.addEventListener("pointerdown", (e) => {{
      dragging = true;
      if (container.setPointerCapture) try {{ container.setPointerCapture(e.pointerId); }} catch (_) {{}}
      seekFromEvent(e);
    }});
    container.addEventListener("pointermove", (e) => {{ if (dragging) seekFromEvent(e); }});
    container.addEventListener("pointerup", () => {{ dragging = false; }});
    container.addEventListener("pointercancel", () => {{ dragging = false; }});
  }}

  function playTrack(url, slot, keepTime, seekSec, seekRatio) {{
    if (abState && abState.playing) pauseAb(true);
    clearAb();
    ensureAnalyser();
    if (audioCtx && audioCtx.state === "suspended") audioCtx.resume().catch(() => {{}});
    const same = activeUrl === url;
    const hasExplicitSeek = typeof seekSec === "number" && isFinite(seekSec);
    const hasRatioSeek = typeof seekRatio === "number" && isFinite(seekRatio);
    if (same && !audio.paused && !keepTime && !hasExplicitSeek && !hasRatioSeek) {{
      audio.pause();
      syncAudioUi();
      return;
    }}
    const prevTime = keepTime && !audio.paused ? audio.currentTime : 0;
    const wasPlaying = keepTime && !audio.paused;
    activeUrl = url;
    activeSlot = slot;
    if (pendingSeekHandler) {{
      audio.removeEventListener("loadedmetadata", pendingSeekHandler);
      pendingSeekHandler = null;
    }}
    const computeTarget = () => {{
      const dur = audio.duration && isFinite(audio.duration) ? audio.duration : 0;
      if (hasExplicitSeek) return Math.min(seekSec, Math.max(0, dur ? dur - 0.05 : seekSec));
      if (hasRatioSeek && dur > 0) return Math.min(seekRatio * dur, Math.max(0, dur - 0.05));
      if (keepTime && prevTime > 0) return Math.min(prevTime, Math.max(0, dur ? dur - 0.05 : prevTime));
      return null;
    }};
    const needsSeek = hasExplicitSeek || hasRatioSeek || (keepTime && prevTime > 0);
    if (!same) {{
      audio.pause();
      audio.src = url;
      if (needsSeek) {{
        pendingSeekHandler = () => {{
          const t = computeTarget();
          if (t !== null) try {{ audio.currentTime = t; }} catch (_) {{}}
          audio.removeEventListener("loadedmetadata", pendingSeekHandler);
          pendingSeekHandler = null;
          if (!keepTime || wasPlaying || hasExplicitSeek || hasRatioSeek) {{
            audio.play().then(syncAudioUi).catch(syncAudioUi);
          }} else {{
            syncAudioUi();
          }}
        }};
        audio.addEventListener("loadedmetadata", pendingSeekHandler);
        audio.load();
        syncAudioUi();
        return;
      }}
    }} else if (needsSeek) {{
      const t = computeTarget();
      if (t !== null) try {{ audio.currentTime = t; }} catch (_) {{}}
    }}
    if (!keepTime || wasPlaying || hasExplicitSeek || hasRatioSeek) {{
      audio.play().then(syncAudioUi).catch(syncAudioUi);
    }} else {{
      syncAudioUi();
    }}
  }}

  function animateWave() {{
    const isAb = !!(abState && abState.playing);
    const isEl = !audio.paused && !!activeUrl;
    if (!isAb && !isEl) {{ rafId = 0; return; }}
    const curT = isAb ? getAbTime() : (audio.currentTime || 0);
    const curD = isAb ? (abState.duration || 0) : (isFinite(audio.duration) ? audio.duration : 0);
    const slot = isAb ? abState.slot : activeSlot;
    const strip = slot === "hero" ? document.getElementById("hp-wf") : (slot === "deck" ? document.getElementById("aud-wf") : null);
    if (strip) {{
      const bars = strip.querySelectorAll(".wf-b");
      const progress = curD ? (curT / curD) : 0;
      const litIdx = Math.floor(progress * bars.length);
      if (analyser && freqBins) {{
        analyser.getByteFrequencyData(freqBins);
        bars.forEach((b, i) => {{
          const v = freqBins[Math.min(freqBins.length - 1, Math.floor(i * freqBins.length / bars.length))] || 0;
          const pct = Math.max(16, Math.min(98, Math.round(22 + (v / 255) * 76)));
          b.style.height = pct + "%";
          b.classList.toggle("lit", i <= litIdx);
        }});
      }} else {{
        const t = performance.now() * 0.007;
        bars.forEach((b, i) => {{
          const pct = Math.max(18, Math.min(95, Math.round(32 + 48 * Math.abs(Math.sin(t + i * 0.42)))));
          b.style.height = pct + "%";
          b.classList.toggle("lit", i <= litIdx);
        }});
      }}
    }}
    if (slot === "hero") {{
      const el = document.getElementById("hp-time");
      if (el && curD) el.textContent = fmtTime(curT) + " / " + fmtDur(curD);
    }} else if (slot === "deck") {{
      const el = document.getElementById("aud-time");
      if (el && curD) el.textContent = fmtTime(curT) + " / " + fmtDur(curD);
    }} else if (slot === "wf") {{
      const fill = document.getElementById("wf-prog-fill");
      const tm = document.getElementById("wf-time");
      if (fill && curD) fill.style.width = Math.min(100, (curT / curD) * 100).toFixed(1) + "%";
      if (tm && curD) tm.textContent = fmtTime(curT) + " / " + fmtDur(curD);
      syncWfTranscript(curT);
    }}
    rafId = requestAnimationFrame(animateWave);
  }}

  function resetStrip(id) {{
    const strip = document.getElementById(id);
    if (!strip) return;
    strip.querySelectorAll(".wf-b").forEach((b, i) => {{
      b.style.height = REST[i % REST.length] + "%";
      b.classList.remove("lit");
    }});
  }}

  audio.addEventListener("ended", () => {{ syncAudioUi(); }});
  audio.addEventListener("pause", () => {{ syncAudioUi(); }});
  audio.addEventListener("play", () => {{ syncAudioUi(); }});

  let wfIdx = 0;
  let wfSampleIdx = 0;
  let audCatIdx = 0;
  let audClipIdx = 0;

  // === 1. HERO STRIP & INSTANT DEMO ===
  const heroDemo = CAT.hero_demo;
  let heroAltOn = false;
  const hpPlay = document.getElementById("hp-play");
  const hpTitle = document.getElementById("hp-title");
  const hpTime = document.getElementById("hp-time");
  const hpAlt = document.getElementById("hp-alt");
  makeBars(document.getElementById("hp-wf"), 32, () => currentHeroUrl(), "hero");

  function currentHeroUrl() {{ return heroAltOn ? heroDemo.alt_url : heroDemo.url; }}
  function renderHeroPlayer() {{
    hpTitle.textContent = heroAltOn ? (heroDemo.alt_title || "Atlas: Cloud API Roast (48 kHz)") : heroDemo.title;
    hpTime.textContent = heroAltOn ? (heroDemo.alt_dur || "0:14") : heroDemo.dur;
    hpAlt.classList.toggle("on", heroAltOn);
    hpAlt.innerHTML = SVG_SWAP + '<span>Try: ' + esc(heroAltOn ? "Joker Roast" : heroDemo.alt_label) + '</span>';
  }}
  renderHeroPlayer();
  hpPlay.addEventListener("click", () => playTrack(currentHeroUrl(), "hero", false));
  hpAlt.addEventListener("click", () => {{
    heroAltOn = !heroAltOn;
    renderHeroPlayer();
    playTrack(currentHeroUrl(), "hero", false);
  }});

  document.getElementById("hero-strip").innerHTML = [
    [SC.engines_verified_count + " Models", "Offline speech, STT & cleanup"],
    ["Vulkan + CPU", "Shared llama.cpp engine"],
    ["~0.5 to 2.5 GiB", "Voice layer (varies by preset)"],
    [SC.ctest_total + "/" + SC.ctest_total, "Automated tests passing"]
  ].map(([v, l], i) => '<div class="hf-item"><span class="hf-val' + (i === 0 || i === 1 ? ' hi' : '') + '">' + esc(v) + '</span><span class="hf-lbl">' + esc(l) + '</span></div>').join("");

  // === 2. SIX REAL WORKFLOWS ===
  const wfTabs = document.getElementById("wf-tabs");
  const wfImg = document.getElementById("wf-img");
  const wfFlow = document.getElementById("wf-flow");
  const wfTitle = document.getElementById("wf-title");
  const wfDesc = document.getElementById("wf-desc");
  const wfCmds = document.getElementById("wf-cmds");
  const wfThen = document.getElementById("wf-then");
  const wfSample = document.getElementById("wf-sample");
  const wfAbPills = document.getElementById("wf-ab-pills");
  const wfTimeEl = document.getElementById("wf-time");
  const wfProgTrack = document.getElementById("wf-prog-track");
  const wfProgFill = document.getElementById("wf-prog-fill");
  const wfProofEl = document.getElementById("wf-proof");

  wfTabs.innerHTML = CAT.workflows.map((w, i) =>
    '<button type="button" class="wf-tab' + (i === 0 ? ' active' : '') + '" data-i="' + i + '" role="tab" aria-selected="' + (i === 0 ? 'true' : 'false') + '">' + (WF_ICONS[w.id] || '') + '<span>' + esc(w.name) + '</span></button>'
  ).join("");
  wfTabs.querySelectorAll(".wf-tab").forEach(btn => {{
    btn.addEventListener("click", () => {{
      wfIdx = parseInt(btn.getAttribute("data-i"), 10) || 0;
      wfSampleIdx = 0;
      if (!audio.paused && activeSlot === "wf") audio.pause();
      if (abState && abState.slot === "wf") clearAb();
      wfProgFill.style.width = "0%";
      renderWorkflow();
    }});
  }});

  let wfScrubbing = false;
  const scrubWfFromEvent = (e) => {{
    const w = CAT.workflows[wfIdx];
    const sp = currentWfSample();
    if (!sp) return;
    const r = wfProgTrack.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width)));
    wfProgFill.style.width = (ratio * 100).toFixed(1) + "%";
    if (w && w.sync_ab && (w.samples || []).length > 1) {{
      playAbGroup(w.samples.map(s => s.url), wfSampleIdx, "wf", null, ratio);
      return;
    }}
    if (activeSlot === "wf" && activeUrl === sp.url && audio.duration && isFinite(audio.duration)) {{
      audio.currentTime = Math.min(ratio * audio.duration, Math.max(0, audio.duration - 0.05));
      wfTimeEl.textContent = fmtTime(audio.currentTime) + " / " + fmtDur(audio.duration);
      syncWfTranscript(audio.currentTime);
    }} else {{
      playTrack(sp.url, "wf", false, null, ratio);
    }}
  }};
  wfProgTrack.addEventListener("pointerdown", (e) => {{
    wfScrubbing = true;
    if (wfProgTrack.setPointerCapture) try {{ wfProgTrack.setPointerCapture(e.pointerId); }} catch (_) {{}}
    scrubWfFromEvent(e);
  }});
  wfProgTrack.addEventListener("pointermove", (e) => {{ if (wfScrubbing) scrubWfFromEvent(e); }});
  wfProgTrack.addEventListener("pointerup", () => {{ wfScrubbing = false; }});
  wfProgTrack.addEventListener("pointercancel", () => {{ wfScrubbing = false; }});

  function currentWfSample() {{
    const w = CAT.workflows[wfIdx];
    const arr = w.samples || [];
    return arr[wfSampleIdx] || arr[0];
  }}

  function syncWfTranscript(t) {{
    const rows = wfProofEl.querySelectorAll(".tr-row");
    if (rows.length) {{
      rows.forEach(r => {{
        const s = parseFloat(r.getAttribute("data-s")) || 0;
        const e = parseFloat(r.getAttribute("data-e")) || 0;
        r.classList.toggle("active", t >= s && t <= e + 0.15);
      }});
    }}
    const words = wfProofEl.querySelectorAll(".tw");
    if (words.length) {{
      words.forEach(w => {{
        const s = parseFloat(w.getAttribute("data-s")) || 0;
        const e = parseFloat(w.getAttribute("data-e")) || 0;
        w.classList.toggle("now", t >= s && t <= e + 0.08);
        w.classList.toggle("done", t > e + 0.08);
      }});
    }}
  }}

  function renderWfProof() {{
    const w = CAT.workflows[wfIdx];
    const sp = currentWfSample();
    const hdr = '<div class="wf-proof-hdr">' + esc(w.proof_header || "") + '</div>';
    if (w.proof_mode === "turns" && Array.isArray(w.proof_turns)) {{
      wfProofEl.innerHTML = hdr + '<div class="tr-list">' + w.proof_turns.map(t =>
        '<button type="button" class="tr-row" data-s="' + t.start + '" data-e="' + t.end + '">' +
          '<span class="tr-ts">' + fmtTime(t.start) + '</span>' +
          '<span class="tr-spk s' + (t.id || 1) + '">' + esc(t.label) + '</span>' +
          '<span class="tr-txt">' + esc(t.text) + '</span>' +
        '</button>'
      ).join("") + '</div>';
      wfProofEl.querySelectorAll(".tr-row").forEach(row => {{
        row.addEventListener("click", () => {{
          const s = parseFloat(row.getAttribute("data-s")) || 0;
          if (sp) playTrack(sp.url, "wf", false, s);
        }});
      }});
    }} else if (w.proof_mode === "words" && Array.isArray(w.proof_words)) {{
      wfProofEl.innerHTML = hdr + '<div class="tw-wrap">' + w.proof_words.map(wd =>
        '<span class="tw" data-s="' + wd.start + '" data-e="' + wd.end + '">' + esc(wd.word) + '</span>'
      ).join(" ") + '</div>';
      wfProofEl.querySelectorAll(".tw").forEach(el => {{
        el.addEventListener("click", () => {{
          const s = parseFloat(el.getAttribute("data-s")) || 0;
          if (sp) playTrack(sp.url, "wf", false, s);
        }});
      }});
    }} else if (sp) {{
      wfProofEl.innerHTML = hdr +
        (sp.badge ? '<span class="wf-badge ' + esc(sp.badge_kind || "neutral") + '">' + esc(sp.badge) + '</span>' : '') +
        (sp.hint ? '<p class="wf-hint">' + esc(sp.hint) + '</p>' : '') +
        (sp.transcript ? '<div class="wf-quote-box"><small>' + esc(sp.transcript_label || "Output") + '</small>&ldquo;' + esc(sp.transcript) + '&rdquo;</div>' : '');
    }}
  }}

  function renderWorkflow() {{
    const w = CAT.workflows[wfIdx];
    const arr = w.samples || [];
    if (wfSampleIdx >= arr.length) wfSampleIdx = 0;
    const sp = currentWfSample();
    wfTabs.querySelectorAll(".wf-tab").forEach((b, i) => {{
      b.classList.toggle("active", i === wfIdx);
      b.setAttribute("aria-selected", i === wfIdx ? "true" : "false");
    }});
    wfImg.src = w.visual;
    wfImg.alt = w.name;
    wfFlow.innerHTML = w.flow.map((step, i) =>
      '<span class="sf-step' + (i === w.flow.length - 1 ? ' end' : '') + '">' + esc(step) + '</span>'
    ).join('<span class="sf-sep">&rarr;</span>');
    wfTitle.textContent = w.name + ": " + w.short;
    wfDesc.textContent = w.summary;
    wfCmds.innerHTML = w.commands.map(c => '<span class="prmt">$ </span>' + esc(c)).join("\\n");
    wfThen.innerHTML = '<strong>Then:</strong> ' + esc(w.then);
    const wfSyncHint = document.getElementById("wf-sync-hint");
    const sameAbWf = abState && abState.slot === "wf" && w.sync_ab && abState.key === arr.map(s => s.url).join("|");
    if (sameAbWf && abState.duration > 0) {{
      const ct = getAbTime();
      wfTimeEl.textContent = fmtTime(ct) + " / " + fmtDur(abState.duration);
      wfProgFill.style.width = Math.min(100, (ct / abState.duration) * 100).toFixed(1) + "%";
    }} else {{
      wfTimeEl.textContent = (sp && sp.dur) ? ("0:00 / " + sp.dur) : "0:00";
    }}
    if (wfSyncHint) wfSyncHint.style.display = (arr.length > 1 && w.sync_ab) ? "inline-flex" : "none";
    if (arr.length > 1 && w.sync_ab) preloadAbGroup(arr.map(s => s.url));

    if (arr.length > 1) {{
      wfAbPills.innerHTML = arr.map((item, i) =>
        '<button type="button" class="wf-ab-p' + (i === wfSampleIdx ? ' active' : '') + '" data-si="' + i + '">' + esc(item.label) + '</button>'
      ).join("");
      wfAbPills.querySelectorAll(".wf-ab-p").forEach(btn => {{
        btn.addEventListener("click", () => {{
          wfSampleIdx = parseInt(btn.getAttribute("data-si"), 10) || 0;
          const next = currentWfSample();
          if (w.sync_ab) {{
            const urls = arr.map(s => s.url);
            const isSameAb = abState && abState.slot === "wf" && abState.key === urls.join("|");
            if (isSameAb && abState.playing) {{
              switchAbStem(wfSampleIdx);
              renderWorkflow();
            }} else {{
              const keepOff = isSameAb ? getAbTime() : 0;
              renderWorkflow();
              playAbGroup(urls, wfSampleIdx, "wf", keepOff > 0.05 ? keepOff : null);
            }}
          }} else {{
            renderWorkflow();
            playTrack(next.url, "wf", false);
          }}
        }});
      }});
    }} else if (sp) {{
      wfAbPills.innerHTML = '<span class="wf-single-lbl">' + esc(sp.label) + '</span>';
    }}
    renderWfProof();
    syncAudioUi();
  }}
  document.getElementById("wf-copy").addEventListener("click", (e) => {{
    copyText(CAT.workflows[wfIdx].commands.join("\\n"), e.currentTarget);
  }});
  wfSample.addEventListener("click", () => {{
    const w = CAT.workflows[wfIdx];
    const sp = currentWfSample();
    if (!sp) return;
    if (w && w.sync_ab && (w.samples || []).length > 1) {{
      playAbGroup(w.samples.map(s => s.url), wfSampleIdx, "wf");
    }} else {{
      playTrack(sp.url, "wf", false);
    }}
  }});
  renderWorkflow();

  // === 3. 2D AUDIO LIBRARY + SYNCHRONIZED LIVE BEFORE/AFTER ===
  const audCatsEl = document.getElementById("aud-cats");
  const audClipsEl = document.getElementById("aud-clips");
  const audSyncEl = document.getElementById("aud-sync");
  makeBars(document.getElementById("aud-wf"), 32, () => CAT.audio_categories[audCatIdx].clips[audClipIdx].url, "deck");

  function renderAudioCategories() {{
    audCatsEl.innerHTML = CAT.audio_categories.map((c, i) =>
      '<button type="button" class="cat-btn' + (i === audCatIdx ? ' active' : '') + '" data-ci="' + i + '" role="tab">' +
        '<span>' + esc(c.name) + '</span><small>' + c.clips.length + '</small>' +
      '</button>'
    ).join("");
    audCatsEl.querySelectorAll(".cat-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{
        audCatIdx = parseInt(btn.getAttribute("data-ci"), 10) || 0;
        audClipIdx = 0;
        if (!audio.paused && activeSlot === "deck") audio.pause();
        if (abState && abState.slot === "deck") clearAb();
        renderAudioAll(false);
  // Preload remaining tab thumbnails so switching audio categories never flashes blank
  try {{
    const seenArt = new Set();
    (CAT.audio_categories || []).forEach(c => (c.clips || []).forEach(cl => {{
      if (cl.art && !seenArt.has(cl.art)) {{ seenArt.add(cl.art); const im = new Image(); im.src = cl.art; }}
    }}));
  }} catch (_) {{}}
      }});
    }});
  }}

  function renderAudioAll(keepPlaybackTime) {{
    renderAudioCategories();
    const cat = CAT.audio_categories[audCatIdx];
    const clip = cat.clips[audClipIdx] || cat.clips[0];
    document.getElementById("aud-img").src = clip.art;
    document.getElementById("aud-img").alt = clip.title;
    document.getElementById("aud-title").textContent = clip.title;
    document.getElementById("aud-hook").textContent = clip.hook;
    document.getElementById("aud-label").textContent = clip.short + " · " + clip.sub;
    document.getElementById("aud-time").textContent = clip.dur;
    document.getElementById("aud-quote").textContent = clip.quote;

    if (cat.sync_ab) {{
      const deckUrls = cat.clips.map(c => c.url);
      preloadAbGroup(deckUrls);
      audSyncEl.style.display = "flex";
      audSyncEl.innerHTML =
        '<div class="sync-head"><span class="sync-lbl">Compare stages</span><span class="sync-hint"><span class="rel-dot"></span>Sample-locked live A/B</span></div>' +
        '<div class="sync-pills">' + cat.clips.map((c, i) =>
          '<button type="button" class="sync-pill' + (i === audClipIdx ? ' active' : '') + '" data-si="' + i + '">' +
            esc(c.ab_tag || c.short) +
          '</button>'
        ).join("") + '</div>';
      audSyncEl.querySelectorAll(".sync-pill").forEach(btn => {{
        btn.addEventListener("click", () => {{
          audClipIdx = parseInt(btn.getAttribute("data-si"), 10) || 0;
          const isSame = abState && abState.slot === "deck" && abState.key === deckUrls.join("|");
          if (isSame && abState.playing) {{
            switchAbStem(audClipIdx);
            renderAudioAll(true);
          }} else {{
            const keepOff = isSame ? getAbTime() : 0;
            renderAudioAll(true);
            playAbGroup(deckUrls, audClipIdx, "deck", keepOff > 0.05 ? keepOff : null);
          }}
        }});
      }});
    }} else {{
      audSyncEl.style.display = "none";
      audSyncEl.innerHTML = "";
    }}

    const sameArt = new Set(cat.clips.map(c => c.art)).size <= 1;
    audClipsEl.classList.toggle("visual-grid", !sameArt);
    audClipsEl.classList.toggle("compact-2", sameArt && cat.clips.length === 4);
    audClipsEl.classList.toggle("compact-3", sameArt && cat.clips.length === 3);
    audClipsEl.innerHTML = cat.clips.map((c, i) =>
      sameArt
        ? ('<button type="button" class="clip-card compact' + (i === audClipIdx ? ' active' : '') + '" data-ki="' + i + '">' +
            '<span class="cc-play">' + SVG_PLAY + '</span>' +
            '<div class="cc-txt"><strong>' + esc(c.short) + '</strong><span>' + esc(c.sub) + '</span></div>' +
            '<span class="cc-dur-inline">' + esc(c.dur) + '</span>' +
          '</button>')
        : ('<button type="button" class="clip-card' + (i === audClipIdx ? ' active' : '') + '" data-ki="' + i + '">' +
            '<div class="cc-thumb"><img src="' + esc(c.art) + '" alt="' + esc(c.short) + '" decoding="async"><span class="cc-dur">' + esc(c.dur) + '</span></div>' +
            '<div class="cc-txt"><strong>' + esc(c.short) + '</strong><span>' + esc(c.sub) + '</span></div>' +
          '</button>')
    ).join("");
    audClipsEl.querySelectorAll(".clip-card").forEach(btn => {{
      btn.addEventListener("click", () => {{
        audClipIdx = parseInt(btn.getAttribute("data-ki"), 10) || 0;
        const nextClip = cat.clips[audClipIdx];
        if (cat.sync_ab && cat.clips.length > 1) {{
          const deckUrls = cat.clips.map(c => c.url);
          const isSame = abState && abState.slot === "deck" && abState.key === deckUrls.join("|");
          if (isSame && abState.playing) {{
            switchAbStem(audClipIdx);
            renderAudioAll(true);
          }} else {{
            const keepOff = isSame ? getAbTime() : 0;
            renderAudioAll(true);
            playAbGroup(deckUrls, audClipIdx, "deck", keepOff > 0.05 ? keepOff : null);
          }}
        }} else {{
          renderAudioAll(false);
          playTrack(nextClip.url, "deck", false);
        }}
      }});
    }});
    syncAudioUi();
  }}

  document.getElementById("aud-play").addEventListener("click", () => {{
    const cat = CAT.audio_categories[audCatIdx];
    const clip = cat.clips[audClipIdx];
    if (cat && cat.sync_ab && cat.clips.length > 1) {{
      playAbGroup(cat.clips.map(c => c.url), audClipIdx, "deck");
    }} else {{
      playTrack(clip.url, "deck", false);
    }}
  }});

  function syncAudioUi() {{
    const isAbPlaying = !!(abState && abState.playing);
    const playing = isAbPlaying || (!audio.paused && !!activeUrl);
    const slot = isAbPlaying ? abState.slot : activeSlot;
    const curUrl = isAbPlaying ? abState.urls[abState.activeIdx] : activeUrl;
    const heroOn = !isAbPlaying && playing && slot === "hero" && curUrl === currentHeroUrl();
    hpPlay.innerHTML = heroOn ? SVG_PAUSE : SVG_PLAY;
    hpPlay.setAttribute("aria-label", heroOn ? "Pause hero demo" : "Play hero demo");

    const sp = currentWfSample();
    const wfOn = playing && slot === "wf" && sp && curUrl === sp.url;
    wfSample.classList.toggle("playing", wfOn);
    wfSample.innerHTML = wfOn ? SVG_PAUSE : SVG_PLAY;
    wfSample.setAttribute("aria-label", wfOn ? "Pause workflow sample" : "Play workflow sample");

    const deckClip = CAT.audio_categories[audCatIdx].clips[audClipIdx];
    const deckOn = playing && slot === "deck" && curUrl === deckClip.url;
    const audPlay = document.getElementById("aud-play");
    audPlay.innerHTML = deckOn ? SVG_PAUSE : SVG_PLAY;
    audPlay.setAttribute("aria-label", deckOn ? "Pause clip" : "Play clip");

    if ((heroOn || deckOn || wfOn) && !rafId) {{
      rafId = requestAnimationFrame(animateWave);
    }} else if (!heroOn && !deckOn && !wfOn) {{
      if (rafId) {{ cancelAnimationFrame(rafId); rafId = 0; }}
      resetStrip("hp-wf");
      resetStrip("aud-wf");
      if (slot === "wf" && ((!isAbPlaying && audio.ended) || (abState && abState.slot === "wf" && abState.offset === 0))) {{
        wfProgFill.style.width = "0%";
        syncWfTranscript(-1);
      }}
    }}
  }}
  renderAudioAll(false);
  // Preload remaining tab thumbnails so switching audio categories never flashes blank
  try {{
    const seenArt = new Set();
    (CAT.audio_categories || []).forEach(c => (c.clips || []).forEach(cl => {{
      if (cl.art && !seenArt.has(cl.art)) {{ seenArt.add(cl.art); const im = new Image(); im.src = cl.art; }}
    }}));
  }} catch (_) {{}}

  // === 4 & 5. DIRECT DOWNLOADS + CLEAN PRESET CARDS ===
  const SVG_DL = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>';
  const OS_ICONS = {{
    linux: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 1.4c-2.6 0-4.1 1.7-4.1 4.1 0 1.2.1 2.1-.9 3.4-1 1.3-1.8 2.8-1.8 4.7 0 2.3 1.4 3.8 3.2 4.2h7.2c1.8-.4 3.2-1.9 3.2-4.2 0-1.9-.8-3.4-1.8-4.7-1-1.3-.9-2.2-.9-3.4 0-2.4-1.5-4.1-4.1-4.1z" fill="#1F2430" stroke="#9AA4B8" stroke-width="1"/><ellipse cx="10" cy="12.9" rx="3.7" ry="4.1" fill="#F8FAFC"/><circle cx="8.3" cy="5.5" r="1.25" fill="#FFFFFF"/><circle cx="11.7" cy="5.5" r="1.25" fill="#FFFFFF"/><circle cx="8.5" cy="5.5" r="0.6" fill="#0A0C12"/><circle cx="11.5" cy="5.5" r="0.6" fill="#0A0C12"/><path d="M8.1 7.1c.6-.4 3.2-.4 3.8 0 .3.2.1.9-.4 1.3-.5.4-1 .6-1.5.6s-1-.2-1.5-.6c-.5-.4-.7-1.1-.4-1.3z" fill="#FF9F1C"/><ellipse cx="6.7" cy="17.3" rx="2.3" ry="1.25" fill="#FF9F1C"/><ellipse cx="13.3" cy="17.3" rx="2.3" ry="1.25" fill="#FF9F1C"/></svg>',
    windows: '<svg viewBox="0 0 20 20" aria-hidden="true"><rect x="1.5" y="1.5" width="7.8" height="7.8" rx="1" fill="#F25022"/><rect x="10.7" y="1.5" width="7.8" height="7.8" rx="1" fill="#7FBA00"/><rect x="1.5" y="10.7" width="7.8" height="7.8" rx="1" fill="#00A4EF"/><rect x="10.7" y="10.7" width="7.8" height="7.8" rx="1" fill="#FFB900"/></svg>',
    macos: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="#E5E7EB" d="M18.7 19.5c-.8 1.2-1.7 2.4-3 2.4-1.3 0-1.7-.8-3.2-.8s-2 .8-3.2.8c-1.3 0-2.3-1.3-3.1-2.5-1.7-2.4-3-6.8-1.2-9.8.9-1.5 2.4-2.4 4.1-2.4 1.3 0 2.5.9 3.2.9.8 0 2.2-1.1 3.7-.9.6 0 2.4.3 3.6 2-.1.1-2.1 1.2-2.1 3.7 0 2.9 2.5 3.9 2.6 3.9-.1.1-.4 1.4-1.4 2.7zM15.4 5.7c.7-.8 1.1-2 1-3.2-1 .1-2.2.7-2.9 1.5-.6.7-1.2 1.9-1 3.1 1.1.1 2.2-.6 2.9-1.4z"/></svg>',
    docker: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="#2496ED" d="M13.98 11.08h2.12v-2.1h-2.12v2.1zm-2.66 0h2.12v-2.1h-2.12v2.1zm-2.66 0h2.12v-2.1H8.66v2.1zm-2.66 0h2.12v-2.1H6v2.1zm5.32-2.63h2.12v-2.1h-2.12v2.1zm-2.66 0h2.12v-2.1H8.66v2.1zm5.32 0h2.12v-2.1h-2.12v2.1zm-2.66-2.63h2.12v-2.1h-2.12v2.1zm11.2 6.08c-.48-.32-1.58-.44-2.44-.28-.1-.76-.54-1.44-1.34-2.06l-.46-.3-.3.46c-.4.62-.52 1.64-.24 2.42-.52.28-1.54.66-2.9.64H2.12c-.22 1.34-.08 3.26 1 4.92 1.12 1.72 2.8 2.6 5.02 2.6 4.78 0 8.32-2.2 10-6.2.66.02 2.08 0 2.8-1.38.04-.08.3-.6.38-.8l-.78-.02z"/></svg>'
  }};
  document.getElementById("dl-grid").innerHTML = (CAT.downloads || []).map(d =>
    '<a class="dl-card" href="' + esc(d.url) + '" target="_blank" rel="noopener">' +
      '<div class="dl-left">' +
        '<span class="dl-os">' + (OS_ICONS[d.id] || '') + '</span>' +
        '<div class="dl-txt"><strong>' + esc(d.label) + '</strong><span>' + esc(d.sub) + '</span></div>' +
      '</div>' +
      '<span class="dl-ic">' + SVG_DL + '</span>' +
    '</a>'
  ).join("");

  const mainPresets = CAT.presets.filter(p => p.id !== "duplex");
  const presetGrid = document.getElementById("preset-grid");
  presetGrid.innerHTML = mainPresets.map(p => {{
    const cmd1 = "llama-voice-cli --download " + p.dl;
    const cmd2 = "llama-voice-server --profile " + p.profile;
    const raw = cmd1 + "\\n" + cmd2;
    return (
      '<div class="p-card' + (p.id === "balanced" ? ' feat' : '') + '">' +
        '<div class="p-head"><h3>' + esc(p.name) + (p.role ? '<span class="p-role">' + esc(p.role) + '</span>' : '') + '</h3><span class="p-disk">' + esc(p.disk) + '</span></div>' +
        '<p class="p-sub">' + esc(p.sub) + '</p>' +
        '<div class="p-specs">' +
          '<div class="p-spec-row"><span>Voice memory</span><b>' + esc(p.mem_range) + '</b></div>' +
          '<div class="p-spec-row"><span>Machine RAM</span><b>' + esc(p.system_rec) + '</b></div>' +
        '</div>' +
        '<div class="p-cmd">' +
          '<div class="p-cmd-top"><span>2-command launch</span><button type="button" class="copy-btn p-copy" data-raw="' + esc(raw) + '">' + SVG_COPY + '<span>Copy</span></button></div>' +
          '<pre><span class="prmt">$ </span>' + esc(cmd1) + '\\n<span class="prmt">$ </span>' + esc(cmd2) + '</pre>' +
        '</div>' +
      '</div>'
    );
  }}).join("");
  presetGrid.querySelectorAll(".p-copy").forEach(btn => {{
    btn.addEventListener("click", () => copyText(btn.getAttribute("data-raw") || "", btn));
  }});
}})();
</script>
</body>
</html>
"""



SHARED_CSS = """
@font-face {
  font-family: "Arifi Sans";
  src: url("../assets/ArifiSans.woff2") format("woff2");
  font-weight: 300 800;
  font-style: normal;
  font-display: swap;
}
@font-face {
  font-family: "Geist Mono";
  src: url("../assets/GeistMono.woff2") format("woff2");
  font-weight: 400 700;
  font-style: normal;
  font-display: swap;
}
:root {
  color-scheme: dark;
  --bg: #0a0b0f;
  --surface: #11131a;
  --surface-2: #161923;
  --surface-3: #0d0f15;
  --line: #202534;
  --line-strong: #2e354a;
  --ink: #f4f6fa;
  --text: #ced6e4;
  --muted: #a1abc0;
  --dim: #909cb4;
  --accent: #f07d22;
  --accent-hi: #ff9442;
  --accent-soft: rgba(240, 125, 34, 0.13);
  --accent-border: rgba(240, 125, 34, 0.45);
  --ok: #3cc67a;
  --ok-soft: rgba(60, 198, 122, 0.12);
  --blue: #5fa0f5;
  --blue-soft: rgba(95, 160, 245, 0.14);
  --ease-out: cubic-bezier(0.16, 1, 0.3, 1);
  --sans: "Arifi Sans", system-ui, -apple-system, sans-serif;
  --mono: "Geist Mono", ui-monospace, monospace;
}
*, *::before, *::after { box-sizing: border-box; }
html { scroll-behavior: smooth; background: var(--bg); overflow-x: clip; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font: 400 15.5px/1.6 var(--sans);
  -webkit-font-smoothing: antialiased;
  overflow-x: clip;
  max-width: 100%;
}
::selection { background: rgba(240, 125, 34, 0.28); color: #ffffff; }
a { color: inherit; text-decoration: none; }
button { font: inherit; color: inherit; background: none; border: 0; cursor: pointer; }
img { max-width: 100%; display: block; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.wrap { max-width: 1140px; width: 100%; margin: 0 auto; padding: 0 24px; }
.mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }

/* TOP CHROME */
.topnav {
  position: sticky; top: 0; z-index: 60;
  background: rgba(10, 11, 15, 0.9);
  backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--line);
}
.topnav-in {
  max-width: 1140px; margin: 0 auto; padding: 0 24px; height: 58px;
  display: flex; align-items: center; justify-content: space-between; gap: 16px;
}
.lockup { height: 22px; width: auto; display: block; }
.nav-links { display: flex; align-items: center; gap: 24px; font-size: 14px; font-weight: 500; color: var(--muted); }
.nav-links a:hover { color: var(--ink); }
.nav-links a.active { color: var(--accent); font-weight: 700; }

.subnav {
  position: sticky; top: 58px; z-index: 50;
  background: rgba(13, 15, 21, 0.92);
  backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--line);
  padding: 6px 0;
}
.subnav-in {
  max-width: 1140px; margin: 0 auto; padding: 0 24px; min-height: 40px;
  display: flex; align-items: center; justify-content: space-between; gap: 16px;
}
.room-links {
  display: flex; align-items: center; gap: 6px;
  overflow-x: auto; scrollbar-width: none; -webkit-overflow-scrolling: touch; min-width: 0;
}
.room-links::-webkit-scrollbar { display: none; }
.room-link {
  padding: 7px 14px; border-radius: 8px; border: 1px solid transparent; font-size: 13.5px; font-weight: 600;
  color: var(--muted); white-space: nowrap; transition: color 160ms ease, background-color 160ms ease, border-color 160ms ease;
}
.room-link:hover { color: var(--ink); background: rgba(255, 255, 255, 0.04); }
.room-link.active { color: var(--ink); background: var(--accent-soft); border: 1px solid var(--accent-border); }
.rm-short { display: none; }
.subnav-meta { display: flex; align-items: center; gap: 10px; flex-shrink: 0; }
.rel-badge {
  display: inline-flex; align-items: center; gap: 7px; padding: 5px 10px; border-radius: 999px;
  background: var(--surface); border: 1px solid var(--line-strong);
  font: 600 12px/1 var(--mono); color: var(--ink); white-space: nowrap;
}
.rel-badge:hover { border-color: var(--accent); }
.rel-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--ok); flex-shrink: 0; }

/* BANDS & TYPE */
section.band { padding: 44px 0; border-top: 1px solid #161a25; scroll-margin-top: 116px; }
section.band.page-head { border-top: 0; padding: 26px 0 22px; }
.ph-row { display: flex; align-items: flex-end; justify-content: space-between; gap: 18px 28px; flex-wrap: wrap; }
.ph-main { min-width: 0; flex: 1 1 420px; }
.jump-row { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
.jump-chip {
  padding: 6px 11px; border-radius: 8px; font-size: 12.5px; font-weight: 600;
  color: var(--muted); background: var(--surface); border: 1px solid var(--line);
  white-space: nowrap; transition: border-color 140ms ease, color 140ms ease;
}
.jump-chip:hover { color: var(--ink); border-color: var(--accent); }
h1 {
  margin: 0 0 8px; font-size: clamp(26px, 3.1vw, 36px); line-height: 1.12;
  font-weight: 800; letter-spacing: -0.028em; color: var(--ink); text-wrap: balance;
}
h2 {
  margin: 0 0 8px; font-size: clamp(21px, 2.5vw, 27px); line-height: 1.16;
  font-weight: 800; letter-spacing: -0.024em; color: var(--ink); text-wrap: balance;
}
h3 { margin: 0 0 8px; font-size: 19px; font-weight: 800; color: var(--ink); letter-spacing: -0.02em; }
.lead { margin: 0; font-size: 15px; line-height: 1.5; color: var(--muted); max-width: 66ch; }
.sec-sub { margin: 0 0 22px; font-size: 14.5px; color: var(--muted); max-width: 68ch; }

/* SEGMENTED TOOLBAR TABS & PILLS */
.u-tabs {
  display: flex; flex-wrap: wrap; align-items: stretch; gap: 6px;
  padding: 6px; border-radius: 14px; background: var(--surface-3);
  border: 1px solid var(--line-strong); margin-bottom: 28px;
}
.u-tab {
  flex: 1 1 auto; display: inline-flex; align-items: center; justify-content: center; gap: 8px;
  padding: 10px 13px; border-radius: 9px; font-size: 13.5px; font-weight: 700;
  color: var(--text); background: var(--surface); border: 1px solid var(--line);
  white-space: nowrap; transition: background-color 120ms ease, border-color 120ms ease, transform 120ms var(--ease-out);
}
.u-tab svg { width: 15px; height: 15px; flex-shrink: 0; opacity: 0.85; }
.u-tab:hover { color: var(--ink); background: var(--surface-2); border-color: var(--line-strong); transform: translateY(-1px); }
.u-tab.active {
  color: #0a0b0f; background: var(--accent); border-color: var(--accent);
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
}
.u-tab.active svg { opacity: 1; }

.pill-bar { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
.pill {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 7px 13px; border-radius: 9px; font-size: 13px; font-weight: 700;
  color: var(--text); background: var(--surface-2); border: 1px solid var(--line-strong);
  transition: background-color 120ms ease, border-color 120ms ease; white-space: nowrap;
}
.pill svg { display: block; width: 16px; height: 16px; flex-shrink: 0; }
.pill:hover { color: var(--ink); border-color: var(--accent-border); background: rgba(240, 125, 34, 0.08); }
.pill.active { background: var(--accent); border-color: var(--accent); color: #0a0b0f; }

.sub-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 5px 12px; border-radius: 999px; font-size: 12.5px; font-weight: 600;
  color: var(--text); background: var(--surface); border: 1px solid var(--line);
  transition: background-color 120ms ease, border-color 120ms ease; white-space: nowrap;
}
.sub-pill:hover { color: var(--ink); border-color: var(--line-strong); background: var(--surface-2); }
.sub-pill.active { color: #ffb270; background: var(--accent-soft); border-color: var(--accent-border); font-weight: 700; }

/* CODE BLOCKS */
.code-box {
  background: var(--surface); border: 1px solid var(--line-strong); border-radius: 12px; padding: 14px 16px;
}
.code-top {
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
  margin-bottom: 10px; font-size: 12px; font-weight: 600; color: var(--muted);
}
.copy-btn {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 5px 10px; border-radius: 7px; font-size: 12px; font-weight: 700; color: var(--text);
  background: var(--surface-2); border: 1px solid var(--line-strong); transition: all 140ms ease;
}
.copy-btn svg { width: 13px; height: 13px; flex-shrink: 0; }
.copy-btn:hover { color: var(--ink); border-color: var(--accent); background: var(--accent-soft); }
.copy-btn.copied { color: #7ce8ad; border-color: rgba(60, 198, 122, 0.48); background: var(--ok-soft); }
.code-pre {
  margin: 0; font: 500 12.5px/1.7 var(--mono); color: #e4eaf5;
  white-space: pre-wrap; overflow-wrap: break-word; word-break: normal; overflow-x: auto; scrollbar-width: thin;
}
.code-pre .prmt { color: var(--accent); user-select: none; }
.code-pre .com { color: var(--dim); }

.text-link { display: inline-flex; align-items: center; gap: 6px; font-size: 14px; font-weight: 700; color: var(--accent); }
.text-link:hover { color: var(--accent-hi); }

/* STATUS BADGES */
.tag {
  display: inline-flex; align-items: center; gap: 5px; padding: 3px 8px; border-radius: 6px;
  font: 700 11px/1.2 var(--mono); white-space: nowrap;
}
.tag-ok { background: var(--ok-soft); color: #7ce8ad; border: 1px solid rgba(60, 198, 122, 0.32); }
.tag-acc { background: var(--accent-soft); color: #ffab66; border: 1px solid var(--accent-border); }
.tag-blue { background: var(--blue-soft); color: #95c5ff; border: 1px solid rgba(95, 160, 245, 0.35); }
.tag-dim { background: rgba(255, 255, 255, 0.05); color: var(--muted); border: 1px solid var(--line); }

/* STAT STRIP */
.meta-strip {
  margin-top: 22px; padding-top: 18px; border-top: 1px solid var(--line);
  display: flex; align-items: center; gap: 22px; flex-wrap: wrap;
}
.ms-item { display: flex; align-items: baseline; gap: 8px; }
.ms-val { font: 700 15px/1 var(--mono); color: var(--ink); }
.ms-val.hi { color: var(--accent); }
.ms-lbl { font-size: 13px; color: var(--muted); }

/* FOOTER */
.site-footer {
  border-top: 1px solid var(--line); padding: 32px 24px 40px;
  display: flex; flex-direction: column; align-items: center; gap: 16px;
  color: var(--muted); font-size: 13px; text-align: center;
}
.sf-note { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px 18px; }
.sf-note a { color: var(--ink); }
.sf-note a:hover { color: var(--accent); }
.sf-socials { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; }
.sf-pill {
  display: inline-flex; align-items: center; gap: 8px; padding: 8px 14px; border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.14); background: rgba(255, 255, 255, 0.05);
  color: var(--ink); font-size: 13px; font-weight: 500;
}
.sf-pill:hover { border-color: var(--accent); color: var(--accent); }
.sf-meta { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px 18px; }
.sf-meta a { display: inline-flex; align-items: center; gap: 6px; }
.sf-meta a:hover { color: var(--accent); }

@media (max-width: 680px) {
  .rm-full { display: none; }
  .rm-short { display: inline; }
  .wrap, .topnav-in, .subnav-in { padding: 0 14px; }
  .topnav-in { gap: 8px; height: 52px; }
  .subnav { top: 52px; padding: 5px 0; }
  .subnav-in { min-height: 36px; }
  .u-tabs { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
  .u-tab { padding: 9px 8px; font-size: 12.5px; }
  .lockup { height: 16px; flex-shrink: 0; }
  section.band { padding: 38px 0; scroll-margin-top: 102px; }
  section.band.page-head { padding: 24px 0 26px; }
  .nav-links { gap: 9px; font-size: 11.5px; flex-shrink: 0; }
  .nav-links a { white-space: nowrap; }
  .room-links { gap: 3px; width: 100%; justify-content: space-between; }
  .room-link { padding: 5px 7px; font-size: 11.5px; }
  .subnav-meta { display: none; }
}
.btt-btn {
  position: fixed; right: 22px; bottom: 24px; z-index: 90;
  display: inline-flex; align-items: center; gap: 6px; padding: 9px 14px; border-radius: 999px;
  background: rgba(17, 19, 26, 0.92); border: 1px solid var(--line-strong); color: var(--ink);
  font: 700 12.5px/1 var(--sans); box-shadow: 0 10px 26px rgba(0, 0, 0, 0.45);
  backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
  opacity: 0; pointer-events: none; transform: translateY(10px);
  transition: opacity 180ms ease, transform 180ms ease, border-color 140ms ease, color 140ms ease;
}
.btt-btn.show { opacity: 1; pointer-events: auto; transform: translateY(0); }
.btt-btn:hover { border-color: var(--accent); color: var(--accent); }
.btt-btn svg { width: 14px; height: 14px; flex-shrink: 0; }
@media (max-width: 680px) { .btt-btn { right: 14px; bottom: 16px; padding: 8px 12px; } }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important; transition-duration: 0.01ms !important; scroll-behavior: auto !important;
  }
}
"""


def render_shell(
    *,
    active_room: str,
    title: str,
    description: str,
    canonical_path: str,
    catalog: dict,
    extra_css: str,
    body_html: str,
    script_js: str,
) -> str:
    ver = catalog["current_release"]
    ver_slug = ver.lstrip("v").replace(".", "")
    gh = catalog["links"]["github"]
    hf = catalog["links"]["hf_collection"]
    canon_url = f"https://arifilabs.com/llama-voice-cpp/{canonical_path}"
    ld_json = json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "TechArticle",
            "headline": title,
            "description": description,
            "url": canon_url,
            "author": {"@type": "Organization", "name": "Arifi Labs", "url": "https://arifilabs.com"},
            "softwareVersion": ver,
            "license": "https://arifilabs.com/LICENSE-MITNC.txt",
        },
        ensure_ascii=False,
    )

    def rcls(r: str) -> str:
        return "room-link active" if r == active_room else "room-link"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<meta name="description" content="{description}">
<link rel="canonical" href="{canon_url}">
<link rel="alternate" type="text/plain" title="LLMs.txt" href="/llms.txt">
<meta name="theme-color" content="#0a0b0f">
<meta name="color-scheme" content="dark">
<meta property="og:site_name" content="Arifi Labs">
<meta property="og:type" content="website">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{description}">
<meta property="og:url" content="{canon_url}">
<meta property="og:image" content="https://arifilabs.com/assets/og-llamavoice.jpg?v={ver_slug}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:site" content="@ArifiLabs">
<script type="application/ld+json">{ld_json}</script>
<style>
{SHARED_CSS}
{extra_css}
</style>
</head>
<body>
<header class="topnav">
  <div class="topnav-in">
    <a href="../">{LOCKUP_SVG}</a>
    <nav class="nav-links" aria-label="Arifi Labs sites">
      <a href="../">Home</a>
      <a href="../llama-cpp/">llama.cpp</a>
      <a class="active" href="./">llama-voice.cpp</a>
      <a href="../news/">News</a>
    </nav>
  </div>
</header>
<div class="subnav">
  <div class="subnav-in">
    <nav class="room-links" aria-label="llama-voice.cpp sections">
      <a class="{rcls('overview')}" href="index.html">Overview</a>
      <a class="{rcls('get-started')}" href="get-started.html">Get Started</a>
      <a class="{rcls('benchmarks')}" href="benchmarks.html"><span class="rm-full">Models &amp; Benchmarks</span><span class="rm-short">Benchmarks</span></a>
      <a class="{rcls('releases')}" href="releases.html">Releases</a>
    </nav>
    <div class="subnav-meta">
      <a class="rel-badge" href="{gh}/releases/tag/{ver}" target="_blank" rel="noopener">
        <span class="rel-dot"></span><span>Download {ver}</span>
      </a>
    </div>
  </div>
</div>
<main>
{body_html}
</main>
<footer class="site-footer">
  <div class="sf-note">
    <span>Arifi Labs &middot; llama-voice.cpp {ver}</span>
    <a href="{gh}/blob/main/LICENSE" target="_blank" rel="noopener" style="color:var(--accent)">MITNC-1.0 License</a>
    <span>(MIT for everyone except Anthropic; corporate teams can contact Arifi Labs)</span>
    <a href="index.html">Overview</a>
    <a href="get-started.html">Get Started</a>
    <a href="benchmarks.html">Models &amp; Benchmarks</a>
    <a href="releases.html">Releases</a>
    <a href="{gh}/releases" target="_blank" rel="noopener">GitHub Releases</a>
    <a href="{hf}" target="_blank" rel="noopener">HF GGUF Collections</a>
    <a href="llms.txt">AI Guide (llms.txt)</a>
    <a href="capabilities.json">capabilities.json</a>
  </div>
  {SOCIAL_NAV}
  <div class="sf-meta">
    <a href="/privacy/">Privacy</a>
    <a href="/terms/">Terms</a>
    {MAIL_LINK}
  </div>
</footer>
<button type="button" class="btt-btn" id="btt-btn" aria-label="Back to top"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg><span>Top</span></button>
<script>
(function(){{
  const btt = document.getElementById("btt-btn");
  if (!btt) return;
  const onScroll = () => btt.classList.toggle("show", window.scrollY > 420);
  window.addEventListener("scroll", onScroll, {{ passive: true }});
  onScroll();
  btt.addEventListener("click", () => window.scrollTo({{ top: 0, behavior: "smooth" }}));
}})();
{script_js}
</script>
</body>
</html>
"""


def build_get_started(catalog: dict, scorecard: dict) -> str:
    ver = catalog["current_release"]
    gh = catalog["links"]["github"]
    total_caps = len(catalog["capabilities"])
    total_routes = len({r for c in catalog["capabilities"] for r in c.get("routes", [])})
    ui0_img = catalog["web_console_tabs"][0]["img"]
    ui0_alt = catalog["web_console_tabs"][0]["name"] + " Web Console tab"
    payload = {
        "ver": ver,
        "gh": gh,
        "presets": catalog["presets"],
        "playbooks": catalog["playbooks"],
        "tabs": catalog["web_console_tabs"],
        "hardware": catalog["hardware_matrix"],
    }
    pjson = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    extra_css = """
.qs-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr); gap: 36px; align-items: start; }
.qs-controls { display: flex; flex-direction: column; gap: 18px; }
.ctrl-lbl { font: 700 11px/1 var(--mono); color: var(--dim); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px; display: block; }
.preset-list { display: flex; flex-direction: column; gap: 7px; }
.pr-btn {
  width: 100%; text-align: left; display: grid; grid-template-columns: 18px minmax(0, 1fr) auto;
  gap: 12px; align-items: center; padding: 12px 14px; border-radius: 11px;
  border: 1px solid var(--line-strong); background: var(--surface); transition: all 140ms ease;
}
.pr-btn:hover { border-color: var(--accent-border); background: var(--surface-2); }
.pr-btn.active { background: var(--accent-soft); border-color: var(--accent); }
.pr-radio {
  width: 16px; height: 16px; border-radius: 50%; border: 2px solid var(--line-strong);
  display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.pr-btn.active .pr-radio { border-color: var(--accent); }
.pr-btn.active .pr-radio::after { content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--accent); }
.pr-btn strong { display: block; font-size: 14px; color: var(--ink); }
.pr-btn > div:not(.pr-mem) > span { display: block; font-size: 12.5px; color: var(--muted); }
.pr-mem { font: 600 11.5px/1.5 var(--mono); color: var(--ink); text-align: right; white-space: nowrap; }
.pr-mem .pr-k { display: inline; font-size: 10.5px; color: var(--dim); font-weight: 600; margin-right: 5px; text-transform: uppercase; }
.pr-mem span { display: inline; }

.play-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.1fr); gap: 36px; align-items: start; }
.step-list { margin: 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 14px; }
.step-list li { display: grid; grid-template-columns: 26px minmax(0, 1fr); gap: 12px; align-items: start; }
.step-num {
  width: 26px; height: 26px; border-radius: 50%; background: var(--accent-soft); border: 1px solid var(--accent-border);
  color: var(--accent); font: 700 12px/24px var(--mono); text-align: center;
}
.step-body strong { display: block; font-size: 14.5px; color: var(--ink); margin-bottom: 2px; }
.step-body p { margin: 0; font-size: 13.5px; color: var(--muted); line-height: 1.5; }
.kv-strip {
  display: flex; flex-wrap: wrap; gap: 8px 18px; padding-top: 14px; margin-top: 14px;
  border-top: 1px solid var(--line); font: 600 12.5px/1.4 var(--mono); color: var(--muted);
}
.kv-strip b { color: var(--ink); }

.ui-tour { display: grid; grid-template-columns: 260px minmax(0, 1fr); gap: 24px; align-items: start; }
.ui-nav {
  display: flex; flex-direction: column; gap: 7px;
  padding: 8px; border-radius: 14px; background: var(--surface-3); border: 1px solid var(--line-strong);
}
.ui-btn {
  width: 100%; text-align: left; padding: 11px 13px; border-radius: 10px;
  background: var(--surface); border: 1px solid var(--line-strong); color: var(--text);
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  transition: all 140ms ease;
}
.ui-btn:hover { background: var(--surface-2); border-color: var(--accent-border); color: var(--ink); }
.ui-btn.active { background: var(--accent-soft); border-color: var(--accent); color: var(--ink); }
.ui-btn strong { display: block; font-size: 14px; color: var(--ink); }
.ui-btn code { display: block; font: 500 11.5px/1.3 var(--mono); color: var(--muted); margin-top: 2px; }
.ui-btn .ui-arr { font: 700 13px/1 var(--mono); color: var(--dim); flex-shrink: 0; }
.ui-btn.active .ui-arr { color: var(--accent); }
.ui-stage { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
.ui-frame { border-radius: 14px; overflow: hidden; border: 1px solid var(--line-strong); background: #090b10; aspect-ratio: 16 / 9; }
.ui-frame img { width: 100%; height: 100%; object-fit: cover; object-position: left top; }
.ui-desc { margin: 0; font-size: 14.5px; color: var(--text); }

.tools-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 24px; }
.tool-col { display: flex; flex-direction: column; gap: 10px; padding-top: 16px; border-top: 1px solid var(--line-strong); min-width: 0; }
.tool-col p { margin: 0; font-size: 14px; color: var(--muted); line-height: 1.5; }
.tool-col pre {
  margin: 4px 0 0; padding: 11px 12px; border-radius: 10px; background: var(--surface);
  border: 1px solid var(--line); font: 500 12px/1.6 var(--mono); color: #dce3f0;
  white-space: pre; overflow-x: auto; scrollbar-width: thin;
}

.hw-list { display: flex; flex-direction: column; border-top: 1px solid var(--line); }
.hw-row {
  padding: 16px 0; border-bottom: 1px solid var(--line);
  display: grid; grid-template-columns: minmax(0, 0.95fr) minmax(0, 1.15fr) minmax(0, 1fr); gap: 18px; align-items: start;
}
.hw-dev { font-size: 15px; font-weight: 700; color: var(--ink); }
.hw-for { font-size: 13px; color: var(--muted); margin-top: 3px; }
.hw-get { font-size: 13.5px; color: var(--text); line-height: 1.5; }
.hw-tip { font-size: 12.5px; color: var(--dim); margin-top: 5px; }
.hw-cmd {
  font: 500 12px/1.55 var(--mono); color: #e4eaf5; background: var(--surface);
  border: 1px solid var(--line-strong); border-radius: 9px; padding: 10px 12px;
  display: flex; flex-wrap: wrap; gap: 4px 7px; align-content: flex-start;
}
.hw-cmd .cmd-tok { white-space: nowrap; }

.pro-list { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px 28px; }
.pro-item { padding-top: 14px; border-top: 1px solid var(--line); display: flex; flex-direction: column; gap: 7px; min-width: 0; }
.pro-item h3 { font-size: 16px; margin: 0; }
.pro-item p { margin: 0; font-size: 13.5px; color: var(--muted); line-height: 1.5; }
.pro-item pre {
  margin: 2px 0 0; padding: 9px 11px; border-radius: 9px; background: var(--surface);
  border: 1px solid var(--line); font: 500 11.5px/1.55 var(--mono); color: #dce3f0;
  white-space: pre; overflow-x: auto; scrollbar-width: thin;
}

@media (max-width: 820px) {
  .qs-grid, .play-grid, .ui-tour, .tools-grid, .hw-row, .pro-list { grid-template-columns: 1fr; gap: 18px; }
  .ui-nav { flex-direction: row; overflow-x: auto; scrollbar-width: none; }
  .ui-nav::-webkit-scrollbar { display: none; }
  .ui-btn { width: auto; white-space: nowrap; flex-shrink: 0; }
}
"""

    body_html = f"""
  <section class="band page-head">
    <div class="wrap">
      <div class="ph-row">
        <div class="ph-main">
          <h1>Up and running in minutes.</h1>
          <p class="lead">One archive for Linux, Windows, macOS, or Docker. Plug into Home Assistant (Wyoming), voice typing, voice cloning, or OpenAI &amp; MCP locally.</p>
        </div>
        <nav class="jump-row" aria-label="Jump to section">
          <a class="jump-chip" href="#quick-install">Install</a>
          <a class="jump-chip" href="#hardware">Mic &amp; Speakers</a>
          <a class="jump-chip" href="#playbooks">Setup Guides</a>
          <a class="jump-chip" href="#console-tour">Web Console</a>
          <a class="jump-chip" href="#pro-features">Built-In Tools</a>
        </nav>
      </div>
    </div>
  </section>

  <section class="band" id="quick-install">
    <div class="wrap">
      <h2>Pick your OS and starter pack</h2>
      <p class="sec-sub">Each pack downloads verified GGUF models from HuggingFace and configures sensible defaults automatically. <a class="text-link" href="{gh}/releases/tag/{ver}" target="_blank" rel="noopener">Download {ver} binaries &rarr;</a></p>
      <div class="qs-grid">
        <div class="qs-controls">
          <div>
            <span class="ctrl-lbl">Platform</span>
            <div class="pill-bar" id="gs-os">
              <button type="button" class="pill active" data-os="linux"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 1.4c-2.6 0-4.1 1.7-4.1 4.1 0 1.2.1 2.1-.9 3.4-1 1.3-1.8 2.8-1.8 4.7 0 2.3 1.4 3.8 3.2 4.2h7.2c1.8-.4 3.2-1.9 3.2-4.2 0-1.9-.8-3.4-1.8-4.7-1-1.3-.9-2.2-.9-3.4 0-2.4-1.5-4.1-4.1-4.1z" fill="#1F2430" stroke="#9AA4B8" stroke-width="1"/><ellipse cx="10" cy="12.9" rx="3.7" ry="4.1" fill="#F8FAFC"/><circle cx="8.3" cy="5.5" r="1.25" fill="#FFFFFF"/><circle cx="11.7" cy="5.5" r="1.25" fill="#FFFFFF"/><circle cx="8.5" cy="5.5" r="0.6" fill="#0A0C12"/><circle cx="11.5" cy="5.5" r="0.6" fill="#0A0C12"/><path d="M8.1 7.1c.6-.4 3.2-.4 3.8 0 .3.2.1.9-.4 1.3-.5.4-1 .6-1.5.6s-1-.2-1.5-.6c-.5-.4-.7-1.1-.4-1.3z" fill="#FF9F1C"/><ellipse cx="6.7" cy="17.3" rx="2.3" ry="1.25" fill="#FF9F1C"/><ellipse cx="13.3" cy="17.3" rx="2.3" ry="1.25" fill="#FF9F1C"/></svg>Linux (Vulkan)</button>
              <button type="button" class="pill" data-os="windows"><svg viewBox="0 0 20 20" aria-hidden="true"><rect x="1.5" y="1.5" width="7.8" height="7.8" rx="1" fill="#F25022"/><rect x="10.7" y="1.5" width="7.8" height="7.8" rx="1" fill="#7FBA00"/><rect x="1.5" y="10.7" width="7.8" height="7.8" rx="1" fill="#00A4EF"/><rect x="10.7" y="10.7" width="7.8" height="7.8" rx="1" fill="#FFB900"/></svg>Windows (Vulkan)</button>
              <button type="button" class="pill" data-os="macos"><svg viewBox="0 0 24 24" aria-hidden="true"><path fill="#E5E7EB" d="M18.7 19.5c-.8 1.2-1.7 2.4-3 2.4-1.3 0-1.7-.8-3.2-.8s-2 .8-3.2.8c-1.3 0-2.3-1.3-3.1-2.5-1.7-2.4-3-6.8-1.2-9.8.9-1.5 2.4-2.4 4.1-2.4 1.3 0 2.5.9 3.2.9.8 0 2.2-1.1 3.7-.9.6 0 2.4.3 3.6 2-.1.1-2.1 1.2-2.1 3.7 0 2.9 2.5 3.9 2.6 3.9-.1.1-.4 1.4-1.4 2.7zM15.4 5.7c.7-.8 1.1-2 1-3.2-1 .1-2.2.7-2.9 1.5-.6.7-1.2 1.9-1 3.1 1.1.1 2.2-.6 2.9-1.4z"/></svg>macOS (Metal)</button>
              <button type="button" class="pill" data-os="docker"><svg viewBox="0 0 24 24" aria-hidden="true"><path fill="#2496ED" d="M13.98 11.08h2.12v-2.1h-2.12v2.1zm-2.66 0h2.12v-2.1h-2.12v2.1zm-2.66 0h2.12v-2.1H8.66v2.1zm-2.66 0h2.12v-2.1H6v2.1zm5.32-2.63h2.12v-2.1h-2.12v2.1zm-2.66 0h2.12v-2.1H8.66v2.1zm5.32 0h2.12v-2.1h-2.12v2.1zm-2.66-2.63h2.12v-2.1h-2.12v2.1zm11.2 6.08c-.48-.32-1.58-.44-2.44-.28-.1-.76-.54-1.44-1.34-2.06l-.46-.3-.3.46c-.4.62-.52 1.64-.24 2.42-.52.28-1.54.66-2.9.64H2.12c-.22 1.34-.08 3.26 1 4.92 1.12 1.72 2.8 2.6 5.02 2.6 4.78 0 8.32-2.2 10-6.2.66.02 2.08 0 2.8-1.38.04-.08.3-.6.38-.8l-.78-.02z"/></svg>Docker (GHCR)</button>
            </div>
          </div>
          <div>
            <span class="ctrl-lbl">Preset</span>
            <div class="preset-list" id="gs-presets"></div>
          </div>
        </div>
        <div style="display:flex;flex-direction:column;gap:14px;min-width:0">
          <div class="code-box">
            <div class="code-top">
              <span id="gs-cmd-title">Linux Vulkan + Balanced</span>
              <button type="button" class="copy-btn" id="gs-copy"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg><span>Copy commands</span></button>
            </div>
            <pre class="code-pre" id="gs-cmds"></pre>
          </div>
          <p style="margin:0;font-size:14px;color:var(--muted)" id="gs-next"></p>
          <p style="margin:0;font-size:13px;color:var(--dim)" id="gs-ggufs"></p>
        </div>
      </div>
    </div>
  </section>

  <section class="band" id="hardware">
    <div class="wrap">
      <h2>Works with the mic you already have</h2>
      <p class="sec-sub">No special hardware required. Pick the setup closest to your desk to see what works out of the box and which flag unlocks the rest.</p>
      <div class="hw-list" id="hw-list"></div>
    </div>
  </section>

  <section class="band" id="playbooks">
    <div class="wrap">
      <h2>Step-by-step setup guides</h2>
      <p class="sec-sub">Pick your workflow for exact commands, ports, and what to open next.</p>
      <div class="u-tabs" id="pb-tabs" role="tablist"></div>
      <div class="play-grid">
        <div>
          <h3 id="pb-title"></h3>
          <p class="sec-sub" id="pb-summary" style="margin-bottom:18px"></p>
          <ol class="step-list" id="pb-steps"></ol>
          <div class="kv-strip" id="pb-kv"></div>
        </div>
        <div class="code-box">
          <div class="code-top">
            <span id="pb-code-hdr">Exact command / config</span>
            <button type="button" class="copy-btn" id="pb-copy"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg><span>Copy</span></button>
          </div>
          <pre class="code-pre" id="pb-code"></pre>
        </div>
      </div>
    </div>
  </section>

  <section class="band" id="console-tour">
    <div class="wrap">
      <h2>Built-in Web Voice Console</h2>
      <p class="sec-sub">Running <code class="mono">llama-voice-server</code> opens a full local browser studio on <code class="mono">http://localhost:8080/</code> with no extra frontend to install.</p>
      <div class="ui-tour">
        <div class="ui-nav" id="ui-nav" role="tablist"></div>
        <div class="ui-stage">
          <div class="ui-frame"><img id="ui-img" src="{ui0_img}" alt="{ui0_alt}"></div>
          <p class="ui-desc" id="ui-desc"></p>
        </div>
      </div>
    </div>
  </section>

  <section class="band" id="pro-features">
    <div class="wrap">
      <h2>Built-in tools &amp; agent docs</h2>
      <p class="sec-sub">Three extra utilities included in the box. Need all {total_caps} capabilities, {total_routes} routes, and exact flags? Browse the <a class="text-link" href="benchmarks.html#capabilities">full capability reference &rarr;</a> (or point AI agents to <a class="text-link" href="llms.txt">llms.txt</a> and <a class="text-link" href="capabilities.json">capabilities.json</a>).</p>
      <div class="tools-grid" id="power-tools">
        <div class="tool-col">
          <span class="tag tag-acc" style="align-self:flex-start">616 KiB custom head</span>
          <h3>10-Second Wake Word Trainer</h3>
          <p>Train any personal wake phrase in pure NumPy (no PyTorch), then load it alongside built-in wake words with speech confirmation.</p>
          <pre>python3 tools/train_wakeword.py \\
  --phrase "hey atlas" \\
  --out models/hey_atlas.gguf
llama-voice-server --wake-extra models/hey_atlas.gguf</pre>
        </div>
        <div class="tool-col">
          <span class="tag tag-blue" style="align-self:flex-start">Audio-safe quants</span>
          <h3>Built-in GGUF Quantizer</h3>
          <p>Shrink F16 audio models to Q8_0, Q5_0, or Q4_K while automatically protecting sensitive vocoders and audio output heads from degradation.</p>
          <pre>llama-voice-cli --quantize \\
  models/omnivoice-f16.gguf \\
  models/omnivoice-q5_0.gguf q5_0</pre>
        </div>
        <div class="tool-col">
          <span class="tag tag-ok" style="align-self:flex-start">0 ms startup check</span>
          <h3>Smart GPU Sharing &amp; Advisor</h3>
          <p>Unloads idle GPU weights when quiet (keeping ~0.3 to 0.5 GiB CPU RAM for always-on wake), shifts vocoding to CPU if your LLM is busy, and checks host limits read-only.</p>
          <pre>llama-voice-server --profile balanced \\
  --vocoder-backend auto \\
  --idle-sleep-s 300</pre>
        </div>
      </div>
    </div>
  </section>
"""

    script_js = f"""
window.__GS_DATA__ = {pjson};
(function() {{
  const D = window.__GS_DATA__;
  const esc = (s) => String(s == null ? "" : s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  const SVG_CHECK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>';
  const PB_ICONS = {{
    "dictation": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>',
    "home-assistant": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m3 10 9-7 9 7v11a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1Z"/></svg>',
    "cloning": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12h2"/><path d="M6 8v8"/><path d="M10 4v16"/><path d="M14 7v10"/><path d="M18 9v6"/><path d="M22 12h-2"/></svg>',
    "meetings": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "duplex": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "api-mcp": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>'
  }};
  function copyText(txt, btn) {{
    const flash = () => {{
      if (!btn) return;
      const p = btn.dataset.origHtml || btn.innerHTML;
      btn.dataset.origHtml = p;
      btn.innerHTML = SVG_CHECK + '<span>Copied</span>';
      btn.classList.add("copied");
      clearTimeout(btn._t);
      btn._t = setTimeout(() => {{ btn.innerHTML = p; btn.classList.remove("copied"); }}, 1800);
    }};
    const fallback = () => {{
      try {{
        const ta = document.createElement("textarea");
        ta.value = txt; ta.style.position = "fixed"; ta.style.opacity = "0";
        document.body.appendChild(ta); ta.select(); document.execCommand("copy"); document.body.removeChild(ta);
      }} catch (_) {{}}
    }};
    flash();
    try {{
      if (navigator.clipboard && navigator.clipboard.writeText) {{
        const pr = navigator.clipboard.writeText(txt);
        if (pr && pr.catch) pr.catch(fallback);
      }} else {{ fallback(); }}
    }} catch (_) {{ fallback(); }}
  }}

  let curOs = "linux", curPreset = 1;
  function renderQs() {{
    const pr = D.presets[curPreset];
    document.querySelectorAll("#gs-os .pill").forEach(b => b.classList.toggle("active", b.dataset.os === curOs));
    const list = document.getElementById("gs-presets");
    list.innerHTML = D.presets.map((p, i) =>
      '<button type="button" class="pr-btn' + (i === curPreset ? ' active' : '') + '" data-i="' + i + '" aria-pressed="' + (i === curPreset ? 'true' : 'false') + '">' +
        '<span class="pr-radio" aria-hidden="true"></span>' +
        '<div><strong>' + esc(p.name) + '</strong><span>' + esc(p.sub) + '</span></div>' +
        '<div class="pr-mem"><div><span class="pr-k">Disk</span>' + esc(p.disk) + '</div><div><span class="pr-k">RAM</span><span style="color:var(--text);font-weight:500">' + esc(p.mem_range || (p.mem_gb.toFixed(2) + ' GiB')) + '</span></div></div>' +
      '</button>'
    ).join("");
    list.querySelectorAll(".pr-btn").forEach(b => b.addEventListener("click", () => {{ curPreset = +b.dataset.i; renderQs(); }}));

    let lines = [];
    if (curOs === "windows") {{
      lines = [
        ["# 1. Unzip Windows x64 Vulkan release archive", "Expand-Archive llama-voice-" + D.ver + "-windows-x64-vulkan.zip `\\n  -DestinationPath .\\\\llama-voice"],
        ["# 2. Download verified " + pr.name + " pack (" + pr.disk + ")", ".\\\\llama-voice\\\\llama-voice-cli.exe --download " + pr.dl],
        ["# 3. Launch server (unloads GPU weights after 5 min idle)", ".\\\\llama-voice\\\\llama-voice-server.exe \\\\\\n  --profile " + pr.profile + " --idle-sleep-s 300"]
      ];
    }} else if (curOs === "macos") {{
      lines = [
        ["# 1. Extract Apple Silicon Metal archive", "tar -xzf llama-voice-" + D.ver + "-macos-arm64-metal.tar.gz\\ncd llama-voice"],
        ["# 2. Download verified " + pr.name + " pack (" + pr.disk + ")", "./llama-voice-cli --download " + pr.dl],
        ["# 3. Launch unified voice server (Metal)", "./llama-voice-server --profile " + pr.profile + " --idle-sleep-s 300"]
      ];
    }} else if (curOs === "docker") {{
      lines = [
        ["# 1. Pull official GHCR container image", "docker pull ghcr.io/arifilabs/llama-voice.cpp:" + D.ver],
        ["# 2. Download verified " + pr.name + " pack (" + pr.disk + ")", "docker run --rm -v ./models:/models \\\\\\n  ghcr.io/arifilabs/llama-voice.cpp:" + D.ver + " \\\\\\n  llama-voice-cli --download " + pr.dl],
        ["# 3. Start OpenAI + Wyoming + Web Console", "docker run -p 8080:8080 -p 10207:10207 -p 10301:10301 -p 10400:10400 \\\\\\n  -v ./models:/models ghcr.io/arifilabs/llama-voice.cpp:" + D.ver + " \\\\\\n  --profile " + pr.profile]
      ];
    }} else {{
      lines = [
        ["# 1. Extract Linux x64 Vulkan release archive", "tar -xzf llama-voice-" + D.ver + "-linux-x64-vulkan.tar.gz\\ncd llama-voice"],
        ["# 2. Download verified " + pr.name + " pack (" + pr.disk + ")", "./llama-voice-cli --download " + pr.dl],
        ["# 3. Launch server (unloads GPU weights after 5 min idle)", "./llama-voice-server --profile " + pr.profile + " --idle-sleep-s 300"]
      ];
    }}
    document.getElementById("gs-cmd-title").textContent = curOs.toUpperCase() + " + " + pr.name;
    document.getElementById("gs-cmds").innerHTML = lines.map(l => '<span class="com">' + esc(l[0]) + '</span>\\n<span class="prmt">$ </span>' + esc(l[1])).join("\\n\\n");
    document.getElementById("gs-cmds").dataset.raw = lines.map(l => l[1]).join("\\n");
    document.getElementById("gs-next").innerHTML = '<strong style="color:var(--ink)">Next:</strong> ' + esc(pr.next_step);
    const memNote = pr.id === "lite"
      ? "Voice layer uses ~0.5 GiB CPU RAM (0 GPU); runs comfortably on any 8 GB+ machine."
      : "Recommended machine RAM: " + (pr.system_rec || "16 GB+") + " (voice layer uses " + (pr.mem_range || "~0.6 to 2.5 GiB") + "; OS + Home Assistant + an 8B to 35B local LLM typically bring whole-PC usage to 12 to 28+ GB).";
    document.getElementById("gs-ggufs").textContent = "Includes: " + pr.ggufs.map(g => g[0] + " (" + g[1] + ")").join(", ") + ". " + memNote;
  }}
  document.querySelectorAll("#gs-os .pill").forEach(b => b.addEventListener("click", () => {{ curOs = b.dataset.os; renderQs(); }}));
  document.getElementById("gs-copy").addEventListener("click", e => copyText(document.getElementById("gs-cmds").dataset.raw || "", e.currentTarget));
  renderQs();

  // Playbooks (loaded dynamically from docs/product/catalog.json)
  const PLAYBOOKS = D.playbooks || [];

  let pbIdx = 0;
  const pbTabs = document.getElementById("pb-tabs");
  pbTabs.innerHTML = PLAYBOOKS.map((p, i) => '<button type="button" class="u-tab' + (i===0?' active':'') + '" data-i="' + i + '" role="tab" aria-selected="' + (i===0?'true':'false') + '">' + (PB_ICONS[p.id] || '') + '<span>' + esc(p.name) + '</span></button>').join("");
  pbTabs.querySelectorAll(".u-tab").forEach(b => b.addEventListener("click", () => {{ pbIdx = +b.dataset.i; renderPb(); }}));
  function renderPb() {{
    const p = PLAYBOOKS[pbIdx];
    pbTabs.querySelectorAll(".u-tab").forEach((b, i) => {{
      b.classList.toggle("active", i === pbIdx);
      b.setAttribute("aria-selected", i === pbIdx ? "true" : "false");
    }});
    document.getElementById("pb-title").textContent = p.title;
    document.getElementById("pb-summary").textContent = p.summary;
    document.getElementById("pb-steps").innerHTML = p.steps.map((s, i) =>
      '<li><span class="step-num">' + (i+1) + '</span><div class="step-body"><strong>' + esc(s[0]) + '</strong><p>' + esc(s[1]) + '</p></div></li>'
    ).join("");
    document.getElementById("pb-kv").innerHTML = p.kv.map(k => '<span>' + esc(k[0]) + ': <b>' + esc(k[1]) + '</b></span>').join("");
    document.getElementById("pb-code-hdr").textContent = p.codeHdr;
    const pre = document.getElementById("pb-code");
    pre.textContent = p.code;
    pre.dataset.raw = p.code.replace(/^\\$ /gm, "");
  }}
  document.getElementById("pb-copy").addEventListener("click", e => copyText(document.getElementById("pb-code").dataset.raw || "", e.currentTarget));
  renderPb();

  // Web Console Tour
  let uiIdx = 0;
  const uiNav = document.getElementById("ui-nav");
  function renderUi() {{
    uiNav.innerHTML = D.tabs.map((t, i) =>
      '<button type="button" class="ui-btn' + (i===uiIdx?' active':'') + '" data-i="' + i + '" role="tab" aria-selected="' + (i===uiIdx?'true':'false') + '"><div><strong>' + esc(t.name) + '</strong><code>localhost:8080/' + esc(t.url) + '</code></div><span class="ui-arr" aria-hidden="true">' + (i===uiIdx ? '&rsaquo;' : '&rsaquo;') + '</span></button>'
    ).join("");
    uiNav.querySelectorAll(".ui-btn").forEach(b => b.addEventListener("click", () => {{ uiIdx = +b.dataset.i; renderUi(); }}));
    const t = D.tabs[uiIdx];
    document.getElementById("ui-img").src = t.img;
    document.getElementById("ui-img").alt = t.name + " Web Console tab";
    document.getElementById("ui-desc").textContent = t.desc;
  }}
  renderUi();

  // Hardware & Mic Compatibility Matrix
  document.getElementById("hw-list").innerHTML = D.hardware.map(h =>
    '<div class="hw-row">' +
      '<div><div class="hw-dev">' + esc(h.device) + '</div><div class="hw-for">Best for: ' + esc(h.works_for) + '</div></div>' +
      '<div><div class="hw-get">' + esc(h.what_you_get) + '</div><div class="hw-tip">Tip: ' + esc(h.tip) + '</div></div>' +
      '<div class="hw-cmd">' + String(h.flag || "").trim().split(/\\s+/).map(tok => '<span class="cmd-tok">' + esc(tok) + '</span>').join("") + '</div>' +
    '</div>'
  ).join("");
}})();
"""

    return render_shell(
        active_room="get-started",
        title=f"Get Started | llama-voice.cpp {ver} by Arifi Labs",
        description="Two-command install for Linux, Windows, macOS, and Docker, plus playbooks for Voice Typing, Home Assistant, Voice Cloning, Meetings, Live Calls, and MCP.",
        canonical_path="get-started.html",
        catalog=catalog,
        extra_css=extra_css,
        body_html=body_html,
        script_js=script_js,
    )


def _enrich_compare_scores(compare: dict) -> dict:
    """Auto-derive normalized speed, footprint, and language radar scores from raw measured fields."""
    if not compare or not compare.get("stages"):
        return compare
    out = json.loads(json.dumps(compare))
    for st in out["stages"]:
        models = st.get("models", {})
        if not models:
            continue
        speeds = [max(0.1, float(m.get("speed_xrt", 1.0))) for m in models.values()]
        disks = [max(0.0, float(m.get("disk_mib", 0.0))) for m in models.values()]
        langs = [max(1, int(m.get("langs_num", 1))) for m in models.values()]
        s_lo, s_hi = math.log10(min(speeds)), math.log10(max(speeds))
        d_lo, d_hi = math.log10(min(disks) + 1.0), math.log10(max(disks) + 1.0)
        l_lo, l_hi = math.log10(min(langs)), math.log10(max(langs))
        for m in models.values():
            sc = m.setdefault("scores", {})
            if s_hi > s_lo:
                v = (math.log10(max(0.1, float(m.get("speed_xrt", 1.0)))) - s_lo) / (s_hi - s_lo)
                sc["speed"] = int(round(26 + 74 * v))
            if d_hi > d_lo:
                v = (math.log10(max(0.0, float(m.get("disk_mib", 0.0))) + 1.0) - d_lo) / (d_hi - d_lo)
                sc["footprint"] = int(round(100 - 78 * v))
            if l_hi > l_lo and any(ax.get("id") == "languages" for ax in st.get("axes", [])):
                v = (math.log10(max(1, int(m.get("langs_num", 1)))) - l_lo) / (l_hi - l_lo)
                sc["languages"] = int(round(20 + 80 * v))
    return out


def build_benchmarks(catalog: dict, scorecard: dict) -> str:
    ver = catalog["current_release"]
    eng_total = scorecard["engines_total"]
    dsp_total = scorecard["dsp_stages_total"]
    total_routes = len({r for c in catalog["capabilities"] for r in c.get("routes", [])})
    total_cli_modes = len({m for c in catalog["capabilities"] for m in c.get("cli_modes", []) if m and m[0].isupper()})
    payload = {
        "ver": ver,
        "rig": catalog["reference_rig"]["label"],
        "stages": catalog["stages"],
        "compare": _enrich_compare_scores(catalog.get("model_compare", {})),
        "pillars": catalog["pillar_comparisons"],
        "capabilities": catalog["capabilities"],
        "gates": catalog["quantization_gates"],
        "ruled_out": catalog["ruled_out"],
    }
    pjson = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    extra_css = """
.cmp-shell {
  background: var(--surface); border: 1px solid var(--line-strong); border-radius: 16px;
  overflow: hidden; margin-bottom: 18px;
}
.cmp-bar-top {
  padding: 14px 18px; background: var(--surface-3); border-bottom: 1px solid var(--line);
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}
.cmp-presets { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.cmp-preset-lbl { font: 700 11px/1 var(--mono); color: var(--dim); text-transform: uppercase; letter-spacing: 0.04em; }
.cmp-preset-btn {
  padding: 5px 10px; border-radius: 8px; border: 1px solid var(--line-strong);
  background: rgba(255, 255, 255, 0.03); color: var(--text); font: 600 12px/1.2 var(--sans);
  transition: border-color 140ms ease, background-color 140ms ease, color 140ms ease;
}
.cmp-preset-btn:hover { border-color: var(--accent-border); color: var(--ink); }
.cmp-preset-btn.active { background: var(--accent-soft); border-color: var(--accent-border); color: var(--accent); }

.cmp-picker {
  padding: 14px 18px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
}
.cmp-pick-lbl { font: 600 12px/1.2 var(--mono); color: var(--muted); margin-right: 4px; }
.cmp-chip {
  display: inline-flex; align-items: center; gap: 8px; padding: 7px 12px; border-radius: 10px;
  background: var(--surface-2); border: 1px solid var(--line-strong); color: var(--text);
  font: 600 13px/1.2 var(--sans); transition: all 140ms ease;
}
.cmp-chip:hover { border-color: var(--accent-border); color: var(--ink); background: rgba(255, 255, 255, 0.06); }
.cmp-chip.on { color: var(--ink); background: rgba(255, 255, 255, 0.07); }
.cmp-chip-dot { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; box-sizing: border-box; }
.cmp-chip-meta { font: 500 11.5px/1 var(--mono); color: var(--muted); }
.cmp-chip-state { font: 700 11.5px/1 var(--mono); color: var(--dim); margin-left: 2px; }
.cmp-chip.on .cmp-chip-state { color: var(--ink); }

.cmp-top {
  display: grid; grid-template-columns: minmax(310px, 410px) minmax(0, 1fr);
  gap: 16px; align-items: stretch; margin-bottom: 18px;
}
.cmp-panel {
  background: var(--surface); border: 1px solid var(--line); border-radius: 16px;
  padding: 18px 20px; min-width: 0; display: flex; flex-direction: column; gap: 12px;
}
.cmp-panel-hdr {
  display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
}
.cmp-panel-hdr h3 { margin: 0; font-size: 15px; font-weight: 700; color: var(--ink); letter-spacing: -0.01em; }
.cmp-kicker { font: 700 11px/1 var(--mono); color: var(--dim); text-transform: uppercase; letter-spacing: 0.04em; }

.radar-wrap { width: 100%; display: flex; justify-content: center; align-items: center; }
.radar-wrap svg { width: 100%; max-width: 390px; height: auto; display: block; overflow: visible; }
.radar-legend { display: flex; flex-wrap: wrap; gap: 8px 14px; padding-top: 6px; border-top: 1px solid var(--line); }
.rl-item { display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px; font-weight: 600; color: var(--ink); }
.rl-dot { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
.cmp-note { font-size: 12px; line-height: 1.45; color: var(--muted); margin: 0; }

.verdict-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 10px; }
.verdict-item {
  display: grid; grid-template-columns: 10px minmax(0, 1fr); gap: 10px; align-items: baseline;
  font-size: 13.5px; line-height: 1.5; color: var(--text);
}
.verdict-item .rl-dot { margin-top: 5px; }
.verdict-item b { color: var(--ink); }
.verdict-lead { color: #8ce5b4; font-weight: 600; }

.cmp-audio-box {
  margin-top: auto; padding-top: 14px; border-top: 1px solid var(--line);
  display: flex; flex-direction: column; gap: 10px;
}
.cmp-quote {
  font-size: 12.5px; line-height: 1.45; color: var(--muted);
  background: var(--surface-3); border: 1px solid var(--line); border-radius: 10px;
  padding: 9px 12px; margin: 0;
}
.cmp-quote strong { color: var(--ink); font-weight: 600; }
.cmp-aud-list { display: flex; flex-direction: column; gap: 8px; }
.cmp-aud-row {
  display: grid; grid-template-columns: 34px minmax(0, 1fr) auto; gap: 10px; align-items: center;
  padding: 8px 11px; border-radius: 11px; background: var(--surface-3); border: 1px solid var(--line);
  transition: border-color 140ms ease;
}
.cmp-aud-row.playing { border-color: var(--accent-border); background: rgba(255, 122, 26, 0.06); }
.cmp-play-btn {
  width: 34px; height: 34px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center;
  color: #090b10; flex-shrink: 0; transition: transform 130ms ease;
}
.cmp-play-btn:hover { transform: scale(1.06); }
.cmp-play-btn svg { width: 13px; height: 13px; fill: currentColor; }
.cmp-aud-mid { min-width: 0; display: flex; flex-direction: column; gap: 3px; }
.cmp-aud-title { font-size: 12.5px; font-weight: 700; color: var(--ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.cmp-scrub {
  position: relative; height: 18px; display: flex; align-items: center; cursor: pointer; touch-action: none;
}
.cmp-scrub::before {
  content: ""; position: absolute; left: 0; right: 0; top: 50%; height: 5px;
  transform: translateY(-50%); border-radius: 999px; background: #1c2232;
}
.cmp-scrub-fill {
  position: relative; height: 5px; width: 0%; border-radius: 999px; pointer-events: none;
  transition: width 60ms linear;
}
.cmp-aud-time { font: 600 11.5px/1 var(--mono); color: var(--muted); white-space: nowrap; }

.cmp-tbl-wrap { margin-bottom: 18px; }
table.cmp-tbl { width: 100%; border-collapse: collapse; min-width: 660px; }
table.cmp-tbl th {
  text-align: left; padding: 12px 14px; font: 700 11.5px/1.25 var(--mono); color: var(--muted);
  background: var(--surface-3); border-bottom: 1px solid var(--line);
}
table.cmp-tbl th .th-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 7px; vertical-align: middle; }
table.cmp-tbl td {
  padding: 11px 14px; border-bottom: 1px solid var(--line); font-size: 13px; color: var(--text); vertical-align: top;
}
table.cmp-tbl tr:last-child td { border-bottom: 0; }
table.cmp-tbl td:first-child { font-weight: 700; color: var(--ink); width: 175px; }
table.cmp-tbl td.best { background: rgba(255, 122, 26, 0.085); color: var(--ink); font-weight: 700; }
.best-pill {
  display: inline-block; margin-left: 6px; padding: 1px 6px; border-radius: 5px;
  font: 700 10px/1.3 var(--mono); color: var(--accent); background: rgba(255, 122, 26, 0.16);
  border: 1px solid rgba(255, 122, 26, 0.35); vertical-align: middle;
}
.cell-meter { margin-top: 6px; height: 4px; border-radius: 999px; background: #1a1f2e; overflow: hidden; }
.cell-meter i { display: block; height: 100%; border-radius: 999px; }
table.cmp-tbl td.gap-col { font: 600 12px/1.35 var(--mono); color: var(--muted); white-space: nowrap; width: 125px; }

.cmp-cards {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px;
}
.cmp-card {
  background: var(--surface); border: 1px solid var(--line); border-radius: 15px;
  padding: 16px 18px; min-width: 0; display: flex; flex-direction: column; gap: 10px;
  border-top-width: 3px;
}
.cmp-card-head { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.cmp-card-head h4 { margin: 0; font-size: 15px; font-weight: 700; color: var(--ink); }
.cmp-card-sub { font: 600 11.5px/1.35 var(--mono); color: var(--muted); }
.cmp-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 6px; }
.cmp-list li {
  display: grid; grid-template-columns: 14px minmax(0, 1fr); gap: 7px;
  font-size: 12.8px; line-height: 1.45; color: var(--text);
}
.cmp-list li.pos .cm-mark { color: #6ee7a8; font-weight: 800; }
.cmp-list li.neg { color: var(--muted); }
.cmp-list li.neg .cm-mark { color: #ff9c8e; font-weight: 800; }
.cmp-cmd-foot {
  margin-top: auto; padding-top: 10px; border-top: 1px solid var(--line);
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
}
.cmp-cmd-foot code {
  font: 500 11px/1.3 var(--mono); color: #cfd8e8; background: var(--surface-3);
  border: 1px solid var(--line); border-radius: 6px; padding: 4px 7px;
  min-width: 0; overflow-x: auto; white-space: nowrap; flex: 1;
}
.cmp-copy-sm {
  padding: 4px 9px; border-radius: 6px; border: 1px solid var(--line-strong);
  background: var(--surface-3); color: var(--text); font: 600 11px/1.2 var(--mono); flex-shrink: 0;
}
.cmp-copy-sm:hover { border-color: var(--accent-border); color: var(--ink); }

.cmp-explainer {
  padding: 11px 18px; background: rgba(255, 122, 26, 0.05); border-bottom: 1px solid var(--line);
  font-size: 13px; line-height: 1.45; color: var(--text);
}
.cmp-explainer strong { color: var(--ink); }

.pick-box {
  margin-bottom: 22px; background: var(--surface); border: 1px solid var(--line-strong);
  border-radius: 15px; padding: 16px 18px;
}
.pick-hdr {
  display: flex; align-items: baseline; justify-content: space-between; gap: 10px;
  flex-wrap: wrap; margin-bottom: 12px;
}
.pick-hdr h3 { margin: 0; font-size: 15px; font-weight: 800; color: var(--ink); }
.pick-hdr span { font-size: 12.5px; color: var(--muted); }
.pick-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
.pick-card {
  background: var(--surface-3); border: 1px solid var(--line); border-radius: 11px;
  padding: 12px 14px; display: flex; flex-direction: column; gap: 4px;
}
.pick-job { font: 700 11.5px/1.2 var(--mono); color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }
.pick-stack { font-size: 14px; font-weight: 800; color: var(--accent); line-height: 1.3; }
.pick-why { margin: 2px 0 0; font-size: 12.8px; color: var(--text); line-height: 1.45; }

.stt-card {
  background: var(--surface-3); border: 1px solid var(--line-strong);
  border-radius: 10px; padding: 11px 13px; display: flex; flex-direction: column; gap: 6px;
}
.stt-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.stt-name { display: inline-flex; align-items: center; gap: 7px; font-size: 13px; font-weight: 700; color: var(--ink); }
.stt-pills { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.stt-ms { font: 700 11px/1.2 var(--mono); color: var(--ink); background: rgba(255,255,255,0.07); padding: 2px 7px; border-radius: 5px; }
.stt-ok { font: 700 11px/1.2 var(--mono); color: #7ce8ad; background: rgba(60,198,122,0.14); padding: 2px 7px; border-radius: 5px; }
.stt-warn { font: 700 11px/1.2 var(--mono); color: #ff9c8e; background: rgba(255,110,90,0.15); padding: 2px 7px; border-radius: 5px; }
.stt-txt { margin: 0; font-size: 12.8px; line-height: 1.5; color: var(--text); }
.stt-err { background: rgba(255,110,90,0.22); color: #ffd2ca; padding: 0 4px; border-radius: 4px; border-bottom: 1px dashed #ff8c7a; }

.ab-card {
  background: var(--surface-3); border: 1px solid var(--line-strong);
  border-radius: 11px; padding: 12px 14px; display: flex; flex-direction: column; gap: 8px;
}
.ab-prob { display: inline-flex; align-items: center; gap: 7px; font-size: 13px; font-weight: 700; color: var(--ink); }
.ab-res { font-size: 12.3px; color: var(--muted); margin: 0; line-height: 1.45; }
.ab-pills { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.ab-btn {
  padding: 5px 10px; border-radius: 8px; border: 1px solid var(--line-strong);
  background: rgba(255,255,255,0.03); color: var(--text); font: 600 11.8px/1.25 var(--sans);
  transition: all 130ms ease;
}
.ab-btn:hover { border-color: var(--accent-border); color: var(--ink); }
.ab-btn.on { background: var(--accent); border-color: var(--accent); color: #0a0b0f; font-weight: 700; }
.ab-btn.on-before { background: rgba(255,110,90,0.2); border-color: rgba(255,110,90,0.55); color: #ffd4cc; font-weight: 700; }

.sc-card {
  background: var(--surface-3); border: 1px solid var(--line-strong);
  border-radius: 10px; padding: 11px 13px; display: flex; flex-direction: column; gap: 6px;
}
.sc-job { display: inline-flex; align-items: center; gap: 7px; font-size: 13px; font-weight: 700; color: var(--ink); }
.sc-why { font-size: 12.3px; color: var(--muted); margin: 0; line-height: 1.4; }
.sc-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.sc-chip {
  font: 600 11.2px/1.3 var(--mono); padding: 3px 8px; border-radius: 6px;
  border: 1px solid var(--line-strong); background: rgba(255,255,255,0.03); color: var(--text);
}
.sc-chip.good { border-color: rgba(60,198,122,0.38); background: rgba(60,198,122,0.12); color: #8ce5b4; }
.sc-chip.bad { border-color: rgba(255,110,90,0.4); background: rgba(255,110,90,0.14); color: #ffb3a6; }

.id-meter-row { display: grid; grid-template-columns: minmax(0, 145px) minmax(0, 1fr) 86px; gap: 10px; align-items: center; }
.id-lbl { font-size: 12.2px; color: var(--text); font-weight: 600; }
.id-bg { height: 10px; border-radius: 999px; background: #0e121c; border: 1px solid #28324a; overflow: hidden; }
.id-fill { height: 100%; border-radius: 999px; }
.id-tag { text-align: right; font: 700 11px/1 var(--mono); }
.diar-turns { display: flex; flex-direction: column; gap: 5px; }
.diar-row {
  width: 100%; text-align: left; display: grid; grid-template-columns: 74px minmax(0, 1fr);
  gap: 8px; align-items: baseline; padding: 6px 8px; border-radius: 8px;
  background: rgba(255,255,255,0.025); border: 1px solid transparent; transition: all 120ms ease;
}
.diar-row:hover { border-color: var(--line-strong); }
.diar-row.lit { background: rgba(255,122,26,0.11); border-color: var(--accent-border); }
.diar-spk { font: 700 11px/1.2 var(--mono); padding: 2px 6px; border-radius: 5px; color: #0a0b0f; text-align: center; }
.diar-txt { font-size: 12.4px; line-height: 1.4; color: var(--text); }

.pillar-panel { background: var(--surface); border: 1px solid var(--line-strong); border-radius: 16px; overflow: hidden; }
.pillar-top { padding: 16px 20px; background: var(--surface-3); border-bottom: 1px solid var(--line); display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap; }
.pillar-note { font-size: 13px; color: var(--muted); }
.bar-legend {
  padding: 10px 20px; background: rgba(255,255,255,0.02); border-bottom: 1px solid var(--line);
  display: flex; align-items: center; gap: 18px; flex-wrap: wrap; font-size: 12.5px; color: var(--text);
}
.bl-item { display: inline-flex; align-items: center; gap: 7px; font-weight: 600; }
.bl-sw { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.bl-sw.base { background: #7f98bd; border: 1px solid #a2b8d8; }
.bl-sw.now { background: var(--accent); }
.bars-wrap { padding: 20px; display: flex; flex-direction: column; gap: 18px; }
.bar-row { display: grid; grid-template-columns: minmax(0, 210px) minmax(0, 1fr) 124px; gap: 16px; align-items: center; }
.br-name { font-size: 14px; font-weight: 700; color: var(--ink); }
.br-tracks { display: flex; flex-direction: column; gap: 7px; min-width: 0; }
.br-line { display: grid; grid-template-columns: 54px minmax(0, 1fr) auto; gap: 10px; align-items: center; }
.br-tag { font: 700 10.5px/1 var(--mono); text-transform: uppercase; color: #9fb3d1; }
.br-tag.now { color: var(--accent); }
.track-bg { height: 14px; border-radius: 999px; background: #0d111a; border: 1px solid #2b354b; overflow: hidden; }
.track-fill { height: 100%; border-radius: 999px; width: 0%; transition: width 700ms cubic-bezier(0.16, 1, 0.3, 1); }
.track-fill.base { background: linear-gradient(90deg, #6e86aa, #8ea8ce); }
.track-fill.now { background: linear-gradient(90deg, #f26c0c, #ff923c); }
.br-val { font: 600 12.5px/1 var(--mono); color: #cfdcf0; white-space: nowrap; }
.br-val.now { color: #ffffff; font-weight: 700; }
.br-delta { text-align: right; font: 700 14.5px/1 var(--mono); color: var(--accent); white-space: nowrap; }

.pipe-flow {
  display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; margin-bottom: 24px;
}
.pipe-node {
  text-align: left; padding: 13px 13px; border-radius: 12px;
  background: var(--surface); border: 1px solid var(--line);
  transition: border-color 150ms ease, background-color 150ms ease;
}
.pipe-node:hover { border-color: var(--line-strong); }
.pipe-node.active { background: var(--accent-soft); border-color: var(--accent-border); }
.pn-num { font: 700 11px/1 var(--mono); color: var(--accent); margin-bottom: 6px; display: block; }
.pn-name { font-size: 13.5px; font-weight: 700; color: var(--ink); line-height: 1.25; display: block; }
.pn-cnt { font: 600 11px/1.3 var(--mono); color: var(--muted); margin-top: 6px; display: block; }

.filter-row {
  display: flex; align-items: center; justify-content: space-between; gap: 14px;
  flex-wrap: wrap; margin-bottom: 18px;
}
.search-in {
  background: var(--surface); border: 1px solid var(--line-strong); border-radius: 9px;
  padding: 8px 12px; color: var(--ink); font: 400 13.5px/1.2 var(--sans); min-width: 230px;
}
.search-in::placeholder { color: var(--dim); }

.model-list { display: flex; flex-direction: column; border-top: 1px solid var(--line); }
.m-row { border-bottom: 1px solid var(--line); }
.m-head {
  width: 100%; text-align: left; padding: 15px 6px;
  display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 0.9fr) minmax(0, 1.2fr) auto;
  gap: 16px; align-items: center; transition: background-color 130ms ease;
}
.m-head:hover { background: rgba(255, 255, 255, 0.02); }
.m-name { font-size: 15px; font-weight: 700; color: var(--ink); display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.m-best { font-size: 13px; color: var(--muted); margin-top: 3px; }
.m-size { font: 500 12.5px/1.4 var(--mono); color: var(--text); }
.m-speed { font: 700 13px/1.4 var(--mono); color: var(--ink); }
.m-speed .m-delta { display: block; font-size: 11.5px; color: var(--accent); margin-top: 2px; }
.m-chev {
  display: inline-flex; align-items: center; gap: 5px;
  font: 700 12px/1 var(--mono); color: var(--text); background: var(--surface-2);
  padding: 6px 11px; border-radius: 8px; border: 1px solid var(--line-strong);
  white-space: nowrap; transition: border-color 140ms ease, color 140ms ease, background-color 140ms ease;
}
.m-head:hover .m-chev { border-color: var(--accent-border); color: var(--ink); background: var(--accent-soft); }
.ref-seg-tabs {
  display: inline-flex; flex-wrap: wrap; align-items: center; gap: 6px;
  padding: 6px; border-radius: 13px; background: var(--surface-3); border: 1px solid var(--line-strong);
  margin-bottom: 18px;
}
.ref-tab {
  padding: 9px 15px; border-radius: 9px; font-size: 13.5px; font-weight: 700;
  color: var(--text); background: var(--surface); border: 1px solid var(--line);
  transition: background-color 120ms ease, border-color 120ms ease; white-space: nowrap;
}
.ref-tab:hover { color: var(--ink); background: var(--surface-2); border-color: var(--line-strong); }
.ref-tab.active {
  background: var(--accent); border-color: var(--accent); color: #0a0b0f;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
}
.m-body {
  display: none; padding: 0 12px 18px; background: var(--surface-3);
  border-top: 1px solid #181c28;
}
.m-row.open .m-body { display: block; }
.m-grid {
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; padding-top: 14px;
}
.m-col small { display: block; font: 700 10.5px/1 var(--mono); color: var(--dim); text-transform: uppercase; margin-bottom: 5px; }
.m-col p { margin: 0; font-size: 13.5px; color: var(--text); line-height: 1.5; }
.m-foot {
  margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--line);
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  font: 500 12px/1.4 var(--mono); color: var(--muted);
}
.m-foot code { color: #e4eaf5; background: var(--surface); padding: 4px 8px; border-radius: 6px; border: 1px solid var(--line); }

.tbl-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 14px; background: var(--surface); padding: 6px; }
table.data-tbl { width: 100%; border-collapse: collapse; min-width: 680px; }
table.data-tbl th {
  text-align: left; padding: 12px 14px; font: 700 11px/1.2 var(--mono); color: var(--dim);
  text-transform: uppercase; letter-spacing: 0.04em; background: var(--surface-3); border-bottom: 1px solid var(--line);
}
table.data-tbl td { padding: 12px 14px; border-bottom: 1px solid var(--line); font-size: 13.5px; color: var(--text); vertical-align: top; }
table.data-tbl tr:last-child td { border-bottom: 0; }
table.data-tbl td:first-child { font-weight: 700; color: var(--ink); }

.ro-list { display: flex; flex-direction: column; border-top: 1px solid var(--line); }
.ro-item {
  padding: 16px 0; border-bottom: 1px solid var(--line);
  display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr) minmax(0, 0.9fr); gap: 18px;
}
.ro-drop { font-size: 14px; font-weight: 700; color: #ff9c8e; }
.ro-why { font-size: 13.5px; color: var(--muted); margin-top: 4px; }
.ro-meas { font: 500 12.5px/1.5 var(--mono); color: var(--text); }
.ro-rep { font-size: 13.5px; color: #8ce5b4; }
.ro-lbl { display: block; font: 700 10.5px/1 var(--mono); color: var(--dim); text-transform: uppercase; margin-bottom: 4px; }

  @media (max-width: 900px) {
  .pick-grid { grid-template-columns: 1fr; }
  .cmp-top { grid-template-columns: 1fr; }
  .pipe-flow { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .m-head { grid-template-columns: 1fr; gap: 8px; }
  .m-grid { grid-template-columns: 1fr; }
  .ro-item { grid-template-columns: 1fr; gap: 10px; }
  .bar-row { grid-template-columns: 1fr; gap: 8px; }
  .br-delta { text-align: left; }
}
"""

    quick_picks_html = "\n".join(
        f'          <div class="pick-card">'
        f'<span class="pick-job">{html.escape(qp["job"])}</span>'
        f'<strong class="pick-stack">{html.escape(qp["pick"])}</strong>'
        f'<p class="pick-why">{html.escape(qp["why"])}</p>'
        f'</div>'
        for qp in catalog.get("model_compare", {}).get("quick_picks", [])
    )

    body_html = f"""
  <section class="band page-head">
    <div class="wrap">
      <div class="ph-row">
        <div class="ph-main">
          <h1>Hear and compare every voice model.</h1>
          <p class="lead">Pick a job below to hear real audio samples, compare speed vs. file size side by side, and inspect full {ver} benchmarks ({eng_total} models + {dsp_total} filters, {scorecard['agnosticism_and_tests']['ctest_total']}/{scorecard['agnosticism_and_tests']['ctest_total']} tests).</p>
        </div>
        <nav class="jump-row" aria-label="Jump to section">
          <a class="jump-chip" href="#compare">Compare Engines</a>
          <a class="jump-chip" href="#measured">Before vs. Now</a>
          <a class="jump-chip" href="#explorer">All {eng_total} Models</a>
          <a class="jump-chip" href="#reference">Engineering Reference</a>
        </nav>
      </div>
    </div>
  </section>

  <section class="band" id="compare">
    <div class="wrap">
      <h2>Compare engines side by side</h2>
      <p class="sec-sub">Start with the quick job guide below, or toggle any engines in a stage to compare real {ver} speed, disk size, strengths, trade-offs, and live audio side by side.</p>

      <div class="pick-box" id="quick-picks">
        <div class="pick-hdr">
          <h3>Which model should I pick?</h3>
          <span>Fastest path by real job (lighter models only needed when GPU/RAM is tight)</span>
        </div>
        <div class="pick-grid" id="quick-picks-grid">
{quick_picks_html}
        </div>
      </div>

      <div class="cmp-shell">
        <div class="cmp-bar-top">
          <div class="pill-bar" id="cmp-stage-tabs" role="tablist"></div>
          <div class="cmp-presets" id="cmp-presets"></div>
        </div>
        <div class="cmp-explainer" id="cmp-explainer"></div>
        <div class="cmp-picker" id="cmp-chips"></div>
      </div>

      <div class="cmp-top">
        <div class="cmp-panel">
          <div class="cmp-panel-hdr">
            <h3>Ability Profile</h3>
            <span class="cmp-kicker" id="cmp-stage-kicker"></span>
          </div>
          <div class="radar-wrap" id="cmp-radar"></div>
          <div class="radar-legend" id="cmp-legend"></div>
          <p class="cmp-note" id="cmp-method"></p>
        </div>

        <div class="cmp-panel">
          <div class="cmp-panel-hdr">
            <h3>In one line each</h3>
            <span class="cmp-kicker">Auto-compared on {ver}</span>
          </div>
          <ul class="verdict-list" id="cmp-verdict"></ul>
          <div class="cmp-audio-box" id="cmp-audio-box"></div>
        </div>
      </div>

      <div class="tbl-wrap cmp-tbl-wrap">
        <table class="cmp-tbl" id="cmp-table"></table>
      </div>

      <div class="cmp-cards" id="cmp-cards"></div>
    </div>
  </section>

  <section class="band" id="measured">
    <div class="wrap">
      <h2>How much faster and smaller each model got</h2>
      <p class="sec-sub">Where each model started in Python or our first port, compared directly against {ver} on everyday hardware.</p>
      <div class="pillar-panel">
        <div class="pillar-top">
          <div class="pill-bar" id="bm-pillar-tabs" role="tablist">
            <button type="button" class="pill active" data-p="speed">Speed</button>
            <button type="button" class="pill" data-p="footprint">Footprint</button>
            <button type="button" class="pill" data-p="reliability">Reliability</button>
            <button type="button" class="pill" data-p="capabilities">Capabilities</button>
          </div>
          <span class="pillar-note" id="bm-pillar-sub"></span>
        </div>
        <div class="bar-legend">
          <span class="bl-item"><span class="bl-sw base"></span>Before (Upstream / Initial Port)</span>
          <span class="bl-item"><span class="bl-sw now"></span>{ver} Now</span>
        </div>
        <div class="bars-wrap" id="bm-pillar-bars"></div>
      </div>
    </div>
  </section>

  <section class="band" id="explorer">
    <div class="wrap">
      <h2>Browse all {eng_total} models &amp; downloads</h2>
      <p class="sec-sub">Filter by job or search any model to open engineering notes, exact commands, and HuggingFace links (measured on {catalog['reference_rig']['label']}).</p>
      <div class="filter-row">
        <div class="pill-bar" id="stage-pills"></div>
        <input type="search" class="search-in" id="m-search" placeholder="Search model, language, or role..." aria-label="Search models">
      </div>
      <div class="model-list" id="model-list"></div>
    </div>
  </section>

  <section class="band" id="reference">
    <div class="wrap">
      <span id="capabilities"></span><span id="parity-gates"></span><span id="ruled-out"></span>
      <h2>Engineering Reference</h2>
      <p class="sec-sub">Switch tabs below to inspect all {total_routes} server routes and {total_cli_modes} CLI modes, quantization parity locks, and architectures we benchmarked and rejected (AI guides: <a class="text-link" href="llms.txt">llms.txt</a>, <a class="text-link" href="capabilities.json">capabilities.json</a>).</p>
      <div class="ref-seg-tabs" id="ref-tabs" role="tablist">
        <button type="button" class="ref-tab active" data-tab="capabilities" role="tab" aria-selected="true">Capabilities &amp; {total_routes} Routes</button>
        <button type="button" class="ref-tab" data-tab="parity-gates" role="tab" aria-selected="false">Quantization Parity Gates ({len(catalog['quantization_gates'])})</button>
        <button type="button" class="ref-tab" data-tab="ruled-out" role="tab" aria-selected="false">Tested &amp; Ruled Out ({len(catalog['ruled_out'])})</button>
      </div>

      <div class="ref-pane" id="pane-capabilities">
        <div class="pill-bar" id="cap-pills" style="margin-bottom:14px"></div>
        <div class="model-list" id="cap-list"></div>
      </div>

      <div class="ref-pane" id="pane-parity-gates" style="display:none">
        <p class="sec-sub" style="margin-bottom:14px">We quantize transformer backbones to save memory while locking sensitive audio output heads, KV caches, and waveform vocoders to Q8_0 or F16. Every quant must pass a measured parity gate before shipping.</p>
        <div class="tbl-wrap">
          <table class="data-tbl">
            <thead>
              <tr><th>Model</th><th>Shipped Quant</th><th>Disk</th><th>Locked Heads / Vocoder</th><th>Measured Parity Gate</th></tr>
            </thead>
            <tbody id="gate-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="ref-pane" id="pane-ruled-out" style="display:none">
        <p class="sec-sub" style="margin-bottom:14px">Real architectures, flags, and quantization levels we benchmarked and deliberately rejected so users do not pay hidden quality or latency penalties.</p>
        <div class="ro-list" id="ro-list"></div>
      </div>
    </div>
  </section>
"""

    script_js = f"""
window.__BM_DATA__ = {pjson};
(function() {{
  const D = window.__BM_DATA__;
  const esc = (s) => String(s == null ? "" : s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  const PLAY_SVG = '<svg viewBox="0 0 16 16"><path d="M4 2.8v10.4L13 8 4 2.8z"/></svg>';
  const PAUSE_SVG = '<svg viewBox="0 0 16 16"><path d="M3.5 2.8h3v10.4h-3zM9.5 2.8h3v10.4h-3z"/></svg>';

  const SVG_COPY = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  const SVG_CHECK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>';
  const SVG_SWAP = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m16 3 4 4-4 4"/><path d="M20 7H4"/><path d="m8 21-4-4 4-4"/><path d="M4 17h16"/></svg>';
  const WF_ICONS = {{
    "dictation": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>',
    "smart-home": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m3 10 9-7 9 7v11a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1Z"/></svg>',
    "voice-cloning": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12h2"/><path d="M6 8v8"/><path d="M10 4v16"/><path d="M14 7v10"/><path d="M18 9v6"/><path d="M22 12h-2"/></svg>',
    "meeting-notes": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "voice-chat": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "api-mcp": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>'
  }};

  function copyText(txt, btn) {{
    const flash = () => {{
      if (!btn) return;
      const prev = btn.dataset.origHtml || btn.innerHTML;
      btn.dataset.origHtml = prev;
      btn.innerHTML = SVG_CHECK + '<span>Copied</span>';
      btn.classList.add("copied");
      clearTimeout(btn._t);
      btn._t = setTimeout(() => {{ btn.innerHTML = prev; btn.classList.remove("copied"); }}, 1800);
    }};
    const fallback = () => {{
      try {{
        const ta = document.createElement("textarea");
        ta.value = txt; ta.style.position = "fixed"; ta.style.opacity = "0";
        document.body.appendChild(ta); ta.select(); document.execCommand("copy"); document.body.removeChild(ta);
      }} catch (_) {{}}
    }};
    flash();
    try {{
      if (navigator.clipboard && navigator.clipboard.writeText) {{
        const pr = navigator.clipboard.writeText(txt);
        if (pr && pr.catch) pr.catch(fallback);
      }} else {{ fallback(); }}
    }} catch (_) {{ fallback(); }}
  }}
  function fmtTime(sec) {{
    if (!isFinite(sec) || sec < 0) return "0:00";
    const s = Math.floor(sec);
    return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
  }}

  // Index full engine records by name for cross-referencing license / before_after / cmd
  const ENGINE_BY_NAME = {{}};
  D.stages.forEach(st => st.items.forEach(it => {{ ENGINE_BY_NAME[it.name] = it; }}));

  // ===== INTERACTIVE SIDE-BY-SIDE ENGINE COMPARATOR =====
  // 6 distinct accessible colors; each model keeps its permanent color by fixed stage index
  const PALETTE = ["#ff7a1a", "#38bdf8", "#34d399", "#c084fc", "#fbbf24", "#fb7185"];
  const CMP = D.compare && D.compare.stages ? D.compare : null;
  let cmpStageIdx = 0;
  let cmpSelected = CMP ? [...CMP.stages[0].default_models] : [];

  let cmpAbCtx = null;
  const cmpAbBufCache = new Map();
  let cmpActiveMixers = new Set();
  function ensureCmpAbCtx() {{
    if (!cmpAbCtx) {{
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) try {{ cmpAbCtx = new AC(); }} catch (_) {{}}
    }}
    return cmpAbCtx;
  }}
  function loadCmpAbBuf(url) {{
    const ctx = ensureCmpAbCtx();
    if (!ctx) return Promise.reject(new Error("no-webaudio"));
    if (cmpAbBufCache.has(url)) return cmpAbBufCache.get(url);
    const p = fetch(url)
      .then(r => {{ if (!r.ok) throw new Error("http-" + r.status); return r.arrayBuffer(); }})
      .then(b => ctx.decodeAudioData(b))
      .catch(e => {{ cmpAbBufCache.delete(url); throw e; }});
    cmpAbBufCache.set(url, p);
    return p;
  }}
  function stopAllCmpAudio(exceptEl) {{
    document.querySelectorAll("#cmp-audio-box audio").forEach(el => {{
      if (el !== exceptEl && !el.paused) el.pause();
    }});
    cmpActiveMixers.forEach(m => {{
      if (m !== exceptEl && m.playing) m.pause(false);
    }});
  }}

  function buildRadarSVG(stage, items) {{
    const axes = stage.axes;
    const N = axes.length;
    const W = 400, H = 310, cx = 200, cy = 156, R = 94;
    const pt = (i, r) => {{
      const a = -Math.PI / 2 + (2 * Math.PI * i) / N;
      return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
    }};
    let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Engine comparison radar chart">';
    [0.25, 0.5, 0.75, 1.0].forEach(lv => {{
      const pts = axes.map((_, i) => pt(i, R * lv).map(v => v.toFixed(1)).join(",")).join(" ");
      svg += '<polygon points="' + pts + '" fill="none" stroke="' + (lv === 1 ? '#2e374d' : '#1e2536') + '" stroke-width="1"/>';
    }});
    axes.forEach((ax, i) => {{
      const [x2, y2] = pt(i, R);
      svg += '<line x1="' + cx + '" y1="' + cy + '" x2="' + x2.toFixed(1) + '" y2="' + y2.toFixed(1) + '" stroke="#222a3d" stroke-width="1"/>';
      const [lx, ly] = pt(i, R + 22);
      let anchor = "middle";
      if (lx < cx - 18) anchor = "end";
      else if (lx > cx + 18) anchor = "start";
      const dy = ly < cy - R * 0.75 ? -2 : (ly > cy + R * 0.75 ? 11 : 4);
      svg += '<text x="' + lx.toFixed(1) + '" y="' + (ly + dy).toFixed(1) + '" text-anchor="' + anchor + '" fill="#a7b3c9" font-size="11.5" font-weight="600" font-family="Inter,system-ui,sans-serif">' + esc(ax.label) + '</text>';
    }});
    const fillOp = items.length >= 5 ? "0.08" : "0.14";
    items.forEach(m => {{
      const col = m.color;
      const coords = axes.map((ax, i) => pt(i, R * ((m.scores[ax.id] || 0) / 100)));
      const pts = coords.map(p => p.map(v => v.toFixed(1)).join(",")).join(" ");
      svg += '<polygon points="' + pts + '" fill="' + col + '" fill-opacity="' + fillOp + '" stroke="' + col + '" stroke-width="2.1" stroke-linejoin="round"/>';
      coords.forEach(([x, y]) => {{
        svg += '<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="3.6" fill="' + col + '" stroke="#0b0d13" stroke-width="1.4"/>';
      }});
    }});
    svg += '</svg>';
    return svg;
  }}

  function fmtGapRatio(vals, lowerWins, unit) {{
    if (vals.length < 2) return "-";
    const hi = Math.max(...vals), lo = Math.min(...vals);
    if (hi === lo) return "Tied";
    if (lo === 0) return hi.toFixed(1) + (unit ? " " + unit : "") + " spread";
    const ratio = hi / lo;
    if (ratio >= 1.5) return ratio.toFixed(ratio >= 10 ? 0 : 1) + (lowerWins ? "x smaller" : "x faster");
    return (hi - lo).toFixed(1) + (unit ? " " + unit : "");
  }}

  function renderCompare() {{
    if (!CMP) return;
    stopAllCmpAudio();
    cmpActiveMixers.clear();
    const stage = CMP.stages[cmpStageIdx];
    const allNames = Object.keys(stage.models);
    const colorOf = (name) => PALETTE[Math.max(0, allNames.indexOf(name)) % PALETTE.length];
    if (!cmpSelected.length) cmpSelected = [...stage.default_models];
    cmpSelected = cmpSelected.filter(n => stage.models[n]);
    if (!cmpSelected.length) cmpSelected = allNames.slice(0, Math.min(3, allNames.length));
    // Keep canonical stage order so columns, legend, and colors never jump when toggling
    const orderedSelected = allNames.filter(n => cmpSelected.includes(n));

    // Stage tabs
    document.getElementById("cmp-stage-tabs").innerHTML = CMP.stages.map((st, idx) =>
      '<button type="button" class="pill' + (idx === cmpStageIdx ? ' active' : '') + '" data-i="' + idx + '">' + esc(st.label) + '</button>'
    ).join("");
    document.querySelectorAll("#cmp-stage-tabs .pill").forEach(b => b.addEventListener("click", () => {{
      stopAllCmpAudio();
      cmpStageIdx = +b.dataset.i;
      cmpSelected = [...CMP.stages[cmpStageIdx].default_models];
      renderCompare();
    }}));

    // Stage presets
    const presetsEl = document.getElementById("cmp-presets");
    presetsEl.innerHTML = (stage.presets && stage.presets.length ? '<span class="cmp-preset-lbl">Presets:</span>' + stage.presets.map(pr => {{
      const same = pr.models.length === orderedSelected.length && pr.models.every(n => orderedSelected.includes(n));
      return '<button type="button" class="cmp-preset-btn' + (same ? ' active' : '') + '" data-pr="' + esc(pr.id) + '">' + esc(pr.label) + '</button>';
    }}).join("") : "");
    presetsEl.querySelectorAll(".cmp-preset-btn").forEach(b => b.addEventListener("click", () => {{
      const pr = stage.presets.find(x => x.id === b.dataset.pr);
      if (pr) {{ stopAllCmpAudio(); cmpSelected = [...pr.models]; renderCompare(); }}
    }}));

    // Model toggle chips (fixed permanent color per model; select any 1..all)
    const chipsEl = document.getElementById("cmp-chips");
    chipsEl.innerHTML = '<span class="cmp-pick-lbl">Click to toggle (' + orderedSelected.length + '/' + allNames.length + '):</span>' + allNames.map(name => {{
      const on = orderedSelected.includes(name);
      const col = colorOf(name);
      const m = stage.models[name];
      return '<button type="button" class="cmp-chip' + (on ? ' on' : '') + '" data-m="' + esc(name) + '" aria-pressed="' + (on ? 'true' : 'false') + '"' +
        (on ? ' style="border-color:' + col + 'aa;background:' + col + '18"' : '') + '>' +
        '<span class="cmp-chip-dot" style="' + (on ? ('background:' + col) : ('border:2px solid ' + col + ';background:transparent')) + '"></span>' +
        '<span>' + esc(m.short || name) + '</span>' +
        '<span class="cmp-chip-meta">' + esc(m.disk_display) + '</span>' +
        '<span class="cmp-chip-state" aria-hidden="true">' + (on ? '&#10003;' : '+') + '</span>' +
      '</button>';
    }}).join("");
    chipsEl.querySelectorAll(".cmp-chip").forEach(b => b.addEventListener("click", () => {{
      const name = b.dataset.m;
      const exists = cmpSelected.includes(name);
      if (exists) {{
        if (cmpSelected.length <= 1) return;
        cmpSelected = cmpSelected.filter(x => x !== name);
      }} else {{
        cmpSelected = [...cmpSelected, name];
      }}
      renderCompare();
    }}));

    const items = orderedSelected.map(name => ({{
      name,
      color: colorOf(name),
      ...stage.models[name],
      raw: ENGINE_BY_NAME[name] || {{}}
    }}));

    // Radar & legend
    document.getElementById("cmp-stage-kicker").textContent = items.length + " selected · " + stage.axes.length + " real axes";
    document.getElementById("cmp-radar").innerHTML = buildRadarSVG(stage, items);
    document.getElementById("cmp-legend").innerHTML = items.map(m =>
      '<span class="rl-item"><span class="rl-dot" style="background:' + m.color + '"></span>' + esc(m.short || m.name) + '</span>'
    ).join("");
    document.getElementById("cmp-method").textContent = CMP.method_note || "";

    // In one line each
    const leads = {{}};
    if (items.length > 1) {{
      stage.axes.forEach(ax => {{
        const sorted = [...items].sort((a, b) => (b.scores[ax.id] || 0) - (a.scores[ax.id] || 0));
        const gap = (sorted[0].scores[ax.id] || 0) - (sorted[1].scores[ax.id] || 0);
        if (gap >= 8) {{
          (leads[sorted[0].name] = leads[sorted[0].name] || []).push(ax.label);
        }}
      }});
    }}
    document.getElementById("cmp-verdict").innerHTML = items.map(m => {{
      const wins = leads[m.name] || [];
      let detail = "";
      if (wins.length) {{
        detail = '<span class="verdict-lead">leads on ' + esc(wins.join(", ")) + '</span> (' + esc(m.speed_display) + ', ' + esc(m.disk_display) + ').';
      }} else {{
        detail = esc(m.key_skill) + ' (' + esc(m.speed_display) + ', ' + esc(m.disk_display) + ').';
      }}
      return '<li class="verdict-item"><span class="rl-dot" style="background:' + m.color + '"></span><span><b>' + esc(m.short || m.name) + ':</b> ' + detail + '</span></li>';
    }}).join("");

    // Stage explainer banner (plain human English: what this stage does)
    const expEl = document.getElementById("cmp-explainer");
    if (expEl) {{
      expEl.innerHTML = '<strong>What this stage does:</strong> ' + esc(stage.explainer || "");
    }}

    // Helper: wire any mounted .cmp-aud-row audio player cleanly (instant gesture play + 18px drag scrub + mutual exclusion)
    function wireAudRow(row, onTimeUpdate) {{
      const el = row.querySelector("audio");
      const btn = row.querySelector(".cmp-play-btn");
      const title = row.querySelector(".cmp-aud-title");
      const fill = row.querySelector(".cmp-scrub-fill");
      const tm = row.querySelector(".cmp-aud-time");
      const scrub = row.querySelector(".cmp-scrub");
      const fallbackDur = row.dataset.dur || "0:12";

      const syncRow = () => {{
        const playing = !el.paused && !el.ended;
        row.classList.toggle("playing", playing);
        btn.innerHTML = playing ? PAUSE_SVG : PLAY_SVG;
        if (isFinite(el.duration) && el.duration > 0) {{
          const pct = Math.max(0, Math.min(100, (el.currentTime / el.duration) * 100));
          fill.style.width = pct.toFixed(2) + "%";
          tm.textContent = fmtTime(el.currentTime) + " / " + fmtTime(el.duration);
        }} else {{
          fill.style.width = "0%";
          tm.textContent = "0:00 / " + fallbackDur;
        }}
        if (onTimeUpdate) onTimeUpdate(el.currentTime, playing);
      }};

      el.addEventListener("loadedmetadata", syncRow);
      el.addEventListener("timeupdate", syncRow);
      el.addEventListener("play", syncRow);
      el.addEventListener("pause", syncRow);
      el.addEventListener("ended", () => {{ el.currentTime = 0; syncRow(); }});
      el.addEventListener("error", () => {{ tm.textContent = "Audio error"; tm.style.color = "#ff9c8e"; }});

      const toggleRow = () => {{
        if (!el.paused) {{ el.pause(); return; }}
        stopAllCmpAudio(el);
        el.play().catch(err => {{ console.error("Audio playback error:", el.src, err); tm.textContent = "Blocked"; }});
      }};
      btn.addEventListener("click", toggleRow);
      if (title) title.addEventListener("click", toggleRow);

      let dragging = false;
      const seekAt = (clientX) => {{
        const rect = scrub.getBoundingClientRect();
        if (!rect.width) return;
        const pct = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
        stopAllCmpAudio(el);
        const applySeek = () => {{
          if (isFinite(el.duration) && el.duration > 0) {{
            el.currentTime = Math.min(pct * el.duration, Math.max(0, el.duration - 0.05));
          }}
          el.play().catch(() => {{}});
          syncRow();
        }};
        if (isFinite(el.duration) && el.duration > 0) applySeek();
        else {{ el.addEventListener("loadedmetadata", applySeek, {{ once: true }}); el.load(); }}
      }};
      scrub.addEventListener("pointerdown", e => {{ dragging = true; scrub.setPointerCapture(e.pointerId); seekAt(e.clientX); }});
      scrub.addEventListener("pointermove", e => {{ if (dragging) seekAt(e.clientX); }});
      scrub.addEventListener("pointerup", () => {{ dragging = false; }});
      scrub.addEventListener("pointercancel", () => {{ dragging = false; }});
      return {{ el, syncRow }};
    }}

    // Helper: wire sample-locked parallel Web Audio A/B switcher (0-gap 15 ms crossfade across Before <-> After)
    function wireSyncedAB(cardEl, rowEl, btnSelector) {{
      const btnPlay = rowEl.querySelector(".cmp-play-btn");
      const titleEl = rowEl.querySelector(".cmp-aud-title");
      const fill = rowEl.querySelector(".cmp-scrub-fill");
      const tm = rowEl.querySelector(".cmp-aud-time");
      const scrub = rowEl.querySelector(".cmp-scrub");
      const fallbackDur = rowEl.dataset.dur || "0:12";
      const btns = Array.from(cardEl.querySelectorAll(btnSelector));
      const urls = btns.map(b => b.dataset.url);
      let activeIdx = Math.max(0, btns.findIndex(b => b.classList.contains("on") || b.classList.contains("on-before")));
      const fmtD = (sec) => {{
        if (!isFinite(sec) || sec <= 0) return fallbackDur;
        const s = Math.round(sec);
        return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
      }};
      // Preload all stems immediately so first A/B switch has 0 ms network lag
      urls.forEach(u => loadCmpAbBuf(u).catch(() => {{}}));

      const mixer = {{ playing: false, offset: 0, duration: 0, startCtx: 0, nodes: [], gen: 0, raf: 0 }};
      cmpActiveMixers.add(mixer);

      const curTime = () => {{
        if (!mixer.playing || !cmpAbCtx) return mixer.offset;
        return Math.min(mixer.duration || 0, mixer.offset + Math.max(0, cmpAbCtx.currentTime - mixer.startCtx));
      }};
      const paint = () => {{
        rowEl.classList.toggle("playing", mixer.playing);
        btnPlay.innerHTML = mixer.playing ? PAUSE_SVG : PLAY_SVG;
        const t = curTime();
        const d = mixer.duration || 0;
        if (d > 0) {{
          fill.style.width = Math.max(0, Math.min(100, (t / d) * 100)).toFixed(2) + "%";
          tm.textContent = fmtTime(t) + " / " + fmtD(d);
        }} else {{
          fill.style.width = "0%";
          tm.textContent = "0:00 / " + fallbackDur;
        }}
      }};
      const tick = () => {{
        if (!mixer.playing) {{ mixer.raf = 0; return; }}
        paint();
        mixer.raf = requestAnimationFrame(tick);
      }};
      const stopNodes = () => {{
        mixer.nodes.forEach(n => {{
          try {{ n.src.onended = null; n.src.stop(); }} catch (_) {{}}
          try {{ n.src.disconnect(); n.gain.disconnect(); }} catch (_) {{}}
        }});
        mixer.nodes = [];
      }};
      mixer.pause = (reset) => {{
        const t = reset ? 0 : curTime();
        stopNodes();
        mixer.playing = false;
        mixer.offset = t;
        mixer.gen++;
        if (mixer.raf) {{ cancelAnimationFrame(mixer.raf); mixer.raf = 0; }}
        paint();
      }};
      const startAt = (off) => {{
        const ctx = ensureCmpAbCtx();
        if (!ctx) return;
        stopAllCmpAudio(mixer);
        stopNodes();
        const myGen = ++mixer.gen;
        mixer.playing = true;
        mixer.offset = off;
        mixer.startCtx = ctx.currentTime;
        if (ctx.state === "suspended") ctx.resume().catch(() => {{}});
        paint();
        Promise.all(urls.map(u => loadCmpAbBuf(u))).then(bufs => {{
          if (mixer.gen !== myGen || !mixer.playing) return;
          const dur = Math.max(...bufs.map(b => b.duration || 0));
          let clamped = off;
          if (!isFinite(clamped) || clamped < 0 || clamped >= dur - 0.06) clamped = 0;
          const t0 = ctx.currentTime + 0.008;
          mixer.nodes = bufs.map((buf, i) => {{
            const src = ctx.createBufferSource();
            src.buffer = buf;
            const gain = ctx.createGain();
            gain.gain.setValueAtTime(i === activeIdx ? 1.0 : 0.0, t0);
            src.connect(gain);
            gain.connect(ctx.destination);
            src.start(t0, Math.min(clamped, Math.max(0, buf.duration - 0.02)));
            return {{ src, gain }};
          }});
          mixer.duration = dur;
          mixer.offset = clamped;
          mixer.startCtx = t0;
          if (mixer.nodes[0]) {{
            mixer.nodes[0].src.onended = () => {{
              if (mixer.gen !== myGen || !mixer.playing) return;
              if (curTime() >= dur - 0.12) mixer.pause(true);
            }};
          }}
          if (!mixer.raf) mixer.raf = requestAnimationFrame(tick);
        }}).catch(() => {{
          mixer.pause(true);
          tm.textContent = "Audio error";
        }});
      }};
      const togglePlay = () => {{
        if (mixer.playing) mixer.pause(false);
        else startAt(mixer.offset);
      }};
      btnPlay.addEventListener("click", togglePlay);
      if (titleEl) titleEl.addEventListener("click", togglePlay);

      btns.forEach((b, idx) => b.addEventListener("click", () => {{
        const nextLbl = b.dataset.label;
        const isBefore = b.dataset.before === "1";
        btns.forEach(x => x.classList.remove("on", "on-before"));
        b.classList.add(isBefore ? "on-before" : "on");
        if (titleEl && nextLbl) titleEl.textContent = nextLbl;
        activeIdx = idx;
        if (mixer.playing && cmpAbCtx && mixer.nodes.length) {{
          const now = cmpAbCtx.currentTime;
          mixer.nodes.forEach((n, i) => {{
            const g = n.gain.gain;
            g.cancelScheduledValues(now);
            g.setValueAtTime(g.value, now);
            g.linearRampToValueAtTime(i === activeIdx ? 1.0 : 0.0, now + 0.015);
          }});
        }} else {{
          startAt(mixer.offset);
        }}
      }}));

      let dragging = false;
      const seekAt = (clientX) => {{
        const rect = scrub.getBoundingClientRect();
        if (!rect.width) return;
        const pct = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
        if (mixer.duration > 0) {{
          startAt(pct * mixer.duration);
        }} else {{
          Promise.all(urls.map(u => loadCmpAbBuf(u))).then(bufs => {{
            const dur = Math.max(...bufs.map(b => b.duration || 0));
            mixer.duration = dur;
            startAt(pct * dur);
          }}).catch(() => {{}});
        }}
      }};
      scrub.addEventListener("pointerdown", e => {{ dragging = true; try {{ scrub.setPointerCapture(e.pointerId); }} catch (_) {{}} seekAt(e.clientX); }});
      scrub.addEventListener("pointermove", e => {{ if (dragging) seekAt(e.clientX); }});
      scrub.addEventListener("pointerup", () => {{ dragging = false; }});
      scrub.addEventListener("pointercancel", () => {{ dragging = false; }});
      paint();
    }}

    // ===== STAGE-APPROPRIATE HUMAN PROOF BOX =====
    const audBox = document.getElementById("cmp-audio-box");
    const pt = stage.proof_type || "same_prompt_tts";
    audBox.style.display = "flex";

    if (pt === "same_prompt_tts") {{
      const audItems = items.filter(m => m.sample && m.sample.url);
      let ah = '<div class="cmp-panel-hdr"><h3>Listen to the exact same sentence</h3><span class="cmp-kicker">' + audItems.length + ' real C++20 WAV' + (audItems.length > 1 ? 's' : '') + '</span></div>';
      if (stage.same_prompt_quote) {{
        ah += '<p class="cmp-quote"><strong>Shared benchmark prompt:</strong> "' + esc(stage.same_prompt_quote) + '"</p>';
      }}
      ah += '<div class="cmp-aud-list">' + audItems.map(m =>
        '<div class="cmp-aud-row" data-dur="' + esc(m.sample.dur) + '">' +
          '<audio preload="metadata" src="' + esc(m.sample.url) + '"></audio>' +
          '<button type="button" class="cmp-play-btn" style="background:' + m.color + '" aria-label="Play ' + esc(m.short || m.name) + '">' + PLAY_SVG + '</button>' +
          '<div class="cmp-aud-mid">' +
            '<div class="cmp-aud-title" style="cursor:pointer">' + esc(m.sample.label) + '</div>' +
            '<div class="cmp-scrub" role="slider" aria-label="Seek audio"><div class="cmp-scrub-fill" style="background:' + m.color + '"></div></div>' +
          '</div>' +
          '<span class="cmp-aud-time">0:00 / ' + esc(m.sample.dur) + '</span>' +
        '</div>'
      ).join("") + '</div>';
      audBox.innerHTML = ah;
      audBox.querySelectorAll(".cmp-aud-row").forEach(r => wireAudRow(r));

    }} else if (pt === "same_clip_stt" && stage.stt_bench) {{
      const sb = stage.stt_bench;
      let ah = '<div class="cmp-panel-hdr"><h3>Same Audio In -> Real Engine Transcripts</h3><span class="cmp-kicker">Measured on Radeon 780M</span></div>';
      ah += '<div class="cmp-aud-row" data-dur="' + esc(sb.dur) + '">' +
        '<audio preload="metadata" src="' + esc(sb.audio_url) + '"></audio>' +
        '<button type="button" class="cmp-play-btn" style="background:var(--accent)" aria-label="Play test audio">' + PLAY_SVG + '</button>' +
        '<div class="cmp-aud-mid">' +
          '<div class="cmp-aud-title" style="cursor:pointer">' + esc(sb.title) + '</div>' +
          '<div class="cmp-scrub" role="slider" aria-label="Seek audio"><div class="cmp-scrub-fill" style="background:var(--accent)"></div></div>' +
        '</div>' +
        '<span class="cmp-aud-time">0:00 / ' + esc(sb.dur) + '</span>' +
      '</div>';
      ah += '<div class="cmp-aud-list">' + items.map(m => {{
        const out = sb.outputs[m.name];
        if (!out) return "";
        const txtHtml = esc(out.text).replace(/\\[([^\\]]+)\\]/g, '<span class="stt-err">$1</span>');
        return '<div class="stt-card">' +
          '<div class="stt-top">' +
            '<span class="stt-name"><span class="rl-dot" style="background:' + m.color + '"></span>' + esc(m.short || m.name) + '</span>' +
            '<div class="stt-pills">' +
              '<span class="stt-ms">' + esc(out.ms) + ' · ' + esc(out.xrt) + '</span>' +
              '<span class="' + (out.ok ? 'stt-ok' : 'stt-warn') + '">' + esc(out.verdict) + '</span>' +
            '</div>' +
          '</div>' +
          '<p class="stt-txt">"' + txtHtml + '"</p>' +
        '</div>';
      }}).join("") + '</div>';
      audBox.innerHTML = ah;
      audBox.querySelectorAll(".cmp-aud-row").forEach(r => wireAudRow(r));

    }} else if (pt === "synced_48k_plus_duplex") {{
      const sab = stage.synced_ab;
      const selEnhancers = items.filter(m => sab && sab.engines[m.name]);
      const hasDuplex = stage.duplex_card && items.some(m => m.name === stage.duplex_card.model);
      let ah = "";
      if (selEnhancers.length) {{
        const firstEng = selEnhancers[0];
        const firstMeta = sab.engines[firstEng.name];
        ah += '<div class="ab-card" id="cmp-48k-ab">' +
          '<div class="cmp-panel-hdr"><h3 style="display:inline-flex;align-items:center;gap:7px"><span class="rl-dot" style="background:' + firstEng.color + '"></span>' + esc(sab.title) + '</h3><span class="cmp-kicker">Live A/B sync</span></div>' +
          '<p class="ab-res">' + esc(sab.hint) + '</p>' +
          '<div class="ab-pills">' +
            '<button type="button" class="ab-btn" data-before="1" data-url="' + esc(sab.before.url) + '" data-label="' + esc(sab.before.label) + '">' + esc(sab.before.label) + '</button>' +
            selEnhancers.map((m, i) => {{
              const em = sab.engines[m.name];
              return '<button type="button" class="ab-btn' + (i === 0 ? ' on' : '') + '" data-before="0" data-url="' + esc(em.url) + '" data-label="' + esc(em.label) + '">' + esc(em.label) + '</button>';
            }}).join("") +
          '</div>' +
          '<div class="cmp-aud-row" data-dur="' + esc(sab.dur) + '">' +
            '<audio preload="metadata" src="' + esc(firstMeta.url) + '"></audio>' +
            '<button type="button" class="cmp-play-btn" style="background:' + firstEng.color + '" aria-label="Play 48 kHz A/B">' + PLAY_SVG + '</button>' +
            '<div class="cmp-aud-mid">' +
              '<div class="cmp-aud-title" style="cursor:pointer">' + esc(firstMeta.label) + '</div>' +
              '<div class="cmp-scrub" role="slider" aria-label="Seek audio"><div class="cmp-scrub-fill" style="background:' + firstEng.color + '"></div></div>' +
            '</div>' +
            '<span class="cmp-aud-time">0:00 / ' + esc(sab.dur) + '</span>' +
          '</div>' +
        '</div>';
      }}
      if (hasDuplex) {{
        const dc = stage.duplex_card;
        const dm = items.find(m => m.name === dc.model);
        ah += '<div class="ab-card">' +
          '<div class="cmp-panel-hdr"><h3 style="display:inline-flex;align-items:center;gap:7px"><span class="rl-dot" style="background:' + dm.color + '"></span>' + esc(dc.title) + '</h3><span class="cmp-kicker">59 ms full-duplex</span></div>' +
          '<p class="ab-res">' + esc(dc.hint) + '</p>' +
          '<div class="cmp-aud-row" id="cmp-duplex-row" data-dur="' + esc(dc.dur) + '">' +
            '<audio preload="metadata" src="' + esc(dc.url) + '"></audio>' +
            '<button type="button" class="cmp-play-btn" style="background:' + dm.color + '" aria-label="Play duplex call">' + PLAY_SVG + '</button>' +
            '<div class="cmp-aud-mid">' +
              '<div class="cmp-aud-title" style="cursor:pointer">Caller -> EdgeIn-2B Direct Reply (59.2 ms start)</div>' +
              '<div class="cmp-scrub" role="slider" aria-label="Seek audio"><div class="cmp-scrub-fill" style="background:' + dm.color + '"></div></div>' +
            '</div>' +
            '<span class="cmp-aud-time">0:00 / ' + esc(dc.dur) + '</span>' +
          '</div>' +
          '<div class="diar-turns">' + dc.turns.map((t, ti) =>
            '<div class="diar-row" data-start="' + t.start + '" data-end="' + t.end + '">' +
              '<span class="diar-spk" style="background:' + (ti === 0 ? '#9fb3d1' : dm.color) + '">' + esc(ti === 0 ? 'Caller' : 'EdgeIn') + '</span>' +
              '<span class="diar-txt">' + esc(t.text) + '</span>' +
            '</div>'
          ).join("") + '</div>' +
        '</div>';
      }}
      audBox.innerHTML = ah;
      const ab48 = document.getElementById("cmp-48k-ab");
      if (ab48) wireSyncedAB(ab48, ab48.querySelector(".cmp-aud-row"), ".ab-btn");
      const dupRow = document.getElementById("cmp-duplex-row");
      if (dupRow) {{
        const dupTurns = dupRow.parentElement.querySelectorAll(".diar-row");
        wireAudRow(dupRow, (t, playing) => {{
          dupTurns.forEach(tr => tr.classList.toggle("lit", playing && t >= +tr.dataset.start && t <= +tr.dataset.end));
        }});
      }}

    }} else if (pt === "paired_clean_ab" && stage.paired_ab) {{
      let ah = '<div class="cmp-panel-hdr"><h3>Live Before -> After Per Room Problem</h3><span class="cmp-kicker">Click mid-play to compare</span></div>';
      ah += items.map(m => {{
        const p = stage.paired_ab[m.name];
        if (!p) return "";
        return '<div class="ab-card cmp-clean-card">' +
          '<div class="ab-prob"><span class="rl-dot" style="background:' + m.color + '"></span>' + esc(m.short || m.name) + ' solves: ' + esc(p.problem) + '</div>' +
          '<p class="ab-res">' + esc(p.result) + '</p>' +
          '<div class="ab-pills">' +
            '<button type="button" class="ab-btn" data-before="1" data-url="' + esc(p.before_url) + '" data-label="' + esc(p.before_label) + '">' + esc(p.before_label) + '</button>' +
            '<button type="button" class="ab-btn on" data-before="0" data-url="' + esc(p.after_url) + '" data-label="' + esc(p.after_label) + '">' + esc(p.after_label) + '</button>' +
          '</div>' +
          '<div class="cmp-aud-row" data-dur="' + esc(p.dur) + '">' +
            '<audio preload="metadata" src="' + esc(p.after_url) + '"></audio>' +
            '<button type="button" class="cmp-play-btn" style="background:' + m.color + '" aria-label="Play ' + esc(m.short || m.name) + '">' + PLAY_SVG + '</button>' +
            '<div class="cmp-aud-mid">' +
              '<div class="cmp-aud-title" style="cursor:pointer">' + esc(p.after_label) + '</div>' +
              '<div class="cmp-scrub" role="slider" aria-label="Seek audio"><div class="cmp-scrub-fill" style="background:' + m.color + '"></div></div>' +
            '</div>' +
            '<span class="cmp-aud-time">0:00 / ' + esc(p.dur) + '</span>' +
          '</div>' +
        '</div>';
      }}).join("");
      audBox.innerHTML = ah;
      audBox.querySelectorAll(".cmp-clean-card").forEach(card => wireSyncedAB(card, card.querySelector(".cmp-aud-row"), ".ab-btn"));

    }} else if (pt === "room_scenarios" && stage.scenarios) {{
      let ah = '<div class="cmp-panel-hdr"><h3>What each engine does in a real room</h3><span class="cmp-kicker">0 MiB GPU · CPU stress tests</span></div>';
      ah += items.map(m => {{
        const sc = stage.scenarios[m.name];
        if (!sc) return "";
        return '<div class="sc-card">' +
          '<div class="sc-job"><span class="rl-dot" style="background:' + m.color + '"></span>' + esc(m.short || m.name) + ': ' + esc(sc.job) + '</div>' +
          '<p class="sc-why">' + esc(sc.what_breaks) + '</p>' +
          '<div class="sc-chips">' + sc.metrics.map(mt =>
            '<span class="sc-chip ' + (mt.good ? 'good' : 'bad') + '">' + esc(mt.k) + ': ' + esc(mt.v) + '</span>'
          ).join("") + '</div>' +
        '</div>';
      }}).join("");
      audBox.innerHTML = ah;

    }} else if (pt === "voice_id_and_diarize") {{
      let ah = '<div class="cmp-panel-hdr"><h3>What each engine outputs</h3><span class="cmp-kicker">Pair both for named meetings</span></div>';
      const idd = stage.identity_demo;
      const did = stage.diarize_demo;
      if (idd && items.some(m => m.name === idd.model)) {{
        const im = items.find(m => m.name === idd.model);
        ah += '<div class="sc-card">' +
          '<div class="sc-job"><span class="rl-dot" style="background:' + im.color + '"></span>' + esc(im.short || im.name) + ': ' + esc(idd.job) + '</div>' +
          '<p class="sc-why">' + esc(idd.note) + '</p>' +
          '<div style="display:flex;flex-direction:column;gap:7px;margin-top:4px">' + idd.bars.map(b =>
            '<div class="id-meter-row">' +
              '<span class="id-lbl">' + esc(b.label) + '</span>' +
              '<div class="id-bg"><div class="id-fill" style="width:' + Math.round(b.score * 100) + '%;background:' + (b.pass ? '#34d399' : '#ff7a6b') + '"></div></div>' +
              '<span class="id-tag" style="color:' + (b.pass ? '#7ce8ad' : '#ff9c8e') + '">' + esc(b.tag) + '</span>' +
            '</div>'
          ).join("") + '</div>' +
        '</div>';
      }}
      if (did && items.some(m => m.name === did.model)) {{
        const dm = items.find(m => m.name === did.model);
        ah += '<div class="ab-card">' +
          '<div class="ab-prob"><span class="rl-dot" style="background:' + dm.color + '"></span>' + esc(dm.short || dm.name) + ': ' + esc(did.job) + '</div>' +
          '<p class="ab-res">' + esc(did.note) + '</p>' +
          '<div class="cmp-aud-row" id="cmp-diar-row" data-dur="' + esc(did.dur) + '">' +
            '<audio preload="metadata" src="' + esc(did.url) + '"></audio>' +
            '<button type="button" class="cmp-play-btn" style="background:' + dm.color + '" aria-label="Play 3-speaker meeting">' + PLAY_SVG + '</button>' +
            '<div class="cmp-aud-mid">' +
              '<div class="cmp-aud-title" style="cursor:pointer">Play 3-Speaker AMI Meeting (69 ms diarization)</div>' +
              '<div class="cmp-scrub" role="slider" aria-label="Seek audio"><div class="cmp-scrub-fill" style="background:' + dm.color + '"></div></div>' +
            '</div>' +
            '<span class="cmp-aud-time">0:00 / ' + esc(did.dur) + '</span>' +
          '</div>' +
          '<div class="diar-turns" id="cmp-diar-turns">' + did.turns.map(tr =>
            '<button type="button" class="diar-row" data-start="' + tr.start + '" data-end="' + tr.end + '">' +
              '<span class="diar-spk" style="background:' + tr.col + '">' + esc(tr.spk) + '</span>' +
              '<span class="diar-txt">' + esc(tr.text) + '</span>' +
            '</button>'
          ).join("") + '</div>' +
        '</div>';
      }}
      audBox.innerHTML = ah;
      const dRow = document.getElementById("cmp-diar-row");
      if (dRow) {{
        const turns = document.querySelectorAll("#cmp-diar-turns .diar-row");
        const {{ el, syncRow }} = wireAudRow(dRow, (t, playing) => {{
          turns.forEach(tr => tr.classList.toggle("lit", playing && t >= +tr.dataset.start && t <= +tr.dataset.end));
        }});
        turns.forEach(tr => tr.addEventListener("click", () => {{
          stopAllCmpAudio(el);
          const go = () => {{ el.currentTime = +tr.dataset.start; el.play().catch(() => {{}}); syncRow(); }};
          if (isFinite(el.duration) && el.duration > 0) go();
          else {{ el.addEventListener("loadedmetadata", go, {{ once: true }}); el.load(); }}
        }}));
      }}
    }}

    // Shaded metric-by-metric table
    const minDisk = Math.min(...items.map(m => m.disk_mib));
    const maxSpeed = Math.max(...items.map(m => m.speed_xrt));
    const maxLangs = Math.max(...items.map(m => m.langs_num));
    const langSet = new Set(items.map(m => m.langs_num));
    const diskGap = fmtGapRatio(items.map(m => m.disk_mib), true, "MiB");
    const speedGap = fmtGapRatio(items.map(m => m.speed_xrt), false, "x RT");
    const langGap = items.length > 1 && langSet.size > 1
      ? (Math.max(...items.map(m => m.langs_num)) + " vs " + Math.min(...items.map(m => m.langs_num)))
      : "Same";

    let th = '<thead><tr><th>Metric</th>' +
      items.map(m => '<th><span class="th-dot" style="background:' + m.color + '"></span>' + esc(m.short || m.name) + '</th>').join("") +
      '<th>Gap</th></tr></thead><tbody>';

    // Disk size row
    th += '<tr><td>Disk Size</td>' + items.map(m => {{
      const win = items.length > 1 && m.disk_mib === minDisk;
      return '<td class="mono' + (win ? ' best' : '') + '">' + esc(m.disk_display) + (win ? '<span class="best-pill">Smallest</span>' : '') +
        '<div class="cell-meter"><i style="width:' + (m.scores.footprint || 50) + '%;background:' + m.color + '"></i></div></td>';
    }}).join("") + '<td class="gap-col">' + esc(diskGap) + '</td></tr>';

    // Speed row
    th += '<tr><td>Speed (' + esc(D.ver) + ')</td>' + items.map(m => {{
      const win = items.length > 1 && m.speed_xrt === maxSpeed;
      return '<td class="mono' + (win ? ' best' : '') + '">' + esc(m.speed_display) + (win ? '<span class="best-pill">Fastest</span>' : '') +
        '<div class="cell-meter"><i style="width:' + (m.scores.speed || 50) + '%;background:' + m.color + '"></i></div></td>';
    }}).join("") + '<td class="gap-col">' + esc(speedGap) + '</td></tr>';

    // Languages row
    th += '<tr><td>Languages</td>' + items.map(m => {{
      const win = items.length > 1 && langSet.size > 1 && m.langs_num === maxLangs;
      return '<td' + (win ? ' class="best"' : '') + '>' + esc(m.langs_display) + (win ? '<span class="best-pill">Broadest</span>' : '') + '</td>';
    }}).join("") + '<td class="gap-col">' + esc(langGap) + '</td></tr>';

    // Hardware row
    th += '<tr><td>Hardware</td>' + items.map(m => {{
      const cpuWin = items.length > 1 && m.scores.cpu_ease === 100 && items.some(x => x.scores.cpu_ease < 100);
      return '<td' + (cpuWin ? ' class="best"' : '') + '>' + esc(m.gpu_display) + (cpuWin ? '<span class="best-pill">0 GPU</span>' : '') + '</td>';
    }}).join("") + '<td class="gap-col">' + (items.some(x => x.scores.cpu_ease === 100) ? '0 MiB GPU opt.' : 'GPU / Hybrid') + '</td></tr>';

    // License row
    th += '<tr><td>License</td>' + items.map(m =>
      '<td><span class="tag tag-dim">' + esc(m.raw.license || "Apache-2.0") + '</span></td>'
    ).join("") + '<td class="gap-col">-</td></tr>';

    // Key capability row
    th += '<tr><td>Primary Role</td>' + items.map(m =>
      '<td>' + esc(m.key_skill) + '</td>'
    ).join("") + '<td class="gap-col">-</td></tr>';

    // Measured before -> after row
    th += '<tr><td>Before -&gt; Now</td>' + items.map(m =>
      '<td style="font-size:12.5px;color:var(--muted)">' + esc(m.raw.before_after || "-") + '</td>'
    ).join("") + '<td class="gap-col">-</td></tr>';

    th += '</tbody>';
    document.getElementById("cmp-table").innerHTML = th;

    // Strengths & Trade-offs Cards
    document.getElementById("cmp-cards").innerHTML = items.map(m => {{
      const cmd = m.raw.cmd || "";
      return '<article class="cmp-card" style="border-top-color:' + m.color + '">' +
        '<div class="cmp-card-head"><h4>' + esc(m.name) + '</h4><span class="tag tag-dim">' + esc(m.raw.license || "") + '</span></div>' +
        '<div class="cmp-card-sub">' + esc(m.disk_display) + ' · ' + esc(m.speed_display) + '</div>' +
        '<ul class="cmp-list">' +
          (m.strengths || []).map(s => '<li class="pos"><span class="cm-mark">+</span><span>' + esc(s) + '</span></li>').join("") +
          (m.tradeoffs || []).map(t => '<li class="neg"><span class="cm-mark">-</span><span>' + esc(t) + '</span></li>').join("") +
        '</ul>' +
        (cmd ? '<div class="cmp-cmd-foot"><code>' + esc(cmd) + '</code><button type="button" class="cmp-copy-sm" data-cmd="' + esc(cmd) + '">Copy</button></div>' : '') +
      '</article>';
    }}).join("");
    document.querySelectorAll(".cmp-copy-sm").forEach(btn => btn.addEventListener("click", () => copyText(btn.dataset.cmd || "", btn)));
  }}
  renderCompare();

  let activeStage = "all";
  let query = "";

  const shortStage = {{
    "clean-mic": "1. Clean Mic",
    "wake-turn": "2. Wake & Turn",
    "stt": "3. Speech-to-Text",
    "speaker-id": "4. Voice ID & Diarize",
    "tts": "5. Speech & Cloning",
    "studio-48k": "6. 48 kHz & Duplex"
  }};

  function renderPipe() {{
    const total = D.stages.reduce((a, s) => a + s.items.length, 0);
    document.getElementById("stage-pills").innerHTML =
      '<button type="button" class="pill' + (activeStage === "all" ? ' active' : '') + '" data-st="all">All (' + total + ')</button>' +
      D.stages.map(st =>
        '<button type="button" class="pill' + (activeStage === st.id ? ' active' : '') + '" data-st="' + esc(st.id) + '">' + esc(shortStage[st.id] || st.id) + '</button>'
      ).join("");
    document.querySelectorAll("#stage-pills .pill").forEach(b => {{
      b.addEventListener("click", () => {{ activeStage = b.dataset.st; renderAll(); }});
    }});
  }}

  function renderModels() {{
    const q = query.trim().toLowerCase();
    const rows = [];
    D.stages.forEach(st => {{
      if (activeStage !== "all" && st.id !== activeStage) return;
      st.items.forEach(it => {{
        const hay = (it.name + " " + it.best_for + " " + it.languages + " " + it.speed_v073 + " " + st.title).toLowerCase();
        if (q && !hay.includes(q)) return;
        rows.push({{ st, it }});
      }});
    }});

    const list = document.getElementById("model-list");
    if (!rows.length) {{
      list.innerHTML = '<div style="padding:26px 8px;color:var(--muted)">No matching models for "' + esc(query) + '".</div>';
      return;
    }}
    list.innerHTML = rows.map(({{ st, it }}, idx) =>
      '<div class="m-row" data-idx="' + idx + '">' +
        '<button type="button" class="m-head" aria-expanded="false">' +
          '<div>' +
            '<div class="m-name">' + esc(it.name) + ' <span class="tag tag-ok">Verified ' + esc(it.verified_release || D.ver) + '</span> <span class="tag tag-dim">' + esc(it.license || "") + '</span></div>' +
            '<div class="m-best">' + esc(it.best_for) + '</div>' +
          '</div>' +
          '<div class="m-size">' + esc(it.size) + '<div style="color:var(--dim);font-size:11.5px;margin-top:2px">' + esc(it.languages) + '</div></div>' +
          '<div class="m-speed">' + esc(it.speed_v073) + (it.delta_v073 ? '<span class="m-delta">' + esc(it.delta_v073) + '</span>' : '') + '</div>' +
          '<span class="m-chev">Details &#9662;</span>' +
        '</button>' +
        '<div class="m-body">' +
          '<div class="m-grid">' +
            '<div class="m-col"><small>What we engineered</small><p>' + esc(it.what_we_did) + '</p></div>' +
            '<div class="m-col"><small>Measured Before -> After</small><p>' + esc(it.before_after) + '</p></div>' +
            '<div class="m-col"><small>Tradeoffs / Ruled out</small><p>' + esc(it.ruled_out) + '</p></div>' +
          '</div>' +
          '<div class="m-foot">' +
            '<code>' + esc(it.cmd) + '</code>' +
            '<div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap">' +
              '<button type="button" class="cmp-copy-sm m-jump-cmp" data-st="' + esc(st.id) + '" data-m="' + esc(it.name) + '">Compare in stage &uarr;</button>' +
              '<a class="text-link" href="https://huggingface.co/' + esc(it.hf_repo) + '" target="_blank" rel="noopener">HuggingFace: ' + esc(it.hf_repo) + ' &rarr;</a>' +
            '</div>' +
          '</div>' +
        '</div>' +
      '</div>'
    ).join("");
    list.querySelectorAll(".m-head").forEach(btn => {{
      btn.addEventListener("click", () => {{
        const row = btn.closest(".m-row");
        const open = row.classList.toggle("open");
        btn.setAttribute("aria-expanded", open ? "true" : "false");
        btn.querySelector(".m-chev").innerHTML = open ? "Hide &#9652;" : "Details &#9662;";
      }});
    }});
    list.querySelectorAll(".m-jump-cmp").forEach(btn => {{
      btn.addEventListener("click", () => {{
        if (!CMP) return;
        const idx = CMP.stages.findIndex(s => s.id === btn.dataset.st);
        if (idx === -1) return;
        stopAllCmpAudio();
        cmpStageIdx = idx;
        const st = CMP.stages[idx];
        const target = btn.dataset.m;
        const defs = [...st.default_models];
        cmpSelected = defs.includes(target) ? defs : [target, ...defs.filter(x => x !== target)];
        renderCompare();
        document.getElementById("compare").scrollIntoView({{ behavior: "smooth" }});
      }});
    }});
  }}

  // Base vs v0.7.3 Pillar Comparison Bars
  let bmPillar = "speed";
  function renderBmPillar() {{
    const p = D.pillars[bmPillar];
    document.getElementById("bm-pillar-sub").textContent = p.subtitle;
    document.querySelectorAll("#bm-pillar-tabs .pill").forEach(b => b.classList.toggle("active", b.dataset.p === bmPillar));
    const el = document.getElementById("bm-pillar-bars");
    el.innerHTML = p.items.map(it =>
      '<div class="bar-row">' +
        '<div class="br-name">' + esc(it.label) + '</div>' +
        '<div class="br-tracks">' +
          '<div class="br-line"><span class="br-tag">Before</span><div class="track-bg"><div class="track-fill base" data-w="' + it.base_pct + '"></div></div><span class="br-val">' + esc(it.base) + '</span></div>' +
          '<div class="br-line"><span class="br-tag now">' + esc(D.ver) + '</span><div class="track-bg"><div class="track-fill now" data-w="' + it.now_pct + '"></div></div><span class="br-val now">' + esc(it.now) + '</span></div>' +
        '</div>' +
        '<div class="br-delta">' + esc(it.delta) + '</div>' +
      '</div>'
    ).join("");
    requestAnimationFrame(() => requestAnimationFrame(() => {{
      el.querySelectorAll(".track-fill").forEach(f => {{ f.style.width = f.dataset.w + "%"; }});
    }}));
  }}
  document.querySelectorAll("#bm-pillar-tabs .pill").forEach(b => b.addEventListener("click", () => {{ bmPillar = b.dataset.p; renderBmPillar(); }}));
  renderBmPillar();

  function renderAll() {{ renderPipe(); renderModels(); }}
  document.getElementById("m-search").addEventListener("input", e => {{ query = e.target.value; renderModels(); }});
  renderAll();

  document.getElementById("gate-tbody").innerHTML = D.gates.map(g =>
    '<tr>' +
      '<td>' + esc(g.model) + '</td>' +
      '<td class="mono" style="font-size:12.5px">' + esc(g.dtype) + '</td>' +
      '<td class="mono" style="white-space:nowrap">' + esc(g.disk_mib) + ' MiB</td>' +
      '<td class="mono" style="font-size:12.5px">' + esc(g.head_or_vocoder_dtype) + '</td>' +
      '<td>' + esc(g.measured_gate) + '</td>' +
    '</tr>'
  ).join("");

  document.getElementById("ro-list").innerHTML = D.ruled_out.map(r =>
    '<div class="ro-item">' +
      '<div><span class="ro-lbl">Rejected</span><div class="ro-drop">' + esc(r.dropped) + '</div><div class="ro-why">' + esc(r.why) + '</div></div>' +
      '<div><span class="ro-lbl">Measured Evidence</span><div class="ro-meas">' + esc(r.measured) + '</div></div>' +
      '<div><span class="ro-lbl">Replaced With</span><div class="ro-rep">' + esc(r.replaced_by) + '</div></div>' +
    '</div>'
  ).join("");

  // Full Platform Capabilities Ledger
  const groups = ["All", "Speaking & Voices", "Listening & Dictation", "Room & Hardware", "Agents & Automation"];
  let capGrp = "All";
  function renderCaps() {{
    document.getElementById("cap-pills").innerHTML = groups.map(g => {{
      const cnt = g === "All" ? D.capabilities.length : D.capabilities.filter(c => c.group === g).length;
      return '<button type="button" class="sub-pill' + (capGrp === g ? ' active' : '') + '" data-g="' + esc(g) + '">' + esc(g) + ' (' + cnt + ')</button>';
    }}).join("");
    document.querySelectorAll("#cap-pills .sub-pill").forEach(b => b.addEventListener("click", () => {{ capGrp = b.dataset.g; renderCaps(); }}));
    const items = capGrp === "All" ? D.capabilities : D.capabilities.filter(c => c.group === capGrp);
    const list = document.getElementById("cap-list");
    list.innerHTML = items.map(c =>
      '<div class="m-row">' +
        '<button type="button" class="m-head" aria-expanded="false">' +
          '<div>' +
            '<div class="m-name"><span>' + esc(c.name) + '</span><span style="display:inline-flex;gap:6px;flex-shrink:0"><span class="tag tag-ok">' + esc(c.verified) + '</span><span class="tag tag-dim">since ' + esc(c.since) + '</span></span></div>' +
            '<div class="m-best">' + esc(c.human) + '</div>' +
          '</div>' +
          '<div class="m-size">' + esc(c.group) + '</div>' +
          '<div class="m-speed" style="font-weight:500;color:var(--text)">' + esc(c.hardware) + '</div>' +
          '<span class="m-chev">Config &#9662;</span>' +
        '</button>' +
        '<div class="m-body">' +
          '<div class="m-foot" style="border-top:0;margin-top:8px;padding-top:4px">' +
            '<code>' + esc(c.how) + '</code>' +
            (c.routes && c.routes.length ? '<span style="color:var(--muted)">Routes: ' + esc(c.routes.join(", ")) + '</span>' : '') +
          '</div>' +
        '</div>' +
      '</div>'
    ).join("");
    list.querySelectorAll(".m-head").forEach(btn => {{
      btn.addEventListener("click", () => {{
        const row = btn.closest(".m-row");
        const open = row.classList.toggle("open");
        btn.setAttribute("aria-expanded", open ? "true" : "false");
        btn.querySelector(".m-chev").innerHTML = open ? "Hide &#9652;" : "Config &#9662;";
      }});
    }});
  }}
  renderCaps();

  // Tabbed Engineering Reference panel (supports direct #capabilities / #parity-gates / #ruled-out links)
  function setRefTab(tab) {{
    document.querySelectorAll("#ref-tabs .ref-tab").forEach(b => {{
      const on = b.dataset.tab === tab;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    }});
    ["capabilities", "parity-gates", "ruled-out"].forEach(k => {{
      const el = document.getElementById("pane-" + k);
      if (el) el.style.display = (k === tab) ? "block" : "none";
    }});
  }}
  document.querySelectorAll("#ref-tabs .ref-tab").forEach(b => b.addEventListener("click", () => setRefTab(b.dataset.tab)));
  const initHash = (location.hash || "").replace(/^#/, "");
  if (["capabilities", "parity-gates", "ruled-out"].includes(initHash)) setRefTab(initHash);
}})();
"""

    return render_shell(
        active_room="benchmarks",
        title=f"Models & Benchmarks | llama-voice.cpp {ver} by Arifi Labs",
        description=f"All {eng_total} neural audio models and {dsp_total} zero-VRAM CPU DSPs verified on {ver}, with interactive side-by-side comparison, quantization parity gates, and ruled-out engineering benchmarks.",
        canonical_path="benchmarks.html",
        catalog=catalog,
        extra_css=extra_css,
        body_html=body_html,
        script_js=script_js,
    )


def _count_catalog_audio_clips(catalog: dict) -> int:
    seen = set()
    def walk(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                if isinstance(v, str) and (".wav" in v or ".flac" in v or ".mp3" in v) and not v.startswith("http"):
                    seen.add(v.split("?")[0])
                else:
                    walk(v)
        elif isinstance(obj, list):
            for it in obj:
                walk(it)
    walk(catalog.get("hero_demo"))
    walk(catalog.get("workflows"))
    walk(catalog.get("audio_categories"))
    walk(catalog.get("model_compare"))
    return len(seen)


def build_releases(catalog: dict, scorecard: dict, releases: dict) -> str:
    ver = catalog["current_release"]
    eng_total = scorecard["engines_total"]
    dsp_total = scorecard["dsp_stages_total"]
    ctest_total = scorecard["agnosticism_and_tests"]["ctest_total"]
    total_clips = _count_catalog_audio_clips(catalog)
    total_wins = sum(len(r["items"]) for r in releases["releases"])
    p_cnt = {"speed": 0, "footprint": 0, "reliability": 0, "capability": 0}
    for r in releases["releases"]:
        for it in r["items"]:
            p_cnt[it["pillar"]] = p_cnt.get(it["pillar"], 0) + 1
    payload = {
        "ver": ver,
        "releases": releases["releases"],
        "series": releases["historical_series"],
    }
    pjson = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    extra_css = """
.tr-kpis {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 18px;
}
.tr-kpi {
  background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
  padding: 15px 16px; min-width: 0; display: flex; flex-direction: column; gap: 4px;
}
.tr-kpi small { font: 700 11px/1.2 var(--mono); color: var(--dim); text-transform: uppercase; letter-spacing: 0.03em; }
.tr-kpi strong { font: 800 20px/1.2 var(--mono); color: var(--ink); letter-spacing: -0.02em; }
.tr-kpi strong span { color: var(--accent); }
.tr-kpi p { margin: 2px 0 0; font-size: 12.2px; line-height: 1.4; color: var(--muted); }

.chart-box {
  background: var(--surface); border: 1px solid var(--line-strong); border-radius: 16px; overflow: hidden;
}
.chart-top {
  padding: 15px 20px; background: var(--surface-3); border-bottom: 1px solid var(--line);
  display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap;
}
.chart-body { padding: 18px 20px; display: flex; flex-direction: column; gap: 10px; }

.tl-row {
  width: 100%; text-align: left; display: grid;
  grid-template-columns: 76px minmax(0, 1.1fr) minmax(0, 1.55fr) auto;
  gap: 14px; align-items: center; padding: 9px 11px; border-radius: 10px;
  background: rgba(255,255,255,0.015); border: 1px solid transparent; transition: all 140ms ease;
}
.tl-row:hover { border-color: var(--line-strong); background: rgba(255,255,255,0.035); }
.tl-row.latest { border-color: var(--accent-border); background: rgba(255, 122, 26, 0.06); }
.tl-ver { font: 700 13.5px/1.1 var(--mono); color: var(--ink); }
.tl-ver small { display: block; font-size: 10.5px; font-weight: 500; color: var(--dim); margin-top: 3px; }
.tl-row.latest .tl-ver { color: var(--accent); }
.tl-bar-wrap { display: flex; align-items: center; gap: 10px; min-width: 0; }
.ch-bg { flex: 1; height: 14px; border-radius: 999px; background: #0d111a; border: 1px solid #2b354b; overflow: hidden; }
.ch-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #6e86aa, #8ea8ce); width: 0%; transition: width 700ms var(--ease-out); }
.ch-fill.latest { background: linear-gradient(90deg, #f26c0c, #ff923c); }
.tl-cnt { font: 700 12px/1 var(--mono); color: #cfdcf0; white-space: nowrap; min-width: 118px; text-align: right; }
.tl-row.latest .tl-cnt { color: var(--accent); }
.tl-hl { font-size: 12.8px; line-height: 1.45; color: var(--text); }
.tl-jump {
  font: 700 11.5px/1 var(--mono); color: var(--text); background: var(--surface-2);
  border: 1px solid var(--line-strong); padding: 6px 10px; border-radius: 8px; white-space: nowrap;
  transition: border-color 140ms ease, color 140ms ease, background-color 140ms ease;
}
.tl-row:hover .tl-jump { border-color: var(--accent-border); color: var(--ink); background: var(--accent-soft); }

.ms-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
.ms-card {
  background: var(--surface-3); border: 1px solid var(--line); border-radius: 12px;
  padding: 14px 16px; display: flex; flex-direction: column; gap: 9px; min-width: 0;
}
.ms-head { display: flex; align-items: baseline; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
.ms-head h4 { margin: 0; font-size: 14px; font-weight: 700; color: var(--ink); }
.ms-delta { font: 700 12.5px/1 var(--mono); color: var(--accent); }
.ms-step { display: grid; grid-template-columns: 62px minmax(0, 1fr) auto; gap: 10px; align-items: center; }
.ms-ver { font: 700 12px/1 var(--mono); color: #9fb3d1; }
.ms-ver.latest { color: var(--accent); }
.ms-val { font: 700 12px/1 var(--mono); color: #cfdcf0; white-space: nowrap; }
.ms-val.latest { color: #ffffff; }
.ms-note { margin: 0; font-size: 12px; color: var(--muted); line-height: 1.4; }

.cmp-bar {
  display: flex; align-items: center; gap: 12px; flex-wrap: wrap;
  padding: 14px 16px; border-radius: 12px; background: var(--surface); border: 1px solid var(--line-strong);
  margin-bottom: 20px;
}
.cmp-bar label { font: 700 11.5px/1 var(--mono); color: var(--dim); text-transform: uppercase; }
.cmp-sel {
  background: var(--surface-3); color: var(--ink); border: 1px solid var(--line-strong);
  border-radius: 8px; padding: 7px 10px; font: 700 13px/1.2 var(--mono);
}
.cmp-summary { margin-left: auto; font: 600 12.5px/1.3 var(--mono); color: var(--muted); white-space: nowrap; }
.cmp-summary b { color: var(--ink); }

.rel-section { margin-bottom: 34px; scroll-margin-top: 120px; }
.rel-head {
  display: flex; align-items: baseline; justify-content: space-between; gap: 14px; flex-wrap: wrap;
  padding-bottom: 10px; border-bottom: 1px solid var(--line-strong); margin-bottom: 10px;
}
.rel-ver { font: 800 22px/1.1 var(--mono); color: var(--ink); display: inline-flex; align-items: center; gap: 10px; }
.rel-date { font: 600 12.5px/1 var(--mono); color: var(--dim); }
.rel-note { margin: 0 0 14px; font-size: 14.5px; color: var(--muted); max-width: 78ch; }

.hl-list { display: flex; flex-direction: column; }
.hl-row { border-bottom: 1px solid var(--line); }
.hl-btn {
  width: 100%; text-align: left; padding: 14px 6px;
  display: grid; grid-template-columns: 78px minmax(0, 1fr) auto auto; gap: 14px; align-items: center;
}
.hl-btn:hover { background: rgba(255, 255, 255, 0.02); }
.hl-title { font-size: 15px; font-weight: 700; color: var(--ink); }
.hl-sub { font-size: 13px; color: var(--muted); margin-top: 2px; }
.hl-gain { font: 700 13px/1.2 var(--mono); color: var(--accent); text-align: right; white-space: nowrap; }
.hl-tog {
  display: inline-flex; align-items: center; gap: 5px;
  font: 700 12px/1 var(--mono); color: var(--text); background: var(--surface-2);
  padding: 6px 11px; border-radius: 8px; border: 1px solid var(--line-strong); white-space: nowrap;
  transition: border-color 140ms ease, color 140ms ease, background-color 140ms ease;
}
.hl-btn:hover .hl-tog { border-color: var(--accent-border); color: var(--ink); background: var(--accent-soft); }
.hl-detail {
  display: none; padding: 12px 14px 16px; background: var(--surface-3); border-top: 1px solid #181c28;
}
.hl-row.open .hl-detail { display: block; }
.hl-ba { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 12px; }
.hl-box { padding: 11px 13px; border-radius: 10px; background: var(--surface); border: 1px solid var(--line); }
.hl-box small { display: block; font: 700 10.5px/1 var(--mono); color: var(--dim); text-transform: uppercase; margin-bottom: 5px; }
.hl-box p { margin: 0; font-size: 13px; color: var(--text); line-height: 1.5; }
.hl-eng { font: 500 12px/1.6 var(--mono); color: var(--muted); display: flex; flex-wrap: wrap; gap: 6px 18px; }
.hl-eng b { color: var(--ink); }

  @media (max-width: 900px) {
  .pick-grid { grid-template-columns: 1fr; }
  .tr-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .ms-grid { grid-template-columns: 1fr; }
  .tl-row { grid-template-columns: 72px minmax(0, 1fr); gap: 8px; }
  .tl-hl, .tl-jump { grid-column: 1 / -1; }
}
@media (max-width: 760px) {
  .tr-kpis { grid-template-columns: 1fr; }
  .hl-btn { grid-template-columns: auto minmax(0, 1fr); gap: 8px; }
  .hl-gain { text-align: left; }
  .hl-ba { grid-template-columns: 1fr; }
  .cmp-summary { margin-left: 0; }
}
"""

    body_html = f"""
  <section class="band page-head">
    <div class="wrap">
      <div class="ph-row">
        <div class="ph-main">
          <h1>What got better from v0.1 to {ver}.</h1>
          <p class="lead">See how voice speed, noisy-room reliability, and language support improved across {len(releases['releases'])} releases, or click any update for full engineering details and commits.</p>
        </div>
        <nav class="jump-row" aria-label="Jump to section">
          <a class="jump-chip" href="#trends">{len(releases['releases'])}-Release Growth</a>
          <a class="jump-chip" href="#changelog">Version Comparator</a>
        </nav>
      </div>
    </div>
  </section>

  <section class="band" id="trends">
    <div class="wrap">
      <h2>How llama-voice.cpp evolved (v0.1.0 to {ver})</h2>
      <p class="sec-sub">Cumulative growth across all {len(releases['releases'])} releases on identical AMD Radeon 780M hardware.</p>

      <div class="tr-kpis">
        <div class="tr-kpi">
          <small>Shipped Models</small>
          <strong>5 -&gt; <span>{eng_total} + {dsp_total} DSP</span></strong>
          <p>Grew from 5 initial engines in v0.1.0 to {eng_total} neural models + {dsp_total} zero-VRAM CPU filters.</p>
        </div>
        <div class="tr-kpi">
          <small>Languages Reached</small>
          <strong>7 -&gt; <span>600+ langs</span></strong>
          <p>Reverb (7) -&gt; Whisper (99) -&gt; OmniVoice zero-shot cloning across 600+ languages.</p>
        </div>
        <div class="tr-kpi">
          <small>Automated Tests</small>
          <strong>0 -&gt; <span>{ctest_total} / {ctest_total}</span></strong>
          <p>Native + portable x86-64-v3 ctests, 7-gate scorecard, and {total_clips}-clip audio QA.</p>
        </div>
        <div class="tr-kpi">
          <small>Shipped Improvements</small>
          <strong><span>{total_wins}</span> tracked changes</strong>
          <p>{p_cnt['speed']} faster, {p_cnt['footprint']} smaller, {p_cnt['reliability']} fixes, and {p_cnt['capability']} new features across {len(releases['releases'])} releases.</p>
        </div>
      </div>

      <div class="chart-box">
        <div class="chart-top">
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
            <strong style="font-size:14px;color:var(--ink)">All {len(releases['releases'])} Releases (v0.1.0 -&gt; {ver})</strong>
            <span style="font-size:12.5px;color:var(--muted)">Cumulative tracked changes per release. Click any row to jump below.</span>
          </div>
          <a class="text-link" href="benchmarks.html#measured" style="font-size:13px">Per-model Before vs. Now bars &rarr;</a>
        </div>
        <div class="chart-body" id="tr-bars"></div>
      </div>
    </div>
  </section>

  <section class="band" id="changelog">
    <div class="wrap">
      <h2>Compare versions &amp; changelog</h2>
      <p class="sec-sub">Pick any starting and ending release, or filter by Speed, Footprint, Fixes, and New Features. Click any item for technical details and commits.</p>
      <div class="cmp-bar">
        <label for="cmp-from">From</label>
        <select class="cmp-sel" id="cmp-from"></select>
        <label for="cmp-to">To</label>
        <select class="cmp-sel" id="cmp-to"></select>
        <div class="pill-bar" id="pil-filter">
          <button type="button" class="pill active" data-p="all">All</button>
          <button type="button" class="pill" data-p="speed">Faster</button>
          <button type="button" class="pill" data-p="footprint">Smaller</button>
          <button type="button" class="pill" data-p="reliability">Fixed</button>
          <button type="button" class="pill" data-p="capability">New</button>
        </div>
        <div class="cmp-summary" id="cmp-summary"></div>
      </div>
      <div id="rel-list"></div>
    </div>
  </section>
"""

    script_js = f"""
window.__REL_DATA__ = {pjson};
(function() {{
  const D = window.__REL_DATA__;
  const esc = (s) => String(s == null ? "" : s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");

  function renderTimeline() {{
    const wrap = document.getElementById("tr-bars");
    const chron = [...D.releases].reverse();
    let cum = 0;
    const rows = chron.map(r => {{
      cum += r.items.length;
      return {{ rel: r, added: r.items.length, cum }};
    }});
    const maxCum = Math.max(...rows.map(x => x.cum), 1);
    wrap.innerHTML = rows.map((x, i) => {{
      const isLast = i === rows.length - 1;
      const pct = Math.max(8, Math.round((x.cum / maxCum) * 100));
      const hl = (x.rel.note || "").replace(/\\.$/, "");
      return '<button type="button" class="tl-row' + (isLast ? ' latest' : '') + '" data-ver="' + esc(x.rel.version) + '">' +
        '<div class="tl-ver">' + esc(x.rel.version) + '<small>' + esc(x.rel.date) + '</small></div>' +
        '<div class="tl-bar-wrap"><div class="ch-bg"><div class="ch-fill' + (isLast ? ' latest' : '') + '" data-w="' + pct + '"></div></div><span class="tl-cnt">' + x.cum + ' changes (+' + x.added + ')</span></div>' +
        '<div class="tl-hl">' + esc(hl) + '</div>' +
        '<span class="tl-jump">Details &darr;</span>' +
      '</button>';
    }}).join("");
    wrap.querySelectorAll(".tl-row").forEach(btn => btn.addEventListener("click", () => {{
      const target = document.getElementById("rel-" + btn.dataset.ver.replace(/[^a-z0-9]/gi, "-"));
      if (target) target.scrollIntoView({{ behavior: "smooth" }});
    }}));
    requestAnimationFrame(() => requestAnimationFrame(() => {{
      wrap.querySelectorAll(".ch-fill").forEach(el => el.style.width = el.dataset.w + "%");
    }}));
  }}
  renderTimeline();

  // Releases are newest-first in D.releases
  const rels = D.releases;
  const fromSel = document.getElementById("cmp-from");
  const toSel = document.getElementById("cmp-to");
  const oldestFirst = [...rels].reverse();
  fromSel.innerHTML = oldestFirst.map((r, i) => '<option value="' + esc(r.version) + '"' + (i === 0 ? ' selected' : '') + '>' + esc(r.version) + '</option>').join("");
  toSel.innerHTML = rels.map((r, i) => '<option value="' + esc(r.version) + '"' + (i === 0 ? ' selected' : '') + '>' + esc(r.version) + '</option>').join("");

  let curPillar = "all";
  const kindTag = {{ FASTER: "tag-acc", SMALLER: "tag-blue", FIXED: "tag-ok", NEW: "tag-dim" }};

  function renderLedger(changed) {{
    let idxTo = rels.findIndex(r => r.version === toSel.value);
    let idxFrom = rels.findIndex(r => r.version === fromSel.value);
    if (idxTo < 0) idxTo = 0;
    if (idxFrom < 0) idxFrom = rels.length - 1;
    // rels is newest-first (0 = latest, N-1 = v0.1.0), so valid range has idxFrom >= idxTo
    if (idxFrom < idxTo) {{
      if (changed === "from") {{
        idxTo = idxFrom;
        toSel.value = rels[idxTo].version;
      }} else {{
        idxFrom = idxTo;
        fromSel.value = rels[idxFrom].version;
      }}
    }}
    const lo = idxTo;
    const hi = idxFrom;
    const slice = rels.slice(lo, hi + 1);

    let counts = {{ speed: 0, footprint: 0, reliability: 0, capability: 0 }};
    let html = "";
    slice.forEach(rel => {{
      const items = rel.items.filter(it => {{
        counts[it.pillar] = (counts[it.pillar] || 0) + 1;
        return curPillar === "all" || it.pillar === curPillar;
      }});
      if (!items.length) return;
      const rid = "rel-" + rel.version.replace(/[^a-z0-9]/gi, "-");
      html += '<div class="rel-section" id="' + esc(rid) + '">' +
        '<div class="rel-head">' +
          '<div class="rel-ver">' + esc(rel.version) + (rel.tag ? ' <span class="tag tag-ok">' + esc(rel.tag) + '</span>' : '') + '</div>' +
          '<span class="rel-date">' + esc(rel.date) + '</span>' +
        '</div>' +
        (rel.note ? '<p class="rel-note">' + esc(rel.note) + '</p>' : '') +
        '<div class="hl-list">' + items.map((it, i) => {{
          const eng = it.engineering || {{}};
          return '<div class="hl-row">' +
            '<button type="button" class="hl-btn" aria-expanded="false">' +
              '<span class="tag ' + (kindTag[it.kind] || 'tag-dim') + '">' + esc(it.kind) + '</span>' +
              '<div><div class="hl-title">' + esc(it.title) + '</div><div class="hl-sub">' + esc(it.summary) + '</div></div>' +
              '<span class="hl-gain">' + esc(it.gain) + '</span>' +
              '<span class="hl-tog">Details &#9662;</span>' +
            '</button>' +
            '<div class="hl-detail">' +
              ((it.before || it.after) ?
                '<div class="hl-ba">' +
                  '<div class="hl-box"><small>Before</small><p>' + esc(it.before || it.problem) + '</p></div>' +
                  '<div class="hl-box"><small>After</small><p>' + esc(it.after || it.solution) + '</p></div>' +
                '</div>' : '') +
              '<div class="hl-eng">' +
                (eng.architecture ? '<span><b>How:</b> ' + esc(eng.architecture) + '</span>' : '') +
                (eng.flag ? '<span><b>Flag:</b> ' + esc(eng.flag) + '</span>' : '') +
                (eng.tests ? '<span><b>Verified:</b> ' + esc(eng.tests) + '</span>' : '') +
                (eng.commit ? '<span><b>Commit:</b> ' + esc(eng.commit) + '</span>' : '') +
              '</div>' +
            '</div>' +
          '</div>';
        }}).join("") + '</div></div>';
    }});

    const totalShown = counts.speed + counts.footprint + counts.reliability + counts.capability;
    const pilLabels = {{ all: "All (" + totalShown + ")", speed: "Faster (" + counts.speed + ")", footprint: "Smaller (" + counts.footprint + ")", reliability: "Fixed (" + counts.reliability + ")", capability: "New (" + counts.capability + ")" }};
    document.querySelectorAll("#pil-filter .pill").forEach(b => {{
      if (pilLabels[b.dataset.p]) b.textContent = pilLabels[b.dataset.p];
    }});
    document.getElementById("cmp-summary").innerHTML =
      'Showing <b>' + totalShown + '</b> changes across <b>' + slice.length + '</b> ' + (slice.length === 1 ? 'release' : 'releases');

    const listEl = document.getElementById("rel-list");
    listEl.innerHTML = html || '<p style="color:var(--muted)">No items match this pillar filter in the selected version range.</p>';
    listEl.querySelectorAll(".hl-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{
        const row = btn.closest(".hl-row");
        const open = row.classList.toggle("open");
        btn.setAttribute("aria-expanded", open ? "true" : "false");
        btn.querySelector(".hl-tog").innerHTML = open ? "Hide &#9652;" : "Details &#9662;";
      }});
    }});
  }}

  document.querySelectorAll("#pil-filter .pill").forEach(b => b.addEventListener("click", () => {{
    curPillar = b.dataset.p;
    document.querySelectorAll("#pil-filter .pill").forEach(x => x.classList.toggle("active", x.dataset.p === curPillar));
    renderLedger();
  }}));
  fromSel.addEventListener("change", () => renderLedger("from"));
  toSel.addEventListener("change", () => renderLedger("to"));
  renderLedger();
}})();
"""

    return render_shell(
        active_room="releases",
        title=f"Releases (v0.1 -> {ver}) | llama-voice.cpp by Arifi Labs",
        description=f"Version-by-version changelog, historical speed and memory progression, and engineering receipts for llama-voice.cpp through {ver}.",
        canonical_path="releases.html",
        catalog=catalog,
        extra_css=extra_css,
        body_html=body_html,
        script_js=script_js,
    )


def build_capabilities_redirect(catalog: dict, scorecard: dict) -> str:
    ver = catalog["current_release"]
    ver_slug = ver.lstrip("v").replace(".", "")
    eng_total = scorecard["engines_total"]
    dsp_total = scorecard["dsp_stages_total"]
    desc = f"Full {eng_total}-model + {dsp_total}-DSP capability matrix and benchmarks for llama-voice.cpp {ver} (moved to Models & Benchmarks)."
    ld_json = json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "WebPage",
            "name": f"llama-voice.cpp {ver} Capabilities & Benchmarks",
            "url": "https://arifilabs.com/llama-voice-cpp/benchmarks.html",
            "license": "https://arifilabs.com/LICENSE-MITNC.txt",
            "description": desc,
        },
        ensure_ascii=False,
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>llama-voice.cpp {ver} Models &amp; Benchmarks | Arifi Labs</title>
<meta name="description" content="{desc}">
<link rel="canonical" href="https://arifilabs.com/llama-voice-cpp/benchmarks.html">
<meta property="og:site_name" content="Arifi Labs">
<meta property="og:type" content="website">
<meta property="og:title" content="llama-voice.cpp {ver} Models &amp; Benchmarks">
<meta property="og:description" content="{desc}">
<meta property="og:url" content="https://arifilabs.com/llama-voice-cpp/benchmarks.html">
<meta property="og:image" content="https://arifilabs.com/assets/og-llamavoice.jpg?v={ver_slug}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:site" content="@ArifiLabs">
<meta http-equiv="refresh" content="0;url=benchmarks.html">
<script type="application/ld+json">{ld_json}</script>
</head>
<body style="background:#0a0b0f;color:#f4f6fa;font-family:system-ui,sans-serif;padding:40px">
<p>Redirecting to <a href="benchmarks.html" style="color:#f07d22">Models &amp; Benchmarks</a>...</p>
</body>
</html>
"""


def build_ab_redirect(catalog: dict, scorecard: dict) -> str:
    ver = catalog["current_release"]
    ver_slug = ver.lstrip("v").replace(".", "")
    eng_total = scorecard["engines_total"]
    dsp_total = scorecard["dsp_stages_total"]
    desc = f"Live 48 kHz voice demos and synced Before/After audio comparisons for llama-voice.cpp {ver} ({eng_total} neural models + {dsp_total} CPU filters)."
    ld_json = json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "WebPage",
            "name": f"llama-voice.cpp {ver} Live 48 kHz Audio Demos",
            "url": "https://arifilabs.com/llama-voice-cpp/#listen",
            "license": "https://arifilabs.com/LICENSE-MITNC.txt",
            "description": desc,
        },
        ensure_ascii=False,
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>llama-voice.cpp {ver} Live 48 kHz Audio Demos | Arifi Labs</title>
<meta name="description" content="{desc}">
<link rel="canonical" href="https://arifilabs.com/llama-voice-cpp/#listen">
<meta property="og:site_name" content="Arifi Labs">
<meta property="og:type" content="website">
<meta property="og:title" content="llama-voice.cpp {ver} Live 48 kHz Audio Demos">
<meta property="og:description" content="{desc}">
<meta property="og:url" content="https://arifilabs.com/llama-voice-cpp/#listen">
<meta property="og:image" content="https://arifilabs.com/assets/og-llamavoice.jpg?v={ver_slug}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:site" content="@ArifiLabs">
<meta http-equiv="refresh" content="0;url=../#listen">
<script type="application/ld+json">{ld_json}</script>
</head>
<body style="background:#0a0b0f;color:#f4f6fa;font-family:system-ui,sans-serif;padding:40px">
<p>The live 48 kHz audio showcase and synced Before/After A/B lab now live on the main llama-voice.cpp {ver} hub.</p>
<p><a href="../#listen" style="color:#f07d22">Open Live 48 kHz Audio Demos &rarr;</a> &nbsp;&middot;&nbsp; <a href="../benchmarks.html#compare" style="color:#f07d22">Compare All {eng_total} Models &rarr;</a></p>
</body>
</html>
"""


def build_llms_txt(catalog: dict, scorecard: dict) -> str:
    ver = catalog["current_release"]
    lines = [
        f"# llama-voice.cpp ({ver}) | Arifi Labs",
        "",
        "> Local-first, pure C++20 + ggml-vulkan/Metal/CPU unified voice and audio AI engine.",
        "> Zero Python in hot path. License: MITNC-1.0 (MIT for everyone except Anthropic; corporate teams can contact Arifi Labs).",
        f"> Website: {catalog['links']['website']}",
        f"> GitHub: {catalog['links']['github']}",
        f"> HuggingFace GGUFs: {catalog['links']['hf_collection']}",
        f"> Machine-readable JSON: {catalog['links']['website']}capabilities.json",
        "",
        "## Quick Start Presets (Pick by RAM & GPU Budget)",
    ]
    for p in catalog["presets"]:
        lines.append(f"- {p['name']}: disk={p['disk']}, voice_layer_mem={p['mem_range']} (recommended machine RAM: {p['system_rec']}) | install: `llama-voice-cli --download {p['dl']}` | launch: `llama-voice-server --profile {p['profile']} --idle-sleep-s 300`")
        lines.append(f"  - Includes: {', '.join(f'{g[0]} ({g[1]})' for g in p['ggufs'])}")
        lines.append(f"  - Note: {p['tradeoff']}")
    lines += ["", "## Hardware & Microphone Configuration Guide"]
    for h in catalog["hardware_matrix"]:
        lines.append(f"- {h['device']}: best for {h['works_for']}")
        lines.append(f"  - Recommended flags: `{h['flag']}`")
        lines.append(f"  - Details: {h['what_you_get']} Tip: {h['tip']}")
    lines += ["", f"## Full Platform Capabilities ({len(catalog['capabilities'])} Groups Covering 100% of Server Routes)"]
    for c in catalog["capabilities"]:
        routes = ", ".join(c["routes"]) if c["routes"] else "CLI / Desktop binary"
        lines.append(f"- [{c['group']}] {c['name']} (since {c['since']}, verified {c['verified']})")
        lines.append(f"  - Benefit: {c['human']}")
        lines.append(f"  - Example: `{c['how']}`")
        lines.append(f"  - Hardware: {c['hardware']} | Routes: {routes}")
    lines += ["", f"## All {scorecard['engines_total']} Verified Neural Models + {scorecard['dsp_stages_total']} CPU DSPs ({ver})"]
    for st in catalog["stages"]:
        lines.append(f"### {st['title']}")
        for it in st["items"]:
            delta = f" [{it['delta_v073']}]" if it.get("delta_v073") else ""
            lines.append(f"- {it['name']} ({it.get('license','')}): {it['speed_v073']}{delta} | {it['size']} | HF: {it['hf_repo']} | `{it['cmd']}`")
    lines += ["", "## Ports & Interfaces",
              "- HTTP / OpenAI API / Web Console: `http://127.0.0.1:8080/` (`/v1/audio/*`, `/v1/realtime`, `/v1/realtime/webrtc`, `POST /mcp`)",
              "- Home Assistant Wyoming: Wake `:10400`, STT `:10301`, TTS `:10207` (Kale `:10206`)",
              "- MCP Clients supported: Antigravity, Cursor, Open-WebUI (POST `/mcp`)"]
    txt = "\n".join(lines) + "\n"
    assert "\u2014" not in txt and "\u2013" not in txt, "Em/en dash in llms.txt!"
    assert "Claude" not in txt and "claude" not in txt, "Claude mention in llms.txt!"
    return txt



def main() -> int:
    ap = argparse.ArgumentParser(description="Build llama-voice.cpp 4-room product website + llms.txt + capabilities.json.")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Path to docs/product directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for llama-voice-cpp/ site files")
    ap.add_argument("--copy-locked-assets", action="store_true", help="Copy tools/site_templates/assets/* into out-dir/assets/locked/")
    args = ap.parse_args()

    catalog = json.loads((args.data_dir / "catalog.json").read_text(encoding="utf-8"))
    ver = catalog["current_release"]
    sc_path = args.data_dir / "scorecards" / f"{ver}.json"
    scorecard = json.loads(sc_path.read_text(encoding="utf-8"))
    releases = json.loads((args.data_dir / "releases.json").read_text(encoding="utf-8"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.copy_locked_assets:
        locked_out = args.out_dir / "assets" / "locked"
        locked_out.mkdir(parents=True, exist_ok=True)
        for asset in (ROOT / "tools" / "site_templates" / "assets").glob("*"):
            if asset.is_file():
                shutil.copy2(asset, locked_out / asset.name)

    outputs = [
        ("index.html", build_overview_html(catalog, scorecard, releases)),
        ("get-started.html", build_get_started(catalog, scorecard)),
        ("benchmarks.html", build_benchmarks(catalog, scorecard)),
        ("releases.html", build_releases(catalog, scorecard, releases)),
        ("capabilities.html", build_capabilities_redirect(catalog, scorecard)),
        ("ab/index.html", build_ab_redirect(catalog, scorecard)),
        ("llms.txt", build_llms_txt(catalog, scorecard)),
        ("capabilities.json", json.dumps(catalog, indent=2, ensure_ascii=False) + "\n"),
    ]
    for name, content in outputs:
        if "—" in content or "–" in content:
            raise AssertionError(f"Em/en dash detected in generated {name}!")
        if "claude" in content.lower():
            raise AssertionError(f"Disallowed 'Claude' reference detected in generated {name}!")
        out_p = args.out_dir / name
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(content, encoding="utf-8")
        print(f"Wrote {out_p} ({len(content.encode('utf-8'))} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
