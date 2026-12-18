#!/usr/bin/env python3
"""Unified Product Surface Generator for ArifiLabs/llama-voice.cpp.

Reads docs/facts/latest.json (single source of truth) and generates:
  1. Website landing page (index.html) + auto-generated Full Capability Index (capabilities.html)
  2. GitHub README.md (~130 lines, clean 6-stage catalog + 6 HF Collections)
  3. Hugging Face static Showcase Space (hf_space/index.html + hf_space/README.md)

Default output directory is staged (never overwrites live files unless --apply-repo / --apply-site is passed).
Follows ~/.gemini/config/rules/arifi-product-truth-and-taste.md and web-engineering-standards.md.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FACTS_PATH = ROOT / "docs" / "facts" / "latest.json"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


SHARED_CSS = """
@font-face { font-family: "Arifi Sans"; src: url("../assets/ArifiSans.woff2") format("woff2"); font-weight: 300 800; font-display: swap; }
@font-face { font-family: "Geist Mono"; src: url("../assets/GeistMono.woff2") format("woff2"); font-weight: 400 700; font-display: swap; }
:root {
  color-scheme: dark;
  --bg: #0a0b0f; --surface: #11131a; --surface2: #171a24; --line: #222634; --line2: #2e3446;
  --white: #f4f6fa; --text: #d0d6e3; --muted: #8c94a8; --dim: #636b7f;
  --accent: #f07d22; --accent-soft: rgba(240, 125, 34, 0.13); --accent-bdr: rgba(240, 125, 34, 0.45);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font: 400 15px/1.55 "Arifi Sans", system-ui, -apple-system, sans-serif;
  -webkit-tap-highlight-color: transparent;
}
a { color: inherit; text-decoration: none; }
button { font: inherit; color: inherit; background: none; border: 0; cursor: pointer; }
code, pre, .mono { font-family: "Geist Mono", ui-monospace, SFMono-Regular, monospace; }

.wrap { max-width: 1120px; margin: 0 auto; padding: 0 24px; }
section { padding: 56px 0; border-top: 1px solid #161923; }
section.hero { border-top: 0; padding: 36px 0 48px; }

/* Header */
header {
  position: sticky; top: 0; z-index: 40;
  background: rgba(10, 11, 15, 0.92); border-bottom: 1px solid var(--line);
}
@supports (backdrop-filter: blur(10px)) {
  header { background: rgba(10, 11, 15, 0.80); backdrop-filter: blur(10px); }
}
.nav-in { display: flex; align-items: center; justify-content: space-between; height: 60px; gap: 16px; }
.brand { display: flex; align-items: center; gap: 10px; font-weight: 800; color: var(--white); letter-spacing: -0.02em; white-space: nowrap; }
.brand-dot { width: 9px; height: 9px; border-radius: 50%; background: var(--accent); display: inline-block; }
.ver-pill {
  font: 700 11px/1 "Geist Mono", monospace; color: var(--accent);
  padding: 4px 8px; border-radius: 6px; background: var(--accent-soft); border: 1px solid var(--accent-bdr);
}
.nav-links { display: flex; align-items: center; gap: 20px; font-size: 13.5px; color: var(--muted); }
.nav-links a:hover { color: var(--white); }

/* Headings */
.kicker { font: 700 11px/1 "Geist Mono", monospace; letter-spacing: 0.09em; color: var(--accent); margin-bottom: 8px; text-transform: uppercase; }
h1 { margin: 0 0 14px; font-size: clamp(32px, 4.4vw, 48px); line-height: 1.08; font-weight: 800; color: var(--white); letter-spacing: -0.03em; }
h2 { margin: 0 0 8px; font-size: clamp(24px, 3vw, 32px); line-height: 1.15; font-weight: 800; color: var(--white); letter-spacing: -0.025em; }
.sub { margin: 0 0 22px; font-size: 15px; color: var(--muted); max-width: 740px; }

/* Hero */
.hero-grid { display: grid; grid-template-columns: 1.25fr 0.75fr; gap: 36px; align-items: center; }
.hero-lead { font-size: 16px; color: var(--text); margin: 0 0 22px; max-width: 620px; }
.cta-row { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 22px; }
.btn {
  display: inline-flex; align-items: center; gap: 7px; padding: 10px 15px; border-radius: 10px;
  font-size: 13.5px; font-weight: 700; white-space: nowrap; transition: border-color 0.15s, background 0.15s;
}
.btn-primary { background: var(--accent); color: #0a0b0f; }
.btn-secondary { background: var(--surface2); color: var(--white); border: 1px solid var(--line2); }
.hero-art { display: flex; justify-content: center; }
.hero-art img { width: 100%; max-width: 340px; height: auto; aspect-ratio: 1 / 1; object-fit: contain; display: block; }

.stat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.stat {
  background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px;
}
.stat-v { font: 800 22px/1.15 "Geist Mono", monospace; color: var(--white); margin-bottom: 4px; }
.stat-v em { font-style: normal; color: var(--accent); }
.stat-l { font-size: 12.5px; color: var(--muted); line-height: 1.35; }

/* Shared Panel */
.panel { background: var(--surface); border: 1px solid var(--line); border-radius: 16px; overflow: hidden; }
.bar {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
  padding: 13px 20px; background: #0d0f15; border-bottom: 1px solid var(--line);
}
.tabs { display: flex; align-items: stretch; border-bottom: 1px solid var(--line); background: #0d0f15; overflow-x: auto; }
.tab {
  flex: 1 0 auto; padding: 13px 14px; text-align: center; border-right: 1px solid var(--line);
  font-size: 13px; font-weight: 600; color: var(--muted); position: relative; white-space: nowrap;
}
.tab:last-child { border-right: 0; }
.tab.active { background: var(--surface); color: var(--white); }
.tab.active::after { content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 2px; background: var(--accent); }

/* Audio Studio */
.audio-layout { display: grid; grid-template-columns: 270px 1fr; }
.audio-rail { border-right: 1px solid var(--line); background: #0d0f15; padding: 10px; display: flex; flex-direction: column; gap: 6px; }
.audio-cat {
  text-align: left; padding: 12px 14px; border-radius: 10px; border: 1px solid transparent;
  color: var(--muted); font-size: 13.5px; font-weight: 600;
}
.audio-cat small { display: block; font-size: 12px; font-weight: 400; color: var(--dim); margin-top: 2px; }
.audio-cat.active { background: var(--surface); border-color: var(--accent-bdr); color: var(--white); }
.audio-stage { padding: 24px 26px; display: flex; flex-direction: column; gap: 16px; }
.clip-pills { display: flex; flex-wrap: wrap; gap: 8px; }
.clip-pill {
  padding: 7px 12px; border-radius: 8px; font-size: 13px; font-weight: 600;
  background: var(--surface2); border: 1px solid var(--line2); color: var(--muted);
}
.clip-pill.active { background: var(--accent-soft); border-color: var(--accent-bdr); color: var(--white); }
.player-box {
  background: #0d0f15; border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px;
}
.player-box audio { width: 100%; height: 40px; margin-top: 10px; }
.clip-meta { font-size: 13px; color: var(--muted); }
.clip-meta strong { color: var(--white); }

/* 6-Stage Pipeline Explorer */
.stage-flow {
  display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; padding: 16px 20px;
  background: #0d0f15; border-bottom: 1px solid var(--line);
}
.stage-btn {
  text-align: left; padding: 11px 12px; border-radius: 10px;
  background: var(--surface); border: 1px solid var(--line); color: var(--muted);
}
.stage-btn .sn { font: 700 10.5px/1 "Geist Mono", monospace; color: var(--dim); margin-bottom: 4px; }
.stage-btn .sh { font-size: 13.5px; font-weight: 700; color: var(--white); display: block; }
.stage-btn .st { font-size: 11.5px; color: var(--dim); display: block; margin-top: 2px; }
.stage-btn.active { border-color: var(--accent-bdr); background: var(--accent-soft); }
.stage-btn.active .sn { color: var(--accent); }
.duplex-bar {
  display: flex; justify-content: space-between; align-items: center; gap: 12px;
  padding: 10px 20px; background: #0b0d13; border-bottom: 1px solid var(--line); font-size: 13px;
}
.duplex-btn {
  padding: 6px 12px; border-radius: 8px; background: var(--surface2); border: 1px solid var(--line2);
  font-size: 12.5px; font-weight: 600; color: var(--white);
}
.duplex-btn.active { border-color: var(--accent-bdr); background: var(--accent-soft); color: var(--accent); }

.exp-body { display: grid; grid-template-columns: 310px 1fr; min-height: 360px; }
.model-list { border-right: 1px solid var(--line); padding: 12px; display: flex; flex-direction: column; gap: 6px; background: #0d0f15; }
.m-item {
  text-align: left; padding: 11px 12px; border-radius: 10px; border: 1px solid transparent;
}
.m-item strong { display: block; font-size: 13.5px; color: var(--white); }
.m-item span { display: block; font-size: 12px; color: var(--muted); margin-top: 2px; }
.m-item.active { background: var(--surface); border-color: var(--accent-bdr); }

.m-detail { padding: 22px 24px; }
.m-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 14px; }
.m-top h3 { margin: 0 0 4px; font-size: 20px; color: var(--white); }
.m-lic { font: 600 11px/1 "Geist Mono", monospace; color: var(--muted); padding: 4px 8px; border-radius: 6px; background: var(--surface2); border: 1px solid var(--line); }
.mode-switch { display: inline-flex; padding: 3px; border-radius: 9px; background: #0d0f15; border: 1px solid var(--line); }
.mode-btn { padding: 6px 12px; border-radius: 6px; font-size: 12.5px; font-weight: 600; color: var(--muted); }
.mode-btn.active { background: var(--accent); color: #0a0b0f; font-weight: 700; }

.spec-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 14px 0; }
.spec-box { background: #0d0f15; border: 1px solid var(--line); border-radius: 10px; padding: 11px 13px; }
.spec-k { font: 700 10.5px/1 "Geist Mono", monospace; color: var(--dim); margin-bottom: 5px; }
.spec-v { font-size: 13px; color: var(--white); font-weight: 600; line-height: 1.35; }
.ruled-note {
  margin-top: 14px; padding: 11px 14px; border-radius: 10px; background: #0d0f15;
  border: 1px solid var(--line); border-left: 2.5px solid var(--accent); font-size: 13px; color: var(--text);
}
.ruled-note strong { color: var(--accent); font-family: "Geist Mono", monospace; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; display: block; margin-bottom: 3px; }
.cmd-bar {
  margin-top: 14px; padding: 10px 14px; border-radius: 9px; background: #090b10; border: 1px solid var(--line);
  font: 600 12.5px/1.4 "Geist Mono", monospace; color: var(--white); overflow-x: auto;
}

/* Real-Room Waveform Flow */
.rw-canvas { padding: 22px 24px 18px; }
.rw-steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.rw-step { background: #0d0f15; border: 1px solid var(--line); border-radius: 12px; padding: 14px; }
.rw-step.hi { border-color: var(--accent-bdr); }
.rw-k { font: 700 10.5px/1 "Geist Mono", monospace; color: var(--accent); margin-bottom: 5px; }
.rw-step:first-child .rw-k { color: var(--dim); }
.rw-t { font-size: 14.5px; font-weight: 700; color: var(--white); margin-bottom: 8px; }
.rw-wave { height: 56px; border-radius: 8px; background: #090b10; border: 1px solid #1b1f2d; margin-bottom: 10px; display: flex; align-items: center; justify-content: center; overflow: hidden; }
.rw-stat { font: 600 12px/1.3 "Geist Mono", monospace; color: var(--white); }
.rw-sub { font-size: 12px; color: var(--dim); margin-top: 3px; }
.foot {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 14px;
  padding: 13px 22px; background: #0d0f15; border-top: 1px solid var(--line); font-size: 13px; color: var(--muted);
}
.foot a { color: var(--accent); font: 600 12.5px/1 "Geist Mono", monospace; }

/* Memory Budget Stacker */
.mem-controls { display: flex; flex-wrap: wrap; gap: 12px; padding: 16px 22px; background: #0d0f15; border-bottom: 1px solid var(--line); align-items: center; }
.seg { display: inline-flex; padding: 3px; border-radius: 9px; background: var(--surface); border: 1px solid var(--line); }
.seg button { padding: 6px 12px; border-radius: 6px; font-size: 12.5px; font-weight: 600; color: var(--muted); }
.seg button.active { background: var(--accent); color: #0a0b0f; font-weight: 700; }
.mem-body { padding: 22px; }
.stack-bar { display: flex; height: 28px; border-radius: 8px; overflow: hidden; border: 1px solid var(--line2); background: #090b10; margin: 14px 0 12px; }
.stack-seg { height: 100%; transition: width 0.2s; }
.s-os { background: #363f54; }
.s-doc { background: #4d5873; }
.s-llm { background: #74809b; }
.s-voice { background: var(--accent); }
.s-free { background: #141824; }
.legend { display: flex; flex-wrap: wrap; gap: 16px; font-size: 12.5px; color: var(--muted); margin-bottom: 18px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.mem-models { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.mem-chip {
  padding: 6px 10px; border-radius: 8px; background: #0d0f15; border: 1px solid var(--line);
  font: 600 12px/1 "Geist Mono", monospace; color: var(--text);
}
.mem-chip:hover { border-color: var(--accent-bdr); color: var(--white); }

/* Integrations */
.int-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 18px; }
.int-card { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 16px; }
.int-card strong { display: block; color: var(--white); font-size: 14.5px; margin-bottom: 4px; }
.int-card span { font-size: 13px; color: var(--muted); }

/* What's New Ledger (Bounded Internal Scroll, Collapsed by Default) */
.wn-rows { padding: 0 22px; max-height: 520px; overflow-y: auto; }
.wn-item { border-bottom: 1px solid #1a1e2a; }
.wn-item:last-child { border-bottom: 0; }
.wn-row {
  width: 100%; display: grid; grid-template-columns: 18px 66px 1fr auto; align-items: center; gap: 14px;
  padding: 15px 0; text-align: left;
}
.wn-kind {
  font: 700 10.5px/1 "Geist Mono", monospace; padding: 4px 7px; border-radius: 5px; text-align: center;
  background: var(--surface2); border: 1px solid var(--line); color: var(--muted);
}
.wn-kind.new { color: var(--accent); background: var(--accent-soft); border-color: var(--accent-bdr); }
.wn-desc { display: flex; align-items: baseline; gap: 10px; min-width: 0; }
.wn-desc strong { color: var(--white); font-size: 14.5px; white-space: nowrap; }
.wn-desc span { color: var(--muted); font-size: 13.5px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.wn-gain {
  font: 600 12px/1 "Geist Mono", monospace; color: var(--white); white-space: nowrap;
  padding: 6px 10px; border-radius: 7px; background: #0d0f15; border: 1px solid var(--line);
}
.wn-drawer {
  display: none; margin: 0 0 16px 32px; padding: 16px 18px; border-radius: 12px;
  background: #0d0f15; border: 1px solid var(--line2); border-left: 2.5px solid var(--accent);
  grid-template-columns: 1.05fr 1fr; gap: 22px;
}
.wn-item.open .wn-drawer { display: grid; }
.ba-pair { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }
.ba-c { padding: 9px 11px; border-radius: 8px; background: var(--surface); border: 1px solid var(--line); font-size: 12.5px; }
.ba-c b { display: block; font: 700 10px/1 "Geist Mono", monospace; color: var(--dim); margin-bottom: 4px; }
.ba-c.after b { color: var(--accent); }

/* Tables (Capabilities + Start -> Now) */
table.clean { width: 100%; border-collapse: collapse; font-size: 13.5px; }
table.clean th {
  text-align: left; padding: 11px 14px; font: 700 10.5px/1 "Geist Mono", monospace;
  color: var(--dim); border-bottom: 1px solid var(--line); letter-spacing: 0.06em;
}
table.clean td { padding: 12px 14px; border-bottom: 1px solid #191d28; vertical-align: top; }
table.clean tr:last-child td { border-bottom: 0; }

footer { border-top: 1px solid var(--line); padding: 28px 0 42px; font-size: 13px; color: var(--muted); }
.foot-links { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 14px; }

/* Responsive Mobile */
@media (max-width: 860px) {
  .hero-grid, .audio-layout, .exp-body, .wn-drawer { grid-template-columns: 1fr; }
  .stat-grid, .rw-steps { grid-template-columns: repeat(2, 1fr); }
  .stage-flow { grid-template-columns: repeat(2, 1fr); }
  .spec-row, .int-grid, .ba-pair { grid-template-columns: 1fr; }
  .audio-rail, .model-list { border-right: 0; border-bottom: 1px solid var(--line); }
  .nav-links { display: none; }
  .wn-row { grid-template-columns: 18px 60px 1fr; }
  .wn-gain { grid-column: 3; justify-self: start; margin-top: 4px; }
  .wn-desc { flex-direction: column; gap: 2px; }
  .wn-desc span { white-space: normal; }
  .wn-drawer { margin-left: 0; }
}
@media (max-width: 520px) {
  .stat-grid, .rw-steps { grid-template-columns: 1fr; }
}
"""


def build_website_index(facts: dict) -> str:
    ver = facts["target_release"]
    s = facts["summary"]
    stages_json = json.dumps(facts["stages"], ensure_ascii=False)
    tiers_json = json.dumps(facts["memory_tiers"], ensure_ascii=False)
    wn_highlights = facts["release_ledger"][0]["highlights"]

    # Render What's New rows cleanly from facts.json
    wn_html = []
    for idx, item in enumerate(wn_highlights):
        kind_cls = "new" if item["kind"] == "NEW" else ""
        eng = item["engineering"]
        wn_html.append(f"""
        <div class="wn-item" data-wn="{idx}">
          <button class="wn-row" type="button" aria-expanded="false">
            <span class="mono" style="font-size:10px;color:var(--dim)">&#9656;</span>
            <span class="wn-kind {kind_cls}">{esc(item['kind'])}</span>
            <span class="wn-desc"><strong>{esc(item['title'])}</strong><span>{esc(item['human_one_liner'])}</span></span>
            <span class="wn-gain">{esc(item['surface_gain'])}</span>
          </button>
          <div class="wn-drawer">
            <div>
              <div class="kicker" style="margin-bottom:8px">In Plain English</div>
              <p style="margin:0 0 8px;font-size:13.5px"><strong style="color:var(--white)">What it fixes:</strong> {esc(item['plain_problem'])}</p>
              <p style="margin:0;font-size:13.5px"><strong style="color:var(--white)">How it works:</strong> {esc(item['plain_solution'])}</p>
              <div class="ba-pair">
                <div class="ba-c"><b>BEFORE</b>{esc(item['before_box'])}</div>
                <div class="ba-c after"><b>AFTER</b>{esc(item['after_box'])}</div>
              </div>
            </div>
            <div>
              <div class="kicker" style="color:var(--muted);margin-bottom:8px">Engineering Details</div>
              <p style="margin:0 0 7px;font-size:13px"><strong style="color:var(--white)">Architecture:</strong> {esc(eng['architecture'])}</p>
              <p style="margin:0 0 7px;font-size:13px"><strong style="color:var(--white)">Footprint:</strong> {esc(eng['footprint'])}</p>
              <p style="margin:0 0 7px;font-size:13px"><strong style="color:var(--white)">Flag:</strong> <code>{esc(eng['flag'])}</code></p>
              <p style="margin:0;font-size:12px;color:var(--muted)" class="mono">Tests: {esc(eng['tests'])} &middot; Commit: {esc(eng['commit'])}</p>
            </div>
          </div>
        </div>""")

    ld_json = json.dumps({
        "@context": "https://schema.org",
        "@type": "SoftwareApplication",
        "name": "llama-voice.cpp",
        "applicationCategory": "DeveloperApplication",
        "operatingSystem": "Linux, Windows, macOS",
        "softwareVersion": ver,
        "url": facts["links"]["website"],
        "codeRepository": facts["links"]["github"],
        "description": s["core_pitch"],
    }, ensure_ascii=False)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>llama-voice.cpp {esc(ver)} | Local C++20 Voice AI Engine by Arifi Labs</title>
<meta name="description" content="One C++20 binary with 25 swappable local voice AI models and 5 CPU DSP stages: denoise, echo cancel, neural turn-taking, STT, speaker ID, TTS, and 48 kHz restore.">
<link rel="canonical" href="{esc(facts['links']['website'])}">
<link rel="alternate" type="text/plain" title="LLMs.txt" href="/llms.txt">
<meta property="og:type" content="website">
<meta property="og:title" content="llama-voice.cpp {esc(ver)} | Local C++20 Voice AI Engine">
<meta property="og:description" content="{esc(s['core_pitch'])}">
<meta property="og:image" content="https://arifilabs.com/llama-voice-cpp/assets/05-v070-release-hero.png">
<meta name="twitter:card" content="summary_large_image">
<script type="application/ld+json">{ld_json}</script>
<style>{SHARED_CSS}</style>
</head>
<body>
<header>
  <div class="wrap nav-in">
    <a class="brand" href="#top"><span class="brand-dot"></span><span>llama-voice.cpp</span><span class="ver-pill">{esc(ver)}</span></a>
    <nav class="nav-links" aria-label="Primary">
      <a href="#audio">Audio</a>
      <a href="#pipeline">Pipeline</a>
      <a href="#rooms">Real Rooms</a>
      <a href="#memory">Memory</a>
      <a href="#whats-new">What's New</a>
      <a href="capabilities.html">All Capabilities</a>
      <a href="{esc(facts['links']['github'])}" target="_blank" rel="noopener">GitHub &nearr;</a>
    </nav>
  </div>
</header>

<main id="top">
  <section class="hero">
    <div class="wrap">
      <div class="hero-grid">
        <div>
          <div class="kicker">Pure C++20 &middot; ggml Vulkan &amp; CPU &middot; Zero Python in Hot Path</div>
          <h1>Local Voice AI in One Binary, Not Five Servers.</h1>
          <p class="hero-lead">{esc(s['core_pitch'])}</p>
          <div class="cta-row">
            <a class="btn btn-primary" href="#memory">Pick Your Setup &amp; Download</a>
            <a class="btn btn-secondary" href="{esc(facts['links']['github'])}" target="_blank" rel="noopener">View on GitHub &nearr;</a>
            <a class="btn btn-secondary" href="{esc(facts['links']['hf_collection'])}" target="_blank" rel="noopener">Hugging Face ({s['hf_gguf_repos_total']} Repos) &nearr;</a>
          </div>
        </div>
        <div class="hero-art">
          <img src="../assets/mascot-sister-llama.webp?v=ada60db5" alt="llama-voice.cpp mascot" width="340" height="340" decoding="async">
        </div>
      </div>

      <div class="stat-grid">
        <div class="stat">
          <div class="stat-v"><em>{s['engines_total']}</em> + {s['dsp_stages_total']} DSP</div>
          <div class="stat-l">Swappable neural models &amp; zero-GPU acoustic filters in one C++20 binary.</div>
        </div>
        <div class="stat">
          <div class="stat-v"><em>71 ms</em> &middot; 440 ms</div>
          <div class="stat-l">First audio: EdgeIn-2B full-duplex (71 ms) or OmniVoice cloned TTS (440 ms).</div>
        </div>
        <div class="stat">
          <div class="stat-v"><em>0.83 GiB</em> disk</div>
          <div class="stat-l">Daily smart-home pack (8 verified GGUFs); sleeps to 0 MiB GPU when idle.</div>
        </div>
        <div class="stat">
          <div class="stat-v"><em>{s['ctest_suites_total']}</em> suites</div>
          <div class="stat-l">Verified native + portable x86-64-v3 builds with 0 warnings across Linux/Win/Mac.</div>
        </div>
      </div>
    </div>
  </section>

  <!-- 2D AUDIO LIBRARY -->
  <section id="audio">
    <div class="wrap">
      <div class="kicker">Hear Real C++20 Output</div>
      <h2>Listen Before You Read Specs</h2>
      <p class="sub">Uncompressed WAV files generated directly by our native C++20 binary with zero Python.</p>
      <div class="panel">
        <div class="audio-layout">
          <div class="audio-rail" id="audioCats">
            <button class="audio-cat active" type="button" data-cat="acting">Character Acting &amp; Comedy<small>Atlas, Joker, Dimitri, Qwen3</small></button>
            <button class="audio-cat" type="button" data-cat="noise">Noisy Room Cleanup<small>Before vs After fan + 48 kHz</small></button>
            <button class="audio-cat" type="button" data-cat="restore">Muffled to 48 kHz Studio<small>Overtone intercom restoration</small></button>
            <button class="audio-cat" type="button" data-cat="design">Voice Design (Zero Ref Audio)<small>Whisper, accents, elderly [sigh]</small></button>
            <button class="audio-cat" type="button" data-cat="multi">Multilingual Offline Speech<small>French, Bosnian, Serbian, Arabic, Romanian</small></button>
            <button class="audio-cat" type="button" data-cat="math">Spoken Math &amp; Code<small>Kokoro-82M + shared normalizer</small></button>
          </div>
          <div class="audio-stage">
            <div class="clip-pills" id="clipPills"></div>
            <div class="player-box">
              <div class="clip-meta" id="clipMeta"></div>
              <audio id="mainAudio" controls preload="none"></audio>
            </div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- 6-STAGE ARCHITECTURE & MODEL EXPLORER -->
  <section id="pipeline">
    <div class="wrap">
      <div class="kicker">Swap Any Stage Independently</div>
      <h2>6-Stage Pipeline &amp; Model Explorer</h2>
      <p class="sub">Click any stage to compare its models, see what we changed from upstream PyTorch, and check what we tested and ruled out.</p>
      <div class="panel">
        <div class="stage-flow" id="stageFlow"></div>
        <div class="duplex-bar">
          <span style="color:var(--muted)">Or skip the modular chain and run 1-model listen + think + speak:</span>
          <button class="duplex-btn" type="button" id="duplexBtn">Direct Full-Duplex (EdgeIn-Omni-2B &middot; 71 ms) &rarr;</button>
        </div>
        <div class="exp-body">
          <div class="model-list" id="modelList"></div>
          <div class="m-detail" id="modelDetail"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- REAL-ROOM WAVEFORM FLOWS -->
  <section id="rooms">
    <div class="wrap">
      <div class="kicker">Proven 24/7 in Real Rooms</div>
      <h2>What Happens to Messy Mic Audio</h2>
      <p class="sub">Pick a real-room headache to see step-by-step how the signal is cleaned before your LLM ever hears it.</p>
      <div class="panel">
        <div class="tabs" id="rwTabs">
          <button class="tab active" type="button" data-rw="0">1. Loud TV / YouTube</button>
          <button class="tab" type="button" data-rw="1">2. Pauses &amp; Barge-In</button>
          <button class="tab" type="button" data-rw="2">3. Multi-Speaker</button>
          <button class="tab" type="button" data-rw="3">4. Names &amp; Units</button>
          <button class="tab" type="button" data-rw="4">5. Acting &amp; 48 kHz</button>
          <button class="tab" type="button" data-rw="5">6. Shared w/ Local LLM</button>
        </div>
        <div class="rw-canvas">
          <div class="rw-steps" id="rwSteps"></div>
        </div>
        <div class="foot">
          <div id="rwSummary">All front-end cleanup runs on CPU (0 MiB GPU), keeping GPU VRAM free for your LLM.</div>
          <a href="capabilities.html">See Full Capability Index (all {s['engines_total']} models + {s['dsp_stages_total']} DSPs + ruled-out log) &rarr;</a>
        </div>
      </div>
    </div>
  </section>

  <!-- MACHINE MEMORY BUDGET STACKER -->
  <section id="memory">
    <div class="wrap">
      <div class="kicker">Real Machine Planning</div>
      <h2>Plan Your Machine Memory Budget</h2>
      <p class="sub">See how your OS, optional Docker overhead, your local LLM, and llama-voice.cpp actually stack together in RAM and VRAM. Click any model to inspect it above.</p>
      <div class="panel">
        <div class="mem-controls">
          <span class="mono" style="font-size:11px;color:var(--dim)">MACHINE RAM</span>
          <div class="seg" id="ramSeg">
            <button type="button" data-ram="8">8 GiB</button>
            <button type="button" data-ram="16">16 GiB</button>
            <button type="button" class="active" data-ram="32">32 GiB</button>
          </div>
          <span class="mono" style="font-size:11px;color:var(--dim)">RUNTIME</span>
          <div class="seg" id="rtSeg">
            <button type="button" class="active" data-rt="native">Native Binary</button>
            <button type="button" data-rt="docker">Docker (+2.0 GiB)</button>
          </div>
          <span class="mono" style="font-size:11px;color:var(--dim)">VOICE PACK</span>
          <div class="seg" id="tierSeg">
            <button type="button" data-ti="0">Tier 1 CPU</button>
            <button type="button" class="active" data-ti="1">Tier 2 Daily</button>
            <button type="button" data-ti="2">Tier 3 Studio</button>
          </div>
        </div>
        <div class="mem-body" id="memBody"></div>
      </div>
    </div>
  </section>

  <!-- INTEGRATIONS & BUILT-IN WEB CONSOLE -->
  <section id="integrations">
    <div class="wrap">
      <div class="kicker">Drop Into Your Existing Stack</div>
      <h2>6 Protocols + Built-In Web Console</h2>
      <p class="sub">Runs on Linux (Vulkan, CUDA, CPU), Windows (Vulkan, CUDA, CPU), and macOS (Apple Metal, CPU) with zero Python dependencies.</p>
      <div class="int-grid">
        <div class="int-card"><strong>OpenAI HTTP API</strong><span>Drop-in /v1/audio/speech, /transcriptions, and /realtime for Open-WebUI and SDKs.</span></div>
        <div class="int-card"><strong>Home Assistant Wyoming</strong><span>Native wake (:10400), STT (:10301), and TTS (:10207) with loopback echo cancel and SAVA turn-taking.</span></div>
        <div class="int-card"><strong>Native MCP Server</strong><span>Direct POST /mcp voice tools for AI agents without extra wrapper processes.</span></div>
        <div class="int-card"><strong>llama.cpp &amp; Agent Sockets</strong><span>Connect directly to any local LLM or tool-calling harness via --agent-sock.</span></div>
        <div class="int-card"><strong>WebRTC &amp; WebSocket Duplex</strong><span>Low-latency full-duplex browser voice calls and live 8-speaker meeting diarization.</span></div>
        <div class="int-card"><strong>Built-In Web Console</strong><span>Zero-install UI at :10206 for Voice ID training, TTS Studio, Denoise Lab, Live Diarize, and Duplex Talk.</span></div>
      </div>
    </div>
  </section>

  <!-- WHAT'S NEW RELEASE LEDGER (REV 23) -->
  <section id="whats-new">
    <div class="wrap">
      <div class="kicker">Auto-Generated From docs/facts/latest.json</div>
      <h2>What Changed, Version to Version</h2>
      <p class="sub">Plain-English highlights first. Click any line for the Before/After explanation and engineering details.</p>
      <div class="panel">
        <div class="bar">
          <div style="display:flex;align-items:baseline;gap:12px">
            <span class="mono" style="font-size:20px;font-weight:700;color:var(--white)">{esc(ver)}</span>
            <span class="ver-pill">NEXT RELEASE</span>
            <span style="font-size:13.5px;color:var(--muted)">{esc(facts['release_ledger'][0]['summary'])}</span>
          </div>
          <div class="mode-switch" id="wnMode">
            <button class="mode-btn active" type="button" data-m="ver">By Version</button>
            <button class="mode-btn" type="button" data-m="arc">Start &rarr; Now</button>
          </div>
        </div>
        <div id="wnVerView">
          <div class="wn-rows">{''.join(wn_html)}</div>
        </div>
        <div id="wnArcView" style="display:none;padding:12px 22px">
          <table class="clean">
            <thead><tr><th>AREA</th><th>WHERE WE STARTED (v0.1.0)</th><th>TODAY ({esc(ver)})</th><th style="text-align:right">NET GAIN</th></tr></thead>
            <tbody>
              <tr><td style="color:var(--white);font-weight:700">Voice &amp; Audio Stack</td><td style="color:var(--dim)">5 models (English-only prototype)</td><td>{s['engines_total']} neural models + {s['dsp_stages_total']} CPU DSP stages</td><td class="mono" style="text-align:right;color:var(--accent)">+20 models &middot; 1 binary</td></tr>
              <tr><td style="color:var(--white);font-weight:700">Language Coverage</td><td style="color:var(--dim)">English only (1 language)</td><td>600+ TTS (OmniVoice) &middot; 99 STT (Whisper)</td><td class="mono" style="text-align:right;color:var(--accent)">Offline multilingual</td></tr>
              <tr><td style="color:var(--white);font-weight:700">First-Audio Start</td><td style="color:var(--dim)">~1,200 ms full-sentence wait</td><td>71 ms full-duplex &middot; 440 ms cloned TTS</td><td class="mono" style="text-align:right;color:var(--accent)">Up to 17x faster</td></tr>
              <tr><td style="color:var(--white);font-weight:700">Noisy Far-Field Mic</td><td style="color:var(--dim)">Raw mic (no denoiser or loopback AEC)</td><td>Adaptive DPDFNet + Loopback AEC + VoxLock</td><td class="mono" style="text-align:right;color:var(--accent)">60.8% &rarr; 25.5% misheard</td></tr>
              <tr><td style="color:var(--white);font-weight:700">Idle GPU Memory</td><td style="color:var(--dim)">~2.4 GiB always resident</td><td>0.69 GiB hot smart-home (0 GiB asleep)</td><td class="mono" style="text-align:right;color:var(--accent)">3.5x smaller idle</td></tr>
            </tbody>
          </table>
        </div>
        <div class="foot">
          <div>Showing top <strong style="color:var(--white)">5 of {facts['release_ledger'][0]['counts']['all']}</strong> in {esc(ver)}</div>
          <a href="{esc(facts['links']['github'])}/blob/main/CHANGELOG.md" target="_blank" rel="noopener">Full Release Notes on GitHub &nearr;</a>
        </div>
      </div>
    </div>
  </section>
</main>

<footer>
  <div class="wrap foot-links">
    <div>Arifi Labs &middot; llama-voice.cpp {esc(ver)} &middot; MIT Core</div>
    <div style="display:flex;gap:18px;flex-wrap:wrap">
      <a href="{esc(facts['links']['github'])}" target="_blank" rel="noopener">GitHub</a>
      <a href="{esc(facts['links']['hf_collection'])}" target="_blank" rel="noopener">Hugging Face</a>
      <a href="{esc(facts['links']['hf_space'])}" target="_blank" rel="noopener">HF Showcase Space</a>
      <a href="capabilities.html">Full Capability Index</a>
    </div>
  </div>
</footer>

<script>
const STAGES = {stages_json};
const TIERS = {tiers_json};

// 1. 2D Audio Library (plays strictly on direct click for Safari/iOS/Firefox compliance)
const AUDIO_DATA = {{
  acting: [
    {{label:"Atlas: Cloud API Roast", src:"ab/audio/01_atlas_cloud_roast_48k.wav", note:"Breeze-TTS-2 arifi-q4hq + 48 kHz restoration (DNSMOS 3.42 / 3.94 / 3.13)."}},
    {{label:"Joker: Venv Roast", src:"ab/audio/02_joker_venv_roast_48k.wav", note:"Expressive theatrical acting with inline (chuckle) cues in pure C++20."}},
    {{label:"Dimitri: Franglish Datacenter", src:"ab/audio/03_dimitri_franglish_datacenter_48k.wav", note:"Code-switching multilingual character speech via OmniVoice Q5_0."}},
    {{label:"Qwen3-TTS 1.7B Streaming", src:"ab/audio/04_qwen3_tts_three_tiers_48k.wav", note:"Commercial Apache-2.0 streaming TTS with stateful CodecStream."}}
  ],
  noise: [
    {{label:"1. Raw (+5 dB Kitchen Fan)", src:"ab/audio/01_noisy_fan_48khz_5db.wav", note:"Original raw mic recording next to a loud kitchen hood fan (DNSMOS 1.19)."}},
    {{label:"2. DPDFNet-8 Natural v3", src:"ab/audio/02_dpdfnet8_48khz_natural_v3.wav", note:"After 3.9 MiB CPU per-frame denoiser (0 MiB GPU)."}},
    {{label:"3. + LavaSR v2 48 kHz", src:"ab/audio/03_dpdfnet8_plus_lavasr_v2_48khz.wav", note:"Coupled 48 kHz studio restoration at 311x real-time (DNSMOS 3.29)."}}
  ],
  restore: [
    {{label:"1. Before (Muffled Intercom)", src:"ab/audio/05a_overtone_before_muffled_48k.wav", note:"Heavily band-limited muffled input missing everything above 4 kHz."}},
    {{label:"2. After Overtone 48 kHz", src:"ab/audio/05b_overtone_after_restored_48k.wav", note:"Rebuilds +42.9 dB of >8 kHz studio air offline in pure C++20 (corr=1.000000)."}}
  ],
  design: [
    {{label:"Whisper (British Male)", src:"ab/audio/04a_omni_vd_whisper.wav", note:"Described purely in text with zero reference audio (OmniVoice Q5_0)."}},
    {{label:"Warm US Female", src:"ab/audio/04b_omni_vd_female_us.wav", note:"Text-prompted voice design, zero cloning clip required."}},
    {{label:"Elderly + [sigh]", src:"ab/audio/04c_omni_vd_elderly_sigh.wav", note:"Natural paralinguistic [sigh] tag generated natively offline."}}
  ],
  multi: [
    {{label:"French", src:"ab/audio/05a_omni_fr.wav", note:"Native offline French via OmniVoice Q5_0 (600+ languages supported)."}},
    {{label:"Bosnian", src:"ab/audio/05b_omni_bs.wav", note:"Native Bosnian with rolled r (DNSMOS SIG 3.60 / BAK 4.20)."}},
    {{label:"Serbian", src:"ab/audio/05c_omni_sr_cyr.wav", note:"Cyrillic Serbian synthesized natively offline."}},
    {{label:"Arabic", src:"ab/audio/05d_omni_ar.wav", note:"Native offline Arabic synthesis."}},
    {{label:"Romanian", src:"ab/audio/05e_omni_ro.wav", note:"Native offline Romanian synthesis."}}
  ],
  math: [
    {{label:"Spoken Math & Code", src:"ab/audio/06_kokoro_spoken_math_code.wav", note:"Reads C++20, GGUF, TFLOPS, g/ml/kcal, and equations cleanly via shared TextNormalizer."}},
    {{label:"UK Studio (bm_george)", src:"ab/audio/bm_george_studio.wav", note:"Kokoro-82M at 13.5x real-time (54 built-in voices)."}},
    {{label:"Spanish (ef_dora)", src:"ab/audio/ef_dora_spanish.wav", note:"Kokoro-82M Spanish voice."}}
  ]
}};

const audioEl = document.getElementById("mainAudio");
const clipPills = document.getElementById("clipPills");
const clipMeta = document.getElementById("clipMeta");
function renderAudioCat(cat, autoPlay) {{
  document.querySelectorAll("#audioCats .audio-cat").forEach(b => b.classList.toggle("active", b.dataset.cat === cat));
  const list = AUDIO_DATA[cat];
  clipPills.innerHTML = "";
  list.forEach((c, i) => {{
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "clip-pill" + (i === 0 ? " active" : "");
    btn.textContent = c.label;
    btn.addEventListener("click", () => selectClip(c, btn, true));
    clipPills.appendChild(btn);
  }});
  selectClip(list[0], clipPills.firstChild, autoPlay);
}}
function selectClip(c, btn, playNow) {{
  clipPills.querySelectorAll(".clip-pill").forEach(b => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  clipMeta.innerHTML = "<strong>" + c.label + ":</strong> " + c.note;
  if (audioEl.getAttribute("src") !== c.src) {{ audioEl.src = c.src; }}
  if (playNow) {{ audioEl.play().catch(() => {{}}); }}
}}
document.querySelectorAll("#audioCats .audio-cat").forEach(b => {{
  b.addEventListener("click", () => renderAudioCat(b.dataset.cat, false));
}});
renderAudioCat("acting", false);

// 2. 6-Stage Pipeline & Model Explorer
let curStageId = "tts";
let curModelId = "omnivoice";
let curTab = "overview";
const stageFlow = document.getElementById("stageFlow");
const duplexBtn = document.getElementById("duplexBtn");
const modelList = document.getElementById("modelList");
const modelDetail = document.getElementById("modelDetail");

function renderExplorer() {{
  stageFlow.innerHTML = "";
  STAGES.filter(st => st.num > 0).forEach(st => {{
    const b = document.createElement("button");
    b.type = "button";
    b.className = "stage-btn" + (st.id === curStageId ? " active" : "");
    b.innerHTML = '<div class="sn">STAGE ' + st.num + '</div><span class="sh">' + st.human + '</span><span class="st">' + st.tech + '</span>';
    b.addEventListener("click", () => {{ curStageId = st.id; curModelId = st.models[0].id; renderExplorer(); }});
    stageFlow.appendChild(b);
  }});
  duplexBtn.classList.toggle("active", curStageId === "full-duplex");
  const stObj = STAGES.find(s => s.id === curStageId) || STAGES[0];
  let mObj = stObj.models.find(m => m.id === curModelId) || stObj.models[0];
  curModelId = mObj.id;

  modelList.innerHTML = "";
  stObj.models.forEach(m => {{
    const b = document.createElement("button");
    b.type = "button";
    b.className = "m-item" + (m.id === curModelId ? " active" : "");
    b.innerHTML = "<strong>" + m.name + "</strong><span>" + m.size + "</span>";
    b.addEventListener("click", () => {{ curModelId = m.id; renderExplorer(); }});
    modelList.appendChild(b);
  }});

  const bodyHtml = curTab === "overview"
    ? '<p style="margin:0 0 12px;font-size:14.5px;color:var(--text)"><strong style="color:var(--white)">Best for:</strong> ' + mObj.best_for + '</p>' +
      '<div class="spec-row">' +
        '<div class="spec-box"><div class="spec-k">SIZE ON DISK</div><div class="spec-v">' + mObj.size + '</div></div>' +
        '<div class="spec-box"><div class="spec-k">MEASURED SPEED</div><div class="spec-v">' + mObj.speed + '</div></div>' +
        '<div class="spec-box"><div class="spec-k">LANGUAGES</div><div class="spec-v">' + mObj.languages + '</div></div>' +
      '</div>' +
      '<div class="cmd-bar">$ ' + mObj.cmd + '</div>'
    : '<p style="margin:0 0 10px;font-size:14px"><strong style="color:var(--white)">What we changed:</strong> ' + mObj.what_we_did + '</p>' +
      '<p style="margin:0 0 10px;font-size:14px"><strong style="color:var(--white)">Before vs After:</strong> ' + mObj.before_after + '</p>' +
      '<div class="ruled-note"><strong>Tested &amp; Ruled Out</strong>' + mObj.ruled_out + '</div>' +
      '<p style="margin:12px 0 0;font-size:12.5px" class="mono"><a style="color:var(--accent)" target="_blank" rel="noopener" href="https://huggingface.co/' + mObj.hf_repo + '">Hugging Face: ' + mObj.hf_repo + ' &nearr;</a></p>';

  modelDetail.innerHTML =
    '<div class="m-top"><div><h3>' + mObj.name + '</h3><span class="m-lic">' + mObj.license + '</span></div>' +
    '<div class="mode-switch"><button type="button" class="mode-btn' + (curTab==="overview"?" active":"") + '" data-t="overview">Overview</button>' +
    '<button type="button" class="mode-btn' + (curTab==="eng"?" active":"") + '" data-t="eng">Engineering</button></div></div>' + bodyHtml;
  modelDetail.querySelectorAll(".mode-btn").forEach(b => b.addEventListener("click", () => {{ curTab = b.dataset.t; renderExplorer(); }}));
}}
duplexBtn.addEventListener("click", () => {{ curStageId = "full-duplex"; curModelId = "edgein-omni"; renderExplorer(); }});
renderExplorer();

// 3. Real-Room Waveform Flows (Rev 21)
const RW_SCENARIOS = [
  {{
    summary: "All 3 stages run on CPU (0 MiB GPU). Verified live with continuous YouTube playback on desk speakers.",
    steps: [
      {{k:"RAW MIC", t:"YouTube + You", s:"Voice buried in TV", sub:"Before cleanup", n:18, v:12}},
      {{k:"1. LOOPBACK AEC", t:"Subtracts speaker", s:"-30.2 dB echo cut", sub:"PipeWire/Pulse monitor", n:6, v:15}},
      {{k:"2. VOXLOCK", t:"Locks your voice", s:"18.3% -> 1.1% errors", sub:"Matches owner voiceprint", n:1.5, v:20, hi:true}},
      {{k:"3. SIDECHAT GATE", t:"Drops TV chatter", s:"0% TV false replies", sub:"Checks if addressed", n:0, v:20}}
    ]
  }},
  {{
    summary: "Neural SAVA closes finished commands in 224 ms while holding patiently when you pause mid-thought.",
    steps: [
      {{k:"LIVE SPEECH", t:"Pauses & Water", s:"Noise resets timers", sub:"Kitchen fan / sink", n:14, v:15}},
      {{k:"1. SAVA EOT", t:"Reads voice tone", s:"-770 ms faster close", sub:"26.4 MiB Q8_0 CPU", n:4, v:18, hi:true}},
      {{k:"2. UTF-8 GUARD", t:"No English veto", s:"Multilingual safe", sub:"Arabic / CJK / EU", n:1, v:20}},
      {{k:"3. BARGE-IN", t:"Owner interrupt", s:"Stops AI mid-word", sub:"Ignores speaker echo", n:0, v:20}}
    ]
  }},
  {{
    summary: "WeSpeaker verifies who spoke across rooms and Nemotron-3 separates up to 8 overlapping speakers live.",
    steps: [
      {{k:"ROOM AUDIO", t:"Multiple Voices", s:"Overlapping talkers", sub:"Meetings & family", n:16, v:14}},
      {{k:"1. WESPEAKER", t:"Voiceprint Match", s:"0.00% EER far-field", sub:"12.7 MiB F16 CPU", n:5, v:18}},
      {{k:"2. NEMOTRON-3", t:"8-Speaker Labels", s:"360x RT GPU / 140x CPU", sub:"10 ms frame tracking", n:2, v:20, hi:true}},
      {{k:"3. TRANSCRIPT", t:"Named Speaker Log", s:"Owner + Guest IDs", sub:"Zero cloud upload", n:0, v:20}}
    ]
  }},
  {{
    summary: "One shared pronunciation & nutrition-unit TextNormalizer feeds every TTS engine cleanly.",
    steps: [
      {{k:"RAW LLM TEXT", t:"241.3g & 500ml", s:"Awkward abbreviations", sub:"Code, units, names", n:10, v:12}},
      {{k:"1. NORMALIZER", t:"Spoken Units", s:"grams / ml / kcal", sub:"Preserves 5G & ML", n:3, v:18, hi:true}},
      {{k:"2. LEXICON", t:"Custom Terms", s:"GGUF, C++20, TFLOPS", sub:"User hotwords + IPA", n:1, v:20}},
      {{k:"3. ANY TTS", t:"Natural Speech", s:"Shared by all 7 TTS", sub:"Zero per-model hacks", n:0, v:20}}
    ]
  }},
  {{
    summary: "Clone any voice or direct emotions in pure C++20, then upscale cleanly to 48 kHz studio bandwidth.",
    steps: [
      {{k:"24 kHz TTS", t:"OmniVoice / Breeze", s:"Zero-shot + acting", sub:"440 ms Clause-1 start", n:8, v:15}},
      {{k:"1. HIGGSDAC F16", t:"Lossless Vocoder", s:"282x RT shared DAC", sub:"42.7 MiB F16", n:3, v:18}},
      {{k:"2. AP-BWE / LAVA", t:"48 kHz Air Restore", s:"corr=0.9998 / 311x RT", sub:"8.5 kHz safe crossover", n:0, v:20, hi:true}},
      {{k:"3. STUDIO WAV", t:"24/32-Bit Export", s:"Zero Python / ffmpeg", sub:"Clean headroom", n:0, v:20}}
    ]
  }},
  {{
    summary: "Keep voice lightweight on CPU and unload TTS VRAM when asleep so a 35B MoE LLM stays hot on one box.",
    steps: [
      {{k:"32 GiB BOX", t:"OS + Local LLM", s:"Tight VRAM budget", sub:"18-22 GiB for LLM", n:16, v:10}},
      {{k:"1. CPU FRONTEND", t:"0 MiB GPU Load", s:"DPDF + SAVA + Wake", sub:"All on CPU threads", n:5, v:16}},
      {{k:"2. IDLE SLEEP", t:"Auto VRAM Release", s:"0 MiB GPU asleep", sub:"Wakes on hotword", n:1, v:20, hi:true}},
      {{k:"3. CO-EXIST", t:"6+ GiB Free", s:"0 GPU resets 24/7", sub:"1 binary + llama.cpp", n:0, v:20}}
    ]
  }}
];

function miniWaveSvg(nAmp, vAmp) {{
  let bars = "";
  for (let i = 0; i < 18; i++) {{
    const x = 6 + i * 10;
    const t = i / 17;
    const env = Math.exp(-Math.pow((t - 0.5) / 0.19, 2));
    const nh = nAmp * (0.55 + 0.45 * Math.abs(Math.sin(i * 1.9)));
    const vh = vAmp * env * (0.65 + 0.35 * Math.abs(Math.cos(i * 2.2)));
    if (nh > 1) bars += '<rect x="' + x + '" y="' + (28 - nh).toFixed(1) + '" width="5" height="' + (nh*2).toFixed(1) + '" rx="1.5" fill="#475166"/>';
    if (vh > 1) bars += '<rect x="' + x + '" y="' + (28 - vh).toFixed(1) + '" width="5" height="' + (vh*2).toFixed(1) + '" rx="1.5" fill="#f07d22"/>';
  }}
  return '<svg viewBox="0 0 190 56" width="100%" height="56">' + bars + '</svg>';
}}
function renderRw(idx) {{
  document.querySelectorAll("#rwTabs .tab").forEach(t => t.classList.toggle("active", Number(t.dataset.rw) === idx));
  const sc = RW_SCENARIOS[idx];
  document.getElementById("rwSummary").textContent = sc.summary;
  document.getElementById("rwSteps").innerHTML = sc.steps.map(st =>
    '<div class="rw-step' + (st.hi ? ' hi' : '') + '"><div class="rw-k">' + st.k + '</div><div class="rw-t">' + st.t + '</div>' +
    '<div class="rw-wave">' + miniWaveSvg(st.n, st.v) + '</div><div class="rw-stat">' + st.s + '</div><div class="rw-sub">' + st.sub + '</div></div>'
  ).join("");
}}
document.querySelectorAll("#rwTabs .tab").forEach(t => t.addEventListener("click", () => renderRw(Number(t.dataset.rw))));
renderRw(0);

// 4. Machine Memory Budget Stacker (Rev 17)
let memRam = 32, memRt = "native", memTier = 1;
const MODEL_LINK_MAP = {{
  "dpdfnet8-q8_0": ["clean-mic", "dpdfnet"],
  "sava-q8_0": ["wake-turn", "sava"],
  "openwakeword": ["wake-turn", "openwakeword"],
  "wespeaker-resnet34-f16": ["speaker-id", "wespeaker"],
  "cohere-transcribe-2.0-nano-q5_0": ["stt", "cohere-nano"],
  "omnivoice-q5_0": ["tts", "omnivoice"],
  "higgs-dac-decoder-f16": ["tts", "reverb-tts"],
  "lavasr-v2-q8_0": ["studio-48k", "lavasr"],
  "nemotron-3-diarization-q8_0": ["speaker-id", "nemotron-diar"],
  "voxlock-q8_0": ["clean-mic", "voxlock"],
  "ap-bwe-24k-48k-q8_0": ["studio-48k", "ap-bwe"],
  "overtone-base-q8_0": ["studio-48k", "overtone"]
}};
function renderMemory() {{
  const t = TIERS[memTier];
  const osGib = memRam <= 8 ? 2.5 : 3.5;
  const docGib = memRt === "docker" ? 2.0 : 0.0;
  const llmGib = memRam <= 8 ? 2.8 : (memRam <= 16 ? 6.5 : 19.5);
  const voiceGib = Number(((t.voice_cpu_ram_mib + t.voice_gpu_vram_mib) / 1024).toFixed(2));
  const used = osGib + docGib + llmGib + voiceGib;
  const free = Math.max(0, Number((memRam - used).toFixed(1)));
  const pct = v => Math.max(0, Math.min(100, (v / memRam) * 100)).toFixed(1) + "%";

  const chips = (t.models || []).map(m => {{
    const name = typeof m === "string" ? m : m.name;
    const sz = typeof m === "string" ? "" : " (" + m.disk_mib + " MiB)";
    return '<button type="button" class="mem-chip" data-m="' + name + '">' + name + sz + '</button>';
  }}).join("");

  document.getElementById("memBody").innerHTML =
    '<div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:10px">' +
      '<div><strong style="font-size:17px;color:var(--white)">' + t.label + '</strong><span style="margin-left:10px;font-size:13px;color:var(--muted)">Disk pack: ' + t.disk_mib + ' MiB</span></div>' +
      '<div class="mono" style="font-size:14px;color:var(--accent)">' + (free > 0.5 ? free + ' GiB free headroom' : 'Tight fit: reduce LLM or drop Docker') + '</div>' +
    '</div>' +
    '<div class="stack-bar">' +
      '<div class="stack-seg s-os" style="width:' + pct(osGib) + '" title="OS"></div>' +
      '<div class="stack-seg s-doc" style="width:' + pct(docGib) + '" title="Docker/VM"></div>' +
      '<div class="stack-seg s-llm" style="width:' + pct(llmGib) + '" title="Local LLM"></div>' +
      '<div class="stack-seg s-voice" style="width:' + pct(voiceGib) + '" title="llama-voice.cpp"></div>' +
      '<div class="stack-seg s-free" style="width:' + pct(free) + '" title="Free"></div>' +
    '</div>' +
    '<div class="legend">' +
      '<span><i class="s-os"></i>OS: ' + osGib + ' GiB</span>' +
      (docGib > 0 ? '<span><i class="s-doc"></i>Docker/VM: ' + docGib + ' GiB</span>' : '') +
      '<span><i class="s-llm"></i>Local LLM: ' + llmGib + ' GiB</span>' +
      '<span><i class="s-voice"></i>llama-voice.cpp: ' + t.voice_cpu_ram_mib + ' MiB CPU + ' + t.voice_gpu_vram_mib + ' MiB GPU (0 MiB GPU asleep)</span>' +
      '<span><i class="s-free" style="border:1px solid var(--line2)"></i>Free: ' + free + ' GiB</span>' +
    '</div>' +
    '<div style="font-size:12.5px;color:var(--muted)">Included verified GGUFs (click any model to inspect in Explorer):</div>' +
    '<div class="mem-models">' + chips + '</div>' +
    '<div class="cmd-bar">$ llama-voice-cli --download ' + (memTier===0?"tier1-cpu":memTier===1?"tier2-allrounder":"tier3-studio") + ' --models-dir models &amp;&amp; llama-voice-server --models-dir models --idle-sleep-s 300</div>';

  document.querySelectorAll(".mem-chip").forEach(c => c.addEventListener("click", () => {{
    const hit = MODEL_LINK_MAP[c.dataset.m];
    if (hit) {{ curStageId = hit[0]; curModelId = hit[1]; renderExplorer(); document.getElementById("pipeline").scrollIntoView({{behavior:"smooth"}}); }}
  }}));
}}
document.querySelectorAll("#ramSeg button").forEach(b => b.addEventListener("click", () => {{
  memRam = Number(b.dataset.ram);
  document.querySelectorAll("#ramSeg button").forEach(x => x.classList.toggle("active", x === b));
  renderMemory();
}}));
document.querySelectorAll("#rtSeg button").forEach(b => b.addEventListener("click", () => {{
  memRt = b.dataset.rt;
  document.querySelectorAll("#rtSeg button").forEach(x => x.classList.toggle("active", x === b));
  renderMemory();
}}));
document.querySelectorAll("#tierSeg button").forEach(b => b.addEventListener("click", () => {{
  memTier = Number(b.dataset.ti);
  document.querySelectorAll("#tierSeg button").forEach(x => x.classList.toggle("active", x === b));
  renderMemory();
}}));
renderMemory();

// 5. What's New accordion + By Version / Start -> Now switch
document.querySelectorAll(".wn-item .wn-row").forEach(btn => {{
  btn.addEventListener("click", () => {{
    const item = btn.closest(".wn-item");
    const open = item.classList.toggle("open");
    btn.setAttribute("aria-expanded", String(open));
    btn.firstElementChild.innerHTML = open ? "&#9662;" : "&#9656;";
  }});
}});
document.querySelectorAll("#wnMode button").forEach(b => b.addEventListener("click", () => {{
  const isVer = b.dataset.m === "ver";
  document.querySelectorAll("#wnMode button").forEach(x => x.classList.toggle("active", x === b));
  document.getElementById("wnVerView").style.display = isVer ? "block" : "none";
  document.getElementById("wnArcView").style.display = isVer ? "none" : "block";
}}));
</script>
</body>
</html>
"""


def build_capabilities_html(facts: dict) -> str:
    ver = facts["target_release"]
    s = facts["summary"]
    stage_rows = []
    for st in facts["stages"]:
        label = f"Stage {st['num']}: {st['human']}" if st["num"] > 0 else "Direct Full-Duplex"
        for m in st["models"]:
            stage_rows.append(
                f"<tr><td class='mono' style='color:var(--accent);white-space:nowrap'>{esc(label)}</td>"
                f"<td style='color:var(--white);font-weight:700'>{esc(m['name'])}<div style='font-size:12px;color:var(--dim);font-weight:400'>{esc(m['license'])}</div></td>"
                f"<td>{esc(m['best_for'])}</td>"
                f"<td class='mono' style='font-size:12px'>{esc(m['size'])}</td>"
                f"<td class='mono' style='font-size:12px'>{esc(m['speed'])}</td></tr>"
            )

    quant_rows = []
    for g in facts["quantization_gates"]:
        quant_rows.append(
            f"<tr><td style='color:var(--white);font-weight:700'>{esc(g['model'])}</td>"
            f"<td class='mono' style='font-size:12px'>{esc(g['dtype'])}</td>"
            f"<td class='mono' style='font-size:12px'>{esc(g['kv_cache_dtype'])}</td>"
            f"<td class='mono' style='font-size:12px'>{esc(g['head_or_vocoder_dtype'])}</td>"
            f"<td>{esc(g['measured_gate'])}</td></tr>"
        )

    ruled_rows = []
    for r in facts["ruled_out"]:
        ruled_rows.append(
            f"<tr><td style='color:var(--white);font-weight:600'>{esc(r['dropped'])}</td>"
            f"<td>{esc(r['measured'])}</td>"
            f"<td>{esc(r['why'])}</td>"
            f"<td style='color:var(--accent)'>{esc(r['replaced_by'])}</td></tr>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Full Capability Index | llama-voice.cpp {esc(ver)}</title>
<meta name="description" content="Complete auto-generated index of all {s['engines_total']} neural models, {s['dsp_stages_total']} DSP stages, quantization parity gates, and ruled-out experiments in llama-voice.cpp {esc(ver)}.">
<style>{SHARED_CSS}</style>
</head>
<body>
<header>
  <div class="wrap nav-in">
    <a class="brand" href="index.html"><span class="brand-dot"></span><span>llama-voice.cpp</span><span class="ver-pill">{esc(ver)}</span></a>
    <nav class="nav-links"><a href="index.html">&larr; Back to Overview</a><a href="#models">All Models</a><a href="#quants">Quantization Gates</a><a href="#ruled-out">Tested &amp; Ruled Out</a></nav>
  </div>
</header>
<main>
  <section class="hero">
    <div class="wrap">
      <div class="kicker">Auto-Generated From docs/facts/latest.json</div>
      <h1>Full Capability Index ({esc(ver)})</h1>
      <p class="sub">Every neural engine, DSP filter, quantization parity receipt, and rejected experiment tracked in one always-current reference page.</p>
    </div>
  </section>

  <section id="models">
    <div class="wrap">
      <h2>All {s['engines_total']} Neural Models &amp; {s['dsp_stages_total']} DSP Stages</h2>
      <div class="panel" style="overflow-x:auto">
        <table class="clean">
          <thead><tr><th>STAGE</th><th>MODEL / LICENSE</th><th>WHAT IT DOES</th><th>FOOTPRINT</th><th>SPEED</th></tr></thead>
          <tbody>{''.join(stage_rows)}</tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="quants">
    <div class="wrap">
      <h2>Quantization Parity &amp; KV-Cache Policy</h2>
      <p class="sub">Zero blind requants: vocoders, neural codecs, and acoustic heads stay at Q8_0 or F16, and tiny voice KV caches stay lossless F16/F32.</p>
      <div class="panel" style="overflow-x:auto">
        <table class="clean">
          <thead><tr><th>MODEL</th><th>WEIGHT DTYPE</th><th>KV CACHE</th><th>HEAD / VOCODER</th><th>MEASURED PARITY GATE</th></tr></thead>
          <tbody>{''.join(quant_rows)}</tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="ruled-out">
    <div class="wrap">
      <h2>Tested &amp; Ruled Out (Negative Results Log)</h2>
      <p class="sub">Approaches we benchmarked, dropped, or superseded with measured numbers.</p>
      <div class="panel" style="overflow-x:auto">
        <table class="clean">
          <thead><tr><th>DROPPED / SUPERSEDED</th><th>MEASURED RESULT</th><th>WHY DROPPED</th><th>REPLACED BY</th></tr></thead>
          <tbody>{''.join(ruled_rows)}</tbody>
        </table>
      </div>
    </div>
  </section>
</main>
<footer><div class="wrap foot-links"><div>Auto-generated from docs/facts/latest.json</div><a href="index.html">&larr; Return to llama-voice.cpp</a></div></footer>
</body>
</html>
"""


def build_readme_md(facts: dict) -> str:
    ver = facts["target_release"]
    s = facts["summary"]
    col_lines = []
    for i, c in enumerate(facts["hf_collections"], 1):
        col_lines.append(f"| **Stage {i if i <= 5 else 'All'}** | **{c['title']}** | {c['description']} | {len(c['items'])} repos |")

    tier_lines = []
    for t in facts["memory_tiers"]:
        tier_lines.append(
            f"| **{t['label']}** | `{t['disk_mib']} MiB` | `{t['voice_cpu_ram_mib']} MiB` CPU + `{t['voice_gpu_vram_mib']} MiB` GPU (`0 MiB` GPU asleep) |"
        )

    stage_lines = []
    for st in facts["stages"]:
        lbl = f"Stage {st['num']}: {st['human']}" if st["num"] > 0 else "Direct Full-Duplex"
        names = ", ".join(m["name"] for m in st["models"])
        stage_lines.append(f"| **{lbl}** | {st['tech']} | {names} |")

    return f"""# llama-voice.cpp ({ver})

**{s['core_pitch']}**

- **Website & Interactive Demos:** {facts['links']['website']}
- **Hugging Face GGUF Collections ({s['hf_gguf_repos_total']} repos, {s['hf_gguf_files_total']} verified GGUFs):** {facts['links']['hf_collection']}
- **Live Interactive Hugging Face Space:** {facts['links']['hf_space']}

---

## Why One Unified Binary?

Typical local voice stacks glue together 4 to 6 separate Python/PyTorch/ONNX services (4 to 8 GiB RAM overhead, fragile venvs, competing GPU memory). `llama-voice.cpp` compiles **all {s['engines_total']} neural models + {s['dsp_stages_total']} CPU acoustic DSPs** into one C++20 binary (`ggml-vulkan`, CUDA, Apple Metal, AVX-512 / AVX2 / NEON) with **zero Python in the hot path** and automatic GPU idle sleep (`0 MiB` VRAM asleep).

## 6 Swappable Pipeline Stages

Swap any engine inside any stage without rewriting your server, Home Assistant Wyoming bridge, OpenAI client, or MCP agent:

| Stage | Technical Role | Included Engines |
| :--- | :--- | :--- |
{chr(10).join(stage_lines)}

## Quick Start (2 Commands, Zero Python)

```bash
# 1. Pull a verified SHA-256 pack (tier1-cpu, tier2-allrounder, or tier3-studio)
llama-voice-cli --download tier2-allrounder --models-dir models

# 2. Launch unified OpenAI HTTP (:10206), Wyoming (:10207/:10301/:10400), MCP (/mcp), and Web Console
llama-voice-server --profile smart-home --models-dir models --sava models/sava-q8_0.gguf --idle-sleep-s 300
```

## Real Machine Memory Tiers

Always plan for your **OS + optional Docker/VM + Local LLM + llama-voice.cpp** together:

| Tier | Disk Pack | Live Voice Memory |
| :--- | :--- | :--- |
{chr(10).join(tier_lines)}

## Hugging Face Model Collections ({s['hf_gguf_repos_total']} Repos)

Every quantized GGUF is gated by measured `F16` parity (`corr`, `WER`, or `DNSMOS`), keeps vocoders/codecs/acoustic heads `>= Q8_0`, keeps tiny KV caches lossless (`F16`/`F32`), and ships alongside its `F16` or `Q8_0` reference:

| Group | Collection | Scope | Size |
| :--- | :--- | :--- | :--- |
{chr(10).join(col_lines)}

## Protocols & Built-In Tools

- **OpenAI HTTP API:** `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/sava`, `/v1/audio/vad`, `/v1/audio/turn`, `/v1/audio/diarize`, `/v1/audio/denoise`, `/v1/audio/restore`
- **Home Assistant Wyoming:** Wake (`:10400`, openWakeWord + custom 616 KiB `--wake-extra` heads), STT (`:10301`, Host Speaker Loopback AEC + per-frame DPDFNet + SAVA neural EOT), TTS (`:10207`)
- **Full-Duplex & Agents:** WebRTC / WebSocket (`/v1/realtime`, `/v1/realtime/edgein`), native `POST /mcp`, `--agent-sock` tool-harness routing
- **Built-In Web Console:** Voice ID Training, TTS Studio, Denoise & Echo Lab, Live Diarize, and Duplex Talk served directly from the binary

## Build From Source (Linux, Windows, macOS)

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure -j1
```

Verified across **{s['ctest_suites_total']} automated test suites** (native + portable `-march=x86-64-v3`, `0` warnings, `0` `%zmm` in portable builds).

## Documentation & Engineering Receipts

- [Engineering Ledger (As-Is State, Incidents, Rejected Experiments & Radar)](docs/ENGINEERING-LEDGER.md)
- [Changelog](CHANGELOG.md)
- [Integrations Guide](docs/INTEGRATIONS.md)
- [Voice Production Playbook](docs/VOICE-PRODUCTION-PLAYBOOK.md)
- [Machine-Readable Facts (`docs/facts/latest.json`)](docs/facts/latest.json)
"""


def build_hf_space(facts: dict) -> tuple[str, str]:
    ver = facts["target_release"]
    s = facts["summary"]
    all_models = []
    for c in facts["hf_collections"]:
        for item in c["items"]:
            if not item.startswith("spaces/") and item not in all_models:
                all_models.append(item)

    readme = "---\n"
    readme += f"title: ArifiLabs llama-voice.cpp {ver} Showcase\n"
    readme += "emoji: 🎙️\n"
    readme += "colorFrom: yellow\n"
    readme += "colorTo: gray\n"
    readme += "sdk: static\n"
    readme += "license: mit\n"
    readme += "pinned: true\n"
    readme += f"short_description: {s['engines_total']} C++20/ggml voice AI engines, 48 kHz demos & 3 tiers\n"
    readme += "models:\n"
    for m in all_models:
        readme += f"  - {m}\n"
    readme += "---\n\n"
    readme += f"# ArifiLabs llama-voice.cpp {ver} Interactive Showcase\n\n"
    readme += f"Auto-generated from `docs/facts/latest.json` ({s['engines_total']} neural models + {s['dsp_stages_total']} CPU DSP stages, {s['hf_gguf_repos_total']} Hugging Face GGUF repos).\n"

    stage_cards = []
    for st in facts["stages"]:
        lbl = f"STAGE {st['num']} &middot; {st['human']}" if st["num"] > 0 else "DIRECT FULL-DUPLEX"
        items = "".join(
            f"<li><a href='https://huggingface.co/{esc(m['hf_repo'])}' target='_blank' rel='noopener'><strong>{esc(m['name'])}</strong></a> &middot; <span class='mono'>{esc(m['size'])}</span></li>"
            for m in st["models"]
        )
        stage_cards.append(
            f"<div class='card'><div class='kicker'>{lbl}</div><p style='margin:0 0 10px;font-size:13px;color:var(--muted)'>{esc(st['summary'])}</p><ul class='mlist'>{items}</ul></div>"
        )

    space_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ArifiLabs llama-voice.cpp {esc(ver)} | Interactive Local Voice AI Showcase</title>
<style>
:root {{
  color-scheme: dark;
  --bg: #0a0b0f; --surface: #11131a; --surface2: #171a24; --line: #222634;
  --white: #f4f6fa; --text: #d0d6e3; --muted: #8c94a8; --accent: #f07d22;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--bg); color: var(--text); font: 400 14.5px/1.55 ui-sans-serif, system-ui, sans-serif; }}
a {{ color: inherit; text-decoration: none; }}
.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--muted); }}
.wrap {{ max-width: 1080px; margin: 0 auto; padding: 36px 22px 52px; }}
.kicker {{ font: 700 11px/1 ui-monospace, monospace; letter-spacing: 0.08em; color: var(--accent); margin-bottom: 8px; }}
h1 {{ margin: 0 0 10px; font-size: 34px; color: var(--white); letter-spacing: -0.025em; }}
h2 {{ margin: 36px 0 12px; font-size: 22px; color: var(--white); }}
.btns {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 18px 0 28px; }}
.btn {{ padding: 10px 16px; border-radius: 9px; font-weight: 700; font-size: 13.5px; background: var(--surface2); border: 1px solid var(--line); color: var(--white); }}
.btn.pri {{ background: var(--accent); color: #0a0b0f; border-color: var(--accent); }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }}
.card {{ background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 18px; }}
.card audio {{ width: 100%; margin-top: 10px; height: 38px; }}
.mlist {{ margin: 0; padding-left: 16px; display: flex; flex-direction: column; gap: 6px; font-size: 13px; }}
.mlist a:hover {{ color: var(--accent); }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kicker">ARIFI LABS &middot; {esc(ver)} &middot; ZERO PYTHON IN HOT PATH</div>
  <h1>llama-voice.cpp ({s['engines_total']} Models + {s['dsp_stages_total']} DSPs)</h1>
  <p style="margin:0;max-width:740px;color:var(--muted)">{esc(s['core_pitch'])}</p>
  <div class="btns">
    <a class="btn pri" href="{esc(facts['links']['website'])}" target="_blank" rel="noopener">Full Interactive Website &nearr;</a>
    <a class="btn" href="{esc(facts['links']['github'])}" target="_blank" rel="noopener">GitHub Repo &nearr;</a>
    <a class="btn" href="{esc(facts['links']['hf_collection'])}" target="_blank" rel="noopener">All {s['hf_gguf_repos_total']} GGUF Repos &nearr;</a>
  </div>

  <h2>Real C++20 48 kHz Audio Samples</h2>
  <div class="grid">
    <div class="card"><strong style="color:var(--white)">Atlas: Cloud API Roast (48 kHz)</strong><div class="mono">Breeze-TTS-2 arifi-q4hq + LavaSR v2</div><audio controls preload="none" src="samples/01_atlas_cloud_roast_48k.wav"></audio></div>
    <div class="card"><strong style="color:var(--white)">Joker: Venv Roast (48 kHz)</strong><div class="mono">Theatrical acting + inline (chuckle)</div><audio controls preload="none" src="samples/02_joker_venv_roast_48k.wav"></audio></div>
    <div class="card"><strong style="color:var(--white)">Dimitri: Franglish Datacenter</strong><div class="mono">OmniVoice Q5_0 (600+ langs)</div><audio controls preload="none" src="samples/03_dimitri_franglish_datacenter_48k.wav"></audio></div>
    <div class="card"><strong style="color:var(--white)">Qwen3-TTS 1.7B Streaming</strong><div class="mono">Apache-2.0 stateful CodecStream</div><audio controls preload="none" src="samples/04_qwen3_tts_three_tiers_48k.wav"></audio></div>
    <div class="card"><strong style="color:var(--white)">Overtone: Before (Muffled)</strong><div class="mono">Band-limited intercom input</div><audio controls preload="none" src="samples/05a_overtone_before_muffled_48k.wav"></audio></div>
    <div class="card"><strong style="color:var(--white)">Overtone: After (48 kHz Restored)</strong><div class="mono">+42.9 dB &gt;8 kHz studio air (corr=1.000000)</div><audio controls preload="none" src="samples/05b_overtone_after_restored_48k.wav"></audio></div>
  </div>

  <h2>6 Swappable Pipeline Stages ({s['hf_gguf_repos_total']} Repos)</h2>
  <div class="grid">{''.join(stage_cards)}</div>
</div>
</body>
</html>
"""
    return space_html, readme


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate staged website, README, and HF Space from docs/facts/latest.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="Staging output directory")
    args = ap.parse_args()

    facts = json.loads(FACTS_PATH.read_text(encoding="utf-8"))
    out = args.out_dir
    (out / "website").mkdir(parents=True, exist_ok=True)
    (out / "hf_space").mkdir(parents=True, exist_ok=True)

    (out / "website" / "index.html").write_text(build_website_index(facts), encoding="utf-8")
    (out / "website" / "capabilities.html").write_text(build_capabilities_html(facts), encoding="utf-8")
    (out / "README.md").write_text(build_readme_md(facts), encoding="utf-8")
    sp_html, sp_readme = build_hf_space(facts)
    (out / "hf_space" / "index.html").write_text(sp_html, encoding="utf-8")
    (out / "hf_space" / "README.md").write_text(sp_readme, encoding="utf-8")

    print(f"Generated all 4 synced surfaces from {FACTS_PATH.relative_to(ROOT)} -> {out}")
    for rel in ("website/index.html", "website/capabilities.html", "README.md", "hf_space/index.html", "hf_space/README.md"):
        p = out / rel
        print(f"  {rel:28s} {p.stat().st_size:7d} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
