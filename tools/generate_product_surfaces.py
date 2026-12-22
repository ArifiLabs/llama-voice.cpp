#!/usr/bin/env python3
"""Unified Product Surface Generator for ArifiLabs/llama-voice.cpp.

Hydrates the SHA-256 locked design template (tools/site_templates/index.template.html) from
docs/facts/latest.json so future updates ONLY touch docs/facts/latest.json and NEVER rewrite CSS/HTML:
  1. Website (website/index.html + website/capabilities.html + website/assets/locked/*)
  2. Hugging Face Static Showcase Space (hf_space/index.html + hf_space/README.md + hf_space/assets/locked/*)
     using the EXACT same full locked interactive experience as the Website!
  3. GitHub README.md (clean ~135 lines with 6-stage visual banner + real built-in Web Console screenshot)

Never overwrites live files unless explicitly copied/deployed after visual review & linter pass.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FACTS_PATH = ROOT / "docs" / "facts" / "latest.json"
TPL_DIR = ROOT / "tools" / "site_templates"
TPL_HTML = TPL_DIR / "index.template.html"
TPL_LOCK = TPL_DIR / "TEMPLATE.lock"
LOCKED_ASSETS_DIR = TPL_DIR / "assets"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def verify_template_lock() -> str:
    if not TPL_HTML.exists() or not TPL_LOCK.exists():
        raise RuntimeError("Missing tools/site_templates/index.template.html or TEMPLATE.lock")
    lock = json.loads(TPL_LOCK.read_text(encoding="utf-8"))
    actual = hashlib.sha256(TPL_HTML.read_bytes()).hexdigest()
    expected = lock.get("sha256", "")
    if actual != expected:
        raise RuntimeError(
            f"TEMPLATE.lock mismatch! index.template.html sha256={actual[:16]} != lock {expected[:16]}. "
            "Do not silently rewrite locked HTML/CSS without explicit visual approval."
        )
    return TPL_HTML.read_text(encoding="utf-8")


def hydrate_locked_page(template: str, facts: dict, mode: str) -> str:
    ver = facts["target_release"]
    s = facts["summary"]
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

    if mode == "hf-space":
        repls = {
            "{{SURFACE_MODE}}": "hf-space",
            "{{PAGE_TITLE}}": f"ArifiLabs llama-voice.cpp {ver} | Interactive Local Voice AI Showcase",
            "{{PAGE_DESC}}": s["core_pitch"],
            "{{CANONICAL_URL}}": facts["links"]["hf_space"],
            "{{VERSION}}": ver,
            "{{FONT_PREFIX}}": "assets/",
            "{{MASCOT_SRC}}": "assets/mascot-sister-llama.webp",
            "{{SITE_ASSETS}}": "assets/locked",
            "{{AUDIO_PREFIX}}": "samples/",
            "{{CAPABILITIES_HREF}}": facts["links"]["website"] + "capabilities.html",
            "{{LD_JSON}}": ld_json,
            "{{FACTS_JSON}}": json.dumps(facts, ensure_ascii=False),
        }
    else:
        repls = {
            "{{SURFACE_MODE}}": "website",
            "{{PAGE_TITLE}}": f"llama-voice.cpp {ver} | Local C++20 Voice AI Engine by Arifi Labs",
            "{{PAGE_DESC}}": (
                f"One C++20 binary with {s['engines_total']} swappable local voice AI models and "
                f"{s['dsp_stages_total']} CPU DSP stages: denoise, echo cancel, neural turn-taking, STT, speaker ID, TTS, and 48 kHz restore."
            ),
            "{{CANONICAL_URL}}": facts["links"]["website"],
            "{{VERSION}}": ver,
            "{{FONT_PREFIX}}": "../assets/",
            "{{MASCOT_SRC}}": "../assets/mascot-sister-llama.webp?v=ada60db5",
            "{{SITE_ASSETS}}": "assets/locked",
            "{{AUDIO_PREFIX}}": "ab/audio/",
            "{{CAPABILITIES_HREF}}": "capabilities.html",
            "{{LD_JSON}}": ld_json,
            "{{FACTS_JSON}}": json.dumps(facts, ensure_ascii=False),
        }

    out = template
    for k, v in repls.items():
        out = out.replace(k, v)
    return out


def build_capabilities_html(facts: dict) -> str:
    ver = facts["target_release"]
    s = facts["summary"]
    stage_rows = []
    for st in facts["stages"]:
        label = f"Stage {st['num']}: {st['human']}" if st["num"] > 0 else "Direct Full-Duplex"
        for m in st["models"]:
            stage_rows.append(
                f"<tr><td class='mono' style='color:#f07d22;white-space:nowrap'>{esc(label)}</td>"
                f"<td style='color:#f4f6fa;font-weight:700'>{esc(m['name'])}<div style='font-size:12px;color:#636b7f;font-weight:400'>{esc(m['license'])}</div></td>"
                f"<td>{esc(m['best_for'])}</td>"
                f"<td class='mono' style='font-size:12px'>{esc(m['size'])}</td>"
                f"<td class='mono' style='font-size:12px'>{esc(m['speed'])}</td></tr>"
            )
    quant_rows = [
        f"<tr><td style='color:#f4f6fa;font-weight:700'>{esc(g['model'])}</td>"
        f"<td class='mono' style='font-size:12px'>{esc(g['dtype'])}</td>"
        f"<td class='mono' style='font-size:12px'>{esc(g['kv_cache_dtype'])}</td>"
        f"<td class='mono' style='font-size:12px'>{esc(g['head_or_vocoder_dtype'])}</td>"
        f"<td>{esc(g['measured_gate'])}</td></tr>"
        for g in facts["quantization_gates"]
    ]
    ruled_rows = [
        f"<tr><td style='color:#f4f6fa;font-weight:600'>{esc(r['dropped'])}</td>"
        f"<td>{esc(r['measured'])}</td><td>{esc(r['why'])}</td>"
        f"<td style='color:#f07d22'>{esc(r['replaced_by'])}</td></tr>"
        for r in facts["ruled_out"]
    ]
    page_title = f"Full Capability Index | llama-voice.cpp {ver}"
    page_desc = (
        f"Complete index of all {s['engines_total']} neural models, {s['dsp_stages_total']} DSP stages, "
        f"quantization parity gates, and ruled-out experiments in llama-voice.cpp {ver}."
    )
    canonical_url = facts["links"]["website"].rstrip("/") + "/capabilities"
    og_image = "https://arifilabs.com/assets/og-llamavoice.jpg"
    cap_ld_json = json.dumps({
        "@context": "https://schema.org",
        "@type": "TechArticle",
        "headline": page_title,
        "name": page_title,
        "url": canonical_url,
        "description": page_desc,
        "image": og_image,
        "inLanguage": "en",
        "about": {
            "@type": "SoftwareApplication",
            "name": "llama-voice.cpp",
            "softwareVersion": ver,
            "applicationCategory": "DeveloperApplication",
            "operatingSystem": "Linux, Windows, macOS",
            "url": facts["links"]["website"],
            "codeRepository": facts["links"]["github"],
        },
        "isPartOf": {"@type": "WebSite", "name": "Arifi Labs", "url": "https://arifilabs.com/"},
        "publisher": {"@type": "Organization", "name": "Arifi Labs", "url": "https://arifilabs.com/"},
    }, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(page_title)}</title>
<meta name="description" content="{esc(page_desc)}">
<link rel="canonical" href="{esc(canonical_url)}">
<link rel="alternate" type="text/plain" title="LLMs.txt" href="/llms.txt">
<meta name="theme-color" content="#060606">
<meta name="color-scheme" content="dark">
<meta property="og:site_name" content="Arifi Labs">
<meta property="og:type" content="website">
<meta property="og:title" content="{esc(page_title)}">
<meta property="og:description" content="{esc(page_desc)}">
<meta property="og:url" content="{esc(canonical_url)}">
<meta property="og:image" content="{esc(og_image)}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:site" content="@ArifiLabs">
<meta name="twitter:title" content="{esc(page_title)}">
<meta name="twitter:description" content="{esc(page_desc)}">
<meta name="twitter:image" content="{esc(og_image)}">
<script type="application/ld+json">{cap_ld_json}</script>
<style>
@font-face {{ font-family: "Arifi Sans"; src: url("../assets/ArifiSans.woff2") format("woff2"); font-weight: 300 800; font-display: swap; }}
@font-face {{ font-family: "Geist Mono"; src: url("../assets/GeistMono.woff2") format("woff2"); font-weight: 400 700; font-display: swap; }}
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #0a0b0f; color: #d0d6e3; font: 400 14.5px/1.55 "Arifi Sans", system-ui, sans-serif; }}
a {{ color: inherit; text-decoration: none; }}
.mono {{ font-family: "Geist Mono", ui-monospace, monospace; }}
header {{ position: sticky; top: 0; background: rgba(10,11,15,0.92); border-bottom: 1px solid #222634; }}
.wrap {{ max-width: 1120px; margin: 0 auto; padding: 0 24px; }}
.nav {{ display: flex; justify-content: space-between; align-items: center; height: 58px; }}
.nav-links {{ display: flex; gap: 20px; font-size: 13.5px; color: #8c94a8; }}
.nav-links a:hover {{ color: #f4f6fa; }}
.pill {{ font: 700 11px/1 "Geist Mono", monospace; color: #f07d22; padding: 4px 8px; border-radius: 6px; background: rgba(240,125,34,0.13); border: 1px solid rgba(240,125,34,0.45); }}
section {{ padding: 44px 0; border-top: 1px solid #161a24; }}
h1 {{ margin: 8px 0 10px; font-size: 36px; color: #f4f6fa; letter-spacing: -0.025em; }}
h2 {{ margin: 0 0 10px; font-size: 24px; color: #f4f6fa; }}
.sub {{ margin: 0 0 18px; color: #8c94a8; }}
.panel {{ background: #11131a; border: 1px solid #222634; border-radius: 14px; overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
th {{ text-align: left; padding: 11px 14px; font: 700 10.5px/1 "Geist Mono", monospace; color: #636b7f; border-bottom: 1px solid #222634; }}
td {{ padding: 12px 14px; border-bottom: 1px solid #1a1e2a; vertical-align: top; }}
tr:last-child td {{ border-bottom: 0; }}
footer {{ border-top: 1px solid #222634; padding: 26px 0 40px; font-size: 13px; color: #8c94a8; }}
</style>
</head>
<body>
<header><div class="wrap nav">
  <a href="index.html" style="display:flex;align-items:center;gap:10px;font-weight:800;color:#f4f6fa">llama-voice.cpp <span class="pill">{esc(ver)}</span></a>
  <div class="nav-links"><a href="index.html">&larr; Back to Overview</a><a href="#models">All Models</a><a href="#quants">Quantization Gates</a><a href="#ruled-out">Tested &amp; Ruled Out</a></div>
</div></header>
<main>
  <section style="border-top:0"><div class="wrap">
    <div class="mono" style="font-size:11px;color:#f07d22;letter-spacing:0.08em">AUTO-GENERATED FROM DOCS/FACTS/LATEST.JSON</div>
    <h1>Full Capability Index ({esc(ver)})</h1>
    <p class="sub">Every neural engine, DSP filter, quantization parity receipt, and rejected experiment in one always-current reference.</p>
  </div></section>
  <section id="models"><div class="wrap">
    <h2>All {s['engines_total']} Neural Models &amp; {s['dsp_stages_total']} DSP Stages</h2>
    <div class="panel"><table><thead><tr><th>STAGE</th><th>MODEL / LICENSE</th><th>WHAT IT DOES</th><th>FOOTPRINT</th><th>SPEED</th></tr></thead><tbody>{''.join(stage_rows)}</tbody></table></div>
  </div></section>
  <section id="quants"><div class="wrap">
    <h2>Quantization Parity &amp; KV-Cache Policy</h2>
    <p class="sub">Zero blind requants: vocoders, neural codecs, and acoustic heads stay at Q8_0 or F16, and tiny voice KV caches stay lossless F16/F32.</p>
    <div class="panel"><table><thead><tr><th>MODEL</th><th>WEIGHT DTYPE</th><th>KV CACHE</th><th>HEAD / VOCODER</th><th>MEASURED PARITY GATE</th></tr></thead><tbody>{''.join(quant_rows)}</tbody></table></div>
  </div></section>
  <section id="ruled-out"><div class="wrap">
    <h2>Tested &amp; Ruled Out (Negative Results Log)</h2>
    <p class="sub">Approaches we benchmarked, dropped, or superseded with measured numbers.</p>
    <div class="panel"><table><thead><tr><th>DROPPED / SUPERSEDED</th><th>MEASURED RESULT</th><th>WHY DROPPED</th><th>REPLACED BY</th></tr></thead><tbody>{''.join(ruled_rows)}</tbody></table></div>
  </div></section>
</main>
<footer><div class="wrap" style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px"><span>Arifi Labs &middot; llama-voice.cpp Capability Index</span><a href="index.html" style="color:#f07d22">&larr; Return to llama-voice.cpp</a></div></footer>
</body>
</html>
"""


def build_readme_md(facts: dict) -> str:
    ver = facts["target_release"]
    s = facts["summary"]
    col_lines = [
        f"| **{i}** | **{c['title']}** | {c['description']} | {len(c['items'])} items |"
        for i, c in enumerate(facts["hf_collections"], 1)
    ]
    tier_lines = [
        f"| **{t['label']}** | `{t['disk_mib']} MiB` | `{t['voice_cpu_ram_mib']} MiB` CPU + `{t['voice_gpu_vram_mib']} MiB` GPU (`0 MiB` GPU asleep) |"
        for t in facts["memory_tiers"]
    ]
    stage_lines = []
    for st in facts["stages"]:
        lbl = f"Stage {st['num']}: {st['human']}" if st["num"] > 0 else "Direct Full-Duplex"
        names = ", ".join(m["name"] for m in st["models"])
        stage_lines.append(f"| **{lbl}** | {st['tech']} | {names} |")
    wn_bullets = [
        f"- **{h['kind']} | {h['title']}** (`{h['surface_gain']}`): {h['human_one_liner']}"
        for h in facts["release_ledger"][0]["highlights"]
    ]

    return f"""# llama-voice.cpp ({ver})

**{s['core_pitch']}**

- **Interactive Website & Live 48 kHz Audio Library:** {facts['links']['website']}
- **Interactive Hugging Face Space (Full Web Showcase):** {facts['links']['hf_space']}
- **Hugging Face GGUF Collections ({s['hf_gguf_repos_total']} repos, {s['hf_gguf_files_total']} verified GGUFs):** {facts['links']['hf_collection']}

![llama-voice.cpp 6-Stage Architecture](docs/assets/v073/01-v073-architecture-overview.png)

---

## Why One Unified Binary?

Typical local voice stacks glue together 4 to 6 separate Python/PyTorch/ONNX services (4 to 8 GiB RAM overhead, fragile venvs, competing GPU memory). `llama-voice.cpp` compiles **all {s['engines_total']} neural models + {s['dsp_stages_total']} CPU acoustic DSPs** into one C++20 binary (`ggml-vulkan`, CUDA, Apple Metal, AVX-512 / AVX2 / NEON) with **zero Python in the hot path** and automatic GPU idle sleep (`0 MiB` VRAM asleep).

## What's New in {ver}

{chr(10).join(wn_bullets)}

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

## Built-In Web Console (Served Directly From the Binary)

Open `http://127.0.0.1:10206/` for Voice ID Training, TTS Studio, Denoise & Echo Lab, Live 8-Speaker Diarization, and Full-Duplex Talk with zero extra frontend setup:

![Built-In Web Console: Live Diarize & Duplex Talk](tools/site_templates/assets/real_ui_diar.png)

## Hugging Face Model Collections ({s['hf_gguf_repos_total']} Repos)

Every quantized GGUF carries a measured `F16` parity receipt (`corr`, `WER`, or `DNSMOS`), keeps vocoders/codecs/acoustic heads `>= Q8_0`, keeps tiny KV caches lossless (`F16`/`F32`), and ships alongside its `F16` or `Q8_0` reference:

| # | Collection | Scope | Size |
| :--- | :--- | :--- | :--- |
{chr(10).join(col_lines)}

## Build From Source (Linux, Windows, macOS)

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure -j1
```

Verified across **{s['ctest_suites_total']} automated test suites** (native + portable `-march=x86-64-v3`, `0` warnings, `0` `%zmm` in portable builds).

## Documentation & Engineering Receipts

- [Engineering Ledger (As-Is State, Incidents, Tested & Ruled Out Log & Radar)](docs/ENGINEERING-LEDGER.md)
- [Changelog](CHANGELOG.md)
- [Integrations Guide](docs/INTEGRATIONS.md)
- [Voice Production Playbook](docs/VOICE-PRODUCTION-PLAYBOOK.md)
- [Single Source of Truth (`docs/facts/latest.json`)](docs/facts/latest.json)
"""


def build_hf_space_readme(facts: dict) -> str:
    ver = facts["target_release"]
    s = facts["summary"]
    all_models = []
    for c in facts["hf_collections"]:
        for item in c["items"]:
            if not item.startswith("spaces/") and item not in all_models:
                all_models.append(item)
    lines = [
        "---",
        f"title: ArifiLabs llama-voice.cpp {ver} Showcase",
        "emoji: 🎙️",
        "colorFrom: yellow",
        "colorTo: gray",
        "sdk: static",
        "license: other",
        "pinned: true",
        f"short_description: {s['engines_total']} C++20/ggml voice AI engines, 48 kHz demos & 3 tiers",
        "models:",
    ]
    for m in all_models:
        lines.append(f"  - {m}")
    lines += [
        "---",
        "",
        f"# ArifiLabs llama-voice.cpp {ver} Interactive Showcase",
        "",
        f"Auto-generated from `docs/facts/latest.json` using the locked Arifi Labs showcase template ({s['engines_total']} neural models + {s['dsp_stages_total']} CPU DSP stages, {s['hf_gguf_repos_total']} Hugging Face GGUF repos).",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate synced Website, HF Space, and GitHub README from docs/facts/latest.json + locked template")
    ap.add_argument("--out-dir", type=Path, required=True, help="Staging output directory")
    args = ap.parse_args()

    template = verify_template_lock()
    facts = json.loads(FACTS_PATH.read_text(encoding="utf-8"))
    out = args.out_dir
    for sub in ("website/assets/locked", "hf_space/assets/locked"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for asset in LOCKED_ASSETS_DIR.glob("*"):
            if asset.is_file():
                shutil.copy2(asset, out / sub / asset.name)

    (out / "website" / "index.html").write_text(hydrate_locked_page(template, facts, "website"), encoding="utf-8")
    (out / "website" / "capabilities.html").write_text(build_capabilities_html(facts), encoding="utf-8")
    (out / "hf_space" / "index.html").write_text(hydrate_locked_page(template, facts, "hf-space"), encoding="utf-8")
    (out / "hf_space" / "README.md").write_text(build_hf_space_readme(facts), encoding="utf-8")
    (out / "README.md").write_text(build_readme_md(facts), encoding="utf-8")

    print(f"Generated exact locked Website + full-parity HF Space + upgraded README -> {out}")
    for rel in ("website/index.html", "website/capabilities.html", "hf_space/index.html", "hf_space/README.md", "README.md"):
        p = out / rel
        print(f"  {rel:28s} {p.stat().st_size:7d} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
