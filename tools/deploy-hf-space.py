#!/usr/bin/env python3
"""Deploy the ArifiLabs/llama-voice-showcase interactive Hugging Face Space.

Default mode (`--mode static`): 100% free HF Static Space serving an interactive dark-theme
Audio A/B Listening Studio (DPDFNet Natural Mode + Kokoro-82M Spoken Prose), Honest Memory
Tier Calculator (fdinfo TRUE total), 1600x900 visual flow diagrams, and 1-click CLI/integration
command generator, cross-linked to all ArifiLabs/*-GGUF repos via YAML `models:`.

Optional `--mode docker`: Pure C++20 live llama-voice-server Docker Space (requires HF Pro).

Run with the huggingface-hub tool Python:
  /home/ahmed/.local/share/uv/tools/huggingface-hub/bin/python tools/deploy-hf-space.py
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path
from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent
SPACE_ID = "ArifiLabs/llama-voice-showcase"
COLLECTION_SLUG = "ArifiLabs/local-voice-ai-gguf-6b1a2267c1ca6f3c94fb4723"
BANNER_CACHE = Path("/home/ahmed/.gemini/antigravity/brain/c3287279-5f31-457b-817e-fc1f71198a8e/scratch/hf_revamp/llama-voice-gguf/assets/hero-banner.png")

STATIC_README = """---
title: ArifiLabs llama-voice.cpp Interactive Showcase
emoji: 🎙️
colorFrom: yellow
colorTo: gray
sdk: static
license: mit
pinned: true
short_description: Pure C++20 local voice AI demos, flowcharts & memory guide
models:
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

# ArifiLabs `llama-voice.cpp` Interactive Showcase

Interactive showcase for **[ArifiLabs/llama-voice.cpp](https://github.com/ArifiLabs/llama-voice.cpp)**: 14 native C++20 neural voice engines + 5 zero-VRAM acoustic DSP stages in one binary, with zero Python in the hot path.
"""

STATIC_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ArifiLabs llama-voice.cpp | Interactive Local Voice AI Showcase</title>
<style>
:root{--bg:#090c12;--card:#111622;--card2:#171d2c;--bdr:#243045;--txt:#f1f5f9;--mut:#94a3b8;--acc:#ff7a00;--acc2:#ffb347;--ok:#4ade80;--sky:#38bdf8;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;--sans:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font-family:var(--sans);line-height:1.5}
.wrap{max-width:1160px;margin:0 auto;padding:20px 18px 64px}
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
.ab-row{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}
.ab-btn{flex:1;min-width:120px;padding:9px 10px;border-radius:10px;border:1px solid var(--bdr);background:var(--bg);color:var(--mut);font-weight:700;font-size:12.5px;cursor:pointer;transition:.15s}
.ab-btn.on{background:rgba(255,122,0,.16);color:var(--acc2);border-color:var(--acc)}
audio{width:100%;margin-top:8px}
.tier-tabs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
.tier-btn{padding:9px 14px;border-radius:10px;border:1px solid var(--bdr);background:var(--card2);color:var(--mut);font-weight:700;font-size:13px;cursor:pointer}
.tier-btn.on{background:rgba(74,222,128,.14);color:var(--ok);border-color:var(--ok)}
pre{background:#070a10;border:1px solid var(--bdr);border-radius:10px;padding:13px;font-family:var(--mono);font-size:12px;overflow-x:auto;color:#e2e8f0;margin:10px 0 0;white-space:pre-wrap}
.stat-big{font-family:var(--mono);font-size:26px;font-weight:800;color:var(--ok);margin:4px 0}
.diag-tabs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
.diag-box{border-radius:14px;overflow:hidden;border:1px solid var(--bdr);background:#0b0f17}
.diag-box img{width:100%;display:block}
.repo-card{display:block;text-decoration:none;color:inherit;background:var(--card);border:1px solid var(--bdr);border-radius:12px;padding:14px;transition:.15s}
.repo-card:hover{border-color:var(--acc);transform:translateY(-1px)}
.repo-card b{color:var(--txt);font-size:14px;display:block;margin-bottom:4px}
.repo-card span{color:var(--mut);font-size:12px;display:block}
footer{margin-top:34px;padding-top:16px;border-top:1px solid var(--bdr);color:var(--mut);font-size:12px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <img src="assets/hero-banner.png" alt="ArifiLabs llama-voice.cpp Official GGUF Pack">
    <div class="hero-bar">
      <div>
        <span class="pill ok">32/32 ctest PASS</span>
        <span class="pill acc">56.4x RT Cohere Nano (Vulkan)</span>
        <span class="pill sky">38.9x RT Pure CPU (0 VRAM)</span>
        <span class="pill">Zero Python Runtime</span>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <a class="btn" href="https://huggingface.co/collections/ArifiLabs/local-voice-ai-gguf-6b1a2267c1ca6f3c94fb4723" target="_blank">All 9 GGUF Repos</a>
        <a class="btn sec" href="https://github.com/ArifiLabs/llama-voice.cpp" target="_blank">GitHub Engine</a>
      </div>
    </div>
  </div>

  <h2>1. Live Audio A/B Studio (Real Native C++20 Output)</h2>
  <p class="sub">Every clip below was synthesized or denoised locally by our single C++20 binary on a consumer AMD Radeon 780M mini-PC with zero Python and zero cloud uploads.</p>

  <div class="grid2">
    <div class="card">
      <h3>DPDFNet-8 48 kHz HR Natural Mode v3 (0 MiB VRAM, 19x RT CPU)</h3>
      <p class="sub">Switch live between roaring +5 dB kitchen fan audio, standard neural masking, and Natural Mode v3 (DNSMOS P.835, PESQ &amp; Bark-LSD verified, flat +/-0.3 dB tilt, zero boom or metallic jar).</p>
      <div class="ab-row" id="dpdfBtns">
        <button class="ab-btn on" data-src="https://huggingface.co/ArifiLabs/DPDFNet-GGUF/resolve/main/samples/01_noisy_fan_48khz_5db.wav" data-note="Raw 48 kHz mic input buried in roaring +5 dB broadband kitchen fan &amp; 120 Hz motor hum (DNSMOS OVRL 1.19).">1. Raw Noisy (+5 dB)</button>
        <button class="ab-btn" data-src="https://huggingface.co/ArifiLabs/DPDFNet-GGUF/resolve/main/samples/02_dpdfnet8_48khz_standard.wav" data-note="Standard DPDFNet-8 48 kHz HR Q8_0 mask (4.2 MiB, 0 VRAM): strips fan cleanly with slight -1.1 dB high-band rolloff.">2. Standard Mask</button>
        <button class="ab-btn" data-src="https://huggingface.co/ArifiLabs/DPDFNet-GGUF/resolve/main/samples/03_dpdfnet8_48khz_natural_v3.wav" data-note="Natural Mode v3 (--denoise-natural): phase-invariant SNR + >4.2 kHz gain regularization + adaptive tilt EQ + -58 dB room air (DNSMOS SIG 3.35 / BAK 4.21 / OVRL 3.17 at 5 dB; 3.41 OVRL at 10 dB; Bark-LSD 11.78 vs 12.00; +/-0.3 dB flat tilt).">3. Natural Mode v3</button>
      </div>
      <div id="dpdfNote" class="sub" style="margin:6px 0 4px">Raw 48 kHz mic input buried in roaring +5 dB broadband kitchen fan &amp; 120 Hz motor hum (DNSMOS OVRL 1.19).</div>
      <audio id="dpdfPlayer" controls src="https://huggingface.co/ArifiLabs/DPDFNet-GGUF/resolve/main/samples/01_noisy_fan_48khz_5db.wav"></audio>
    </div>

    <div class="card">
      <h3>Kokoro-82M Multilingual TTS (54 Voices, 9 Languages, 13.5x RT)</h3>
      <p class="sub">Hear native spoken-prose normalization ("2026", "prefill", "API", "72 degree") and multilingual G2P with zero espeak or Python.</p>
      <div class="ab-row" id="kokoroBtns">
        <button class="ab-btn on" data-src="https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF/resolve/main/samples/af_heart_spoken_prose.wav" data-note="US English (af_heart): tests 2026, prefill, API endpoints, and 72 degree spoken-prose normalization.">US: af_heart</button>
        <button class="ab-btn" data-src="https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF/resolve/main/samples/bm_george_studio.wav" data-note="UK English (bm_george): crisp British assistant studio voice on Vulkan0.">UK: bm_george</button>
        <button class="ab-btn" data-src="https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF/resolve/main/samples/ef_dora_spanish.wav" data-note="Native Spanish (ef_dora): pure C++20 Romance G2P with zero external phonemizers.">ES: ef_dora</button>
      </div>
      <div id="kokoroNote" class="sub" style="margin:6px 0 4px">US English (af_heart): tests 2026, prefill, API endpoints, and 72 degree spoken-prose normalization.</div>
      <audio id="kokoroPlayer" controls src="https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF/resolve/main/samples/af_heart_spoken_prose.wav"></audio>
    </div>
  </div>

  <h2>2. Honest Memory & Quickstart Calculator (Linux <code>fdinfo</code> Verified)</h2>
  <p class="sub">We always report TRUE Total Memory (Host CPU RSS + GPU VRAM + GPU GTT) separately from optional external LLMs.</p>

  <div class="card">
    <div class="tier-tabs" id="tierTabs">
      <button class="tier-btn on" data-tier="t1">8 GB Laptop / CPU-Only</button>
      <button class="tier-btn" data-tier="t2">16 GB Studio iGPU / Mac Mini</button>
      <button class="tier-btn" data-tier="t3">48 GB Smart-Home Hub (SER7)</button>
      <button class="tier-btn" data-tier="t4">Zero-Contention LLM Pairing</button>
    </div>
    <div class="grid2">
      <div>
        <div class="sub" id="tierLabel" style="margin-bottom:2px">Tier 1: Lean CPU-Only (0 MiB VRAM)</div>
        <div class="stat-big" id="tierMem">~0.40 GiB TRUE total</div>
        <div id="tierBreak" class="sub">396 to 420 MiB Host CPU RSS + 0 MiB GPU VRAM. Leaves room for a 4B to 8B local LLM.</div>
        <div id="tierEng" class="pill sky">Cohere Nano Q4_K (38.9x RT CPU) + DPDFNet8 + Silero VAD + openWakeWord + WeSpeaker</div>
      </div>
      <div>
        <div style="display:flex;justify-content:space-between;align-items:center">
          <span class="sub" style="margin:0">2-Command Copy-Paste Launch</span>
          <button class="btn sec" id="btnCopyCmd" style="padding:5px 10px;font-size:12px">Copy</button>
        </div>
        <pre id="tierCmd"></pre>
      </div>
    </div>
  </div>

  <h2>3. Architecture & Workflow Diagrams (1600x900)</h2>
  <p class="sub">Inspect the full voice pipeline, spoken-prose normalization, honest memory comparison, and 0.3 s meeting diarization flow.</p>

  <div class="diag-tabs" id="diagTabs">
    <button class="ab-btn on" style="flex:0 0 auto" data-img="assets/01-voice-pipeline-flow.png">1. Full Pipeline Flow</button>
    <button class="ab-btn" style="flex:0 0 auto" data-img="assets/02-spoken-prose-before-after.png">2. Spoken Prose & Pronunciations</button>
    <button class="ab-btn" style="flex:0 0 auto" data-img="assets/03-single-binary-footprint.png">3. Honest Memory vs Python</button>
    <button class="ab-btn" style="flex:0 0 auto" data-img="assets/04-meeting-diarization-flow.png">4. 0.3s Diarization Flow</button>
  </div>
  <div class="diag-box">
    <img id="diagImg" src="assets/01-voice-pipeline-flow.png" alt="llama-voice.cpp visual architecture diagram">
  </div>

  <h2>4. All 9 Dedicated ArifiLabs GGUF Repositories (MIT & Apache-2.0)</h2>
  <p class="sub">Pick a standalone model or grab the 1-command unified bundle.</p>
  <div class="grid3">
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-Nano-GGUF" target="_blank"><b>Cohere-Transcribe-2.0-Nano-GGUF</b><span>273 MiB Q4_K (38.9x RT CPU), 315 MiB Q5_0 (56.4x RT Vulkan), Q8_0</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Cohere-Transcribe-2.0-GGUF" target="_blank"><b>Cohere-Transcribe-2.0-GGUF</b><span>1.43 GiB Q5_0 max-accuracy dictation (6.5% WER, 3.4% name error)</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Kokoro-82M-GGUF" target="_blank"><b>Kokoro-82M-GGUF</b><span>54 voices across 9 languages (F16 + 162 MiB Q8_0), 160 ms lazy load</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/DPDFNet-GGUF" target="_blank"><b>DPDFNet-GGUF (First on HF)</b><span>All 5 Ceva-IP 16 kHz & 48 kHz Q8_0 denoisers with Natural Mode (0 VRAM)</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/WeSpeaker-ResNet34-LM-GGUF" target="_blank"><b>WeSpeaker-ResNet34-LM-GGUF</b><span>12.7 MiB speaker biometrics & 37.3x RT multi-speaker diarization</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/openWakeWord-GGUF" target="_blank"><b>openWakeWord-GGUF (First on HF)</b><span>4.71 MiB 5-wake bundle, 92.2% hard recall, 0/81 TV false wakes</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Silero-VAD-v5-GGUF" target="_blank"><b>Silero-VAD-v5-GGUF</b><span>1.18 MiB MIT neural VAD powering Smart-EOS & style-aware barge-in</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/Whisper-Tiny-GGUF" target="_blank"><b>Whisper-Tiny-GGUF</b><span>36.9 MiB Q5_0 MIT 99-language fallback for tiny 2 to 4 GB devices</span></a>
    <a class="repo-card" href="https://huggingface.co/ArifiLabs/llama-voice-gguf" target="_blank"><b>llama-voice-gguf (Turnkey Pack)</b><span>All-in-one bundle powering llama-voice-cli --download smart-home-pack</span></a>
  </div>

  <footer>
    <span>Built by Arifi Labs on consumer AMD Radeon 780M iGPU hardware (SER7). Zero cloud lock-in.</span>
    <span>MIT Engine | MIT & Apache-2.0 GGUFs</span>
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
bindAudioGroup('dpdfBtns', 'dpdfNote', 'dpdfPlayer');
bindAudioGroup('kokoroBtns', 'kokoroNote', 'kokoroPlayer');

const tiers = {
  t1: {
    label: 'Tier 1: Lean CPU-Only (Any 8 GB laptop or mini-PC)',
    mem: '~0.40 GiB TRUE total',
    brk: '396 to 420 MiB Host CPU RSS + 0 MiB GPU VRAM. Leaves room for a 3 to 5 GiB local 4B to 8B LLM.',
    eng: 'Cohere Nano Q4_K (38.9x RT CPU) + DPDFNet8 + Silero VAD + openWakeWord + WeSpeaker',
    cmd: 'llama-voice-cli --download smart-home-cpu-pack --models-dir models\nllama-voice-server --profile smart-home-cpu --models-dir models'
  },
  t2: {
    label: 'Tier 2: Studio iGPU (16 GB Ryzen mini-PC or Mac Mini)',
    mem: '~0.78 GiB active (~0.20 GiB asleep)',
    brk: '~210 MiB CPU RSS + ~570 MiB GPU (drops to 0 MiB VRAM with --idle-sleep-s 300). Fits a 6 to 9 GiB 8B to 14B LLM.',
    eng: 'Cohere Nano Q5_0 (56.4x RT) + Lazy Kokoro-82M (54 voices) + DPDFNet8 + VAD + Wake + WeSpeaker',
    cmd: 'llama-voice-cli --download smart-home-pack --models-dir models\nllama-voice-server --profile smart-home --models-dir models --idle-sleep-s 300'
  },
  t3: {
    label: 'Tier 3: 8-Engine Always-Hot Smart-Home Hub (48 GB SER7)',
    mem: '1.18 GiB TRUE total (post-E2E live)',
    brk: '200 MiB CPU RSS + 758 MiB GPU VRAM + 248 MiB GPU GTT (320 MiB auto-shrink scratch ceiling: zero mid-reply churn, reclaims >320 MiB spikes). External LLM accounted separately (~20.9 GiB single-engine 35B on :8080).',
    eng: '8 hot engines: Reverb Q8_0 + 16 moods + Kale + Lazy Kokoro + Cohere Nano + DPDFNet8 + AEC + Wake + VAD + Sidechat',
    cmd: 'llama-voice-server --profile smart-home --models-dir models \\\n  --idle-sleep-s 0 --pronunciations-file ./pronunciations.json \\\n  --wake-prewarm-url http://127.0.0.1:8080'
  },
  t4: {
    label: 'Zero-Contention Co-Execution Alongside Local llama.cpp (:8080)',
    mem: '0 MiB GPU contention during LLM turns',
    brk: 'Pins STT and WeSpeaker to dedicated CPU cores (4-7) and silently wakes sleeping :8080 LLM cold experts on wake detection.',
    eng: '--stt-cpu + --speaker-id-cpu + --cpu-affinity 4-7 + --wake-prewarm-url http://127.0.0.1:8080',
    cmd: 'llama-voice-server --stt models/cohere-transcribe-2.0-nano-q4_k.gguf --stt-cpu \\\n  --speaker-id models/wespeaker-resnet34-f16.gguf --speaker-id-cpu \\\n  --kokoro models/kokoro-82m-f16.gguf --lazy-kokoro --cpu-affinity 4-7 \\\n  --wake models/openwakeword.gguf --wake-prewarm-url http://127.0.0.1:8080'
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


def stage_static_space(dst: Path) -> None:
    assert "\u2014" not in STATIC_HTML and "\u2013" not in STATIC_HTML
    assert "\u2014" not in STATIC_README and "\u2013" not in STATIC_README
    (dst / "README.md").write_text(STATIC_README, encoding="utf-8")
    (dst / "index.html").write_text(STATIC_HTML, encoding="utf-8")
    assets = dst / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    # Render 1600x900 PNGs directly from canonical docs/facts/v0.5.0.json
    import subprocess
    subprocess.run(
        ["python3", str(REPO_ROOT / "tools" / "gen-release-visuals.py"),
         "--facts", str(REPO_ROOT / "docs" / "facts" / "v0.5.0.json"),
         "--out-dir", str(dst / "_svgs_tmp"),
         "--png-dir", str(assets)],
        check=True,
    )
    shutil.rmtree(dst / "_svgs_tmp", ignore_errors=True)
    banner_src = None
    for cand in (
        Path("/tmp/hf-v050-final/llama-voice-gguf/assets/hero-banner.png"),
        BANNER_CACHE,
        REPO_ROOT / "docs" / "assets" / "arifi-llamavoice-hero.png",
    ):
        if cand.exists():
            banner_src = cand
            break
    if banner_src is not None:
        shutil.copy2(banner_src, assets / "hero-banner.png")
    else:
        shutil.copy2(assets / "01-voice-pipeline-flow.png", assets / "hero-banner.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="lv_hf_space_") as tmp:
        stage = Path(tmp)
        stage_static_space(stage)
        n_files = sum(1 for p in stage.rglob("*") if p.is_file())
        print(f"Staged {n_files} files for static Space {SPACE_ID}")
        if args.dry_run:
            return

        api = HfApi()
        api.create_repo(repo_id=SPACE_ID, repo_type="space", space_sdk="static", exist_ok=True, private=False)
        info = api.upload_folder(
            repo_id=SPACE_ID,
            repo_type="space",
            folder_path=str(stage),
            commit_message="Deploy ArifiLabs llama-voice.cpp interactive showcase Space (audio A/B, footprint calculator, diagrams)",
            delete_patterns=["*"],
        )
        print(f"Uploaded Space: {info.commit_url}")
        try:
            api.add_collection_item(
                collection_slug=COLLECTION_SLUG,
                item_id=SPACE_ID,
                item_type="space",
                note="Interactive audio A/B studio, honest memory tier calculator & 1600x900 visual flowcharts.",
                exists_ok=True,
            )
            print(f"Added {SPACE_ID} to collection {COLLECTION_SLUG}")
        except Exception as e:
            print(f"Note: collection add skipped ({e})")
        rt = api.get_space_runtime(SPACE_ID)
        print(f"Space runtime stage: {rt.stage} | URL: https://huggingface.co/spaces/{SPACE_ID}")


if __name__ == "__main__":
    main()
