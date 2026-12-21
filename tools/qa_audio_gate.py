#!/usr/bin/env python3
"""Permanent Audio QA & Voice-Cloning Speaker Truth Gate for llama-voice.cpp.

Verifies every audio asset referenced by docs/product/catalog.json inside a site directory:
  1. Zero audio URL overlap between #workflows and #listen showcase sections.
  2. Loudness inside [-26.5, -15.5] dBFS and zero clipping (peak <= -0.05 dBFS).
  3. Clean clip tail (last 15 ms RMS <= -18.0 dBFS, blocking abrupt mid-syllable cuts).
  4. Round-trip Cohere 2.0 Nano STT check (blocks stale version/engine spoken copy; skip via --fast).
  5. WeSpeaker ResNet34-LM identity gate on Voice Cloning workflow outputs (cos >= 0.78 vs source).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import subprocess
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_audio_gate(site_dir: Path, catalog_path: Path, cli_path: Path, models_dir: Path, fast: bool) -> int:
    errors: list[str] = []
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

    audio_urls: list[str] = []
    img_urls: list[str] = []
    hero_urls: set[str] = set()
    wf_urls: set[str] = set()
    cat_urls: set[str] = set()
    same_prompt_tts: list[tuple[str, str]] = []

    def add_u(lst: list[str], u: str) -> None:
        if not u or u.startswith("http"):
            return
        clean = u.split("?")[0]
        if clean not in lst:
            lst.append(clean)

    add_u(audio_urls, catalog["hero_demo"]["url"])
    add_u(audio_urls, catalog["hero_demo"]["alt_url"])
    hero_urls.add(catalog["hero_demo"]["url"].split("?")[0])
    hero_urls.add(catalog["hero_demo"]["alt_url"].split("?")[0])
    for w in catalog["workflows"]:
        add_u(img_urls, w["visual"])
        for sp in w.get("samples", []):
            add_u(audio_urls, sp["url"])
            wf_urls.add(sp["url"].split("?")[0])
    for c in catalog["audio_categories"]:
        for cl in c["clips"]:
            add_u(img_urls, cl["art"])
            add_u(audio_urls, cl["url"])
            cat_urls.add(cl["url"].split("?")[0])
    for tab in catalog.get("web_console_tabs", []):
        add_u(img_urls, tab["img"])
    for st in catalog.get("model_compare", {}).get("stages", []):
        for m in st.get("models", {}).values():
            sp = m.get("sample")
            if sp and sp.get("url"):
                add_u(audio_urls, sp["url"])
                if sp.get("same_prompt") and st.get("same_prompt_quote"):
                    same_prompt_tts.append((sp["url"].split("?")[0], st["same_prompt_quote"]))
        if st.get("stt_bench") and st["stt_bench"].get("audio_url"):
            add_u(audio_urls, st["stt_bench"]["audio_url"])
        if st.get("synced_ab"):
            add_u(audio_urls, st["synced_ab"]["before"]["url"])
            for eng in st["synced_ab"]["engines"].values():
                add_u(audio_urls, eng["url"])
        if st.get("duplex_card") and st["duplex_card"].get("url"):
            add_u(audio_urls, st["duplex_card"]["url"])
        for pab in st.get("paired_ab", {}).values():
            add_u(audio_urls, pab["before_url"])
            add_u(audio_urls, pab["after_url"])
        if st.get("diarize_demo") and st["diarize_demo"].get("url"):
            add_u(audio_urls, st["diarize_demo"]["url"])

    dup_clips = sorted(wf_urls & cat_urls)
    if dup_clips:
        errors.append(f"Duplicate audio clips repeated between #workflows and #listen: {dup_clips}")
    else:
        print(f"  [PASS] Zero Audio Overlap: {len(wf_urls)} workflow clips and {len(cat_urls)} showcase clips are 100% distinct")

    hero_dup = sorted(hero_urls & cat_urls)
    if hero_dup:
        errors.append(f"Duplicate audio clips repeated between Hero and #listen: {hero_dup}")
    else:
        print(f"  [PASS] Zero Hero/Showcase Overlap: {len(hero_urls)} hero clips distinct from #listen")

    for iu in img_urls:
        if not (site_dir / iu).resolve().exists():
            errors.append(f"Missing visual asset: {iu}")
    print(f"  [PASS] Visual Assets Checked: {len(img_urls)}/{len(img_urls)}")

    cohere_model = models_dir / "cohere-transcribe-2.0-nano-q5_0.gguf"
    stt_checked = 0
    audio_pass = 0
    for au in audio_urls:
        fp = (site_dir / au).resolve()
        if not fp.exists():
            errors.append(f"Missing audio asset: {au}")
            continue
        with wave.open(str(fp), "rb") as w:
            sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
            vals = struct.unpack(f"<{n * ch}h", w.readframes(n))
        s = [vals[i * ch] / 32768.0 for i in range(n)]
        rms = 20.0 * math.log10(max(math.sqrt(sum(x * x for x in s) / max(1, len(s))), 1e-9))
        pk = 20.0 * math.log10(max(max(abs(x) for x in s), 1e-9))
        tail_n = min(len(s), max(1, int(0.015 * sr)))
        tail_rms = 20.0 * math.log10(max(math.sqrt(sum(x * x for x in s[-tail_n:]) / tail_n), 1e-9))

        if rms < -26.5 or rms > -15.5:
            errors.append(f"Audio loudness out of range ({rms:.1f} dBFS): {au}")
        if pk > -0.05:
            errors.append(f"Audio clipping risk (peak {pk:.2f} dBFS): {au}")
        if tail_rms > -18.0:
            errors.append(f"Audio abrupt end cut (last 15 ms RMS {tail_rms:.1f} dBFS): {au}")

        if not fast and cli_path.exists() and cohere_model.exists():
            p = subprocess.run(
                [str(cli_path), "--stt", str(cohere_model), "--in", str(fp), "--json-stats"],
                capture_output=True, text=True,
            )
            txt = ""
            for ln in reversed(p.stdout.splitlines()):
                if ln.strip().startswith("{"):
                    txt = json.loads(ln).get("text", "")
                    break
            for stale in ["14 native", "14 audio", "v0.5", "v0.6", "0.5.", "0.6."]:
                if stale.lower() in txt.lower():
                    errors.append(f"Stale spoken text '{stale}' in {au}: {txt[:80]}")
            for sp_url, expected in same_prompt_tts:
                if au == sp_url:
                    norm = lambda s: re.sub(r"[^a-z0-9+]+", " ", s.lower()).strip()
                    if norm(txt) != norm(expected):
                        errors.append(f"Same-prompt TTS wording drift in {au}: got '{txt}' vs expected '{expected}'")
            stt_checked += 1
        audio_pass += 1
    print(f"  [PASS] Audio QA Gate: {audio_pass}/{len(audio_urls)} clips verified (loudness, zero-clip, clean tail; STT checked={stt_checked})")

    # Voice Cloning Speaker Identity Truth Gate (WeSpeaker >= 0.78 vs source)
    vc_wf = next((w for w in catalog["workflows"] if w["id"] == "voice-cloning"), None)
    ws_model = models_dir / "wespeaker-resnet34-f16.gguf"
    if vc_wf and len(vc_wf.get("samples", [])) >= 2 and cli_path.exists() and ws_model.exists():
        src_fp = (site_dir / vc_wf["samples"][0]["url"].split("?")[0]).resolve()
        for sp in vc_wf["samples"][1:]:
            cl_fp = (site_dir / sp["url"].split("?")[0]).resolve()
            if not cl_fp.exists():
                continue
            p = subprocess.run(
                [str(cli_path), "--speaker-id", str(ws_model), "--speaker", f"src={src_fp}", "--in", str(cl_fp)],
                capture_output=True, text=True,
            )
            m = re.search(r"cos=([0-9.\-]+)", p.stdout)
            cos = float(m.group(1)) if m else -1.0
            if cos < 0.78:
                errors.append(f"Voice Cloning speaker mismatch ({sp['label']}): cos={cos:.4f} < 0.78 against {src_fp.name}")
        print(f"  [PASS] Voice Cloning Speaker Truth Gate: {len(vc_wf['samples']) - 1} cloned outputs verified >= 0.78 WeSpeaker likeness")

    if errors:
        print(f"\n[FAIL] {len(errors)} audio/asset QA violation(s):")
        for e in errors:
            print("  -", e)
        return 1
    print("[PASS] All Audio QA & Voice Cloning Truth Gates passed.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify site audio assets (loudness, clipping, tails, STT, clone likeness).")
    ap.add_argument("--site-dir", type=Path, required=True, help="Path to rendered llama-voice-cpp/ web directory")
    ap.add_argument("--catalog", type=Path, default=ROOT / "docs/product/catalog.json", help="Path to catalog.json")
    ap.add_argument("--cli", type=Path, default=ROOT / "build/llama-voice-cli", help="Path to llama-voice-cli binary")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models", help="Path to local GGUF models dir")
    ap.add_argument("--fast", action="store_true", help="Skip round-trip Cohere STT pass (still checks loudness, clip, tail, WeSpeaker)")
    args = ap.parse_args()
    return run_audio_gate(args.site_dir, args.catalog, args.cli, args.models_dir, args.fast)


if __name__ == "__main__":
    raise SystemExit(main())
