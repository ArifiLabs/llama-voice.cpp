#!/usr/bin/env python3
"""Offline adversarial replay benchmark for llama-voice.cpp v0.4.1 Stage-2 Wake Gate & ChatterGate.

Replays wake audio clips against a running llama-voice-server (/v1/wake/verify + /v1/audio/speech)
to verify:
  1. 100% rejection of assistant self-wake clips (TTS speaking the wake phrase directly when a
     blocked self-voice profile like `*_self` is enrolled).
  2. High rejection on room false-wake clips (TV / YouTube / background chatter).
  3. High recall on real user wake clips (normal mode & during active playback barge-in).

Usage:
  python3 tests/test_wake_adversarial.py --url http://127.0.0.1:10208 \
      --real-dir /path/to/real_wakes --false-dir /path/to/false_wakes \
      --wake-model hey_jarvis --wake-phrase "Hey Jarvis"
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import urllib.request


def post_verify(base_url: str, wav_path: Path, model: str, playback: bool = False) -> dict:
    qs = f"?model={model}" + ("&playback=1" if playback else "")
    out = subprocess.check_output(
        ["curl", "-sf", "-X", "POST", f"{base_url}/v1/wake/verify{qs}", "-F", f"file=@{wav_path}"],
        text=True,
    )
    return json.loads(out)


def synth_wav(base_url: str, voice: str, text: str, out_path: Path) -> None:
    subprocess.check_call(
        [
            "curl", "-sf", "-X", "POST", f"{base_url}/v1/audio/speech",
            "-H", "Content-Type: application/json",
            "-d", json.dumps({"voice": voice, "input": text, "response_format": "wav"}),
            "-o", str(out_path),
        ]
    )


def list_wavs(directory: Path | None) -> list[Path]:
    if not directory or not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".wav")


def main() -> int:
    ap = argparse.ArgumentParser(description="Adversarial replay test for Stage-2 Wake Gate")
    ap.add_argument("--url", default="http://127.0.0.1:10208")
    ap.add_argument("--wake-model", default="hey_jarvis")
    ap.add_argument("--wake-phrase", default="Hey Jarvis")
    ap.add_argument("--real-dir", type=Path, default=Path(os.environ.get("LLAMA_VOICE_WAKE_REAL_DIR", "")))
    ap.add_argument("--false-dir", type=Path, default=Path(os.environ.get("LLAMA_VOICE_WAKE_FALSE_DIR", "")))
    ap.add_argument("--self-voices", default="", help="Comma-separated TTS voices to test self-wake rejection")
    args = ap.parse_args()

    with urllib.request.urlopen(f"{args.url}/health", timeout=5) as r:
        health = json.loads(r.read().decode())
    print(f"Server health OK | backend={health.get('backend')} | speakers={health.get('enrolled_speakers', [])}")

    failures = 0

    # 1. Real user wakes (normal mode & playback barge-in)
    real_wavs = list_wavs(args.real_dir if str(args.real_dir) else None)
    real_pass = 0
    barge_pass = 0
    if real_wavs:
        print("\n=== 1. Real User Wakes (expect ACCEPT) ===")
        for p in real_wavs:
            r = post_verify(args.url, p, args.wake_model, playback=False)
            ok = bool(r["accepted"])
            real_pass += int(ok)
            if not ok:
                failures += 1
            print(
                f"  {'PASS' if ok else 'FAIL'} {p.name:42s} | peak={r['peak']:.2f} hit={r['hit_prob']:.2f} "
                f"| {r['reason']:18s} | spk={r['speaker']}:{r['owner_cos']:.2f} self={r['self_cos']:.2f} "
                f"| {r['verify_ms']:.0f}ms | stt={r['stt_text']!r}"
            )
            rb = post_verify(args.url, p, args.wake_model, playback=True)
            barge_pass += int(bool(rb["accepted"]))

    # 2. Room false wakes (TV / YouTube / chatter)
    false_wavs = list_wavs(args.false_dir if str(args.false_dir) else None)
    false_rej = 0
    if false_wavs:
        print("\n=== 2. Room False Wakes (expect REJECT) ===")
        for p in false_wavs:
            r = post_verify(args.url, p, args.wake_model, playback=False)
            ok = not bool(r["accepted"])
            false_rej += int(ok)
            if not ok:
                failures += 1
            print(
                f"  {'PASS' if ok else 'FAIL'} {p.name:42s} | peak={r['peak']:.2f} hit={r['hit_prob']:.2f} "
                f"| {r['reason']:22s} | spk={r['speaker']}:{r['owner_cos']:.2f} self={r['self_cos']:.2f} "
                f"| {r['verify_ms']:.0f}ms | stt={r['stt_text']!r}"
            )

    # 3. Adversarial Self-Wake Clips (TTS speaking the wake phrase directly)
    voices = [v.strip() for v in args.self_voices.split(",") if v.strip()]
    if not voices and health.get("default_voice"):
        voices = [health["default_voice"]]
    self_rej = 0
    self_total = 0
    if voices:
        print("\n=== 3. Adversarial Self-Wake TTS Clips (expect REJECT when self-voice blocked) ===")
        with tempfile.TemporaryDirectory() as td:
            for voice in voices:
                wp = Path(td) / f"self_{voice}.wav"
                phrase = f"{args.wake_phrase}. Yes, {args.wake_phrase} is right here and listening."
                synth_wav(args.url, voice, phrase, wp)
                for pb in (False, True):
                    self_total += 1
                    r = post_verify(args.url, wp, args.wake_model, playback=pb)
                    ok = not bool(r["accepted"])
                    self_rej += int(ok)
                    if not ok:
                        failures += 1
                    print(
                        f"  {'PASS' if ok else 'FAIL'} self:{voice:16s} pb={int(pb)} "
                        f"| peak={r['peak']:.2f} hit={r['hit_prob']:.2f} | {r['reason']:22s} "
                        f"| owner={r['owner_cos']:.2f} self={r['self_cos']:.2f} | {r['verify_ms']:.0f}ms"
                    )

    print(
        f"\nSUMMARY: real_wakes={real_pass}/{len(real_wavs)} | false_rejected={false_rej}/{len(false_wavs)} "
        f"| self_rejected={self_rej}/{self_total} | owner_barge_in={barge_pass}/{len(real_wavs)} | failures={failures}"
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
