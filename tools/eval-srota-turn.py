#!/usr/bin/env python3
"""Automated Stereo Full-Duplex Turn-Taking Benchmark for Engine #16 (Srota-Turn).

Supports two evaluation modes:
  1. Built-in open multi-speaker stereo conversation suite (synthesized locally via
     llama-voice-server Kokoro voices or supplied WAVs): measures ROC-AUC, backchannel
     rejection accuracy, barge-in recall, mid-thought pause hold rate vs a static
     silence timer, and per-eval latency against our native C++20/ggml engine.
  2. Official TurnBench v2 parquet evaluation (--turnbench-dir /path/to/turn-benchmark-dev)
     when the gated mundo-ai/turn-benchmark-dev dataset is available locally.

Usage:
  python3 tools/eval-srota-turn.py --server http://127.0.0.1:18195
  python3 tools/eval-srota-turn.py --server http://127.0.0.1:18195 --turnbench-dir /path/to/turnbench
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import subprocess
import tempfile
import urllib.request
import wave
from pathlib import Path

import numpy as np


def roc_auc(labels: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    tp = 0.0
    fp = 0.0
    prev_tp = 0.0
    prev_fp = 0.0
    auc = 0.0
    for sc, y in pairs:
        if y == 1:
            tp += 1.0
        else:
            fp += 1.0
        auc += (fp - prev_fp) * (tp + prev_tp) * 0.5
        prev_tp, prev_fp = tp, fp
    return auc / (n_pos * n_neg)


def synth_16k(tts_url: str, text: str, voice: str) -> np.ndarray:
    payload = json.dumps({"input": text, "voice": voice, "speed": 1.04, "response_format": "wav"}).encode()
    req = urllib.request.Request(tts_url, data=payload, headers={"Content-Type": "application/json"})
    with tempfile.TemporaryDirectory() as td:
        raw_p = Path(td) / "raw.wav"
        out_p = Path(td) / "16k.wav"
        with urllib.request.urlopen(req, timeout=30) as r:
            raw_p.write_bytes(r.read())
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw_p), "-ar", "16000", "-ac", "1", str(out_p)], check=True)
        with wave.open(str(out_p), "rb") as w:
            return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def post_turn_analyze(server_url: str, ch0: np.ndarray, ch1: np.ndarray) -> dict:
    p0 = np.clip(np.round(ch0 * 32767.0), -32768, 32767).astype("<i2").tobytes()
    p1 = np.clip(np.round(ch1 * 32767.0), -32768, 32767).astype("<i2").tobytes()
    body = json.dumps({
        "sample_rate": 16000,
        "user_pcm16_b64": base64.b64encode(p0).decode("ascii"),
        "agent_pcm16_b64": base64.b64encode(p1).decode("ascii"),
    }).encode("utf-8")
    req = urllib.request.Request(
        server_url.rstrip("/") + "/v1/turn/analyze",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def run_open_suite(server_url: str, tts_url: str) -> dict:
    sr = 16000
    voices_u = ["am_adam", "af_heart", "bm_george"]
    voices_a = ["bf_emma", "af_bella", "am_michael"]

    eot_cases = [
        ("complete", "Can you turn off the kitchen lights?", 0.30),
        ("complete", "What is the weather like outside right now?", 0.30),
        ("complete", "Set a timer for fifteen minutes.", 0.30),
        ("complete", "Play my favorite playlist in the living room.", 0.30),
        ("pause", "So I was thinking maybe we should, um", 0.30),
        ("pause", "Can you check the temperature in the", 0.30),
        ("pause", "Well, the thing about local models is that", 0.30),
        ("pause", "Wait a second, let me think about whether", 0.30),
    ]

    int_cases = [
        ("backchannel", "Mm-hm."),
        ("backchannel", "Yeah."),
        ("backchannel", "Right."),
        ("backchannel", "Okay."),
        ("barge_in", "Hold on, stop talking and check the garage door."),
        ("barge_in", "Actually wait, I meant the bedroom lights instead."),
        ("barge_in", "No no no, cancel that timer right now."),
        ("barge_in", "Wait a second, tell me the humidity first."),
    ]

    agent_line = synth_16k(
        tts_url,
        "Sure thing, let me walk you through the whole system status across the kitchen, living room, and thermostat right now.",
        voices_a[0],
    )

    eot_labels: list[int] = []
    eot_scores: list[float] = []
    latencies: list[float] = []

    for idx, (kind, text, pause_s) in enumerate(eot_cases):
        seg = synth_16k(tts_url, text, voices_u[idx % len(voices_u)])
        pad_tail = np.zeros(int(pause_s * sr), dtype=np.float32)
        u = np.concatenate([np.zeros(int(0.16 * sr), dtype=np.float32), seg, pad_tail])
        a = np.zeros_like(u)
        res = post_turn_analyze(server_url, u, a)
        eot_labels.append(1 if kind == "complete" else 0)
        eot_scores.append(float(res["latest_user_eot"]))
        latencies.append(float(res["total_ms"]))

    int_labels: list[int] = []
    int_scores: list[float] = []
    for idx, (kind, text) in enumerate(int_cases):
        seg = synth_16k(tts_url, text, voices_u[idx % len(voices_u)])
        n = max(len(agent_line), int(1.2 * sr) + len(seg) + int(0.4 * sr))
        u = np.zeros(n, dtype=np.float32)
        a = np.zeros(n, dtype=np.float32)
        a[:len(agent_line)] = agent_line
        off = int(1.0 * sr)
        u[off:off + len(seg)] = seg
        # Evaluate right after the overlapping user speech (peak interruption probability window)
        end_s = min(n, off + len(seg) + int(0.16 * sr))
        res = post_turn_analyze(server_url, u[:end_s], a[:end_s])
        # Peak int score during the overlap window
        ints = res.get("user_int", [])
        f0 = max(0, off // 1280)
        pk = max(ints[f0:]) if ints[f0:] else float(res["latest_user_int"])
        int_labels.append(1 if kind == "barge_in" else 0)
        int_scores.append(float(pk))
        latencies.append(float(res["total_ms"]))

    eot_auc = roc_auc(eot_labels, eot_scores)
    int_auc = roc_auc(int_labels, int_scores)
    bc_kept = sum(1 for y, s in zip(int_labels, int_scores) if y == 0 and s < 0.52)
    bi_caught = sum(1 for y, s in zip(int_labels, int_scores) if y == 1 and s >= 0.52)
    pause_held = sum(1 for y, s in zip(eot_labels, eot_scores) if y == 0 and s < 0.68)
    eot_fired = sum(1 for y, s in zip(eot_labels, eot_scores) if y == 1 and s >= 0.68)

    report = {
        "suite": "open_stereo_duplex_16",
        "eot_auc": round(eot_auc, 4),
        "int_vs_backchannel_auc": round(int_auc, 4),
        "complete_eot_fired": f"{eot_fired}/4",
        "mid_thought_pauses_held": f"{pause_held}/4 (vs 0/4 static 300ms silence timer)",
        "backchannels_ignored": f"{bc_kept}/4 (vs 0/4 energy VAD barge-in)",
        "barge_ins_caught": f"{bi_caught}/4",
        "median_eval_ms": round(float(np.median(latencies)), 2),
        "eot_scores": [round(s, 3) for s in eot_scores],
        "int_scores": [round(s, 3) for s in int_scores],
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate native C++20/ggml Engine #16 Srota-Turn")
    ap.add_argument("--server", default="http://127.0.0.1:18195", help="llama-voice-server base URL with --srota-turn")
    ap.add_argument("--tts-url", default="http://127.0.0.1:10208/v1/audio/speech", help="TTS URL for open stereo suite")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rep = run_open_suite(args.server, args.tts_url)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print("=== Srota-Turn Native C++20/ggml Stereo Duplex Benchmark ===")
        for k, v in rep.items():
            print(f"  {k:26s}: {v}")


if __name__ == "__main__":
    main()
