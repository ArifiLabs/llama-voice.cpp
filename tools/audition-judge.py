#!/usr/bin/env python3
"""Local Automated Acoustic QA Director for llama-voice.cpp.

Evaluates synthesized cinema TTS clips locally (zero cloud calls) across five
objective acoustic and acting gates, and optionally ranks multiple candidate
takes (best-of-N) to select the strongest performance automatically:

  1. Verbatim Intelligibility & Word Pacing (Cohere Transcribe 2.0 --timestamps)
     - Normalized WER vs expected script (strips [directives] and (vocal cues))
     - Speaking rate (chars/s of active speech; flags slow <10.0 or rushed >17.0)
     - Stretched-syllable ("jar-lag") detector (max single-word duration > 0.85 s)
  2. Character Identity Cosine (WeSpeaker ResNet34-LM vs reference WAV)
  3. Perceptual Studio Quality (Microsoft DNSMOS P.835 SIG / BAK / OVRL)
  4. True 48 kHz High-Band Air Presence (10-18 kHz vs 0.3-4 kHz FFT energy ratio)
  5. Prosody Dynamics & Clean Tail Fade (opening/mid/closing RMS variance + tail RMS)

Usage:
  python3 tools/audition-judge.py --manifest manifest.json
  python3 tools/audition-judge.py --manifest manifest.json --rank-group smith_take
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_CLI = "./build/llama-voice-cli"
DEFAULT_STT = "models/cohere-transcribe-2.0-nano-q5_0.gguf"
DEFAULT_SPK = "models/wespeaker-resnet34-f16.gguf"
def default_qa_python() -> str:
    env = os.environ.get("LLAMA_VOICE_QA_PYTHON", "").strip()
    if env:
        return env
    cand = Path(__file__).resolve().parents[3] / "tools" / "audio-qa-venv" / "bin" / "python"
    return str(cand) if cand.exists() else sys.executable


DEFAULT_QA_PY = default_qa_python()


def strip_script_markup(text: str) -> str:
    # Remove [mood:...], [instruct:...], [pause:...], [cue] and (clears throat)/(chuckle)
    s = re.sub(r"\[[^\]]+\]", " ", text)
    s = re.sub(
        r"\((?:laugh|laughs|laughter|chuckle|chuckles|sigh|sighs|clears throat|clear throat|gasp|gasps|snicker|snickers|cough|coughs|giggle|giggles)\)",
        " ",
        s,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", s).strip()


def norm_words(text: str) -> List[str]:
    s = strip_script_markup(text).lower()
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    return [w.strip("'") for w in s.split() if w.strip("'")]


def compute_wer(ref_text: str, hyp_text: str) -> float:
    r = norm_words(ref_text)
    h = norm_words(hyp_text)
    if not r:
        return 0.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1] / float(len(r))


def read_wav_f32(path: str) -> Tuple[int, List[float]]:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        nfr = wf.getnframes()
        raw = wf.readframes(nfr)
    import struct

    if sw == 2:
        vals = struct.unpack(f"<{nfr * nch}h", raw)
        scale = 1.0 / 32768.0
    elif sw == 3:
        vals = []
        for k in range(0, len(raw), 3):
            b = raw[k : k + 3]
            v = int.from_bytes(b, "little", signed=True)
            vals.append(v)
        scale = 1.0 / 8388608.0
    elif sw == 4:
        vals = struct.unpack(f"<{nfr * nch}i", raw)
        scale = 1.0 / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sw} in {path}")
    if nch == 1:
        return sr, [v * scale for v in vals]
    mono = []
    for i in range(0, len(vals), nch):
        mono.append(sum(vals[i : i + nch]) * (scale / nch))
    return sr, mono


def analyze_acoustics(path: str) -> Dict[str, Any]:
    sr, samples = read_wav_f32(path)
    dur_s = len(samples) / float(max(sr, 1))
    if not samples:
        return {"sr": sr, "dur_s": 0.0}

    # 20 ms frame RMS envelope
    hop = max(1, int(sr * 0.02))
    rms_frames: List[float] = []
    for i in range(0, len(samples), hop):
        seg = samples[i : i + hop]
        if not seg:
            break
        rms_frames.append(math.sqrt(sum(x * x for x in seg) / len(seg)))

    peak = max(abs(x) for x in samples)
    active = [r for r in rms_frames if r > 0.012]
    active_s = len(active) * 0.02
    active_rms = math.sqrt(sum(r * r for r in active) / len(active)) if active else 0.0
    active_dbfs = 20.0 * math.log10(max(active_rms, 1e-9))

    # Tail fade check (last 40 ms = 2 frames)
    tail_frames = rms_frames[-2:] if len(rms_frames) >= 2 else rms_frames
    tail_rms = sum(tail_frames) / max(len(tail_frames), 1)

    # Opening / middle / closing active prosody energy dynamics (dB std dev per third)
    thirds_std: List[float] = []
    if len(active) >= 9:
        n3 = len(active) // 3
        for idx in range(3):
            sl = active[idx * n3 : (idx + 1) * n3 if idx < 2 else len(active)]
            dbs = [20.0 * math.log10(max(r, 1e-6)) for r in sl]
            mean = sum(dbs) / len(dbs)
            var = sum((x - mean) ** 2 for x in dbs) / len(dbs)
            thirds_std.append(round(math.sqrt(var), 2))
    else:
        thirds_std = [0.0, 0.0, 0.0]

    # True 48 kHz high-band air ratio (10-18 kHz vs 0.3-4 kHz) via windowed DFT on active blocks
    hi_band_db = -99.0
    if sr >= 44100 and len(samples) >= 2048:
        try:
            import numpy as np  # type: ignore

            arr = np.asarray(samples, dtype=np.float64)
            nfft = 2048
            win = np.hanning(nfft)
            freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
            m_speech = (freqs >= 300.0) & (freqs <= 4000.0)
            m_hi = (freqs >= 10000.0) & (freqs <= 18000.0)
            e_speech = 0.0
            e_hi = 0.0
            step = nfft // 2
            for pos in range(0, len(arr) - nfft + 1, step):
                blk = arr[pos : pos + nfft]
                if float(np.sqrt(np.mean(blk * blk))) < 0.015:
                    continue
                mag2 = np.abs(np.fft.rfft(blk * win)) ** 2
                e_speech += float(np.sum(mag2[m_speech]))
                e_hi += float(np.sum(mag2[m_hi]))
            if e_speech > 1e-12:
                hi_band_db = 10.0 * math.log10(max(e_hi, 1e-18) / e_speech)
        except Exception:
            hi_band_db = -99.0

    return {
        "sr": sr,
        "dur_s": round(dur_s, 3),
        "active_s": round(active_s, 3),
        "peak": round(peak, 4),
        "active_dbfs": round(active_dbfs, 2),
        "tail_rms": round(tail_rms, 5),
        "thirds_db_std": thirds_std,
        "hi_band_db": round(hi_band_db, 2),
    }


def run_stt_timestamps(cli: str, stt_model: str, wav_path: str) -> Dict[str, Any]:
    r = subprocess.run(
        [
            cli,
            "--stt",
            stt_model,
            "--in",
            wav_path,
            "--timestamps",
            "--response-format",
            "verbose_json",
            "--cpu",
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        return {"text": "", "words": [], "err": r.stderr[-200:]}
    try:
        return json.loads(r.stdout)
    except Exception:
        return {"text": r.stdout.strip(), "words": []}


def run_wespeaker(cli: str, spk_model: str, wav_path: str, ref_wav: str) -> Optional[float]:
    if not ref_wav or not os.path.exists(ref_wav):
        return None
    r = subprocess.run(
        [cli, "--speaker-id", spk_model, "--speaker", f"target={ref_wav}", "--in", wav_path, "--cpu"],
        capture_output=True,
        text=True,
    )
    m = re.search(r"target[^\d-]+([-\d.]+)", r.stdout + r.stderr)
    return float(m.group(1)) if m else None


def run_dnsmos_batch(qa_py: str, wav_paths: List[str]) -> Dict[str, Tuple[float, float, float]]:
    if not wav_paths or not os.path.exists(qa_py):
        return {}
    r = subprocess.run(
        [qa_py, "tools/audit-audio-quality.py", "--mode", "tts"] + wav_paths,
        capture_output=True,
        text=True,
    )
    out: Dict[str, Tuple[float, float, float]] = {}
    for line in r.stdout.splitlines():
        m = re.search(
            r"\[TTS\]\s+(\S+)\s+sr=(\d+).*?DNSMOS\(S=([\d.]+)\s+B=([\d.]+)\s+O=([\d.]+)\)",
            line,
        )
        if m:
            out[m.group(1)] = (float(m.group(3)), float(m.group(4)), float(m.group(5)))
    return out


def score_clip(entry: Dict[str, Any], dnsmos_map: Dict[str, Tuple[float, float, float]], args: argparse.Namespace) -> Dict[str, Any]:
    wav_path = entry["wav"]
    expected = entry.get("expected", "")
    ref_wav = entry.get("ref_wav", "")
    expect_48k = bool(entry.get("expect_48k", True))
    theatrical = bool(entry.get("theatrical", False))

    ac = analyze_acoustics(wav_path)
    stt = run_stt_timestamps(args.cli, args.stt, wav_path)
    hyp = stt.get("text", "")
    words = stt.get("words", [])
    wer = compute_wer(expected, hyp) if expected else 0.0

    max_word_dur = 0.0
    slowest_word = ""
    for w in words:
        d = float(w.get("end", 0.0)) - float(w.get("start", 0.0))
        if d > max_word_dur:
            max_word_dur = d
            slowest_word = str(w.get("word", ""))

    clean_chars = len(strip_script_markup(expected or hyp))
    if words and float(words[-1].get("end", 0.0)) > float(words[0].get("start", 0.0)) + 0.25:
        speech_span = float(words[-1]["end"]) - float(words[0]["start"])
    else:
        speech_span = max(ac.get("dur_s", 0.0), 0.1)
    cps = clean_chars / max(speech_span, 0.1)

    cos = run_wespeaker(args.cli, args.speaker_id, wav_path, ref_wav)
    dn = dnsmos_map.get(os.path.basename(wav_path))

    flags: List[str] = []
    score = 100.0

    if wer > 0.12:
        flags.append(f"WER={wer:.2f}")
        score -= min(35.0, wer * 120.0)
    if max_word_dur > 0.85:
        flags.append(f"jar_lag({slowest_word}:{max_word_dur:.2f}s)")
        score -= min(18.0, (max_word_dur - 0.85) * 40.0)
    if cps < 10.0:
        flags.append(f"slow({cps:.1f}c/s)")
        score -= min(12.0, (10.0 - cps) * 3.0)
    elif cps > 17.2:
        flags.append(f"fast({cps:.1f}c/s)")
        score -= min(12.0, (cps - 17.2) * 3.0)

    min_cos = 0.70 if theatrical else 0.76
    if cos is not None and cos < min_cos:
        flags.append(f"low_cos({cos:.3f}<{min_cos:.2f})")
        score -= (min_cos - cos) * 100.0

    if expect_48k:
        if ac["sr"] < 44100:
            flags.append(f"not_48k({ac['sr']}Hz)")
            score -= 15.0
        elif ac["hi_band_db"] < -62.0:
            flags.append(f"fake_48k(hi={ac['hi_band_db']:.1f}dB)")
            score -= 12.0

    if ac["tail_rms"] > 0.025:
        flags.append(f"hard_tail({ac['tail_rms']:.3f})")
        score -= 8.0

    if dn is not None:
        sig, bak, ovrl = dn
        min_ovrl = 1.75 if theatrical else 2.65
        if ovrl < min_ovrl:
            flags.append(f"low_ovrl({ovrl:.2f})")
            score -= (min_ovrl - ovrl) * 20.0
    else:
        sig = bak = ovrl = 0.0

    # Reward expressive prosody dynamics without penalizing calm personas excessively
    end_std = ac["thirds_db_std"][2] if len(ac.get("thirds_db_std", [])) == 3 else 0.0
    if end_std < 1.2 and ac.get("active_s", 0.0) > 2.5:
        flags.append(f"flat_ending(std={end_std:.1f}dB)")
        score -= 6.0

    score = max(0.0, min(100.0, round(score, 1)))
    return {
        "name": entry.get("name", os.path.basename(wav_path)),
        "group": entry.get("group", ""),
        "wav": wav_path,
        "score": score,
        "pass": len(flags) == 0,
        "flags": flags,
        "sr": ac["sr"],
        "dur_s": ac["dur_s"],
        "cps": round(cps, 2),
        "wer": round(wer, 3),
        "max_word_dur": round(max_word_dur, 2),
        "slowest_word": slowest_word,
        "cos": round(cos, 4) if cos is not None else None,
        "dnsmos": {"sig": sig, "bak": bak, "ovrl": ovrl} if dn else None,
        "hi_band_db": ac["hi_band_db"],
        "tail_rms": ac["tail_rms"],
        "thirds_db_std": ac["thirds_db_std"],
        "transcript": hyp,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Local automated acoustic QA director for llama-voice.cpp")
    ap.add_argument("--manifest", required=True, help="JSON file listing clips [{name, wav, expected, ref_wav, expect_48k, theatrical, group}]")
    ap.add_argument("--cli", default=DEFAULT_CLI)
    ap.add_argument("--stt", default=DEFAULT_STT)
    ap.add_argument("--speaker-id", default=DEFAULT_SPK)
    ap.add_argument("--qa-python", default=DEFAULT_QA_PY)
    ap.add_argument("--json-out", default="", help="Optional path to write full JSON report")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any clip has QA flags")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    wavs = [e["wav"] for e in manifest if os.path.exists(e["wav"])]
    dnsmos_map = run_dnsmos_batch(args.qa_python, wavs)

    results = [score_clip(e, dnsmos_map, args) for e in manifest]
    print(f"{'CLIP':34s} | {'SR':5s} | {'DUR':5s} | {'C/S':5s} | {'WER':5s} | {'MAXW':5s} | {'COS':6s} | {'OVRL':4s} | {'HI_DB':6s} | {'SCORE':5s} | FLAGS")
    print("-" * 124)
    for r in results:
        cos_s = f"{r['cos']:.4f}" if r["cos"] is not None else "  n/a "
        ov_s = f"{r['dnsmos']['ovrl']:.2f}" if r["dnsmos"] else "n/a "
        fl = ", ".join(r["flags"]) if r["flags"] else "PASS"
        print(
            f"{r['name']:34s} | {r['sr']:5d} | {r['dur_s']:4.2f}s | {r['cps']:5.1f} | {r['wer']:5.2f} | "
            f"{r['max_word_dur']:4.2f}s | {cos_s:6s} | {ov_s:4s} | {r['hi_band_db']:6.1f} | {r['score']:5.1f} | {fl}"
        )

    # Best-of-N group winners (if any group has >= 2 takes)
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        if r["group"]:
            groups.setdefault(r["group"], []).append(r)
    for g, items in groups.items():
        if len(items) >= 2:
            best = max(items, key=lambda x: x["score"])
            print(f"\n[Best-of-{len(items)} Winner for '{g}'] {best['name']} (score={best['score']}, flags={best['flags'] or ['PASS']})")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2))

    if args.strict and any(not r["pass"] for r in results):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
