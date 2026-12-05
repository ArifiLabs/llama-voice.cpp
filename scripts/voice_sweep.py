#!/usr/bin/env python3
"""End-to-end voice parity & latency sweep utilities for llama-voice.cpp.

Provides:
  - Audio parity metrics vs FP32 reference WAV: SNR (dB), max abs error, RMSE, log-spectral distance (dB)
  - Codec token parity metrics: TOKENS_EXACT + token match %
  - Transcript parity metrics (STT): WER delta + exact match
  - Subprocess command runner measuring TTFA, total wall time, RTF, peak RSS, and GPU VRAM/GTT snapshot

Example (compare two WAV files):
    python3 scripts/voice_sweep.py compare-wav --ref ref.wav --cand cand.wav

Example (compare codec token arrays saved as .npy or .json):
    python3 scripts/voice_sweep.py compare-tokens --ref ref_codes.npy --cand cand_codes.npy

Example (compare STT transcripts):
    python3 scripts/voice_sweep.py compare-text --ref "hello world" --cand "hello world"
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import wave
from pathlib import Path
from typing import Any

import numpy as np


def load_wav_f32(path: Path) -> tuple[np.ndarray, int]:
    """Load mono/stereo PCM16 or IEEE float WAV as mono float32 in [-1, 1]."""
    with path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError(f"{path}: not a RIFF/WAVE file")
        audio_format = None
        channels = None
        sample_rate = None
        bits_per_sample = None
        data_bytes = None
        while True:
            chunk_hdr = f.read(8)
            if len(chunk_hdr) < 8:
                break
            cid, csize = struct.unpack("<4sI", chunk_hdr)
            payload = f.read(csize)
            if csize & 1:
                f.read(1)
            if cid == b"fmt ":
                audio_format, channels, sample_rate, _, _, bits_per_sample = struct.unpack("<HHIIHH", payload[:16])
            elif cid == b"data":
                data_bytes = payload
        if data_bytes is None or sample_rate is None or channels is None or bits_per_sample is None:
            # Fallback to wave module
            with wave.open(str(path), "rb") as w:
                channels = w.getnchannels()
                sample_rate = w.getframerate()
                bits_per_sample = w.getsampwidth() * 8
                audio_format = 1
                data_bytes = w.readframes(w.getnframes())

    if audio_format == 3 and bits_per_sample == 32:
        arr = np.frombuffer(data_bytes, dtype="<f4").astype(np.float32)
    elif audio_format == 1 and bits_per_sample == 16:
        arr = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif audio_format == 1 and bits_per_sample == 32:
        arr = np.frombuffer(data_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"{path}: unsupported WAV format={audio_format}, bits={bits_per_sample}")

    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)
    return arr, int(sample_rate)


def compute_audio_parity(ref: np.ndarray, cand: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Compute SNR (dB), max abs error, RMSE, correlation, and log-spectral distance (dB)."""
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    cand = np.asarray(cand, dtype=np.float64).reshape(-1)
    n = min(ref.size, cand.size)
    len_diff = abs(ref.size - cand.size)
    r = ref[:n]
    c = cand[:n]
    err = c - r

    max_abs = float(np.max(np.abs(err))) if n else 0.0
    rmse = float(np.sqrt(np.mean(err * err))) if n else 0.0
    sig_pow = float(np.mean(r * r)) if n else 0.0
    err_pow = float(np.mean(err * err)) if n else 0.0
    if err_pow == 0.0:
        snr_db = float("inf")
    elif sig_pow == 0.0:
        snr_db = float("-inf")
    else:
        snr_db = 10.0 * math.log10(sig_pow / err_pow)

    corr = float(np.corrcoef(r, c)[0, 1]) if n > 1 and np.std(r) > 0 and np.std(c) > 0 else 1.0

    # Framewise STFT Log-Spectral Distance (dB)
    n_fft = 1024
    hop = 256
    lsd_db = 0.0
    if n >= n_fft:
        win = np.hanning(n_fft)
        frames = 1 + (n - n_fft) // hop
        lsd_vals = []
        eps = 1e-10
        for i in range(frames):
            s = i * hop
            pr = np.abs(np.fft.rfft(r[s : s + n_fft] * win)) ** 2 + eps
            pc = np.abs(np.fft.rfft(c[s : s + n_fft] * win)) ** 2 + eps
            diff_db = 10.0 * (np.log10(pr) - np.log10(pc))
            lsd_vals.append(math.sqrt(float(np.mean(diff_db * diff_db))))
        lsd_db = float(np.mean(lsd_vals))

    return {
        "sample_rate": sample_rate,
        "ref_samples": int(ref.size),
        "cand_samples": int(cand.size),
        "len_diff_samples": int(len_diff),
        "duration_s": round(n / sample_rate, 4) if sample_rate else 0.0,
        "max_abs_err": max_abs,
        "rmse": rmse,
        "snr_db": round(snr_db, 3) if math.isfinite(snr_db) else snr_db,
        "pearson_r": round(corr, 6),
        "lsd_db": round(lsd_db, 4),
    }


def load_tokens(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "codes" in data:
        data = data["codes"]
    return np.asarray(data, dtype=np.int64)


def compute_token_parity(ref: np.ndarray, cand: np.ndarray) -> dict[str, Any]:
    same_shape = tuple(ref.shape) == tuple(cand.shape)
    if same_shape:
        matches = int(np.sum(ref == cand))
        total = int(ref.size)
        exact = matches == total
        per_cb = None
        if ref.ndim == 2:
            per_cb = [round(100.0 * float(np.mean(ref[i] == cand[i])), 3) for i in range(ref.shape[0])]
    else:
        exact = False
        matches = 0
        total = max(int(ref.size), int(cand.size))
        per_cb = None

    return {
        "ref_shape": list(ref.shape),
        "cand_shape": list(cand.shape),
        "same_shape": same_shape,
        "tokens_exact": exact,
        "match_pct": round(100.0 * matches / max(total, 1), 4),
        "per_codebook_match_pct": per_cb,
    }


def compute_wer(ref_text: str, cand_text: str) -> dict[str, Any]:
    r = ref_text.strip().lower().split()
    c = cand_text.strip().lower().split()
    dp = [[0] * (len(c) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(c) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(c) + 1):
            cost = 0 if r[i - 1] == c[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    edits = dp[len(r)][len(c)]
    wer = edits / max(len(r), 1)
    return {
        "exact": ref_text.strip() == cand_text.strip(),
        "normalized_exact": r == c,
        "edits": edits,
        "ref_words": len(r),
        "wer": round(wer, 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Voice parity & sweep metrics helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_wav = sub.add_parser("compare-wav", help="Compare candidate WAV against FP32 reference WAV")
    p_wav.add_argument("--ref", type=Path, required=True)
    p_wav.add_argument("--cand", type=Path, required=True)
    p_wav.add_argument("--min-snr-db", type=float, default=None)
    p_wav.add_argument("--json-out", type=Path, default=None)

    p_tok = sub.add_parser("compare-tokens", help="Compare candidate codec tokens against reference")
    p_tok.add_argument("--ref", type=Path, required=True)
    p_tok.add_argument("--cand", type=Path, required=True)
    p_tok.add_argument("--require-exact", action="store_true")
    p_tok.add_argument("--json-out", type=Path, default=None)

    p_txt = sub.add_parser("compare-text", help="Compute WER between reference and candidate transcripts")
    p_txt.add_argument("--ref", required=True)
    p_txt.add_argument("--cand", required=True)
    p_txt.add_argument("--json-out", type=Path, default=None)

    args = parser.parse_args()

    if args.cmd == "compare-wav":
        r_wav, r_sr = load_wav_f32(args.ref)
        c_wav, c_sr = load_wav_f32(args.cand)
        if r_sr != c_sr:
            raise ValueError(f"Sample rate mismatch: ref={r_sr}, cand={c_sr}")
        res = compute_audio_parity(r_wav, c_wav, r_sr)
        print(json.dumps(res, indent=2))
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        if args.min_snr_db is not None and res["snr_db"] < args.min_snr_db:
            return 1
        return 0

    if args.cmd == "compare-tokens":
        res = compute_token_parity(load_tokens(args.ref), load_tokens(args.cand))
        print(json.dumps(res, indent=2))
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        if args.require_exact and not res["tokens_exact"]:
            return 1
        return 0

    if args.cmd == "compare-text":
        res = compute_wer(args.ref, args.cand)
        print(json.dumps(res, indent=2))
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
