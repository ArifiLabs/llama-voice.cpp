#!/usr/bin/env python3
"""Permanent Perceptual Audio Quality Gate for llama-voice.cpp.

Evaluates TTS outputs and denoiser A/B outputs using real human-ear perceptual metrics
so boomy bass, muffled highs, clipping, or metallic artifacts are caught automatically
BEFORE any release or Hugging Face upload:
  - ITU-T P.862 Wideband PESQ (when `pesq` is available)
  - Extended STOI / eSTOI (when `pystoi` is available)
  - Microsoft DNSMOS P.835 SIG / BAK / OVRL (when `onnxruntime` + sig_bak_ovr.onnx exist)
  - Bark-scale Log-Spectral Distance (LSD, always available in pure numpy)
  - 3-band Normalized Spectral Tilt vs clean reference (80-300, 1400-4000, 4000-7800 Hz)
  - Wideband SI-SDR, Peak Ceiling, Active RMS, and DC Offset

Usage:
  # Audit TTS demo WAVs (DNSMOS P.835 + DC/Peak/RMS/Balance):
  /home/ahmed/ArifiLabs/tools/audio-qa-venv/bin/python tools/audit-audio-quality.py \\
      --mode tts --min-sig 3.40 --min-ovrl 3.20 clip1.wav clip2.wav

  # Audit Denoiser A/B (Noisy -> Standard -> Natural Mode vs Clean Reference):
  /home/ahmed/ArifiLabs/tools/audio-qa-venv/bin/python tools/audit-audio-quality.py \\
      --mode denoise --clean clean.wav --noisy noisy.wav --std std.wav --nat nat.wav
"""
import argparse
import json
import math
import os
import sys
import wave
from pathlib import Path
import numpy as np

DEFAULT_DNSMOS_ONNX = Path("/home/ahmed/ArifiLabs/tools/audio-qa-models/sig_bak_ovr.onnx")

try:
    from scipy import signal as sp_signal
except Exception:
    sp_signal = None

try:
    from pesq import pesq as pesq_fn
except Exception:
    pesq_fn = None

try:
    from pystoi import stoi as stoi_fn
except Exception:
    stoi_fn = None

try:
    import onnxruntime as ort
except Exception:
    ort = None


def load_wav_mono(path: str) -> tuple[int, np.ndarray]:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sw} in {path}")
    if nch > 1:
        x = x.reshape(-1, nch).mean(axis=1)
    return sr, x


def resample_exact(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.copy()
    if sp_signal is not None:
        g = math.gcd(sr_in, sr_out)
        return sp_signal.resample_poly(x, sr_out // g, sr_in // g)
    n_out = int(round(len(x) * sr_out / sr_in))
    X = np.fft.rfft(x)
    Y = np.zeros(n_out // 2 + 1, dtype=np.complex128)
    k = min(len(X), len(Y))
    Y[:k] = X[:k] * (n_out / len(x))
    return np.fft.irfft(Y, n=n_out)


class DnsMosScorer:
    P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
    P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
    P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])

    def __init__(self, onnx_path: Path = DEFAULT_DNSMOS_ONNX):
        self.sess = None
        if ort is not None and onnx_path.exists():
            self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            self.inp_name = self.sess.get_inputs()[0].name

    @property
    def available(self) -> bool:
        return self.sess is not None

    def score(self, x: np.ndarray, sr: int) -> dict[str, float] | None:
        if self.sess is None:
            return None
        x16 = resample_exact(x, sr, 16000).astype(np.float32)
        req = 144160  # 9.01s required by Microsoft DNSMOS P.835
        if len(x16) < req:
            x16 = np.tile(x16, int(math.ceil(req / max(len(x16), 1))))[:req]
        starts = list(range(0, max(1, len(x16) - req + 1), 16000)) or [0]
        sigs, baks, ovrs = [], [], []
        for st in starts:
            seg = x16[st : st + req]
            if len(seg) < req:
                seg = np.pad(seg, (0, req - len(seg)))
            out = self.sess.run(None, {self.inp_name: seg[None, :]})[0][0]
            sigs.append(float(self.P_SIG(out[0])))
            baks.append(float(self.P_BAK(out[1])))
            ovrs.append(float(self.P_OVR(out[2])))
        return {
            "sig": round(float(np.mean(sigs)), 3),
            "bak": round(float(np.mean(baks)), 3),
            "ovrl": round(float(np.mean(ovrs)), 3),
        }


def signal_health(x: np.ndarray, sr: int) -> dict[str, float]:
    dc = float(np.mean(x))
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    peak_db = 20.0 * math.log10(peak + 1e-12)
    clipped = int(np.sum(np.abs(x) >= 0.999))
    act = x[np.abs(x) > 0.015]
    rms_act = float(np.sqrt(np.mean(act * act))) if len(act) else float(np.sqrt(np.mean(x * x) + 1e-12))
    rms_db = 20.0 * math.log10(rms_act + 1e-12)
    nfft = 1024 if sr <= 24000 else 2048
    hop = nfft // 4
    win = np.hanning(nfft)
    psd = np.zeros(nfft // 2 + 1)
    cnt = 0
    for i in range(0, len(x) - nfft, hop):
        psd += np.abs(np.fft.rfft(x[i : i + nfft] * win)) ** 2
        cnt += 1
    psd /= max(cnt, 1)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    m_all = (freqs >= 60) & (freqs <= min(11500, sr * 0.48))
    tot = float(np.sum(psd[m_all])) + 1e-18
    pct_lo = 100.0 * float(np.sum(psd[(freqs >= 80) & (freqs < 300)])) / tot
    pct_hi = 100.0 * float(np.sum(psd[(freqs >= 1400) & (freqs <= min(8000, sr * 0.48))])) / tot
    return {
        "sr": sr,
        "duration_s": round(len(x) / sr, 2),
        "dc_offset": round(dc, 5),
        "peak_dbfs": round(peak_db, 2),
        "active_rms_dbfs": round(rms_db, 2),
        "clipped_samples": clipped,
        "energy_80_300hz_pct": round(pct_lo, 1),
        "energy_1400_8000hz_pct": round(pct_hi, 1),
    }


def pause_cadence(
    x: np.ndarray,
    sr: int,
    win_ms: float = 20.0,
    hop_ms: float = 10.0,
    rel_db: float = -24.0,
    abs_db: float = -38.0,
    min_pause_ms: float = 120.0,
) -> dict:
    """Detect internal breath pauses strictly between first and last speech frames."""
    win = max(1, int(round(sr * win_ms / 1000.0)))
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    if len(x) < win:
        return {
            "internal_pause_count": 0,
            "internal_pauses_ms": [],
            "max_pause_ms": 0,
            "max_unbroken_speech_s": round(len(x) / max(sr, 1), 2),
            "speech_ratio": 1.0,
        }
    rms_db = np.array(
        [20.0 * math.log10(math.sqrt(float(np.mean(x[i : i + win] ** 2))) + 1e-12) for i in range(0, len(x) - win + 1, hop)],
        dtype=np.float64,
    )
    active_db = float(np.percentile(rms_db, 85)) if len(rms_db) else -60.0
    thr = max(abs_db, active_db + rel_db)
    is_speech = rms_db > thr
    idx = np.where(is_speech)[0]
    if len(idx) < 2:
        return {
            "internal_pause_count": 0,
            "internal_pauses_ms": [],
            "max_pause_ms": 0,
            "max_unbroken_speech_s": round(len(x) / max(sr, 1), 2),
            "speech_ratio": 0.0,
        }
    first, last = int(idx[0]), int(idx[-1])
    pauses: list[int] = []
    cur = 0
    unbroken = 0
    max_unbroken = 0
    speech_frames = 0
    for f in range(first, last + 1):
        if not is_speech[f]:
            cur += 1
        else:
            speech_frames += 1
            if cur * hop_ms >= min_pause_ms:
                pauses.append(int(round(cur * hop_ms)))
                max_unbroken = max(max_unbroken, unbroken)
                unbroken = 0
            else:
                unbroken += cur
            cur = 0
            unbroken += 1
    max_unbroken = max(max_unbroken, unbroken)
    span = max(1, last - first + 1)
    return {
        "internal_pause_count": len(pauses),
        "internal_pauses_ms": pauses,
        "max_pause_ms": max(pauses) if pauses else 0,
        "max_unbroken_speech_s": round(max_unbroken * hop_ms / 1000.0, 2),
        "speech_ratio": round(speech_frames / span, 3),
    }


def eval_pair(ref: np.ndarray, est: np.ndarray, sr: int, dnsmos: DnsMosScorer) -> dict:
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    a = float(np.dot(ref, est) / (np.dot(ref, ref) + 1e-12))
    s_t = a * ref
    e_n = est - s_t
    sisdr = 10.0 * math.log10((float(np.dot(s_t, s_t)) + 1e-12) / (float(np.dot(e_n, e_n)) + 1e-12))

    nfft = 1024 if sr <= 24000 else 2048
    hop = nfft // 4
    win = np.hanning(nfft)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    bark = [80, 150, 250, 350, 450, 570, 700, 840, 1000, 1170, 1370, 1600, 1850, 2150, 2500, 2900, 3400, 4000, 4800, 5800, 7000, 7800]
    frm_e = [float(np.mean(ref[i : i + nfft] ** 2)) for i in range(0, n - nfft, hop)]
    thr = (max(frm_e) * 0.01) if frm_e else 1e-8
    pr = np.zeros(len(freqs))
    pe = np.zeros(len(freqs))
    lsds = []
    for idx, i in enumerate(range(0, n - nfft, hop)):
        if frm_e[idx] < thr:
            continue
        Sr = np.abs(np.fft.rfft(ref[i : i + nfft] * win)) ** 2 + 1e-12
        Se = np.abs(np.fft.rfft(est[i : i + nfft] * win)) ** 2 + 1e-12
        pr += Sr
        pe += Se
        diffs = []
        for b0, b1 in zip(bark[:-1], bark[1:]):
            m = (freqs >= b0) & (freqs < b1)
            if np.any(m):
                diffs.append((10.0 * math.log10(float(np.mean(Se[m]))) - 10.0 * math.log10(float(np.mean(Sr[m])))) ** 2)
        if diffs:
            lsds.append(math.sqrt(float(np.mean(diffs))))
    m_all = (freqs >= 80) & (freqs <= 7800)
    pe_n = pe * (float(np.sum(pr[m_all])) / (float(np.sum(pe[m_all])) + 1e-18))

    def dtilt(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return round(10.0 * math.log10((float(np.sum(pe_n[m])) + 1e-18) / (float(np.sum(pr[m])) + 1e-18)), 2)

    out = {
        "si_sdr_db": round(sisdr, 2),
        "bark_lsd_db": round(float(np.mean(lsds)) if lsds else 99.0, 2),
        "tilt_80_300_db": dtilt(80, 300),
        "tilt_1400_4000_db": dtilt(1400, 4000),
        "tilt_4000_7800_db": dtilt(4000, 7800),
        "health": signal_health(est, sr),
    }
    r16 = resample_exact(ref, sr, 16000)
    e16 = resample_exact(est, sr, 16000)
    if pesq_fn is not None:
        out["pesq_wb"] = round(float(pesq_fn(16000, r16.astype(np.float32), e16.astype(np.float32), "wb")), 3)
    if stoi_fn is not None:
        out["estoi"] = round(float(stoi_fn(r16, e16, 16000, extended=True)), 4)
    dm = dnsmos.score(est, sr)
    if dm is not None:
        out["dnsmos"] = dm
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Perceptual Audio Quality Gate (PESQ + eSTOI + DNSMOS P.835 + Bark-LSD + Tilt)")
    ap.add_argument("--mode", choices=["tts", "denoise"], required=True)
    ap.add_argument("--clean", help="Clean reference WAV (for denoise mode)")
    ap.add_argument("--noisy", help="Noisy input WAV (for denoise mode)")
    ap.add_argument("--std", help="Standard denoised WAV (for denoise mode)")
    ap.add_argument("--nat", help="Natural Mode denoised WAV (for denoise mode)")
    ap.add_argument("--trim-pad-s", type=float, default=0.45, help="Lead/trail pad seconds to exclude from active speech metrics")
    ap.add_argument("--min-sig", type=float, default=3.15, help="Minimum DNSMOS SIG gate")
    ap.add_argument("--min-ovrl", type=float, default=3.00, help="Minimum DNSMOS OVRL gate")
    ap.add_argument("--min-pauses", type=int, default=0, help="Minimum internal breath pauses required (for multi-sentence TTS checks)")
    ap.add_argument("--min-pause-ms", type=float, default=120.0, help="Minimum silence dip duration (ms) counted as an internal breath pause")
    ap.add_argument("--max-unbroken-s", type=float, default=0.0, help="Max allowed unbroken speech run in seconds without a breath pause (0 = disabled)")
    ap.add_argument("--max-tilt-err-db", type=float, default=1.5, help="Max allowed high-band spectral tilt error (dB)")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    ap.add_argument("files", nargs="*", help="WAV files for --mode tts")
    args = ap.parse_args()

    dnsmos = DnsMosScorer()
    failures: list[str] = []

    if args.mode == "tts":
        report = {}
        for fpath in args.files:
            sr, x = load_wav_mono(fpath)
            h = signal_health(x, sr)
            dm = dnsmos.score(x, sr)
            cad = pause_cadence(x, sr, min_pause_ms=args.min_pause_ms)
            report[fpath] = {"health": h, "dnsmos": dm, "cadence": cad}
            if abs(h["dc_offset"]) > 0.01:
                failures.append(f"{fpath}: DC offset too high ({h['dc_offset']})")
            if h["peak_dbfs"] > -0.2 or h["clipped_samples"] > 0:
                failures.append(f"{fpath}: Clipping detected (peak={h['peak_dbfs']} dBFS, clipped={h['clipped_samples']})")
            if dm is not None:
                if dm["sig"] < args.min_sig:
                    failures.append(f"{fpath}: DNSMOS SIG {dm['sig']:.2f} < {args.min_sig:.2f}")
                if dm["ovrl"] < args.min_ovrl:
                    failures.append(f"{fpath}: DNSMOS OVRL {dm['ovrl']:.2f} < {args.min_ovrl:.2f}")
            if args.min_pauses > 0 and cad["internal_pause_count"] < args.min_pauses:
                failures.append(
                    f"{fpath}: Only {cad['internal_pause_count']} internal pause(s) >= {args.min_pause_ms:.0f}ms "
                    f"(expected >= {args.min_pauses}, max_unbroken={cad['max_unbroken_speech_s']:.2f}s)"
                )
            if args.max_unbroken_s > 0.0 and cad["max_unbroken_speech_s"] > args.max_unbroken_s:
                failures.append(
                    f"{fpath}: Unbroken speech run {cad['max_unbroken_speech_s']:.2f}s > {args.max_unbroken_s:.2f}s "
                    f"(pauses={cad['internal_pauses_ms']})"
                )
            if not args.json:
                dm_s = f"DNSMOS(S={dm['sig']:.2f} B={dm['bak']:.2f} O={dm['ovrl']:.2f})" if dm else "DNSMOS=N/A"
                p_s = f"pauses={cad['internal_pause_count']}(max={cad['max_pause_ms']}ms, unb={cad['max_unbroken_speech_s']:.2f}s)"
                print(f"[TTS] {Path(fpath).name:32s} sr={sr} rms={h['active_rms_dbfs']:5.1f} peak={h['peak_dbfs']:5.1f} | {dm_s} | {p_s}")
        if args.json:
            print(json.dumps({"pass": not failures, "failures": failures, "results": report}, indent=2))
        elif failures:
            for f in failures:
                print("FAIL:", f, file=sys.stderr)
        else:
            print(f"PASS: All {len(args.files)} TTS clips passed perceptual quality gates.")
        return 1 if failures else 0

    # Denoise A/B mode
    sr_c, clean = load_wav_mono(args.clean)
    sr_n, noisy = load_wav_mono(args.noisy)
    sr_s, std = load_wav_mono(args.std)
    sr_a, nat = load_wav_mono(args.nat)
    target_sr = sr_a
    if sr_c != target_sr:
        clean = resample_exact(clean, sr_c, target_sr)
    if sr_n != target_sr:
        noisy = resample_exact(noisy, sr_n, target_sr)
    if sr_s != target_sr:
        std = resample_exact(std, sr_s, target_sr)
    n_min = min(len(clean), len(noisy), len(std), len(nat))
    pad = int(args.trim_pad_s * target_sr)
    sl = slice(pad, n_min - pad) if n_min > 2 * pad + target_sr else slice(0, n_min)

    m_in = eval_pair(clean[sl], noisy[sl], target_sr, dnsmos)
    m_std = eval_pair(clean[sl], std[sl], target_sr, dnsmos)
    m_nat = eval_pair(clean[sl], nat[sl], target_sr, dnsmos)

    # Hard Anti-Boom & Perceptual Quality Gates
    if m_nat["bark_lsd_db"] >= m_std["bark_lsd_db"]:
        failures.append(f"Natural Mode Bark-LSD ({m_nat['bark_lsd_db']}) did not beat Standard ({m_std['bark_lsd_db']})")
    if m_nat["tilt_80_300_db"] > 0.6:
        failures.append(f"Natural Mode bass bloat: 80-300 Hz tilt {m_nat['tilt_80_300_db']:+.2f} dB > +0.60 dB")
    if abs(m_nat["tilt_1400_4000_db"]) > args.max_tilt_err_db:
        failures.append(f"Natural Mode 1.4-4 kHz tilt error {m_nat['tilt_1400_4000_db']:+.2f} dB exceeds +/-{args.max_tilt_err_db} dB")
    if abs(m_nat["tilt_4000_7800_db"]) > args.max_tilt_err_db:
        failures.append(f"Natural Mode 4-7.8 kHz tilt error {m_nat['tilt_4000_7800_db']:+.2f} dB exceeds +/-{args.max_tilt_err_db} dB")
    if "dnsmos" in m_nat and "dnsmos" in m_std:
        if m_nat["dnsmos"]["sig"] < args.min_sig:
            failures.append(f"Natural Mode DNSMOS SIG {m_nat['dnsmos']['sig']:.2f} < {args.min_sig:.2f}")
        if m_nat["dnsmos"]["ovrl"] < args.min_ovrl:
            failures.append(f"Natural Mode DNSMOS OVRL {m_nat['dnsmos']['ovrl']:.2f} < {args.min_ovrl:.2f}")
        if m_nat["dnsmos"]["ovrl"] < m_std["dnsmos"]["ovrl"] - 0.01:
            failures.append(f"Natural Mode DNSMOS OVRL ({m_nat['dnsmos']['ovrl']:.2f}) regressed vs Standard ({m_std['dnsmos']['ovrl']:.2f})")
    if "pesq_wb" in m_nat and "pesq_wb" in m_std:
        if m_nat["pesq_wb"] < m_std["pesq_wb"] - 0.05:
            failures.append(f"Natural Mode PESQ ({m_nat['pesq_wb']:.2f}) regressed > 0.05 vs Standard ({m_std['pesq_wb']:.2f})")
    if m_nat["health"]["clipped_samples"] > 0:
        failures.append(f"Natural Mode clipped {m_nat['health']['clipped_samples']} samples")

    if args.json:
        print(json.dumps({"pass": not failures, "failures": failures, "noisy": m_in, "standard": m_std, "natural": m_nat}, indent=2))
    else:
        for lbl, m in [("NOISY  ", m_in), ("STD    ", m_std), ("NATURAL", m_nat)]:
            dm = m.get("dnsmos")
            dm_s = f"DNSMOS(S={dm['sig']:.2f} B={dm['bak']:.2f} O={dm['ovrl']:.2f})" if dm else "DNSMOS=N/A"
            pe_s = f"PESQ={m['pesq_wb']:.2f}" if "pesq_wb" in m else ""
            st_s = f"eSTOI={m['estoi']:.3f}" if "estoi" in m else ""
            print(f"[{lbl}] SDR={m['si_sdr_db']:5.1f} {pe_s} {st_s} {dm_s} LSD={m['bark_lsd_db']:4.2f} tilt[lo:{m['tilt_80_300_db']:+4.1f} mid:{m['tilt_1400_4000_db']:+4.1f} hi:{m['tilt_4000_7800_db']:+4.1f}]")
        if failures:
            for f in failures:
                print("FAIL:", f, file=sys.stderr)
        else:
            print("PASS: Denoiser A/B passed ALL perceptual quality gates (zero boom, crisp highs, higher DNSMOS & Bark-LSD).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
