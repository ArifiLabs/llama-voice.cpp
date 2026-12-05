#!/usr/bin/env python3
"""Comprehensive 4-engine A/B benchmark suite for llama-voice.cpp on SER7.

Runs strictly read-only against local reference models and isolated test ports (:18207/:18208),
never touching any live SER7 voice service. Saves neutral A/B listening WAV pairs to
git-ignored `data/ab/` and emits structured JSON metrics for receipts & website tables.
"""

from __future__ import annotations

import json
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AB_DIR = ROOT / "data" / "ab"
AB_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = Path(os.environ.get("LLAMA_VOICE_DATA_DIR", str(ROOT / "models")))
REVERB_PY = Path(os.environ.get("LLAMA_VOICE_REVERB_PY", str(DATA_DIR / "reverb-tts" / ".venv" / "bin" / "python")))
ORT_PY = Path(os.environ.get("LLAMA_VOICE_ORT_PY", str(DATA_DIR / "sidechat" / ".venv" / "bin" / "python")))
STT_PY = Path(os.environ.get("LLAMA_VOICE_STT_PY", str(DATA_DIR / "stt" / "moonshine" / ".venv" / "bin" / "python")))

REVERB_GGUF = ROOT / "models" / "reverb-tts-q8_0.gguf"
DAC_GGUF = ROOT / "models" / "higgs-dac-decoder-f16.gguf"
KALE_GGUF = ROOT / "models" / "kale-nano.gguf"
STT_GGUF = Path(os.environ.get("LLAMA_VOICE_STT_MODEL", str(DATA_DIR / "stt" / "moonshine" / "model.gguf")))
OMNI_GGUF = Path(os.environ.get("LLAMA_VOICE_OMNI_MODEL", str(DATA_DIR / "llm" / "lfm3" / "mmproj-LFM3-Omni-2B-Q8_0.gguf")))
VOICE_JSON = Path(os.environ.get("LLAMA_VOICE_TEST_VOICE", str(DATA_DIR / "reverb-tts" / "models" / "reverb-tts" / "voices" / "en_male_narrator_1.json")))
KALE_SRC_DIR = Path(os.environ.get("LLAMA_VOICE_KALE_DIR", str(DATA_DIR / "kale-nano")))
MOONSHINE_RT_DIR = Path(os.environ.get("LLAMA_VOICE_STT_RT_DIR", str(DATA_DIR / "stt" / "moonshine" / "runtime")))
REVERB_MODEL_DIR = Path(os.environ.get("LLAMA_VOICE_REVERB_DIR", str(DATA_DIR / "reverb-tts" / "models" / "reverb-tts")))
CODEC_MODEL_DIR = Path(os.environ.get("LLAMA_VOICE_CODEC_DIR", str(DATA_DIR / "reverb-tts" / "models" / "higgs-codec")))

SERVER_BIN = ROOT / "build" / "llama-voice-server"
CLI_BIN = ROOT / "build" / "llama-voice-cli"
HTTP_PORT = 18218
WYOMING_PORT = 18217

PROMPTS = [
    ("short", "All systems are online and operating within normal parameters."),
    (
        "medium",
        "Local voice synthesis should be fast, private, and indistinguishable from studio audio. "
        "Running every neural layer natively in C plus plus eliminates Python overhead and keeps latency low.",
    ),
    (
        "numbers",
        "The Radeon 780M completed 128 frames in 610 ms at 24 kHz with 99.9% accuracy and $0 cloud cost.",
    ),
]


def norm_words(text: str) -> list[str]:
    s = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    return [w for w in s.split() if w]


def word_error_rate(ref: str, hyp: str) -> float:
    r, h = norm_words(ref), norm_words(hyp)
    if not r:
        return 0.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, dp[0] = dp[0], i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if rw == hw else 1))
            prev = cur
    return dp[-1] / len(r)


def wait_health(port: int, timeout_s: float = 40.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception:
            time.sleep(0.15)
    raise RuntimeError("llama-voice-server did not become healthy")


def http_post_json(port: int, path: str, body: dict) -> tuple[bytes, dict]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read(), dict(r.headers.items())


def http_post_wav(port: int, path: str, wav_bytes: bytes) -> tuple[dict, dict]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=wav_bytes,
        headers={"Content-Type": "audio/wav"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8")), dict(r.headers.items())


def wav_rms_dur(wav_bytes: bytes) -> tuple[float, float]:
    pcm = np.frombuffer(wav_bytes[44:], dtype="<i2").astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(pcm * pcm))), len(pcm) / 24000.0


def run_kale_ort_baseline() -> dict:
    """Measure Python + ONNX Runtime + Node frontend baseline end-to-end."""
    code = r"""
import json, resource, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

kale_dir = Path(sys.argv[3])
sys.path.insert(0, str(kale_dir / "python"))
from kale_tts import KaleTTS, to_wav

prompts = json.loads(sys.argv[1])
ab_dir = Path(sys.argv[2])

t0 = time.perf_counter()
tts = KaleTTS(str(kale_dir), threads=8, frontend=None)
load_ms = (time.perf_counter() - t0) * 1000.0

def node_frontend(text):
    t_fe0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.jsonl"
        out = Path(td) / "out.json"
        inp.write_text(json.dumps({"id": "0", "text": text}) + "\n")
        subprocess.run(
            ["node", str(kale_dir / "frontend" / "to_ids.mjs"), str(inp), str(out)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        rows = json.loads(out.read_text())
    fe_ms = (time.perf_counter() - t_fe0) * 1000.0
    return [tts._ids(ipa, "en-us") for ipa in rows[0]["ipa"]], fe_ms

# Warmup
w_ids, _ = node_frontend("Ready.")
_ = tts.speak_ids(w_ids[0], voice="kenzie")

results = {"load_ms": round(load_ms, 1), "cases": {}}
for pid, text in prompts:
    ids_list, fe_ms = node_frontend(text)
    times = []
    wav = None
    for _ in range(3):
        t1 = time.perf_counter()
        parts = [tts.speak_ids(ids, voice="kenzie") for ids in ids_list]
        wav = parts[0] if len(parts) == 1 else np.concatenate([x for p in parts for x in (p, np.zeros(int(0.12*24000), np.float32))])
        times.append((time.perf_counter() - t1) * 1000.0)
    med_ms = sorted(times)[1]
    dur = len(wav) / 24000.0
    (ab_dir / f"kale_{pid}_ort.wav").write_bytes(to_wav(wav))
    results["cases"][pid] = {
        "fe_node_ms": round(fe_ms, 1),
        "model_ms": round(med_ms, 2),
        "e2e_with_node_ms": round(fe_ms + med_ms, 1),
        "audio_s": round(dur, 2),
        "rtf_model": round((med_ms / 1000.0) / dur, 4),
        "xrt_model": round(dur / (med_ms / 1000.0), 1),
        "rms": round(float(np.sqrt(np.mean(wav * wav))), 4),
    }

results["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
print(json.dumps(results))
"""
    out = subprocess.check_output([str(ORT_PY), "-c", code, json.dumps(PROMPTS), str(AB_DIR), str(KALE_SRC_DIR)], text=True)
    return json.loads(out.strip().splitlines()[-1])


def run_moonshine_ref_baseline(wav_paths: dict[str, str]) -> dict:
    """Measure reference transcribe_cpp (libtranscribe.so, Vulkan) on the exact same clips."""
    env = os.environ.copy()
    rt_dir = str(MOONSHINE_RT_DIR)
    env["TRANSCRIBE_LIBRARY"] = f"{rt_dir}/libtranscribe.so"
    env["LD_LIBRARY_PATH"] = f"{rt_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    code = r"""
import json, resource, sys, time, wave
import numpy as np
import transcribe_cpp

wav_map = json.loads(sys.argv[1])
t0 = time.perf_counter()
model = transcribe_cpp.Model(sys.argv[2], backend="vulkan")
session = model.session()
load_ms = (time.perf_counter() - t0) * 1000.0

def load_wav_16k(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
    if sr != 16000:
        x_old = np.linspace(0, 1, len(raw), endpoint=False)
        x_new = np.linspace(0, 1, int(round(len(raw) * 16000 / sr)), endpoint=False)
        raw = np.interp(x_new, x_old, raw).astype(np.float32)
    return np.ascontiguousarray(raw, dtype=np.float32)

# warmup
first_pcm = load_wav_16k(next(iter(wav_map.values())))
_ = session.run(first_pcm)

res = {"load_ms": round(load_ms, 1), "backend": str(model.device.name if hasattr(model, "device") and model.device else "vulkan"), "cases": {}}
for k, p in wav_map.items():
    pcm = load_wav_16k(p)
    dur = len(pcm) / 16000.0
    times = []
    txt = ""
    for _ in range(3):
        t1 = time.perf_counter()
        out_r = session.run(pcm)
        times.append((time.perf_counter() - t1) * 1000.0)
        txt = out_r.text
    med = sorted(times)[1]
    res["cases"][k] = {
        "audio_s": round(dur, 2),
        "ms": round(med, 1),
        "rtf": round((med / 1000.0) / dur, 4),
        "xrt": round(dur / (med / 1000.0), 1),
        "text": txt.strip(),
    }
session.close()
model.close()
res["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
print(json.dumps(res))
"""
    out = subprocess.check_output([str(STT_PY), "-c", code, json.dumps(wav_paths), str(STT_GGUF)], env=env, text=True)
    return json.loads(out.strip().splitlines()[-1])


def run_reverb_python_baseline() -> dict:
    """Read-only Python Reverb-TTS bf16/int8 CPU baseline on the exact same prompts."""
    code = r"""
import json, resource, subprocess, sys, time, wave
from pathlib import Path
import numpy as np
import torch
from reverb_tts import TTS
from reverb_tts.sampler import SamplerConfig

prompts = json.loads(sys.argv[1])
ab_dir = Path(sys.argv[2])
STUDIO_AF = "highpass=f=75,equalizer=f=240:t=q:w=1.2:g=-1.0,alimiter=limit=0.92"

torch.set_num_threads(8)
t0 = time.perf_counter()
tts = TTS.from_pretrained(
    sys.argv[3],
    codec=sys.argv[4],
    variant="int8",
    device="cpu",
    dtype=torch.bfloat16,
)
load_ms = (time.perf_counter() - t0) * 1000.0
voice = tts.preset_voice("en_male_narrator_1")

def run_ffmpeg_fx(arr, sr):
    t_f0 = time.perf_counter()
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
         "-af", STUDIO_AF, "-f", "s16le", "-ar", str(sr), "-ac", "1", "pipe:1"],
        input=np.asarray(arr, dtype="<f4").tobytes(),
        capture_output=True, check=True, timeout=15,
    )
    return p.stdout, (time.perf_counter() - t_f0) * 1000.0

# Warmup
_ = tts.generate("Ready.", voice, language="en", seed=42,
                 sampler=SamplerConfig(steps=8, polish_bias=0.8, polish_guidance=0.3), speed=1.04)

res = {"load_ms": round(load_ms, 1), "reverb_8step": {}, "reverb_12step": {}}
configs = [
    ("reverb_8step", SamplerConfig(steps=8, polish_bias=0.8, polish_guidance=0.3), 1.04, prompts),
    ("reverb_12step", SamplerConfig(steps=12, polish_bias=0.8, polish_guidance=0.3), 1.05, [prompts[0]]),
]
for skey, scfg, spd, plist in configs:
    for pid, text in plist:
        times_raw, times_fx = [], []
        pcm16 = b""
        dur = 0.0
        rms = 0.0
        for _ in range(2):
            t1 = time.perf_counter()
            audio = tts.generate(text, voice, language="en", seed=42, sampler=scfg, speed=spd)
            raw_ms = (time.perf_counter() - t1) * 1000.0
            arr = np.asarray(audio, dtype=np.float32).reshape(-1)
            pcm16, fx_ms = run_ffmpeg_fx(arr, tts.sample_rate)
            times_raw.append(raw_ms)
            times_fx.append(raw_ms + fx_ms)
            dur = len(arr) / float(tts.sample_rate)
            rms = float(np.sqrt(np.mean(arr * arr)))
        med_raw = sorted(times_raw)[0]
        med_fx = sorted(times_fx)[0]
        out_wav = ab_dir / f"{skey}_{pid}_python.wav"
        with wave.open(str(out_wav), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(int(tts.sample_rate)); w.writeframes(pcm16)
        res[skey][pid] = {
            "ms_no_ffmpeg": round(med_raw, 1),
            "ms_with_ffmpeg": round(med_fx, 1),
            "audio_s": round(dur, 2),
            "rtf_no_ffmpeg": round((med_raw / 1000.0) / max(dur, 1e-6), 4),
            "rtf_with_ffmpeg": round((med_fx / 1000.0) / max(dur, 1e-6), 4),
            "xrt_with_ffmpeg": round(dur / max(med_fx / 1000.0, 1e-6), 2),
            "rms": round(rms, 4),
        }
res["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
print(json.dumps(res))
"""
    p = subprocess.run([str(REVERB_PY), "-c", code, json.dumps(PROMPTS), str(AB_DIR), str(REVERB_MODEL_DIR), str(CODEC_MODEL_DIR)], capture_output=True, text=True)
    if p.returncode != 0:
        return {"error": p.stderr.strip()[-1000:]}
    return json.loads(p.stdout.strip().splitlines()[-1])


def run_native_unified_server() -> tuple[dict, dict[str, str]]:
    """Run unified 4-engine llama-voice-server on isolated ports and collect median timings + A/B WAVs."""
    t_boot0 = time.perf_counter()
    proc = subprocess.Popen(
        [
            str(SERVER_BIN),
            "--reverb", str(REVERB_GGUF),
            "--dac", str(DAC_GGUF),
            "--kale", str(KALE_GGUF),
            "--stt", str(STT_GGUF),
            "--omni", str(OMNI_GGUF),
            "--voice", f"narrator={VOICE_JSON}",
            "--http-port", str(HTTP_PORT),
            "--wyoming-port", str(WYOMING_PORT),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    saved_wavs: dict[str, str] = {}
    try:
        health0 = wait_health(HTTP_PORT, 45.0)
        ready_ms = (time.perf_counter() - t_boot0) * 1000.0

        out: dict = {
            "ready_wall_ms": round(ready_ms, 1),
            "ready_rss_mb": round(health0["peak_rss_mb"], 1),
            "reverb_8step": {},
            "reverb_12step": {},
            "kale_kenzie": {},
            "kale_jack": {},
            "moonshine_vk": {},
            "omni_vk": {},
        }

        # 1. Reverb-TTS 8-step & 12-step
        for steps_key, voice in [("reverb_8step", "narrator_fast"), ("reverb_12step", "narrator_studio")]:
            for pid, text in PROMPTS:
                if steps_key == "reverb_12step" and pid != "short":
                    continue
                times = []
                wav = b""
                for _ in range(3):
                    wav, hdrs = http_post_json(
                        HTTP_PORT, "/v1/audio/speech",
                        {"model": "reverb-tts", "voice": voice, "input": text, "response_format": "wav"},
                    )
                    times.append(float(hdrs.get("X-Synthesis-Ms", "0")))
                rms, dur = wav_rms_dur(wav)
                med = statistics.median(times)
                wpath = AB_DIR / f"{steps_key}_{pid}_native.wav"
                wpath.write_bytes(wav)
                if steps_key == "reverb_8step":
                    saved_wavs[f"reverb_{pid}"] = str(wpath)
                # Round-trip STT verification
                stt_js, _ = http_post_wav(HTTP_PORT, "/v1/audio/transcriptions", wav)
                out[steps_key][pid] = {
                    "ms": round(med, 1),
                    "audio_s": round(dur, 2),
                    "rtf": round((med / 1000.0) / dur, 4),
                    "xrt": round(dur / (med / 1000.0), 1),
                    "rms": round(rms, 4),
                    "stt_text": stt_js["text"],
                    "wer": round(word_error_rate(text, stt_js["text"]), 4),
                }

        # 2. Kale-TTS Nano (US kenzie & UK jack)
        for kkey, voice in [("kale_kenzie", "kenzie"), ("kale_jack", "jack")]:
            for pid, text in PROMPTS:
                if kkey == "kale_jack" and pid != "short":
                    continue
                times = []
                wav = b""
                for _ in range(3):
                    wav, hdrs = http_post_json(
                        HTTP_PORT, "/v1/audio/speech",
                        {"model": "kale-nano", "voice": voice, "input": text, "response_format": "wav"},
                    )
                    times.append(float(hdrs.get("X-Synthesis-Ms", "0")))
                rms, dur = wav_rms_dur(wav)
                med = statistics.median(times)
                wpath = AB_DIR / f"{kkey}_{pid}_native.wav"
                wpath.write_bytes(wav)
                if kkey == "kale_kenzie":
                    saved_wavs[f"kale_{pid}"] = str(wpath)
                stt_js, _ = http_post_wav(HTTP_PORT, "/v1/audio/transcriptions", wav)
                out[kkey][pid] = {
                    "ms": round(med, 2),
                    "audio_s": round(dur, 2),
                    "rtf": round((med / 1000.0) / dur, 4),
                    "xrt": round(dur / (med / 1000.0), 1),
                    "rms": round(rms, 4),
                    "stt_text": stt_js["text"],
                    "wer": round(word_error_rate(text, stt_js["text"]), 4),
                }

        # 3. Moonshine STT warm benchmark on saved clips
        for k, wp in saved_wavs.items():
            wav_bytes = Path(wp).read_bytes()
            times = []
            stt_js = {}
            for _ in range(3):
                stt_js, hdrs = http_post_wav(HTTP_PORT, "/v1/audio/transcriptions", wav_bytes)
                times.append(float(hdrs.get("X-Transcribe-Ms", "0")))
            med = statistics.median(times)
            _, dur = wav_rms_dur(wav_bytes)
            out["moonshine_vk"][k] = {
                "audio_s": round(dur, 2),
                "ms": round(med, 1),
                "rtf": round((med / 1000.0) / dur, 4),
                "xrt": round(dur / (med / 1000.0), 1),
                "text": stt_js["text"],
            }

        # 4. LFM3-Omni Audio Encoder warm benchmark on reverb_short & reverb_medium
        for k in ("reverb_short", "reverb_medium"):
            wav_bytes = Path(saved_wavs[k]).read_bytes()
            enc_times, tot_times = [], []
            emb_js = {}
            for _ in range(3):
                emb_js, _ = http_post_wav(HTTP_PORT, "/v1/audio/embeddings", wav_bytes)
                enc_times.append(float(emb_js["encode_ms"]))
                tot_times.append(float(emb_js["total_ms"]))
            dur = float(emb_js["audio_s"])
            med_e = statistics.median(enc_times)
            med_t = statistics.median(tot_times)
            out["omni_vk"][k] = {
                "audio_s": round(dur, 2),
                "n_tokens": emb_js["n_tokens"],
                "proj_dim": emb_js["proj_dim"],
                "encode_ms": round(med_e, 1),
                "total_ms": round(med_t, 1),
                "xrt_encode": round(dur / (med_e / 1000.0), 1),
                "xrt_total": round(dur / (med_t / 1000.0), 1),
                "rms": round(float(emb_js["rms"]), 4),
            }

        health1 = wait_health(HTTP_PORT, 5.0)
        out["peak_rss_mb"] = round(health1["peak_rss_mb"], 1)
        return out, saved_wavs
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()


def main() -> int:
    report = {}
    print("[1/4] Running unified native 4-engine llama-voice-server A/B benchmarks...", file=sys.stderr)
    report["native_unified"], saved_wavs = run_native_unified_server()

    print("[2/4] Running Kale-TTS Nano Python+ORT+Node baseline...", file=sys.stderr)
    report["kale_ort_baseline"] = run_kale_ort_baseline()

    print("[3/4] Running Moonshine reference libtranscribe.so baseline...", file=sys.stderr)
    report["moonshine_ref_baseline"] = run_moonshine_ref_baseline(saved_wavs)

    print("[4/4] Running live Python PyTorch Reverb-TTS bf16/int8 baseline + saving A/B WAVs...", file=sys.stderr)
    report["reverb_python_baseline"] = run_reverb_python_baseline()

    # Verify WER on Python Reverb & Kale ORT WAVs via Moonshine reference too!
    extra_wavs = {}
    for pid, _ in PROMPTS:
        for tag, fname in [
            (f"reverb_py_8step_{pid}", f"reverb_8step_{pid}_python.wav"),
            (f"kale_ort_{pid}", f"kale_{pid}_ort.wav"),
        ]:
            fp = AB_DIR / fname
            if fp.is_file():
                extra_wavs[tag] = str(fp)
    if (AB_DIR / "reverb_12step_short_python.wav").is_file():
        extra_wavs["reverb_py_12step_short"] = str(AB_DIR / "reverb_12step_short_python.wav")
    if extra_wavs:
        ref_extra = run_moonshine_ref_baseline(extra_wavs)
        prompt_map = dict(PROMPTS)
        wer_summary = {}
        for k, row in ref_extra["cases"].items():
            pid = k.split("_")[-1]
            wer_summary[k] = {
                "text": row["text"],
                "wer": round(word_error_rate(prompt_map[pid], row["text"]), 4),
            }
        report["baseline_tts_wer"] = wer_summary

    # Exact parity check: Moonshine native Vulkan vs reference libtranscribe.so
    stt_diffs = {}
    for k, nv in report["native_unified"]["moonshine_vk"].items():
        rf = report["moonshine_ref_baseline"]["cases"][k]
        stt_diffs[k] = {
            "exact_match": nv["text"].strip() == rf["text"].strip(),
            "wer_vs_ref": round(word_error_rate(rf["text"], nv["text"]), 4),
            "native_ms": nv["ms"],
            "ref_ms": rf["ms"],
            "speedup": round(rf["ms"] / max(nv["ms"], 0.1), 2),
        }
    report["moonshine_ab_comparison"] = stt_diffs

    out_path = AB_DIR / "ab_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nSaved A/B report to {out_path} and listening WAV pairs in {AB_DIR}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
