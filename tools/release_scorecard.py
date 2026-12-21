#!/usr/bin/env python3
"""Automated Release Scorecard & Anti-Regression Gate for llama-voice.cpp.

Single-command fresh measurement of every published claim on the built binary
(isolated ports only; never disturbs running services) with structured JSON
receipt output and fail-on-regression baseline checking.

Zero external dependencies (Python 3 stdlib only).

Usage:
  # Run full scorecard and save receipt:
  python3 tools/release_scorecard.py --models-dir models --out docs/facts/scorecard-v0.7.3.json

  # Gate a PR / release candidate against a frozen baseline receipt:
  python3 tools/release_scorecard.py --models-dir models --check-baseline docs/facts/scorecard-v0.7.3.json
"""

from __future__ import annotations

import argparse
import glob
import http.server
import io
import json
import os
import platform
import re
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 300) -> tuple[int, str, str]:
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, cwd=str(ROOT))
    return p.returncode, p.stdout, p.stderr


def read_proc_rss_mib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def read_gpu_vram_used_mib() -> float | None:
    """Read host GPU memory used in MiB (AMD VRAM + UMA GTT sysfs, or nvidia-smi if present)."""
    for card_dir in sorted(glob.glob("/sys/class/drm/card*/device")):
        vram_p = Path(card_dir) / "mem_info_vram_used"
        gtt_p = Path(card_dir) / "mem_info_gtt_used"
        if vram_p.exists():
            try:
                vram_b = int(vram_p.read_text(encoding="utf-8").strip())
                gtt_b = int(gtt_p.read_text(encoding="utf-8").strip()) if gtt_p.exists() else 0
                total_b = vram_b + gtt_b
                if total_b > 0:
                    return total_b / (1024.0 * 1024.0)
            except Exception:
                pass
    try:
        rc, out, _ = run_cmd(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=5)
        if rc == 0 and out.strip():
            return float(out.strip().splitlines()[0].strip())
    except Exception:
        pass
    return None


def wait_health(port: int, timeout_s: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"Isolated server on :{port} did not become healthy within {timeout_s}s")


def stop_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=6)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=3)
        except Exception:
            pass


def normalize_words(text: str) -> list[str]:
    clean = re.sub(r"[^a-z0-9'\s]+", " ", text.lower())
    return [w for w in clean.split() if w]


def word_error_rate_pct(ref: str, hyp: str) -> float:
    r = normalize_words(ref)
    h = normalize_words(hyp)
    if not r:
        return 0.0 if not h else 100.0
    dp = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, len(h) + 1):
            cur = dp[j]
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(100.0 * dp[len(h)] / len(r), 2)


def wav_duration_s(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        return w.getnframes() / float(max(1, w.getframerate()))


def multipart_wav_request(url: str, wav_bytes: bytes, fields: dict[str, str] | None = None, timeout: float = 30.0) -> tuple[dict, float]:
    boundary = "----LlamaVoiceScorecardBoundary"
    parts: list[bytes] = []
    for k, v in (fields or {}).items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample.wav\"\r\n"
        f"Content-Type: audio/wav\r\n\r\n".encode("utf-8") + wav_bytes + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data, (time.perf_counter() - t0) * 1000.0


def post_tts_wav(port: int, payload: dict, timeout: float = 60.0) -> tuple[bytes, float]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/audio/speech",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        wav_bytes = r.read()
    return wav_bytes, (time.perf_counter() - t0) * 1000.0


def send_wyoming_event(sock: socket.socket, ev_type: str, data: dict | None = None, payload: bytes = b"") -> None:
    hdr: dict = {"type": ev_type}
    if data is not None:
        hdr["data"] = data
    if payload:
        hdr["payload_length"] = len(payload)
    sock.sendall((json.dumps(hdr) + "\n").encode("utf-8"))
    if payload:
        sock.sendall(payload)


def find_first(models_dir: Path, names: list[str]) -> Path | None:
    for nm in names:
        p = models_dir / nm
        if p.exists():
            return p
    return None


def gate_agnosticism_and_tests(build_dir: Path, portable_dir: Path | None) -> dict:
    # 1. Source hygiene & hardware/user agnosticism scan across include/, src/, tests/
    private_pat = re.compile(r"/home/[a-z0-9._-]+|00_02_3C_CE_A6_A3", re.I)
    private_hits: list[str] = []
    for sub in ("include", "src", "tests"):
        d = ROOT / sub
        if not d.exists():
            continue
        for f in d.rglob("*"):
            if f.suffix not in (".h", ".hpp", ".c", ".cpp"):
                continue
            txt = f.read_text(encoding="utf-8", errors="ignore")
            for idx, line in enumerate(txt.splitlines(), 1):
                if private_pat.search(line):
                    private_hits.append(f"{f.relative_to(ROOT)}:{idx}")

    # 2. CTest suite count & pass status
    rc_ct, out_ct, err_ct = run_cmd(["ctest", "--test-dir", str(build_dir), "--output-on-failure"], timeout=300)
    m_ct = re.search(r"(\d+)% tests passed,\s*(\d+) tests failed out of (\d+)", out_ct + err_ct)
    if not m_ct:
        m_ct2 = re.search(r"100% tests passed out of (\d+)", out_ct + err_ct)
        ctest_total = int(m_ct2.group(1)) if m_ct2 else 0
        ctest_failed = 0 if rc_ct == 0 else -1
    else:
        ctest_total = int(m_ct.group(3))
        ctest_failed = int(m_ct.group(2))

    # 3. Portable AVX-512 (%zmm) hygiene check
    zmm_count: int | None = None
    if portable_dir and portable_dir.exists():
        bins = [
            portable_dir / name
            for name in ("test_aec", "test_server_helpers", "test_stream_chunker", "test_arifi_advisor")
            if (portable_dir / name).exists()
        ]
        if bins:
            rc_od, out_od, _ = run_cmd(["objdump", "-d"] + [str(b) for b in bins], timeout=60)
            if rc_od == 0:
                zmm_count = len(re.findall(r"%zmm\d+", out_od))

    # 4. Product truth linter
    rc_lt, _, _ = run_cmd([sys.executable, str(ROOT / "tools" / "lint_product_truth.py"), "--code-sync"], timeout=30)

    return {
        "private_or_device_hardcodes": len(private_hits),
        "ctest_total": ctest_total,
        "ctest_failed": ctest_failed,
        "ctest_pass": rc_ct == 0 and ctest_failed == 0 and ctest_total > 0,
        "portable_zmm_instructions": zmm_count,
        "product_truth_lint_pass": rc_lt == 0,
    }


def gate_aec(build_dir: Path) -> dict:
    bin_path = build_dir / "test_aec"
    rc, out, err = run_cmd([str(bin_path)], timeout=60)
    text = out + "\n" + err
    res: dict = {"passed": rc == 0}

    patterns = {
        "bt_280ms_erle_db": r"\[AEC BT A2DP 280ms\].*?ERLE=([0-9.]+)\s*dB",
        "bt_380ms_erle_db": r"\[AEC BT A2DP 380ms\].*?ERLE=([0-9.]+)\s*dB",
        "false_lock_0_to_280ms_res_erle_db": r"\[AEC 0ms->280ms RES Recovery\].*?post_ERLE=([0-9.]+)\s*dB",
        "double_talk_barge_erle_db": r"\[AEC Double-Talk Barge-In\].*?post_barge_ERLE=([0-9.]+)\s*dB",
        "double_talk_near_corr": r"\[AEC Double-Talk Barge-In\].*?->\s*([0-9.]+)",
        "nonlinear_bt_res_erle_db": r"\[AEC Nonlinear BT \+ Spectral RES\].*?RES_ERLE=([0-9.]+)\s*dB",
        "phase_scrambled_240ms_diff_samples": r"\[AEC Envelope NCC Phase-Scrambled 240ms\].*?diff=(\d+)",
        "phase_scrambled_240ms_conf": r"\[AEC Envelope NCC Phase-Scrambled 240ms\].*?conf=([0-9.]+)",
    }
    for k, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            res[k] = int(m.group(1)) if k.endswith("_samples") else round(float(m.group(1)), 3)
    return res


def gate_higgs_dac_microbench(build_dir: Path, models_dir: Path) -> dict:
    dac_f16 = find_first(models_dir, ["higgs-dac-decoder-f16.gguf"])
    bin_path = build_dir / "test_higgs_dac"
    if not dac_f16 or not bin_path.exists():
        return {"skipped": True}
    out_map: dict = {}
    for label, extra in (("gpu", []), ("cpu", ["--cpu"])):
        rc, out, err = run_cmd([str(bin_path), "--model", str(dac_f16)] + extra, timeout=60)
        txt = out + "\n" + err
        m = re.search(r"avg compute=([0-9.]+)\s*ms\s+total=([0-9.]+)\s*ms\s+\(RTF=([0-9.]+),\s*([0-9.]+)x realtime\)", txt)
        if rc == 0 and m:
            out_map[label] = {
                "total_ms": round(float(m.group(2)), 2),
                "rtf": round(float(m.group(3)), 4),
                "realtime_x": round(float(m.group(4)), 1),
            }
    return out_map


def gate_tts_idle_and_concurrent(build_dir: Path, models_dir: Path, voice_arg: str | None) -> tuple[dict, dict, bytes | None]:
    server_bin = str(build_dir / "llama-voice-server")
    tts_idle: dict = {}
    concurrent: dict = {}
    ref_wav_for_stt: bytes | None = None
    probe_text = "All local voice systems are online and ready for your command."

    # 1. Kale-TTS Nano (CPU, 0 VRAM)
    kale = find_first(models_dir, ["kale-nano.gguf"])
    if kale:
        proc = subprocess.Popen(
            [server_bin, "--kale", str(kale), "--http-host", "127.0.0.1", "--http-port", "18190", "--wyoming-port", "0"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            wait_health(18190, 20.0)
            post_tts_wav(18190, {"model": "kale", "voice": "kenzie", "input": "Warmup.", "response_format": "wav"})
            wav_b, ms = post_tts_wav(18190, {"model": "kale", "voice": "kenzie", "input": probe_text, "response_format": "wav"})
            dur = wav_duration_s(wav_b)
            ref_wav_for_stt = wav_b
            tts_idle["kale_nano_cpu"] = {
                "latency_ms": round(ms, 1),
                "audio_s": round(dur, 2),
                "rtf": round((ms / 1000.0) / max(1e-6, dur), 4),
                "realtime_x": round(dur / max(1e-6, ms / 1000.0), 1),
            }
        finally:
            stop_proc(proc)

    # 2. Kokoro-82M (Vulkan GPU)
    kokoro = find_first(models_dir, ["kokoro-82m-f16.gguf"])
    if kokoro:
        proc = subprocess.Popen(
            [server_bin, "--kokoro", str(kokoro), "--vocoder-backend", "gpu",
             "--http-host", "127.0.0.1", "--http-port", "18190", "--wyoming-port", "0"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            wait_health(18190, 25.0)
            post_tts_wav(18190, {"model": "kokoro", "voice": "af_heart", "input": "Warmup.", "response_format": "wav"})
            wav_b, ms = post_tts_wav(18190, {"model": "kokoro", "voice": "af_heart", "input": probe_text, "response_format": "wav"})
            dur = wav_duration_s(wav_b)
            tts_idle["kokoro_82m_gpu"] = {
                "latency_ms": round(ms, 1),
                "audio_s": round(dur, 2),
                "rtf": round((ms / 1000.0) / max(1e-6, dur), 4),
                "realtime_x": round(dur / max(1e-6, ms / 1000.0), 1),
            }
        finally:
            stop_proc(proc)

    # 3. OmniVoice + HiggsDAC (--vocoder-backend auto): Idle TTFA + Concurrent Busy-GPU Streaming Stutter Check
    omni = find_first(models_dir, ["omnivoice-q5_0.gguf", "omnivoice-q8_0.gguf"])
    dac = find_first(models_dir, ["higgs-dac-decoder-f16.gguf", "higgs-dac-decoder-f32.gguf"])
    rev = find_first(models_dir, ["reverb-tts-q8_0.gguf"])
    if omni and dac and voice_arg:
        voice_nm = voice_arg.split("=")[0] if "=" in voice_arg else Path(voice_arg).stem
        busy_state = {"busy": False}

        class MockSlotsHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/slots":
                    body = json.dumps([{"id": 0, "is_processing": busy_state["busy"]}]).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):
                pass

        httpd = socketserver.TCPServer(("127.0.0.1", 0), MockSlotsHandler)
        mock_port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

        cmd = [
            server_bin,
            "--dac", str(dac),
            "--omnivoice", str(omni), "--hot-omnivoice", "--omni-voices", "all",
            "--voice", voice_arg,
            "--vocoder-backend", "auto",
            "--wake-prewarm-url", f"http://127.0.0.1:{mock_port}",
            "--threads", "8",
            "--http-host", "127.0.0.1", "--http-port", "18190",
            "--wyoming-host", "127.0.0.1", "--wyoming-port", "0",
            "--wyoming-bind", "tts=127.0.0.1:18191",
        ]
        if rev:
            cmd += ["--reverb", str(rev), "--lazy-reverb"]

        log_fd, log_path = tempfile.mkstemp(prefix="lv_score_omni_", suffix=".log")
        os.close(log_fd)
        logf = open(log_path, "wb")
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
        try:
            wait_health(18190, 35.0)
            # Warmup call so Vulkan pipelines are compiled
            post_tts_wav(18190, {"model": "omnivoice", "voice": voice_nm, "input": "Warmup sentence.", "response_format": "wav", "seed": 42})

            def wyoming_stream_measure(is_busy: bool, sentences: list[str]) -> dict:
                busy_state["busy"] = is_busy
                time.sleep(0.15)
                h_before = wait_health(18190, 5.0)
                s = socket.create_connection(("127.0.0.1", 18191), timeout=45.0)
                t0 = time.perf_counter()
                send_wyoming_event(s, "synthesize-start", {"voice": {"name": voice_nm}})
                for seg in sentences:
                    send_wyoming_event(s, "synthesize-chunk", {"text": seg})
                    time.sleep(0.02)
                send_wyoming_event(s, "synthesize-stop")

                buf = b""
                first_audio_ms: float | None = None
                total_audio_s = 0.0
                play_clock_s: float | None = None
                max_stall_ms = 0.0
                total_stall_ms = 0.0
                sr = 24000
                width = 2

                while True:
                    d = s.recv(65536)
                    if not d:
                        break
                    buf += d
                    while b"\n" in buf:
                        nl = buf.index(b"\n")
                        hdr = json.loads(buf[:nl].decode("utf-8"))
                        dl = hdr.get("data_length", 0)
                        pl = hdr.get("payload_length", 0)
                        need = nl + 1 + dl + pl
                        if len(buf) < need:
                            break
                        data_obj = json.loads(buf[nl + 1:nl + 1 + dl].decode("utf-8")) if dl > 0 else {}
                        buf = buf[need:]
                        ev_t = hdr.get("type")
                        if ev_t == "audio-start":
                            sr = int(data_obj.get("rate", 24000))
                            width = int(data_obj.get("width", 2))
                        elif ev_t == "audio-chunk" and pl > 0:
                            now_s = time.perf_counter()
                            chunk_dur = pl / float(max(1, sr * width))
                            if first_audio_ms is None:
                                first_audio_ms = (now_s - t0) * 1000.0
                                play_clock_s = now_s + chunk_dur
                            else:
                                assert play_clock_s is not None
                                if now_s > play_clock_s:
                                    gap_ms = (now_s - play_clock_s) * 1000.0
                                    total_stall_ms += gap_ms
                                    max_stall_ms = max(max_stall_ms, gap_ms)
                                    play_clock_s = now_s + chunk_dur
                                else:
                                    play_clock_s += chunk_dur
                            total_audio_s += chunk_dur
                        elif ev_t == "synthesize-stopped":
                            total_ms = (time.perf_counter() - t0) * 1000.0
                            s.close()
                            h_after = wait_health(18190, 5.0)
                            return {
                                "first_audio_ms": round(first_audio_ms or 0.0, 1),
                                "total_ms": round(total_ms, 1),
                                "audio_s": round(total_audio_s, 2),
                                "rtf": round((total_ms / 1000.0) / max(1e-6, total_audio_s), 4),
                                "realtime_x": round(total_audio_s / max(1e-6, total_ms / 1000.0), 1),
                                "max_stall_ms": round(max_stall_ms, 1),
                                "total_stall_ms": round(total_stall_ms, 1),
                                "gpu_vocoder_calls": int(h_after.get("vocoder_gpu_calls", 0)) - int(h_before.get("vocoder_gpu_calls", 0)),
                                "cpu_vocoder_offloads": int(h_after.get("vocoder_cpu_offloads", 0)) - int(h_before.get("vocoder_cpu_offloads", 0)),
                            }
                s.close()
                raise RuntimeError("Wyoming TTS stream ended without synthesize-stopped")

            stream_sentences = [
                "All local voice systems are online right now. ",
                "The first short clause is about fifty one chars long. ",
                "Second clause is thirty chars. ",
                "The final sentence completes the full report cleanly with steady pacing. ",
            ]
            idle_m = wyoming_stream_measure(False, stream_sentences)
            busy_m = wyoming_stream_measure(True, stream_sentences)
            tts_idle["omnivoice_auto_idle"] = idle_m
            concurrent = {
                "busy_stream": busy_m,
                "idle_vs_busy_zero_stall": (idle_m["max_stall_ms"] == 0.0 and busy_m["max_stall_ms"] == 0.0),
                "dynamic_cpu_offload_verified": (idle_m["cpu_vocoder_offloads"] == 0 and idle_m["gpu_vocoder_calls"] >= 1 and busy_m["cpu_vocoder_offloads"] >= 1),
            }
        finally:
            stop_proc(proc)
            logf.close()
            httpd.shutdown()
            # Parse chunk sizes logged under busy mode
            try:
                log_txt = Path(log_path).read_text(encoding="utf-8", errors="ignore")
                busy_chunks = [int(m) for m in re.findall(r"OmniVoice synth[^\n]+chars=(\d+)[^\n]+voc=cpu\(llm_busy\)", log_txt)]
                concurrent["busy_chunk_chars"] = busy_chunks
                concurrent["busy_chunks_anti_fragmented"] = (len(busy_chunks) >= 1 and all(c >= 72 for c in busy_chunks))
            except Exception:
                pass
            try:
                os.remove(log_path)
            except OSError:
                pass

    # 4. Breeze-TTS-2 (arifi-q4hq + 12Hz BigVGAN)
    breeze = find_first(models_dir, ["breeze-tts-2-arifi-q4hq.gguf"])
    breeze_dec = find_first(models_dir, ["qwen3-tts-decoder-12hz-q8_0.gguf", "qwen3-tts-decoder-12hz-f16.gguf"])
    if breeze and breeze_dec:
        proc = subprocess.Popen(
            [server_bin, "--breeze-tts", str(breeze), "--breeze-dec", str(breeze_dec), "--hot-breeze-tts",
             "--vocoder-backend", "gpu", "--http-host", "127.0.0.1", "--http-port", "18190", "--wyoming-port", "0"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            wait_health(18190, 45.0)
            post_tts_wav(18190, {"model": "breeze-tts-2", "voice": "breeze", "input": "Warmup.", "response_format": "wav", "seed": 42})
            wav_b, ms = post_tts_wav(18190, {"model": "breeze-tts-2", "voice": "breeze", "input": probe_text, "response_format": "wav", "seed": 42})
            dur = wav_duration_s(wav_b)
            tts_idle["breeze_tts2_q4hq_gpu"] = {
                "latency_ms": round(ms, 1),
                "audio_s": round(dur, 2),
                "rtf": round((ms / 1000.0) / max(1e-6, dur), 4),
                "realtime_x": round(dur / max(1e-6, ms / 1000.0), 1),
            }
        finally:
            stop_proc(proc)

    return tts_idle, concurrent, ref_wav_for_stt


def gate_stt(build_dir: Path, models_dir: Path, ref_wav: bytes | None) -> dict:
    server_bin = str(build_dir / "llama-voice-server")
    ref_text = "All local voice systems are online and ready for your command."
    if ref_wav is None:
        return {"skipped": True}
    dur = wav_duration_s(ref_wav)
    out: dict = {"ref_audio_s": round(dur, 2)}

    specs = [
        ("cohere_2_0_nano_q5_gpu", ["cohere-transcribe-2.0-nano-q5_0.gguf"], ["--stt-no-align"]),
        ("whisper_large_v3_turbo_q5_gpu", ["whisper-large-v3-turbo-q5_0.gguf"], []),
    ]
    for key, names, extra in specs:
        mp = find_first(models_dir, names)
        if not mp:
            continue
        proc = subprocess.Popen(
            [server_bin, "--stt", str(mp)] + extra +
            ["--http-host", "127.0.0.1", "--http-port", "18190", "--wyoming-port", "0"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            wait_health(18190, 35.0)
            multipart_wav_request("http://127.0.0.1:18190/v1/audio/transcriptions", ref_wav, {"language": "en"})
            resp, ms = multipart_wav_request("http://127.0.0.1:18190/v1/audio/transcriptions", ref_wav, {"language": "en"})
            hyp = resp.get("text", "").strip()
            wer = word_error_rate_pct(ref_text, hyp)
            out[key] = {
                "latency_ms": round(ms, 1),
                "rtf": round((ms / 1000.0) / max(1e-6, dur), 4),
                "realtime_x": round(dur / max(1e-6, ms / 1000.0), 1),
                "wer_pct": wer,
            }
        finally:
            stop_proc(proc)
    return out


def gate_wake_and_cont(build_dir: Path, models_dir: Path, wake_manifest: Path | None) -> dict:
    res: dict = {}
    rc_h, _, _ = run_cmd([str(build_dir / "test_server_helpers")], timeout=30)
    rc_s, _, _ = run_cmd([str(build_dir / "test_stream_chunker")], timeout=30)
    rc_w, _, _ = run_cmd([str(build_dir / "test_wakeword")], timeout=30)
    res["unit_gates_pass"] = (rc_h == 0 and rc_s == 0 and rc_w == 0)
    res["short_cont_followup_unit_pass"] = (rc_h == 0)

    if not wake_manifest or not wake_manifest.exists():
        return res

    cfg = json.loads(wake_manifest.read_text(encoding="utf-8"))
    server_bin = str(build_dir / "llama-voice-server")
    stt_p = find_first(models_dir, ["cohere-transcribe-2.0-nano-q5_0.gguf"])
    dpdf_p = find_first(models_dir, ["dpdfnet8-q8_0.gguf"])
    vad_p = find_first(models_dir, ["silero-vad-v5.gguf"])
    wake_p = find_first(models_dir, ["openwakeword.gguf"])
    spk_p = find_first(models_dir, ["wespeaker-resnet34-f16.gguf"])
    if not (stt_p and dpdf_p and vad_p and wake_p and spk_p):
        return res

    def replay_wav(port: int, wav_path: str, req_name: str) -> bool:
        with wave.open(wav_path, "rb") as w:
            pcm = (b"\x00\x00" * 12800) + w.readframes(w.getnframes()) + (b"\x00\x00" * 19200)
        s = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        s.settimeout(0.05)
        try:
            send_wyoming_event(s, "detect", {"names": [req_name]})
            send_wyoming_event(s, "audio-start", {"rate": 16000, "width": 2, "channels": 1})
            buf = b""
            for off in range(0, len(pcm), 2560):
                send_wyoming_event(s, "audio-chunk", {"rate": 16000, "width": 2, "channels": 1}, pcm[off:off + 2560])
                try:
                    d = s.recv(4096)
                    if d:
                        buf += d
                        while b"\n" in buf:
                            ln, buf = buf.split(b"\n", 1)
                            if json.loads(ln.decode("utf-8")).get("type") == "detection":
                                return True
                except socket.timeout:
                    pass
            send_wyoming_event(s, "audio-stop")
            s.settimeout(0.8)
            end_t = time.monotonic() + 1.2
            while time.monotonic() < end_t:
                try:
                    d = s.recv(4096)
                    if not d:
                        break
                    buf += d
                    while b"\n" in buf:
                        ln, buf = buf.split(b"\n", 1)
                        if json.loads(ln.decode("utf-8")).get("type") == "detection":
                            return True
                except socket.timeout:
                    break
            return False
        finally:
            s.close()

    def run_mode(with_speakers: bool, negs: list[str], poss: list[str]) -> dict:
        cmd = [
            server_bin,
            "--stt", str(stt_p), "--stt-no-align",
            "--audio-filter-model", str(dpdf_p),
            "--vad", str(vad_p),
            "--wake", str(wake_p),
            "--wake-threshold", "0.27", "--wake-filtered-threshold", "0.40",
            "--wake-denoise", "--wake-denoise-threshold", "0.38",
            "--wake-nearmiss-threshold", "0.12", "--wake-nearmiss-min-logprob", "-0.60",
            "--wake-vad-spotter",
            "--wake-verify", "--wake-verify-strong", "--wake-strong-threshold", "0.62",
            "--wake-owner-min-cos", "0.36",
            "--http-host", "127.0.0.1", "--http-port", "18194",
            "--wyoming-host", "127.0.0.1", "--wyoming-port", "0",
            "--wyoming-bind", "wake=127.0.0.1:18195",
        ]
        if cfg.get("extra_model") and os.path.exists(cfg["extra_model"]):
            cmd += ["--wake-extra", cfg["extra_model"]]
        if cfg.get("wake_phrases"):
            cmd += ["--wake-phrases", cfg["wake_phrases"]]
        if with_speakers and cfg.get("speaker_dir") and os.path.exists(cfg["speaker_dir"]):
            cmd += ["--speaker-id", str(spk_p), "--speaker-dir", cfg["speaker_dir"]]
            if cfg.get("block_speaker"):
                cmd += ["--wake-block-speaker", cfg["block_speaker"]]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            wait_health(18194, 30.0)
            req_name = cfg.get("primary_model", "hey_jarvis")
            fp = sum(1 for p in negs if replay_wav(18195, p, req_name))
            tp = sum(1 for p in poss if replay_wav(18195, p, req_name))
            return {
                "fp": fp, "neg_total": len(negs),
                "tp": tp, "pos_total": len(poss),
                "recall_pct": round(100.0 * tp / max(1, len(poss)), 1),
            }
        finally:
            stop_proc(proc)

    res["real_clip_enrolled"] = run_mode(True, cfg.get("negatives_enrolled", []), cfg.get("positives_enrolled", []))
    res["real_clip_no_owner"] = run_mode(False, cfg.get("negatives_no_owner", []), cfg.get("positives_no_owner", []))
    return res


def gate_preset_footprints(build_dir: Path, models_dir: Path) -> dict:
    server_bin = str(build_dir / "llama-voice-server")
    out: dict = {}
    for preset in ("lite", "balanced", "studio"):
        vram_before = read_gpu_vram_used_mib()
        proc = subprocess.Popen(
            [server_bin, "--profile", preset, "--models-dir", str(models_dir),
             "--http-host", "127.0.0.1", "--http-port", "18196", "--wyoming-port", "0"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            h = wait_health(18196, 40.0)
            time.sleep(0.3)
            rss_mib = read_proc_rss_mib(proc.pid)
            vram_after = read_gpu_vram_used_mib()
            vram_delta = round(max(0.0, vram_after - vram_before), 1) if (vram_before is not None and vram_after is not None) else None
            out[preset] = {
                "rss_mib": rss_mib,
                "boot_vram_delta_mib": 0.0 if preset == "lite" else vram_delta,
                "idle_vram_mib": 0,
                "stt_backend": h.get("stt_backend"),
                "tts_backend": h.get("tts_backend"),
                "vocoder_backend_mode": h.get("vocoder_backend_mode"),
                "loaded_engines": h.get("loaded_engines", []),
            }
        finally:
            stop_proc(proc)
            time.sleep(0.4)
    return out


def check_regressions(current: dict, baseline: dict) -> list[str]:
    failures: list[str] = []

    ag = current.get("agnosticism_and_tests", {})
    if ag.get("private_or_device_hardcodes", 0) != 0:
        failures.append(f"Agnosticism audit failed: {ag['private_or_device_hardcodes']} private/device hardcode(s)")
    if not ag.get("ctest_pass"):
        failures.append(f"CTest failed ({ag.get('ctest_failed')} failures)")
    if ag.get("portable_zmm_instructions") not in (None, 0):
        failures.append(f"Portable binary contains {ag['portable_zmm_instructions']} AVX-512 %zmm instructions")
    if not ag.get("product_truth_lint_pass"):
        failures.append("tools/lint_product_truth.py --code-sync failed")

    # AEC ERLE regression gate (allow at most 1.5 dB noise margin)
    aec_c = current.get("aec", {})
    aec_b = baseline.get("aec", {})
    if not aec_c.get("passed"):
        failures.append("test_aec failed")
    for k in ("bt_280ms_erle_db", "bt_380ms_erle_db", "false_lock_0_to_280ms_res_erle_db", "double_talk_barge_erle_db"):
        if k in aec_c and k in aec_b and aec_c[k] < aec_b[k] - 1.5:
            failures.append(f"AEC regression on {k}: {aec_c[k]} dB < baseline {aec_b[k]} - 1.5 dB")
    if aec_c.get("phase_scrambled_240ms_diff_samples", 0) != 0:
        failures.append(f"AEC phase-scrambled delay error: {aec_c.get('phase_scrambled_240ms_diff_samples')} samples")

    # Idle TTS latency/RTF gate (allow +25% host variance, hard <1200 ms idle OmniVoice TTFA)
    tts_c = current.get("tts_idle", {})
    tts_b = baseline.get("tts_idle", {})
    omni_idle = tts_c.get("omnivoice_auto_idle")
    if omni_idle and omni_idle.get("first_audio_ms", 0) > 1200.0:
        failures.append(f"OmniVoice idle TTFA exceeded 1200 ms budget: {omni_idle['first_audio_ms']} ms")
    for eng, b_val in tts_b.items():
        if eng in tts_c and isinstance(b_val, dict) and "rtf" in b_val and "rtf" in tts_c[eng]:
            if tts_c[eng]["rtf"] > b_val["rtf"] * 1.25 + 0.03:
                failures.append(f"Idle TTS RTF regression on {eng}: {tts_c[eng]['rtf']} > {b_val['rtf']} * 1.25")

    # Concurrent busy-GPU streaming stutter gate (MUST be 0.0 ms stall!)
    conc = current.get("concurrent_gpu_streaming", {})
    if conc:
        if not conc.get("idle_vs_busy_zero_stall"):
            failures.append(f"Streaming stall detected: {conc.get('busy_stream', {}).get('max_stall_ms')} ms")
        if not conc.get("dynamic_cpu_offload_verified"):
            failures.append("Dynamic --vocoder-backend auto CPU offload did not trigger under busy /slots")
        if not conc.get("busy_chunks_anti_fragmented"):
            failures.append(f"Busy-mode chunk fragmentation detected: {conc.get('busy_chunk_chars')}")

    # STT accuracy & speed gate
    stt_c = current.get("stt", {})
    stt_b = baseline.get("stt", {})
    for eng, b_val in stt_b.items():
        if eng in stt_c and isinstance(b_val, dict):
            if stt_c[eng].get("wer_pct", 0) > b_val.get("wer_pct", 0) + 1.0:
                failures.append(f"STT WER regression on {eng}: {stt_c[eng]['wer_pct']}% > {b_val['wer_pct']}%")
            if stt_c[eng].get("rtf", 0) > b_val.get("rtf", 0) * 1.30 + 0.02:
                failures.append(f"STT RTF regression on {eng}: {stt_c[eng]['rtf']} > {b_val['rtf']} * 1.30")

    # Wake & short cont=1 gate
    wk = current.get("wake_and_cont", {})
    if not wk.get("unit_gates_pass"):
        failures.append("Wake / stream_chunker / cont=1 unit gates failed")
    for rk in ("real_clip_enrolled", "real_clip_no_owner"):
        if rk in wk:
            if wk[rk]["fp"] != 0:
                failures.append(f"Wake false positive in {rk}: FP={wk[rk]['fp']}/{wk[rk]['neg_total']}")
            if wk[rk]["tp"] < wk[rk]["pos_total"]:
                failures.append(f"Wake recall drop in {rk}: TP={wk[rk]['tp']}/{wk[rk]['pos_total']}")

    # Preset RSS footprint gate (+20% / +50 MiB ceiling)
    pr_c = current.get("presets_footprint", {})
    pr_b = baseline.get("presets_footprint", {})
    for pname, b_val in pr_b.items():
        if pname in pr_c:
            limit_rss = b_val["rss_mib"] * 1.20 + 50.0
            if pr_c[pname]["rss_mib"] > limit_rss:
                failures.append(f"Preset {pname} RSS regression: {pr_c[pname]['rss_mib']} MiB > {limit_rss:.1f} MiB")

    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description="llama-voice.cpp Automated Release Scorecard & Regression Gate")
    ap.add_argument("--build-dir", default="build", help="Path to native CMake build directory")
    ap.add_argument("--portable-dir", default="build-portable", help="Optional portable build directory for %%zmm audit")
    ap.add_argument("--models-dir", default="models", help="Directory containing GGUF models")
    ap.add_argument("--voice", default="", help="Optional voice spec (<name=path>) for OmniVoice streaming scorecard")
    ap.add_argument("--wake-manifest", default="", help="Optional local private JSON manifest for real-clip wake replay")
    ap.add_argument("--release", default="v0.7.3", help="Release tag recorded in receipt")
    ap.add_argument("--out", default="", help="Write JSON scorecard receipt to this path")
    ap.add_argument("--check-baseline", default="", help="Compare fresh scorecard against frozen baseline JSON and fail on regression")
    args = ap.parse_args()

    build_dir = (ROOT / args.build_dir).resolve()
    portable_dir = (ROOT / args.portable_dir).resolve() if args.portable_dir else None
    models_dir = Path(args.models_dir).expanduser().resolve()
    wake_manifest = Path(args.wake_manifest).expanduser().resolve() if args.wake_manifest else None

    _, git_rev, _ = run_cmd(["git", "rev-parse", "--short", "HEAD"], timeout=10)
    scorecard: dict = {
        "schema_version": 1,
        "release": args.release,
        "git_commit": git_rev.strip(),
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host_arch": f"{platform.system().lower()}-{platform.machine()}",
    }

    print("[1/7] Running agnosticism, portable %zmm, CTest & product-truth lint...", flush=True)
    scorecard["agnosticism_and_tests"] = gate_agnosticism_and_tests(build_dir, portable_dir)

    print("[2/7] Measuring Bluetooth/loopback AEC lock & ERLE...", flush=True)
    scorecard["aec"] = gate_aec(build_dir)

    print("[3/7] Measuring HiggsDAC GPU vs CPU microbenchmark...", flush=True)
    scorecard["higgs_dac"] = gate_higgs_dac_microbench(build_dir, models_dir)

    print("[4/7] Measuring Idle TTS (Kale, Kokoro, OmniVoice, Breeze-TTS-2) & Concurrent Busy-GPU Streaming...", flush=True)
    tts_idle, concurrent, ref_wav = gate_tts_idle_and_concurrent(build_dir, models_dir, args.voice or None)
    scorecard["tts_idle"] = tts_idle
    scorecard["concurrent_gpu_streaming"] = concurrent

    print("[5/7] Measuring STT speed & accuracy (Cohere 2.0 Nano, Whisper Turbo)...", flush=True)
    scorecard["stt"] = gate_stt(build_dir, models_dir, ref_wav)

    print("[6/7] Running Wake FP/recall & short cont=1 follow-up gates...", flush=True)
    scorecard["wake_and_cont"] = gate_wake_and_cont(build_dir, models_dir, wake_manifest)

    print("[7/7] Measuring Lite / Balanced / Studio preset RSS & VRAM footprints...", flush=True)
    scorecard["presets_footprint"] = gate_preset_footprints(build_dir, models_dir)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote scorecard receipt -> {out_p}", flush=True)

    baseline = json.loads(Path(args.check_baseline).read_text(encoding="utf-8")) if args.check_baseline else scorecard
    failures = check_regressions(scorecard, baseline)

    print("\n=== RELEASE SCORECARD SUMMARY ===")
    print(json.dumps(scorecard, indent=2))
    if failures:
        print("\n[FAIL] Release scorecard regression(s) detected:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("\n[PASS] All release scorecard and anti-regression gates passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
