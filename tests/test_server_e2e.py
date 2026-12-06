#!/usr/bin/env python3
"""End-to-end integration test for unified multi-model llama-voice-server.

Spins up ONE llama-voice-server instance on isolated test ports (:18208 HTTP + :18207 Wyoming)
hosting ALL FOUR native C++20 engines simultaneously (zero disturbance to live SER7 services):
  - Reverb-TTS + HiggsDAC (Vulkan0)
  - Kale-TTS Nano (CPU fast-path, 10 built-in voices)
  - Moonshine Streaming Medium STT (Vulkan0, shared backend)
  - LFM3-Omni Audio Encoder (Vulkan0, selective 117 MiB load, shared backend)
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.info import Describe, Info
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
    SynthesizeVoice,
)
from wyoming.wake import Detect, NotDetected

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("LLAMA_VOICE_DATA_DIR", str(ROOT / "models")))
SERVER_BIN = ROOT / "build" / "llama-voice-server"
REVERB_GGUF = ROOT / "models" / "reverb-tts-q8_0.gguf"
DAC_GGUF = ROOT / "models" / "higgs-dac-decoder-f16.gguf"
KALE_GGUF = ROOT / "models" / "kale-nano.gguf"
WAKE_GGUF = ROOT / "models" / "openwakeword.gguf"
STT_GGUF = Path(os.environ.get("LLAMA_VOICE_STT_MODEL", str(DATA_DIR / "stt" / "moonshine" / "model.gguf")))
OMNI_GGUF = Path(os.environ.get("LLAMA_VOICE_OMNI_MODEL", str(DATA_DIR / "llm" / "lfm3" / "mmproj-LFM3-Omni-2B-Q8_0.gguf")))
VOICE_JSON = Path(os.environ.get("LLAMA_VOICE_TEST_VOICE", str(DATA_DIR / "reverb-tts" / "models" / "reverb-tts" / "voices" / "en_male_narrator_1.json")))

HTTP_PORT = 18208
WYOMING_PORT = 18207


def wait_health(timeout_s: float = 40.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{HTTP_PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception:
            time.sleep(0.2)
    raise RuntimeError("llama-voice-server did not become healthy in time")


def check_pcm16_rms(pcm_bytes: bytes, label: str) -> tuple[float, float]:
    assert len(pcm_bytes) > 9600, f"{label}: audio too short ({len(pcm_bytes)} bytes)"
    arr = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(arr * arr)))
    dur = len(arr) / 24000.0
    assert rms >= 0.03, f"{label}: audio appears silent (rms={rms:.5f})"
    return dur, rms


def http_transcribe(wav_bytes: bytes) -> tuple[str, float, float]:
    boundary = "----LlamaVoiceTestBoundary"
    mp_body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="model"\r\n\r\nmoonshine-stt\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode("utf-8") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{HTTP_PORT}/v1/audio/transcriptions",
        data=mp_body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
        hdr_ms = float(r.headers.get("X-Transcribe-Ms", "0"))
    return data["text"], (time.perf_counter() - t0) * 1000.0, hdr_ms


def test_http(has_wake: bool) -> dict:
    # 1. /v1/models verifies all active unified models
    with urllib.request.urlopen(f"http://127.0.0.1:{HTTP_PORT}/v1/models", timeout=5) as r:
        models = json.loads(r.read().decode("utf-8"))
        ids = {m["id"] for m in models["data"]}
        expected_ids = {"reverb-tts", "kale-nano", "moonshine-stt", "lfm3-omni-audio"}
        if has_wake:
            expected_ids.add("openwakeword")
        assert ids == expected_ids, f"Unexpected models: {ids}"

    # 2. POST /v1/audio/speech (Reverb-TTS WAV)
    payload = json.dumps(
        {
            "model": "reverb-tts",
            "input": "All systems are online and operating within normal parameters.",
            "voice": "narrator_fast",
            "response_format": "wav",
            "speed": 1.04,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{HTTP_PORT}/v1/audio/speech",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as r:
        wav_reverb = r.read()
        reverb_synth_ms = float(r.headers.get("X-Synthesis-Ms", "0"))
        assert r.headers.get("X-Engine") == "reverb-tts"
    reverb_wall_ms = (time.perf_counter() - t0) * 1000.0
    assert wav_reverb[:4] == b"RIFF" and wav_reverb[8:12] == b"WAVE"
    assert struct.unpack("<I", wav_reverb[24:28])[0] == 24000
    reverb_dur, reverb_rms = check_pcm16_rms(wav_reverb[44:], "HTTP Reverb WAV")

    # 3. POST /v1/audio/speech (Kale-TTS Nano CPU fast-path via voice routing: "jack")
    payload_kale = json.dumps(
        {
            "input": "All systems are online and operating within normal parameters.",
            "voice": "jack",
            "response_format": "wav",
        }
    ).encode("utf-8")
    req_kale = urllib.request.Request(
        f"http://127.0.0.1:{HTTP_PORT}/v1/audio/speech",
        data=payload_kale,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t1 = time.perf_counter()
    with urllib.request.urlopen(req_kale, timeout=30) as r:
        wav_kale = r.read()
        kale_synth_ms = float(r.headers.get("X-Synthesis-Ms", "0"))
        assert r.headers.get("X-Engine") == "kale-nano"
    kale_wall_ms = (time.perf_counter() - t1) * 1000.0
    kale_dur, kale_rms = check_pcm16_rms(wav_kale[44:], "HTTP Kale WAV")

    # 4. POST /v1/audio/transcriptions round-trip on BOTH Reverb & Kale WAVs -> 0.00% WER!
    expected = "all systems are online and operating within normal parameters"
    stt_reverb_txt, stt_reverb_wall, stt_reverb_hdr = http_transcribe(wav_reverb)
    assert stt_reverb_txt.strip().lower().rstrip(".") == expected, f"Reverb HTTP STT mismatch: {stt_reverb_txt!r}"
    stt_kale_txt, stt_kale_wall, stt_kale_hdr = http_transcribe(wav_kale)
    assert stt_kale_txt.strip().lower().rstrip(".") == expected, f"Kale HTTP STT mismatch: {stt_kale_txt!r}"

    # 5. POST /v1/audio/embeddings (LFM3-Omni JSON + binary float32)
    req_emb_js = urllib.request.Request(
        f"http://127.0.0.1:{HTTP_PORT}/v1/audio/embeddings",
        data=wav_reverb,
        headers={"Content-Type": "audio/wav"},
        method="POST",
    )
    with urllib.request.urlopen(req_emb_js, timeout=30) as r:
        emb_meta = json.loads(r.read().decode("utf-8"))
    assert emb_meta["model"] == "lfm3-omni-audio" and emb_meta["proj_dim"] == 2048 and emb_meta["n_tokens"] > 10

    req_emb_bin = urllib.request.Request(
        f"http://127.0.0.1:{HTTP_PORT}/v1/audio/embeddings?format=f32",
        data=wav_reverb,
        headers={"Content-Type": "audio/wav"},
        method="POST",
    )
    with urllib.request.urlopen(req_emb_bin, timeout=30) as r:
        emb_raw = r.read()
        n_tok_hdr = int(r.headers.get("X-Tokens", "0"))
    assert len(emb_raw) == n_tok_hdr * 2048 * 4, f"Unexpected binary embedding size: {len(emb_raw)}"
    emb_arr = np.frombuffer(emb_raw, dtype=np.float32)
    assert np.all(np.isfinite(emb_arr)) and float(np.sqrt(np.mean(emb_arr * emb_arr))) > 1e-3

    return {
        "reverb_wav_ms": round(reverb_wall_ms, 1),
        "reverb_synth_ms": round(reverb_synth_ms, 1),
        "reverb_audio_s": round(reverb_dur, 2),
        "reverb_rms": round(reverb_rms, 4),
        "kale_wav_ms": round(kale_wall_ms, 1),
        "kale_synth_ms": round(kale_synth_ms, 1),
        "kale_audio_s": round(kale_dur, 2),
        "kale_rms": round(kale_rms, 4),
        "stt_reverb_ms": round(stt_reverb_hdr, 1),
        "stt_kale_ms": round(stt_kale_hdr, 1),
        "stt_text": stt_reverb_txt,
        "omni_tokens": emb_meta["n_tokens"],
        "omni_proj_dim": emb_meta["proj_dim"],
        "omni_encode_ms": round(emb_meta["encode_ms"], 1),
        "omni_total_ms": round(emb_meta["total_ms"], 1),
    }


async def test_wyoming(has_wake: bool) -> dict:
    # 1. Describe -> Info (verifies Reverb + Kale voices, Moonshine ASR, and optional openWakeWord)
    async with AsyncTcpClient("127.0.0.1", WYOMING_PORT) as client:
        await client.write_event(Describe().event())
        ev = await client.read_event()
        assert ev is not None and Info.is_type(ev.type), f"Expected Info, got {ev}"
        info = Info.from_event(ev)
        vnames = [v.name for v in info.tts[0].voices]
        assert "narrator_fast" in vnames and "jack" in vnames and "kenzie" in vnames, f"Missing voices: {vnames}"
        assert len(info.asr) == 1 and len(info.asr[0].models) >= 1
        assert info.tts[0].supports_synthesize_streaming is True
        wake_models = []
        if has_wake:
            assert len(info.wake) == 1 and len(info.wake[0].models) >= 1
            wake_models = [m.name for m in info.wake[0].models]

    async def wyoming_tts_oneshot(voice: str, text: str) -> tuple[bytes, float, float]:
        async with AsyncTcpClient("127.0.0.1", WYOMING_PORT) as client:
            t0 = time.perf_counter()
            ttfa = None
            await client.write_event(Synthesize(text=text, voice=SynthesizeVoice(name=voice)).event())
            pcm = bytearray()
            while True:
                ev = await client.read_event()
                assert ev is not None
                if AudioChunk.is_type(ev.type):
                    if ttfa is None:
                        ttfa = (time.perf_counter() - t0) * 1000.0
                    pcm.extend(AudioChunk.from_event(ev).audio)
                elif AudioStop.is_type(ev.type):
                    break
            return bytes(pcm), ttfa or 0.0, (time.perf_counter() - t0) * 1000.0

    # 2. Reverb one-shot & Kale one-shot over the SAME Wyoming socket!
    phrase = "All systems are online and operating within normal parameters."
    pcm_reverb, rev_ttfa, rev_tot = await wyoming_tts_oneshot("narrator_fast", phrase)
    dur_rev, rms_rev = check_pcm16_rms(pcm_reverb, "Wyoming Reverb")

    pcm_kale, kale_ttfa, kale_tot = await wyoming_tts_oneshot("jack", phrase)
    dur_kale, rms_kale = check_pcm16_rms(pcm_kale, "Wyoming Kale")

    # 3. Streaming SynthesizeStart / SynthesizeChunk / compat Synthesize / SynthesizeStop
    async with AsyncTcpClient("127.0.0.1", WYOMING_PORT) as client:
        t0 = time.perf_counter()
        ttfa_stream_ms = None
        await client.write_event(SynthesizeStart(voice=SynthesizeVoice(name="narrator_fast")).event())
        await client.write_event(SynthesizeChunk(text="Local voice synthesis runs natively on Vulkan. ").event())
        await client.write_event(SynthesizeChunk(text="No Python or ffmpeg required.").event())
        # Backwards-compat Synthesize sent by Home Assistant must be ignored during streaming!
        await client.write_event(
            Synthesize(
                text="Local voice synthesis runs natively on Vulkan. No Python or ffmpeg required.",
                voice=SynthesizeVoice(name="narrator_fast"),
            ).event()
        )
        await client.write_event(SynthesizeStop().event())
        pcm2 = bytearray()
        audio_starts = 0
        audio_stops = 0
        got_stopped = False
        while True:
            ev = await client.read_event()
            assert ev is not None
            if AudioStart.is_type(ev.type):
                audio_starts += 1
            elif AudioChunk.is_type(ev.type):
                if ttfa_stream_ms is None:
                    ttfa_stream_ms = (time.perf_counter() - t0) * 1000.0
                pcm2.extend(AudioChunk.from_event(ev).audio)
            elif AudioStop.is_type(ev.type):
                audio_stops += 1
            elif SynthesizeStopped.is_type(ev.type):
                got_stopped = True
                break
        stream_ms = (time.perf_counter() - t0) * 1000.0
        assert got_stopped and audio_starts == 1 and audio_stops == 1, (
            f"Expected single streaming utterance (starts={audio_starts}, stops={audio_stops})"
        )
        dur2, rms2 = check_pcm16_rms(bytes(pcm2), "Wyoming Streaming")

    # 4. Wyoming ASR round-trip on Kale's 24 kHz PCM bytes
    async with AsyncTcpClient("127.0.0.1", WYOMING_PORT) as client:
        t0 = time.perf_counter()
        await client.write_event(Transcribe(language="en").event())
        await client.write_event(AudioStart(rate=24000, width=2, channels=1).event())
        for off in range(0, len(pcm_kale), 4096):
            await client.write_event(AudioChunk(audio=pcm_kale[off : off + 4096], rate=24000, width=2, channels=1).event())
        await client.write_event(AudioStop().event())
        ev = await client.read_event()
        asr_ms = (time.perf_counter() - t0) * 1000.0
        assert ev is not None and Transcript.is_type(ev.type)
        tr = Transcript.from_event(ev).text
        assert tr.strip().lower().rstrip(".") == "all systems are online and operating within normal parameters", (
            f"Wyoming ASR transcript mismatch: {tr!r}"
        )

    # 5. Optional Wyoming Wake-Word silence verification (Detect -> AudioStart -> AudioChunk -> NotDetected)
    wake_checked = False
    if has_wake and wake_models:
        async with AsyncTcpClient("127.0.0.1", WYOMING_PORT) as client:
            await client.write_event(Detect(names=[wake_models[0]]).event())
            await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
            sil = b"\x00" * (16000 * 2)
            for off in range(0, len(sil), 2560):
                await client.write_event(AudioChunk(audio=sil[off : off + 2560], rate=16000, width=2, channels=1).event())
            await client.write_event(AudioStop().event())
            ev = await client.read_event()
            assert ev is not None and NotDetected.is_type(ev.type), f"Expected NotDetected on silence, got {ev}"
            wake_checked = True

    return {
        "wyoming_voice_count": len(vnames),
        "wyoming_reverb_ms": round(rev_tot, 1),
        "wyoming_reverb_audio_s": round(dur_rev, 2),
        "wyoming_kale_ms": round(kale_tot, 1),
        "wyoming_kale_audio_s": round(dur_kale, 2),
        "wyoming_stream_ms": round(stream_ms, 1),
        "wyoming_stream_audio_s": round(dur2, 2),
        "wyoming_asr_ms": round(asr_ms, 1),
        "wyoming_asr_text": tr,
        "wyoming_wake_checked": wake_checked,
    }


def main() -> int:
    has_wake = WAKE_GGUF.exists()
    cmd = [
        str(SERVER_BIN),
        "--reverb",
        str(REVERB_GGUF),
        "--dac",
        str(DAC_GGUF),
        "--kale",
        str(KALE_GGUF),
        "--stt",
        str(STT_GGUF),
        "--omni",
        str(OMNI_GGUF),
        "--voice",
        f"narrator={VOICE_JSON}",
        "--http-port",
        str(HTTP_PORT),
        "--wyoming-port",
        str(WYOMING_PORT),
    ]
    if has_wake:
        cmd.extend(["--wake", str(WAKE_GGUF)])
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        health = wait_health(40.0)
        http_res = test_http(has_wake)
        wyo_res = asyncio.run(test_wyoming(has_wake))
        health_after = wait_health(5.0)
        print(
            json.dumps(
                {
                    "health_ready": {
                        "backend": health["backend"],
                        "reverb": health["reverb_enabled"],
                        "kale": health["kale_enabled"],
                        "stt": health["stt_enabled"],
                        "omni": health["omni_enabled"],
                        "wake": health.get("wake_enabled", False),
                        "voices_count": len(health["voices"]),
                        "peak_rss_mb": round(health["peak_rss_mb"], 1),
                    },
                    "http": http_res,
                    "wyoming": wyo_res,
                    "peak_rss_after_mb": round(health_after["peak_rss_mb"], 1),
                },
                indent=2,
            )
        )
        n_eng = 5 if has_wake else 4
        print(f"PASS: test_server_e2e (Unified {n_eng}-engine OpenAI HTTP + Wyoming TCP verified)")
        return 0
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            _, err = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, err = proc.communicate()
        if err:
            print("--- server stderr ---\n" + err, file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
