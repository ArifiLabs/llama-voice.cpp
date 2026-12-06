#!/usr/bin/env python3
"""Zero-dependency RFC 6455 E2E test for llama-voice-server OpenAI Realtime WebSocket (/v1/realtime).

Verifies full-duplex Realtime speech synthesis (streaming response.audio.delta) and speech recognition
(input_audio_buffer.append -> input_audio_buffer.commit -> input_audio_transcription.completed)
round-tripping both Kale-Nano (CPU) and Reverb-TTS (Vulkan) through Moonshine STT over a single WebSocket.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.request


class RawWebSocket:
    def __init__(self, host: str, port: int, path: str = "/v1/realtime"):
        self.sock = socket.create_connection((host, port), timeout=30.0)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        self.sock.sendall(req)
        raw = b""
        while b"\r\n\r\n" not in raw:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("EOF during WS handshake")
            raw += chunk
        hdr, self.buf = raw.split(b"\r\n\r\n", 1)
        hdr_s = hdr.decode("utf-8")
        assert "101 Switching Protocols" in hdr_s, f"Handshake failed: {hdr_s}"
        assert expected_accept in hdr_s, f"Bad Sec-WebSocket-Accept in: {hdr_s}"

    def _recv_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self.buf)))
            if not chunk:
                raise RuntimeError("Unexpected EOF on WS")
            self.buf += chunk
        out = self.buf[:n]
        self.buf = self.buf[n:]
        return out

    def send_frame(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        hdr = bytearray([0x80 | (opcode & 0x0F)])
        ln = len(payload)
        if ln < 126:
            hdr.append(0x80 | ln)
        elif ln <= 0xFFFF:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack(">H", ln))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack(">Q", ln))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(hdr) + masked)

    def send_json(self, obj: dict) -> None:
        self.send_frame(0x1, json.dumps(obj).encode("utf-8"))

    def recv_frame(self) -> tuple[int, bytes]:
        h2 = self._recv_exact(2)
        op = h2[0] & 0x0F
        masked = (h2[1] & 0x80) != 0
        ln = h2[1] & 0x7F
        if ln == 126:
            ln = struct.unpack(">H", self._recv_exact(2))[0]
        elif ln == 127:
            ln = struct.unpack(">Q", self._recv_exact(8))[0]
        mask = self._recv_exact(4) if masked else b""
        data = self._recv_exact(ln)
        if masked:
            data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        return op, data

    def recv_json(self) -> dict:
        op, data = self.recv_frame()
        assert op == 0x1, f"Expected text frame, got op={op}"
        return json.loads(data.decode("utf-8"))

    def close(self) -> None:
        try:
            self.send_frame(0x8, b"")
        except OSError:
            pass
        self.sock.close()


def norm_words(s: str) -> str:
    return " ".join("".join(c.lower() if c.isalnum() or c.isspace() else " " for c in s).split())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="./build/llama-voice-server")
    ap.add_argument("--port", type=int, default=18219)
    ap.add_argument("--kale", default="models/kale-nano.gguf")
    ap.add_argument("--stt", required=True)
    ap.add_argument("--reverb", default="")
    ap.add_argument("--dac", default="")
    ap.add_argument("--voice", default="")
    args = ap.parse_args()

    cmd = [
        args.server,
        "--http-host", "127.0.0.1",
        "--http-port", str(args.port),
        "--wyoming-port", "0",
        "--kale", args.kale,
        "--stt", args.stt,
    ]
    if args.reverb and args.dac and args.voice:
        cmd.extend(["--reverb", args.reverb, "--dac", args.dac, "--voice", args.voice, "--steps", "10"])

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(150):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=0.5) as r:
                    if r.status == 200:
                        health = json.loads(r.read().decode())
                        assert health.get("realtime_ws") is True
                        break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("Server did not become healthy in time")

        ws = RawWebSocket("127.0.0.1", args.port, "/v1/realtime?model=kale-nano")
        ev0 = ws.recv_json()
        assert ev0["type"] == "session.created", ev0
        print(f"  [PASS] session.created id={ev0['session']['id']} caps={ev0['session']['capabilities']}")

        # Ping/Pong check
        ws.send_frame(0x9, b"hb")
        op, pdata = ws.recv_frame()
        assert op == 0xA and pdata == b"hb", (op, pdata)
        print("  [PASS] RFC 6455 Ping -> Pong")

        def roundtrip(voice: str, model: str, phrase: str) -> None:
            ws.send_json({"type": "session.update", "voice": voice, "model": model, "input_sample_rate": 24000})
            ev = ws.recv_json()
            assert ev["type"] == "session.updated", ev

            t0 = time.perf_counter()
            ws.send_json({"type": "response.create", "text": phrase})
            pcm_chunks = bytearray()
            n_deltas = 0
            ttfa_ms = 0.0
            while True:
                ev = ws.recv_json()
                et = ev["type"]
                if et == "response.audio.delta":
                    if n_deltas == 0:
                        ttfa_ms = (time.perf_counter() - t0) * 1000.0
                    pcm_chunks.extend(base64.b64decode(ev["delta"]))
                    n_deltas += 1
                elif et == "response.done":
                    assert ev["response"]["status"] == "completed", ev
                    tts_ms = (time.perf_counter() - t0) * 1000.0
                    break
                elif et == "error":
                    raise RuntimeError(f"WS error: {ev}")
            assert len(pcm_chunks) > 4800 and n_deltas >= 2, (len(pcm_chunks), n_deltas)

            # Stream the exact synthesized PCM16 back in 100ms frames -> commit -> STT transcription!
            for off in range(0, len(pcm_chunks), 4800):
                ws.send_json({
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm_chunks[off:off + 4800]).decode("ascii"),
                })
            t1 = time.perf_counter()
            ws.send_json({"type": "input_audio_buffer.commit"})
            ev_c = ws.recv_json()
            assert ev_c["type"] == "input_audio_buffer.committed", ev_c
            ev_t = ws.recv_json()
            assert ev_t["type"] == "conversation.item.input_audio_transcription.completed", ev_t
            stt_ms = (time.perf_counter() - t1) * 1000.0
            heard = ev_t["transcript"]
            print(
                f"  [PASS] /v1/realtime {model:10s} ({voice:6s}): {n_deltas} audio deltas ({len(pcm_chunks)//2/24000:.2f}s) "
                f"TTFA={ttfa_ms:.1f}ms TTS={tts_ms:.1f}ms | STT={stt_ms:.1f}ms -> {heard!r}"
            )
            assert norm_words(heard) == norm_words(phrase), f"Mismatch: {heard!r} vs {phrase!r}"

        roundtrip("kenzie", "kale-nano", "Good morning. The local real-time voice server is online.")
        if args.reverb and args.dac and args.voice:
            vname = args.voice.split("=", 1)[0]
            roundtrip(vname, "reverb-tts", "All systems are operational with zero Python overhead.")

        ws.close()
        print("test_realtime_ws: ALL PASSED")
        return 0
    finally:
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=5)
        if proc.returncode not in (0, -15, None):
            print(out, file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
