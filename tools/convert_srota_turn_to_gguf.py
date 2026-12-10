#!/usr/bin/env python3
"""Zero-PyTorch converter for Apache-2.0 Suraj527/srota-turn -> GGUF.

Converts the official Hugging Face Suraj527/srota-turn checkpoint
(causal Qwen3-ASR-0.6B audio encoder + 4-layer causal stereo fusion transformer
+ eot/int & VAP heads, ~200M params) into a single GGUF file using only Python
stdlib + NumPy.

Offline optimizations baked into the GGUF (exact mathematical equivalence):
  1. Fuses encoder per-layer q_proj | k_proj | v_proj into a single [D, 3*D]
     matrix + [3*D] bias (1 GEMM instead of 3 across all 18 layers, 0 extra VRAM).
  2. Embeds exact FP32 128-bin Slaney Whisper mel filterbank [201, 128] and
     per-chunk sinusoidal positional table [896, 13].
  3. Stores the three Conv2d stem kernels in ggml_conv_2d-native F16 layout
     [KW, KH, IC, OC].

Usage:
  python3 tools/convert_srota_turn_to_gguf.py /path/to/srota-turn \
      -o models/srota-turn-q5_0.gguf --dtype q5_0
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q8_0 = 8
ALIGNMENT = 32


def quantize_q8_0(arr: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32)
    assert x.shape[-1] % 32 == 0, f"Q8_0 requires innermost dim % 32 == 0, got {x.shape}"
    blocks = x.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype(np.float32)
    d16 = d.astype("<f2")
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)[:, None]
    qs = np.clip(np.rint(blocks * inv_d), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def quantize_q5_0(arr: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32)
    assert x.shape[-1] % 32 == 0, f"Q5_0 requires innermost dim % 32 == 0, got {x.shape}"
    blocks = x.reshape(-1, 32)
    idx = np.argmax(np.abs(blocks), axis=1)
    signed_max = blocks[np.arange(blocks.shape[0]), idx]
    d = (signed_max / -16.0).astype(np.float32)
    d16 = d.astype("<f2")
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)[:, None]
    xi = np.clip(np.trunc(blocks * inv_d + 16.5), 0, 31).astype(np.uint8)
    xi0 = xi[:, :16]
    xi1 = xi[:, 16:]
    qs = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4)
    bits = ((xi >> 4) & 1).astype(np.uint32)
    shifts = np.arange(32, dtype=np.uint32)[None, :]
    qh = np.bitwise_or.reduce(bits << shifts, axis=1).astype("<u4")
    out = np.empty((blocks.shape[0], 22), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:6] = qh.view(np.uint8).reshape(-1, 4)
    out[:, 6:] = qs
    return out.tobytes()


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_offset = 8 + hdr_len
        out: dict[str, np.ndarray] = {}
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            dtype_str = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            f.seek(data_offset + start)
            raw = f.read(end - start)
            if dtype_str == "F32":
                arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            elif dtype_str == "F16":
                arr = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
            elif dtype_str == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view(np.float32).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype_str} for {name}")
            out[name] = arr
        return out


def slaney_mel_filterbank(n_mels: int = 128, n_fft: int = 400, sr: int = 16000) -> np.ndarray:
    """Exact match to srota_turn.encoder.mel_filter_bank -> [n_mels, n_fft//2 + 1] F32."""
    min_log_hz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / math.log(6.4)
    inv_logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz: float) -> float:
        return min_log_mel + math.log(hz / min_log_hz) * logstep if hz >= min_log_hz else 3.0 * hz / 200.0

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        return np.where(m >= min_log_mel, min_log_hz * np.exp(inv_logstep * (m - min_log_mel)), 200.0 * m / 3.0)

    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
    mel_pts = np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2.0), n_mels + 2, dtype=np.float64)
    filt_freqs = mel_to_hz(mel_pts)
    diff = filt_freqs[1:] - filt_freqs[:-1]
    slopes = filt_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (filt_freqs[2 : n_mels + 2] - filt_freqs[:n_mels])
    return (fb * enorm[None, :]).T.astype(np.float32)


def sinusoid_positions(length: int, channels: int, max_timescale: float = 10000.0) -> np.ndarray:
    """Exact match to srota_turn.encoder.sinusoid_positions -> [length, channels] F32."""
    half = channels // 2
    log_inc = math.log(max_timescale) / (half - 1)
    inv = np.exp(-log_inc * np.arange(half, dtype=np.float32))
    scaled = np.arange(length, dtype=np.float32)[:, None] * inv[None, :]
    return np.concatenate([np.sin(scaled), np.cos(scaled)], axis=1).astype(np.float32)


class GGUFWriter:
    def __init__(self) -> None:
        self.kvs: list[tuple[str, int, bytes]] = []
        self.tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    @staticmethod
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def add_string(self, key: str, val: str) -> None:
        self.kvs.append((key, GGUF_TYPE_STRING, self._pack_str(val)))

    def add_u32(self, key: str, val: int) -> None:
        self.kvs.append((key, GGUF_TYPE_UINT32, struct.pack("<I", int(val))))

    def add_f32(self, key: str, val: float) -> None:
        self.kvs.append((key, GGUF_TYPE_FLOAT32, struct.pack("<f", float(val))))

    def add_tensor(self, name: str, arr: np.ndarray, ggml_type: int) -> None:
        # GGML ne[] is reversed relative to numpy C-order shape
        ne = tuple(reversed(arr.shape))
        if ggml_type == GGML_TYPE_F32:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif ggml_type == GGML_TYPE_F16:
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif ggml_type == GGML_TYPE_Q8_0:
            raw = quantize_q8_0(arr)
        elif ggml_type == GGML_TYPE_Q5_0:
            raw = quantize_q5_0(arr)
        else:
            raise ValueError(f"Unsupported ggml_type {ggml_type}")
        self.tensors.append((name, ne, ggml_type, raw))

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = bytearray()
        buf += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(self.tensors), len(self.kvs))
        for k, vtype, vbytes in self.kvs:
            buf += self._pack_str(k)
            buf += struct.pack("<I", vtype)
            buf += vbytes

        offset = 0
        for name, ne, gtype, raw in self.tensors:
            buf += self._pack_str(name)
            buf += struct.pack("<I", len(ne))
            for d in ne:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<IQ", gtype, offset)
            padded = (len(raw) + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
            offset += padded

        rem = len(buf) % ALIGNMENT
        if rem:
            buf += b"\x00" * (ALIGNMENT - rem)

        with open(path, "wb") as f:
            f.write(buf)
            for _, _, _, raw in self.tensors:
                f.write(raw)
                rem_t = len(raw) % ALIGNMENT
                if rem_t:
                    f.write(b"\x00" * (ALIGNMENT - rem_t))


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Suraj527/srota-turn to GGUF")
    ap.add_argument("src_dir", type=Path, help="Local directory with config.json and model.safetensors")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .gguf path")
    ap.add_argument("--dtype", choices=["f32", "f16", "q8_0", "q5_0"], default="q5_0",
                    help="Weight quantization for 2D linear layers (default: q5_0)")
    args = ap.parse_args()

    cfg = json.loads((args.src_dir / "config.json").read_text(encoding="utf-8"))
    ec = cfg["encoder_config"]
    fc = cfg["fusion"]
    sd = load_safetensors(args.src_dir / "model.safetensors")

    dtype_map = {
        "f32": GGML_TYPE_F32,
        "f16": GGML_TYPE_F16,
        "q8_0": GGML_TYPE_Q8_0,
        "q5_0": GGML_TYPE_Q5_0,
    }
    w_type = dtype_map[args.dtype]

    n_mels = int(ec["num_mel_bins"])
    enc_d = int(ec["d_model"])
    enc_layers = int(ec["encoder_layers"])
    enc_heads = int(ec["encoder_attention_heads"])
    enc_ffn = int(ec["encoder_ffn_dim"])
    ds_h = int(ec["downsample_hidden_size"])
    enc_out_d = int(ec["output_dim"])
    n_window = int(ec["n_window"])
    enc_left_ctx = int(cfg.get("encoder_left_context_frames", 104))

    fus_d = int(fc["d_model"])
    fus_layers = int(fc["n_layers"])
    fus_heads = int(fc["n_heads"])
    fus_ffn = fus_d * int(fc["ffn_mult"])
    fus_left_s = float(fc["left_context_s"])
    fps = float(cfg.get("fps", 12.5))
    sr = int(cfg.get("sample_rate", 16000))

    # Output frames per 100-mel chunk after 3x ceil-halving = 13
    frames_per_chunk = 2 * n_window
    for _ in range(3):
        frames_per_chunk = (frames_per_chunk - 1) // 2 + 1

    w = GGUFWriter()
    w.add_string("general.architecture", "srota-turn")
    w.add_string("general.name", "Srota-Turn (Qwen3-ASR-0.6B Causal Stereo Turn-Taking)")
    w.add_string("general.license", "apache-2.0")
    w.add_string("general.quantization_version", args.dtype)
    w.add_u32("srota_turn.sample_rate", sr)
    w.add_f32("srota_turn.fps", fps)
    w.add_u32("srota_turn.num_mel_bins", n_mels)
    w.add_u32("srota_turn.enc_d_model", enc_d)
    w.add_u32("srota_turn.enc_layers", enc_layers)
    w.add_u32("srota_turn.enc_heads", enc_heads)
    w.add_u32("srota_turn.enc_ffn_dim", enc_ffn)
    w.add_u32("srota_turn.enc_downsample_dim", ds_h)
    w.add_u32("srota_turn.enc_output_dim", enc_out_d)
    w.add_u32("srota_turn.enc_frames_per_chunk", frames_per_chunk)
    w.add_u32("srota_turn.enc_left_context_frames", enc_left_ctx)
    w.add_u32("srota_turn.fus_d_model", fus_d)
    w.add_u32("srota_turn.fus_layers", fus_layers)
    w.add_u32("srota_turn.fus_heads", fus_heads)
    w.add_u32("srota_turn.fus_ffn_dim", fus_ffn)
    w.add_f32("srota_turn.fus_left_context_s", fus_left_s)

    # Embedded front-end tables (F32)
    w.add_tensor("mel_filters", slaney_mel_filterbank(n_mels, 400, sr), GGML_TYPE_F32)
    w.add_tensor("enc.pos_emb", sinusoid_positions(frames_per_chunk, enc_d), GGML_TYPE_F32)

    # 3x Conv2d stem (stored F16 for ggml_conv_2d) + F32 biases
    for idx in (1, 2, 3):
        cw = sd[f"encoder.conv2d{idx}.weight"]
        cb = sd[f"encoder.conv2d{idx}.bias"]
        w.add_tensor(f"enc.conv2d{idx}.w", cw, GGML_TYPE_F16)
        w.add_tensor(f"enc.conv2d{idx}.b", cb, GGML_TYPE_F32)

    w.add_tensor("enc.conv_out.w", sd["encoder.conv_out.weight"], w_type)

    # 18 causal transformer layers with offline fused QKV (0 extra VRAM, 1 GEMM instead of 3!)
    for l in range(enc_layers):
        p = f"encoder.layers.{l}."
        w.add_tensor(f"enc.{l}.ln1.w", sd[p + "self_attn_layer_norm.weight"], GGML_TYPE_F32)
        w.add_tensor(f"enc.{l}.ln1.b", sd[p + "self_attn_layer_norm.bias"], GGML_TYPE_F32)
        qkv_w = np.concatenate([
            sd[p + "self_attn.q_proj.weight"],
            sd[p + "self_attn.k_proj.weight"],
            sd[p + "self_attn.v_proj.weight"],
        ], axis=0)
        qkv_b = np.concatenate([
            sd[p + "self_attn.q_proj.bias"],
            sd[p + "self_attn.k_proj.bias"],
            sd[p + "self_attn.v_proj.bias"],
        ], axis=0)
        w.add_tensor(f"enc.{l}.qkv.w", qkv_w, w_type)
        w.add_tensor(f"enc.{l}.qkv.b", qkv_b, GGML_TYPE_F32)
        w.add_tensor(f"enc.{l}.out.w", sd[p + "self_attn.out_proj.weight"], w_type)
        w.add_tensor(f"enc.{l}.out.b", sd[p + "self_attn.out_proj.bias"], GGML_TYPE_F32)
        w.add_tensor(f"enc.{l}.ln2.w", sd[p + "final_layer_norm.weight"], GGML_TYPE_F32)
        w.add_tensor(f"enc.{l}.ln2.b", sd[p + "final_layer_norm.bias"], GGML_TYPE_F32)
        w.add_tensor(f"enc.{l}.fc1.w", sd[p + "fc1.weight"], w_type)
        w.add_tensor(f"enc.{l}.fc1.b", sd[p + "fc1.bias"], GGML_TYPE_F32)
        w.add_tensor(f"enc.{l}.fc2.w", sd[p + "fc2.weight"], w_type)
        w.add_tensor(f"enc.{l}.fc2.b", sd[p + "fc2.bias"], GGML_TYPE_F32)

    w.add_tensor("enc.ln_post.w", sd["encoder.ln_post.weight"], GGML_TYPE_F32)
    w.add_tensor("enc.ln_post.b", sd["encoder.ln_post.bias"], GGML_TYPE_F32)
    w.add_tensor("enc.proj1.w", sd["encoder.proj1.weight"], w_type)
    w.add_tensor("enc.proj1.b", sd["encoder.proj1.bias"], GGML_TYPE_F32)
    w.add_tensor("enc.proj2.w", sd["encoder.proj2.weight"], w_type)
    w.add_tensor("enc.proj2.b", sd["encoder.proj2.bias"], GGML_TYPE_F32)

    # Stereo fusion front-end + agent-VA hint embeddings
    w.add_tensor("fus.in_proj.w", sd["in_proj.0.weight"], w_type)
    w.add_tensor("fus.in_proj.b", sd["in_proj.0.bias"], GGML_TYPE_F32)
    w.add_tensor("fus.in_norm.w", sd["in_proj.1.weight"], GGML_TYPE_F32)
    w.add_tensor("fus.in_norm.b", sd["in_proj.1.bias"], GGML_TYPE_F32)
    w.add_tensor("fus.channel_emb", sd["channel_emb"], GGML_TYPE_F32)
    w.add_tensor("fus.hint_proj.w", sd["hint_proj.weight"], GGML_TYPE_F32)
    w.add_tensor("fus.hint_proj.b", sd["hint_proj.bias"], GGML_TYPE_F32)
    w.add_tensor("fus.hint_token", sd["hint_token"], GGML_TYPE_F32)

    # 4 causal stereo interleaved fusion transformer layers
    for l in range(fus_layers):
        p = f"blocks.{l}."
        w.add_tensor(f"fus.{l}.ln1.w", sd[p + "norm1.weight"], GGML_TYPE_F32)
        w.add_tensor(f"fus.{l}.ln1.b", sd[p + "norm1.bias"], GGML_TYPE_F32)
        w.add_tensor(f"fus.{l}.qkv.w", sd[p + "qkv.weight"], w_type)
        w.add_tensor(f"fus.{l}.qkv.b", sd[p + "qkv.bias"], GGML_TYPE_F32)
        w.add_tensor(f"fus.{l}.proj.w", sd[p + "proj.weight"], w_type)
        w.add_tensor(f"fus.{l}.proj.b", sd[p + "proj.bias"], GGML_TYPE_F32)
        w.add_tensor(f"fus.{l}.ln2.w", sd[p + "norm2.weight"], GGML_TYPE_F32)
        w.add_tensor(f"fus.{l}.ln2.b", sd[p + "norm2.bias"], GGML_TYPE_F32)
        w.add_tensor(f"fus.{l}.fc1.w", sd[p + "ffn.0.weight"], w_type)
        w.add_tensor(f"fus.{l}.fc1.b", sd[p + "ffn.0.bias"], GGML_TYPE_F32)
        w.add_tensor(f"fus.{l}.fc2.w", sd[p + "ffn.2.weight"], w_type)
        w.add_tensor(f"fus.{l}.fc2.b", sd[p + "ffn.2.bias"], GGML_TYPE_F32)

    w.add_tensor("fus.norm.w", sd["norm.weight"], GGML_TYPE_F32)
    w.add_tensor("fus.norm.b", sd["norm.bias"], GGML_TYPE_F32)
    w.add_tensor("fus.speaker_head.w", sd["speaker_head.weight"], GGML_TYPE_F32)
    w.add_tensor("fus.speaker_head.b", sd["speaker_head.bias"], GGML_TYPE_F32)
    w.add_tensor("fus.vap_head.w", sd["vap_head.weight"], GGML_TYPE_F16)
    w.add_tensor("fus.vap_head.b", sd["vap_head.bias"], GGML_TYPE_F32)

    w.write(args.output)
    sz_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Wrote {args.output} ({sz_mb:.2f} MiB, {len(w.tensors)} tensors, dtype={args.dtype})")


if __name__ == "__main__":
    main()
