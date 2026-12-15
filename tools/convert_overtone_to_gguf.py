#!/usr/bin/env python3
"""Zero-PyTorch converter for Apache-2.0 mrfakename/overtone -> GGUF.

Reads overtone-base.safetensors / overtone-small.safetensors + JSON config directly
using Python struct + numpy (no PyTorch dependency).

Layout conventions (zero-copy byte-identical to PyTorch row-major):
  - 4D Conv2D weights: PyTorch [OC, IC, KH, KW] -> GGML ne=[KW, KH, IC, OC] (F16 or F32;
    kept F16 in q8_0 mode so ggml-vulkan's CoopMat1 conv_halo.comp direct fast-path fires).
  - 2D Linear weights: PyTorch [out, in] -> GGML ne=[in, out] (F16, Q8_0, or F32).
  - freq_pos: PyTorch [1, K, 1, D] -> squeezed [K, D] -> GGML ne=[D, K] (F32).
  - 1D biases and norm weights -> F32.

Usage:
  python3 tools/convert_overtone_to_gguf.py \
      models/overtone-base.safetensors \
      -o models/overtone-base-q8_0.gguf --dtype q8_0
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
ALIGNMENT = 32


def quantize_q8_0(arr: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32)
    assert x.shape[-1] % 32 == 0, f"Q8_0 requires innermost dim % 32 == 0, got {x.shape}"
    blocks = x.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype(np.float32)
    d16 = d.astype("<f2")
    d_safe = np.where(d > 1e-12, d, 1.0)
    inv_d = np.where(d > 1e-12, 1.0 / d_safe, 0.0)[:, None]
    qs = np.clip(np.rint(blocks * inv_d), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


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
        ne = tuple(reversed(arr.shape))
        if ggml_type == GGML_TYPE_F32:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif ggml_type == GGML_TYPE_F16:
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif ggml_type == GGML_TYPE_Q8_0:
            raw = quantize_q8_0(arr)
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
            offset += (len(raw) + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        rem = len(buf) % ALIGNMENT
        if rem:
            buf += b"\x00" * (ALIGNMENT - rem)
        with open(path, "wb") as f:
            f.write(buf)
            for _, _, _, raw in self.tensors:
                f.write(raw)
                pad = (ALIGNMENT - (len(raw) % ALIGNMENT)) % ALIGNMENT
                if pad:
                    f.write(b"\x00" * pad)


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    dtype_map = {
        "F32": np.float32,
        "F16": np.float16,
        "I64": np.int64,
        "I32": np.int32,
    }
    raw = path.read_bytes()
    header_len = struct.unpack_from("<Q", raw, 0)[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_base = 8 + header_len
    out: dict[str, np.ndarray] = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        dt_str = meta["dtype"]
        s0, s1 = meta["data_offsets"]
        shape = tuple(meta["shape"])
        if dt_str == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16, offset=data_base + s0, count=(s1 - s0) // 2)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32).reshape(shape).copy()
        else:
            dt = dtype_map[dt_str]
            arr = np.frombuffer(raw, dtype=dt, offset=data_base + s0, count=(s1 - s0) // np.dtype(dt).itemsize)
            arr = arr.reshape(shape).astype(np.float32)
        out[k] = arr
    return out


def convert(safetensors_path: Path, config_path: Path, out_path: Path, dtype: str) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    arch = str(cfg.get("arch", "base"))
    if arch not in ("base", "small"):
        raise ValueError(f"Unsupported Overtone arch: {arch!r}")

    tensors = load_safetensors(safetensors_path)

    w = GGUFWriter()
    w.add_string("general.architecture", "overtone")
    w.add_string("general.name", f"overtone-{arch}")
    w.add_string("general.license", "apache-2.0")
    w.add_string("overtone.variant", arch)
    w.add_u32("overtone.sample_rate", 48000)
    w.add_u32("overtone.n_fft", 2048)
    w.add_u32("overtone.hop_length", 512)
    w.add_u32("overtone.n_freq", 1024)
    w.add_u32("overtone.in_channels", int(cfg.get("in_channels", 4)))
    w.add_u32("overtone.dim", int(cfg["dim"]))
    w.add_u32("overtone.depth", int(cfg["depth"]))
    w.add_u32("overtone.num_heads", int(cfg["num_heads"]))
    w.add_u32("overtone.ffn_dim", int(cfg["ffn_dim"]))
    w.add_u32("overtone.t_emb_dim", int(cfg.get("t_emb_dim", 256)))

    if arch == "base":
        w.add_u32("overtone.c1", int(cfg["c1"]))
        w.add_u32("overtone.c2", int(cfg["c2"]))
        w.add_u32("overtone.c3", 0)
        w.add_u32("overtone.low_split_256", int(cfg.get("low_split_256", 96)))
        w.add_u32("overtone.use_gate", 1 if cfg.get("use_gate", True) else 0)
    else:
        bch = int(cfg["base_ch"])
        w.add_u32("overtone.c1", bch)
        w.add_u32("overtone.c2", bch * 2)
        w.add_u32("overtone.c3", bch * 4)
        w.add_u32("overtone.low_split_256", 0)
        w.add_u32("overtone.use_gate", 0)

    linear_type = {"f32": GGML_TYPE_F32, "f16": GGML_TYPE_F16, "q8_0": GGML_TYPE_Q8_0}[dtype]
    # ggml-vulkan GGML_OP_CONV_2D (conv_halo.comp CoopMat1) requires F16 or F32 weights.
    conv_type = GGML_TYPE_F32 if dtype == "f32" else GGML_TYPE_F16

    n_conv = 0
    n_lin = 0
    n_f32 = 0

    for k in sorted(tensors.keys()):
        arr = tensors[k]
        if k == "freq_pos":
            # [1, K, 1, D] -> [K, D] (GGML ne=[D, K])
            arr = arr.reshape(arr.shape[1], arr.shape[3])
            w.add_tensor(k, arr, GGML_TYPE_F32)
            n_f32 += 1
        elif arr.ndim == 4:
            # Conv2D weight [OC, IC, KH, KW] -> GGML [KW, KH, IC, OC]
            w.add_tensor(k, arr, conv_type)
            n_conv += 1
        elif arr.ndim == 2:
            # Split SwiGLU mlp.w12.weight [2*ffn, dim] -> separate leaf tensors mlp.w1.weight + mlp.w2.weight
            # so ggml-vulkan fuses INT8-CM1 MUL_MAT_GATE_UP_SWIGLU directly (zero GLU intermediate buffer).
            if k.endswith(".mlp.w12.weight"):
                half = arr.shape[0] // 2
                base_k = k[:-len("w12.weight")]
                gtype = linear_type if (linear_type != GGML_TYPE_Q8_0 or arr.shape[-1] % 32 == 0) else GGML_TYPE_F16
                w.add_tensor(base_k + "w1.weight", arr[:half], gtype)
                w.add_tensor(base_k + "w2.weight", arr[half:], gtype)
                n_lin += 2
            else:
                # Linear weight [out, in] -> GGML [in, out]
                gtype = linear_type if (linear_type != GGML_TYPE_Q8_0 or arr.shape[-1] % 32 == 0) else GGML_TYPE_F16
                w.add_tensor(k, arr, gtype)
                n_lin += 1
        elif arr.ndim == 1:
            w.add_tensor(k, arr, GGML_TYPE_F32)
            n_f32 += 1
        else:
            raise ValueError(f"Unexpected tensor shape for {k}: {arr.shape}")

    w.write(out_path)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Wrote {out_path} ({sz_mb:.2f} MiB) | variant={arch} dtype={dtype} "
        f"| tensors={len(tensors)} (conv={n_conv}, lin={n_lin}, f32_aux={n_f32})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Apache-2.0 Overtone safetensors to GGUF (zero PyTorch)")
    ap.add_argument("safetensors", type=Path, help="Path to overtone-base.safetensors or overtone-small.safetensors")
    ap.add_argument("--config", type=Path, default=None, help="Path to matching .json config (auto-detected if omitted)")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Output GGUF path")
    ap.add_argument("--dtype", choices=["f16", "q8_0", "f32"], default="f16", help="Linear weight quantization (default: f16)")
    args = ap.parse_args()

    cfg_path = args.config if args.config is not None else args.safetensors.with_suffix(".json")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config JSON not found: {cfg_path}")
    convert(args.safetensors, cfg_path, args.out, args.dtype)


if __name__ == "__main__":
    main()
