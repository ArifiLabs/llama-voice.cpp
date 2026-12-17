#!/usr/bin/env python3
"""Zero-PyTorch converter for Apache-2.0 Inworld SAVA (25.5M Semantic Acoustic Voice Activity) -> GGUF.

Reads official `sava.safetensors` (25.52M params, 3x Mamba-2 + 1x XSA GQA trunk + VAD & 4-horizon
End-of-Turn branches) directly with pure Python + NumPy (zero torch/safetensors dependency) and
writes compact F32 / F16 / Q8_0 GGUF (~26.9 MiB at Q8_0, ~49.1 MiB at F16) for pure C++20
streaming Engine #24 (`SavaModel`).

Usage:
  python3 tools/convert_sava_to_gguf.py /path/to/sava.safetensors -o models/sava-q8_0.gguf --dtype q8_0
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


def load_safetensors_with_meta(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    """Pure-stdlib + NumPy reader for .safetensors files (zero torch/safetensors dep)."""
    dtype_map = {
        "F32": np.float32,
        "F16": np.float16,
        "BF16": None,
        "I32": np.int32,
        "I64": np.int64,
    }
    tensors: dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        meta = hdr.pop("__metadata__", {})
        base_off = 8 + hlen
        for k, info in hdr.items():
            dt_str = info["dtype"]
            shape = tuple(info["shape"])
            off0, off1 = info["data_offsets"]
            f.seek(base_off + off0)
            raw = f.read(off1 - off0)
            if dt_str == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
                arr = u16.view(np.float32).reshape(shape).copy()
            else:
                np_dt = dtype_map[dt_str]
                arr = np.frombuffer(raw, dtype=np_dt).reshape(shape).astype(np.float32, copy=True)
            tensors[k] = arr
    return meta, tensors


def quantize_q8_0(arr: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32)
    assert x.shape[-1] % 32 == 0, f"Q8_0 requires innermost dim % 32 == 0, got {x.shape}"
    blocks = x.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype(np.float32)
    d16 = d.astype("<f2")
    # Match exact F16 scale used on decode so Q8_0 rounding matches decoded scale cleanly
    d_eff = d16.astype(np.float32)
    inv_d = np.where(d_eff != 0.0, 1.0 / d_eff, 0.0)[:, None]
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
                rem_t = len(raw) % ALIGNMENT
                if rem_t:
                    f.write(b"\x00" * (ALIGNMENT - rem_t))


def write_attn_cfg(w: GGUFWriter, prefix: str, acfg: dict) -> None:
    w.add_u32(f"{prefix}.num_heads", acfg.get("num_heads", 8))
    w.add_u32(f"{prefix}.num_kv_heads", acfg.get("num_kv_heads", 2))
    w.add_u32(f"{prefix}.head_dim", acfg.get("head_dim", 64))
    w.add_u32(f"{prefix}.sliding_window", acfg.get("sliding_window", 512))
    w.add_f32(f"{prefix}.rope_theta", float(acfg.get("rope_theta", 10000.0)))
    w.add_u32(f"{prefix}.xsa", 1 if acfg.get("xsa", True) else 0)
    w.add_f32(f"{prefix}.xsa_alpha", float(acfg.get("xsa_alpha", 1.0)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Apache-2.0 Inworld SAVA safetensors to GGUF (zero PyTorch)")
    ap.add_argument("src", type=Path, help="Path to sava.safetensors")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .gguf path")
    ap.add_argument("--dtype", choices=["f32", "f16", "q8_0"], default="q8_0")
    args = ap.parse_args()

    meta, tensors = load_safetensors_with_meta(args.src)
    if "config" not in meta:
        raise ValueError("Missing '__metadata__.config' in SAVA safetensors header")
    cfg = json.loads(meta["config"])

    w = GGUFWriter()
    w.add_string("general.architecture", "sava")
    w.add_string("general.name", "Inworld-SAVA")
    w.add_string("general.license", "apache-2.0")
    w.add_string("sava.quant_mode", args.dtype)

    w.add_u32("sava.sample_rate", 16000)
    w.add_u32("sava.frame_samples", 640)
    w.add_u32("sava.mel_bins", 128)
    w.add_u32("sava.mel_fft", 400)
    w.add_u32("sava.mel_hop", 160)

    w.add_u32("sava.hidden_size", cfg.get("hidden_size", 512))
    w.add_u32("sava.ffn_size", cfg.get("ffn_size", 2048))
    w.add_f32("sava.rms_eps", float(cfg.get("rms_eps", 1e-6)))
    w.add_string("sava.layers", ",".join(cfg.get("layers", ["mamba", "mamba", "mamba", "attention"])))
    w.add_string("sava.turn_horizons", ",".join(str(x) for x in cfg.get("turn_horizons", [0, 5, 10, 20])))
    w.add_u32("sava.vad_embed_size", cfg.get("vad_embed_size", 64))
    w.add_u32("sava.lookahead_frames", cfg.get("lookahead_frames", 3))
    w.add_u32("sava.mixer_context_frames", cfg.get("mixer_context_frames", 2))
    w.add_f32("sava.log_energy_floor", float(cfg.get("log_energy_floor", 1e-5)))

    mcfg = cfg.get("mamba", {})
    w.add_u32("sava.mamba.expand", mcfg.get("expand", 2))
    w.add_u32("sava.mamba.head_dim", mcfg.get("head_dim", 64))
    w.add_u32("sava.mamba.state_size", mcfg.get("state_size", 128))
    w.add_u32("sava.mamba.num_groups", mcfg.get("num_groups", 1))
    w.add_u32("sava.mamba.conv_kernel", mcfg.get("conv_kernel", 4))

    write_attn_cfg(w, "sava.attn", cfg.get("attention", {}))

    vcfg = cfg.get("vad_branch", {})
    w.add_u32("sava.vad.hidden_size", vcfg.get("hidden_size", 512))
    w.add_u32("sava.vad.ffn_size", vcfg.get("ffn_size", 1536))
    write_attn_cfg(w, "sava.vad.attn", vcfg.get("attention", {}))

    tcfg = cfg.get("turn_branch", {})
    w.add_u32("sava.turn.hidden_size", tcfg.get("hidden_size", 512))
    w.add_u32("sava.turn.ffn_size", tcfg.get("ffn_size", 1536))
    write_attn_cfg(w, "sava.turn.attn", tcfg.get("attention", {}))

    n_q8 = n_f16 = n_f32 = 0
    for name in sorted(tensors):
        arr = tensors[name]
        is_heavy_linear = (
            arr.ndim == 2
            and name.endswith(".weight")
            and "conv_weight" not in name
            and "readout" not in name
            and "vad_embed" not in name
            and arr.shape[0] >= 64
            and arr.shape[1] >= 64
        )
        if not is_heavy_linear or args.dtype == "f32":
            gtype = GGML_TYPE_F32
            n_f32 += 1
        elif args.dtype == "f16":
            gtype = GGML_TYPE_F16
            n_f16 += 1
        else:
            # Q8_0 requires cols % 32 == 0 (mixer.projection is [512, 1026] -> keep F16)
            if arr.shape[1] % 32 == 0:
                gtype = GGML_TYPE_Q8_0
                n_q8 += 1
            else:
                gtype = GGML_TYPE_F16
                n_f16 += 1
        w.add_tensor(name, arr, gtype)

    w.write(args.output)
    sz_mib = args.output.stat().st_size / (1024 * 1024)
    print(
        f"Wrote {args.output} ({sz_mib:.2f} MiB, {len(tensors)} tensors: "
        f"Q8_0={n_q8}, F16={n_f16}, F32={n_f32})"
    )


if __name__ == "__main__":
    main()
