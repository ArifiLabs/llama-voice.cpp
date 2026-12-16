#!/usr/bin/env python3
"""Zero-PyTorch converter for MIT yxlu-0102/AP-BWE (48 kHz Amplitude+Phase Speech BWE) -> GGUF.

Reads official g_{8k,12k,16k,24k}to48k.safetensors (29.76M params, dual-stream 8-layer ConvNeXt)
directly with pure Python + NumPy (zero torch/safetensors package dependency), fuses ConvNeXt
layer-scale `gamma` losslessly into `pwconv2`, pre-transposes depthwise Conv1d weights into
CWHN order for zero-copy `ggml_conv_2d_dw_direct`, and writes compact F32 / F16 / Q8_0 GGUF
(~33.5 MiB at Q8_0, ~57 MiB at F16) for pure C++20/ggml Engine #23 (`ApBweModel`).

Usage:
  python3 tools/convert_ap_bwe_to_gguf.py /path/to/weights/8kto48k/g_8kto48k.safetensors \
      -o models/ap-bwe-8k-48k-q8_0.gguf --dtype q8_0 --lr-rate 8000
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


def load_safetensors_numpy(path: Path) -> dict[str, np.ndarray]:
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
        base_off = 8 + hlen
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            dt_str = meta["dtype"]
            shape = tuple(meta["shape"])
            off0, off1 = meta["data_offsets"]
            f.seek(base_off + off0)
            raw = f.read(off1 - off0)
            if dt_str == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
                arr = u16.view(np.float32).reshape(shape).copy()
            else:
                np_dt = dtype_map[dt_str]
                arr = np.frombuffer(raw, dtype=np_dt).reshape(shape).astype(np.float32, copy=True)
            tensors[k] = arr
    return tensors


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


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert MIT AP-BWE safetensors checkpoint to GGUF (zero PyTorch)")
    ap.add_argument("src", type=Path, help="Path to g_*to48k.safetensors (or dir containing it + config.json)")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .gguf path")
    ap.add_argument("--dtype", choices=["f32", "f16", "q8_0"], default="q8_0")
    ap.add_argument("--lr-rate", type=int, default=0, help="Low-res input sample rate Hz (auto from config.json if 0)")
    args = ap.parse_args()

    src_path = args.src
    cfg_path: Path | None = None
    if src_path.is_dir():
        cands = sorted(src_path.glob("*.safetensors"))
        if not cands:
            raise FileNotFoundError(f"No .safetensors found in {src_path}")
        src_path = cands[0]
        if (args.src / "config.json").is_file():
            cfg_path = args.src / "config.json"
    elif (src_path.parent / "config.json").is_file():
        cfg_path = src_path.parent / "config.json"

    cfg: dict = {}
    if cfg_path is not None:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    hr_sr = int(cfg.get("hr_sampling_rate", 48000))
    lr_sr = int(args.lr_rate or cfg.get("lr_sampling_rate", 8000))
    n_fft = int(cfg.get("n_fft", 1024))
    hop_size = int(cfg.get("hop_size", 80))
    win_size = int(cfg.get("win_size", 320))
    dim = int(cfg.get("ConvNeXt_channels", 512))
    n_layers = int(cfg.get("ConvNeXt_layers", 8))
    n_bins = n_fft // 2 + 1

    sd = load_safetensors_numpy(src_path)
    dtype_map = {"f32": GGML_TYPE_F32, "f16": GGML_TYPE_F16, "q8_0": GGML_TYPE_Q8_0}
    w_type = dtype_map[args.dtype]
    conv_pre_type = GGML_TYPE_F32 if args.dtype == "f32" else GGML_TYPE_F16

    w = GGUFWriter()
    w.add_string("general.architecture", "ap_bwe")
    w.add_string("general.name", f"AP-BWE {lr_sr // 1000}k-to-{hr_sr // 1000}k Speech Bandwidth Extender")
    w.add_string("general.license", "mit")
    w.add_string("general.quantization_version", args.dtype)
    w.add_u32("ap_bwe.sample_rate", hr_sr)
    w.add_u32("ap_bwe.lr_sample_rate", lr_sr)
    w.add_u32("ap_bwe.n_fft", n_fft)
    w.add_u32("ap_bwe.hop_length", hop_size)
    w.add_u32("ap_bwe.win_length", win_size)
    w.add_u32("ap_bwe.n_bins", n_bins)
    w.add_u32("ap_bwe.dim", dim)
    w.add_u32("ap_bwe.intermediate_dim", dim * 3)
    w.add_u32("ap_bwe.num_layers", n_layers)
    w.add_f32("ap_bwe.default_cutoff_hz", float(lr_sr) * 0.5 * 0.97)

    for stream in ("mag", "pha"):
        # Pre Conv1d [OC=512, IC=513, K=7] -> GGML ne=[7, 513, 512]
        w.add_tensor(f"{stream}.pre.w", sd[f"conv_pre_{stream}.weight"], conv_pre_type)
        w.add_tensor(f"{stream}.pre.b", sd[f"conv_pre_{stream}.bias"], GGML_TYPE_F32)
        w.add_tensor(f"{stream}.pre_norm.w", sd[f"norm_pre_{stream}.weight"], GGML_TYPE_F32)
        w.add_tensor(f"{stream}.pre_norm.b", sd[f"norm_pre_{stream}.bias"], GGML_TYPE_F32)

        for i in range(n_layers):
            p = f"convnext_{stream}.{i}."
            # Depthwise Conv1d [C=512, 1, K=7] -> pre-transposed to [K=7, 1, C=512] (GGML ne=[512, 1, 7])
            # so ggml_conv_2d_dw_direct uses it directly with zero load-time or runtime transpose!
            dw_w = np.ascontiguousarray(sd[p + "dwconv.weight"].transpose(2, 1, 0))  # [7, 1, 512]
            w.add_tensor(f"{stream}.blk.{i}.dw.w", dw_w, GGML_TYPE_F32)
            w.add_tensor(f"{stream}.blk.{i}.dw.b", sd[p + "dwconv.bias"], GGML_TYPE_F32)
            w.add_tensor(f"{stream}.blk.{i}.norm.w", sd[p + "norm.weight"], GGML_TYPE_F32)
            w.add_tensor(f"{stream}.blk.{i}.norm.b", sd[p + "norm.bias"], GGML_TYPE_F32)
            w.add_tensor(f"{stream}.blk.{i}.pw1.w", sd[p + "pwconv1.weight"], w_type)
            w.add_tensor(f"{stream}.blk.{i}.pw1.b", sd[p + "pwconv1.bias"], GGML_TYPE_F32)

            # Lossless load-time fusion: fold layer-scale `gamma` directly into pwconv2.weight & bias!
            # Saves 16 ggml_mul dispatches per chunk with exact mathematical identity.
            gamma = sd[p + "gamma"]  # [512]
            pw2_w = sd[p + "pwconv2.weight"] * gamma[:, None]
            pw2_b = sd[p + "pwconv2.bias"] * gamma
            w.add_tensor(f"{stream}.blk.{i}.pw2.w", pw2_w, w_type)
            w.add_tensor(f"{stream}.blk.{i}.pw2.b", pw2_b, GGML_TYPE_F32)

        w.add_tensor(f"{stream}.post_norm.w", sd[f"norm_post_{stream}.weight"], GGML_TYPE_F32)
        w.add_tensor(f"{stream}.post_norm.b", sd[f"norm_post_{stream}.bias"], GGML_TYPE_F32)

    w.add_tensor("mag.head.w", sd["linear_post_mag.weight"], w_type)
    w.add_tensor("mag.head.b", sd["linear_post_mag.bias"], GGML_TYPE_F32)
    w.add_tensor("pha.head_r.w", sd["linear_post_pha_r.weight"], w_type)
    w.add_tensor("pha.head_r.b", sd["linear_post_pha_r.bias"], GGML_TYPE_F32)
    w.add_tensor("pha.head_i.w", sd["linear_post_pha_i.weight"], w_type)
    w.add_tensor("pha.head_i.b", sd["linear_post_pha_i.bias"], GGML_TYPE_F32)

    w.write(args.output)
    sz_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Wrote {args.output} ({sz_mb:.2f} MiB, {len(w.tensors)} tensors, dtype={args.dtype}, lr={lr_sr}->{hr_sr} Hz)")


if __name__ == "__main__":
    main()
