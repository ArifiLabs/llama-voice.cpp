#!/usr/bin/env python3
"""Converter for Apache-2.0 YatharthS/LavaSR (v2 Vocos 48 kHz Speech Restorer) -> GGUF.

Converts enhancer_v2/pytorch_model.bin (14.07M params, 8-layer ConvNeXt Vocos + ISTFTHead)
into compact F32 / F16 / Q8_0 GGUF (~15 MiB at Q8_0, ~28 MiB at F16) for pure C++20/ggml
48 kHz generative speech restoration & bandwidth extension (Engine #15).

Usage:
  python3 tools/convert_lavasr_to_gguf.py /home/ahmed/ArifiLabs/cache/lavasr/enhancer_v2 \
      -o models/lavasr-v2-f16.gguf --dtype f16
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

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
    ap = argparse.ArgumentParser(description="Convert Apache-2.0 LavaSR v2 enhancer to GGUF")
    ap.add_argument("src_dir", type=Path, help="Directory with pytorch_model.bin (enhancer_v2)")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .gguf path")
    ap.add_argument("--dtype", choices=["f32", "f16", "q8_0"], default="f16")
    args = ap.parse_args()

    ckpt = args.src_dir / "pytorch_model.bin"
    if not ckpt.is_file():
        ckpt = args.src_dir
    sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]

    def arr(k: str) -> np.ndarray:
        return sd[k].detach().cpu().float().numpy()

    dtype_map = {"f32": GGML_TYPE_F32, "f16": GGML_TYPE_F16, "q8_0": GGML_TYPE_Q8_0}
    w_type = dtype_map[args.dtype]

    w = GGUFWriter()
    w.add_string("general.architecture", "lavasr-v2")
    w.add_string("general.name", "LavaSR v2 48 kHz Generative Speech Restorer (Vocos)")
    w.add_string("general.license", "apache-2.0")
    w.add_string("general.quantization_version", args.dtype)
    w.add_u32("restorer.sample_rate", 48000)
    w.add_u32("restorer.n_fft", 2048)
    w.add_u32("restorer.hop_length", 512)
    w.add_u32("restorer.n_mels", 80)
    w.add_u32("restorer.dim", 512)
    w.add_u32("restorer.intermediate_dim", 1536)
    w.add_u32("restorer.num_layers", 8)
    w.add_f32("restorer.default_lr_cutoff_hz", 4000.0)

    # Embedded STFT/Mel/ISTFT tables (F32)
    w.add_tensor("stft.window", arr("feature_extractor.mel_spec.spectrogram.window"), GGML_TYPE_F32)
    # Transpose [1025, 80] -> [80, 1025] so each mel row is contiguous in C++ dot product
    w.add_tensor("mel.fb", np.ascontiguousarray(arr("feature_extractor.mel_spec.mel_scale.fb").T), GGML_TYPE_F32)
    w.add_tensor("istft.window", arr("head.istft.window"), GGML_TYPE_F32)

    # Backbone embed Conv1d(80 -> 512, k=7) stored F16 [OC=512, IC=80, K=7] -> GGML ne=[7, 80, 512]
    w.add_tensor("embed.w", arr("backbone.embed.weight"), GGML_TYPE_F16)
    w.add_tensor("embed.b", arr("backbone.embed.bias"), GGML_TYPE_F32)
    w.add_tensor("norm.w", arr("backbone.norm.weight"), GGML_TYPE_F32)
    w.add_tensor("norm.b", arr("backbone.norm.bias"), GGML_TYPE_F32)

    for i in range(8):
        p = f"backbone.convnext.{i}."
        # Depthwise Conv1d weight [512, 1, 7] -> stored [512, 7] F32 (or [7, 1, 512] for ggml_conv_1d_dw)
        w.add_tensor(f"blk.{i}.dw.w", arr(p + "dwconv.weight"), GGML_TYPE_F32)
        w.add_tensor(f"blk.{i}.dw.b", arr(p + "dwconv.bias"), GGML_TYPE_F32)
        w.add_tensor(f"blk.{i}.norm.w", arr(p + "norm.weight"), GGML_TYPE_F32)
        w.add_tensor(f"blk.{i}.norm.b", arr(p + "norm.bias"), GGML_TYPE_F32)
        w.add_tensor(f"blk.{i}.pw1.w", arr(p + "pwconv1.weight"), w_type)
        w.add_tensor(f"blk.{i}.pw1.b", arr(p + "pwconv1.bias"), GGML_TYPE_F32)
        w.add_tensor(f"blk.{i}.pw2.w", arr(p + "pwconv2.weight"), w_type)
        w.add_tensor(f"blk.{i}.pw2.b", arr(p + "pwconv2.bias"), GGML_TYPE_F32)
        w.add_tensor(f"blk.{i}.gamma", arr(p + "gamma"), GGML_TYPE_F32)

    w.add_tensor("final_norm.w", arr("backbone.final_layer_norm.weight"), GGML_TYPE_F32)
    w.add_tensor("final_norm.b", arr("backbone.final_layer_norm.bias"), GGML_TYPE_F32)
    w.add_tensor("head.w", arr("head.out.weight"), w_type)
    w.add_tensor("head.b", arr("head.out.bias"), GGML_TYPE_F32)

    w.write(args.output)
    sz_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Wrote {args.output} ({sz_mb:.2f} MiB, {len(w.tensors)} tensors, dtype={args.dtype})")


if __name__ == "__main__":
    main()
