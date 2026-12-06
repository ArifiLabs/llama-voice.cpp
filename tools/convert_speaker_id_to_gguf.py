#!/usr/bin/env python3
"""Convert Wespeaker VoxCeleb ResNet34-LM ONNX speaker verification model into a single GGUF
for llama-voice.cpp (pure C++20/ggml Vulkan + CPU).

Zero heavy dependencies: only Python 3 stdlib + NumPy (no PyTorch or onnx package required!).
Downloads ungated Apache-2.0 Wespeaker/wespeaker-voxceleb-resnet34-LM automatically if given HF repo ID.
"""

from __future__ import annotations

import argparse
import os
import struct
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

DEFAULT_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
DEFAULT_FILE = "voxceleb_resnet34_LM.onnx"


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _iter_fields(buf: bytes, start: int = 0, end: int | None = None):
    if end is None:
        end = len(buf)
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, pos = _read_varint(buf, pos)
            yield fn, wt, v
        elif wt == 1:
            yield fn, wt, buf[pos : pos + 8]
            pos += 8
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            yield fn, wt, buf[pos : pos + ln]
            pos += ln
        elif wt == 5:
            yield fn, wt, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")


def parse_onnx_initializers_and_convs(onnx_path: Path) -> tuple[dict[str, np.ndarray], list[tuple[str, str]]]:
    data = onnx_path.read_bytes()
    graph = None
    for fn, wt, val in _iter_fields(data):
        if fn == 7 and wt == 2:
            graph = val
            break
    if graph is None:
        raise RuntimeError("Missing ONNX GraphProto")

    inits: dict[str, np.ndarray] = {}
    conv_order: list[tuple[str, str]] = []
    for fn, wt, val in _iter_fields(graph):
        if fn == 1 and wt == 2:
            op, ins = "", []
            for f2, _, v2 in _iter_fields(val):
                if f2 == 1:
                    ins.append(v2.decode("utf-8"))
                elif f2 == 4:
                    op = v2.decode("utf-8")
            if op == "Conv" and len(ins) >= 3:
                conv_order.append((ins[1], ins[2]))
        elif fn == 5 and wt == 2:
            dims: list[int] = []
            dt = 0
            name = ""
            raw = b""
            floats: list[float] = []
            for f2, w2, v2 in _iter_fields(val):
                if f2 == 1:
                    dims.append(v2)
                elif f2 == 2:
                    dt = v2
                elif f2 == 4:
                    if w2 == 2:
                        floats.extend(struct.unpack(f"<{len(v2)//4}f", v2))
                    elif w2 == 5:
                        floats.append(struct.unpack("<f", v2)[0])
                elif f2 == 8:
                    name = v2.decode("utf-8")
                elif f2 == 9:
                    raw = v2
            if dt == 1:  # FLOAT
                if raw:
                    arr = np.frombuffer(raw, dtype="<f4").reshape(tuple(dims)).copy()
                else:
                    arr = np.asarray(floats, dtype=np.float32).reshape(tuple(dims))
                inits[name] = arr
    return inits, conv_order


class GgufWriter:
    def __init__(self, path: str | Path, alignment: int = 32):
        self.path = Path(path)
        self.alignment = alignment
        self.kvs: list[tuple[str, int, object]] = []
        self.tensors: list[tuple[str, np.ndarray, int]] = []

    def add_u32(self, k: str, v: int) -> None:
        self.kvs.append((k, GGUF_TYPE_UINT32, int(v)))

    def add_str(self, k: str, v: str) -> None:
        self.kvs.append((k, GGUF_TYPE_STRING, str(v)))

    def add_tensor(self, name: str, arr: np.ndarray, use_f16: bool = False) -> None:
        if use_f16:
            data = np.ascontiguousarray(arr, dtype="<f2")
            gtype = GGML_TYPE_F16
        else:
            data = np.ascontiguousarray(arr, dtype="<f4")
            gtype = GGML_TYPE_F32
        self.tensors.append((name, data, gtype))

    @staticmethod
    def _w_str(buf: bytearray, s: str) -> None:
        b = s.encode("utf-8")
        buf += struct.pack("<Q", len(b))
        buf += b

    def write(self) -> None:
        buf = bytearray()
        buf += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(self.tensors), len(self.kvs))
        for k, t, v in self.kvs:
            self._w_str(buf, k)
            buf += struct.pack("<I", t)
            if t == GGUF_TYPE_UINT32:
                buf += struct.pack("<I", v)
            elif t == GGUF_TYPE_STRING:
                self._w_str(buf, v)
        offset = 0
        for name, arr, gtype in self.tensors:
            self._w_str(buf, name)
            dims = list(reversed(arr.shape))
            buf += struct.pack("<I", len(dims))
            for d in dims:
                buf += struct.pack("<Q", int(d))
            buf += struct.pack("<IQ", gtype, offset)
            offset += ((arr.nbytes + self.alignment - 1) // self.alignment) * self.alignment
        pad = (self.alignment - (len(buf) % self.alignment)) % self.alignment
        buf += b"\x00" * pad
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "wb") as f:
            f.write(buf)
            for _, arr, _ in self.tensors:
                raw = arr.tobytes()
                f.write(raw)
                rem = (self.alignment - (len(raw) % self.alignment)) % self.alignment
                if rem:
                    f.write(b"\x00" * rem)


def convert(src: str, out_path: str, dtype: str = "f16") -> None:
    p = Path(src)
    if not p.exists():
        cache = Path(tempfile.gettempdir()) / DEFAULT_FILE
        if not cache.exists():
            url = f"https://huggingface.co/{src}/resolve/main/{DEFAULT_FILE}"
            print(f"Downloading {url} ...")
            urllib.request.urlretrieve(url, cache)
        p = cache

    inits, convs = parse_onnx_initializers_and_convs(p)
    if len(convs) != 36:
        raise RuntimeError(f"Expected 36 Conv layers in ResNet34-LM ONNX, got {len(convs)}")

    use_f16 = (dtype.lower() == "f16")
    w = GgufWriter(out_path)
    w.add_str("general.architecture", "wespeaker_resnet34")
    w.add_str("general.name", "wespeaker-voxceleb-resnet34-LM")
    w.add_u32("speaker.sample_rate", 16000)
    w.add_u32("speaker.n_mels", 80)
    w.add_u32("speaker.emb_dim", 256)

    # Stem conv (index 0)
    w.add_tensor("stem.w", inits[convs[0][0]], use_f16=use_f16)
    w.add_tensor("stem.b", inits[convs[0][1]], use_f16=False)

    # Stages (3, 4, 6, 3): block 0 of stages 2..4 has 3 convs (c1, c2, ds); all others have 2 (c1, c2)
    stage_blocks = [3, 4, 6, 3]
    ci = 1
    for si, nb in enumerate(stage_blocks, start=1):
        for bi in range(nb):
            has_ds = (si > 1 and bi == 0)
            pfx = f"s{si}.b{bi}"
            w.add_tensor(f"{pfx}.c1.w", inits[convs[ci][0]], use_f16=use_f16)
            w.add_tensor(f"{pfx}.c1.b", inits[convs[ci][1]], use_f16=False)
            ci += 1
            w.add_tensor(f"{pfx}.c2.w", inits[convs[ci][0]], use_f16=use_f16)
            w.add_tensor(f"{pfx}.c2.b", inits[convs[ci][1]], use_f16=False)
            ci += 1
            if has_ds:
                w.add_tensor(f"{pfx}.ds.w", inits[convs[ci][0]], use_f16=use_f16)
                w.add_tensor(f"{pfx}.ds.b", inits[convs[ci][1]], use_f16=False)
                ci += 1
    assert ci == 36, f"Consumed {ci} convs instead of 36"

    # Linear head: pre-fold (- mean_vec) into head.b!
    head_w = inits["model.seg_1.weight"]  # [256, 5120]
    head_b = inits["model.seg_1.bias"] - inits["mean_vec"]  # [256]
    w.add_tensor("head.w", head_w, use_f16=use_f16)
    w.add_tensor("head.b", head_b, use_f16=False)

    w.write()
    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Converted {p.name} -> {out_path} ({sz_mb:.2f} MiB, {len(w.tensors)} tensors, emb_dim=256, dtype={dtype})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Wespeaker ResNet34-LM ONNX to llama-voice.cpp GGUF")
    ap.add_argument("src", nargs="?", default=DEFAULT_REPO, help="Local ONNX file or HF repo ID")
    ap.add_argument("-o", "--out", required=True, help="Output .gguf path")
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16", help="Conv/Linear weight dtype (default: f16)")
    args = ap.parse_args()
    convert(args.src, args.out, args.dtype)


if __name__ == "__main__":
    main()
