#!/usr/bin/env python3
"""Zero-PyTorch, zero-onnx-package converter for MIT Silero VAD v5 / v6.3 -> GGUF (~1.22 MiB F32).

Parses official silero_vad_16k.safetensors (v6.3+) OR silero_vad.onnx (v5 / v6.x) using pure
Python stdlib + NumPy and writes a clean, self-contained 16 kHz Silero VAD GGUF (15 tensors,
exact FP32 parity).

Usage:
  python3 tools/convert_silero_vad_to_gguf.py -o models/silero-vad-v6.3.gguf
  python3 tools/convert_silero_vad_to_gguf.py /path/to/silero_vad_16k.safetensors -o models/silero-vad-v6.3.gguf
  python3 tools/convert_silero_vad_to_gguf.py /path/to/silero_vad.onnx -o models/silero-vad-v5.gguf
"""

from __future__ import annotations

import argparse
import json
import pathlib
import struct
import urllib.request
import numpy as np

SILERO_SAFETENSORS_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad_16k.safetensors"
SILERO_ONNX_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
ALIGNMENT = 32


def _rv(buf: bytes, i: int) -> tuple[int, int]:
    val, sh = 0, 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << sh
        if not (b & 0x80):
            return val, i
        sh += 7


def _iter_fields(buf: bytes, s: int, e: int):
    i = s
    while i < e:
        tag, i = _rv(buf, i)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = _rv(buf, i)
            yield fn, wt, v
        elif wt == 2:
            ln, i = _rv(buf, i)
            yield fn, wt, (i, i + ln)
            i += ln
        elif wt == 5:
            yield fn, wt, struct.unpack_from("<f", buf, i)[0]
            i += 4
        elif wt == 1:
            yield fn, wt, struct.unpack_from("<d", buf, i)[0]
            i += 8
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")


def _parse_tensor(buf: bytes, s: int, e: int) -> tuple[str, list[int], np.ndarray | None]:
    dims: list[int] = []
    dt = 0
    name = ""
    raw: bytes | None = None
    fvals: list[float] = []
    for fn, wt, v in _iter_fields(buf, s, e):
        if fn == 1 and wt == 0:
            dims.append(v)
        elif fn == 1 and wt == 2:
            p, pe = v
            while p < pe:
                x, p = _rv(buf, p)
                dims.append(x)
        elif fn == 2:
            dt = v
        elif fn == 8:
            name = buf[v[0]:v[1]].decode("utf-8", "replace")
        elif fn == 9:
            raw = buf[v[0]:v[1]]
        elif fn == 4 and wt == 2:
            raw = buf[v[0]:v[1]]
        elif fn == 4 and wt == 5:
            fvals.append(v)
    if dt != 1:
        return name, dims, None
    if raw is not None:
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    elif fvals:
        arr = np.asarray(fvals, dtype=np.float32)
    else:
        return name, dims, None
    if dims:
        arr = arr.reshape(dims)
    return name, dims, arr


def _extract_safetensors(raw_bytes: bytes) -> dict[str, np.ndarray]:
    hdr_len = struct.unpack_from("<Q", raw_bytes, 0)[0]
    hdr = json.loads(raw_bytes[8 : 8 + hdr_len].decode("utf-8"))
    base = 8 + hdr_len
    tensors: dict[str, np.ndarray] = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        dt = meta["dtype"]
        s0, s1 = meta["data_offsets"]
        shape = meta["shape"]
        np_dt = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}.get(dt)
        if np_dt is None:
            continue
        arr = np.frombuffer(raw_bytes[base + s0 : base + s1], dtype=np_dt).copy()
        if dt == "BF16":
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        else:
            arr = arr.astype(np.float32)
        if shape:
            arr = arr.reshape(shape)
        tensors[k] = arr
    return tensors


def _extract_16k_tensors(onnx_bytes: bytes) -> dict[str, np.ndarray]:
    tensors: dict[str, np.ndarray] = {}

    def walk_graph(s: int, e: int) -> None:
        for fn, wt, v in _iter_fields(onnx_bytes, s, e):
            if fn == 1 and wt == 2:
                for nfn, nwt, nv in _iter_fields(onnx_bytes, v[0], v[1]):
                    if nfn == 5 and nwt == 2:
                        for afn, awt, av in _iter_fields(onnx_bytes, nv[0], nv[1]):
                            if afn == 6 and awt == 2:
                                walk_graph(av[0], av[1])
            elif fn == 5 and wt == 2:
                nm, _, arr = _parse_tensor(onnx_bytes, v[0], v[1])
                if arr is not None and nm.startswith("16k/"):
                    tensors[nm[4:]] = arr

    for fn, wt, v in _iter_fields(onnx_bytes, 0, len(onnx_bytes)):
        if fn == 7 and wt == 2:
            walk_graph(v[0], v[1])
    return tensors


def _write_gguf(out_path: pathlib.Path, kv: list[tuple[str, int, object]], tensors: list[tuple[str, np.ndarray]]) -> None:
    def pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    hdr = bytearray()
    hdr += GGUF_MAGIC
    hdr += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv))
    for k, vt, val in kv:
        hdr += pstr(k)
        hdr += struct.pack("<I", vt)
        if vt == GGUF_TYPE_UINT32:
            hdr += struct.pack("<I", int(val))
        elif vt == GGUF_TYPE_FLOAT32:
            hdr += struct.pack("<f", float(val))
        elif vt == GGUF_TYPE_STRING:
            hdr += pstr(str(val))
        else:
            raise ValueError(vt)

    offset = 0
    for name, arr in tensors:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        ggml_dims = list(reversed(arr.shape))
        hdr += pstr(name)
        hdr += struct.pack("<I", len(ggml_dims))
        for d in ggml_dims:
            hdr += struct.pack("<Q", int(d))
        hdr += struct.pack("<IQ", GGML_TYPE_F32, offset)
        nbytes = arr.nbytes
        offset += (nbytes + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT

    pad0 = (ALIGNMENT - (len(hdr) % ALIGNMENT)) % ALIGNMENT
    hdr += b"\x00" * pad0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(hdr)
        for _, arr in tensors:
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
            f.write(raw)
            pad = (ALIGNMENT - (len(raw) % ALIGNMENT)) % ALIGNMENT
            if pad:
                f.write(b"\x00" * pad)


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Silero VAD v5/v6.3 safetensors or ONNX to GGUF (zero PyTorch)")
    ap.add_argument("input_path", nargs="?", default="", help="Optional path to silero_vad_16k.safetensors or silero_vad.onnx (downloads MIT v6.3 safetensors if omitted)")
    ap.add_argument("-o", "--out", required=True, type=pathlib.Path, help="Output GGUF path")
    ap.add_argument("--name", default="", help="Optional GGUF general.name override")
    args = ap.parse_args()

    is_safetensors = False
    if args.input_path:
        in_p = pathlib.Path(args.input_path)
        raw_bytes = in_p.read_bytes()
        is_safetensors = in_p.suffix.lower() == ".safetensors"
    else:
        print(f"Downloading MIT Silero VAD v6.3 (16 kHz) from {SILERO_SAFETENSORS_URL} ...")
        with urllib.request.urlopen(SILERO_SAFETENSORS_URL, timeout=30) as r:
            raw_bytes = r.read()
        is_safetensors = True

    if is_safetensors:
        raw_tensors = _extract_safetensors(raw_bytes)
        mapping = [
            ("stft_conv.weight",   "stft.basis"),
            ("conv1.weight",       "enc.0.w"),
            ("conv1.bias",         "enc.0.b"),
            ("conv2.weight",       "enc.1.w"),
            ("conv2.bias",         "enc.1.b"),
            ("conv3.weight",       "enc.2.w"),
            ("conv3.bias",         "enc.2.b"),
            ("conv4.weight",       "enc.3.w"),
            ("conv4.bias",         "enc.3.b"),
            ("lstm_cell.weight_ih","rnn.w_ih"),
            ("lstm_cell.weight_hh","rnn.w_hh"),
            ("lstm_cell.bias_ih",  "rnn.b_ih"),
            ("lstm_cell.bias_hh",  "rnn.b_hh"),
            ("final_conv.weight",  "dec.w"),
            ("final_conv.bias",    "dec.b"),
        ]
        default_name = "Silero VAD v6.3 (16 kHz)"
    else:
        raw_tensors = _extract_16k_tensors(raw_bytes)
        mapping = [
            ("stft.forward_basis_buffer",        "stft.basis"),
            ("encoder.0.reparam_conv.weight",    "enc.0.w"),
            ("encoder.0.reparam_conv.bias",      "enc.0.b"),
            ("encoder.1.reparam_conv.weight",    "enc.1.w"),
            ("encoder.1.reparam_conv.bias",      "enc.1.b"),
            ("encoder.2.reparam_conv.weight",    "enc.2.w"),
            ("encoder.2.reparam_conv.bias",      "enc.2.b"),
            ("encoder.3.reparam_conv.weight",    "enc.3.w"),
            ("encoder.3.reparam_conv.bias",      "enc.3.b"),
            ("decoder.rnn.weight_ih",            "rnn.w_ih"),
            ("decoder.rnn.weight_hh",            "rnn.w_hh"),
            ("decoder.rnn.bias_ih",              "rnn.b_ih"),
            ("decoder.rnn.bias_hh",              "rnn.b_hh"),
            ("decoder.decoder.2.weight",         "dec.w"),
            ("decoder.decoder.2.bias",           "dec.b"),
        ]
        default_name = "Silero VAD v5 (16 kHz)"

    out_tensors: list[tuple[str, np.ndarray]] = []
    for src_k, dst_k in mapping:
        if src_k not in raw_tensors:
            raise KeyError(f"Missing expected Silero VAD tensor: {src_k}")
        arr = raw_tensors[src_k]
        if dst_k == "dec.w":
            arr = arr.reshape(-1)
        out_tensors.append((dst_k, arr))

    kv = [
        ("general.architecture", GGUF_TYPE_STRING, "silero_vad_v5"),
        ("general.name", GGUF_TYPE_STRING, args.name or default_name),
        ("silero_vad.sample_rate", GGUF_TYPE_UINT32, 16000),
        ("silero_vad.window_samples", GGUF_TYPE_UINT32, 512),
        ("silero_vad.context_samples", GGUF_TYPE_UINT32, 64),
        ("silero_vad.hidden_size", GGUF_TYPE_UINT32, 128),
    ]
    _write_gguf(args.out, kv, out_tensors)
    sz_mib = args.out.stat().st_size / (1024 * 1024)
    print(f"Wrote {args.out} ({sz_mib:.2f} MiB, {len(out_tensors)} tensors, 16 kHz F32)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
