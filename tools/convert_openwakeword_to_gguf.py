#!/usr/bin/env python3
"""Offline converter: pack openWakeWord TFLite models (melspectrogram + embedding_model + classifiers)
into ONE self-contained GGUF bundle for llama-voice.cpp (zero TensorFlow/TFLite runtime required).

Example:
    python3 tools/convert_openwakeword_to_gguf.py \
        --models-dir /path/to/openwakeword/models \
        --out models/openwakeword.gguf
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path
import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGML_TYPE_F32 = 0


# ---- Minimal zero-dependency TFLite FlatBuffer reader ----
def _u32(b: bytes, o: int) -> int:
    return struct.unpack_from("<I", b, o)[0]


def _i32(b: bytes, o: int) -> int:
    return struct.unpack_from("<i", b, o)[0]


def _u16(b: bytes, o: int) -> int:
    return struct.unpack_from("<H", b, o)[0]


def _field_off(b: bytes, tab: int, fid: int) -> int:
    vt = tab - _i32(b, tab)
    vlen = _u16(b, vt)
    pos = 4 + fid * 2
    if pos >= vlen:
        return 0
    fo = _u16(b, vt + pos)
    return tab + fo if fo else 0


def _read_vec_i32(b: bytes, o: int) -> list[int]:
    if not o:
        return []
    p = o + _u32(b, o)
    n = _u32(b, p)
    return list(struct.unpack_from(f"<{n}i", b, p + 4))


def _read_vec_bytes(b: bytes, o: int) -> bytes:
    if not o:
        return b""
    p = o + _u32(b, o)
    n = _u32(b, p)
    return b[p + 4 : p + 4 + n]


def _read_vec_tables(b: bytes, o: int) -> list[int]:
    if not o:
        return []
    p = o + _u32(b, o)
    n = _u32(b, p)
    return [p + 4 + i * 4 + _u32(b, p + 4 + i * 4) for i in range(n)]


TFL_OPS = {
    0: "ADD", 3: "CONV_2D", 9: "FC", 14: "SIGMOID", 17: "MAX_POOL_2D", 18: "MUL",
    22: "RESHAPE", 34: "PAD", 40: "MEAN", 41: "SUB", 55: "MAXIMUM", 57: "MINIMUM",
    62: "GREATER_EQUAL", 70: "EXPAND_DIMS", 73: "LOG", 76: "RSQRT", 82: "REDUCE_MAX",
    98: "LEAKY_RELU", 118: "IF", 126: "BATCH_MATMUL",
}


def load_tflite(path: Path) -> tuple[list[dict], list[dict]]:
    """Return (subgraphs_info, opcodes) where each subgraph has tensors & ops."""
    b = path.read_bytes()
    root = _u32(b, 0)
    opcodes = []
    for oc in _read_vec_tables(b, _field_off(b, root, 1)):
        dep_o = _field_off(b, oc, 0)
        dep = b[dep_o] if dep_o else 0
        ext_o = _field_off(b, oc, 3)
        ext = _i32(b, ext_o) if ext_o else dep
        code = ext if ext != 0 else dep
        opcodes.append(TFL_OPS.get(code, f"OP_{code}"))
    bufs = [_read_vec_bytes(b, _field_off(b, bt, 0)) for bt in _read_vec_tables(b, _field_off(b, root, 4))]
    subgraphs = []
    for sg in _read_vec_tables(b, _field_off(b, root, 2)):
        tensors = []
        for t in _read_vec_tables(b, _field_off(b, sg, 0)):
            shape = _read_vec_i32(b, _field_off(b, t, 0))
            to = _field_off(b, t, 1)
            tt = b[to] if to else 0
            bo = _field_off(b, t, 2)
            bi = _u32(b, bo) if bo else 0
            raw = bufs[bi]
            arr = None
            if raw:
                dt = np.float32 if tt == 0 else (np.int32 if tt == 2 else np.uint8)
                arr = np.frombuffer(raw, dtype=dt).copy()
                if shape and int(np.prod(shape)) == arr.size:
                    arr = arr.reshape(shape)
            tensors.append({"shape": shape, "type": tt, "data": arr})
        ops = []
        for op in _read_vec_tables(b, _field_off(b, sg, 3)):
            ci = _u32(b, _field_off(b, op, 0)) if _field_off(b, op, 0) else 0
            oi = _read_vec_i32(b, _field_off(b, op, 1))
            oo = _read_vec_i32(b, _field_off(b, op, 2))
            ops.append({"op": opcodes[ci], "in": oi, "out": oo})
        subgraphs.append({"tensors": tensors, "ops": ops})
    return subgraphs, opcodes


# ---- Minimal GGUF v3 writer ----
class GgufWriter:
    def __init__(self) -> None:
        self.kvs: list[tuple[str, int, object]] = []
        self.tensors: list[tuple[str, np.ndarray]] = []

    def add_str(self, k: str, v: str) -> None:
        self.kvs.append((k, GGUF_TYPE_STRING, v))

    def add_u32(self, k: str, v: int) -> None:
        self.kvs.append((k, GGUF_TYPE_UINT32, int(v)))

    def add_f32(self, k: str, v: float) -> None:
        self.kvs.append((k, GGUF_TYPE_FLOAT32, float(v)))

    def add_bool(self, k: str, v: bool) -> None:
        self.kvs.append((k, GGUF_TYPE_BOOL, bool(v)))

    def add_str_array(self, k: str, vals: list[str]) -> None:
        self.kvs.append((k, GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, list(vals))))

    def add_tensor(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        self.tensors.append((name, a))

    @staticmethod
    def _pack_str(s: str) -> bytes:
        raw = s.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    def write(self, path: Path) -> None:
        align = 32
        buf = bytearray()
        buf += GGUF_MAGIC
        buf += struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kvs))

        for k, vtype, val in self.kvs:
            buf += self._pack_str(k)
            buf += struct.pack("<I", vtype)
            if vtype == GGUF_TYPE_STRING:
                buf += self._pack_str(val)
            elif vtype == GGUF_TYPE_UINT32:
                buf += struct.pack("<I", val)
            elif vtype == GGUF_TYPE_FLOAT32:
                buf += struct.pack("<f", val)
            elif vtype == GGUF_TYPE_BOOL:
                buf += struct.pack("<B", 1 if val else 0)
            elif vtype == GGUF_TYPE_ARRAY:
                et, items = val
                buf += struct.pack("<IQ", et, len(items))
                for it in items:
                    buf += self._pack_str(it)

        offset = 0
        offsets = []
        for name, arr in self.tensors:
            offsets.append(offset)
            # Store dims in reverse (GGML ne[0] = innermost/fastest dim)
            dims = list(reversed(arr.shape))
            buf += self._pack_str(name)
            buf += struct.pack("<I", len(dims))
            for d in dims:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<IQ", GGML_TYPE_F32, offset)
            nbytes = arr.nbytes
            offset += ((nbytes + align - 1) // align) * align

        # Pad header to alignment
        pad = (align - (len(buf) % align)) % align
        buf += b"\x00" * pad

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(buf)
            for _, arr in self.tensors:
                raw = arr.tobytes()
                f.write(raw)
                tpad = (align - (len(raw) % align)) % align
                if tpad:
                    f.write(b"\x00" * tpad)


def extract_classifier(path: Path, name: str, w: GgufWriter) -> None:
    sgs, _ = load_tflite(path)
    sg0 = sgs[0]
    ts = sg0["tensors"]
    ops = sg0["ops"]

    fcs = [o for o in ops if o["op"] == "FC"]
    assert len(fcs) == 3, f"{name}: expected 3 FC layers in primary head, got {len(fcs)}"
    has_ln = any(o["op"] == "RSQRT" for o in ops)

    w1 = ts[fcs[0]["in"][1]]["data"]  # [H, 1536]
    b1 = ts[fcs[0]["in"][2]]["data"]  # [H]
    w2 = ts[fcs[1]["in"][1]]["data"]  # [H, H]
    b2 = ts[fcs[1]["in"][2]]["data"]  # [H]
    w3 = ts[fcs[2]["in"][1]]["data"]  # [1, H]
    b3 = ts[fcs[2]["in"][2]]["data"]  # [1]
    hidden = int(w1.shape[0])
    in_dim = int(w1.shape[1])

    pfx = f"oww.{name}"
    w.add_u32(f"{pfx}.in_dim", in_dim)
    w.add_u32(f"{pfx}.hidden", hidden)
    w.add_bool(f"{pfx}.has_ln", has_ln)
    w.add_tensor(f"{pfx}.fc1.weight", w1)
    w.add_tensor(f"{pfx}.fc1.bias", b1)
    w.add_tensor(f"{pfx}.fc2.weight", w2)
    w.add_tensor(f"{pfx}.fc2.bias", b2)
    w.add_tensor(f"{pfx}.fc3.weight", w3)
    w.add_tensor(f"{pfx}.fc3.bias", b3)

    if has_ln:
        # Locate LayerNorm gamma/beta: MUL(normed, gamma) -> ADD(scaled, beta) after fc1 and fc2
        muls_1d = [o for o in ops if o["op"] == "MUL" and len(o["in"]) == 2 and ts[o["in"][1]]["data"] is not None and ts[o["in"][1]]["data"].shape == (hidden,)]
        adds_1d = [o for o in ops if o["op"] == "ADD" and len(o["in"]) == 2 and ts[o["in"][1]]["data"] is not None and ts[o["in"][1]]["data"].shape == (hidden,)]
        assert len(muls_1d) == 2 and len(adds_1d) == 2, f"{name}: unexpected LN gamma/beta count"
        w.add_tensor(f"{pfx}.ln1.weight", ts[muls_1d[0]["in"][1]]["data"])
        w.add_tensor(f"{pfx}.ln1.bias", ts[adds_1d[0]["in"][1]]["data"])
        w.add_tensor(f"{pfx}.ln2.weight", ts[muls_1d[1]["in"][1]]["data"])
        w.add_tensor(f"{pfx}.ln2.bias", ts[adds_1d[1]["in"][1]]["data"])

    # Optional stage-2 verifier subgraph (e.g. hey_jarvis IF p1 >= 0.5 -> 64-unit LN MLP)
    if_ops = [o for o in ops if o["op"] == "IF"]
    if if_ops:
        if_in = if_ops[0]["in"]
        # [cond, x, w1, b1, ln1_w, ln1_b, w2, b2, ln2_w, ln2_b, w3, b3, p1]
        sw1 = ts[if_in[2]]["data"]
        sb1 = ts[if_in[3]]["data"]
        sln1w = ts[if_in[4]]["data"]
        sln1b = ts[if_in[5]]["data"]
        sw2 = ts[if_in[6]]["data"]
        sb2 = ts[if_in[7]]["data"]
        sln2w = ts[if_in[8]]["data"]
        sln2b = ts[if_in[9]]["data"]
        sw3 = ts[if_in[10]]["data"]
        sb3 = ts[if_in[11]]["data"]
        # Threshold scalar from GREATER_EQUAL op
        ge_ops = [o for o in ops if o["op"] == "GREATER_EQUAL"]
        thresh = float(ts[ge_ops[0]["in"][1]]["data"].item()) if ge_ops else 0.5
        w.add_bool(f"{pfx}.has_stage2", True)
        w.add_u32(f"{pfx}.stage2_hidden", int(sw1.shape[0]))
        w.add_f32(f"{pfx}.stage2_thresh", thresh)
        w.add_tensor(f"{pfx}.s2.fc1.weight", sw1)
        w.add_tensor(f"{pfx}.s2.fc1.bias", sb1)
        w.add_tensor(f"{pfx}.s2.ln1.weight", sln1w)
        w.add_tensor(f"{pfx}.s2.ln1.bias", sln1b)
        w.add_tensor(f"{pfx}.s2.fc2.weight", sw2)
        w.add_tensor(f"{pfx}.s2.fc2.bias", sb2)
        w.add_tensor(f"{pfx}.s2.ln2.weight", sln2w)
        w.add_tensor(f"{pfx}.s2.ln2.bias", sln2b)
        w.add_tensor(f"{pfx}.s2.fc3.weight", sw3)
        w.add_tensor(f"{pfx}.s2.fc3.bias", sb3)
    else:
        w.add_bool(f"{pfx}.has_stage2", False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert openWakeWord TFLite models to one self-contained GGUF")
    parser.add_argument("--models-dir", type=Path, required=True, help="Directory containing melspectrogram.tflite, embedding_model.tflite, and wakeword *.tflite")
    parser.add_argument("--out", type=Path, required=True, help="Output GGUF file path")
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of wakeword model stems (default: all classifiers in --models-dir)")
    args = parser.parse_args()

    w = GgufWriter()
    w.add_str("general.architecture", "openwakeword")
    w.add_str("general.name", "ArifiLabs openWakeWord Native GGUF Bundle")

    # 1. Melspectrogram model
    mel_sgs, _ = load_tflite(args.models_dir / "melspectrogram.tflite")
    mel_ts = mel_sgs[0]["tensors"]
    mel_convs = [o for o in mel_sgs[0]["ops"] if o["op"] == "CONV_2D"]
    assert len(mel_convs) == 2
    c0 = mel_ts[mel_convs[0]["in"][1]]["data"].reshape(257, 512)
    c1 = mel_ts[mel_convs[1]["in"][1]]["data"].reshape(257, 512)
    # Row 0 of the cosine STFT kernel is the exact 512-sample analysis window (sin(0) == 0).
    stft_win = c1[0] if float(np.max(np.abs(c1[0]))) > float(np.max(np.abs(c0[0]))) else c0[0]
    bmm = [o for o in mel_sgs[0]["ops"] if o["op"] == "BATCH_MATMUL"][0]
    mel_fb = mel_ts[bmm["in"][1]]["data"].reshape(257, 32)
    w.add_tensor("mel.stft_window", stft_win)
    w.add_tensor("mel.filterbank", mel_fb)

    # 2. Embedding model (20 sequential Conv2D layers)
    emb_sgs, _ = load_tflite(args.models_dir / "embedding_model.tflite")
    emb_ts = emb_sgs[0]["tensors"]
    emb_convs = [o for o in emb_sgs[0]["ops"] if o["op"] == "CONV_2D"]
    assert len(emb_convs) == 20, f"Expected 20 Conv2D ops in embedding_model, got {len(emb_convs)}"
    for idx, conv in enumerate(emb_convs):
        cw = emb_ts[conv["in"][1]]["data"]  # [Cout, Kh, Kw, Cin]
        cb = emb_ts[conv["in"][2]]["data"]  # [Cout]
        w.add_tensor(f"emb.conv.{idx}.weight", cw)
        w.add_tensor(f"emb.conv.{idx}.bias", cb)

    # 3. Wake-word classifiers
    skip = {"melspectrogram", "embedding_model"}
    candidates = sorted(p for p in args.models_dir.glob("*.tflite") if p.stem not in skip)
    if args.models:
        want = set(args.models)
        candidates = [p for p in candidates if p.stem in want]
    assert candidates, f"No wakeword classifier .tflite files found in {args.models_dir}"

    model_names = []
    for p in candidates:
        extract_classifier(p, p.stem, w)
        model_names.append(p.stem)
    w.add_str_array("oww.models", model_names)

    w.write(args.out)
    print(f"Wrote {args.out} ({args.out.stat().st_size / (1024*1024):.2f} MiB) with {len(model_names)} wake words: {model_names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
