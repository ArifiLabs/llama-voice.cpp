#!/usr/bin/env python3
"""Offline converter: pack a Two-Tower Sidechat model (ModernBERT/ettin-32m ONNX + tokenizer.json
+ config.json) into ONE self-contained GGUF bundle for llama-voice.cpp (zero Python / ONNX Runtime).

Example:
    python3 tools/convert_sidechat_to_gguf.py \
        --model-dir /path/to/sidechat/agent-1x \
        --out models/sidechat.gguf
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8


# ---- Minimal zero-dependency ONNX protobuf reader ----
def _read_varint(b: bytes, p: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        c = b[p]
        p += 1
        val |= (c & 0x7F) << shift
        if not (c & 0x80):
            return val, p
        shift += 7


def _iter_fields(b: bytes, start: int = 0, end: int | None = None):
    if end is None:
        end = len(b)
    p = start
    while p < end:
        tag, p = _read_varint(b, p)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, p = _read_varint(b, p)
            yield fn, wt, v
        elif wt == 1:
            yield fn, wt, b[p : p + 8]
            p += 8
        elif wt == 2:
            ln, p = _read_varint(b, p)
            yield fn, wt, (p, p + ln)
            p += ln
        elif wt == 5:
            yield fn, wt, b[p : p + 4]
            p += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")


def _decode_onnx_tensor(dims: list[int], dt: int, raw: bytes, fdata: list[float], idata: list[int]) -> np.ndarray:
    dt_map = {1: np.float32, 2: np.uint8, 3: np.int8, 6: np.int32, 7: np.int64, 10: np.float16}
    np_dt = dt_map.get(dt, np.float32)
    if raw:
        arr = np.frombuffer(raw, dtype=np_dt).copy()
    elif fdata:
        arr = np.array(fdata, dtype=np.float32)
    elif idata:
        arr = np.array(idata, dtype=np_dt)
    else:
        arr = np.zeros(int(np.prod(dims)) if dims else 1, dtype=np_dt)
    if dims:
        arr = arr.reshape(dims)
    return arr


def load_onnx(path: Path) -> tuple[list[dict], dict[str, np.ndarray]]:
    b = path.read_bytes()
    graph_span = next(v for fn, wt, v in _iter_fields(b) if fn == 7 and wt == 2)
    nodes: list[dict] = []
    inits: dict[str, np.ndarray] = {}

    for fn, wt, v in _iter_fields(b, *graph_span):
        if fn == 1 and wt == 2:
            op = name = ""
            ins: list[str] = []
            outs: list[str] = []
            for nfn, nwt, nv in _iter_fields(b, *v):
                if nfn == 1 and nwt == 2:
                    ins.append(b[nv[0] : nv[1]].decode("utf-8"))
                elif nfn == 2 and nwt == 2:
                    outs.append(b[nv[0] : nv[1]].decode("utf-8"))
                elif nfn == 3 and nwt == 2:
                    name = b[nv[0] : nv[1]].decode("utf-8")
                elif nfn == 4 and nwt == 2:
                    op = b[nv[0] : nv[1]].decode("utf-8")
            nodes.append({"op": op, "name": name, "in": ins, "out": outs})
        elif fn == 5 and wt == 2:
            dims: list[int] = []
            dt = 0
            name = ""
            raw = b""
            fdata: list[float] = []
            idata: list[int] = []
            for tfn, twt, tv in _iter_fields(b, *v):
                if tfn == 1 and twt == 0:
                    dims.append(tv)
                elif tfn == 1 and twt == 2:
                    q, qe = tv
                    while q < qe:
                        dv, q = _read_varint(b, q)
                        dims.append(dv)
                elif tfn == 2 and twt == 0:
                    dt = tv
                elif tfn == 4 and twt == 2:
                    raw = b[tv[0] : tv[1]]
                elif tfn == 4 and twt == 5:
                    fdata.append(struct.unpack("<f", tv)[0])
                elif tfn == 5 and twt == 0:
                    idata.append(tv)
                elif tfn == 8 and twt == 2:
                    name = b[tv[0] : tv[1]].decode("utf-8")
                elif tfn == 9 and twt == 2:
                    raw = b[tv[0] : tv[1]]
            inits[name] = _decode_onnx_tensor(dims, dt, raw, fdata, idata)
    return nodes, inits


def dequant_linear_weight(nodes: list[dict], inits: dict[str, np.ndarray], node_name_substr: str) -> np.ndarray:
    """Extract linear weight for a node as float32 [out_features, in_features] (GGML layout)."""
    for n in nodes:
        if node_name_substr in n["name"] and n["op"] == "MatMulInteger":
            w_name = n["in"][1]
            zp_name = n["in"][3] if len(n["in"]) > 3 else ""
            scale_name = w_name.replace("_quantized", "_scale")
            w_q = inits[w_name].astype(np.float32)  # [K, N]
            zp = inits[zp_name].astype(np.float32) if zp_name in inits else 0.0
            sc = inits[scale_name].astype(np.float32)
            if sc.ndim == 1 and sc.size == w_q.shape[1]:
                sc = sc[None, :]
            if isinstance(zp, np.ndarray) and zp.ndim == 1 and zp.size == w_q.shape[1]:
                zp = zp[None, :]
            w_f32 = (w_q - zp) * sc  # [K, N]
            return np.ascontiguousarray(w_f32.T, dtype=np.float32)  # [N, K]
        if node_name_substr in n["name"] and n["op"] == "MatMul":
            w_name = n["in"][1]
            if w_name in inits:
                w_f32 = inits[w_name].astype(np.float32)  # [K, N]
                return np.ascontiguousarray(w_f32.T, dtype=np.float32)  # [N, K]
    raise KeyError(f"Could not find weight for node matching {node_name_substr!r}")


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Quantize a contiguous float32 array (inner dim multiple of 32) to exact GGML Q8_0."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    assert a.shape[-1] % 32 == 0, f"Q8_0 requires ne[0] % 32 == 0, got {a.shape}"
    blocks = a.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales = (amax / 127.0).astype(np.float16)
    sc_f32 = scales.astype(np.float32)
    inv = np.where(sc_f32 != 0.0, 1.0 / sc_f32, 0.0)
    qs = np.clip(np.round(blocks * inv[:, None]), -127, 127).astype(np.int8)
    # Pack each block as [2 bytes fp16 scale][32 bytes int8 qs] = 34 bytes
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


class GgufWriter:
    def __init__(self) -> None:
        self.kvs: list[tuple[str, int, object]] = []
        self.tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_str(self, k: str, v: str) -> None:
        self.kvs.append((k, GGUF_TYPE_STRING, v))

    def add_u32(self, k: str, v: int) -> None:
        self.kvs.append((k, GGUF_TYPE_UINT32, int(v)))

    def add_f32(self, k: str, v: float) -> None:
        self.kvs.append((k, GGUF_TYPE_FLOAT32, float(v)))

    def add_str_array(self, k: str, vals: list[str]) -> None:
        self.kvs.append((k, GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, list(vals))))

    def add_tensor_f32(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        self.tensors.append((name, a.shape, GGML_TYPE_F32, a.tobytes()))

    def add_tensor_q8_0(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        self.tensors.append((name, a.shape, GGML_TYPE_Q8_0, quantize_q8_0(a)))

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
            elif vtype == GGUF_TYPE_ARRAY:
                et, items = val
                buf += struct.pack("<IQ", et, len(items))
                for it in items:
                    buf += self._pack_str(it)

        offset = 0
        for name, shape, gtype, raw in self.tensors:
            dims = list(reversed(shape))
            buf += self._pack_str(name)
            buf += struct.pack("<I", len(dims))
            for d in dims:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<IQ", gtype, offset)
            offset += ((len(raw) + align - 1) // align) * align

        pad = (align - (len(buf) % align)) % align
        buf += b"\x00" * pad

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(buf)
            for _, _, _, raw in self.tensors:
                f.write(raw)
                tpad = (align - (len(raw) % align)) % align
                if tpad:
                    f.write(b"\x00" * tpad)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert Sidechat Two-Tower ONNX model to one self-contained GGUF")
    parser.add_argument("--model-dir", type=Path, required=True, help="Directory with line-int8.onnx (or line.onnx), config.json, tokenizer.json")
    parser.add_argument("--out", type=Path, required=True, help="Output GGUF file path")
    parser.add_argument("--f32-enc", action="store_true", help="Store encoder weights as F32 instead of Q8_0")
    args = parser.parse_args()

    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    tok = json.loads((args.model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    onnx_path = args.model_dir / "line-int8.onnx"
    if not onnx_path.exists():
        onnx_path = args.model_dir / "line.onnx"
    nodes, inits = load_onnx(onnx_path)

    # Detect dimensions directly from weights
    emb = inits["m.enc.embeddings.tok_embeddings.weight"].astype(np.float32)  # [V, D]
    vocab_padded, d_model = int(emb.shape[0]), int(emb.shape[1])
    n_layers = len({int(k.split("layers.")[1].split(".")[0]) for k in inits if "layers." in k})
    w_wi0 = dequant_linear_weight(nodes, inits, "/enc/layers.0/mlp/Wi/MatMul")
    ffn_dim = int(w_wi0.shape[0]) // 2

    w = GgufWriter()
    w.add_str("general.architecture", "sidechat")
    w.add_str("general.name", cfg.get("run_id", "sidechat-twotower"))
    w.add_u32("sidechat.vocab_size", vocab_padded)
    w.add_u32("sidechat.d_model", d_model)
    w.add_u32("sidechat.n_layers", n_layers)
    w.add_u32("sidechat.n_heads", d_model // 64)
    w.add_u32("sidechat.head_dim", 64)
    w.add_u32("sidechat.ffn_dim", ffn_dim)
    w.add_u32("sidechat.global_every", 3)
    w.add_u32("sidechat.local_window", 64)
    w.add_f32("sidechat.rope_theta", 160000.0)
    w.add_u32("sidechat.cross_heads", 4)
    w.add_u32("sidechat.cross_head_dim", d_model // 4)
    w.add_u32("sidechat.ctx_len", int(cfg.get("ctx_len", 320)))
    w.add_u32("sidechat.line_len", int(cfg.get("line_len", 96)))
    w.add_u32("sidechat.num_dim", 31)

    temps = cfg.get("temperatures", {})
    w.add_f32("sidechat.temp_intent", float(temps.get("intent", 1.1)))
    w.add_f32("sidechat.temp_respond", float(temps.get("respond", 1.05)))
    w.add_f32("sidechat.temp_unclear", float(temps.get("unclear", 1.15)))

    thresh = cfg.get("thresholds_int8") or cfg.get("thresholds") or {}
    w.add_f32("sidechat.thresh_respond", float(thresh.get("respond", 0.55)))
    w.add_f32("sidechat.thresh_wait", float(thresh.get("wait", 0.45)))
    w.add_f32("sidechat.thresh_open", float(thresh.get("open", 0.60)))

    # Embed HuggingFace ByteLevel BPE tokenizer right inside GGUF!
    vocab_dict: dict[str, int] = dict(tok["model"]["vocab"])
    for at in tok.get("added_tokens", []):
        vocab_dict[at["content"]] = int(at["id"])
    max_tid = max(vocab_dict.values())
    tokens = [""] * (max_tid + 1)
    for k, tid in vocab_dict.items():
        tokens[tid] = k
    merges_raw = tok["model"]["merges"]
    merges = [" ".join(m) if isinstance(m, list) else str(m) for m in merges_raw]
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_str_array("tokenizer.ggml.merges", merges)
    w.add_u32("sidechat.cls_id", int(vocab_dict.get("[CLS]", 50281)))
    w.add_u32("sidechat.sep_id", int(vocab_dict.get("[SEP]", 50282)))
    w.add_u32("sidechat.pad_id", int(vocab_dict.get("[PAD]", 50283)))

    add_enc = w.add_tensor_f32 if args.f32_enc else w.add_tensor_q8_0
    add_enc("enc.tok_emb", emb)
    w.add_tensor_f32("enc.emb_norm.weight", inits["m.enc.embeddings.norm.weight"])
    w.add_tensor_f32("enc.final_norm.weight", inits["m.enc.final_norm.weight"])

    for l in range(n_layers):
        pfx = f"enc.blk.{l}"
        if l > 0:
            w.add_tensor_f32(f"{pfx}.attn_norm.weight", inits[f"m.enc.layers.{l}.attn_norm.weight"])
        w.add_tensor_f32(f"{pfx}.mlp_norm.weight", inits[f"m.enc.layers.{l}.mlp_norm.weight"])
        add_enc(f"{pfx}.attn_qkv.weight", dequant_linear_weight(nodes, inits, f"/enc/layers.{l}/attn/Wqkv/MatMul"))
        add_enc(f"{pfx}.attn_out.weight", dequant_linear_weight(nodes, inits, f"/enc/layers.{l}/attn/Wo/MatMul"))
        add_enc(f"{pfx}.mlp_wi.weight",   dequant_linear_weight(nodes, inits, f"/enc/layers.{l}/mlp/Wi/MatMul"))
        add_enc(f"{pfx}.mlp_wo.weight",   dequant_linear_weight(nodes, inits, f"/enc/layers.{l}/mlp/Wo/MatMul"))

    # Cross-attention + Classifier Head (F32 for maximum precision — only ~2.5 MiB total!)
    w.add_tensor_f32("head.q.weight", dequant_linear_weight(nodes, inits, "/q/MatMul"))
    w.add_tensor_f32("head.q.bias",   inits["m.q.bias"])
    w.add_tensor_f32("head.k.weight", dequant_linear_weight(nodes, inits, "/k/MatMul"))
    w.add_tensor_f32("head.k.bias",   inits["m.k.bias"])
    w.add_tensor_f32("head.v.weight", dequant_linear_weight(nodes, inits, "/v/MatMul"))
    w.add_tensor_f32("head.v.bias",   inits["m.v.bias"])
    w.add_tensor_f32("head.o.weight", dequant_linear_weight(nodes, inits, "/o/MatMul"))
    w.add_tensor_f32("head.o.bias",   inits["m.o.bias"])

    w.add_tensor_f32("head.num.weight", dequant_linear_weight(nodes, inits, "/num/num.0/Gemm"))
    w.add_tensor_f32("head.num.bias",   inits["m.num.0.bias"])
    w.add_tensor_f32("head.mix.weight", dequant_linear_weight(nodes, inits, "/mix/mix.1/Gemm"))
    w.add_tensor_f32("head.mix.bias",   inits["m.mix.1.bias"])
    w.add_tensor_f32("head.intent.weight",  dequant_linear_weight(nodes, inits, "/intent/Gemm"))
    w.add_tensor_f32("head.intent.bias",    inits["m.intent.bias"])
    w.add_tensor_f32("head.respond.weight", dequant_linear_weight(nodes, inits, "/respond/Gemm"))
    w.add_tensor_f32("head.respond.bias",   inits["m.respond.bias"])
    w.add_tensor_f32("head.unclear.weight", dequant_linear_weight(nodes, inits, "/unclear/Gemm"))
    w.add_tensor_f32("head.unclear.bias",   inits["m.unclear.bias"])

    w.write(args.out)
    print(f"Wrote {args.out} ({args.out.stat().st_size / (1024*1024):.2f} MiB) | {n_layers}L d={d_model} ffn={ffn_dim} vocab={len(tokens)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
