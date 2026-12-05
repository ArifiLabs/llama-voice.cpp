#!/usr/bin/env python3
"""Convert Kale-TTS-1-Nano (ONNX + voices + US/GB lexicon & G2P) into one self-contained GGUF.

Zero dependency on the `onnx` Python package (uses a pure wire-format ONNX protobuf parser).
Produces a single self-contained GGUF containing:
  - All neural weights (PL-BERT, Predictor BiLSTMs/F0/N, TextEncoder, Decoder, ConvNeXt Vocos head)
  - All 10 speaker voice embeddings (stripping the unused 5.2 MB Kokoro dummy style tables!)
  - Tokenizer vocabulary + pure-C++20 English frontend (en-us & en-gb lexicons + KG2P neural G2P)
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

# Use sibling gguf-py from ArifiLabs/llama.cpp checkout if not pip-installed
GGUF_PY = Path(__file__).resolve().parents[2] / "llama.cpp" / "source" / "gguf-py"
if GGUF_PY.is_dir() and str(GGUF_PY) not in sys.path:
    sys.path.insert(0, str(GGUF_PY))

import gguf  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal wire-format ONNX ModelProto parser (zero external onnx dependency)
# ---------------------------------------------------------------------------

def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    res, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _read_svarint(buf: bytes, pos: int) -> tuple[int, int]:
    v, pos = _read_varint(buf, pos)
    if v >= (1 << 63):
        v -= 1 << 64
    return v, pos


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


def _parse_tensor(buf: bytes) -> tuple[str, np.ndarray]:
    dims: list[int] = []
    dt = 0
    name = ""
    raw = None
    fvals: list[float] = []
    ivals: list[int] = []
    for fn, wt, v in _iter_fields(buf):
        if fn == 1:
            if wt == 0:
                dims.append(v)
            elif wt == 2:
                p = 0
                while p < len(v):
                    d, p = _read_varint(v, p)
                    dims.append(d)
        elif fn == 2:
            dt = v
        elif fn == 4:
            if wt == 5:
                fvals.append(struct.unpack("<f", v)[0])
            elif wt == 2:
                fvals.extend(struct.unpack(f"<{len(v) // 4}f", v))
        elif fn == 7:
            if wt == 0:
                ivals.append(v - (1 << 64) if v >= (1 << 63) else v)
            elif wt == 2:
                p = 0
                while p < len(v):
                    x, p = _read_svarint(v, p)
                    ivals.append(x)
        elif fn == 8:
            name = v.decode()
        elif fn == 9:
            raw = v

    dt_map = {
        1: np.float32,
        2: np.uint8,
        3: np.int8,
        6: np.int32,
        7: np.int64,
        10: np.float16,
    }
    if raw is not None:
        arr = np.frombuffer(raw, dtype=dt_map[dt]).reshape(dims).copy()
    elif fvals:
        arr = np.array(fvals, dtype=np.float32).reshape(dims)
    elif ivals:
        arr = np.array(ivals, dtype=np.int64).reshape(dims)
    else:
        arr = np.array([], dtype=np.float32)
    return name, arr


def load_onnx_graph(onnx_path: Path):
    raw = onnx_path.read_bytes()
    graph_bytes = next(v for fn, wt, v in _iter_fields(raw) if fn == 7)
    inits: dict[str, np.ndarray] = {}
    nodes: list[tuple[str, str, list[str], list[str], dict]] = []
    for fn, wt, v in _iter_fields(graph_bytes):
        if fn == 1:
            op = ""
            name = ""
            ins: list[str] = []
            outs: list[str] = []
            attrs: dict = {}
            for nfn, nwt, nv in _iter_fields(v):
                if nfn == 1:
                    ins.append(nv.decode())
                elif nfn == 2:
                    outs.append(nv.decode())
                elif nfn == 3:
                    name = nv.decode()
                elif nfn == 4:
                    op = nv.decode()
                elif nfn == 5:
                    aname = ""
                    aval = None
                    for afn, awt, av in _iter_fields(nv):
                        if afn == 1:
                            aname = av.decode()
                        elif afn == 2:
                            aval = struct.unpack("<f", av)[0]
                        elif afn == 3:
                            aval = av - (1 << 64) if av >= (1 << 63) else av
                        elif afn == 4:
                            aval = av.decode(errors="ignore")
                        elif afn == 5:
                            aval = _parse_tensor(av)[1]
                        elif afn == 8:
                            if awt == 0:
                                aval = (aval or []) + [av - (1 << 64) if av >= (1 << 63) else av]
                            elif awt == 2:
                                p = 0
                                lst = []
                                while p < len(av):
                                    x, p = _read_svarint(av, p)
                                    lst.append(x)
                                aval = lst
                    attrs[aname] = aval
            nodes.append((op, name, ins, outs, attrs))
        elif fn == 5:
            tname, arr = _parse_tensor(v)
            inits[tname] = arr
    return inits, nodes


def build_weight_resolver(inits: dict[str, np.ndarray], nodes):
    prod = {}
    for op, name, ins, outs, attrs in nodes:
        for o in outs:
            prod[o] = (op, name, ins, attrs)

    cache: dict[str, np.ndarray] = {}

    def resolve(tensor_name: str) -> np.ndarray:
        if tensor_name in cache:
            return cache[tensor_name]
        if tensor_name in inits:
            arr = inits[tensor_name].astype(np.float32)
            cache[tensor_name] = arr
            return arr
        op, _, ins, attrs = prod[tensor_name]
        if op in ("Cast", "Identity"):
            arr = resolve(ins[0]).astype(np.float32)
        elif op == "Constant":
            arr = attrs["value"].astype(np.float32)
        elif op == "DequantizeLinear":
            q = resolve(ins[0])
            s = resolve(ins[1])
            z = resolve(ins[2]) if len(ins) > 2 and ins[2] else np.zeros_like(s)
            axis = attrs.get("axis", 1)
            if axis < 0:
                axis += q.ndim
            shape = [1] * q.ndim
            if s.ndim == 1:
                shape[axis] = s.shape[0]
                s = s.reshape(shape)
                z = z.reshape(shape)
            arr = (q - z) * s
        else:
            raise ValueError(f"Unexpected op {op} resolving {tensor_name}")
        cache[tensor_name] = arr.astype(np.float32)
        return cache[tensor_name]

    return resolve


def build_compact_lexicon(words_dir: Path, override_name: str = "override.public.tsv") -> bytes:
    """Merge lexicon.tsv + override.public.tsv into clean UTF-8 `word\\tipa\\n` bytes."""
    table: dict[str, str] = {}
    for fname in ("lexicon.tsv", override_name):
        p = words_dir / fname
        if not p.is_file():
            continue
        for raw in p.read_text("utf-8").splitlines():
            if not raw or raw.startswith("#"):
                continue
            tab = raw.find("\t")
            if tab > 0:
                table[raw[:tab]] = raw[tab + 1 :]
    lines = [f"{k}\t{v}" for k, v in sorted(table.items())]
    return ("\n".join(lines) + "\n").encode("utf-8")


def main() -> int:
    data_dir = Path(os.environ.get("LLAMA_VOICE_DATA_DIR", "models"))
    ap = argparse.ArgumentParser(description="Convert Kale-TTS-1-Nano ONNX bundle to GGUF")
    ap.add_argument("--src", type=Path, default=data_dir / "kale-nano")
    ap.add_argument("--out", type=Path, default=Path("models/kale-nano.gguf"))
    ap.add_argument("--wtype", choices=["f16", "f32"], default="f16", help="Weight type for 2D/3D weights")
    args = ap.parse_args()

    onnx_path = args.src / "kale-tts-1-nano.onnx"
    voices_json = json.loads((args.src / "voices.json").read_text("utf-8"))
    tok_json = json.loads((args.src / "tokenizer.json").read_text("utf-8"))

    print(f"Loading ONNX graph from {onnx_path} ...")
    inits, nodes = load_onnx_graph(onnx_path)
    resolve = build_weight_resolver(inits, nodes)
    by_name = {name: (op, ins, outs, attrs) for op, name, ins, outs, attrs in nodes}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.out), arch="kale_tts_nano")

    # Core hyperparameters
    writer.add_name("kale-tts-1-nano")
    writer.add_uint32("kale.sample_rate", 24000)
    writer.add_uint32("kale.hop_length", 300)
    writer.add_uint32("kale.albert_n_layers", 6)
    writer.add_uint32("kale.albert_n_heads", 4)
    writer.add_uint32("kale.albert_d_emb", 128)
    writer.add_uint32("kale.albert_d_model", 256)
    writer.add_uint32("kale.albert_d_ffn", 768)
    writer.add_uint32("kale.d_text", 192)
    writer.add_uint32("kale.lstm_hidden", 96)
    writer.add_uint32("kale.d_prosody", 32)
    writer.add_uint32("kale.d_sound", 16)
    writer.add_uint32("kale.d_head", 160)
    writer.add_uint32("kale.n_convnext", 4)

    # Tokenizer vocab
    vocab: dict[str, int] = tok_json["model"]["vocab"]
    vocab_tokens = list(vocab.keys())
    vocab_ids = [int(vocab[k]) for k in vocab_tokens]
    writer.add_array("kale.vocab.tokens", vocab_tokens)
    writer.add_array("kale.vocab.ids", vocab_ids)

    # Voices metadata + compact voice tensors (dropping unused 5.2 MB style tables!)
    voice_inputs = voices_json["voice_inputs"]
    voices = voices_json["voices"]
    writer.add_array("kale.voices.ids", [v["id"] for v in voices])
    writer.add_array("kale.voices.names", [v.get("name", v["id"]).lower() for v in voices])
    writer.add_array("kale.voices.accents", [v.get("accent", "en-us") for v in voices])
    writer.add_array("kale.voices.aliases", [",".join(v.get("aliases", [])) for v in voices])
    writer.add_array("kale.voices.descriptions", [v.get("description", "") for v in voices])

    def add_f32(gname: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        writer.add_tensor(gname, a, raw_dtype=gguf.GGMLQuantizationType.F32)

    def add_w(gname: str, arr: np.ndarray, force_f32: bool = False):
        if force_f32 or args.wtype == "f32" or arr.ndim <= 1 or arr.size <= 512:
            add_f32(gname, arr)
        else:
            a = np.ascontiguousarray(arr, dtype=np.float16)
            writer.add_tensor(gname, a, raw_dtype=gguf.GGMLQuantizationType.F16)

    def add_mm_w(gname: str, onnx_name: str, force_f32: bool = False):
        # ONNX MatMul x @ W where W is [in, out] -> GGML expects [out, in] (ne0=in, ne1=out)
        w = resolve(onnx_name)
        assert w.ndim == 2, f"{onnx_name} shape {w.shape}"
        add_w(gname, w.T, force_f32=force_f32)

    def add_lstm(prefix: str, node_name: str, force_f32: bool = False):
        op, ins, outs, attrs = by_name[node_name]
        assert op == "LSTM"
        w = resolve(ins[1])  # [2, 384, in_dim]
        r = resolve(ins[2])  # [2, 384, 96]
        b = resolve(ins[3])  # [2, 768] -> Wb [2, 384] + Rb [2, 384]
        b_sum = b[:, :384] + b[:, 384:]
        add_w(f"{prefix}.w", w, force_f32=force_f32)
        add_w(f"{prefix}.r", r, force_f32=force_f32)
        add_f32(f"{prefix}.b", b_sum)

    def add_adain_block(prefix: str, onnx_prefix: str, has_pool: bool, has_conv1x1: bool):
        add_f32(f"{prefix}.norm1.w", resolve(f"{onnx_prefix}.norm1.norm.weight"))
        add_f32(f"{prefix}.norm1.b", resolve(f"{onnx_prefix}.norm1.norm.bias"))
        add_w(f"{prefix}.norm1.fc.w", resolve(f"{onnx_prefix}.norm1.fc.weight"))
        add_f32(f"{prefix}.norm1.fc.b", resolve(f"{onnx_prefix}.norm1.fc.bias"))
        add_w(f"{prefix}.conv1.w", resolve(f"{onnx_prefix}.conv1.weight"))
        add_f32(f"{prefix}.conv1.b", resolve(f"{onnx_prefix}.conv1.bias"))
        add_f32(f"{prefix}.norm2.w", resolve(f"{onnx_prefix}.norm2.norm.weight"))
        add_f32(f"{prefix}.norm2.b", resolve(f"{onnx_prefix}.norm2.norm.bias"))
        add_w(f"{prefix}.norm2.fc.w", resolve(f"{onnx_prefix}.norm2.fc.weight"))
        add_f32(f"{prefix}.norm2.fc.b", resolve(f"{onnx_prefix}.norm2.fc.bias"))
        add_w(f"{prefix}.conv2.w", resolve(f"{onnx_prefix}.conv2.weight"))
        add_f32(f"{prefix}.conv2.b", resolve(f"{onnx_prefix}.conv2.bias"))
        if has_pool:
            add_f32(f"{prefix}.pool.w", resolve(f"{onnx_prefix}.pool.weight"))
            add_f32(f"{prefix}.pool.b", resolve(f"{onnx_prefix}.pool.bias"))
        if has_conv1x1:
            add_w(f"{prefix}.conv1x1.w", resolve(f"{onnx_prefix}.conv1x1.weight"))

    # 0. Voices
    for v in voices:
        vid = v["id"]
        ex = np.fromfile(args.src / f"voices/{vid}.extra.bin", dtype=np.float32)
        o = 0
        feeds = {}
        for vi in voice_inputs:
            n = int(np.prod(vi["dims"]))
            feeds[vi["name"]] = ex[o : o + n].reshape(vi["dims"])
            o += n
        add_f32(f"voice.{vid}.prosody", feeds["voice_prosody"].reshape(-1))
        add_f32(f"voice.{vid}.sound", feeds["voice_sound"].reshape(-1))
        params = np.array(
            [
                float(feeds["voice_pitch_floor"].reshape(-1)[0]),
                float(feeds["voice_clamp_tail"].reshape(-1)[0]),
                float(feeds["voice_clamp_thr"].reshape(-1)[0]),
                float(feeds["voice_unvoice_hz"].reshape(-1)[0]),
            ],
            dtype=np.float32,
        )
        add_f32(f"voice.{vid}.params", params)

    # 1. PL-BERT (ALBERT, 6 shared iterations)
    add_f32("bert.word_emb", resolve("rt.bert.embeddings.word_embeddings.weight"))
    add_f32("bert.pos_emb", resolve("rt.bert.embeddings.position_embeddings.weight"))
    add_f32("bert.type_emb", resolve("rt.bert.embeddings.token_type_embeddings.weight"))
    add_f32("bert.emb_ln.w", resolve("rt.bert.embeddings.LayerNorm.weight"))
    add_f32("bert.emb_ln.b", resolve("rt.bert.embeddings.LayerNorm.bias"))
    add_mm_w("bert.emb_proj.w", by_name["/g/bert/encoder/embedding_hidden_mapping_in/MatMul"][1][1])
    add_f32("bert.emb_proj.b", resolve("rt.bert.encoder.embedding_hidden_mapping_in.bias"))

    apfx = "/g/bert/encoder/albert_layer_groups.0/albert_layers.0"
    rpfx = "rt.bert.encoder.albert_layer_groups.0.albert_layers.0"
    add_mm_w("bert.attn.q.w", by_name[f"{apfx}/attention/query/MatMul"][1][1])
    add_f32("bert.attn.q.b", resolve(f"{rpfx}.attention.query.bias"))
    add_mm_w("bert.attn.k.w", by_name[f"{apfx}/attention/key/MatMul"][1][1])
    add_f32("bert.attn.k.b", resolve(f"{rpfx}.attention.key.bias"))
    add_mm_w("bert.attn.v.w", by_name[f"{apfx}/attention/value/MatMul"][1][1])
    add_f32("bert.attn.v.b", resolve(f"{rpfx}.attention.value.bias"))
    add_mm_w("bert.attn.o.w", by_name[f"{apfx}/attention/dense/MatMul"][1][1])
    add_f32("bert.attn.o.b", resolve(f"{rpfx}.attention.dense.bias"))
    add_f32("bert.attn.ln.w", resolve(f"{rpfx}.attention.LayerNorm.weight"))
    add_f32("bert.attn.ln.b", resolve(f"{rpfx}.attention.LayerNorm.bias"))
    add_mm_w("bert.ffn.up.w", by_name[f"{apfx}/ffn/MatMul"][1][1])
    add_f32("bert.ffn.up.b", resolve(f"{rpfx}.ffn.bias"))
    add_mm_w("bert.ffn.dn.w", by_name[f"{apfx}/ffn_output/MatMul"][1][1])
    add_f32("bert.ffn.dn.b", resolve(f"{rpfx}.ffn_output.bias"))
    add_f32("bert.full_ln.w", resolve(f"{rpfx}.full_layer_layer_norm.weight"))
    add_f32("bert.full_ln.b", resolve(f"{rpfx}.full_layer_layer_norm.bias"))
    add_mm_w("bert.out_proj.w", by_name["/g/bert_encoder/MatMul"][1][1])
    add_f32("bert.out_proj.b", resolve("rt.bert_encoder.bias"))

    # 2. Prosody & Duration Predictor
    add_lstm("pred.te.lstm.0", "/g/lstms.0/LSTM")
    add_w("pred.te.aln.0.fc.w", resolve("rt.predictor.text_encoder.lstms.1.fc.weight"))
    add_f32("pred.te.aln.0.fc.b", resolve("rt.predictor.text_encoder.lstms.1.fc.bias"))
    add_lstm("pred.te.lstm.1", "/g/lstms.2/LSTM")
    add_w("pred.te.aln.1.fc.w", resolve("rt.predictor.text_encoder.lstms.3.fc.weight"))
    add_f32("pred.te.aln.1.fc.b", resolve("rt.predictor.text_encoder.lstms.3.fc.bias"))
    add_lstm("pred.te.lstm.2", "/g/lstms.4/LSTM")
    add_w("pred.te.aln.2.fc.w", resolve("rt.predictor.text_encoder.lstms.5.fc.weight"))
    add_f32("pred.te.aln.2.fc.b", resolve("rt.predictor.text_encoder.lstms.5.fc.bias"))

    add_lstm("pred.dur_lstm", "/g/lstm/LSTM")
    add_mm_w("pred.dur_proj.w", by_name["/g/duration_proj/linear_layer/MatMul"][1][1])
    add_f32("pred.dur_proj.b", resolve("rt.predictor.duration_proj.linear_layer.bias"))
    add_lstm("pred.shared_lstm", "/g/shared/LSTM")

    add_adain_block("pred.f0.0", "rt.predictor.F0.0", has_pool=False, has_conv1x1=False)
    add_adain_block("pred.f0.1", "rt.predictor.F0.1", has_pool=True, has_conv1x1=True)
    add_adain_block("pred.f0.2", "rt.predictor.F0.2", has_pool=False, has_conv1x1=False)
    add_f32("pred.f0_proj.w", resolve("rt.predictor.F0_proj.weight"))
    add_f32("pred.f0_proj.b", resolve("rt.predictor.F0_proj.bias"))

    add_adain_block("pred.n.0", "rt.predictor.N.0", has_pool=False, has_conv1x1=False)
    add_adain_block("pred.n.1", "rt.predictor.N.1", has_pool=True, has_conv1x1=True)
    add_adain_block("pred.n.2", "rt.predictor.N.2", has_pool=False, has_conv1x1=False)
    add_f32("pred.n_proj.w", resolve("rt.predictor.N_proj.weight"))
    add_f32("pred.n_proj.b", resolve("rt.predictor.N_proj.bias"))

    # 3. Acoustic Text Encoder
    add_w("te.emb", resolve("ra.te.embedding.weight"))
    for i in range(3):
        add_w(f"te.cnn.{i}.conv.w", resolve(f"ra.te.cnn.{i}.0.weight"))
        add_f32(f"te.cnn.{i}.conv.b", resolve(f"ra.te.cnn.{i}.0.bias"))
        add_f32(f"te.cnn.{i}.ln.w", resolve(f"ra.te.cnn.{i}.1.gamma"))
        add_f32(f"te.cnn.{i}.ln.b", resolve(f"ra.te.cnn.{i}.1.beta"))
    add_lstm("te.lstm", "/g/lstm_1/LSTM")

    # 4. Acoustic Decoder
    add_f32("dec.f0_conv.w", resolve("ra.dec.F0_conv.weight"))
    add_f32("dec.f0_conv.b", resolve("ra.dec.F0_conv.bias"))
    add_f32("dec.n_conv.w", resolve("ra.dec.N_conv.weight"))
    add_f32("dec.n_conv.b", resolve("ra.dec.N_conv.bias"))
    add_adain_block("dec.encode", "ra.dec.encode", has_pool=False, has_conv1x1=True)
    add_w("dec.asr_res.w", resolve("ra.dec.asr_res.0.weight"))
    add_f32("dec.asr_res.b", resolve("ra.dec.asr_res.0.bias"))
    add_adain_block("dec.blk.0", "ra.dec.decode.0", has_pool=False, has_conv1x1=True)
    add_adain_block("dec.blk.1", "ra.dec.decode.1", has_pool=False, has_conv1x1=True)
    add_adain_block("dec.blk.2", "ra.dec.decode.2", has_pool=False, has_conv1x1=True)
    add_adain_block("dec.blk.3", "ra.dec.decode.3", has_pool=True, has_conv1x1=True)

    # 5. Vocos ConvNeXt + Harmonic-Noise iSTFT Head
    add_w("head.inp.w", resolve("ra.dec.head.inp.weight"))
    add_f32("head.inp.b", resolve("ra.dec.head.inp.bias"))
    add_f32("head.norm0.w", resolve("ra.dec.head.norm0.weight"))
    add_f32("head.norm0.b", resolve("ra.dec.head.norm0.bias"))
    for i in range(4):
        add_f32(f"head.blk.{i}.dw.w", resolve(f"ra.dec.head.blocks.{i}.dw.weight"))
        add_f32(f"head.blk.{i}.dw.b", resolve(f"ra.dec.head.blocks.{i}.dw.bias"))
        add_f32(f"head.blk.{i}.norm.w", resolve(f"ra.dec.head.blocks.{i}.norm.weight"))
        add_f32(f"head.blk.{i}.norm.b", resolve(f"ra.dec.head.blocks.{i}.norm.bias"))
        add_mm_w(f"head.blk.{i}.pw1.w", by_name[f"/g/head/blocks.{i}/pw1/MatMul"][1][1])
        add_f32(f"head.blk.{i}.pw1.b", resolve(f"ra.dec.head.blocks.{i}.pw1.bias"))
        add_mm_w(f"head.blk.{i}.pw2.w", by_name[f"/g/head/blocks.{i}/pw2/MatMul"][1][1])
        add_f32(f"head.blk.{i}.pw2.b", resolve(f"ra.dec.head.blocks.{i}.pw2.bias"))
        add_f32(f"head.blk.{i}.gamma", resolve(f"ra.dec.head.blocks.{i}.gamma"))
    add_f32("head.norm1.w", resolve("ra.dec.head.norm1.weight"))
    add_f32("head.norm1.b", resolve("ra.dec.head.norm1.bias"))
    add_mm_w("head.out.w", by_name["/g/head/out/MatMul"][1][1])
    add_f32("head.out.b", resolve("ra.dec.head.out.bias"))
    add_mm_w("head.out_b.w", by_name["/g/head/out_b/MatMul"][1][1])
    add_f32("head.out_b.b", resolve("ra.dec.head.out_b.bias"))
    add_mm_w("head.mel_main", by_name["/g/head/MatMul"][1][1], force_f32=True)    # [301, 80]
    add_mm_w("head.mel_sb", by_name["/g/head/MatMul_1"][1][1], force_f32=True)    # [76, 24]
    add_f32("head.fr", resolve("head.fr_16").reshape(-1))                          # [301]

    # 6. Pure-C++20 English Frontend Assets (US + GB lexicons + KG2P neural G2P)
    words_dir = args.src / "frontend/words"
    us_lex = build_compact_lexicon(words_dir)
    gb_lex = build_compact_lexicon(words_dir / "en-gb")
    us_g2p = (words_dir / "g2p.bin").read_bytes()
    gb_g2p = (words_dir / "en-gb/g2p.bin").read_bytes()
    writer.add_tensor("frontend.us.lexicon", np.frombuffer(us_lex, dtype=np.uint8), raw_dtype=gguf.GGMLQuantizationType.I8)
    writer.add_tensor("frontend.gb.lexicon", np.frombuffer(gb_lex, dtype=np.uint8), raw_dtype=gguf.GGMLQuantizationType.I8)
    writer.add_tensor("frontend.us.g2p", np.frombuffer(us_g2p, dtype=np.uint8), raw_dtype=gguf.GGMLQuantizationType.I8)
    writer.add_tensor("frontend.gb.g2p", np.frombuffer(gb_g2p, dtype=np.uint8), raw_dtype=gguf.GGMLQuantizationType.I8)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    sz_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Wrote {args.out} ({sz_mb:.2f} MiB, wtype={args.wtype})")
    print(f"  Embedded frontend: us_lex={len(us_lex)/1024:.0f} KB, gb_lex={len(gb_lex)/1024:.0f} KB, "
          f"us_g2p={len(us_g2p)/1024:.0f} KB, gb_g2p={len(gb_g2p)/1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
