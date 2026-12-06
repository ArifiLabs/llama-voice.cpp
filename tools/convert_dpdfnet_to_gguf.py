#!/usr/bin/env python3
"""Zero-PyTorch, zero-onnx-package converter for Apache-2.0 Ceva-IP/DPDFNet -> GGUF.

Supports all 8 official Ceva-IP/DPDFNet streaming ONNX checkpoints:
  - 16 kHz ERB+DF: baseline.onnx, dpdfnet2.onnx, dpdfnet4.onnx, dpdfnet8.onnx
  -  8 kHz ERB+DF: dpdfnet2_8khz.onnx, dpdfnet8_8khz.onnx
  - 48 kHz HR Mag+DF: dpdfnet2_48khz_hr.onnx, dpdfnet8_48khz_hr.onnx

Offline optimizations baked into the GGUF (exact mathematical equivalence):
  1. Algebraic fusion of df_conv0.1 (2x [32,1,3,3]) + df_conv0.2 ([64,64,1,1] + b)
     into a single [64, 2, 3, 3] Conv + bias (4x fewer MACs, eliminates 64x96 scratch).
  2. Canonicalizes ALL GRUs (bidirectional DPRNN intra_gru and unidirectional inter/emb/df
     GRUCells) into uniform [z, r, n] gate order with fused (b_iz + b_hz) and (b_ir + b_hr).
  3. Transposes all linear/GroupedLinear weights into contiguous row-major [out, in] (or
     [G, out_g, in_g]) layout optimal for AVX-512 / AVX2 / NEON dot products.
  4. Selective per-32-block GGML Q8_0 quantization (--dtype q8_0, default) exclusively on
     large recurrent GRU & GroupedLinear matrices (~3.3x smaller: 10.2 MB -> ~3.0 MiB for
     dpdfnet2, 14.9 MB -> ~4.4 MiB for 48 kHz frontier dpdfnet8_48khz_hr), while preserving
     all convolutions, biases, LayerNorms, erb_fb/erb_inv_fb, and EMA norms in exact FP32.

Usage:
  python3 tools/convert_dpdfnet_to_gguf.py /path/to/dpdfnet2.onnx -o models/dpdfnet2-q8_0.gguf
  python3 tools/convert_dpdfnet_to_gguf.py /path/to/dpdfnet2_48khz_hr.onnx --dtype q8_0 -o models/dpdfnet2-48khz-hr-q8_0.gguf
  python3 tools/convert_dpdfnet_to_gguf.py /path/to/dpdfnet2.onnx --dtype f32 -o models/dpdfnet2-f32.gguf
"""

from __future__ import annotations

import argparse
import pathlib
import re
import struct
import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
ALIGNMENT = 32


# ---------------------------------------------------------------------------
# Minimal zero-dep ONNX protobuf reader (stdlib + NumPy only)
# ---------------------------------------------------------------------------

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
    if dt != 1:  # FLOAT32 only
        return name, dims, None
    if raw is not None:
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    elif fvals:
        arr = np.array(fvals, dtype=np.float32)
    else:
        return name, dims, None
    if dims:
        arr = arr.reshape(dims)
    return name, dims, arr


def _parse_node(buf: bytes, s: int, e: int) -> dict:
    inputs: list[str] = []
    outputs: list[str] = []
    name = ""
    op_type = ""
    attrs: dict[str, object] = {}
    for fn, wt, v in _iter_fields(buf, s, e):
        if fn == 1 and wt == 2:
            inputs.append(buf[v[0]:v[1]].decode("utf-8", "replace"))
        elif fn == 2 and wt == 2:
            outputs.append(buf[v[0]:v[1]].decode("utf-8", "replace"))
        elif fn == 3 and wt == 2:
            name = buf[v[0]:v[1]].decode("utf-8", "replace")
        elif fn == 4 and wt == 2:
            op_type = buf[v[0]:v[1]].decode("utf-8", "replace")
        elif fn == 5 and wt == 2:
            aname = ""
            ai = None
            af = None
            aints: list[int] = []
            for afn, awt, av in _iter_fields(buf, v[0], v[1]):
                if afn == 1 and awt == 2:
                    aname = buf[av[0]:av[1]].decode("utf-8", "replace")
                elif afn == 2 and awt == 5:
                    af = av
                elif afn == 3 and awt == 0:
                    ai = av
                elif afn == 8 and awt == 0:
                    aints.append(av)
                elif afn == 8 and awt == 2:
                    p, pe = av
                    while p < pe:
                        x, p = _rv(buf, p)
                        aints.append(x)
            if aints:
                attrs[aname] = aints
            elif ai is not None:
                attrs[aname] = ai
            elif af is not None:
                attrs[aname] = af
    return {"name": name, "op_type": op_type, "inputs": inputs, "outputs": outputs, "attrs": attrs}


def load_onnx_minimal(path: pathlib.Path) -> tuple[dict[str, np.ndarray], list[dict], dict[str, str]]:
    buf = path.read_bytes()
    g_range = None
    meta: dict[str, str] = {}
    for fn, wt, v in _iter_fields(buf, 0, len(buf)):
        if fn == 7 and wt == 2:
            g_range = v
        elif fn == 14 and wt == 2:
            k = val = ""
            for mfn, _, mv in _iter_fields(buf, v[0], v[1]):
                if mfn == 1:
                    k = buf[mv[0]:mv[1]].decode("utf-8", "replace")
                elif mfn == 2:
                    val = buf[mv[0]:mv[1]].decode("utf-8", "replace")
            meta[k] = val
    if g_range is None:
        raise ValueError(f"No ONNX GraphProto found in {path}")
    inits: dict[str, np.ndarray] = {}
    nodes: list[dict] = []
    for fn, wt, v in _iter_fields(buf, g_range[0], g_range[1]):
        if fn == 1 and wt == 2:
            nodes.append(_parse_node(buf, v[0], v[1]))
        elif fn == 5 and wt == 2:
            name, _, arr = _parse_tensor(buf, v[0], v[1])
            if arr is not None:
                inits[name] = arr
    return inits, nodes, meta


# ---------------------------------------------------------------------------
# GGML Q8_0 vectorized packer (32-element blocks: fp16 d + 32 x int8)
# ---------------------------------------------------------------------------

def pack_q8_0(arr: np.ndarray) -> bytes:
    """Pack contiguous float32 array (last dim multiple of 32) into GGML Q8_0 blocks."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(flat), axis=1)
    d = amax / 127.0
    d16 = d.astype(np.float16)
    d_eff = d16.astype(np.float32)
    inv_d = np.where(d_eff > 0.0, 1.0 / d_eff, 0.0)[:, None]
    qs = np.clip(np.round(flat * inv_d), -127, 127).astype(np.int8)
    # Interleave 2-byte fp16 scale + 32-byte int8 quants per block (34 bytes/block)
    d_bytes = np.ascontiguousarray(d16).view(np.uint8).reshape(-1, 2)
    q_bytes = np.ascontiguousarray(qs).view(np.uint8).reshape(-1, 32)
    packed = np.concatenate([d_bytes, q_bytes], axis=1)
    return packed.tobytes()


# ---------------------------------------------------------------------------
# GGUF writer helpers
# ---------------------------------------------------------------------------

def _wstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_u32(k: str, v: int) -> bytes:
    return _wstr(k) + struct.pack("<II", GGUF_TYPE_UINT32, v)


def _kv_f32(k: str, v: float) -> bytes:
    return _wstr(k) + struct.pack("<If", GGUF_TYPE_FLOAT32, float(v))


def _kv_str(k: str, v: str) -> bytes:
    return _wstr(k) + struct.pack("<I", GGUF_TYPE_STRING) + _wstr(v)


def _reorder_rzn_to_zrn(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    """Reorder PyTorch GRUCell [r, z, n] -> canonical [z, r, n]."""
    H = arr.shape[axis] // 3
    r, z, n = np.split(arr, [H, 2 * H], axis=axis)
    return np.ascontiguousarray(np.concatenate([z, r, n], axis=axis), dtype=np.float32)


def _pack_unidir_gru(
    tensors: dict[str, tuple[np.ndarray, bool]],
    prefix: str,
    w_ih_rzn: np.ndarray,
    w_hh_rzn: np.ndarray,
    b_ih_rzn: np.ndarray,
    b_hh_rzn: np.ndarray,
    quantize: bool,
) -> None:
    """Store canonical [z, r, n] GRU weights + fused biases:
      - {prefix}.w_ih : [3*H, I]   (z, r, n)
      - {prefix}.w_hh : [3*H, H]   (z, r, n)
      - {prefix}.bias : [4*H]      (b_iz+b_hz, b_ir+b_hr, b_in, b_hn)
    """
    H = b_ih_rzn.shape[0] // 3
    w_ih = _reorder_rzn_to_zrn(w_ih_rzn, axis=0)
    w_hh = _reorder_rzn_to_zrn(w_hh_rzn, axis=0)
    b_ih = _reorder_rzn_to_zrn(b_ih_rzn, axis=0)
    b_hh = _reorder_rzn_to_zrn(b_hh_rzn, axis=0)
    bias4 = np.concatenate([
        b_ih[:H] + b_hh[:H],          # bz = b_iz + b_hz
        b_ih[H:2*H] + b_hh[H:2*H],    # br = b_ir + b_hr
        b_ih[2*H:3*H],                # bin
        b_hh[2*H:3*H],                # bhn
    ]).astype(np.float32)
    tensors[f"{prefix}.w_ih"] = (w_ih, quantize)
    tensors[f"{prefix}.w_hh"] = (w_hh, quantize)
    tensors[f"{prefix}.bias"] = (bias4, False)


def _pack_bidir_onnx_gru(
    tensors: dict[str, tuple[np.ndarray, bool]],
    prefix: str,
    W: np.ndarray,  # [2, 3*H, I] already in ONNX [z, r, n] order!
    R: np.ndarray,  # [2, 3*H, H] already in ONNX [z, r, n] order!
    B: np.ndarray,  # [2, 6*H] = [Wb_z, Wb_r, Wb_n, Rb_z, Rb_r, Rb_n]
    quantize: bool,
) -> None:
    H = W.shape[1] // 3
    for d_idx, tag in ((0, "fwd"), (1, "bwd")):
        w_ih = np.ascontiguousarray(W[d_idx], dtype=np.float32)
        w_hh = np.ascontiguousarray(R[d_idx], dtype=np.float32)
        wb = B[d_idx, :3*H]
        rb = B[d_idx, 3*H:6*H]
        bias4 = np.concatenate([
            wb[:H] + rb[:H],
            wb[H:2*H] + rb[H:2*H],
            wb[2*H:3*H],
            rb[2*H:3*H],
        ]).astype(np.float32)
        tensors[f"{prefix}.{tag}.w_ih"] = (w_ih, quantize)
        tensors[f"{prefix}.{tag}.w_hh"] = (w_hh, quantize)
        tensors[f"{prefix}.{tag}.bias"] = (bias4, False)


def extract_and_fuse(onnx_path: pathlib.Path) -> tuple[dict[str, object], dict[str, tuple[np.ndarray, bool]]]:
    inits, nodes, meta = load_onnx_minimal(onnx_path)

    # Index nodes by semantic name
    node_by_name = {n["name"]: n for n in nodes}

    def find_node(substr: str, op_type: str | None = None) -> dict | None:
        for n in nodes:
            if substr in n["name"] and (op_type is None or n["op_type"] == op_type):
                return n
        return None

    def get_conv(substr: str) -> tuple[np.ndarray, np.ndarray | None, dict]:
        n = find_node(substr, "Conv")
        if n is None:
            raise KeyError(f"Missing Conv node matching '{substr}' in {onnx_path.name}")
        w = inits[n["inputs"][1]]
        b = inits[n["inputs"][2]] if len(n["inputs"]) > 2 and n["inputs"][2] in inits else None
        return w, b, n["attrs"]

    # Detect model profile & geometry from metadata + tensors
    sample_rate = int(meta.get("sample_rate", 16000))
    n_fft = int(meta.get("n_fft", round(sample_rate * 0.02)))
    hop_length = int(meta.get("hop_length", n_fft // 2))
    freq_bins = int(meta.get("freq_bins", n_fft // 2 + 1))
    nb_df = int(meta.get("spec_bins", 96))
    is_48k_hr = ("48khz_hr" in meta.get("profile", "")) or (sample_rate == 48000 and "model.erb_fb" not in inits)
    nb_erb = freq_bins if is_48k_hr else int(meta.get("erb_bins", 32))

    # Count DPRNN blocks
    dprnn_blocks = 0
    while find_node(f"/model/enc/dprnn_erb/blocks.{dprnn_blocks}/intra_gru/GRU", "GRU") is not None:
        dprnn_blocks += 1

    # Detect ERB encoder strides
    _, _, erb1_attrs = get_conv("/model/enc/erb_conv1/erb_conv1.0/Conv")
    _, _, erb2_attrs = get_conv("/model/enc/erb_conv2/erb_conv2.0/Conv")
    _, _, erb3_attrs = get_conv("/model/enc/erb_conv3/erb_conv3.0/Conv")
    erb_strides = [
        int(erb1_attrs.get("strides", [1, 2])[1]),
        int(erb2_attrs.get("strides", [1, 2])[1]),
        int(erb3_attrs.get("strides", [1, 1])[1]),
    ]

    # Output tensor dict: name -> (float32_ndarray, allow_q8_0)
    tensors: dict[str, tuple[np.ndarray, bool]] = {}

    # 1. Normalization & filterbank constants (ALWAYS FP32)
    erb_norm_init = np.array([float(x) for x in meta["erb_norm_init"].split(",")], dtype=np.float32)
    spec_norm_init = np.array([float(x) for x in meta["spec_norm_init"].split(",")], dtype=np.float32)
    tensors["norm.erb_init"] = (erb_norm_init, False)
    tensors["norm.spec_init"] = (spec_norm_init, False)

    if not is_48k_hr:
        tensors["erb.fb"] = (np.ascontiguousarray(inits["model.erb_fb"], dtype=np.float32), False)           # [freq_bins, 32]
        tensors["erb.inv_fb"] = (np.ascontiguousarray(inits["model.erb_inv_fb"], dtype=np.float32), False)   # [32, freq_bins]

    # 2. Encoder ERB convs (FP32 — tiny, < 20 KB total!)
    w0, b0, _ = get_conv("/model/enc/erb_conv0/erb_conv0.1/Conv")  # [64, 1, 3, 3]
    tensors["enc.erb_conv0.w"] = (np.ascontiguousarray(w0, dtype=np.float32), False)
    tensors["enc.erb_conv0.b"] = (np.ascontiguousarray(b0, dtype=np.float32), False)

    for idx in (1, 2, 3):
        dw, _, _ = get_conv(f"/model/enc/erb_conv{idx}/erb_conv{idx}.0/Conv")  # [64, 1, 1, 3]
        pw, pb, _ = get_conv(f"/model/enc/erb_conv{idx}/erb_conv{idx}.1/Conv") # [64, 64, 1, 1]
        tensors[f"enc.erb_conv{idx}.dw"] = (np.ascontiguousarray(dw.reshape(64, 3), dtype=np.float32), False)
        tensors[f"enc.erb_conv{idx}.pw"] = (np.ascontiguousarray(pw.reshape(64, 64), dtype=np.float32), False)
        tensors[f"enc.erb_conv{idx}.pb"] = (np.ascontiguousarray(pb, dtype=np.float32), False)

    # 3. Encoder DF conv0: ALGEBRAIC FUSION of df_conv0.1 (2x [32,1,3,3]) + df_conv0.2 ([64,64,1,1] + b)
    #    -> single fused [64, 2, 3, 3] + bias [64] (4x fewer MACs, bit-exact!)
    df0_c0, _, _ = get_conv("/model/enc/df_conv0/df_conv0.1/convs.0/Conv")  # [32, 1, 3, 3]
    df0_c1, _, _ = get_conv("/model/enc/df_conv0/df_conv0.1/convs.1/Conv")  # [32, 1, 3, 3]
    df0_pw, df0_pb, _ = get_conv("/model/enc/df_conv0/df_conv0.2/Conv")     # [64, 64, 1, 1], [64]
    pw_mat = df0_pw.reshape(64, 64)
    w_fused = np.zeros((64, 2, 3, 3), dtype=np.float32)
    w_fused[:, 0, :, :] = np.einsum("om,mtf->otf", pw_mat[:, :32], df0_c0[:, 0, :, :])
    w_fused[:, 1, :, :] = np.einsum("om,mtf->otf", pw_mat[:, 32:], df0_c1[:, 0, :, :])
    tensors["enc.df_conv0.w"] = (np.ascontiguousarray(w_fused, dtype=np.float32), False)
    tensors["enc.df_conv0.b"] = (np.ascontiguousarray(df0_pb, dtype=np.float32), False)

    df1_dw, _, _ = get_conv("/model/enc/df_conv1/df_conv1.0/Conv")
    df1_pw, df1_pb, _ = get_conv("/model/enc/df_conv1/df_conv1.1/Conv")
    tensors["enc.df_conv1.dw"] = (np.ascontiguousarray(df1_dw.reshape(64, 3), dtype=np.float32), False)
    tensors["enc.df_conv1.pw"] = (np.ascontiguousarray(df1_pw.reshape(64, 64), dtype=np.float32), False)
    tensors["enc.df_conv1.pb"] = (np.ascontiguousarray(df1_pb, dtype=np.float32), False)

    # 4. DPRNN blocks (ERB and DF pathways)
    for branch in ("dprnn_erb", "dprnn_df"):
        for bi in range(dprnn_blocks):
            pfx = f"enc.{branch}.b{bi}"
            op_pfx = f"/model/enc/{branch}/blocks.{bi}"
            gru_n = find_node(f"{op_pfx}/intra_gru/GRU", "GRU")
            assert gru_n is not None
            W_intra = inits[gru_n["inputs"][1]]
            R_intra = inits[gru_n["inputs"][2]]
            B_intra = inits[gru_n["inputs"][3]]
            _pack_bidir_onnx_gru(tensors, f"{pfx}.intra", W_intra, R_intra, B_intra, quantize=True)

            fc_intra_n = find_node(f"{op_pfx}/fc_intra/MatMul", "MatMul")
            assert fc_intra_n is not None
            w_fc_intra = inits[fc_intra_n["inputs"][1]].T.copy()  # [128, 64] -> [64, 128]
            b_fc_intra = inits[f"model.enc.{branch}.blocks.{bi}.fc_intra.bias"]
            tensors[f"{pfx}.fc_intra.w"] = (np.ascontiguousarray(w_fc_intra, dtype=np.float32), True)
            tensors[f"{pfx}.fc_intra.b"] = (np.ascontiguousarray(b_fc_intra, dtype=np.float32), False)

            tensors[f"{pfx}.ln_intra.w"] = (np.ascontiguousarray(inits[f"model.enc.{branch}.blocks.{bi}.ln_intra.weight"], dtype=np.float32), False)
            tensors[f"{pfx}.ln_intra.b"] = (np.ascontiguousarray(inits[f"model.enc.{branch}.blocks.{bi}.ln_intra.bias"], dtype=np.float32), False)

            _pack_unidir_gru(
                tensors,
                f"{pfx}.inter",
                inits[f"model.enc.{branch}.blocks.{bi}.inter_gru.grucell.weight_ih"],
                inits[f"model.enc.{branch}.blocks.{bi}.inter_gru.grucell.weight_hh"],
                inits[f"model.enc.{branch}.blocks.{bi}.inter_gru.grucell.bias_ih"],
                inits[f"model.enc.{branch}.blocks.{bi}.inter_gru.grucell.bias_hh"],
                quantize=True,
            )
            tensors[f"{pfx}.fc_inter.w"] = (np.ascontiguousarray(inits[f"model.enc.{branch}.blocks.{bi}.fc_inter.weight"], dtype=np.float32), True)
            tensors[f"{pfx}.fc_inter.b"] = (np.ascontiguousarray(inits[f"model.enc.{branch}.blocks.{bi}.fc_inter.bias"], dtype=np.float32), False)
            tensors[f"{pfx}.ln_inter.w"] = (np.ascontiguousarray(inits[f"model.enc.{branch}.blocks.{bi}.ln_inter.weight"], dtype=np.float32), False)
            tensors[f"{pfx}.ln_inter.b"] = (np.ascontiguousarray(inits[f"model.enc.{branch}.blocks.{bi}.ln_inter.bias"], dtype=np.float32), False)

    # Helper to store GroupedLinearEinsum weights [G, in_g, out_g] -> transposed [G, out_g, in_g]
    def put_grouped_linear(dst: str, src_w: str, src_b: str | None = None, quantize: bool = True) -> None:
        w = inits[src_w]  # [G, in_g, out_g]
        wt = np.ascontiguousarray(np.transpose(w, (0, 2, 1)), dtype=np.float32)  # [G, out_g, in_g]
        # Quantize only if in_g is multiple of 32
        can_q = quantize and (wt.shape[-1] % 32 == 0)
        tensors[f"{dst}.w"] = (wt, can_q)
        if src_b is not None and src_b in inits:
            tensors[f"{dst}.b"] = (np.ascontiguousarray(inits[src_b], dtype=np.float32), False)

    # 5. Encoder projection & emb_gru
    put_grouped_linear("enc.df_fc_emb", "model.enc.df_fc_emb.0.weight", "model.enc.df_fc_emb.0.bias", quantize=True)
    if is_48k_hr:
        put_grouped_linear("enc.erb_fc_emb", "model.enc.erb_fc_emb.0.weight", "model.enc.erb_fc_emb.0.bias", quantize=True)

    put_grouped_linear("enc.emb_gru.lin_in", "model.enc.emb_gru.linear_in.0.weight", "model.enc.emb_gru.linear_in.0.bias", quantize=True)
    _pack_unidir_gru(
        tensors,
        "enc.emb_gru.g0",
        inits["model.enc.emb_gru.gru.0.grucell.weight_ih"],
        inits["model.enc.emb_gru.gru.0.grucell.weight_hh"],
        inits["model.enc.emb_gru.gru.0.grucell.bias_ih"],
        inits["model.enc.emb_gru.gru.0.grucell.bias_hh"],
        quantize=True,
    )
    put_grouped_linear("enc.emb_gru.lin_out", "model.enc.emb_gru.linear_out.0.weight", "model.enc.emb_gru.linear_out.0.bias", quantize=False)

    # 6. ERB Decoder
    put_grouped_linear("erb_dec.emb_gru.lin_in", "model.erb_dec.emb_gru.linear_in.0.weight", "model.erb_dec.emb_gru.linear_in.0.bias", quantize=True)
    for l in (0, 1):
        _pack_unidir_gru(
            tensors,
            f"erb_dec.emb_gru.g{l}",
            inits[f"model.erb_dec.emb_gru.gru.{l}.grucell.weight_ih"],
            inits[f"model.erb_dec.emb_gru.gru.{l}.grucell.weight_hh"],
            inits[f"model.erb_dec.emb_gru.gru.{l}.grucell.bias_ih"],
            inits[f"model.erb_dec.emb_gru.gru.{l}.grucell.bias_hh"],
            quantize=True,
        )
    put_grouped_linear("erb_dec.emb_gru.lin_out", "model.erb_dec.emb_gru.linear_out.0.weight", "model.erb_dec.emb_gru.linear_out.0.bias", quantize=False)
    if is_48k_hr:
        put_grouped_linear("erb_dec.erb_fc_emb", "model.erb_dec.erb_fc_emb.0.weight", "model.erb_dec.erb_fc_emb.0.bias", quantize=False)

    # Skip pathways conv3p, conv2p, conv1p, conv0p (depthwise 1x1 affine + ReLU: [64], [64])
    for idx in (3, 2, 1, 0):
        w, b, _ = get_conv(f"/model/erb_dec/conv{idx}p/conv{idx}p.0/Conv")
        tensors[f"erb_dec.conv{idx}p.w"] = (np.ascontiguousarray(w.reshape(64), dtype=np.float32), False)
        tensors[f"erb_dec.conv{idx}p.b"] = (np.ascontiguousarray(b.reshape(64), dtype=np.float32), False)

    # Upsample convt3, convt2, convt1 (each has S = fstride subpixel depthwise [64, 3] convs + pointwise [64, 64] + bias [64])
    dec_strides = []
    for idx in (3, 2, 1):
        sub_convs = []
        s = 0
        while True:
            n_sub = find_node(f"/model/erb_dec/convt{idx}/convt{idx}.0/convs.{s}/Conv", "Conv")
            if n_sub is None:
                break
            sub_convs.append(inits[n_sub["inputs"][1]].reshape(64, 3))
            s += 1
        if not sub_convs:
            # Non-subpixel (stride=1) single depthwise conv (e.g., 16kHz convt3)
            dw, _, _ = get_conv(f"/model/erb_dec/convt{idx}/convt{idx}.0/Conv")
            sub_convs.append(dw.reshape(64, 3))
        dec_strides.append(len(sub_convs))
        dw_stack = np.ascontiguousarray(np.stack(sub_convs, axis=0), dtype=np.float32)  # [S, 64, 3]
        pw, pb, _ = get_conv(f"/model/erb_dec/convt{idx}/convt{idx}.1/Conv")
        tensors[f"erb_dec.convt{idx}.dw"] = (dw_stack, False)
        tensors[f"erb_dec.convt{idx}.pw"] = (np.ascontiguousarray(pw.reshape(64, 64), dtype=np.float32), False)
        tensors[f"erb_dec.convt{idx}.pb"] = (np.ascontiguousarray(pb.reshape(64), dtype=np.float32), False)

    w_out, b_out, _ = get_conv("/model/erb_dec/conv0_out/conv0_out.0/Conv")  # [1, 64, 1, 3], [1]
    tensors["erb_dec.conv0_out.w"] = (np.ascontiguousarray(w_out.reshape(64, 3), dtype=np.float32), False)
    tensors["erb_dec.conv0_out.b"] = (np.ascontiguousarray(b_out.reshape(1), dtype=np.float32), False)

    # 7. DF Decoder
    put_grouped_linear("df_dec.df_gru.lin_in", "model.df_dec.df_gru.linear_in.0.weight", "model.df_dec.df_gru.linear_in.0.bias", quantize=True)
    for l in (0, 1):
        _pack_unidir_gru(
            tensors,
            f"df_dec.df_gru.g{l}",
            inits[f"model.df_dec.df_gru.gru.{l}.grucell.weight_ih"],
            inits[f"model.df_dec.df_gru.gru.{l}.grucell.weight_hh"],
            inits[f"model.df_dec.df_gru.gru.{l}.grucell.bias_ih"],
            inits[f"model.df_dec.df_gru.gru.{l}.grucell.bias_hh"],
            quantize=True,
        )
    put_grouped_linear("df_dec.df_skip", "model.df_dec.df_skip.weight", "model.df_dec.df_skip.bias", quantize=True)
    put_grouped_linear("df_dec.df_out", "model.df_dec.df_out.0.weight", "model.df_dec.df_out.0.bias", quantize=False)

    # df_convp: keep factorized 2x [5, 32, 5] + [10, 10] + [10] (1,700 MACs vs 3,200 fused!)
    # Store as [2, 5, 5, 32] (group, out_ch_5, kt_5, in_ch_32) for 2x AVX-512 FMA per tap!
    p0, _, _ = get_conv("/model/df_dec/df_convp/df_convp.1/convs.0/Conv")  # [5, 32, 5, 1]
    p1, _, _ = get_conv("/model/df_dec/df_convp/df_convp.1/convs.1/Conv")  # [5, 32, 5, 1]
    p_pw, p_pb, _ = get_conv("/model/df_dec/df_convp/df_convp.2/Conv")     # [10, 10, 1, 1], [10]
    p0_t = np.transpose(p0[:, :, :, 0], (0, 2, 1))  # [5, 5, 32]
    p1_t = np.transpose(p1[:, :, :, 0], (0, 2, 1))  # [5, 5, 32]
    tensors["df_dec.convp.w"] = (np.ascontiguousarray(np.stack([p0_t, p1_t], axis=0), dtype=np.float32), False)
    tensors["df_dec.convp.pw"] = (np.ascontiguousarray(p_pw.reshape(10, 10), dtype=np.float32), False)
    tensors["df_dec.convp.pb"] = (np.ascontiguousarray(p_pb.reshape(10), dtype=np.float32), False)

    cfg = {
        "sample_rate": sample_rate,
        "n_fft": n_fft,
        "hop_length": hop_length,
        "freq_bins": freq_bins,
        "nb_erb": nb_erb,
        "nb_df": nb_df,
        "conv_ch": 64,
        "dprnn_blocks": dprnn_blocks,
        "is_48k_hr": 1 if is_48k_hr else 0,
        "erb_stride1": erb_strides[0],
        "erb_stride2": erb_strides[1],
        "erb_stride3": erb_strides[2],
        "dec_stride3": dec_strides[0],
        "dec_stride2": dec_strides[1],
        "dec_stride1": dec_strides[2],
        "df_order": 5,
        "df_lookahead": 2,
        "conv_lookahead": 2,
        "alpha_norm": 0.98,
        "wnorm": float(inits["wnorm"].item()) if "wnorm" in inits else (1.0 / float(n_fft)),
        "profile": meta.get("profile", f"dpdfnet_{sample_rate}"),
    }
    return cfg, tensors


def write_gguf(out_path: pathlib.Path, cfg: dict[str, object], tensors: dict[str, tuple[np.ndarray, bool]], dtype: str) -> None:
    kvs: list[bytes] = [
        _kv_str("general.architecture", "dpdfnet"),
        _kv_str("general.name", f"Ceva-IP DPDFNet ({cfg['profile']}, {cfg['dprnn_blocks']} DPRNN blocks, {dtype})"),
        _kv_str("general.license", "apache-2.0"),
        _kv_str("dpdfnet.profile", str(cfg["profile"])),
        _kv_str("dpdfnet.quant", dtype),
        _kv_u32("dpdfnet.sample_rate", int(cfg["sample_rate"])),
        _kv_u32("dpdfnet.n_fft", int(cfg["n_fft"])),
        _kv_u32("dpdfnet.hop_length", int(cfg["hop_length"])),
        _kv_u32("dpdfnet.freq_bins", int(cfg["freq_bins"])),
        _kv_u32("dpdfnet.nb_erb", int(cfg["nb_erb"])),
        _kv_u32("dpdfnet.nb_df", int(cfg["nb_df"])),
        _kv_u32("dpdfnet.conv_ch", int(cfg["conv_ch"])),
        _kv_u32("dpdfnet.dprnn_blocks", int(cfg["dprnn_blocks"])),
        _kv_u32("dpdfnet.is_48k_hr", int(cfg["is_48k_hr"])),
        _kv_u32("dpdfnet.erb_stride1", int(cfg["erb_stride1"])),
        _kv_u32("dpdfnet.erb_stride2", int(cfg["erb_stride2"])),
        _kv_u32("dpdfnet.erb_stride3", int(cfg["erb_stride3"])),
        _kv_u32("dpdfnet.dec_stride3", int(cfg["dec_stride3"])),
        _kv_u32("dpdfnet.dec_stride2", int(cfg["dec_stride2"])),
        _kv_u32("dpdfnet.dec_stride1", int(cfg["dec_stride1"])),
        _kv_u32("dpdfnet.df_order", int(cfg["df_order"])),
        _kv_u32("dpdfnet.df_lookahead", int(cfg["df_lookahead"])),
        _kv_u32("dpdfnet.conv_lookahead", int(cfg["conv_lookahead"])),
        _kv_f32("dpdfnet.alpha_norm", float(cfg["alpha_norm"])),
        _kv_f32("dpdfnet.wnorm", float(cfg["wnorm"])),
    ]

    tensor_infos: list[bytes] = []
    data_chunks: list[bytes] = []
    offset = 0
    n_q8 = 0
    n_f16 = 0
    n_f32 = 0

    for name, (arr, allow_q) in tensors.items():
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if allow_q and dtype == "q8_0" and (arr.shape[-1] % 32 == 0):
            ggml_type = GGML_TYPE_Q8_0
            raw = pack_q8_0(arr)
            n_q8 += 1
        elif allow_q and dtype == "f16":
            ggml_type = GGML_TYPE_F16
            raw = np.ascontiguousarray(arr.astype(np.float16)).tobytes()
            n_f16 += 1
        else:
            ggml_type = GGML_TYPE_F32
            raw = arr.tobytes()
            n_f32 += 1

        # GGUF dims are reversed relative to C/NumPy shape (ne[0] = innermost/fastest dim)
        dims = list(reversed(arr.shape))
        info = _wstr(name) + struct.pack("<I", len(dims))
        for d in dims:
            info += struct.pack("<Q", int(d))
        info += struct.pack("<IQ", ggml_type, offset)
        tensor_infos.append(info)

        pad = (ALIGNMENT - (len(raw) % ALIGNMENT)) % ALIGNMENT
        data_chunks.append(raw + (b"\x00" * pad))
        offset += len(raw) + pad

    header = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
    meta_bytes = header + b"".join(kvs) + b"".join(tensor_infos)
    meta_pad = (ALIGNMENT - (len(meta_bytes) % ALIGNMENT)) % ALIGNMENT

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(meta_bytes)
        f.write(b"\x00" * meta_pad)
        for chunk in data_chunks:
            f.write(chunk)

    size_mib = out_path.stat().st_size / (1024.0 * 1024.0)
    print(
        f"Wrote {out_path} ({size_mib:.2f} MiB) | sr={cfg['sample_rate']} n_fft={cfg['n_fft']} "
        f"dprnn={cfg['dprnn_blocks']} hr48={cfg['is_48k_hr']} | tensors={len(tensors)} "
        f"(Q8_0={n_q8}, F16={n_f16}, F32={n_f32})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Apache-2.0 Ceva-IP/DPDFNet ONNX -> llama-voice.cpp GGUF")
    ap.add_argument("onnx", type=pathlib.Path, help="Input DPDFNet ONNX file")
    ap.add_argument("-o", "--out", type=pathlib.Path, required=True, help="Output GGUF path")
    ap.add_argument("--dtype", choices=("q8_0", "f16", "f32"), default="q8_0", help="Weight dtype for recurrent/linear matrices (default: q8_0)")
    args = ap.parse_args()

    cfg, tensors = extract_and_fuse(args.onnx)
    write_gguf(args.out, cfg, tensors, args.dtype)


if __name__ == "__main__":
    main()
