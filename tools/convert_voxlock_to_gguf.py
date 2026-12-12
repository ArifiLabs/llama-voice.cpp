#!/usr/bin/env python3
"""Zero-PyTorch converter for Apache-2.0 arbazsiddiqui/voxlock (TSE_BSRNN_SPK) -> GGUF.

Reads model.safetensors directly using Python struct + numpy (no PyTorch dependency),
drops unused ECAPA utterance-pooling layers (only out4 frame-level features are used
by CrossFuse), pre-folds ECAPA BatchNorm stats into post-ReLU affine (scale, shift),
pre-scales CrossFuse W_q by 1/sqrt(d_head), fuses fusionLayer.fc @ mha.out_proj,
pre-sums LSTM bias_ih + bias_hh, and embeds the exact Kaldi 80-mel filterbank.

Usage:
  python3 tools/convert_voxlock_to_gguf.py /home/ahmed/ArifiLabs/cache/voxlock/model.safetensors \
      -o /home/ahmed/ArifiLabs/cache/voxlock/voxlock-f16.gguf --dtype f16
"""

from __future__ import annotations

import argparse
import json
import math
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

# VoxLock 16 kHz / n_fft=512 (257 bins) 32-band split widths
BAND_WIDTHS = [3] * 15 + [6] * 10 + [16] * 5 + [64] + [8]
assert len(BAND_WIDTHS) == 32 and sum(BAND_WIDTHS) == 257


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
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        out: dict[str, np.ndarray] = {}
        for k, meta in hdr.items():
            if k == "__metadata__" or "num_batches_tracked" in k:
                continue
            dt = dtype_map[meta["dtype"]]
            start, end = meta["data_offsets"]
            f.seek(base + start)
            arr = np.frombuffer(f.read(end - start), dtype=dt).reshape(meta["shape"]).copy()
            if arr.dtype == np.float16:
                arr = arr.astype(np.float32)
            out[k] = arr
    return out


def kaldi_mel_banks(num_bins: int = 80, n_fft: int = 512, sr: float = 16000.0,
                    low_freq: float = 20.0, high_freq: float = 0.0) -> np.ndarray:
    """Exact torchaudio.compliance.kaldi.get_mel_banks(80, 512, 16000, 20.0, 0.0) padded to 257 bins."""
    if high_freq <= 0.0:
        high_freq = sr / 2.0 + high_freq
    num_fft_bins = n_fft // 2
    fft_bin_width = sr / n_fft
    mel_low = 1127.0 * math.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * math.log(1.0 + high_freq / 700.0)
    mel_delta = (mel_high - mel_low) / (num_bins + 1)
    bins = np.zeros((num_bins, num_fft_bins + 1), dtype=np.float32)
    for m in range(num_bins):
        left_mel = mel_low + m * mel_delta
        center_mel = mel_low + (m + 1) * mel_delta
        right_mel = mel_low + (m + 2) * mel_delta
        for k in range(num_fft_bins):
            freq = fft_bin_width * k
            mel = 1127.0 * math.log(1.0 + freq / 700.0)
            up_slope = (mel - left_mel) / (center_mel - left_mel)
            down_slope = (right_mel - mel) / (right_mel - center_mel)
            w = max(0.0, min(up_slope, down_slope))
            bins[m, k] = w
    return bins  # [80, 257]


def fold_bn(st: dict[str, np.ndarray], prefix: str, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Compute post-ReLU BatchNorm affine: y = scale * relu(x) + shift."""
    w = st[f"{prefix}.weight"].astype(np.float64)
    b = st[f"{prefix}.bias"].astype(np.float64)
    rm = st[f"{prefix}.running_mean"].astype(np.float64)
    rv = st[f"{prefix}.running_var"].astype(np.float64)
    scale = w / np.sqrt(rv + eps)
    shift = b - rm * scale
    return scale.astype(np.float32), shift.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("safetensors", type=Path, help="Path to VoxLock model.safetensors")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output GGUF path")
    ap.add_argument("--dtype", choices=["f32", "f16", "q8_0"], default="f16")
    args = ap.parse_args()

    qtype = {"f32": GGML_TYPE_F32, "f16": GGML_TYPE_F16, "q8_0": GGML_TYPE_Q8_0}[args.dtype]
    st = load_safetensors(args.safetensors)

    w = GGUFWriter()
    w.add_string("general.architecture", "voxlock")
    w.add_string("general.name", "VoxLock-TSE-BSRNN-SPK")
    w.add_string("voxlock.quant", args.dtype)
    w.add_u32("voxlock.sample_rate", 16000)
    w.add_u32("voxlock.n_fft", 512)
    w.add_u32("voxlock.hop_length", 128)
    w.add_u32("voxlock.nband", 32)
    w.add_u32("voxlock.feature_dim", 128)
    w.add_u32("voxlock.lstm_hidden", 256)
    w.add_u32("voxlock.num_repeat", 6)
    w.add_u32("voxlock.attn_heads", 2)
    w.add_u32("voxlock.ecapa_channels", 512)
    w.add_u32("voxlock.ecapa_mels", 80)
    w.add_f32("voxlock.subband_eps", float(np.finfo(np.float32).eps))
    w.add_f32("voxlock.norm_eps", 1e-5)

    def add_mat(name: str, arr: np.ndarray, allow_quant: bool = True) -> None:
        if allow_quant and qtype == GGML_TYPE_Q8_0 and arr.ndim >= 2 and arr.shape[-1] % 32 == 0:
            w.add_tensor(name, arr, GGML_TYPE_Q8_0)
        elif allow_quant and qtype == GGML_TYPE_F16 and arr.ndim >= 2:
            w.add_tensor(name, arr, GGML_TYPE_F16)
        else:
            w.add_tensor(name, arr, GGML_TYPE_F32)

    # 1. Kaldi 80-mel filterbank [80, 257]
    w.add_tensor("fbank.mel", kaldi_mel_banks(), GGML_TYPE_F32)

    # 2. ECAPA_TDNN_GLOB_c512 layers 1..4 (frame-level out4 [512, Fc], skipping unused pool/linear)
    ep = "spk_ft.context.encoder.spk_model."
    w.add_tensor("ecapa.l1.conv.w", st[ep + "layer1.conv.weight"], GGML_TYPE_F32)  # [512, 80, 5]
    w.add_tensor("ecapa.l1.conv.b", st[ep + "layer1.conv.bias"], GGML_TYPE_F32)    # [512]
    sc, sh = fold_bn(st, ep + "layer1.bn")
    w.add_tensor("ecapa.l1.bn.s", sc, GGML_TYPE_F32)
    w.add_tensor("ecapa.l1.bn.b", sh, GGML_TYPE_F32)

    for li in (2, 3, 4):
        bp = f"{ep}layer{li}.se_res2block."
        op = f"ecapa.l{li}."
        # 0: Conv1d(512 -> 512, k=1) -> ReLU -> BN
        add_mat(op + "c0.w", st[bp + "0.conv.weight"][:, :, 0], allow_quant=True)
        w.add_tensor(op + "c0.b", st[bp + "0.conv.bias"], GGML_TYPE_F32)
        sc, sh = fold_bn(st, bp + "0.bn")
        w.add_tensor(op + "bn0.s", sc, GGML_TYPE_F32)
        w.add_tensor(op + "bn0.b", sh, GGML_TYPE_F32)
        # 1: Res2Conv1dReluBn (7 sub-convs [64, 64, 3])
        for k in range(7):
            w.add_tensor(f"{op}r2.{k}.w", st[f"{bp}1.convs.{k}.weight"], GGML_TYPE_F32)
            w.add_tensor(f"{op}r2.{k}.b", st[f"{bp}1.convs.{k}.bias"], GGML_TYPE_F32)
            sc, sh = fold_bn(st, f"{bp}1.bns.{k}")
            w.add_tensor(f"{op}r2.{k}.s", sc, GGML_TYPE_F32)
            w.add_tensor(f"{op}r2.{k}.sh", sh, GGML_TYPE_F32)
        # 2: Conv1d(512 -> 512, k=1) -> ReLU -> BN
        add_mat(op + "c2.w", st[bp + "2.conv.weight"][:, :, 0], allow_quant=True)
        w.add_tensor(op + "c2.b", st[bp + "2.conv.bias"], GGML_TYPE_F32)
        sc, sh = fold_bn(st, bp + "2.bn")
        w.add_tensor(op + "bn2.s", sc, GGML_TYPE_F32)
        w.add_tensor(op + "bn2.b", sh, GGML_TYPE_F32)
        # 3: SE_Connect
        w.add_tensor(op + "se.w1", st[bp + "3.linear1.weight"], GGML_TYPE_F32)
        w.add_tensor(op + "se.b1", st[bp + "3.linear1.bias"], GGML_TYPE_F32)
        w.add_tensor(op + "se.w2", st[bp + "3.linear2.weight"], GGML_TYPE_F32)
        w.add_tensor(op + "se.b2", st[bp + "3.linear2.bias"], GGML_TYPE_F32)

    # 3. CrossFuse + Multiply Fusion (fused per export_onnx.py!)
    af = "spk_ft.context.attenFuse."
    lw = np.stack([st[f"{af}Linear.{i}.weight"] for i in range(32)], axis=0)  # [32, 128, 512]
    lb = np.stack([st[f"{af}Linear.{i}.bias"] for i in range(32)], axis=0)    # [32, 128]
    add_mat("fuse.lw", lw, allow_quant=True)
    w.add_tensor("fuse.lb", lb, GGML_TYPE_F32)

    in_w = st[af + "multihead_attn.in_proj_weight"]  # [384, 128]
    in_b = st[af + "multihead_attn.in_proj_bias"]    # [384]
    d = 128
    d_head = d // 2  # 64
    scale_q = 1.0 / math.sqrt(d_head)
    w.add_tensor("fuse.wq", (in_w[:d] * scale_q).astype(np.float32), GGML_TYPE_F32)
    w.add_tensor("fuse.bq", (in_b[:d] * scale_q).astype(np.float32), GGML_TYPE_F32)
    w.add_tensor("fuse.wkv", in_w[d:].astype(np.float32), GGML_TYPE_F32)  # [256, 128]
    w.add_tensor("fuse.bkv", in_b[d:].astype(np.float32), GGML_TYPE_F32)  # [256]

    out_w = st[af + "multihead_attn.out_proj.weight"].astype(np.float64)
    out_b = st[af + "multihead_attn.out_proj.bias"].astype(np.float64)
    fc_w = st["spk_ft.context.fusionLayer.fc.linear.weight"].astype(np.float64)
    fc_b = st["spk_ft.context.fusionLayer.fc.linear.bias"].astype(np.float64)
    wo = (fc_w @ out_w).astype(np.float32)
    bo = (fc_w @ out_b + fc_b).astype(np.float32)
    w.add_tensor("fuse.wo", wo, GGML_TYPE_F32)
    w.add_tensor("fuse.bo", bo, GGML_TYPE_F32)

    # 4. SubbandNorm (32 bands, small so kept F32 for max accuracy)
    for b in range(32):
        sp = f"sep_model.subband_norm.BN.{b}."
        w.add_tensor(f"sub.{b}.ln.w", st[sp + "0.weight"], GGML_TYPE_F32)
        w.add_tensor(f"sub.{b}.ln.b", st[sp + "0.bias"], GGML_TYPE_F32)
        w.add_tensor(f"sub.{b}.proj.w", st[sp + "1.weight"][:, :, 0], GGML_TYPE_F32)  # [128, 3*bw]
        w.add_tensor(f"sub.{b}.proj.b", st[sp + "1.bias"], GGML_TYPE_F32)

    # 5. 6-Repeat BSRNN Separator (band_rnn causal LSTM + band_comm BiLSTM)
    for j in range(6):
        sp = f"sep_model.separator.separation.{j}."
        op = f"sep.{j}."
        # band_rnn (unidirectional causal LSTM over time)
        w.add_tensor(op + "trnn.norm.w", st[sp + "band_rnn.norm.weight"], GGML_TYPE_F32)
        w.add_tensor(op + "trnn.norm.b", st[sp + "band_rnn.norm.bias"], GGML_TYPE_F32)
        add_mat(op + "trnn.w_ih", st[sp + "band_rnn.rnn.weight_ih_l0"], allow_quant=True)
        add_mat(op + "trnn.w_hh", st[sp + "band_rnn.rnn.weight_hh_l0"], allow_quant=True)
        w.add_tensor(op + "trnn.b", st[sp + "band_rnn.rnn.bias_ih_l0"] + st[sp + "band_rnn.rnn.bias_hh_l0"], GGML_TYPE_F32)
        add_mat(op + "trnn.proj.w", st[sp + "band_rnn.proj.weight"], allow_quant=True)
        w.add_tensor(op + "trnn.proj.b", st[sp + "band_rnn.proj.bias"], GGML_TYPE_F32)

        # band_comm (bidirectional LSTM over 32 frequency bands)
        w.add_tensor(op + "frnn.norm.w", st[sp + "band_comm.norm.weight"], GGML_TYPE_F32)
        w.add_tensor(op + "frnn.norm.b", st[sp + "band_comm.norm.bias"], GGML_TYPE_F32)
        add_mat(op + "frnn.fwd.w_ih", st[sp + "band_comm.rnn.weight_ih_l0"], allow_quant=True)
        add_mat(op + "frnn.fwd.w_hh", st[sp + "band_comm.rnn.weight_hh_l0"], allow_quant=True)
        w.add_tensor(op + "frnn.fwd.b", st[sp + "band_comm.rnn.bias_ih_l0"] + st[sp + "band_comm.rnn.bias_hh_l0"], GGML_TYPE_F32)
        add_mat(op + "frnn.rev.w_ih", st[sp + "band_comm.rnn.weight_ih_l0_reverse"], allow_quant=True)
        add_mat(op + "frnn.rev.w_hh", st[sp + "band_comm.rnn.weight_hh_l0_reverse"], allow_quant=True)
        w.add_tensor(op + "frnn.rev.b", st[sp + "band_comm.rnn.bias_ih_l0_reverse"] + st[sp + "band_comm.rnn.bias_hh_l0_reverse"], GGML_TYPE_F32)
        add_mat(op + "frnn.proj.w", st[sp + "band_comm.proj.weight"], allow_quant=True)
        w.add_tensor(op + "frnn.proj.b", st[sp + "band_comm.proj.bias"], GGML_TYPE_F32)

    # 6. BandMasker (32 bands)
    mk_g = np.stack([st[f"sep_model.band_masker.mask.{b}.0.weight"] for b in range(32)], axis=0)
    mk_b = np.stack([st[f"sep_model.band_masker.mask.{b}.0.bias"] for b in range(32)], axis=0)
    mk_w1 = np.stack([st[f"sep_model.band_masker.mask.{b}.1.weight"][:, :, 0] for b in range(32)], axis=0)
    mk_c1 = np.stack([st[f"sep_model.band_masker.mask.{b}.1.bias"] for b in range(32)], axis=0)
    mk_w3 = np.stack([st[f"sep_model.band_masker.mask.{b}.3.weight"][:, :, 0] for b in range(32)], axis=0)
    mk_c3 = np.stack([st[f"sep_model.band_masker.mask.{b}.3.bias"] for b in range(32)], axis=0)
    w.add_tensor("mask.ln.w", mk_g, GGML_TYPE_F32)
    w.add_tensor("mask.ln.b", mk_b, GGML_TYPE_F32)
    add_mat("mask.w1", mk_w1, allow_quant=True)  # [32, 512, 128]
    w.add_tensor("mask.c1", mk_c1, GGML_TYPE_F32)
    add_mat("mask.w3", mk_w3, allow_quant=True)  # [32, 512, 512]
    w.add_tensor("mask.c3", mk_c3, GGML_TYPE_F32)
    for b in range(32):
        add_mat(f"mask.{b}.w5", st[f"sep_model.band_masker.mask.{b}.5.weight"][:, :, 0], allow_quant=True)
        w.add_tensor(f"mask.{b}.c5", st[f"sep_model.band_masker.mask.{b}.5.bias"], GGML_TYPE_F32)

    w.write(args.output)
    sz_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Wrote {args.output} ({sz_mb:.2f} MiB, {len(w.tensors)} tensors, dtype={args.dtype})")


if __name__ == "__main__":
    main()
