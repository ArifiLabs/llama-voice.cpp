#!/usr/bin/env python3
"""Zero-PyTorch converter for Apache-2.0 Cohere Transcribe 2.0 & 2.0 Nano -> GGUF.

Supports both CohereLabs/cohere-transcribe-2.0-nano (450M) and CohereLabs/cohere-transcribe-2.0 (~2B)
from local Hugging Face snapshot directories (single or sharded safetensors) using only Python 3
stdlib + NumPy.

Offline optimizations baked into the GGUF (exact mathematical equivalence):
  1. Algebraically folds Conformer ConvModule BatchNorm1d (weight, bias, running_mean, running_var,
     eps=1e-5) into depthwise_conv.{weight,bias} -> zero runtime BatchNorm overhead!
  2. Squeezes all 1x1 Conv1d / Conv2d pointwise kernels ([out, in, 1] / [out, in, 1, 1]) into
     contiguous 2D matrices [out, in] for direct Vulkan/Metal/CUDA/CPU quantized GEMM acceleration.
  3. Embeds exact FP32 Slaney 128-bin mel filterbank [128, 257], main BPE vocab + merges (16,384),
     all 14 language + verbatim/clean prompt token IDs, and optional 10 ms word-timestamp alignment
     head + CTC alignment tokenizer (14,965).

Usage:
  python3 tools/convert_cohere_asr_to_gguf.py /path/to/cohere-transcribe-2.0-nano \
      -o models/cohere-transcribe-2.0-nano-q8_0.gguf --dtype q8_0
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
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q8_0 = 8
ALIGNMENT = 32


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Bit-exact GGML Q8_0 block quantization (34 bytes per 32 floats)."""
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


def quantize_q5_0(arr: np.ndarray) -> bytes:
    """Bit-exact GGML Q5_0 block quantization (22 bytes per 32 floats)."""
    x = np.ascontiguousarray(arr, dtype=np.float32)
    assert x.shape[-1] % 32 == 0, f"Q5_0 requires innermost dim % 32 == 0, got {x.shape}"
    blocks = x.reshape(-1, 32)
    idx = np.argmax(np.abs(blocks), axis=1)
    signed_max = blocks[np.arange(blocks.shape[0]), idx]
    d = (signed_max / -16.0).astype(np.float32)
    d16 = d.astype("<f2")
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)[:, None]
    xi = np.clip(np.trunc(blocks * inv_d + 16.5), 0, 31).astype(np.uint8)
    xi0 = xi[:, :16]
    xi1 = xi[:, 16:]
    qs = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4)
    bits = ((xi >> 4) & 1).astype(np.uint32)
    shifts = np.arange(32, dtype=np.uint32)[None, :]
    qh = np.bitwise_or.reduce(bits << shifts, axis=1).astype("<u4")
    out = np.empty((blocks.shape[0], 22), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:6] = qh.view(np.uint8).reshape(-1, 4)
    out[:, 6:] = qs
    return out.tobytes()


def slaney_mel_filters(sr: int = 16000, n_fft: int = 512, n_mels: int = 128) -> np.ndarray:
    """Exact Slaney-normalized mel filterbank [n_mels, n_fft//2+1] matching transformers.audio_utils.mel_filter_bank."""
    n_freqs = n_fft // 2 + 1
    fmin = 0.0
    fmax = sr / 2.0

    def hz_to_mel(f: np.ndarray | float) -> np.ndarray | float:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        arr = np.asarray(f, dtype=np.float64)
        mels = arr / f_sp
        mels = np.where(arr >= min_log_hz, min_log_mel + np.log(np.maximum(arr, 1e-12) / min_log_hz) / logstep, mels)
        return float(mels) if np.ndim(f) == 0 else mels

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)

    fft_freqs = np.linspace(0.0, fmax, n_freqs, dtype=np.float64)
    mel_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2, dtype=np.float64)
    hz_pts = mel_to_hz(mel_pts)
    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels])
    weights *= enorm[:, None]
    return np.ascontiguousarray(weights, dtype=np.float32)


class SafetensorsReader:
    """Zero-dependency single or sharded safetensors reader supporting BF16/F16/F32/I64."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.files: list[Path] = []
        self.index: dict[str, tuple[Path, dict]] = {}
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            shard_names = sorted(set(idx["weight_map"].values()))
            self.files = [model_dir / s for s in shard_names]
        else:
            single = model_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"No model.safetensors or index in {model_dir}")
            self.files = [single]

        self._handles: dict[Path, object] = {}
        self._data_offsets: dict[Path, int] = {}
        for fp in self.files:
            f = fp.open("rb")
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            self._handles[fp] = f
            self._data_offsets[fp] = 8 + hdr_len
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                self.index[k] = (fp, meta)

    def keys(self) -> list[str]:
        return list(self.index.keys())

    def has(self, key: str) -> bool:
        return key in self.index

    def get_f32(self, key: str) -> np.ndarray:
        fp, meta = self.index[key]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        s, e = meta["data_offsets"]
        f = self._handles[fp]
        f.seek(self._data_offsets[fp] + s)
        raw = f.read(e - s)
        if dtype == "F32":
            arr = np.frombuffer(raw, dtype="<f4").copy()
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        else:
            raise ValueError(f"Unsupported dtype {dtype} for tensor {key}")
        return arr.reshape(shape)

    def close(self) -> None:
        for f in self._handles.values():
            f.close()


class GGUFWriter:
    def __init__(self) -> None:
        self.kv: list[tuple[str, int, bytes]] = []
        self.tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    @staticmethod
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def add_u32(self, key: str, val: int) -> None:
        self.kv.append((key, GGUF_TYPE_UINT32, struct.pack("<I", int(val))))

    def add_f32(self, key: str, val: float) -> None:
        self.kv.append((key, GGUF_TYPE_FLOAT32, struct.pack("<f", float(val))))

    def add_bool(self, key: str, val: bool) -> None:
        self.kv.append((key, GGUF_TYPE_BOOL, struct.pack("<B", 1 if val else 0)))

    def add_str(self, key: str, val: str) -> None:
        self.kv.append((key, GGUF_TYPE_STRING, self._pack_str(val)))

    def add_str_array(self, key: str, vals: list[str]) -> None:
        parts = [struct.pack("<IQ", GGUF_TYPE_STRING, len(vals))]
        parts.extend(self._pack_str(v) for v in vals)
        self.kv.append((key, GGUF_TYPE_ARRAY, b"".join(parts)))

    def add_u32_array(self, key: str, vals: list[int]) -> None:
        body = struct.pack("<IQ", GGUF_TYPE_UINT32, len(vals)) + struct.pack(f"<{len(vals)}I", *vals)
        self.kv.append((key, GGUF_TYPE_ARRAY, body))

    def add_tensor(self, name: str, arr: np.ndarray, dtype: str = "f32") -> None:
        x = np.ascontiguousarray(arr, dtype=np.float32)
        # GGML stores dims in reverse order (ne[0] = innermost/fastest contiguous axis)
        ggml_dims = tuple(reversed(x.shape))
        if dtype == "q8_0" and x.ndim >= 2 and x.shape[-1] % 32 == 0:
            raw = quantize_q8_0(x)
            gtype = GGML_TYPE_Q8_0
        elif dtype == "q5_0" and x.ndim >= 2 and x.shape[-1] % 32 == 0:
            raw = quantize_q5_0(x)
            gtype = GGML_TYPE_Q5_0
        elif dtype == "f16":
            raw = np.ascontiguousarray(x, dtype="<f2").tobytes()
            gtype = GGML_TYPE_F16
        else:
            raw = x.astype("<f4").tobytes()
            gtype = GGML_TYPE_F32
        self.tensors.append((name, ggml_dims, gtype, raw))

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        header = bytearray()
        header += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(self.tensors), len(self.kv))
        for k, vtype, payload in self.kv:
            header += self._pack_str(k)
            header += struct.pack("<I", vtype)
            header += payload

        offsets: list[int] = []
        cur = 0
        for _, _, _, raw in self.tensors:
            offsets.append(cur)
            cur += len(raw)
            rem = cur % ALIGNMENT
            if rem:
                cur += ALIGNMENT - rem

        for (name, dims, gtype, _), off in zip(self.tensors, offsets):
            header += self._pack_str(name)
            header += struct.pack("<I", len(dims))
            for d in dims:
                header += struct.pack("<Q", int(d))
            header += struct.pack("<IQ", gtype, off)

        pad_hdr = (ALIGNMENT - (len(header) % ALIGNMENT)) % ALIGNMENT
        header += b"\x00" * pad_hdr

        with path.open("wb") as f:
            f.write(header)
            for _, _, _, raw in self.tensors:
                f.write(raw)
                rem = len(raw) % ALIGNMENT
                if rem:
                    f.write(b"\x00" * (ALIGNMENT - rem))


def load_bpe_vocab_and_merges(tok_path: Path, expected_size: int | None = None) -> tuple[list[str], list[str], dict[str, int]]:
    tok = json.loads(tok_path.read_text(encoding="utf-8"))
    raw_vocab = tok["model"]["vocab"]
    if isinstance(raw_vocab, dict):
        vmap = {str(k): int(v) for k, v in raw_vocab.items()}
    else:
        vmap = {str(item[0]): idx for idx, item in enumerate(raw_vocab)}
    for at in tok.get("added_tokens", []):
        vmap[str(at["content"])] = int(at["id"])
    size = max(max(vmap.values()) + 1, expected_size or 0)
    tokens = [""] * size
    for s, idx in vmap.items():
        if 0 <= idx < size:
            tokens[idx] = s
    raw_merges = tok["model"].get("merges", [])
    merges: list[str] = []
    for m in raw_merges:
        if isinstance(m, list):
            merges.append(f"{m[0]} {m[1]}")
        else:
            merges.append(str(m))
    return tokens, merges, vmap


def fold_batchnorm1d(
    dw_w: np.ndarray,
    dw_b: np.ndarray,
    bn_w: np.ndarray,
    bn_b: np.ndarray,
    bn_mean: np.ndarray,
    bn_var: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact algebraic fold of PyTorch nn.BatchNorm1d into preceding depthwise Conv1d [C, 1, K]."""
    scale = (bn_w.astype(np.float64) / np.sqrt(bn_var.astype(np.float64) + eps))
    w_folded = (dw_w.reshape(dw_w.shape[0], -1).astype(np.float64) * scale[:, None]).astype(np.float32)
    b_folded = ((dw_b.astype(np.float64) - bn_mean.astype(np.float64)) * scale + bn_b.astype(np.float64)).astype(np.float32)
    return w_folded, b_folded


def convert(model_dir: Path, out_path: Path, dtype: str, with_align: bool) -> None:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    pcfg = json.loads((model_dir / "processor_config.json").read_text(encoding="utf-8"))
    ecfg = cfg["encoder_config"]
    dcfg = cfg["decoder_config"]
    fcfg = pcfg["feature_extractor"]
    acfg = cfg.get("alignment_head_config") or {}

    enc_layers = int(ecfg["num_hidden_layers"])
    enc_dim = int(ecfg["hidden_size"])
    enc_heads = int(ecfg["num_attention_heads"])
    enc_head_dim = int(ecfg.get("head_dim", enc_dim // enc_heads))
    enc_ffn = int(ecfg["intermediate_size"])
    enc_conv_k = int(ecfg["conv_kernel_size"])
    enc_sub_factor = int(ecfg["subsampling_factor"])
    enc_sub_ch = int(ecfg["subsampling_conv_channels"])
    enc_rms_eps = float(ecfg["rms_norm_eps"])
    enc_rope_theta = float(ecfg["rope_parameters"]["rope_theta"])

    dec_layers = int(dcfg["num_hidden_layers"])
    dec_dim = int(dcfg["hidden_size"])
    dec_heads = int(dcfg["num_attention_heads"])
    dec_kv_heads = int(dcfg["num_key_value_heads"])
    dec_head_dim = int(dcfg.get("head_dim", dec_dim // dec_heads))
    dec_ffn = int(dcfg["intermediate_size"])
    dec_vocab = int(dcfg["vocab_size"])
    dec_max_pos = int(dcfg["max_position_embeddings"])
    dec_rms_eps = float(dcfg["rms_norm_eps"])
    dec_rope_theta = float(dcfg["rope_parameters"]["rope_theta"])

    tokens, merges, vmap = load_bpe_vocab_and_merges(model_dir / "tokenizer.json", dec_vocab)
    lang_codes = list(pcfg["prompt_slots"]["language"]["values"])
    lang_ids = [int(vmap[f"<|{c}|>"]) for c in lang_codes]

    w = GGUFWriter()
    w.add_str("general.architecture", "cohere_asr_v2")
    w.add_str("general.name", model_dir.name)
    w.add_u32("general.file_type", {"f32": 0, "f16": 1, "q5_0": 8, "q8_0": 7}[dtype])

    # Feature extractor
    w.add_u32("cohere_asr.sample_rate", int(fcfg["sampling_rate"]))
    w.add_u32("cohere_asr.n_mels", int(fcfg["feature_size"]))
    w.add_u32("cohere_asr.n_fft", int(fcfg["n_fft"]))
    w.add_u32("cohere_asr.win_length", int(fcfg["win_length"]))
    w.add_u32("cohere_asr.hop_length", int(fcfg["hop_length"]))
    w.add_f32("cohere_asr.preemphasis", float(fcfg["preemphasis"]))
    w.add_f32("cohere_asr.max_audio_clip_s", float(fcfg["max_audio_clip_s"]))
    w.add_f32("cohere_asr.overlap_chunk_s", float(fcfg["overlap_chunk_second"]))

    # Encoder
    w.add_u32("cohere_asr.enc_d_model", enc_dim)
    w.add_u32("cohere_asr.enc_n_layers", enc_layers)
    w.add_u32("cohere_asr.enc_n_heads", enc_heads)
    w.add_u32("cohere_asr.enc_head_dim", enc_head_dim)
    w.add_u32("cohere_asr.enc_ffn_dim", enc_ffn)
    w.add_u32("cohere_asr.enc_conv_kernel", enc_conv_k)
    w.add_u32("cohere_asr.enc_sub_factor", enc_sub_factor)
    w.add_u32("cohere_asr.enc_sub_channels", enc_sub_ch)
    w.add_f32("cohere_asr.enc_rms_eps", enc_rms_eps)
    w.add_f32("cohere_asr.enc_rope_theta", enc_rope_theta)

    # Decoder
    w.add_u32("cohere_asr.dec_d_model", dec_dim)
    w.add_u32("cohere_asr.dec_n_layers", dec_layers)
    w.add_u32("cohere_asr.dec_n_heads", dec_heads)
    w.add_u32("cohere_asr.dec_n_kv_heads", dec_kv_heads)
    w.add_u32("cohere_asr.dec_head_dim", dec_head_dim)
    w.add_u32("cohere_asr.dec_ffn_dim", dec_ffn)
    w.add_u32("cohere_asr.dec_vocab_size", dec_vocab)
    w.add_u32("cohere_asr.dec_max_pos", dec_max_pos)
    w.add_f32("cohere_asr.dec_rms_eps", dec_rms_eps)
    w.add_f32("cohere_asr.dec_rope_theta", dec_rope_theta)

    # Prompt & special tokens
    w.add_u32("cohere_asr.tok_bos", int(cfg["bos_token_id"]))
    w.add_u32("cohere_asr.tok_eos", int(cfg["eos_token_id"]))
    w.add_u32("cohere_asr.tok_pad", int(cfg["pad_token_id"]))
    w.add_u32("cohere_asr.tok_dec_start", int(cfg["decoder_start_token_id"]))
    w.add_u32("cohere_asr.tok_soc", int(vmap["<|startofcontext|>"]))
    w.add_u32("cohere_asr.tok_pnc", int(vmap["<|pnc|>"]))
    w.add_u32("cohere_asr.tok_nopnc", int(vmap["<|nopnc|>"]))
    w.add_u32("cohere_asr.tok_verbatim", int(vmap["<|verbatim|>"]))
    w.add_u32("cohere_asr.tok_clean", int(vmap["<|clean|>"]))
    w.add_u32("cohere_asr.tok_unklang", int(vmap["<|unklang|>"]))
    w.add_str_array("cohere_asr.lang_codes", lang_codes)
    w.add_u32_array("cohere_asr.lang_ids", lang_ids)

    # Main tokenizer
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_str_array("tokenizer.ggml.merges", merges)

    rd = SafetensorsReader(model_dir)
    try:
        has_align = bool(with_align and acfg and rd.has(f"aux_ctc.heads.{acfg['word_timestamp_layer']}.net.1.weight"))
        w.add_bool("cohere_asr.has_align", has_align)
        if has_align:
            ctc_layer = int(acfg["word_timestamp_layer"])
            wb_layer = int(acfg["word_boundary_layer"])
            ctc_vocab = int(acfg["vocab_size"])
            wb_hidden = int(acfg["hidden_size"])
            wb_kernel = int(acfg["kernel_size"])
            wb_dils = [int(x) for x in acfg["word_boundary_dilations"]]
            w.add_u32("cohere_asr.align_ctc_layer", ctc_layer)
            w.add_u32("cohere_asr.align_wb_layer", wb_layer)
            w.add_u32("cohere_asr.align_ctc_vocab", ctc_vocab)
            w.add_u32("cohere_asr.align_wb_hidden", wb_hidden)
            w.add_u32("cohere_asr.align_wb_kernel", wb_kernel)
            w.add_u32_array("cohere_asr.align_wb_dilations", wb_dils)
            atok_path = model_dir / "alignment_tokenizer" / "tokenizer.json"
            atokens, amerges, avmap = load_bpe_vocab_and_merges(atok_path, ctc_vocab)
            blank_id = avmap.get("▁", ctc_vocab - 1)
            w.add_u32("cohere_asr.align_blank_id", int(blank_id))
            w.add_str_array("cohere_asr.align_tokens", atokens)
            w.add_str_array("cohere_asr.align_merges", amerges)

        # 1. Exact FP32 Slaney mel filterbank [n_mels, n_fft//2+1]
        mel_fb = slaney_mel_filters(int(fcfg["sampling_rate"]), int(fcfg["n_fft"]), int(fcfg["feature_size"]))
        w.add_tensor("mel_filters", mel_fb, "f32")

        # 2. Encoder Subsampler (tiny convs in exact FP32; large 4096->d_enc linear in target dtype)
        w.add_tensor("enc.sub.conv0.w", rd.get_f32("encoder.pre_encode.conv.0.weight"), "f32")
        w.add_tensor("enc.sub.conv0.b", rd.get_f32("encoder.pre_encode.conv.0.bias"), "f32")
        w.add_tensor("enc.sub.conv1_dw.w", rd.get_f32("encoder.pre_encode.conv.2.weight"), "f32")
        w.add_tensor("enc.sub.conv1_dw.b", rd.get_f32("encoder.pre_encode.conv.2.bias"), "f32")
        w.add_tensor("enc.sub.conv1_pw.w", rd.get_f32("encoder.pre_encode.conv.3.weight").reshape(enc_sub_ch, enc_sub_ch), "f32")
        w.add_tensor("enc.sub.conv1_pw.b", rd.get_f32("encoder.pre_encode.conv.3.bias"), "f32")
        w.add_tensor("enc.sub.conv2_dw.w", rd.get_f32("encoder.pre_encode.conv.5.weight"), "f32")
        w.add_tensor("enc.sub.conv2_dw.b", rd.get_f32("encoder.pre_encode.conv.5.bias"), "f32")
        w.add_tensor("enc.sub.conv2_pw.w", rd.get_f32("encoder.pre_encode.conv.6.weight").reshape(enc_sub_ch, enc_sub_ch), "f32")
        w.add_tensor("enc.sub.conv2_pw.b", rd.get_f32("encoder.pre_encode.conv.6.bias"), "f32")
        w.add_tensor("enc.sub.out.w", rd.get_f32("encoder.pre_encode.out.weight"), dtype)
        w.add_tensor("enc.sub.out.b", rd.get_f32("encoder.pre_encode.out.bias"), "f32")

        # 3. Encoder Conformer layers
        for i in range(enc_layers):
            p = f"encoder.layers.{i}"
            # FFN 1
            w.add_tensor(f"enc.{i}.ff1_norm.w", rd.get_f32(f"{p}.norm_feed_forward1.weight"), "f32")
            w.add_tensor(f"enc.{i}.ff1_gate.w", rd.get_f32(f"{p}.feed_forward1.gate_proj.weight"), dtype)
            w.add_tensor(f"enc.{i}.ff1_gate.b", rd.get_f32(f"{p}.feed_forward1.gate_proj.bias"), "f32")
            w.add_tensor(f"enc.{i}.ff1_up.w", rd.get_f32(f"{p}.feed_forward1.up_proj.weight"), dtype)
            w.add_tensor(f"enc.{i}.ff1_up.b", rd.get_f32(f"{p}.feed_forward1.up_proj.bias"), "f32")
            w.add_tensor(f"enc.{i}.ff1_down.w", rd.get_f32(f"{p}.feed_forward1.down_proj.weight"), dtype)
            w.add_tensor(f"enc.{i}.ff1_down.b", rd.get_f32(f"{p}.feed_forward1.down_proj.bias"), "f32")
            # Self-Attn
            w.add_tensor(f"enc.{i}.att_norm.w", rd.get_f32(f"{p}.norm_self_att.weight"), "f32")
            w.add_tensor(f"enc.{i}.att_q.w", rd.get_f32(f"{p}.self_attn.linear_q.weight"), dtype)
            w.add_tensor(f"enc.{i}.att_k.w", rd.get_f32(f"{p}.self_attn.linear_k.weight"), dtype)
            w.add_tensor(f"enc.{i}.att_v.w", rd.get_f32(f"{p}.self_attn.linear_v.weight"), dtype)
            w.add_tensor(f"enc.{i}.att_o.w", rd.get_f32(f"{p}.self_attn.linear_out.weight"), dtype)
            w.add_tensor(f"enc.{i}.att_o.b", rd.get_f32(f"{p}.self_attn.linear_out.bias"), "f32")
            w.add_tensor(f"enc.{i}.att_q_norm.w", rd.get_f32(f"{p}.self_attn.q_norm.weight"), "f32")
            w.add_tensor(f"enc.{i}.att_k_norm.w", rd.get_f32(f"{p}.self_attn.k_norm.weight"), "f32")
            # Conv module (BN folded into depthwise conv!)
            w.add_tensor(f"enc.{i}.conv_norm.w", rd.get_f32(f"{p}.norm_conv.weight"), "f32")
            w.add_tensor(f"enc.{i}.conv_pw1.w", rd.get_f32(f"{p}.conv.pointwise_conv1.weight").reshape(2 * enc_dim, enc_dim), dtype)
            w.add_tensor(f"enc.{i}.conv_pw1.b", rd.get_f32(f"{p}.conv.pointwise_conv1.bias"), "f32")
            dw_w, dw_b = fold_batchnorm1d(
                rd.get_f32(f"{p}.conv.depthwise_conv.weight"),
                rd.get_f32(f"{p}.conv.depthwise_conv.bias"),
                rd.get_f32(f"{p}.conv.batch_norm.weight"),
                rd.get_f32(f"{p}.conv.batch_norm.bias"),
                rd.get_f32(f"{p}.conv.batch_norm.running_mean"),
                rd.get_f32(f"{p}.conv.batch_norm.running_var"),
                eps=1e-5,
            )
            w.add_tensor(f"enc.{i}.conv_dw.w", dw_w, "f32")  # [enc_dim, conv_k]
            w.add_tensor(f"enc.{i}.conv_dw.b", dw_b, "f32")
            w.add_tensor(f"enc.{i}.conv_pw2.w", rd.get_f32(f"{p}.conv.pointwise_conv2.weight").reshape(enc_dim, enc_dim), dtype)
            w.add_tensor(f"enc.{i}.conv_pw2.b", rd.get_f32(f"{p}.conv.pointwise_conv2.bias"), "f32")
            # FFN 2
            w.add_tensor(f"enc.{i}.ff2_norm.w", rd.get_f32(f"{p}.norm_feed_forward2.weight"), "f32")
            w.add_tensor(f"enc.{i}.ff2_gate.w", rd.get_f32(f"{p}.feed_forward2.gate_proj.weight"), dtype)
            w.add_tensor(f"enc.{i}.ff2_gate.b", rd.get_f32(f"{p}.feed_forward2.gate_proj.bias"), "f32")
            w.add_tensor(f"enc.{i}.ff2_up.w", rd.get_f32(f"{p}.feed_forward2.up_proj.weight"), dtype)
            w.add_tensor(f"enc.{i}.ff2_up.b", rd.get_f32(f"{p}.feed_forward2.up_proj.bias"), "f32")
            w.add_tensor(f"enc.{i}.ff2_down.w", rd.get_f32(f"{p}.feed_forward2.down_proj.weight"), dtype)
            w.add_tensor(f"enc.{i}.ff2_down.b", rd.get_f32(f"{p}.feed_forward2.down_proj.bias"), "f32")

        w.add_tensor("enc.out_norm.w", rd.get_f32("encoder.final_norm.weight"), "f32")
        w.add_tensor("enc.proj.w", rd.get_f32("transf_decoder._decoder.encoder_bridge.weight"), dtype)

        # 4. Decoder
        emb_dtype = "q8_0" if dtype in ("q8_0", "q5_0") else dtype
        w.add_tensor("dec.emb.w", rd.get_f32("transf_decoder._decoder.embedding.token_embedding.weight"), emb_dtype)
        for i in range(dec_layers):
            p = f"transf_decoder._decoder.layers.{i}"
            w.add_tensor(f"dec.{i}.sa_norm.w", rd.get_f32(f"{p}.self_norm.weight"), "f32")
            w.add_tensor(f"dec.{i}.sa_q.w", rd.get_f32(f"{p}.self_attention.q_proj.weight"), dtype)
            w.add_tensor(f"dec.{i}.sa_k.w", rd.get_f32(f"{p}.self_attention.k_proj.weight"), dtype)
            w.add_tensor(f"dec.{i}.sa_v.w", rd.get_f32(f"{p}.self_attention.v_proj.weight"), dtype)
            w.add_tensor(f"dec.{i}.sa_o.w", rd.get_f32(f"{p}.self_attention.o_proj.weight"), dtype)
            w.add_tensor(f"dec.{i}.sa_q_norm.w", rd.get_f32(f"{p}.self_attention.q_norm.weight"), "f32")
            w.add_tensor(f"dec.{i}.sa_k_norm.w", rd.get_f32(f"{p}.self_attention.k_norm.weight"), "f32")

            w.add_tensor(f"dec.{i}.ca_norm.w", rd.get_f32(f"{p}.cross_norm.weight"), "f32")
            w.add_tensor(f"dec.{i}.ca_q.w", rd.get_f32(f"{p}.cross_attention.q_proj.weight"), dtype)
            w.add_tensor(f"dec.{i}.ca_k.w", rd.get_f32(f"{p}.cross_attention.k_proj.weight"), dtype)
            w.add_tensor(f"dec.{i}.ca_v.w", rd.get_f32(f"{p}.cross_attention.v_proj.weight"), dtype)
            w.add_tensor(f"dec.{i}.ca_o.w", rd.get_f32(f"{p}.cross_attention.o_proj.weight"), dtype)
            w.add_tensor(f"dec.{i}.ca_q_norm.w", rd.get_f32(f"{p}.cross_attention.q_norm.weight"), "f32")
            w.add_tensor(f"dec.{i}.ca_k_norm.w", rd.get_f32(f"{p}.cross_attention.k_norm.weight"), "f32")

            w.add_tensor(f"dec.{i}.ffn_norm.w", rd.get_f32(f"{p}.ffn_norm.weight"), "f32")
            w.add_tensor(f"dec.{i}.ffn_gate.w", rd.get_f32(f"{p}.ffn.gate_proj.weight"), dtype)
            w.add_tensor(f"dec.{i}.ffn_up.w", rd.get_f32(f"{p}.ffn.up_proj.weight"), dtype)
            w.add_tensor(f"dec.{i}.ffn_down.w", rd.get_f32(f"{p}.ffn.down_proj.weight"), dtype)
        w.add_tensor("dec.out_norm.w", rd.get_f32("transf_decoder._decoder.final_norm.weight"), "f32")

        # 5. Optional 10 ms Word-Timestamp Alignment Head (CTC + Dilated Boundary Conv)
        if has_align:
            ctc_layer = int(acfg["word_timestamp_layer"])
            ctc_vocab = int(acfg["vocab_size"])
            wb_hidden = int(acfg["hidden_size"])
            wb_dils = [int(x) for x in acfg["word_boundary_dilations"]]
            align_w_dtype = "q8_0" if dtype in ("q8_0", "q5_0") else dtype
            w.add_tensor("align.ctc.w", rd.get_f32(f"aux_ctc.heads.{ctc_layer}.net.1.weight").reshape(ctc_vocab, enc_dim), align_w_dtype)
            w.add_tensor("align.ctc.b", rd.get_f32(f"aux_ctc.heads.{ctc_layer}.net.1.bias"), "f32")
            w.add_tensor("align.enc_proj.w", rd.get_f32("aux_ctc.boundary_head.enc_proj.weight"), "f16")
            w.add_tensor("align.enc_proj.b", rd.get_f32("aux_ctc.boundary_head.enc_proj.bias"), "f32")
            w.add_tensor("align.sub", rd.get_f32("aux_ctc.boundary_head.sub"), "f32")
            w.add_tensor("align.mel_proj.w", rd.get_f32("aux_ctc.boundary_head.mel_proj.weight"), "f16")
            w.add_tensor("align.mel_proj.b", rd.get_f32("aux_ctc.boundary_head.mel_proj.bias"), "f32")
            for b in range(len(wb_dils)):
                bp = f"aux_ctc.boundary_head.blocks.{b}"
                w.add_tensor(f"align.{b}.norm.w", rd.get_f32(f"{bp}.norm.weight"), "f32")
                w.add_tensor(f"align.{b}.norm.b", rd.get_f32(f"{bp}.norm.bias"), "f32")
                w.add_tensor(f"align.{b}.conv.w", rd.get_f32(f"{bp}.conv.weight"), "f16")
                w.add_tensor(f"align.{b}.conv.b", rd.get_f32(f"{bp}.conv.bias"), "f32")
                w.add_tensor(f"align.{b}.pw.w", rd.get_f32(f"{bp}.pw.weight").reshape(wb_hidden, wb_hidden), "f16")
                w.add_tensor(f"align.{b}.pw.b", rd.get_f32(f"{bp}.pw.bias"), "f32")
            w.add_tensor("align.out.w", rd.get_f32("aux_ctc.boundary_head.out.weight").reshape(2, wb_hidden), "f32")
            w.add_tensor("align.out.b", rd.get_f32("aux_ctc.boundary_head.out.bias"), "f32")
    finally:
        rd.close()

    w.write(out_path)
    sz_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Wrote {out_path} ({sz_mb:.2f} MiB, {len(w.tensors)} tensors, dtype={dtype}, align={has_align})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Cohere Transcribe 2.0 / 2.0 Nano to GGUF")
    ap.add_argument("model_dir", type=Path, help="Local Hugging Face snapshot directory")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Output GGUF path")
    ap.add_argument("--dtype", choices=["f32", "f16", "q8_0", "q5_0"], default="q8_0")
    ap.add_argument("--no-align", action="store_true", help="Omit optional 10 ms word-timestamp alignment head")
    args = ap.parse_args()
    convert(args.model_dir, args.out, args.dtype, not args.no_align)


if __name__ == "__main__":
    main()
