#!/usr/bin/env python3
"""Zero-PyTorch converter for Apache-2.0 Qwen/Qwen3-TTS-12Hz (0.6B / 1.7B CustomVoice / VoiceDesign / Base) -> GGUF.

Produces TWO clean GGUF files (no PyTorch required, reads BF16/F32 safetensors directly via numpy):
  1. Talker + CodePredictor + Qwen3 BPE tokenizer GGUF (F16 or Q8_0; further quantizable to Q4_K via llama-voice-cli --quantize)
  2. Shared 12 Hz Speech Decoder GGUF (F16 or Q8_0, ~240 MiB F16):
     - Pre-normalizes EuclideanCodebook (embedding_sum / clamp(cluster_usage, 1e-5))
       and fuses output_proj directly into 16 [2048, 512] F16 lookup tables
     - Precomputes SnakeBeta a = exp(alpha), inv_b = 1 / (exp(beta) + 1e-9)
     - Packs ConvTranspose1d weights as F16 [OC*K, IC] for fast Vulkan GEMM + ggml_col2im_1d

Usage:
  python3 tools/convert_qwen3_tts_to_gguf.py /home/ahmed/ArifiLabs/cache/qwen3-tts/1.7B-CustomVoice \
      --out-dir /home/ahmed/ArifiLabs/cache/qwen3-tts --dtype q8_0 --decoder-dtype f16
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
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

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
    d_safe = np.where(d > 1e-12, d, 1.0)
    inv_d = np.where(d > 1e-12, 1.0 / d_safe, 0.0)[:, None]
    qs = np.clip(np.rint(blocks * inv_d), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


class StreamingGGUFWriter:
    """Writes GGUF tensors directly from numpy arrays with low peak RAM."""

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

    def add_i32(self, key: str, val: int) -> None:
        self.kvs.append((key, GGUF_TYPE_INT32, struct.pack("<i", int(val))))

    def add_f32(self, key: str, val: float) -> None:
        self.kvs.append((key, GGUF_TYPE_FLOAT32, struct.pack("<f", float(val))))

    def add_str_array(self, key: str, vals: list[str]) -> None:
        parts = [struct.pack("<IQ", GGUF_TYPE_STRING, len(vals))]
        for v in vals:
            parts.append(self._pack_str(v))
        self.kvs.append((key, GGUF_TYPE_ARRAY, b"".join(parts)))

    def add_i32_array(self, key: str, vals: list[int]) -> None:
        arr = np.asarray(vals, dtype="<i4").tobytes()
        self.kvs.append((key, GGUF_TYPE_ARRAY, struct.pack("<IQ", GGUF_TYPE_INT32, len(vals)) + arr))

    def add_tensor(self, name: str, arr: np.ndarray, ggml_type: int) -> None:
        if len(name.encode("utf-8")) >= 64:
            raise ValueError(f"GGUF tensor name too long ({len(name)} >= 64): {name}")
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


class SafetensorsReader:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.f = open(path, "rb")
        hlen = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(hlen))
        self.base = 8 + hlen

    def keys(self) -> list[str]:
        return [k for k in self.hdr.keys() if k != "__metadata__"]

    def read_f32(self, key: str) -> np.ndarray:
        meta = self.hdr[key]
        start, end = meta["data_offsets"]
        self.f.seek(self.base + start)
        raw = self.f.read(end - start)
        dt = meta["dtype"]
        shape = meta["shape"]
        if dt == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        if dt == "F16":
            return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
        raise ValueError(f"Unsupported safetensors dtype {dt} for {key}")

    def close(self) -> None:
        self.f.close()


def add_qwen3_tokenizer_kvs(w: StreamingGGUFWriter, model_dir: Path, vocab_size: int) -> None:
    vocab = json.load(open(model_dir / "vocab.json", encoding="utf-8"))
    tok_cfg = json.load(open(model_dir / "tokenizer_config.json", encoding="utf-8"))
    added = tok_cfg.get("added_tokens_decoder", {})

    tokens = [""] * vocab_size
    ttypes = [1] * vocab_size  # 1 = normal, 3 = special/control
    for tok_str, tid in vocab.items():
        if 0 <= tid < vocab_size:
            tokens[tid] = tok_str
            ttypes[tid] = 1
    for tid_s, meta in added.items():
        tid = int(tid_s)
        if 0 <= tid < vocab_size:
            tokens[tid] = meta["content"]
            ttypes[tid] = 3

    merges: list[str] = []
    with open(model_dir / "merges.txt", encoding="utf-8") as mf:
        for line in mf:
            line = line.rstrip("\r\n")
            if not line or line.startswith("#version:"):
                continue
            merges.append(line)

    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_i32_array("tokenizer.ggml.token_type", ttypes)
    w.add_str_array("tokenizer.ggml.merges", merges)
    w.add_u32("tokenizer.ggml.eos_token_id", 151645)
    w.add_u32("tokenizer.ggml.padding_token_id", 151643)


def shorten_talker_name(k: str) -> str:
    s = k
    s = s.replace("talker.code_predictor.model.", "cp.")
    s = s.replace("talker.code_predictor.", "cp.")
    s = s.replace("talker.model.", "tk.")
    s = s.replace("talker.", "tk.")
    s = s.replace(".self_attn.", ".attn.")
    s = s.replace(".post_attention_layernorm.", ".post_ln.")
    s = s.replace(".input_layernorm.", ".in_ln.")
    s = s.replace("small_to_mtp_projection", "mtp_proj")
    s = s.replace("text_projection.linear_fc", "text_proj.fc")
    return s


def convert_talker(model_dir: Path, out_path: Path, dtype: str) -> None:
    qtype = {"f32": GGML_TYPE_F32, "f16": GGML_TYPE_F16, "q8_0": GGML_TYPE_Q8_0}[dtype]
    cfg = json.load(open(model_dir / "config.json", encoding="utf-8"))
    tc = cfg["talker_config"]
    cp = tc["code_predictor_config"]

    w = StreamingGGUFWriter()
    w.add_string("general.architecture", "qwen3_tts")
    w.add_string("general.name", f"Qwen3-TTS-12Hz-{cfg.get('tts_model_size', '1b7')}-{cfg.get('tts_model_type', 'custom_voice')}")
    w.add_string("qwen3_tts.model_size", str(cfg.get("tts_model_size", "1b7")))
    w.add_string("qwen3_tts.model_type", str(cfg.get("tts_model_type", "custom_voice")))
    w.add_string("qwen3_tts.quant", dtype)

    # Special text token IDs
    w.add_u32("qwen3_tts.im_start_id", cfg.get("im_start_token_id", 151644))
    w.add_u32("qwen3_tts.im_end_id", cfg.get("im_end_token_id", 151645))
    w.add_u32("qwen3_tts.assistant_id", cfg.get("assistant_token_id", 77091))
    w.add_u32("qwen3_tts.tts_pad_id", cfg.get("tts_pad_token_id", 151671))
    w.add_u32("qwen3_tts.tts_bos_id", cfg.get("tts_bos_token_id", 151672))
    w.add_u32("qwen3_tts.tts_eos_id", cfg.get("tts_eos_token_id", 151673))

    # Talker config
    w.add_u32("qwen3_tts.talker.n_layers", tc["num_hidden_layers"])
    w.add_u32("qwen3_tts.talker.hidden_size", tc["hidden_size"])
    w.add_u32("qwen3_tts.talker.intermediate_size", tc["intermediate_size"])
    w.add_u32("qwen3_tts.talker.n_heads", tc["num_attention_heads"])
    w.add_u32("qwen3_tts.talker.n_kv_heads", tc["num_key_value_heads"])
    w.add_u32("qwen3_tts.talker.head_dim", tc.get("head_dim", 128))
    w.add_u32("qwen3_tts.talker.vocab_size", tc["vocab_size"])
    w.add_u32("qwen3_tts.talker.text_vocab_size", tc["text_vocab_size"])
    w.add_u32("qwen3_tts.talker.text_hidden_size", tc["text_hidden_size"])
    w.add_u32("qwen3_tts.talker.num_code_groups", tc["num_code_groups"])
    w.add_f32("qwen3_tts.talker.rms_norm_eps", float(tc.get("rms_norm_eps", 1e-6)))
    w.add_f32("qwen3_tts.talker.rope_theta", float(tc.get("rope_theta", 1000000.0)))
    w.add_u32("qwen3_tts.talker.codec_pad_id", tc["codec_pad_id"])
    w.add_u32("qwen3_tts.talker.codec_bos_id", tc["codec_bos_id"])
    w.add_u32("qwen3_tts.talker.codec_eos_id", tc["codec_eos_token_id"])
    w.add_u32("qwen3_tts.talker.codec_think_id", tc["codec_think_id"])
    w.add_u32("qwen3_tts.talker.codec_nothink_id", tc["codec_nothink_id"])
    w.add_u32("qwen3_tts.talker.codec_think_bos_id", tc["codec_think_bos_id"])
    w.add_u32("qwen3_tts.talker.codec_think_eos_id", tc["codec_think_eos_id"])

    # CodePredictor config
    w.add_u32("qwen3_tts.cp.n_layers", cp["num_hidden_layers"])
    w.add_u32("qwen3_tts.cp.hidden_size", cp["hidden_size"])
    w.add_u32("qwen3_tts.cp.intermediate_size", cp["intermediate_size"])
    w.add_u32("qwen3_tts.cp.n_heads", cp["num_attention_heads"])
    w.add_u32("qwen3_tts.cp.n_kv_heads", cp["num_key_value_heads"])
    w.add_u32("qwen3_tts.cp.head_dim", cp.get("head_dim", 128))
    w.add_u32("qwen3_tts.cp.vocab_size", cp["vocab_size"])
    w.add_f32("qwen3_tts.cp.rms_norm_eps", float(cp.get("rms_norm_eps", 1e-6)))
    w.add_f32("qwen3_tts.cp.rope_theta", float(cp.get("rope_theta", 1000000.0)))

    # Speaker & Language maps as JSON strings in metadata
    w.add_string("qwen3_tts.speakers_json", json.dumps(tc.get("spk_id", {})))
    w.add_string("qwen3_tts.speaker_dialects_json", json.dumps(tc.get("spk_is_dialect", {})))
    w.add_string("qwen3_tts.languages_json", json.dumps(tc.get("codec_language_id", {})))

    add_qwen3_tokenizer_kvs(w, model_dir, tc["text_vocab_size"])

    sr = SafetensorsReader(model_dir / "model.safetensors")
    try:
        for k in sorted(sr.keys()):
            arr = sr.read_f32(k)
            gk = shorten_talker_name(k)
            if k == "talker.model.text_embedding.weight":
                # Kept on host mmap/RAM by C++ runtime (0 MiB GPU VRAM); Q8_0 cuts file size in half!
                w.add_tensor(gk, arr, GGML_TYPE_Q8_0 if qtype == GGML_TYPE_Q8_0 else GGML_TYPE_F16)
            elif arr.ndim == 1 or k.endswith(".bias") or "norm" in k:
                w.add_tensor(gk, arr, GGML_TYPE_F32)
            elif k.endswith("codec_embedding.weight") or ".codec_embedding." in k:
                w.add_tensor(gk, arr, GGML_TYPE_F16 if qtype != GGML_TYPE_F32 else GGML_TYPE_F32)
            else:
                if qtype == GGML_TYPE_Q8_0 and arr.shape[-1] % 32 == 0:
                    w.add_tensor(gk, arr, GGML_TYPE_Q8_0)
                elif qtype == GGML_TYPE_F16:
                    w.add_tensor(gk, arr, GGML_TYPE_F16)
                else:
                    w.add_tensor(gk, arr, GGML_TYPE_F32)
    finally:
        sr.close()

    w.write(out_path)
    sz = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote Talker GGUF: {out_path} ({sz:.2f} MiB, {len(w.tensors)} tensors, dtype={dtype})")


def convert_decoder(tok_dir: Path, out_path: Path, dtype: str) -> None:
    qtype = {"f32": GGML_TYPE_F32, "f16": GGML_TYPE_F16, "q8_0": GGML_TYPE_Q8_0}[dtype]
    cfg = json.load(open(tok_dir / "config.json", encoding="utf-8"))
    dc = cfg["decoder_config"]

    w = StreamingGGUFWriter()
    w.add_string("general.architecture", "qwen3_tts_decoder_12hz")
    w.add_string("general.name", "Qwen3-TTS-Tokenizer-12Hz-Decoder")
    w.add_string("qwen3_dec.quant", dtype)
    w.add_u32("qwen3_dec.sample_rate", cfg.get("output_sample_rate", 24000))
    w.add_u32("qwen3_dec.upsample_total", cfg.get("decode_upsample_rate", 1920))
    w.add_u32("qwen3_dec.num_quantizers", dc["num_quantizers"])
    w.add_u32("qwen3_dec.codebook_size", dc["codebook_size"])
    w.add_u32("qwen3_dec.codebook_dim", dc["codebook_dim"])
    w.add_u32("qwen3_dec.latent_dim", dc["latent_dim"])
    w.add_u32("qwen3_dec.decoder_dim", dc["decoder_dim"])
    w.add_u32("qwen3_dec.n_layers", dc["num_hidden_layers"])
    w.add_u32("qwen3_dec.hidden_size", dc["hidden_size"])
    w.add_u32("qwen3_dec.intermediate_size", dc["intermediate_size"])
    w.add_u32("qwen3_dec.n_heads", dc["num_attention_heads"])
    w.add_u32("qwen3_dec.n_kv_heads", dc["num_key_value_heads"])
    w.add_u32("qwen3_dec.head_dim", dc["head_dim"])
    w.add_u32("qwen3_dec.sliding_window", dc["sliding_window"])
    w.add_f32("qwen3_dec.rms_norm_eps", float(dc.get("rms_norm_eps", 1e-5)))
    w.add_f32("qwen3_dec.rope_theta", float(dc.get("rope_theta", 10000.0)))

    sr = SafetensorsReader(tok_dir / "model.safetensors")
    try:
        # 1. Pre-normalize & project 16 RVQ codebooks directly into [2048, 512] F16 lookup tables!
        out_proj_0 = sr.read_f32("decoder.quantizer.rvq_first.output_proj.weight")[:, :, 0]  # [512, 256]
        emb0_sum = sr.read_f32("decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum")
        emb0_use = sr.read_f32("decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage")
        cb0 = (emb0_sum / np.maximum(emb0_use, 1e-5)[:, None]) @ out_proj_0.T  # [2048, 512]
        w.add_tensor("dec.rvq.0", cb0, GGML_TYPE_F16)

        out_proj_r = sr.read_f32("decoder.quantizer.rvq_rest.output_proj.weight")[:, :, 0]  # [512, 256]
        for i in range(15):
            es = sr.read_f32(f"decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum")
            eu = sr.read_f32(f"decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage")
            cbi = (es / np.maximum(eu, 1e-5)[:, None]) @ out_proj_r.T  # [2048, 512]
            w.add_tensor(f"dec.rvq.{i + 1}", cbi, GGML_TYPE_F16)

        def add_conv(name: str, arr: np.ndarray, force_f32: bool = False) -> None:
            if force_f32 or qtype == GGML_TYPE_F32:
                w.add_tensor(name, arr, GGML_TYPE_F32)
            else:
                w.add_tensor(name, arr, GGML_TYPE_F16)

        def add_trans_conv(name_prefix: str, weight_key: str, bias_key: str) -> None:
            # PyTorch ConvTranspose1d weight is [IC, OC, K].
            # Pre-pack GEMM weight [OC * K, IC] F16 for fast ggml_mul_mat + ggml_col2im_1d!
            wt = sr.read_f32(weight_key)  # [IC, OC, K]
            ic, oc, k = wt.shape
            w_gemm = np.transpose(wt, (1, 2, 0)).reshape(oc * k, ic)  # [OC*K, IC]
            add_conv(name_prefix + ".w_gemm", w_gemm, force_f32=(qtype == GGML_TYPE_F32))
            w.add_tensor(name_prefix + ".b", sr.read_f32(bias_key), GGML_TYPE_F32)

        def add_snake(name_prefix: str, key_prefix: str) -> None:
            alpha = sr.read_f32(key_prefix + ".alpha").astype(np.float64)
            beta = sr.read_f32(key_prefix + ".beta").astype(np.float64)
            a = np.exp(alpha).astype(np.float32)
            inv_b = (1.0 / (np.exp(beta) + 1e-9)).astype(np.float32)
            w.add_tensor(name_prefix + ".a", a, GGML_TYPE_F32)
            w.add_tensor(name_prefix + ".inv_b", inv_b, GGML_TYPE_F32)

        # 2. pre_conv
        add_conv("dec.pre_conv.w", sr.read_f32("decoder.pre_conv.conv.weight"))
        w.add_tensor("dec.pre_conv.b", sr.read_f32("decoder.pre_conv.conv.bias"), GGML_TYPE_F32)

        # 3. pre_transformer (8 layers)
        def add_lin(name: str, key: str) -> None:
            arr = sr.read_f32(key)
            if qtype == GGML_TYPE_Q8_0 and arr.ndim == 2 and arr.shape[-1] % 32 == 0:
                w.add_tensor(name, arr, GGML_TYPE_Q8_0)
            elif qtype == GGML_TYPE_F16 and arr.ndim == 2:
                w.add_tensor(name, arr, GGML_TYPE_F16)
            else:
                w.add_tensor(name, arr, GGML_TYPE_F32)

        add_lin("dec.pt.in_proj.w", "decoder.pre_transformer.input_proj.weight")
        w.add_tensor("dec.pt.in_proj.b", sr.read_f32("decoder.pre_transformer.input_proj.bias"), GGML_TYPE_F32)
        add_lin("dec.pt.out_proj.w", "decoder.pre_transformer.output_proj.weight")
        w.add_tensor("dec.pt.out_proj.b", sr.read_f32("decoder.pre_transformer.output_proj.bias"), GGML_TYPE_F32)
        w.add_tensor("dec.pt.norm.w", sr.read_f32("decoder.pre_transformer.norm.weight"), GGML_TYPE_F32)

        for l in range(dc["num_hidden_layers"]):
            lp = f"decoder.pre_transformer.layers.{l}."
            op = f"dec.pt.l{l}."
            w.add_tensor(op + "ln1.w", sr.read_f32(lp + "input_layernorm.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "ln2.w", sr.read_f32(lp + "post_attention_layernorm.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "attn_ls", sr.read_f32(lp + "self_attn_layer_scale.scale"), GGML_TYPE_F32)
            w.add_tensor(op + "mlp_ls", sr.read_f32(lp + "mlp_layer_scale.scale"), GGML_TYPE_F32)
            add_lin(op + "q.w", lp + "self_attn.q_proj.weight")
            add_lin(op + "k.w", lp + "self_attn.k_proj.weight")
            add_lin(op + "v.w", lp + "self_attn.v_proj.weight")
            add_lin(op + "o.w", lp + "self_attn.o_proj.weight")
            add_lin(op + "gate.w", lp + "mlp.gate_proj.weight")
            add_lin(op + "up.w", lp + "mlp.up_proj.weight")
            add_lin(op + "down.w", lp + "mlp.down_proj.weight")

        # 4. 2x Upsample blocks (CausalTransConvNet + ConvNeXtBlock)
        for u in range(2):
            up = f"decoder.upsample.{u}."
            op = f"dec.up.{u}."
            add_trans_conv(op + "tc", up + "0.conv.weight", up + "0.conv.bias")
            w.add_tensor(op + "dw.w", sr.read_f32(up + "1.dwconv.conv.weight")[:, 0, :], GGML_TYPE_F32)  # [1024, 7]
            w.add_tensor(op + "dw.b", sr.read_f32(up + "1.dwconv.conv.bias"), GGML_TYPE_F32)
            w.add_tensor(op + "ln.w", sr.read_f32(up + "1.norm.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "ln.b", sr.read_f32(up + "1.norm.bias"), GGML_TYPE_F32)
            add_lin(op + "pw1.w", up + "1.pwconv1.weight")
            w.add_tensor(op + "pw1.b", sr.read_f32(up + "1.pwconv1.bias"), GGML_TYPE_F32)
            add_lin(op + "pw2.w", up + "1.pwconv2.weight")
            w.add_tensor(op + "pw2.b", sr.read_f32(up + "1.pwconv2.bias"), GGML_TYPE_F32)
            w.add_tensor(op + "gamma", sr.read_f32(up + "1.gamma"), GGML_TYPE_F32)

        # 5. BigVGAN Causal SnakeBeta Decoder ([8, 5, 4, 3])
        add_conv("dec.conv_in.w", sr.read_f32("decoder.decoder.0.conv.weight"))
        w.add_tensor("dec.conv_in.b", sr.read_f32("decoder.decoder.0.conv.bias"), GGML_TYPE_F32)
        for b in range(4):
            bp = f"decoder.decoder.{b + 1}.block."
            op = f"dec.b{b}."
            add_snake(op + "snake0", bp + "0")
            add_trans_conv(op + "tc", bp + "1.conv.weight", bp + "1.conv.bias")
            for r in range(3):
                rp = f"{bp}{r + 2}."
                ro = f"{op}r{r}."
                add_snake(ro + "act1", rp + "act1")
                add_conv(ro + "c1.w", sr.read_f32(rp + "conv1.conv.weight"))
                w.add_tensor(ro + "c1.b", sr.read_f32(rp + "conv1.conv.bias"), GGML_TYPE_F32)
                add_snake(ro + "act2", rp + "act2")
                add_conv(ro + "c2.w", sr.read_f32(rp + "conv2.conv.weight")[:, :, 0])  # [OC, OC] k=1
                w.add_tensor(ro + "c2.b", sr.read_f32(rp + "conv2.conv.bias"), GGML_TYPE_F32)

        add_snake("dec.snake_out", "decoder.decoder.5")
        add_conv("dec.conv_out.w", sr.read_f32("decoder.decoder.6.conv.weight"), force_f32=True)
        w.add_tensor("dec.conv_out.b", sr.read_f32("decoder.decoder.6.conv.bias"), GGML_TYPE_F32)
    finally:
        sr.close()

    w.write(out_path)
    sz = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote 12Hz Decoder GGUF: {out_path} ({sz:.2f} MiB, {len(w.tensors)} tensors, dtype={dtype})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path, help="Path to HF Qwen3-TTS-12Hz directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for GGUFs")
    ap.add_argument("--dtype", choices=["f32", "f16", "q8_0"], default="q8_0")
    ap.add_argument("--decoder-dtype", choices=["f32", "f16", "q8_0"], default="f16")
    ap.add_argument("--skip-decoder", action="store_true")
    args = ap.parse_args()

    cfg = json.load(open(args.model_dir / "config.json", encoding="utf-8"))
    tag = f"{cfg.get('tts_model_size', '1b7')}-{cfg.get('tts_model_type', 'custom_voice').replace('_', '')}"
    talker_out = args.out_dir / f"qwen3-tts-{tag}-{args.dtype}.gguf"
    convert_talker(args.model_dir, talker_out, args.dtype)

    tok_dir = args.model_dir / "speech_tokenizer"
    if not args.skip_decoder and (tok_dir / "model.safetensors").exists():
        dec_out = args.out_dir / f"qwen3-tts-decoder-12hz-{args.decoder_dtype}.gguf"
        convert_decoder(tok_dir, dec_out, args.decoder_dtype)


if __name__ == "__main__":
    main()
