#!/usr/bin/env python3
"""Zero-PyTorch converter for BreezeBlue/Breeze-TTS-2 -> GGUF.

Produces TWO clean GGUF files directly from safetensors via numpy (zero PyTorch):
  1. Breeze-TTS-2 main model GGUF (`breeze-tts-2-q8_0.gguf`, further quantizable to
     Q4_K or mixed Q5_0+CP:Q4_K via `llama-voice-cli --quantize`):
     - Strips 1.27 GB of unused weights (`embed_text_tokens.weight` + legacy `codec_model.*`)
     - Stores `te.emb.w` ([262158, 1152]) as Q8_0 (~320 MiB) for lazy disk-seek (0 MiB VRAM!)
     - Pre-adds +1.0 to all T5Gemma2 RMSNorm weights (`(1 + w)` -> standard `x * w`)
     - Transposes & slices `depth_decoder.codebooks_head.weight` [15, 1024, 2051] ->
       15 contiguous `dd.lm_head.0..14.w` [2048, 1024] tensors (valid codec vocab 0..2047)
     - Embeds the Gemma-3 SentencePiece-BPE tokenizer (`tokenizer.json`) into GGUF KV
  2. Mimi 24 kHz 12.5 Hz Speech Encoder GGUF (`breeze-tts-2-encoder-12hz-f16.gguf`, ~140 MiB):
     - Extracts `encoder.*` from `audio_tokenizer/model.safetensors` for zero-Python
       Voice Cloning (`ref_clone_tata`) and Voice Direction (`ref_edit_tata`)
     - Pre-normalizes the 1 semantic + 15 acoustic RVQ codebooks (`embed_sum / max(usage, 1e-5)`)
     - Note: Breeze-TTS-2's `audio_tokenizer` decoder is bit-identical to
       `qwen3-tts-decoder-12hz-f16.gguf` (shared 12.5 Hz -> 24 kHz RVQ decoder!).

Usage:
  python3 tools/convert_breeze_tts_to_gguf.py /home/ahmed/ArifiLabs/cache/breeze-tts-2 \
      --out-dir /home/ahmed/ArifiLabs/cache/breeze-tts-2 --dtype q8_0
"""

from __future__ import annotations

import argparse
import json
import struct
import time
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


class ShardedSafetensors:
    def __init__(self, model_dir: Path) -> None:
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            shard_names = sorted(set(self.weight_map.values()))
        else:
            shard_names = ["model.safetensors"]
            self.weight_map = {}

        self.files: dict[str, tuple[object, dict, int]] = {}
        for sname in shard_names:
            f = open(model_dir / sname, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            self.files[sname] = (f, hdr, 8 + hlen)
            if not idx_path.is_file():
                for k in hdr:
                    if k != "__metadata__":
                        self.weight_map[k] = sname

    def keys(self) -> list[str]:
        return sorted(self.weight_map.keys())

    def read_f32(self, key: str) -> np.ndarray:
        sname = self.weight_map[key]
        f, hdr, base = self.files[sname]
        meta = hdr[key]
        start, end = meta["data_offsets"]
        f.seek(base + start)
        raw = f.read(end - start)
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
        for f, _, _ in self.files.values():
            f.close()


def add_breeze_tokenizer_kvs(w: StreamingGGUFWriter, model_dir: Path, vocab_size: int) -> None:
    tj = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab: dict[str, int] = tj["model"]["vocab"]
    added_tokens: list[dict] = tj.get("added_tokens", [])

    tokens = [""] * vocab_size
    ttypes = [1] * vocab_size  # 1 = normal, 3 = control/special, 6 = byte
    for tok_str, tid in vocab.items():
        if 0 <= tid < vocab_size:
            tokens[tid] = tok_str
            ttypes[tid] = 1
    for at in added_tokens:
        tid = int(at["id"])
        if 0 <= tid < vocab_size:
            tokens[tid] = at["content"]
            if at.get("special", False):
                ttypes[tid] = 3
    # Mark 256 byte-fallback tokens <0x00>..<0xFF>
    byte_base = vocab.get("<0x00>", 238)
    for b in range(256):
        tid = vocab.get(f"<0x{b:02X}>")
        if tid is not None and 0 <= tid < vocab_size:
            ttypes[tid] = 6

    merges_raw = tj["model"]["merges"]
    merges: list[str] = []
    for m in merges_raw:
        if isinstance(m, list):
            merges.append(f"{m[0]} {m[1]}")
        else:
            merges.append(str(m))

    w.add_string("tokenizer.ggml.model", "breeze_gemma3_bpe")
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_i32_array("tokenizer.ggml.token_type", ttypes)
    w.add_str_array("tokenizer.ggml.merges", merges)
    w.add_u32("tokenizer.ggml.bos_token_id", 2)
    w.add_u32("tokenizer.ggml.eos_token_id", 1)
    w.add_u32("tokenizer.ggml.padding_token_id", 0)
    w.add_u32("tokenizer.ggml.unknown_token_id", 3)
    w.add_u32("tokenizer.ggml.byte_token_base", byte_base)
    print(f"  Tokenizer embedded: {vocab_size} tokens, {len(merges)} merges, byte_base={byte_base}")


def map_breeze_tensor_name(k: str) -> tuple[str | None, bool, bool]:
    """Return (gguf_name, add_one_for_gemma_norm, is_norm_f32)."""
    if k == "embed_text_tokens.weight" or k.startswith("codec_model."):
        return None, False, False

    if k == "text_encoder.embed_tokens.weight":
        return "te.emb.w", False, False
    if k == "text_encoder.embed_tokens.eoi_embedding":
        return "te.eoi_emb", False, True
    if k == "text_encoder.norm.weight":
        return "te.norm.w", True, True
    if k == "text_encoder_proj.weight":
        return "te.proj.w", False, False

    if k.startswith("text_encoder.layers."):
        rest = k[len("text_encoder.layers."):]
        lid, sub = rest.split(".", 1)
        te_norm_map = {
            "pre_self_attn_layernorm.weight": "pre_attn_ln.w",
            "post_self_attn_layernorm.weight": "post_attn_ln.w",
            "pre_feedforward_layernorm.weight": "pre_ff_ln.w",
            "post_feedforward_layernorm.weight": "post_ff_ln.w",
            "self_attn.q_norm.weight": "q_norm.w",
            "self_attn.k_norm.weight": "k_norm.w",
        }
        if sub in te_norm_map:
            return f"te.blk.{lid}.{te_norm_map[sub]}", True, True
        te_lin_map = {
            "self_attn.q_proj.weight": "q.w",
            "self_attn.k_proj.weight": "k.w",
            "self_attn.v_proj.weight": "v.w",
            "self_attn.o_proj.weight": "o.w",
            "mlp.gate_proj.weight": "gate.w",
            "mlp.up_proj.weight": "up.w",
            "mlp.down_proj.weight": "down.w",
        }
        if sub in te_lin_map:
            return f"te.blk.{lid}.{te_lin_map[sub]}", False, False
        raise KeyError(f"Unmapped text_encoder tensor: {k}")

    if k == "backbone_model.norm.weight":
        return "bb.norm.w", False, True
    if k == "lm_head.weight":
        return "bb.lm_head.w", False, False
    if k.startswith("backbone_model.layers."):
        rest = k[len("backbone_model.layers."):]
        lid, sub = rest.split(".", 1)
        bb_norm_map = {
            "input_layernorm.weight": "ln1.w",
            "post_attention_layernorm.weight": "ln2.w",
            "self_attn.q_norm.weight": "q_norm.w",
            "self_attn.k_norm.weight": "k_norm.w",
        }
        if sub in bb_norm_map:
            return f"bb.blk.{lid}.{bb_norm_map[sub]}", False, True
        bb_lin_map = {
            "self_attn.q_proj.weight": "q.w",
            "self_attn.k_proj.weight": "k.w",
            "self_attn.v_proj.weight": "v.w",
            "self_attn.o_proj.weight": "o.w",
            "mlp.gate_proj.weight": "gate.w",
            "mlp.up_proj.weight": "up.w",
            "mlp.down_proj.weight": "down.w",
        }
        if sub in bb_lin_map:
            return f"bb.blk.{lid}.{bb_lin_map[sub]}", False, False
        raise KeyError(f"Unmapped backbone_model tensor: {k}")

    if k == "depth_decoder.model.embed_tokens.weight":
        return "dd.emb.w", False, False
    if k == "depth_decoder.model.inputs_embeds_projector.weight":
        return "dd.in_proj.w", False, False
    if k == "depth_decoder.model.norm.weight":
        return "dd.norm.w", False, True
    if k == "depth_decoder.codebooks_head.weight":
        return "__DD_CODEBOOKS_HEAD__", False, False
    if k.startswith("depth_decoder.model.layers."):
        rest = k[len("depth_decoder.model.layers."):]
        lid, sub = rest.split(".", 1)
        dd_norm_map = {
            "input_layernorm.weight": "ln1.w",
            "post_attention_layernorm.weight": "ln2.w",
        }
        if sub in dd_norm_map:
            return f"dd.blk.{lid}.{dd_norm_map[sub]}", False, True
        dd_lin_map = {
            "self_attn.q_proj.weight": "q.w",
            "self_attn.k_proj.weight": "k.w",
            "self_attn.v_proj.weight": "v.w",
            "self_attn.o_proj.weight": "o.w",
            "mlp.gate_proj.weight": "gate.w",
            "mlp.up_proj.weight": "up.w",
            "mlp.down_proj.weight": "down.w",
        }
        if sub in dd_lin_map:
            return f"dd.blk.{lid}.{dd_lin_map[sub]}", False, False
        raise KeyError(f"Unmapped depth_decoder tensor: {k}")

    raise KeyError(f"Unmapped tensor: {k}")


def convert_main_model(model_dir: Path, out_path: Path, dtype: str) -> None:
    t0 = time.monotonic()
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    te_cfg = cfg["text_encoder_config"]
    bb_cfg = cfg["backbone_config"]
    dd_cfg = cfg["depth_decoder_config"]

    lin_gtype = GGML_TYPE_Q8_0 if dtype == "q8_0" else GGML_TYPE_F16
    w = StreamingGGUFWriter()

    w.add_string("general.architecture", "breeze_tts")
    w.add_string("general.name", "Breeze-TTS-2")
    w.add_string("breeze.quant", dtype)

    # Text encoder (26L T5Gemma2)
    w.add_u32("breeze.te.vocab_size", int(te_cfg["vocab_size"]))
    w.add_u32("breeze.te.n_layers", int(te_cfg["num_hidden_layers"]))
    w.add_u32("breeze.te.hidden_size", int(te_cfg["hidden_size"]))
    w.add_u32("breeze.te.inter_size", int(te_cfg["intermediate_size"]))
    w.add_u32("breeze.te.n_heads", int(te_cfg["num_attention_heads"]))
    w.add_u32("breeze.te.n_kv_heads", int(te_cfg["num_key_value_heads"]))
    w.add_u32("breeze.te.head_dim", int(te_cfg["head_dim"]))
    w.add_f32("breeze.te.rms_eps", float(te_cfg["rms_norm_eps"]))
    w.add_f32("breeze.te.query_pre_attn_scalar", float(te_cfg["query_pre_attn_scalar"]))
    w.add_u32("breeze.te.sliding_window", int(te_cfg["sliding_window"]))
    w.add_u32("breeze.te.eoi_token_id", int(te_cfg["eoi_token_index"]))
    w.add_f32("breeze.te.rope_theta_sliding", float(te_cfg["rope_parameters"]["sliding_attention"]["rope_theta"]))
    w.add_f32("breeze.te.rope_theta_full", float(te_cfg["rope_parameters"]["full_attention"]["rope_theta"]))
    w.add_f32("breeze.te.rope_factor_full", float(te_cfg["rope_parameters"]["full_attention"]["factor"]))
    full_layers = [i for i, lt in enumerate(te_cfg["layer_types"]) if lt == "full_attention"]
    w.add_i32_array("breeze.te.full_attn_layers", full_layers)

    # Backbone (28L Qwen3)
    w.add_u32("breeze.bb.n_layers", int(bb_cfg["num_hidden_layers"]))
    w.add_u32("breeze.bb.hidden_size", int(bb_cfg["hidden_size"]))
    w.add_u32("breeze.bb.inter_size", int(bb_cfg["intermediate_size"]))
    w.add_u32("breeze.bb.n_heads", int(bb_cfg["num_attention_heads"]))
    w.add_u32("breeze.bb.n_kv_heads", int(bb_cfg["num_key_value_heads"]))
    w.add_u32("breeze.bb.head_dim", int(bb_cfg["head_dim"]))
    w.add_f32("breeze.bb.rms_eps", float(bb_cfg["rms_norm_eps"]))
    w.add_f32("breeze.bb.rope_theta", float(bb_cfg["rope_theta"]))
    w.add_u32("breeze.num_codebooks", int(cfg["num_codebooks"]))
    w.add_u32("breeze.codebook_size", int(cfg["codec_config"]["codebook_size"]))
    w.add_u32("breeze.audio_vocab_size", int(cfg["audio_vocab_size"]))
    w.add_u32("breeze.backbone_eos_id", int(cfg["vocab_size"]))
    w.add_u32("breeze.codebook_eos_id", int(cfg["codebook_eos_token_id"]))
    w.add_u32("breeze.codebook_pad_id", int(cfg["codebook_pad_token_id"]))
    w.add_u32("breeze.audio_token_id", int(cfg["audio_token_id"]))
    w.add_u32("breeze.audio_eos_token_id", int(cfg["audio_eos_token_id"]))

    # Depth decoder (12L Llama3)
    w.add_u32("breeze.dd.n_layers", int(dd_cfg["num_hidden_layers"]))
    w.add_u32("breeze.dd.hidden_size", int(dd_cfg["hidden_size"]))
    w.add_u32("breeze.dd.inter_size", int(dd_cfg["intermediate_size"]))
    w.add_u32("breeze.dd.n_heads", int(dd_cfg["num_attention_heads"]))
    w.add_u32("breeze.dd.n_kv_heads", int(dd_cfg["num_key_value_heads"]))
    w.add_u32("breeze.dd.head_dim", int(dd_cfg["head_dim"]))
    w.add_f32("breeze.dd.rms_eps", float(dd_cfg["rms_norm_eps"]))
    w.add_f32("breeze.dd.rope_theta", float(dd_cfg["rope_theta"]))
    dd_rs = dd_cfg["rope_scaling"]
    w.add_f32("breeze.dd.rope_factor", float(dd_rs["factor"]))
    w.add_f32("breeze.dd.rope_low_freq_factor", float(dd_rs["low_freq_factor"]))
    w.add_f32("breeze.dd.rope_high_freq_factor", float(dd_rs["high_freq_factor"]))
    w.add_u32("breeze.dd.rope_orig_max_pos", int(dd_rs["original_max_position_embeddings"]))

    add_breeze_tokenizer_kvs(w, model_dir, int(te_cfg["vocab_size"]))

    st = ShardedSafetensors(model_dir)
    stripped = 0
    kept = 0
    for k in st.keys():
        dst_name, add_one, is_norm_f32 = map_breeze_tensor_name(k)
        if dst_name is None:
            stripped += 1
            continue
        arr = st.read_f32(k)
        if dst_name == "__DD_CODEBOOKS_HEAD__":
            # [15, 1024, 2051] -> 15 x [2048, 1024] (transposed for ggml_mul_mat, sliced to valid 0..2047)
            assert arr.shape == (15, 1024, 2051), f"Unexpected codebooks_head shape {arr.shape}"
            for i in range(15):
                wi = np.ascontiguousarray(arr[i, :, :2048].T, dtype=np.float32)  # [2048, 1024]
                w.add_tensor(f"dd.lm_head.{i}.w", wi, lin_gtype)
                kept += 1
            continue

        if add_one:
            arr = arr + 1.0

        if is_norm_f32:
            gtype = GGML_TYPE_F32
        elif dst_name in ("te.emb.w", "dd.emb.w"):
            # Always Q8_0 for compact disk-seek / host audio table
            gtype = GGML_TYPE_Q8_0
        elif dst_name == "dd.in_proj.w":
            gtype = GGML_TYPE_F16
        elif arr.ndim == 2 and arr.shape[-1] % 32 == 0:
            gtype = lin_gtype
        else:
            gtype = GGML_TYPE_F16

        w.add_tensor(dst_name, arr, gtype)
        kept += 1

    st.close()
    print(f"Writing {out_path} ({kept} tensors kept, {stripped} unused stripped)...")
    w.write(out_path)
    sz_mib = out_path.stat().st_size / (1024 * 1024)
    print(f"Done main model: {out_path} ({sz_mib:.1f} MiB) in {time.monotonic() - t0:.1f} s")


def convert_mimi_encoder(model_dir: Path, out_path: Path) -> None:
    t0 = time.monotonic()
    tok_dir = model_dir / "audio_tokenizer"
    cfg = json.loads((tok_dir / "config.json").read_text(encoding="utf-8"))
    ecfg = cfg["encoder_config"]
    st = ShardedSafetensors(tok_dir)

    w = StreamingGGUFWriter()
    w.add_string("general.architecture", "qwen3_tts_encoder_12hz")
    w.add_string("general.name", "Mimi-12.5Hz-Encoder-24kHz")
    w.add_u32("enc.sample_rate", int(cfg["input_sample_rate"]))
    w.add_u32("enc.downsample_rate", int(cfg["encode_downsample_rate"]))
    w.add_u32("enc.num_quantizers", int(cfg["encoder_valid_num_quantizers"]))
    w.add_u32("enc.codebook_size", int(ecfg["codebook_size"]))
    w.add_u32("enc.codebook_dim", int(ecfg["codebook_dim"]))
    w.add_u32("enc.hidden_size", int(ecfg["hidden_size"]))
    w.add_u32("enc.inter_size", int(ecfg["intermediate_size"]))
    w.add_u32("enc.n_layers", int(ecfg["num_hidden_layers"]))
    w.add_u32("enc.n_heads", int(ecfg["num_attention_heads"]))
    w.add_u32("enc.head_dim", int(ecfg["head_dim"]))
    w.add_u32("enc.sliding_window", int(ecfg["sliding_window"]))
    w.add_f32("enc.norm_eps", float(ecfg["norm_eps"]))
    w.add_f32("enc.rope_theta", float(ecfg["rope_theta"]))

    # SEANet encoder convolutions (keep Conv1d weights as F16 [OC, IC, K] -> ggml ne=[K, IC, OC])
    w.add_tensor("enc.seanet.c0.w", st.read_f32("encoder.encoder.layers.0.conv.weight"), GGML_TYPE_F16)
    w.add_tensor("enc.seanet.c0.b", st.read_f32("encoder.encoder.layers.0.conv.bias"), GGML_TYPE_F32)

    stages = [(1, 3), (4, 6), (7, 9), (10, 12)]  # (resnet_layer_idx, down_conv_layer_idx)
    for s, (r_idx, d_idx) in enumerate(stages):
        w.add_tensor(f"enc.seanet.s{s}.r1.w", st.read_f32(f"encoder.encoder.layers.{r_idx}.block.1.conv.weight"), GGML_TYPE_F16)
        w.add_tensor(f"enc.seanet.s{s}.r1.b", st.read_f32(f"encoder.encoder.layers.{r_idx}.block.1.conv.bias"), GGML_TYPE_F32)
        # r2 is k=1 Conv1d [OC, IC, 1] -> store as 2D [OC, IC] F16 for direct ggml_mul_mat
        r2w = st.read_f32(f"encoder.encoder.layers.{r_idx}.block.3.conv.weight")[:, :, 0]
        w.add_tensor(f"enc.seanet.s{s}.r2.w", r2w, GGML_TYPE_F16)
        w.add_tensor(f"enc.seanet.s{s}.r2.b", st.read_f32(f"encoder.encoder.layers.{r_idx}.block.3.conv.bias"), GGML_TYPE_F32)
        w.add_tensor(f"enc.seanet.s{s}.down.w", st.read_f32(f"encoder.encoder.layers.{d_idx}.conv.weight"), GGML_TYPE_F16)
        w.add_tensor(f"enc.seanet.s{s}.down.b", st.read_f32(f"encoder.encoder.layers.{d_idx}.conv.bias"), GGML_TYPE_F32)

    w.add_tensor("enc.seanet.c_out.w", st.read_f32("encoder.encoder.layers.14.conv.weight"), GGML_TYPE_F16)
    w.add_tensor("enc.seanet.c_out.b", st.read_f32("encoder.encoder.layers.14.conv.bias"), GGML_TYPE_F32)

    # 8-layer causal sliding-window encoder transformer
    for l in range(int(ecfg["num_hidden_layers"])):
        pfx = f"encoder.encoder_transformer.layers.{l}"
        w.add_tensor(f"enc.xfmr.blk.{l}.ln1.w", st.read_f32(f"{pfx}.input_layernorm.weight"), GGML_TYPE_F32)
        w.add_tensor(f"enc.xfmr.blk.{l}.ln1.b", st.read_f32(f"{pfx}.input_layernorm.bias"), GGML_TYPE_F32)
        w.add_tensor(f"enc.xfmr.blk.{l}.q.w", st.read_f32(f"{pfx}.self_attn.q_proj.weight"), GGML_TYPE_F16)
        w.add_tensor(f"enc.xfmr.blk.{l}.k.w", st.read_f32(f"{pfx}.self_attn.k_proj.weight"), GGML_TYPE_F16)
        w.add_tensor(f"enc.xfmr.blk.{l}.v.w", st.read_f32(f"{pfx}.self_attn.v_proj.weight"), GGML_TYPE_F16)
        w.add_tensor(f"enc.xfmr.blk.{l}.o.w", st.read_f32(f"{pfx}.self_attn.o_proj.weight"), GGML_TYPE_F16)
        w.add_tensor(f"enc.xfmr.blk.{l}.ls1", st.read_f32(f"{pfx}.self_attn_layer_scale.scale"), GGML_TYPE_F32)
        w.add_tensor(f"enc.xfmr.blk.{l}.ln2.w", st.read_f32(f"{pfx}.post_attention_layernorm.weight"), GGML_TYPE_F32)
        w.add_tensor(f"enc.xfmr.blk.{l}.ln2.b", st.read_f32(f"{pfx}.post_attention_layernorm.bias"), GGML_TYPE_F32)
        w.add_tensor(f"enc.xfmr.blk.{l}.fc1.w", st.read_f32(f"{pfx}.mlp.fc1.weight"), GGML_TYPE_F16)
        w.add_tensor(f"enc.xfmr.blk.{l}.fc2.w", st.read_f32(f"{pfx}.mlp.fc2.weight"), GGML_TYPE_F16)
        w.add_tensor(f"enc.xfmr.blk.{l}.ls2", st.read_f32(f"{pfx}.mlp_layer_scale.scale"), GGML_TYPE_F32)

    # 25 Hz -> 12.5 Hz downsample conv (no bias)
    w.add_tensor("enc.down.w", st.read_f32("encoder.downsample.conv.weight"), GGML_TYPE_F16)

    # Split RVQ: 1 semantic + 15 acoustic (pre-normalized embed_sum / max(cluster_usage, 1e-5))
    sem_in = st.read_f32("encoder.quantizer.semantic_residual_vector_quantizer.input_proj.weight")[:, :, 0]
    w.add_tensor("enc.vq.sem.in_proj.w", sem_in, GGML_TYPE_F32)
    sem_es = st.read_f32("encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.embed_sum")
    sem_cu = np.maximum(st.read_f32("encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.cluster_usage"), 1e-5)
    w.add_tensor("enc.vq.sem.cb", sem_es / sem_cu[:, None], GGML_TYPE_F32)

    ac_in = st.read_f32("encoder.quantizer.acoustic_residual_vector_quantizer.input_proj.weight")[:, :, 0]
    w.add_tensor("enc.vq.ac.in_proj.w", ac_in, GGML_TYPE_F32)
    n_ac = int(cfg["encoder_valid_num_quantizers"]) - 1
    for i in range(n_ac):
        es = st.read_f32(f"encoder.quantizer.acoustic_residual_vector_quantizer.layers.{i}.codebook.embed_sum")
        cu = np.maximum(st.read_f32(f"encoder.quantizer.acoustic_residual_vector_quantizer.layers.{i}.codebook.cluster_usage"), 1e-5)
        w.add_tensor(f"enc.vq.ac.cb.{i}", es / cu[:, None], GGML_TYPE_F32)

    st.close()
    print(f"Writing {out_path} ({len(w.tensors)} tensors)...")
    w.write(out_path)
    sz_mib = out_path.stat().st_size / (1024 * 1024)
    print(f"Done Mimi encoder: {out_path} ({sz_mib:.1f} MiB) in {time.monotonic() - t0:.1f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert BreezeBlue/Breeze-TTS-2 to GGUF (zero PyTorch)")
    ap.add_argument("model_dir", type=Path, help="Path to Breeze-TTS-2 HuggingFace checkpoint directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: model_dir)")
    ap.add_argument("--dtype", choices=["q8_0", "f16"], default="q8_0", help="Linear weight dtype (default: q8_0)")
    ap.add_argument("--skip-main", action="store_true", help="Skip main model conversion")
    ap.add_argument("--skip-encoder", action="store_true", help="Skip Mimi 12.5Hz encoder conversion")
    args = ap.parse_args()

    out_dir = args.out_dir or args.model_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_main:
        convert_main_model(args.model_dir, out_dir / f"breeze-tts-2-{args.dtype}.gguf", args.dtype)
    if not args.skip_encoder:
        convert_mimi_encoder(args.model_dir, out_dir / "breeze-tts-2-encoder-12hz-f16.gguf")


if __name__ == "__main__":
    main()
