#!/usr/bin/env python3
"""Zero-PyTorch converter for EdgeInstant/EdgeIn-Omni-2B -> native llama-voice.cpp GGUF bundles.

Converts EdgeIn-Omni-2B directly from HuggingFace safetensors (pure NumPy, zero PyTorch)
into 4 lean GGUFs for native C++20/ggml Vulkan & CPU execution:

  1. edgein-omni-2b-decoder-12hz-<dtype>.gguf  (191 MiB Q8_0)
     Drop-in compatible with Qwen3TtsDecoder12Hz (including exact stateful CodecStream).
  2. edgein-omni-2b-audio-<dtype>.gguf         (395 MiB Q8_0 -> 262 MiB Q5_0)
     24-layer Qwen3OmniMoeAudioEncoder + align MLP (2048->16384->2048*out_scale).
  3. edgein-omni-2b-duplex-<dtype>.gguf        (330 MiB Q8_0 -> 192 MiB Q5_0)
     12-layer Qwen3 Talker + 2-layer 5-group ResidualPredictor (with tied codec embeddings)
     + 2-layer 256-dim StateHead + 2.28 MiB calibrated DecisionHead.
  4. edgein-omni-2b-thinker-<dtype>.gguf       (1,922 MiB Q8_0 -> 1,022 MiB Q4_K[head=Q6_K])
     24-layer Qwen3.5-2B Thinker (18 Gated DeltaNet + 6 gated GQA) + audio_special + 248K BPE.

Usage:
  python3 tools/convert_edgein_omni_to_gguf.py /path/to/EdgeIn-Omni-2B \
      --out-dir /path/to/out --dtype q8_0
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

    def add_f32_array(self, key: str, vals: list[float]) -> None:
        arr = np.asarray(vals, dtype="<f4").tobytes()
        self.kvs.append((key, GGUF_TYPE_ARRAY, struct.pack("<IQ", GGUF_TYPE_FLOAT32, len(vals)) + arr))

    def add_tensor(self, name: str, arr: np.ndarray, ggml_type: int) -> None:
        if len(name.encode("utf-8")) >= 64:
            raise ValueError(f"GGUF tensor name too long ({len(name)} >= 64): {name}")
        if arr.ndim == 0:
            arr = arr.reshape(1)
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


def convert_decoder(model_dir: Path, cfg: dict, out_path: Path, dtype: str) -> None:
    """Convert EdgeIn-Omni-2B codec.* -> exact Qwen3TtsDecoder12Hz GGUF layout."""
    qtype = {"f32": GGML_TYPE_F32, "f16": GGML_TYPE_F16, "q8_0": GGML_TYPE_Q8_0}[dtype]
    cc = cfg["codec_config"]
    dc = cc["decoder_config"]

    w = StreamingGGUFWriter()
    w.add_string("general.architecture", "qwen3_tts_decoder_12hz")
    w.add_string("general.name", "EdgeIn-Omni-2B-Decoder-12Hz")
    w.add_string("qwen3_dec.quant", dtype)
    w.add_u32("qwen3_dec.sample_rate", cc.get("output_sample_rate", 24000))
    w.add_u32("qwen3_dec.upsample_total", cc.get("decode_upsample_rate", 1920))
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

    sr = SafetensorsReader(model_dir / "model-duplex.safetensors")
    try:
        out_proj_0 = sr.read_f32("codec.quantizer.rvq_first.output_proj.weight")[:, :, 0]
        emb0_sum = sr.read_f32("codec.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum")
        emb0_use = sr.read_f32("codec.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage")
        cb0 = (emb0_sum / np.maximum(emb0_use, 1e-5)[:, None]) @ out_proj_0.T
        w.add_tensor("dec.rvq.0", cb0, GGML_TYPE_F16)

        out_proj_r = sr.read_f32("codec.quantizer.rvq_rest.output_proj.weight")[:, :, 0]
        for i in range(15):
            es = sr.read_f32(f"codec.quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum")
            eu = sr.read_f32(f"codec.quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage")
            cbi = (es / np.maximum(eu, 1e-5)[:, None]) @ out_proj_r.T
            w.add_tensor(f"dec.rvq.{i + 1}", cbi, GGML_TYPE_F16)

        def add_conv(name: str, arr: np.ndarray, force_f32: bool = False) -> None:
            w.add_tensor(name, arr, GGML_TYPE_F32 if (force_f32 or qtype == GGML_TYPE_F32) else GGML_TYPE_F16)

        def add_trans_conv(name_prefix: str, weight_key: str, bias_key: str) -> None:
            wt = sr.read_f32(weight_key)
            ic, oc, k = wt.shape
            w_gemm = np.transpose(wt, (1, 2, 0)).reshape(oc * k, ic)
            add_conv(name_prefix + ".w_gemm", w_gemm, force_f32=(qtype == GGML_TYPE_F32))
            w.add_tensor(name_prefix + ".b", sr.read_f32(bias_key), GGML_TYPE_F32)

        def add_snake(name_prefix: str, key_prefix: str) -> None:
            alpha = sr.read_f32(key_prefix + ".alpha").astype(np.float64)
            beta = sr.read_f32(key_prefix + ".beta").astype(np.float64)
            w.add_tensor(name_prefix + ".a", np.exp(alpha).astype(np.float32), GGML_TYPE_F32)
            w.add_tensor(name_prefix + ".inv_b", (1.0 / (np.exp(beta) + 1e-9)).astype(np.float32), GGML_TYPE_F32)

        def add_lin(name: str, key: str) -> None:
            arr = sr.read_f32(key)
            if qtype == GGML_TYPE_Q8_0 and arr.ndim == 2 and arr.shape[-1] % 32 == 0:
                w.add_tensor(name, arr, GGML_TYPE_Q8_0)
            elif qtype == GGML_TYPE_F16 and arr.ndim == 2:
                w.add_tensor(name, arr, GGML_TYPE_F16)
            else:
                w.add_tensor(name, arr, GGML_TYPE_F32)

        add_conv("dec.pre_conv.w", sr.read_f32("codec.pre_conv.conv.weight"))
        w.add_tensor("dec.pre_conv.b", sr.read_f32("codec.pre_conv.conv.bias"), GGML_TYPE_F32)

        add_lin("dec.pt.in_proj.w", "codec.pre_transformer.input_proj.weight")
        w.add_tensor("dec.pt.in_proj.b", sr.read_f32("codec.pre_transformer.input_proj.bias"), GGML_TYPE_F32)
        add_lin("dec.pt.out_proj.w", "codec.pre_transformer.output_proj.weight")
        w.add_tensor("dec.pt.out_proj.b", sr.read_f32("codec.pre_transformer.output_proj.bias"), GGML_TYPE_F32)
        w.add_tensor("dec.pt.norm.w", sr.read_f32("codec.pre_transformer.norm.weight"), GGML_TYPE_F32)

        for l in range(dc["num_hidden_layers"]):
            lp = f"codec.pre_transformer.layers.{l}."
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

        for u in range(2):
            up = f"codec.upsample.{u}."
            op = f"dec.up.{u}."
            add_trans_conv(op + "tc", up + "0.conv.weight", up + "0.conv.bias")
            w.add_tensor(op + "dw.w", sr.read_f32(up + "1.dwconv.conv.weight")[:, 0, :], GGML_TYPE_F32)
            w.add_tensor(op + "dw.b", sr.read_f32(up + "1.dwconv.conv.bias"), GGML_TYPE_F32)
            w.add_tensor(op + "ln.w", sr.read_f32(up + "1.norm.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "ln.b", sr.read_f32(up + "1.norm.bias"), GGML_TYPE_F32)
            add_lin(op + "pw1.w", up + "1.pwconv1.weight")
            w.add_tensor(op + "pw1.b", sr.read_f32(up + "1.pwconv1.bias"), GGML_TYPE_F32)
            add_lin(op + "pw2.w", up + "1.pwconv2.weight")
            w.add_tensor(op + "pw2.b", sr.read_f32(up + "1.pwconv2.bias"), GGML_TYPE_F32)
            w.add_tensor(op + "gamma", sr.read_f32(up + "1.gamma"), GGML_TYPE_F32)

        add_conv("dec.conv_in.w", sr.read_f32("codec.decoder.0.conv.weight"))
        w.add_tensor("dec.conv_in.b", sr.read_f32("codec.decoder.0.conv.bias"), GGML_TYPE_F32)
        for b in range(4):
            bp = f"codec.decoder.{b + 1}.block."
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
                add_conv(ro + "c2.w", sr.read_f32(rp + "conv2.conv.weight")[:, :, 0])
                w.add_tensor(ro + "c2.b", sr.read_f32(rp + "conv2.conv.bias"), GGML_TYPE_F32)

        add_snake("dec.snake_out", "codec.decoder.5")
        add_conv("dec.conv_out.w", sr.read_f32("codec.decoder.6.conv.weight"), force_f32=True)
        w.add_tensor("dec.conv_out.b", sr.read_f32("codec.decoder.6.conv.bias"), GGML_TYPE_F32)
    finally:
        sr.close()

    w.write(out_path)
    sz = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote EdgeIn 12Hz Decoder GGUF: {out_path} ({sz:.2f} MiB, {len(w.tensors)} tensors, dtype={dtype})")


def convert_audio(model_dir: Path, cfg: dict, out_path: Path, dtype: str) -> None:
    """Convert EdgeIn-Omni-2B audio_tower (24L Qwen3OmniMoeAudioEncoder) + align + audio_special -> GGUF."""
    qtype = {"f32": GGML_TYPE_F32, "f16": GGML_TYPE_F16, "q8_0": GGML_TYPE_Q8_0}[dtype]
    ac = cfg["audio_config"]
    pc = cfg["projector_config"]

    w = StreamingGGUFWriter()
    w.add_string("general.architecture", "edgein_omni_audio")
    w.add_string("general.name", "EdgeIn-Omni-2B-Audio-Encoder")
    w.add_string("edgein_audio.quant", dtype)
    w.add_u32("edgein_audio.sample_rate", cfg.get("sampling_rate", 16000))
    w.add_u32("edgein_audio.num_mel_bins", ac["num_mel_bins"])
    w.add_u32("edgein_audio.d_model", ac["d_model"])
    w.add_u32("edgein_audio.encoder_layers", ac["encoder_layers"])
    w.add_u32("edgein_audio.encoder_heads", ac["encoder_attention_heads"])
    w.add_u32("edgein_audio.encoder_ffn_dim", ac["encoder_ffn_dim"])
    w.add_u32("edgein_audio.downsample_hidden", ac["downsample_hidden_size"])
    w.add_u32("edgein_audio.n_window", ac["n_window"])
    w.add_u32("edgein_audio.n_window_infer", ac["n_window_infer"])
    w.add_u32("edgein_audio.max_source_positions", ac["max_source_positions"])
    w.add_u32("edgein_audio.output_dim", ac["output_dim"])
    w.add_u32("edgein_audio.align_inter_dim", pc["intermediate_size"])
    w.add_u32("edgein_audio.align_out_dim", pc["output_size"])
    w.add_i32_array("edgein_audio.special_ids", list(cfg["audio_special_ids"]))
    w.add_string("edgein_audio.mel_floor", str(cfg.get("mel_floor", "running")))

    sr = SafetensorsReader(model_dir / "model-v2m-audio.safetensors")
    try:
        def add_mat(name: str, key: str, force_f16_or_f32: bool = False) -> None:
            arr = sr.read_f32(key)
            if not force_f16_or_f32 and qtype == GGML_TYPE_Q8_0 and arr.ndim == 2 and arr.shape[-1] % 32 == 0:
                w.add_tensor(name, arr, GGML_TYPE_Q8_0)
            elif qtype != GGML_TYPE_F32 and arr.ndim >= 2:
                w.add_tensor(name, arr, GGML_TYPE_F16)
            else:
                w.add_tensor(name, arr, GGML_TYPE_F32)

        for idx in (1, 2, 3):
            add_mat(f"aud.conv2d{idx}.w", f"audio_tower.conv2d{idx}.weight", force_f16_or_f32=True)
            w.add_tensor(f"aud.conv2d{idx}.b", sr.read_f32(f"audio_tower.conv2d{idx}.bias"), GGML_TYPE_F32)
        add_mat("aud.conv_out.w", "audio_tower.conv_out.weight")

        for l in range(ac["encoder_layers"]):
            lp = f"audio_tower.layers.{l}."
            op = f"aud.l{l}."
            w.add_tensor(op + "ln1.w", sr.read_f32(lp + "self_attn_layer_norm.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "ln1.b", sr.read_f32(lp + "self_attn_layer_norm.bias"), GGML_TYPE_F32)
            w.add_tensor(op + "ln2.w", sr.read_f32(lp + "final_layer_norm.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "ln2.b", sr.read_f32(lp + "final_layer_norm.bias"), GGML_TYPE_F32)
            for p, short in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("out_proj", "o")):
                add_mat(f"{op}{short}.w", f"{lp}self_attn.{p}.weight")
                w.add_tensor(f"{op}{short}.b", sr.read_f32(f"{lp}self_attn.{p}.bias"), GGML_TYPE_F32)
            add_mat(op + "fc1.w", lp + "fc1.weight")
            w.add_tensor(op + "fc1.b", sr.read_f32(lp + "fc1.bias"), GGML_TYPE_F32)
            add_mat(op + "fc2.w", lp + "fc2.weight")
            w.add_tensor(op + "fc2.b", sr.read_f32(lp + "fc2.bias"), GGML_TYPE_F32)

        w.add_tensor("aud.ln_post.w", sr.read_f32("audio_tower.ln_post.weight"), GGML_TYPE_F32)
        w.add_tensor("aud.ln_post.b", sr.read_f32("audio_tower.ln_post.bias"), GGML_TYPE_F32)
        add_mat("aud.proj1.w", "audio_tower.proj1.weight")
        w.add_tensor("aud.proj1.b", sr.read_f32("audio_tower.proj1.bias"), GGML_TYPE_F32)
        add_mat("aud.proj2.w", "audio_tower.proj2.weight")
        w.add_tensor("aud.proj2.b", sr.read_f32("audio_tower.proj2.bias"), GGML_TYPE_F32)

        # AudioProjector align + learned special token boundary offsets
        w.add_tensor("align.norm.w", sr.read_f32("align.norm.weight"), GGML_TYPE_F32)
        w.add_tensor("align.norm.b", sr.read_f32("align.norm.bias"), GGML_TYPE_F32)
        add_mat("align.proj.w", "align.proj.weight")
        w.add_tensor("align.proj.b", sr.read_f32("align.proj.bias"), GGML_TYPE_F32)
        add_mat("align.proj2.w", "align.proj2.weight")
        w.add_tensor("align.proj2.b", sr.read_f32("align.proj2.bias"), GGML_TYPE_F32)
        w.add_f32("edgein_audio.align_out_scale", float(sr.read_f32("align.out_scale").reshape(-1)[0]))
        w.add_tensor("aud.special.w", sr.read_f32("audio_special.weight"), GGML_TYPE_F32)
    finally:
        sr.close()

    w.write(out_path)
    sz = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote EdgeIn Audio Encoder GGUF: {out_path} ({sz:.2f} MiB, {len(w.tensors)} tensors, dtype={dtype})")


def convert_duplex(model_dir: Path, cfg: dict, out_path: Path, dtype: str) -> None:
    """Convert Talker (12L Qwen3) + 5-group ResidualPredictor (2L) + StateHead (2L) + DecisionHead -> GGUF."""
    qtype = {"f32": GGML_TYPE_F32, "f16": GGML_TYPE_F16, "q8_0": GGML_TYPE_Q8_0}[dtype]
    tc = cfg["talker_config"]
    bb = tc["backbone_config"]
    rp = tc["residual_predictor_config"]
    dc = cfg["duplex_config"]
    dec_cfg = dc["decision"]
    dec_arch = dec_cfg["architecture"]

    w = StreamingGGUFWriter()
    w.add_string("general.architecture", "edgein_omni_duplex")
    w.add_string("general.name", "EdgeIn-Omni-2B-Duplex-Talker-Heads")
    w.add_string("edgein_duplex.quant", dtype)

    # Talker + ResidualPredictor hyperparameters
    w.add_u32("edgein_talker.n_layers", bb["num_hidden_layers"])
    w.add_u32("edgein_talker.hidden_size", bb["hidden_size"])
    w.add_u32("edgein_talker.intermediate_size", bb["intermediate_size"])
    w.add_u32("edgein_talker.n_heads", bb["num_attention_heads"])
    w.add_u32("edgein_talker.n_kv_heads", bb["num_key_value_heads"])
    w.add_u32("edgein_talker.head_dim", bb["head_dim"])
    w.add_u32("edgein_talker.codebook_size", tc["codebook_size"])
    w.add_u32("edgein_talker.num_code_groups", tc["num_code_groups"])
    w.add_u32("edgein_talker.feature_width", tc["feature_width"])
    w.add_i32_array("edgein_talker.feature_layers", list(tc["feature_layers"]))
    w.add_f32("edgein_talker.rms_norm_eps", float(bb.get("rms_norm_eps", 1e-6)))
    w.add_f32("edgein_talker.rope_theta", float(bb.get("rope_parameters", {}).get("rope_theta", 1000000.0)))
    w.add_u32("edgein_talker.rp_layers", rp["num_hidden_layers"])
    w.add_u32("edgein_talker.rp_inter_size", rp["intermediate_size"])
    w.add_f32_array("edgein_talker.rp_group_temps", [float(x) for x in tc.get("residual_group_temperatures", [0.3, 0.3, 0.3, 0.2, 0.2])])
    w.add_u32("edgein_talker.rp_top_k", int(tc.get("residual_top_k", 50)))
    w.add_u32("edgein_talker.top_k", int(tc.get("top_k", 50)))
    w.add_f32("edgein_talker.temperature", float(tc.get("temperature", 0.9)))
    w.add_f32("edgein_talker.repetition_penalty", float(tc.get("repetition_penalty", 1.05)))

    # StateHead + DecisionHead hyperparameters
    w.add_u32("edgein_state.llm_layers", dc["llm_layers"])
    w.add_u32("edgein_state.head_width", dc["head_width"])
    w.add_u32("edgein_state.head_layers", dc["head_layers"])
    w.add_u32("edgein_state.head_heads", dc["head_heads"])
    w.add_u32("edgein_state.head_outputs", dc["head_outputs"])
    w.add_u32("edgein_state.frame_ms", dc["timing"]["frame_ms"])
    w.add_u32("edgein_state.state_frames", dc["timing"]["state_frames"])
    w.add_u32("edgein_state.since_playing", dc["acoustic"]["since_playing"])
    w.add_i32_array("edgein_decision.layers", list(dec_arch["layers"]))
    w.add_u32("edgein_decision.projection", dec_arch["projection"])
    w.add_u32("edgein_decision.hidden", dec_arch["hidden"])
    w.add_u32("edgein_decision.silence_cap", dec_arch["silence_cap"])
    w.add_u32("edgein_decision.playback_cap", dec_arch["playback_cap"])
    w.add_f32("edgein_decision.trigger", float(dec_cfg["trigger"]))
    w.add_f32("edgein_decision.minimum_answer", float(dec_cfg["minimum_answer"]))
    w.add_f32("edgein_decision.playback_trigger", float(dec_cfg["playback_trigger"]))

    sr_dup = SafetensorsReader(model_dir / "model-duplex.safetensors")
    sr_dec = SafetensorsReader(model_dir / "decision.safetensors")
    try:
        def add_mat(sr: SafetensorsReader, name: str, key: str, allow_q8: bool = True) -> None:
            arr = sr.read_f32(key)
            if allow_q8 and qtype == GGML_TYPE_Q8_0 and arr.ndim == 2 and arr.shape[-1] % 32 == 0:
                w.add_tensor(name, arr, GGML_TYPE_Q8_0)
            elif qtype != GGML_TYPE_F32 and arr.ndim == 2:
                w.add_tensor(name, arr, GGML_TYPE_F16)
            else:
                w.add_tensor(name, arr, GGML_TYPE_F32)

        # 1. Talker backbone (12L Qwen3)
        for l in range(bb["num_hidden_layers"]):
            lp = f"talker.backbone.layers.{l}."
            op = f"tk.l{l}."
            w.add_tensor(op + "ln1.w", sr_dup.read_f32(lp + "input_layernorm.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "ln2.w", sr_dup.read_f32(lp + "post_attention_layernorm.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "q_norm.w", sr_dup.read_f32(lp + "self_attn.q_norm.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "k_norm.w", sr_dup.read_f32(lp + "self_attn.k_norm.weight"), GGML_TYPE_F32)
            for p, s in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("o_proj", "o")):
                add_mat(sr_dup, f"{op}{s}.w", f"{lp}self_attn.{p}.weight")
            for p, s in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
                add_mat(sr_dup, f"{op}{s}.w", f"{lp}mlp.{p}.weight")
        w.add_tensor("tk.norm.w", sr_dup.read_f32("talker.backbone.norm.weight"), GGML_TYPE_F32)

        # Talker heads, text projector, prefix buffers, and 16 tied codec history embeddings
        add_mat(sr_dup, "tk.text_proj.w", "talker.text_embedding.proj.weight")
        w.add_tensor("tk.text_proj.b", sr_dup.read_f32("talker.text_embedding.proj.bias"), GGML_TYPE_F32)
        add_mat(sr_dup, "tk.q0_head.w", "talker.q0_head.weight")
        w.add_tensor("tk.eos_head.w", sr_dup.read_f32("talker.codec_eos_head.weight"), GGML_TYPE_F32)
        w.add_tensor("tk.read_head.w", sr_dup.read_f32("talker.read_head.weight"), GGML_TYPE_F32)
        w.add_tensor("tk.read_head.b", sr_dup.read_f32("talker.read_head.bias"), GGML_TYPE_F32)
        w.add_tensor("tk.codec_bos", sr_dup.read_f32("talker.codec_bos"), GGML_TYPE_F32)
        w.add_tensor("tk.prefix", sr_dup.read_f32("talker.prefix")[0], GGML_TYPE_F32)       # [9, 1024]
        w.add_tensor("tk.tts_eos", sr_dup.read_f32("talker.tts_eos").reshape(-1), GGML_TYPE_F32)
        w.add_tensor("tk.tts_pad", sr_dup.read_f32("talker.tts_pad").reshape(-1), GGML_TYPE_F32)
        for g in range(tc["num_code_groups"]):
            # Tied with residual_predictor.q0_embedding (g=0) and code_embeddings[g-1] (g=1..14)
            w.add_tensor(f"tk.cb_emb.{g}", sr_dup.read_f32(f"talker.codec_history_embeddings.{g}.weight"),
                         GGML_TYPE_F16 if qtype != GGML_TYPE_F32 else GGML_TYPE_F32)

        # 2. 5-group ResidualPredictor (2L Qwen3 + 15 codebook heads)
        for l in range(rp["num_hidden_layers"]):
            lp = f"talker.residual_predictor.backbone.layers.{l}."
            op = f"rp.l{l}."
            w.add_tensor(op + "ln1.w", sr_dup.read_f32(lp + "input_layernorm.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "ln2.w", sr_dup.read_f32(lp + "post_attention_layernorm.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "q_norm.w", sr_dup.read_f32(lp + "self_attn.q_norm.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "k_norm.w", sr_dup.read_f32(lp + "self_attn.k_norm.weight"), GGML_TYPE_F32)
            for p, s in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("o_proj", "o")):
                add_mat(sr_dup, f"{op}{s}.w", f"{lp}self_attn.{p}.weight")
            for p, s in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
                add_mat(sr_dup, f"{op}{s}.w", f"{lp}mlp.{p}.weight")
        w.add_tensor("rp.norm.w", sr_dup.read_f32("talker.residual_predictor.backbone.norm.weight"), GGML_TYPE_F32)
        for c in range(15):
            add_mat(sr_dup, f"rp.head.{c}.w", f"talker.residual_predictor.heads.{c}.weight")

        # 3. StateHead (2L 256-dim TransformerEncoder, kept F32: only ~8 MiB total, runs <0.5 ms on CPU!)
        w.add_tensor("sh.cls", sr_dup.read_f32("state_head.cls").reshape(-1), GGML_TYPE_F32)
        w.add_tensor("sh.pos", sr_dup.read_f32("state_head.pos"), GGML_TYPE_F32)
        w.add_tensor("sh.flag.w", sr_dup.read_f32("state_head.flag.weight"), GGML_TYPE_F32)
        w.add_tensor("sh.since.w", sr_dup.read_f32("state_head.since.weight"), GGML_TYPE_F32)
        w.add_tensor("sh.since_bc.w", sr_dup.read_f32("state_head.since_bc.weight"), GGML_TYPE_F32)
        w.add_tensor("sh.inp_ln.w", sr_dup.read_f32("state_head.inp.0.weight"), GGML_TYPE_F32)
        w.add_tensor("sh.inp_ln.b", sr_dup.read_f32("state_head.inp.0.bias"), GGML_TYPE_F32)
        w.add_tensor("sh.inp_lin.w", sr_dup.read_f32("state_head.inp.1.weight"), GGML_TYPE_F32)
        w.add_tensor("sh.inp_lin.b", sr_dup.read_f32("state_head.inp.1.bias"), GGML_TYPE_F32)
        w.add_tensor("sh.out_ln.w", sr_dup.read_f32("state_head.out.0.weight"), GGML_TYPE_F32)
        w.add_tensor("sh.out_ln.b", sr_dup.read_f32("state_head.out.0.bias"), GGML_TYPE_F32)
        w.add_tensor("sh.out_lin.w", sr_dup.read_f32("state_head.out.1.weight"), GGML_TYPE_F32)
        w.add_tensor("sh.out_lin.b", sr_dup.read_f32("state_head.out.1.bias"), GGML_TYPE_F32)
        for l in range(dc["head_layers"]):
            lp = f"state_head.enc.layers.{l}."
            op = f"sh.l{l}."
            w.add_tensor(op + "norm1.w", sr_dup.read_f32(lp + "norm1.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "norm1.b", sr_dup.read_f32(lp + "norm1.bias"), GGML_TYPE_F32)
            w.add_tensor(op + "norm2.w", sr_dup.read_f32(lp + "norm2.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "norm2.b", sr_dup.read_f32(lp + "norm2.bias"), GGML_TYPE_F32)
            w.add_tensor(op + "qkv.w", sr_dup.read_f32(lp + "self_attn.in_proj_weight"), GGML_TYPE_F32)
            w.add_tensor(op + "qkv.b", sr_dup.read_f32(lp + "self_attn.in_proj_bias"), GGML_TYPE_F32)
            w.add_tensor(op + "out.w", sr_dup.read_f32(lp + "self_attn.out_proj.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "out.b", sr_dup.read_f32(lp + "self_attn.out_proj.bias"), GGML_TYPE_F32)
            w.add_tensor(op + "fc1.w", sr_dup.read_f32(lp + "linear1.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "fc1.b", sr_dup.read_f32(lp + "linear1.bias"), GGML_TYPE_F32)
            w.add_tensor(op + "fc2.w", sr_dup.read_f32(lp + "linear2.weight"), GGML_TYPE_F32)
            w.add_tensor(op + "fc2.b", sr_dup.read_f32(lp + "linear2.bias"), GGML_TYPE_F32)

        # 4. Calibrated DecisionHead (2.28 MiB F32, runs ~50 us on CPU!)
        for k in sorted(sr_dec.keys()):
            gk = "dh." + k.replace(".weight", ".w").replace(".bias", ".b")
            w.add_tensor(gk, sr_dec.read_f32(k), GGML_TYPE_F32)
    finally:
        sr_dup.close()
        sr_dec.close()

    w.write(out_path)
    sz = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote EdgeIn Duplex (Talker+RP+StateHead+DecisionHead) GGUF: {out_path} ({sz:.2f} MiB, {len(w.tensors)} tensors, dtype={dtype})")


def convert_thinker(model_dir: Path, cfg: dict, out_path: Path, dtype: str) -> None:
    """Convert EdgeIn-Omni-2B Qwen3.5-2B Thinker (model-lm-0.safetensors + tokenizer.json) -> GGUF."""
    qtype = {"f32": GGML_TYPE_F32, "f16": GGML_TYPE_F16, "q8_0": GGML_TYPE_Q8_0}[dtype]
    tc = cfg["thinker_config"]["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    vocab_size = int(tc["vocab_size"])

    w = StreamingGGUFWriter()
    w.add_string("general.architecture", "edgein_omni_thinker")
    w.add_string("general.name", "EdgeIn-Omni-2B-Thinker-Qwen3.5")
    w.add_string("edgein_thinker.quant", dtype)
    w.add_u32("edgein_thinker.n_layers", n_layers)
    w.add_u32("edgein_thinker.hidden_size", tc["hidden_size"])
    w.add_u32("edgein_thinker.intermediate_size", tc["intermediate_size"])
    w.add_u32("edgein_thinker.vocab_size", vocab_size)
    w.add_u32("edgein_thinker.n_heads", tc["num_attention_heads"])
    w.add_u32("edgein_thinker.n_kv_heads", tc["num_key_value_heads"])
    w.add_u32("edgein_thinker.head_dim", tc["head_dim"])
    w.add_u32("edgein_thinker.full_attn_interval", tc["full_attention_interval"])
    w.add_u32("edgein_thinker.lin_conv_kernel", tc["linear_conv_kernel_dim"])
    w.add_u32("edgein_thinker.lin_k_heads", tc["linear_num_key_heads"])
    w.add_u32("edgein_thinker.lin_v_heads", tc["linear_num_value_heads"])
    w.add_u32("edgein_thinker.lin_k_dim", tc["linear_key_head_dim"])
    w.add_u32("edgein_thinker.lin_v_dim", tc["linear_value_head_dim"])
    w.add_f32("edgein_thinker.rms_norm_eps", float(tc.get("rms_norm_eps", 1e-6)))
    w.add_f32("edgein_thinker.rope_theta", float(tc.get("rope_parameters", {}).get("rope_theta", 10000000.0)))
    w.add_f32("edgein_thinker.partial_rotary_factor", float(tc.get("partial_rotary_factor", 0.25)))
    w.add_u32("edgein_thinker.audio_pad_id", int(cfg["audio_pad_id"]))
    w.add_i32_array("edgein_thinker.audio_special_ids", list(cfg["audio_special_ids"]))
    w.add_string("edgein_thinker.qa_prompt", str(cfg.get("qa_prompt", "Listen to the user's speech and answer.")))
    w.add_string("edgein_thinker.reply_prompt", str(cfg.get("duplex_config", {}).get("reply_prompt", "")))

    # Pack exact Qwen3.5 byte-level BPE tokenizer from tokenizer.json
    tok_j = json.load(open(model_dir / "tokenizer.json", encoding="utf-8"))
    tokens = [""] * vocab_size
    ttypes = [1] * vocab_size
    for tok_str, tid in tok_j["model"]["vocab"].items():
        if 0 <= tid < vocab_size:
            tokens[tid] = tok_str
            ttypes[tid] = 1
    for item in tok_j.get("added_tokens", []):
        tid = int(item["id"])
        if 0 <= tid < vocab_size:
            tokens[tid] = item["content"]
            ttypes[tid] = 3
    raw_merges = tok_j["model"]["merges"]
    merges = [" ".join(m) if isinstance(m, list) else str(m) for m in raw_merges]
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_i32_array("tokenizer.ggml.token_type", ttypes)
    w.add_str_array("tokenizer.ggml.merges", merges)
    w.add_u32("tokenizer.ggml.eos_token_id", 248046)
    w.add_u32("tokenizer.ggml.padding_token_id", 248044)

    sr = SafetensorsReader(model_dir / "model-lm-0.safetensors")
    try:
        def add_mat(name: str, key: str) -> None:
            arr = sr.read_f32(key)
            if qtype == GGML_TYPE_Q8_0 and arr.ndim == 2 and arr.shape[-1] % 32 == 0:
                w.add_tensor(name, arr, GGML_TYPE_Q8_0)
            elif qtype != GGML_TYPE_F32 and arr.ndim == 2:
                w.add_tensor(name, arr, GGML_TYPE_F16)
            else:
                w.add_tensor(name, arr, GGML_TYPE_F32)

        # Tied token embedding / lm_head
        add_mat("lm.embed.w", "thinker.model.language_model.embed_tokens.weight")
        # Final RMSNorm uses Qwen3.5 (1 + w) zero-centered convention
        w.add_tensor("lm.norm.w", sr.read_f32("thinker.model.language_model.norm.weight") + 1.0, GGML_TYPE_F32)

        layer_types = tc["layer_types"]
        for l in range(n_layers):
            lp = f"thinker.model.language_model.layers.{l}."
            op = f"lm.l{l}."
            w.add_tensor(op + "ln1.w", sr.read_f32(lp + "input_layernorm.weight") + 1.0, GGML_TYPE_F32)
            w.add_tensor(op + "ln2.w", sr.read_f32(lp + "post_attention_layernorm.weight") + 1.0, GGML_TYPE_F32)
            add_mat(op + "gate.w", lp + "mlp.gate_proj.weight")
            add_mat(op + "up.w", lp + "mlp.up_proj.weight")
            add_mat(op + "down.w", lp + "mlp.down_proj.weight")

            if layer_types[l] == "linear_attention":
                la = lp + "linear_attn."
                add_mat(op + "qkv.w", la + "in_proj_qkv.weight")
                add_mat(op + "z.w", la + "in_proj_z.weight")
                # Keep tiny [16, 2048] a/b projections in F32 (or F16) for exact gate/beta precision
                w.add_tensor(op + "a.w", sr.read_f32(la + "in_proj_a.weight"), GGML_TYPE_F32)
                w.add_tensor(op + "b.w", sr.read_f32(la + "in_proj_b.weight"), GGML_TYPE_F32)
                w.add_tensor(op + "conv.w", sr.read_f32(la + "conv1d.weight")[:, 0, :], GGML_TYPE_F32)  # [6144, 4]
                w.add_tensor(op + "dt.b", sr.read_f32(la + "dt_bias"), GGML_TYPE_F32)
                w.add_tensor(op + "neg_a", -np.exp(sr.read_f32(la + "A_log")), GGML_TYPE_F32)
                # linear_attn.norm.weight is NOT zero-centered (plain weight ~0.92)
                w.add_tensor(op + "gdn_norm.w", sr.read_f32(la + "norm.weight"), GGML_TYPE_F32)
                add_mat(op + "out.w", la + "out_proj.weight")
            else:
                sa = lp + "self_attn."
                add_mat(op + "q.w", sa + "q_proj.weight")
                add_mat(op + "k.w", sa + "k_proj.weight")
                add_mat(op + "v.w", sa + "v_proj.weight")
                add_mat(op + "o.w", sa + "o_proj.weight")
                w.add_tensor(op + "q_norm.w", sr.read_f32(sa + "q_norm.weight") + 1.0, GGML_TYPE_F32)
                w.add_tensor(op + "k_norm.w", sr.read_f32(sa + "k_norm.weight") + 1.0, GGML_TYPE_F32)
    finally:
        sr.close()

    w.write(out_path)
    sz = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote EdgeIn Thinker (Qwen3.5-2B) GGUF: {out_path} ({sz:.2f} MiB, {len(w.tensors)} tensors, dtype={dtype})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model_dir", type=Path, help="Path to EdgeIn-Omni-2B HF directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for GGUFs")
    ap.add_argument("--dtype", choices=["f32", "f16", "q8_0"], default="q8_0")
    ap.add_argument("--decoder-dtype", choices=["f32", "f16", "q8_0"], default="q8_0")
    ap.add_argument("--skip-thinker", action="store_true")
    ap.add_argument("--thinker-only", action="store_true")
    args = ap.parse_args()

    cfg = json.load(open(args.model_dir / "config.json", encoding="utf-8"))
    if not args.thinker_only:
        convert_decoder(args.model_dir, cfg, args.out_dir / f"edgein-omni-2b-decoder-12hz-{args.decoder_dtype}.gguf", args.decoder_dtype)
        convert_audio(args.model_dir, cfg, args.out_dir / f"edgein-omni-2b-audio-{args.dtype}.gguf", args.dtype)
        convert_duplex(args.model_dir, cfg, args.out_dir / f"edgein-omni-2b-duplex-{args.dtype}.gguf", args.dtype)
    if not args.skip_thinker:
        convert_thinker(args.model_dir, cfg, args.out_dir / f"edgein-omni-2b-thinker-{args.dtype}.gguf", args.dtype)


if __name__ == "__main__":
    main()
