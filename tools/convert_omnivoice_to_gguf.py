#!/usr/bin/env python3
"""Zero-PyTorch converter for k2-fsa/OmniVoice (613M, Apache-2.0, 600+ languages) to GGUF.

Uses only Python 3 stdlib + NumPy (no PyTorch, safetensors, or huggingface_hub needed).
Streams tensors directly from model.safetensors into a self-contained GGUF v3 file
compatible with llama-voice.cpp's ReverbTtsModel (with reverb_tts.is_omnivoice = true
and reverb_tts.embedding_rank = 0) and sharing the already-loaded HiggsDAC vocoder.

Usage:
    python3 tools/convert_omnivoice_to_gguf.py \
        --source-dir /path/to/omnivoice \
        --out models/omnivoice-q5_0.gguf \
        --dtype q5_0
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q8_0 = 8

CODEBOOKS = 8
CODES = 1025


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


def encode_tensor(arr: np.ndarray, qtype: str) -> tuple[int, bytes]:
    x = np.ascontiguousarray(arr, dtype=np.float32)
    if qtype == "f32":
        return GGML_TYPE_F32, x.astype("<f4").tobytes()
    if qtype == "f16":
        return GGML_TYPE_F16, x.astype("<f2").tobytes()
    if qtype == "q8_0":
        return GGML_TYPE_Q8_0, quantize_q8_0(x)
    if qtype == "q5_0":
        return GGML_TYPE_Q5_0, quantize_q5_0(x)
    raise ValueError(f"Unsupported qtype: {qtype}")


def bf16_bytes_to_f32(raw: bytes, shape: list[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype("<u4") << 16
    return u32.view("<f4").reshape(shape).copy()


class SafetensorsReader:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.f = path.open("rb")
        hdr_len = struct.unpack("<Q", self.f.read(8))[0]
        self.header: dict[str, Any] = json.loads(self.f.read(hdr_len).decode("utf-8"))
        self.data_base = 8 + hdr_len

    def close(self) -> None:
        self.f.close()

    def read_f32(self, name: str) -> np.ndarray:
        meta = self.header[name]
        dtype = meta["dtype"]
        shape = meta["shape"]
        start, end = meta["data_offsets"]
        self.f.seek(self.data_base + start)
        raw = self.f.read(end - start)
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
        if dtype == "BF16":
            return bf16_bytes_to_f32(raw, shape)
        raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")


class MinimalGgufWriter:
    def __init__(self, out_path: Path) -> None:
        self.out_path = out_path
        self.kvs: list[tuple[str, int, bytes]] = []
        self.tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    @staticmethod
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def add_str(self, key: str, val: str) -> None:
        self.kvs.append((key, GGUF_TYPE_STRING, self._pack_str(val)))

    def add_u32(self, key: str, val: int) -> None:
        self.kvs.append((key, GGUF_TYPE_UINT32, struct.pack("<I", int(val))))

    def add_f32(self, key: str, val: float) -> None:
        self.kvs.append((key, GGUF_TYPE_FLOAT32, struct.pack("<f", float(val))))

    def add_bool(self, key: str, val: bool) -> None:
        self.kvs.append((key, GGUF_TYPE_BOOL, struct.pack("<B", 1 if val else 0)))

    def add_str_array(self, key: str, vals: list[str]) -> None:
        parts = [struct.pack("<IQ", GGUF_TYPE_STRING, len(vals))]
        for v in vals:
            parts.append(self._pack_str(v))
        self.kvs.append((key, GGUF_TYPE_ARRAY, b"".join(parts)))

    def add_i32_array(self, key: str, vals: list[int]) -> None:
        arr = np.asarray(vals, dtype="<i4")
        payload = struct.pack("<IQ", GGUF_TYPE_INT32, len(vals)) + arr.tobytes()
        self.kvs.append((key, GGUF_TYPE_ARRAY, payload))

    def add_tensor(self, name: str, arr: np.ndarray, qtype: str) -> None:
        ggml_type, payload = encode_tensor(arr, qtype)
        # GGUF ne[] stores dimensions reversed from NumPy row-major shape
        ne = tuple(int(d) for d in reversed(arr.shape))
        self.tensors.append((name, ne, ggml_type, payload))

    def write(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        align = 32
        offsets: list[int] = []
        cur = 0
        for _, _, _, payload in self.tensors:
            offsets.append(cur)
            cur += len(payload)
            rem = cur % align
            if rem:
                cur += align - rem

        with self.out_path.open("wb") as f:
            f.write(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(self.tensors), len(self.kvs)))
            for k, vtype, vbytes in self.kvs:
                f.write(self._pack_str(k))
                f.write(struct.pack("<I", vtype))
                f.write(vbytes)
            for (name, ne, gtype, _), off in zip(self.tensors, offsets):
                f.write(self._pack_str(name))
                f.write(struct.pack("<I", len(ne)))
                for d in ne:
                    f.write(struct.pack("<Q", d))
                f.write(struct.pack("<IQ", gtype, off))
            pos = f.tell()
            pad = (align - (pos % align)) % align
            if pad:
                f.write(b"\x00" * pad)
            for _, _, _, payload in self.tensors:
                f.write(payload)
                rem = len(payload) % align
                if rem:
                    f.write(b"\x00" * (align - rem))


def ensure_source_files(source_dir: Path, repo_id: str) -> None:
    source_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "tokenizer.json", "model.safetensors"):
        dst = source_dir / fname
        if not dst.exists():
            url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}"
            print(f"Downloading {url} -> {dst} ...")
            urllib.request.urlretrieve(url, dst)


def convert_omnivoice(source_dir: Path, out_path: Path, dtype: str, emb_dtype: str | None = None) -> None:
    cfg = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    tok = json.loads((source_dir / "tokenizer.json").read_text(encoding="utf-8"))
    lcfg = cfg["llm_config"]

    n_layers = int(lcfg["num_hidden_layers"])
    hidden_size = int(lcfg["hidden_size"])
    inter_size = int(lcfg["intermediate_size"])
    n_heads = int(lcfg["num_attention_heads"])
    n_kv_heads = int(lcfg["num_key_value_heads"])
    head_dim = int(lcfg["head_dim"])
    vocab_size = int(lcfg["vocab_size"])
    rope_theta = float(lcfg.get("rope_theta", lcfg.get("rope_parameters", {}).get("rope_theta", 1000000.0)))
    rms_eps = float(lcfg.get("rms_norm_eps", 1e-6))
    n_codebooks = int(cfg.get("num_audio_codebook", CODEBOOKS))
    audio_vocab = int(cfg.get("audio_vocab_size", CODES))
    audio_mask = int(cfg.get("audio_mask_id", 1024))

    w = MinimalGgufWriter(out_path)
    w.add_str("general.architecture", "reverb_tts")
    w.add_str("general.name", f"OmniVoice-{dtype}")
    w.add_bool("reverb_tts.is_omnivoice", True)
    w.add_u32("reverb_tts.block_count", n_layers)
    w.add_u32("reverb_tts.embedding_length", hidden_size)
    w.add_u32("reverb_tts.embedding_rank", 0)  # Unfactorized full [vocab, hidden] text embedding
    w.add_u32("reverb_tts.feed_forward_length", inter_size)
    w.add_u32("reverb_tts.attention.head_count", n_heads)
    w.add_u32("reverb_tts.attention.head_count_kv", n_kv_heads)
    w.add_u32("reverb_tts.attention.key_length", head_dim)
    w.add_u32("reverb_tts.attention.value_length", head_dim)
    w.add_f32("reverb_tts.attention.layer_norm_rms_epsilon", rms_eps)
    w.add_f32("reverb_tts.rope.freq_base", rope_theta)
    w.add_u32("reverb_tts.vocab_size", vocab_size)
    w.add_u32("reverb_tts.num_audio_codebooks", n_codebooks)
    w.add_u32("reverb_tts.audio_vocab_size", audio_vocab)
    w.add_u32("reverb_tts.audio_mask_id", audio_mask)

    # Embed full Qwen2 byte-level BPE tokenizer
    base_vocab: dict[str, int] = tok["model"]["vocab"]
    added_tokens: list[dict[str, Any]] = tok.get("added_tokens", [])
    tokens = [""] * vocab_size
    token_types = [1] * vocab_size
    for piece, idx in base_vocab.items():
        if 0 <= idx < vocab_size:
            tokens[idx] = piece
    for at in added_tokens:
        idx = int(at["id"])
        if 0 <= idx < vocab_size:
            tokens[idx] = at["content"]
            token_types[idx] = 3 if at.get("special", False) else 1

    merges_raw = tok["model"]["merges"]
    merges = [f"{m[0]} {m[1]}" if isinstance(m, list) else str(m) for m in merges_raw]

    w.add_str("tokenizer.ggml.model", "gpt2")
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_i32_array("tokenizer.ggml.token_type", token_types)
    w.add_str_array("tokenizer.ggml.merges", merges)
    eos_id = lcfg.get("eos_token_id")
    if isinstance(eos_id, list):
        eos_id = eos_id[0]
    pad_id = lcfg.get("pad_token_id")
    w.add_u32("tokenizer.ggml.eos_token_id", int(eos_id) if eos_id is not None else 151645)
    w.add_u32("tokenizer.ggml.padding_token_id", int(pad_id) if pad_id is not None else 151643)

    st = SafetensorsReader(source_dir / "model.safetensors")
    try:
        # Keep audio_embd & audio_heads sharp (q8_0 when dtype=q5_0; f16 when dtype=f16; q8_0 when dtype=q8_0)
        audio_q = "q8_0" if dtype == "q5_0" else dtype
        text_q = emb_dtype if emb_dtype else dtype

        print(f"Converting text_embd.table [{vocab_size}, {hidden_size}] ({text_q}) ...")
        w.add_tensor("text_embd.table", st.read_f32("llm.embed_tokens.weight"), text_q)

        print(f"Converting audio_embd & pre-centered audio_heads ({audio_q}) ...")
        w.add_tensor("audio_embd.weight", st.read_f32("audio_embeddings.weight"), audio_q)

        heads = st.read_f32("audio_heads.weight").reshape(n_codebooks, audio_vocab, hidden_size)
        heads = heads - heads.mean(axis=1, keepdims=True)
        w.add_tensor("audio_heads.all.weight", heads.reshape(n_codebooks * audio_vocab, hidden_size), audio_q)

        w.add_tensor("output_norm.weight", st.read_f32("llm.norm.weight"), "f32")

        print(f"Converting {n_layers} Qwen3 transformer layers ({dtype}) ...")
        for i in range(n_layers):
            sp = f"llm.layers.{i}"
            dp = f"blk.{i}"
            w.add_tensor(f"{dp}.attn_norm.weight", st.read_f32(f"{sp}.input_layernorm.weight"), "f32")
            w.add_tensor(f"{dp}.ffn_norm.weight", st.read_f32(f"{sp}.post_attention_layernorm.weight"), "f32")
            w.add_tensor(f"{dp}.attn_q_norm.weight", st.read_f32(f"{sp}.self_attn.q_norm.weight"), "f32")
            w.add_tensor(f"{dp}.attn_k_norm.weight", st.read_f32(f"{sp}.self_attn.k_norm.weight"), "f32")

            w.add_tensor(f"{dp}.attn_q.weight", st.read_f32(f"{sp}.self_attn.q_proj.weight"), dtype)
            w.add_tensor(f"{dp}.attn_k.weight", st.read_f32(f"{sp}.self_attn.k_proj.weight"), dtype)
            w.add_tensor(f"{dp}.attn_v.weight", st.read_f32(f"{sp}.self_attn.v_proj.weight"), dtype)
            w.add_tensor(f"{dp}.attn_output.weight", st.read_f32(f"{sp}.self_attn.o_proj.weight"), dtype)
            w.add_tensor(f"{dp}.ffn_gate.weight", st.read_f32(f"{sp}.mlp.gate_proj.weight"), dtype)
            w.add_tensor(f"{dp}.ffn_up.weight", st.read_f32(f"{sp}.mlp.up_proj.weight"), dtype)
            w.add_tensor(f"{dp}.ffn_down.weight", st.read_f32(f"{sp}.mlp.down_proj.weight"), dtype)
    finally:
        st.close()

    print(f"Writing {out_path} ...")
    w.write()
    sz_mib = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Wrote {out_path} ({sz_mib:.2f} MiB, layers={n_layers}, hidden={hidden_size}, "
        f"ff={inter_size}, vocab={vocab_size}, dtype={dtype}, text_q={text_q}, audio_q={audio_q})"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert k2-fsa/OmniVoice to llama-voice.cpp GGUF (zero PyTorch)")
    ap.add_argument(
        "--source-dir",
        type=Path,
        default=Path("/home/ahmed/ArifiLabs/house/voice/data/omnivoice"),
        help="Directory containing OmniVoice config.json, tokenizer.json, model.safetensors",
    )
    ap.add_argument("--repo-id", default="k2-fsa/OmniVoice", help="HuggingFace repo if downloading missing files")
    ap.add_argument("--out", "-o", type=Path, default=Path("models/omnivoice-q5_0.gguf"))
    ap.add_argument("--dtype", choices=["q5_0", "q8_0", "f16", "f32"], default="q5_0")
    ap.add_argument("--emb-dtype", choices=["q5_0", "q8_0", "f16", "f32"], default=None)
    args = ap.parse_args()

    ensure_source_files(args.source_dir, args.repo_id)
    convert_omnivoice(args.source_dir, args.out, args.dtype, args.emb_dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
