#!/usr/bin/env python3
"""Convert HuggingFace OpenAI Whisper checkpoints (tiny/base/small/medium/large-v3/large-v3-turbo)
into a single self-contained GGUF for llama-voice.cpp (pure C++20/ggml Vulkan + CPU).

Zero heavy dependencies: only Python 3 stdlib + NumPy (no PyTorch, safetensors, or huggingface_hub needed!).

Embeds:
  - All encoder & decoder weights (2D projections in F16 or F32; convs/norms/biases/pos_emb in F32)
  - Exact Slaney log-mel filterbank [201, n_mels] matching OpenAI Whisper / librosa
  - Full GPT-2 byte-level BPE vocabulary + multilingual language token IDs
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import tempfile
import urllib.error
import urllib.request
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


def slaney_mel_filters(sr: int = 16000, n_fft: int = 400, n_mels: int = 80) -> np.ndarray:
    """Exact Slaney-normalized mel filterbank matching librosa.filters.mel(sr=16000, n_fft=400, n_mels=n_mels)."""
    fmin = 0.0
    fmax = sr / 2.0
    n_freqs = n_fft // 2 + 1

    def hz_to_mel(f: np.ndarray | float) -> np.ndarray | float:
        f_min = 0.0
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = math.log(6.4) / 27.0
        arr = np.asarray(f, dtype=np.float64)
        mels = (arr - f_min) / f_sp
        mask = arr >= min_log_hz
        mels = np.where(mask, min_log_mel + np.log(np.maximum(arr, 1e-12) / min_log_hz) / logstep, mels)
        return float(mels) if np.ndim(f) == 0 else mels

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        f_min = 0.0
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = math.log(6.4) / 27.0
        hz = f_min + f_sp * m
        mask = m >= min_log_mel
        return np.where(mask, min_log_hz * np.exp(logstep * (m - min_log_mel)), hz)

    min_mel = hz_to_mel(fmin)
    max_mel = hz_to_mel(fmax)
    mels = np.linspace(min_mel, max_mel, n_mels + 2)
    mel_f = mel_to_hz(mels)
    fftfreqs = np.linspace(0.0, sr / 2.0, n_freqs)

    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)  # [n_mels, 201] (GGML [201, n_mels])


def load_safetensors_numpy(path: Path) -> dict[str, np.ndarray]:
    """Pure Python + NumPy safetensors reader (F32, F16, BF16)."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        out: dict[str, np.ndarray] = {}
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            dt = meta["dtype"]
            shape = tuple(meta["shape"])
            off0, off1 = meta["data_offsets"]
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
            if dt == "F32":
                arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
            elif dt == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2")
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view(np.float32).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dt} for {k}")
            out[k] = arr
    return out


class GgufWriter:
    def __init__(self, path: str | Path, alignment: int = 32):
        self.path = Path(path)
        self.alignment = alignment
        self.kvs: list[tuple[str, int, object]] = []
        self.tensors: list[tuple[str, tuple[int, ...], bytes, int]] = []

    def add_u32(self, k: str, v: int) -> None:
        self.kvs.append((k, GGUF_TYPE_UINT32, int(v)))

    def add_f32(self, k: str, v: float) -> None:
        self.kvs.append((k, GGUF_TYPE_FLOAT32, float(v)))

    def add_bool(self, k: str, v: bool) -> None:
        self.kvs.append((k, GGUF_TYPE_BOOL, bool(v)))

    def add_str(self, k: str, v: str) -> None:
        self.kvs.append((k, GGUF_TYPE_STRING, str(v)))

    def add_str_array(self, k: str, vals: list[str]) -> None:
        self.kvs.append((k, GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, [str(x) for x in vals])))

    def add_u32_array(self, k: str, vals: list[int]) -> None:
        self.kvs.append((k, GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, [int(x) for x in vals])))

    def add_tensor(self, name: str, arr: np.ndarray, qtype: str = "f32") -> None:
        qt = qtype.lower()
        if qt == "q8_0" and arr.shape[-1] % 32 == 0:
            raw = quantize_q8_0(arr)
            gtype = GGML_TYPE_Q8_0
        elif qt == "q5_0" and arr.shape[-1] % 32 == 0:
            raw = quantize_q5_0(arr)
            gtype = GGML_TYPE_Q5_0
        elif qt == "f16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
            gtype = GGML_TYPE_F16
        else:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            gtype = GGML_TYPE_F32
        self.tensors.append((name, tuple(arr.shape), raw, gtype))

    @staticmethod
    def _w_str(buf: bytearray, s: str) -> None:
        b = s.encode("utf-8")
        buf += struct.pack("<Q", len(b))
        buf += b

    def write(self) -> None:
        buf = bytearray()
        buf += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(self.tensors), len(self.kvs))

        for k, t, v in self.kvs:
            self._w_str(buf, k)
            buf += struct.pack("<I", t)
            if t == GGUF_TYPE_UINT32:
                buf += struct.pack("<I", v)
            elif t == GGUF_TYPE_FLOAT32:
                buf += struct.pack("<f", v)
            elif t == GGUF_TYPE_BOOL:
                buf += struct.pack("<B", 1 if v else 0)
            elif t == GGUF_TYPE_STRING:
                self._w_str(buf, v)
            elif t == GGUF_TYPE_ARRAY:
                et, items = v
                buf += struct.pack("<IQ", et, len(items))
                if et == GGUF_TYPE_STRING:
                    for it in items:
                        self._w_str(buf, it)
                elif et == GGUF_TYPE_UINT32:
                    for it in items:
                        buf += struct.pack("<I", it)

        offset = 0
        for name, shape, raw, gtype in self.tensors:
            self._w_str(buf, name)
            dims = list(reversed(shape))
            buf += struct.pack("<I", len(dims))
            for d in dims:
                buf += struct.pack("<Q", int(d))
            buf += struct.pack("<IQ", gtype, offset)
            nbytes = len(raw)
            offset += ((nbytes + self.alignment - 1) // self.alignment) * self.alignment

        pad = (self.alignment - (len(buf) % self.alignment)) % self.alignment
        buf += b"\x00" * pad

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "wb") as f:
            f.write(buf)
            for _, _, raw, _ in self.tensors:
                f.write(raw)
                rem = (self.alignment - (len(raw) % self.alignment)) % self.alignment
                if rem:
                    f.write(b"\x00" * rem)


def download_hf_files(repo_id: str, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{repo_id}/resolve/main"
    for fname, req in [("config.json", True), ("vocab.json", False), ("added_tokens.json", False),
                       ("tokenizer.json", False), ("model.safetensors", True)]:
        out_f = dst_dir / fname
        if out_f.exists():
            continue
        url = f"{base}/{fname}"
        try:
            print(f"Downloading {url} ...")
            urllib.request.urlretrieve(url, out_f)
        except urllib.error.HTTPError as e:
            if req:
                raise RuntimeError(f"Failed downloading {url}: {e}") from e


def load_hf_whisper(model_src: str) -> tuple[dict, dict[int, str], dict[str, np.ndarray]]:
    src = Path(model_src)
    tmp_ctx = None
    if not src.exists():
        cache_dir = Path(tempfile.gettempdir()) / ("whisper_hf_" + model_src.replace("/", "_"))
        download_hf_files(model_src, cache_dir)
        src = cache_dir

    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    vocab_map: dict[int, str] = {}
    if (src / "vocab.json").exists():
        for tok, idx in json.loads((src / "vocab.json").read_text(encoding="utf-8")).items():
            vocab_map[int(idx)] = tok
    if (src / "added_tokens.json").exists():
        for tok, idx in json.loads((src / "added_tokens.json").read_text(encoding="utf-8")).items():
            vocab_map[int(idx)] = tok
    if not vocab_map and (src / "tokenizer.json").exists():
        tj = json.loads((src / "tokenizer.json").read_text(encoding="utf-8"))
        for tok, idx in tj.get("model", {}).get("vocab", {}).items():
            vocab_map[int(idx)] = tok
        for item in tj.get("added_tokens", []):
            vocab_map[int(item["id"])] = item["content"]

    st_path = src / "model.safetensors"
    if not st_path.exists():
        raise FileNotFoundError(f"Expected model.safetensors in {src}")
    sd = load_safetensors_numpy(st_path)
    return config, vocab_map, sd


def convert(model_src: str, out_path: str, dtype: str = "f16") -> None:
    cfg, vocab_map, sd = load_hf_whisper(model_src)

    n_mels = int(cfg.get("num_mel_bins", 80))
    n_vocab = int(cfg["vocab_size"])
    d_model = int(cfg["d_model"])
    n_enc_layers = int(cfg["encoder_layers"])
    n_enc_heads = int(cfg["encoder_attention_heads"])
    n_enc_ctx = int(cfg.get("max_source_positions", 1500))
    n_dec_layers = int(cfg["decoder_layers"])
    n_dec_heads = int(cfg["decoder_attention_heads"])
    n_dec_ctx = int(cfg.get("max_target_positions", 448))
    enc_ffn = int(cfg.get("encoder_ffn_dim", d_model * 4))
    dec_ffn = int(cfg.get("decoder_ffn_dim", d_model * 4))

    tokens = [vocab_map.get(i, "") for i in range(n_vocab)]
    tok_to_id = {t: i for i, t in enumerate(tokens) if t}

    sot_id = tok_to_id.get("<|startoftranscript|>", int(cfg.get("decoder_start_token_id", 50258)))
    eot_id = tok_to_id.get("<|endoftext|>", int(cfg.get("eos_token_id", 50257)))
    transcribe_id = tok_to_id.get("<|transcribe|>", 0)
    translate_id = tok_to_id.get("<|translate|>", 0)
    notimestamps_id = tok_to_id.get("<|notimestamps|>", 0)
    nospeech_id = tok_to_id.get("<|nospeech|>", tok_to_id.get("<|nocaptions|>", 0))
    ts_begin_id = tok_to_id.get("<|0.00|>", notimestamps_id + 1 if notimestamps_id else n_vocab)

    lang_codes: list[str] = []
    lang_ids: list[int] = []
    for idx, tok in enumerate(tokens):
        if tok.startswith("<|") and tok.endswith("|>") and 2 <= len(tok) - 4 <= 3 and tok[2:-2].isalpha() and tok[2:-2].islower():
            lang_codes.append(tok[2:-2])
            lang_ids.append(idx)
    is_multilingual = len(lang_codes) > 1 and transcribe_id > 0

    w = GgufWriter(out_path)
    w.add_str("general.architecture", "whisper")
    w.add_str("general.name", Path(model_src).name)
    w.add_u32("whisper.n_mels", n_mels)
    w.add_u32("whisper.n_vocab", n_vocab)
    w.add_u32("whisper.n_audio_ctx", n_enc_ctx)
    w.add_u32("whisper.n_audio_state", d_model)
    w.add_u32("whisper.n_audio_head", n_enc_heads)
    w.add_u32("whisper.n_audio_layer", n_enc_layers)
    w.add_u32("whisper.n_audio_ffn", enc_ffn)
    w.add_u32("whisper.n_text_ctx", n_dec_ctx)
    w.add_u32("whisper.n_text_state", d_model)
    w.add_u32("whisper.n_text_head", n_dec_heads)
    w.add_u32("whisper.n_text_layer", n_dec_layers)
    w.add_u32("whisper.n_text_ffn", dec_ffn)
    w.add_bool("whisper.is_multilingual", is_multilingual)
    w.add_u32("whisper.sot_id", sot_id)
    w.add_u32("whisper.eot_id", eot_id)
    w.add_u32("whisper.transcribe_id", transcribe_id)
    w.add_u32("whisper.translate_id", translate_id)
    w.add_u32("whisper.notimestamps_id", notimestamps_id)
    w.add_u32("whisper.nospeech_id", nospeech_id)
    w.add_u32("whisper.ts_begin_id", ts_begin_id)
    w.add_str_array("whisper.lang_codes", lang_codes)
    w.add_u32_array("whisper.lang_ids", lang_ids)
    w.add_str_array("tokenizer.ggml.tokens", tokens)

    w.add_tensor("mel_filters", slaney_mel_filters(16000, 400, n_mels), qtype="f32")

    qdt = dtype.lower()
    converted = 0
    for k, arr in sd.items():
        name = k[6:] if k.startswith("model.") else k
        if name == "proj_out.weight":
            continue
        is_proj_w = (
            arr.ndim == 2
            and name.endswith(".weight")
            and "embed_positions" not in name
            and "layer_norm" not in name
        )
        if not is_proj_w:
            tensor_q = "f32"
        elif name == "decoder.embed_tokens.weight" and qdt == "q5_0":
            # Keep tied token embeddings at Q8_0 for crisp vocab logit fidelity
            tensor_q = "q8_0"
        else:
            tensor_q = qdt
        w.add_tensor(name, arr, qtype=tensor_q)
        converted += 1

    w.write()
    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(
        f"Converted {model_src} -> {out_path} ({sz_mb:.2f} MiB, {converted + 1} tensors, "
        f"mels={n_mels}, enc={n_enc_layers}L/{d_model}d, dec={n_dec_layers}L/{d_model}d, "
        f"vocab={n_vocab}, langs={len(lang_codes)}, dtype={dtype})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert HF OpenAI Whisper model to llama-voice.cpp GGUF")
    ap.add_argument("model", help="HuggingFace repo ID (e.g. openai/whisper-tiny) or local dir")
    ap.add_argument("-o", "--out", required=True, help="Output .gguf path")
    ap.add_argument("--dtype", choices=["f16", "f32", "q8_0", "q5_0"], default="f16",
                    help="Weight dtype/quantization for 2D projections (default: f16)")
    args = ap.parse_args()
    convert(args.model, args.out, args.dtype)


if __name__ == "__main__":
    main()
