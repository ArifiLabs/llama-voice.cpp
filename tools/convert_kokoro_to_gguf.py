#!/usr/bin/env python3
"""Convert hexgrad/Kokoro-82M (Apache-2.0, 54 voices) into a single self-contained GGUF.

Zero PyTorch dependency! Parses PyTorch .pth/.pt zip-pickle archives directly using
stdlib zipfile + pickle + NumPy, folds all weight_norm pairs in FP64, sums LSTM biases,
embeds all 54 voices and optional English US/GB CMUdict + KG2P frontend tables.

Usage:
  python3 tools/convert_kokoro_to_gguf.py /tmp/kokoro_inspect \
      --frontend-gguf models/kale-nano.gguf \
      -o models/kokoro-82m-f16.gguf --dtype f16
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

GGUF_PY = Path(__file__).resolve().parents[2] / "llama.cpp" / "source" / "gguf-py"
if GGUF_PY.is_dir() and str(GGUF_PY) not in sys.path:
    sys.path.insert(0, str(GGUF_PY))

import gguf  # noqa: E402


# ---------------------------------------------------------------------------
# Zero-PyTorch .pth / .pt reader
# ---------------------------------------------------------------------------

DTYPE_MAP = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "BFloat16Storage": np.uint16,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


class _TensorWrap:
    def __init__(self, arr: np.ndarray):
        self.arr = arr


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks):
    if len(size) == 0:
        return _TensorWrap(storage[storage_offset : storage_offset + 1].reshape(()).copy())
    itemsize = storage.itemsize
    base = storage[storage_offset:]
    arr = np.lib.stride_tricks.as_strided(
        base, shape=tuple(size), strides=tuple(s * itemsize for s in stride)
    ).copy()
    return _TensorWrap(arr)


def _rebuild_parameter(data, requires_grad, backward_hooks):
    return data


def load_pt_archive(path: Path):
    with zipfile.ZipFile(path, "r") as zf:
        pkl_name = [n for n in zf.namelist() if n.endswith("data.pkl")][0]
        prefix = pkl_name[: -len("data.pkl")]
        raw_pkl = zf.read(pkl_name)
        storages: dict[str, np.ndarray] = {}

        class _Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "torch._utils" and name == "_rebuild_parameter":
                    return _rebuild_parameter
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                if module == "torch" and name in DTYPE_MAP:
                    return name
                return super().find_class(module, name)

            def persistent_load(self, pid):
                _, stype, key, _, _ = pid
                if key not in storages:
                    dt = DTYPE_MAP[stype]
                    buf = zf.read(f"{prefix}data/{key}")
                    storages[key] = np.frombuffer(buf, dtype=dt)
                return storages[key]

        return _Unpickler(io.BytesIO(raw_pkl)).load()


def strip_mod(sd: dict) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, v in sd.items():
        nk = k[7:] if k.startswith("module.") else k
        out[nk] = v.arr.astype(np.float32, copy=False)
    return out


def fold_wn(sd: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    g = sd[f"{prefix}.weight_g"].astype(np.float64)
    v = sd[f"{prefix}.weight_v"].astype(np.float64)
    axes = tuple(range(1, v.ndim))
    norm = np.sqrt(np.sum(v * v, axis=axes, keepdims=True))
    w = g * v / np.maximum(norm, 1e-12)
    return w.astype(np.float32)


LANG_MAP = {
    "a": "en-us",
    "b": "en-gb",
    "e": "es",
    "f": "fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-br",
    "z": "zh",
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert hexgrad/Kokoro-82M to single self-contained GGUF")
    ap.add_argument("input_dir", help="Directory containing config.json, kokoro-v1_0.pth, and voices/*.pt")
    ap.add_argument("-o", "--output", required=True, help="Output .gguf path")
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16", help="Weight dtype for heavy Conv1d/Linear layers (default: f16)")
    ap.add_argument("--frontend-gguf", default="", help="Optional kale-nano.gguf to copy English US/GB CMUdict + KG2P frontend tables")
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    cfg_path = in_dir / "config.json"
    pth_path = in_dir / "kokoro-v1_0.pth"
    voices_dir = in_dir / "voices"

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_ckpt = load_pt_archive(pth_path)

    bert = strip_mod(raw_ckpt["bert"])
    benc = strip_mod(raw_ckpt["bert_encoder"])
    pred = strip_mod(raw_ckpt["predictor"])
    dec  = strip_mod(raw_ckpt["decoder"])
    tenc = strip_mod(raw_ckpt["text_encoder"])

    use_f16 = args.dtype == "f16"
    w_dtype = np.float16 if use_f16 else np.float32

    writer = gguf.GGUFWriter(args.output, "kokoro_82m")
    writer.add_name("Kokoro-82M-v1.0")
    writer.add_uint32("kokoro.sample_rate", 24000)
    writer.add_uint32("kokoro.n_token", int(cfg["n_token"]))
    writer.add_uint32("kokoro.hidden_dim", int(cfg["hidden_dim"]))
    writer.add_uint32("kokoro.style_dim", int(cfg["style_dim"]))
    writer.add_uint32("kokoro.n_mels", int(cfg["n_mels"]))
    writer.add_uint32("kokoro.max_dur", int(cfg["max_dur"]))
    writer.add_uint32("kokoro.plbert.hidden_size", int(cfg["plbert"]["hidden_size"]))
    writer.add_uint32("kokoro.plbert.n_heads", int(cfg["plbert"]["num_attention_heads"]))
    writer.add_uint32("kokoro.plbert.n_layers", int(cfg["plbert"]["num_hidden_layers"]))
    writer.add_uint32("kokoro.plbert.max_pos", int(cfg["plbert"]["max_position_embeddings"]))
    writer.add_uint32("kokoro.istft.n_fft", int(cfg["istftnet"]["gen_istft_n_fft"]))
    writer.add_uint32("kokoro.istft.hop", int(cfg["istftnet"]["gen_istft_hop_size"]))

    # Vocab
    vocab_items = sorted(cfg["vocab"].items(), key=lambda kv: kv[1])
    writer.add_array("kokoro.vocab.tokens", [k for k, _ in vocab_items])
    writer.add_array("kokoro.vocab.ids", [int(v) for _, v in vocab_items])

    # Discover voices
    voice_files = sorted(voices_dir.glob("*.pt")) if voices_dir.is_dir() else []
    voice_names = [vf.stem for vf in voice_files]
    voice_langs = [LANG_MAP.get(vf.stem[0], "en-us") for vf in voice_files]
    writer.add_array("kokoro.voices.names", voice_names)
    writer.add_array("kokoro.voices.langs", voice_langs)

    n_tensors = 0

    def add_w(name: str, arr: np.ndarray, quant_ok: bool = True) -> None:
        nonlocal n_tensors
        dt = w_dtype if (quant_ok and arr.ndim >= 2) else np.float32
        writer.add_tensor(name, np.ascontiguousarray(arr, dtype=dt))
        n_tensors += 1

    def add_lstm(dst_prefix: str, sd: dict[str, np.ndarray], src_prefix: str) -> None:
        for suf, tag in [("", "f"), ("_reverse", "r")]:
            add_w(f"{dst_prefix}.{tag}.w_ih", sd[f"{src_prefix}.weight_ih_l0{suf}"], quant_ok=False)
            add_w(f"{dst_prefix}.{tag}.w_hh", sd[f"{src_prefix}.weight_hh_l0{suf}"], quant_ok=False)
            b = sd[f"{src_prefix}.bias_ih_l0{suf}"] + sd[f"{src_prefix}.bias_hh_l0{suf}"]
            add_w(f"{dst_prefix}.{tag}.b", b, quant_ok=False)

    def add_adain_resblk(dst_prefix: str, sd: dict[str, np.ndarray], src_prefix: str, has_sc: bool, has_pool: bool) -> None:
        add_w(f"{dst_prefix}.c1_w", fold_wn(sd, f"{src_prefix}.conv1"), quant_ok=True)
        add_w(f"{dst_prefix}.c1_b", sd[f"{src_prefix}.conv1.bias"], quant_ok=False)
        add_w(f"{dst_prefix}.c2_w", fold_wn(sd, f"{src_prefix}.conv2"), quant_ok=True)
        add_w(f"{dst_prefix}.c2_b", sd[f"{src_prefix}.conv2.bias"], quant_ok=False)
        add_w(f"{dst_prefix}.n1_w", sd[f"{src_prefix}.norm1.fc.weight"], quant_ok=False)
        add_w(f"{dst_prefix}.n1_b", sd[f"{src_prefix}.norm1.fc.bias"], quant_ok=False)
        add_w(f"{dst_prefix}.n2_w", sd[f"{src_prefix}.norm2.fc.weight"], quant_ok=False)
        add_w(f"{dst_prefix}.n2_b", sd[f"{src_prefix}.norm2.fc.bias"], quant_ok=False)
        if has_sc:
            add_w(f"{dst_prefix}.sc_w", fold_wn(sd, f"{src_prefix}.conv1x1"), quant_ok=True)
        if has_pool:
            pw = fold_wn(sd, f"{src_prefix}.pool").reshape(-1, 3)  # [C, 3]
            add_w(f"{dst_prefix}.pool_w", pw, quant_ok=False)
            add_w(f"{dst_prefix}.pool_b", sd[f"{src_prefix}.pool.bias"], quant_ok=False)

    def add_gen_resblock(dst_prefix: str, sd: dict[str, np.ndarray], src_prefix: str) -> None:
        for j in range(3):
            add_w(f"{dst_prefix}.c1.{j}.w", fold_wn(sd, f"{src_prefix}.convs1.{j}"), quant_ok=True)
            add_w(f"{dst_prefix}.c1.{j}.b", sd[f"{src_prefix}.convs1.{j}.bias"], quant_ok=False)
            add_w(f"{dst_prefix}.c2.{j}.w", fold_wn(sd, f"{src_prefix}.convs2.{j}"), quant_ok=True)
            add_w(f"{dst_prefix}.c2.{j}.b", sd[f"{src_prefix}.convs2.{j}.bias"], quant_ok=False)
            add_w(f"{dst_prefix}.a1.{j}.w", sd[f"{src_prefix}.adain1.{j}.fc.weight"], quant_ok=False)
            add_w(f"{dst_prefix}.a1.{j}.b", sd[f"{src_prefix}.adain1.{j}.fc.bias"], quant_ok=False)
            add_w(f"{dst_prefix}.a2.{j}.w", sd[f"{src_prefix}.adain2.{j}.fc.weight"], quant_ok=False)
            add_w(f"{dst_prefix}.a2.{j}.b", sd[f"{src_prefix}.adain2.{j}.fc.bias"], quant_ok=False)
            add_w(f"{dst_prefix}.al1.{j}", sd[f"{src_prefix}.alpha1.{j}"].reshape(-1), quant_ok=False)
            add_w(f"{dst_prefix}.al2.{j}", sd[f"{src_prefix}.alpha2.{j}"].reshape(-1), quant_ok=False)

    # 1. PL-BERT + bert_encoder
    add_w("bert.emb.word", bert["embeddings.word_embeddings.weight"], quant_ok=False)
    add_w("bert.emb.pos",  bert["embeddings.position_embeddings.weight"], quant_ok=False)
    add_w("bert.emb.type", bert["embeddings.token_type_embeddings.weight"], quant_ok=False)
    add_w("bert.emb.ln_w", bert["embeddings.LayerNorm.weight"], quant_ok=False)
    add_w("bert.emb.ln_b", bert["embeddings.LayerNorm.bias"], quant_ok=False)
    add_w("bert.in_proj.w", bert["encoder.embedding_hidden_mapping_in.weight"], quant_ok=True)
    add_w("bert.in_proj.b", bert["encoder.embedding_hidden_mapping_in.bias"], quant_ok=False)

    lp = "encoder.albert_layer_groups.0.albert_layers.0"
    for nm, src in [("q", "query"), ("k", "key"), ("v", "value"), ("o", "dense")]:
        add_w(f"bert.attn.{nm}_w", bert[f"{lp}.attention.{src}.weight"], quant_ok=True)
        add_w(f"bert.attn.{nm}_b", bert[f"{lp}.attention.{src}.bias"], quant_ok=False)
    add_w("bert.attn.ln_w", bert[f"{lp}.attention.LayerNorm.weight"], quant_ok=False)
    add_w("bert.attn.ln_b", bert[f"{lp}.attention.LayerNorm.bias"], quant_ok=False)
    add_w("bert.ffn.w1",    bert[f"{lp}.ffn.weight"], quant_ok=True)
    add_w("bert.ffn.b1",    bert[f"{lp}.ffn.bias"], quant_ok=False)
    add_w("bert.ffn.w2",    bert[f"{lp}.ffn_output.weight"], quant_ok=True)
    add_w("bert.ffn.b2",    bert[f"{lp}.ffn_output.bias"], quant_ok=False)
    add_w("bert.ffn.ln_w",  bert[f"{lp}.full_layer_layer_norm.weight"], quant_ok=False)
    add_w("bert.ffn.ln_b",  bert[f"{lp}.full_layer_layer_norm.bias"], quant_ok=False)

    add_w("bert_enc.w", benc["weight"], quant_ok=True)
    add_w("bert_enc.b", benc["bias"], quant_ok=False)

    # 2. TextEncoder
    add_w("tenc.emb", tenc["embedding.weight"], quant_ok=False)
    for i in range(3):
        add_w(f"tenc.cnn.{i}.w",    fold_wn(tenc, f"cnn.{i}.0"), quant_ok=True)
        add_w(f"tenc.cnn.{i}.b",    tenc[f"cnn.{i}.0.bias"], quant_ok=False)
        add_w(f"tenc.cnn.{i}.ln_w", tenc[f"cnn.{i}.1.gamma"], quant_ok=False)
        add_w(f"tenc.cnn.{i}.ln_b", tenc[f"cnn.{i}.1.beta"], quant_ok=False)
    add_lstm("tenc.lstm", tenc, "lstm")

    # 3. ProsodyPredictor
    for i in range(3):
        add_lstm(f"pred.denc.l{i}", pred, f"text_encoder.lstms.{2 * i}")
        add_w(f"pred.denc.n{i}.w", pred[f"text_encoder.lstms.{2 * i + 1}.fc.weight"], quant_ok=False)
        add_w(f"pred.denc.n{i}.b", pred[f"text_encoder.lstms.{2 * i + 1}.fc.bias"], quant_ok=False)
    add_lstm("pred.dur_lstm", pred, "lstm")
    add_w("pred.dur_proj.w", pred["duration_proj.linear_layer.weight"], quant_ok=False)
    add_w("pred.dur_proj.b", pred["duration_proj.linear_layer.bias"], quant_ok=False)
    add_lstm("pred.shared", pred, "shared")
    for dst_br, src_br in [("f0", "F0"), ("n", "N")]:
        add_adain_resblk(f"pred.{dst_br}.0", pred, f"{src_br}.0", has_sc=False, has_pool=False)
        add_adain_resblk(f"pred.{dst_br}.1", pred, f"{src_br}.1", has_sc=True,  has_pool=True)
        add_adain_resblk(f"pred.{dst_br}.2", pred, f"{src_br}.2", has_sc=False, has_pool=False)
    add_w("pred.f0_proj.w", pred["F0_proj.weight"].reshape(-1), quant_ok=False)
    add_w("pred.f0_proj.b", pred["F0_proj.bias"].reshape(-1), quant_ok=False)
    add_w("pred.n_proj.w",  pred["N_proj.weight"].reshape(-1), quant_ok=False)
    add_w("pred.n_proj.b",  pred["N_proj.bias"].reshape(-1), quant_ok=False)

    # 4. Decoder
    add_w("dec.f0_conv.w", fold_wn(dec, "F0_conv").reshape(-1), quant_ok=False)
    add_w("dec.f0_conv.b", dec["F0_conv.bias"].reshape(-1), quant_ok=False)
    add_w("dec.n_conv.w",  fold_wn(dec, "N_conv").reshape(-1), quant_ok=False)
    add_w("dec.n_conv.b",  dec["N_conv.bias"].reshape(-1), quant_ok=False)
    add_w("dec.asr_res.w", fold_wn(dec, "asr_res.0"), quant_ok=False)
    add_w("dec.asr_res.b", dec["asr_res.0.bias"], quant_ok=False)
    add_adain_resblk("dec.enc", dec, "encode", has_sc=True, has_pool=False)
    for i in range(4):
        add_adain_resblk(f"dec.d{i}", dec, f"decode.{i}", has_sc=True, has_pool=(i == 3))

    # 5. iSTFTNet Generator
    add_w("gen.src_w", dec["generator.m_source.l_linear.weight"].reshape(-1), quant_ok=False)
    add_w("gen.src_b", dec["generator.m_source.l_linear.bias"].reshape(-1), quant_ok=False)
    for i in range(2):
        # Keep ConvTranspose1d weights in F32 for native ggml_conv_transpose_1d on Vulkan/Metal/CPU!
        add_w(f"gen.ups.{i}.w", fold_wn(dec, f"generator.ups.{i}"), quant_ok=False)
        add_w(f"gen.ups.{i}.b", dec[f"generator.ups.{i}.bias"], quant_ok=False)
        add_w(f"gen.nconv.{i}.w", dec[f"generator.noise_convs.{i}.weight"], quant_ok=True)
        add_w(f"gen.nconv.{i}.b", dec[f"generator.noise_convs.{i}.bias"], quant_ok=False)
        add_gen_resblock(f"gen.nres.{i}", dec, f"generator.noise_res.{i}")
    for r in range(6):
        add_gen_resblock(f"gen.res.{r}", dec, f"generator.resblocks.{r}")
    add_w("gen.post.w", fold_wn(dec, "generator.conv_post"), quant_ok=False)
    add_w("gen.post.b", dec["generator.conv_post.bias"], quant_ok=False)

    # 6. All 54 voice packs ([510, 256])
    for vf in voice_files:
        vp = load_pt_archive(vf).arr.astype(np.float32, copy=False).reshape(-1, 256)
        add_w(f"voice.{vf.stem}", vp, quant_ok=True)

    # 7. Optional embedded English US/GB CMUdict + KG2P neural frontend tables
    fe_count = 0
    if args.frontend_gguf and Path(args.frontend_gguf).is_file():
        kr = gguf.GGUFReader(args.frontend_gguf)
        for t in kr.tensors:
            if t.name.startswith("frontend."):
                writer.add_tensor(t.name, np.frombuffer(bytes(t.data), dtype=np.int8).copy())
                n_tensors += 1
                fe_count += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    sz_mib = Path(args.output).stat().st_size / (1024 * 1024)
    print(
        f"Converted Kokoro-82M -> {args.output} "
        f"({sz_mib:.2f} MiB, {n_tensors} tensors, {len(voice_names)} voices, "
        f"frontend_tables={fe_count}, dtype={args.dtype})"
    )


if __name__ == "__main__":
    main()
