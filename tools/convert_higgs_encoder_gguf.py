#!/usr/bin/env python3
"""Convert Higgs Audio V2 Codec Encoder (DAC Acoustic Encoder + HuBERT Semantic Encoder + RVQ) to GGUF.

Enables 100% pure C++20/ggml zero-Python voice cloning (--clone-wav) in llama-voice-cli and llama-voice-server:
  - Drops synthesis-only acoustic_decoder (86 MiB) and decoder_semantic (126 MiB).
  - Pre-folds HuBERT positional conv weight_norm into [16, 48, 48, 128] grouped kernels.
  - Pre-computes Snake1D inv_alpha = 1 / (alpha + 1e-9) for fused ggml-vulkan SNAKE shaders.
  - Pre-computes RVQ codebook L2 norms for fast exact Euclidean quantization.

Example:
    python3 tools/convert_higgs_encoder_gguf.py \
        --codec-dir /path/to/higgs-codec \
        --out models/higgs-codec-encoder-f16.gguf \
        --outtype f16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Allow using sibling llama.cpp gguf-py without pip-installing into system Python
_LOCAL_GGUF_PY = Path(__file__).resolve().parents[2] / "llama.cpp" / "source" / "gguf-py"
if _LOCAL_GGUF_PY.is_dir() and str(_LOCAL_GGUF_PY) not in sys.path:
    sys.path.insert(0, str(_LOCAL_GGUF_PY))

import gguf  # noqa: E402
from safetensors.numpy import load_file as load_safetensors_np  # noqa: E402

SNAKE_EPS = 1e-9
CODEBOOKS = 8

DTYPE_MAP = {
    "f32": gguf.GGMLQuantizationType.F32,
    "f16": gguf.GGMLQuantizationType.F16,
}


def load_safetensors_f32(path: Path) -> dict[str, np.ndarray]:
    try:
        raw = load_safetensors_np(str(path))
        return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in raw.items()}
    except TypeError:
        import torch
        from safetensors.torch import load_file as load_safetensors_torch

        raw = load_safetensors_torch(str(path))
        return {k: v.float().numpy() for k, v in raw.items()}


def add_tensor(writer: gguf.GGUFWriter, name: str, arr: np.ndarray, qtype: gguf.GGMLQuantizationType) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if qtype == gguf.GGMLQuantizationType.F32:
        writer.add_tensor(name, arr, raw_dtype=qtype)
    elif qtype == gguf.GGMLQuantizationType.F16:
        writer.add_tensor(name, arr.astype(np.float16), raw_dtype=qtype)
    else:
        raise ValueError(f"Unsupported qtype: {qtype}")


def add_snake(writer: gguf.GGUFWriter, st: dict[str, np.ndarray], src_key: str, dst_prefix: str) -> None:
    alpha = st[src_key].reshape(-1).astype(np.float32)
    inv_alpha = (1.0 / (alpha + SNAKE_EPS)).astype(np.float32)
    add_tensor(writer, f"{dst_prefix}.alpha", alpha, gguf.GGMLQuantizationType.F32)
    add_tensor(writer, f"{dst_prefix}.inv_alpha", inv_alpha, gguf.GGMLQuantizationType.F32)


def convert_higgs_encoder(codec_dir: Path, out_path: Path, outtype: str) -> None:
    cfg = json.loads((codec_dir / "config.json").read_text(encoding="utf-8"))
    st = load_safetensors_f32(codec_dir / "model.safetensors")

    acfg = cfg["acoustic_model_config"]
    scfg = cfg["semantic_model_config"]
    qtype = DTYPE_MAP[outtype]
    f32 = gguf.GGMLQuantizationType.F32

    downsampling = [int(x) for x in acfg["downsampling_ratios"]]
    sample_rate = int(cfg["sample_rate"])
    sem_sample_rate = int(cfg["semantic_sample_rate"])
    hop_length = int(acfg["hop_length"])
    codebook_size = int(cfg["codebook_size"])
    codebook_dim = int(cfg["codebook_dim"])
    acoustic_dim = int(acfg["hidden_size"])
    semantic_dim = int(scfg["hidden_size"])
    hidden_size = acoustic_dim + semantic_dim
    sem_down = int(round((hop_length / sample_rate) / (int(cfg["downsample_factor"]) / sem_sample_rate)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_path), arch="higgs-codec-encoder")
    writer.add_name("Higgs Audio V2 Codec Encoder")
    writer.add_file_type(1 if qtype == gguf.GGMLQuantizationType.F16 else 0)

    writer.add_uint32("higgs_enc.sample_rate", sample_rate)
    writer.add_uint32("higgs_enc.semantic_sample_rate", sem_sample_rate)
    writer.add_uint32("higgs_enc.hop_length", hop_length)
    writer.add_uint32("higgs_enc.n_codebooks", CODEBOOKS)
    writer.add_uint32("higgs_enc.codebook_size", codebook_size)
    writer.add_uint32("higgs_enc.codebook_dim", codebook_dim)
    writer.add_uint32("higgs_enc.hidden_size", hidden_size)
    writer.add_uint32("higgs_enc.acoustic_dim", acoustic_dim)
    writer.add_uint32("higgs_enc.semantic_dim", semantic_dim)
    writer.add_uint32("higgs_enc.semantic_downsample", sem_down)
    writer.add_array("higgs_enc.downsampling_ratios", downsampling)

    writer.add_uint32("higgs_enc.hubert.n_layers", int(scfg["num_hidden_layers"]))
    writer.add_uint32("higgs_enc.hubert.n_heads", int(scfg["num_attention_heads"]))
    writer.add_uint32("higgs_enc.hubert.pos_conv_groups", int(scfg["num_conv_pos_embedding_groups"]))
    writer.add_uint32("higgs_enc.hubert.pos_conv_kernel", int(scfg["num_conv_pos_embeddings"]))
    writer.add_float32("higgs_enc.hubert.ln_eps", float(scfg["layer_norm_eps"]))
    writer.add_array("higgs_enc.hubert.conv_kernels", [int(x) for x in scfg["conv_kernel"]])
    writer.add_array("higgs_enc.hubert.conv_strides", [int(x) for x in scfg["conv_stride"]])

    # 1. Acoustic DAC Encoder (mirror of DacDecoder)
    add_tensor(writer, "ac.conv1.weight", st["acoustic_encoder.conv1.weight"], f32)
    add_tensor(writer, "ac.conv1.bias", st["acoustic_encoder.conv1.bias"], f32)

    for b in range(len(downsampling)):
        sp = f"acoustic_encoder.block.{b}"
        dp = f"ac.blk.{b}"
        for r in range(3):
            sr = f"{sp}.res_unit{r + 1}"
            dr = f"{dp}.res.{r}"
            add_snake(writer, st, f"{sr}.snake1.alpha", f"{dr}.snake1")
            add_tensor(writer, f"{dr}.conv1.weight", st[f"{sr}.conv1.weight"], qtype)
            add_tensor(writer, f"{dr}.conv1.bias", st[f"{sr}.conv1.bias"], f32)
            add_snake(writer, st, f"{sr}.snake2.alpha", f"{dr}.snake2")
            w2 = st[f"{sr}.conv2.weight"]
            assert w2.ndim == 3 and w2.shape[2] == 1
            add_tensor(writer, f"{dr}.conv2.weight", w2[:, :, 0], qtype)
            add_tensor(writer, f"{dr}.conv2.bias", st[f"{sr}.conv2.bias"], f32)
        add_snake(writer, st, f"{sp}.snake1.alpha", f"{dp}.snake1")
        add_tensor(writer, f"{dp}.conv1.weight", st[f"{sp}.conv1.weight"], qtype)
        add_tensor(writer, f"{dp}.conv1.bias", st[f"{sp}.conv1.bias"], f32)

    add_snake(writer, st, "acoustic_encoder.snake1.alpha", "ac.snake_out")
    add_tensor(writer, "ac.conv2.weight", st["acoustic_encoder.conv2.weight"], qtype)
    add_tensor(writer, "ac.conv2.bias", st["acoustic_encoder.conv2.bias"], f32)

    # 2. HuBERT Semantic Model
    n_fe = int(scfg["num_feat_extract_layers"])
    add_tensor(writer, "hub.fe.0.conv.weight", st["semantic_model.feature_extractor.conv_layers.0.conv.weight"], f32)
    add_tensor(writer, "hub.fe.0.gn.weight", st["semantic_model.feature_extractor.conv_layers.0.layer_norm.weight"], f32)
    add_tensor(writer, "hub.fe.0.gn.bias", st["semantic_model.feature_extractor.conv_layers.0.layer_norm.bias"], f32)
    for i in range(1, n_fe):
        add_tensor(writer, f"hub.fe.{i}.conv.weight", st[f"semantic_model.feature_extractor.conv_layers.{i}.conv.weight"], qtype)

    add_tensor(writer, "hub.fp.ln.weight", st["semantic_model.feature_projection.layer_norm.weight"], f32)
    add_tensor(writer, "hub.fp.ln.bias", st["semantic_model.feature_projection.layer_norm.bias"], f32)
    add_tensor(writer, "hub.fp.proj.weight", st["semantic_model.feature_projection.projection.weight"], qtype)
    add_tensor(writer, "hub.fp.proj.bias", st["semantic_model.feature_projection.projection.bias"], f32)

    # Pre-fold HuBERT positional conv weight_norm (dim=2) and split into [G, C/G, C/G, K]
    g_w = st["semantic_model.encoder.pos_conv_embed.conv.parametrizations.weight.original0"]  # [1, 1, 128]
    v_w = st["semantic_model.encoder.pos_conv_embed.conv.parametrizations.weight.original1"]  # [768, 48, 128]
    v_norm = np.sqrt(np.sum(v_w * v_w, axis=(0, 1), keepdims=True) + 1e-12)
    pos_w = (g_w * v_w / v_norm).astype(np.float32)  # [768, 48, 128]
    groups = int(scfg["num_conv_pos_embedding_groups"])
    c_per_g = semantic_dim // groups
    pos_w_4d = pos_w.reshape(groups, c_per_g, c_per_g, pos_w.shape[2])  # ggml: [K=128, ICg=48, OCg=48, G=16]
    add_tensor(writer, "hub.pos_conv.weight", pos_w_4d, qtype)
    add_tensor(writer, "hub.pos_conv.bias", st["semantic_model.encoder.pos_conv_embed.conv.bias"], f32)

    add_tensor(writer, "hub.enc.ln.weight", st["semantic_model.encoder.layer_norm.weight"], f32)
    add_tensor(writer, "hub.enc.ln.bias", st["semantic_model.encoder.layer_norm.bias"], f32)

    n_layers = int(scfg["num_hidden_layers"])
    for l in range(n_layers):
        sp = f"semantic_model.encoder.layers.{l}"
        dp = f"hub.blk.{l}"
        for k_src, k_dst in [
            ("attention.q_proj", "attn_q"),
            ("attention.k_proj", "attn_k"),
            ("attention.v_proj", "attn_v"),
            ("attention.out_proj", "attn_o"),
            ("feed_forward.intermediate_dense", "ffn_up"),
            ("feed_forward.output_dense", "ffn_down"),
        ]:
            add_tensor(writer, f"{dp}.{k_dst}.weight", st[f"{sp}.{k_src}.weight"], qtype)
            add_tensor(writer, f"{dp}.{k_dst}.bias", st[f"{sp}.{k_src}.bias"], f32)
        add_tensor(writer, f"{dp}.attn_ln.weight", st[f"{sp}.layer_norm.weight"], f32)
        add_tensor(writer, f"{dp}.attn_ln.bias", st[f"{sp}.layer_norm.bias"], f32)
        add_tensor(writer, f"{dp}.ffn_ln.weight", st[f"{sp}.final_layer_norm.weight"], f32)
        add_tensor(writer, f"{dp}.ffn_ln.bias", st[f"{sp}.final_layer_norm.bias"], f32)

    # 3. Semantic Conv Encoder (encoder_semantic)
    add_tensor(writer, "sem.conv.weight", st["encoder_semantic.conv.weight"], qtype)
    n_sem_blocks = len(cfg["strides"])
    for b in range(n_sem_blocks):
        sp = f"encoder_semantic.conv_blocks.{b}"
        dp = f"sem.blk.{b}"
        for r in range(len(cfg["block_dilations"])):
            add_tensor(writer, f"{dp}.res.{r}.conv1.weight", st[f"{sp}.res_units.{r}.conv1.weight"], qtype)
            w2 = st[f"{sp}.res_units.{r}.conv2.weight"]
            assert w2.ndim == 3 and w2.shape[2] == 1
            add_tensor(writer, f"{dp}.res.{r}.conv2.weight", w2[:, :, 0], qtype)
        add_tensor(writer, f"{dp}.conv.weight", st[f"{sp}.conv.weight"], qtype)
        add_tensor(writer, f"{dp}.conv.bias", st[f"{sp}.conv.bias"], f32)

    # 4. Fusion FC + 8-stage Residual Vector Quantizer (kept F32 for exact Euclidean codebook parity)
    add_tensor(writer, "fc.weight", st["fc.weight"], f32)
    add_tensor(writer, "fc.bias", st["fc.bias"], f32)
    for q in range(CODEBOOKS):
        sp = f"quantizer.quantizers.{q}"
        dp = f"rvq.{q}"
        add_tensor(writer, f"{dp}.proj_in.weight", st[f"{sp}.project_in.weight"], f32)
        add_tensor(writer, f"{dp}.proj_in.bias", st[f"{sp}.project_in.bias"], f32)
        add_tensor(writer, f"{dp}.proj_out.weight", st[f"{sp}.project_out.weight"], f32)
        add_tensor(writer, f"{dp}.proj_out.bias", st[f"{sp}.project_out.bias"], f32)
        emb = st[f"{sp}.codebook.embed"]  # [1024, 64]
        emb_norm2 = np.sum(emb * emb, axis=1).astype(np.float32)  # [1024]
        add_tensor(writer, f"{dp}.embed", emb, f32)
        add_tensor(writer, f"{dp}.embed_norm2", emb_norm2, f32)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({sz_mb:.2f} MiB, type={outtype}, layers={n_layers}, codebooks={CODEBOOKS})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert Higgs Audio V2 Codec Encoder to GGUF")
    parser.add_argument("--codec-dir", type=Path, required=True, help="Path to higgs-codec directory")
    parser.add_argument("--out", type=Path, required=True, help="Output GGUF path")
    parser.add_argument("--outtype", choices=["f16", "f32"], default="f16", help="Weight precision (default: f16)")
    args = parser.parse_args()
    convert_higgs_encoder(args.codec_dir, args.out, args.outtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
