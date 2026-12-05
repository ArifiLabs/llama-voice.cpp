#!/usr/bin/env python3
"""Convert Reverb-TTS (Qwen3-24L acoustic generator) and Higgs Audio V2 DAC decoder to GGUF.

Outputs lean, self-contained GGUF files for llama-voice.cpp:
  1. Higgs Audio V2 DAC decoder (stripped synthesis-only bundle):
     - Drops synthesis-unused HuBERT (360 MiB), acoustic_encoder (196 MiB), and semantic convs (126 MiB).
     - Pre-folds quantizer.decode (8 codebooks) + fc2 into a single [8192, 256] lookup table + [256] bias.
     - Pre-packs ConvTranspose1d weights into [OC*K, IC] layout for fast Vulkan MUL_MAT + COL2IM_1D.
     - Pre-computes Snake1D inv_alpha = 1 / (alpha + 1e-9).
  2. Reverb-TTS acoustic generator:
     - Dequantizes per-channel int8 safetensors to FP32, pre-centers audio_heads per codebook,
       and exports to Q8_0, F16, or F32 GGUF.
     - Embeds the Qwen2 byte-level BPE vocabulary, merges, and special tokens directly in GGUF metadata.

Example:
    python3 tools/convert_reverb_gguf.py \
        --reverb-dir /path/to/reverb-tts \
        --codec-dir  /path/to/higgs-codec \
        --out-dir    models \
        --llm-type   q8_0 \
        --dac-type   f32
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Allow using sibling llama.cpp gguf-py without pip-installing into system Python
_LOCAL_GGUF_PY = Path(__file__).resolve().parents[2] / "llama.cpp" / "source" / "gguf-py"
if _LOCAL_GGUF_PY.is_dir() and str(_LOCAL_GGUF_PY) not in sys.path:
    sys.path.insert(0, str(_LOCAL_GGUF_PY))

import gguf  # noqa: E402
from safetensors.numpy import load_file as load_safetensors_np  # noqa: E402

CODEBOOKS = 8
CODES = 1025
SNAKE_EPS = 1e-9

DTYPE_MAP = {
    "f32": gguf.GGMLQuantizationType.F32,
    "f16": gguf.GGMLQuantizationType.F16,
    "q8_0": gguf.GGMLQuantizationType.Q8_0,
}


def load_safetensors_as_f32_dict(path: Path) -> dict[str, np.ndarray]:
    """Load a safetensors file (including BF16 tensors) into numpy arrays."""
    # safetensors.numpy raises on BF16 unless torch is used; fallback cleanly via torch if needed
    try:
        return load_safetensors_np(str(path))
    except TypeError:
        import torch
        from safetensors.torch import load_file as load_safetensors_torch

        raw = load_safetensors_torch(str(path))
        out: dict[str, np.ndarray] = {}
        for k, t in raw.items():
            if t.dtype == torch.bfloat16:
                out[k] = t.float().numpy()
            else:
                out[k] = t.numpy()
        return out


def add_tensor_quantized(
    writer: gguf.GGUFWriter,
    name: str,
    arr: np.ndarray,
    qtype: gguf.GGMLQuantizationType,
) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if qtype == gguf.GGMLQuantizationType.F32:
        writer.add_tensor(name, arr, raw_dtype=qtype)
    elif qtype == gguf.GGMLQuantizationType.F16:
        writer.add_tensor(name, arr.astype(np.float16), raw_dtype=qtype)
    elif qtype == gguf.GGMLQuantizationType.Q8_0:
        if arr.shape[-1] % 32 != 0:
            writer.add_tensor(name, arr.astype(np.float16), raw_dtype=gguf.GGMLQuantizationType.F16)
        else:
            qdata = gguf.quants.quantize(arr, qtype)
            writer.add_tensor(name, qdata, raw_dtype=qtype)
    else:
        raise ValueError(f"Unsupported qtype: {qtype}")


def convert_higgs_dac(codec_dir: Path, out_path: Path, dac_type: str) -> None:
    cfg = json.loads((codec_dir / "config.json").read_text(encoding="utf-8"))
    st = load_safetensors_as_f32_dict(codec_dir / "model.safetensors")

    acfg = cfg["acoustic_model_config"]
    upsampling = [int(x) for x in acfg["upsampling_ratios"]]
    sample_rate = int(cfg["sample_rate"])
    hop_length = int(acfg["hop_length"])
    latent_dim = int(acfg["hidden_size"])
    dec_hidden = int(acfg["decoder_hidden_size"])
    codebook_size = int(cfg["codebook_size"])
    n_codebooks = CODEBOOKS

    qtype = DTYPE_MAP[dac_type]
    if qtype == gguf.GGMLQuantizationType.Q8_0:
        # Conv kernels with K=7 or C=32 are best kept F16/F32 for audio fidelity
        qtype = gguf.GGMLQuantizationType.F16

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_path), arch="higgs_dac")
    writer.add_name("Higgs-Audio-V2-DAC-Decoder")
    writer.add_uint32("higgs_dac.sample_rate", sample_rate)
    writer.add_uint32("higgs_dac.hop_length", hop_length)
    writer.add_uint32("higgs_dac.n_codebooks", n_codebooks)
    writer.add_uint32("higgs_dac.codebook_size", codebook_size)
    writer.add_uint32("higgs_dac.latent_dim", latent_dim)
    writer.add_uint32("higgs_dac.decoder_hidden_size", dec_hidden)
    writer.add_array("higgs_dac.upsampling_ratios", upsampling)
    writer.add_float32("higgs_dac.snake_eps", SNAKE_EPS)

    # Pre-fold RVQ quantizer.decode + fc2:
    #   quantized_sum = sum_{c=0..7} (embed[c][code] @ proj_out[c].T + proj_out_bias[c])
    #   latent = quantized_sum @ fc2.T + fc2.bias
    #          = sum_{c=0..7} (embed[c][code] @ (proj_out[c].T @ fc2.T)) + (fc2.bias + sum_c(proj_out_bias[c]) @ fc2.T)
    fc2_w = st["fc2.weight"].astype(np.float64)  # [256, 1024]
    fc2_b = st["fc2.bias"].astype(np.float64)    # [256]

    folded_tables: list[np.ndarray] = []
    bias_sum = np.zeros((fc2_w.shape[1],), dtype=np.float64)
    for c in range(n_codebooks):
        embed = st[f"quantizer.quantizers.{c}.codebook.embed"].astype(np.float64)          # [1024, 64]
        proj_w = st[f"quantizer.quantizers.{c}.project_out.weight"].astype(np.float64)     # [1024, 64]
        proj_b = st[f"quantizer.quantizers.{c}.project_out.bias"].astype(np.float64)       # [1024]
        # [1024, 64] @ [64, 1024] @ [1024, 256] -> [1024, 256]
        t_c = (embed @ proj_w.T) @ fc2_w.T
        folded_tables.append(t_c.astype(np.float32))
        bias_sum += proj_b

    code_table = np.concatenate(folded_tables, axis=0)  # [8192, 256]
    code_bias = (fc2_b + bias_sum @ fc2_w.T).astype(np.float32)  # [256]

    add_tensor_quantized(writer, "code_table", code_table, qtype)
    writer.add_tensor("code_bias", np.ascontiguousarray(code_bias, dtype=np.float32))

    # Input Conv1d: [1024, 256, 7]
    add_tensor_quantized(writer, "conv1.weight", st["acoustic_decoder.conv1.weight"], qtype)
    writer.add_tensor("conv1.bias", np.ascontiguousarray(st["acoustic_decoder.conv1.bias"], dtype=np.float32))

    def add_snake(dst_prefix: str, src_key: str) -> None:
        alpha = np.ascontiguousarray(st[src_key].reshape(-1), dtype=np.float32)
        inv_alpha = (1.0 / (alpha.astype(np.float64) + SNAKE_EPS)).astype(np.float32)
        writer.add_tensor(f"{dst_prefix}.alpha", alpha)
        writer.add_tensor(f"{dst_prefix}.inv_alpha", inv_alpha)

    for b in range(len(upsampling)):
        add_snake(f"blk.{b}.snake1", f"acoustic_decoder.block.{b}.snake1.alpha")

        # ConvTranspose1d weight: PyTorch [IC, OC, K] -> GEMM+COL2IM_1D packed [OC*K, IC]
        w_ct = st[f"acoustic_decoder.block.{b}.conv_t1.weight"].astype(np.float32)  # [IC, OC, K]
        ic, oc, k = w_ct.shape
        w_gemm = np.ascontiguousarray(w_ct.transpose(1, 2, 0).reshape(oc * k, ic))  # [OC*K, IC]
        add_tensor_quantized(writer, f"blk.{b}.conv_t1.weight_gemm", w_gemm, qtype)
        writer.add_tensor(
            f"blk.{b}.conv_t1.bias",
            np.ascontiguousarray(st[f"acoustic_decoder.block.{b}.conv_t1.bias"], dtype=np.float32),
        )

        for r in range(3):
            ru = f"acoustic_decoder.block.{b}.res_unit{r + 1}"
            dp = f"blk.{b}.res.{r}"
            add_snake(f"{dp}.snake1", f"{ru}.snake1.alpha")
            add_tensor_quantized(writer, f"{dp}.conv1.weight", st[f"{ru}.conv1.weight"], qtype)
            writer.add_tensor(f"{dp}.conv1.bias", np.ascontiguousarray(st[f"{ru}.conv1.bias"], dtype=np.float32))
            add_snake(f"{dp}.snake2", f"{ru}.snake2.alpha")
            # K=1 Conv1d: squeeze [OC, IC, 1] -> [OC, IC] for direct MUL_MAT (zero im2col)
            w2 = st[f"{ru}.conv2.weight"].astype(np.float32)
            assert w2.ndim == 3 and w2.shape[2] == 1, f"Unexpected res conv2 shape: {w2.shape}"
            add_tensor_quantized(writer, f"{dp}.conv2.weight", w2[:, :, 0], qtype)
            writer.add_tensor(f"{dp}.conv2.bias", np.ascontiguousarray(st[f"{ru}.conv2.bias"], dtype=np.float32))

    # Final Snake1d + Conv1d(32 -> 1, K=7) — keep final output conv in F32 (896 bytes)
    add_snake("snake_out", "acoustic_decoder.snake1.alpha")
    writer.add_tensor(
        "conv2.weight",
        np.ascontiguousarray(st["acoustic_decoder.conv2.weight"], dtype=np.float32),
    )
    writer.add_tensor(
        "conv2.bias",
        np.ascontiguousarray(st["acoustic_decoder.conv2.bias"], dtype=np.float32),
    )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({size_mb:.2f} MiB, dac_type={dac_type})")


def _dequantize_reverb(weights: dict[str, np.ndarray], quant: dict[str, Any] | None) -> dict[str, np.ndarray]:
    if not quant:
        return weights
    out = dict(weights)
    scale_keys = [k for k in out if k.endswith("_scale")]
    for sk in scale_keys:
        name = sk[: -len("_scale")]
        scale = out.pop(sk).astype(np.float32)
        codes = out[name].astype(np.float32)
        out[name] = codes * scale
    return out


def convert_reverb_model(reverb_dir: Path, out_path: Path, llm_type: str, variant: str = "int8") -> None:
    weights_dir = reverb_dir / "model" / "safetensors" / variant
    tok_dir = reverb_dir / "model"
    cfg = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
    tok = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
    lcfg = cfg["llm_config"]

    st_raw = load_safetensors_as_f32_dict(weights_dir / "model.safetensors")
    st = _dequantize_reverb(st_raw, cfg.get("quantization"))

    qtype = DTYPE_MAP[llm_type]
    emb_qtype = gguf.GGMLQuantizationType.F16 if qtype == gguf.GGMLQuantizationType.Q8_0 else qtype
    # Note: text_embd.table [62035, 256] quantizes cleanly to Q8_0 (256 % 32 == 0) saving ~15 MiB!
    table_qtype = qtype

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_path), arch="reverb_tts")
    writer.add_name(f"Reverb-TTS-{llm_type}")

    n_layers = int(lcfg["num_hidden_layers"])
    hidden_size = int(lcfg["hidden_size"])
    inter_size = int(lcfg["intermediate_size"])
    n_heads = int(lcfg["num_attention_heads"])
    n_kv_heads = int(lcfg["num_key_value_heads"])
    head_dim = int(lcfg["head_dim"])
    vocab_size = int(lcfg["vocab_size"])
    emb_rank = int(st["llm.embed_tokens.table.weight"].shape[1])
    rope_theta = float(lcfg.get("rope_parameters", {}).get("rope_theta", 1000000.0))
    rms_eps = float(lcfg.get("rms_norm_eps", 1e-6))

    writer.add_uint32("reverb_tts.block_count", n_layers)
    writer.add_uint32("reverb_tts.embedding_length", hidden_size)
    writer.add_uint32("reverb_tts.embedding_rank", emb_rank)
    writer.add_uint32("reverb_tts.feed_forward_length", inter_size)
    writer.add_uint32("reverb_tts.attention.head_count", n_heads)
    writer.add_uint32("reverb_tts.attention.head_count_kv", n_kv_heads)
    writer.add_uint32("reverb_tts.attention.key_length", head_dim)
    writer.add_uint32("reverb_tts.attention.value_length", head_dim)
    writer.add_float32("reverb_tts.attention.layer_norm_rms_epsilon", rms_eps)
    writer.add_float32("reverb_tts.rope.freq_base", rope_theta)
    writer.add_uint32("reverb_tts.vocab_size", vocab_size)
    writer.add_uint32("reverb_tts.num_audio_codebooks", int(cfg.get("num_audio_codebook", CODEBOOKS)))
    writer.add_uint32("reverb_tts.audio_vocab_size", int(cfg.get("audio_vocab_size", CODES)))
    writer.add_uint32("reverb_tts.audio_mask_id", int(cfg.get("audio_mask_id", 1024)))

    # Embed Qwen2 byte-level BPE tokenizer
    base_vocab: dict[str, int] = tok["model"]["vocab"]
    added_tokens: list[dict[str, Any]] = tok.get("added_tokens", [])
    tokens = [""] * vocab_size
    token_types = [1] * vocab_size  # 1 = NORMAL, 3 = CONTROL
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

    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(tokens)
    writer.add_token_types(token_types)
    writer.add_token_merges(merges)
    writer.add_eos_token_id(int(cfg.get("eos_token_id", 62004)))
    writer.add_pad_token_id(int(cfg.get("pad_token_id", 62002)))

    # Embeddings and pre-centered audio heads
    add_tensor_quantized(writer, "text_embd.table", st["llm.embed_tokens.table.weight"], table_qtype)
    add_tensor_quantized(writer, "text_embd.project", st["llm.embed_tokens.project.weight"], emb_qtype)
    add_tensor_quantized(writer, "audio_embd.weight", st["audio_embeddings.weight"], emb_qtype)

    heads = st["audio_heads.weight"].astype(np.float32).reshape(CODEBOOKS, CODES, hidden_size)
    heads = heads - heads.mean(axis=1, keepdims=True)
    # Split into 3 independently aligned head groups matching the sampler's 3 pass types:
    #   cb01 (codebooks 0-1: main diffusion steps), cb23 (2-3: polish 1), cb47 (4-7: polish 1 & 2)
    add_tensor_quantized(writer, "audio_heads.cb01.weight", heads[0:2].reshape(2 * CODES, hidden_size), qtype)
    add_tensor_quantized(writer, "audio_heads.cb23.weight", heads[2:4].reshape(2 * CODES, hidden_size), qtype)
    add_tensor_quantized(writer, "audio_heads.cb47.weight", heads[4:8].reshape(4 * CODES, hidden_size), qtype)

    writer.add_tensor("output_norm.weight", np.ascontiguousarray(st["llm.norm.weight"], dtype=np.float32))

    # 24 Qwen3 layers
    for i in range(n_layers):
        sp = f"llm.layers.{i}"
        dp = f"blk.{i}"
        writer.add_tensor(f"{dp}.attn_norm.weight", np.ascontiguousarray(st[f"{sp}.input_layernorm.weight"], dtype=np.float32))
        writer.add_tensor(f"{dp}.ffn_norm.weight", np.ascontiguousarray(st[f"{sp}.post_attention_layernorm.weight"], dtype=np.float32))
        writer.add_tensor(f"{dp}.attn_q_norm.weight", np.ascontiguousarray(st[f"{sp}.self_attn.q_norm.weight"], dtype=np.float32))
        writer.add_tensor(f"{dp}.attn_k_norm.weight", np.ascontiguousarray(st[f"{sp}.self_attn.k_norm.weight"], dtype=np.float32))

        add_tensor_quantized(writer, f"{dp}.attn_q.weight", st[f"{sp}.self_attn.q_proj.weight"], qtype)
        add_tensor_quantized(writer, f"{dp}.attn_k.weight", st[f"{sp}.self_attn.k_proj.weight"], qtype)
        add_tensor_quantized(writer, f"{dp}.attn_v.weight", st[f"{sp}.self_attn.v_proj.weight"], qtype)
        add_tensor_quantized(writer, f"{dp}.attn_output.weight", st[f"{sp}.self_attn.o_proj.weight"], qtype)
        add_tensor_quantized(writer, f"{dp}.ffn_gate.weight", st[f"{sp}.mlp.gate_proj.weight"], qtype)
        add_tensor_quantized(writer, f"{dp}.ffn_up.weight", st[f"{sp}.mlp.up_proj.weight"], qtype)
        add_tensor_quantized(writer, f"{dp}.ffn_down.weight", st[f"{sp}.mlp.down_proj.weight"], qtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({size_mb:.2f} MiB, llm_type={llm_type})")


def main() -> int:
    data_dir = Path(os.environ.get("LLAMA_VOICE_DATA_DIR", "models"))
    parser = argparse.ArgumentParser(description="Convert Reverb-TTS and Higgs Audio V2 DAC to GGUF")
    parser.add_argument(
        "--reverb-dir",
        type=Path,
        default=data_dir / "reverb-tts" / "models" / "reverb-tts",
    )
    parser.add_argument(
        "--codec-dir",
        type=Path,
        default=data_dir / "reverb-tts" / "models" / "higgs-codec",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--llm-type", choices=("q8_0", "f16", "f32"), default="q8_0")
    parser.add_argument("--dac-type", choices=("f32", "f16"), default="f32")
    parser.add_argument("--only", choices=("all", "dac", "reverb"), default="all")
    args = parser.parse_args()

    if args.only in ("all", "dac"):
        convert_higgs_dac(args.codec_dir, args.out_dir / f"higgs-dac-decoder-{args.dac_type}.gguf", args.dac_type)
    if args.only in ("all", "reverb"):
        convert_reverb_model(args.reverb_dir, args.out_dir / f"reverb-tts-{args.llm_type}.gguf", args.llm_type)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
