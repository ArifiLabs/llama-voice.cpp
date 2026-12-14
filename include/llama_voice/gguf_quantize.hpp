#pragma once

#include <cstdint>
#include <string>

namespace llama_voice {

struct GgufQuantizeOptions {
    std::string target_type    = "q4_k"; // q8_0, q6_k, q5_0, q5_k, q4_k, q4_0, iq4_nl, iq4_xs, q3_k, f16
    std::string cp_target_type;          // optional mixed-precision override for cp.*/dd.*/depth_decoder.*
    std::string attn_target_type;        // optional role override for backbone attention (q/k/v/o)
    std::string ffn_target_type;         // optional role override for backbone FFN (gate/up/down)
    std::string cp_attn_target_type;     // optional role override for depth-decoder / CP attention
    std::string cp_ffn_target_type;      // optional role override for depth-decoder / CP FFN
    std::string head_target_type;        // optional role override for lm_head / codec_head / audio_heads
    std::string te_target_type;          // optional role override for text encoder (te.*)
    bool        quantize_lm_head    = true;
    bool        quantize_embeddings = false; // keep token/audio embeddings >= Q8_0 for quality
    int         n_threads           = 0;     // 0 = auto (parallel per-tensor quantization)
};

// Parse comma-separated mixed-precision recipe string (e.g. "attn=q6_k,cp_attn=q6_k,cp_ffn=iq4_xs,head=q8_0").
bool apply_quantize_recipe(const std::string & recipe, GgufQuantizeOptions & opts, std::string * err = nullptr);

struct GgufQuantizeResult {
    bool        ok              = false;
    std::string error;
    int         total_tensors   = 0;
    int         quant_tensors   = 0;
    uint64_t    input_bytes     = 0;
    uint64_t    output_bytes    = 0;
    double      elapsed_ms      = 0.0;
};

// Pure C++20 zero-Python GGUF weight quantizer powered directly by ggml_quantize_chunk().
// Preserves 100% of GGUF KV metadata, vocabularies, voice tables, norms, biases, and 3D convs
// while quantizing eligible 2D projection/FFN/attention matrices cleanly.
GgufQuantizeResult quantize_gguf_file(
    const std::string &         in_path,
    const std::string &         out_path,
    const GgufQuantizeOptions & opts = {});

} // namespace llama_voice
