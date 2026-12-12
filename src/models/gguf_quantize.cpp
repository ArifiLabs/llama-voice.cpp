#include "llama_voice/gguf_quantize.hpp"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace llama_voice {

namespace {

std::string to_lower_str(std::string s) {
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool parse_target_type(const std::string & name, ggml_type & out) {
    const std::string t = to_lower_str(name);
    if (t == "q8_0") { out = GGML_TYPE_Q8_0; return true; }
    if (t == "q6_k") { out = GGML_TYPE_Q6_K; return true; }
    if (t == "q5_0") { out = GGML_TYPE_Q5_0; return true; }
    if (t == "q5_k") { out = GGML_TYPE_Q5_K; return true; }
    if (t == "q4_k") { out = GGML_TYPE_Q4_K; return true; }
    if (t == "q4_0") { out = GGML_TYPE_Q4_0; return true; }
    if (t == "f16")  { out = GGML_TYPE_F16;  return true; }
    return false;
}

bool contains_ci(const std::string & hay, const char * needle) {
    const std::string lh = to_lower_str(hay);
    return lh.find(needle) != std::string::npos;
}

bool ends_with_ci(const std::string & hay, const char * suffix) {
    const std::string lh = to_lower_str(hay);
    const size_t sl = std::strlen(suffix);
    return lh.size() >= sl && lh.compare(lh.size() - sl, sl, suffix) == 0;
}

ggml_type resolve_tensor_quant_type(
    const ggml_tensor *         t,
    ggml_type                   dst_type,
    const GgufQuantizeOptions & opts) {
    if (!t) return GGML_TYPE_COUNT;
    const std::string name(t->name);
    // Voice style tables (2D or 3D [256, 1, 510]): compact safely from F32 -> F16 (-50% size, lossless style precision)
    if (contains_ci(name, "voice")) {
        return (t->type == GGML_TYPE_F32 && ggml_nelements(t) >= 4096) ? GGML_TYPE_F16 : GGML_TYPE_COUNT;
    }
    const int n_dims = ggml_n_dims(t);
    if (n_dims != 2) return GGML_TYPE_COUNT;
    if (t->ne[0] <= 0 || t->ne[1] <= 0) return GGML_TYPE_COUNT;
    if (ggml_nelements(t) < 4096) return GGML_TYPE_COUNT;

    // Graceful block-size fallback (matches llama-quantize): K-quants need ne[0]%256==0;
    // when ne[0] is a multiple of 32 (e.g. Moonshine d=640), fall back cleanly to Q5_0 / Q4_0!
    ggml_type eff_type = dst_type;
    const int64_t blk = ggml_blck_size(eff_type);
    if (blk > 1 && (t->ne[0] % blk) != 0) {
        if ((t->ne[0] % 32) == 0) {
            if (eff_type == GGML_TYPE_Q4_K)      eff_type = GGML_TYPE_Q4_0;
            else if (eff_type == GGML_TYPE_Q5_K) eff_type = GGML_TYPE_Q5_0;
            else if (eff_type == GGML_TYPE_Q6_K) eff_type = GGML_TYPE_Q5_0;
            else return GGML_TYPE_COUNT;
        } else {
            return GGML_TYPE_COUNT;
        }
    }

    // Preserve norms, biases, scales, mel filterbanks, positional embeddings, and frontend G2P tables.
    // Note: 2D Conformer pointwise 1x1 linear projections (conv_pw1.w / conv_pw2.w) are standard GEMMs
    // and quantize cleanly; true spatial/depthwise conv kernels (conv0, conv_dw, conv1_dw, ...) stay untouched.
    const bool is_pointwise_gemm = ends_with_ci(name, "conv_pw1.w") || ends_with_ci(name, "conv_pw2.w");
    if (contains_ci(name, "norm") ||
        contains_ci(name, "bias") ||
        ends_with_ci(name, ".b") ||
        ends_with_ci(name, "_b") ||
        contains_ci(name, "pos_emb") ||
        contains_ci(name, "cmudict") ||
        contains_ci(name, "kg2p") ||
        contains_ci(name, "g2p") ||
        contains_ci(name, "window") ||
        contains_ci(name, "filterbank") ||
        contains_ci(name, "mel_filter") ||
        contains_ci(name, "align.sub") ||
        contains_ci(name, "alpha") ||
        contains_ci(name, "beta") ||
        contains_ci(name, "gamma") ||
        (contains_ci(name, "conv") && !is_pointwise_gemm)) {
        return GGML_TYPE_COUNT;
    }
    const bool is_embd = contains_ci(name, "token_embd") ||
                         contains_ci(name, "audio_embd") ||
                         contains_ci(name, "text_embd") ||
                         contains_ci(name, "text_embedding") ||
                         contains_ci(name, "codec_embedding") ||
                         contains_ci(name, "text_proj") ||
                         contains_ci(name, "mtp_proj") ||
                         contains_ci(name, "word_emb") ||
                         contains_ci(name, "dec.emb") ||
                         contains_ci(name, "embedder.linear");
    if (is_embd && !opts.quantize_embeddings) return GGML_TYPE_COUNT;

    const bool is_head = contains_ci(name, "lm_head") ||
                         contains_ci(name, "codec_head") ||
                         contains_ci(name, "output.weight");
    if (is_head && !opts.quantize_lm_head) return GGML_TYPE_COUNT;

    // Only quantize if target actually shrinks or changes dtype from F32/F16/Q8_0
    if (t->type == eff_type) return GGML_TYPE_COUNT;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 &&
        t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_Q8_0) {
        return GGML_TYPE_COUNT;
    }
    // Never "up-quantize" a smaller quant to a larger type unless explicitly converting to f16
    if (eff_type != GGML_TYPE_F16 && ggml_type_size(t->type) > 0 && ggml_blck_size(t->type) > 0) {
        const double cur_bpw = static_cast<double>(ggml_type_size(t->type)) / static_cast<double>(ggml_blck_size(t->type));
        const double dst_bpw = static_cast<double>(ggml_type_size(eff_type)) / static_cast<double>(ggml_blck_size(eff_type));
        if (dst_bpw >= cur_bpw - 1e-6) return GGML_TYPE_COUNT;
    }
    return eff_type;
}

} // namespace

GgufQuantizeResult quantize_gguf_file(
    const std::string &         in_path,
    const std::string &         out_path,
    const GgufQuantizeOptions & opts) {
    const auto t0 = std::chrono::steady_clock::now();
    GgufQuantizeResult res;

    ggml_type dst_type = GGML_TYPE_Q4_K;
    if (!parse_target_type(opts.target_type, dst_type)) {
        res.error = "Unsupported target quant type: " + opts.target_type + " (expected q8_0, q6_k, q5_0, q5_k, q4_k, q4_0, f16)";
        return res;
    }

    std::error_code ec;
    if (std::filesystem::exists(in_path, ec)) {
        res.input_bytes = std::filesystem::file_size(in_path, ec);
    }

    ggml_context * ctx_in = nullptr;
    gguf_init_params gparams{true, &ctx_in};
    gguf_context * gctx_in = gguf_init_from_file(in_path.c_str(), gparams);
    if (!gctx_in || !ctx_in) {
        res.error = "Failed to open input GGUF: " + in_path;
        if (gctx_in) gguf_free(gctx_in);
        if (ctx_in) ggml_free(ctx_in);
        return res;
    }

    std::ifstream fin(in_path, std::ios::binary);
    if (!fin) {
        res.error = "Failed to open input GGUF for binary read: " + in_path;
        gguf_free(gctx_in);
        ggml_free(ctx_in);
        return res;
    }

    const int64_t n_tensors   = gguf_get_n_tensors(gctx_in);
    const size_t  data_offset = gguf_get_data_offset(gctx_in);
    res.total_tensors         = static_cast<int>(n_tensors);

    gguf_context * gctx_out = gguf_init_empty();
    gguf_set_kv(gctx_out, gctx_in);

    // Allocate descriptor context for output tensors (no_alloc = true; data pointers supplied from owned buffers)
    const size_t out_ctx_sz = ggml_tensor_overhead() * static_cast<size_t>(n_tensors + 8);
    ggml_context * ctx_out  = ggml_init({out_ctx_sz, nullptr, true});

    std::vector<std::vector<uint8_t>> owned_buffers(static_cast<size_t>(n_tensors));
    std::vector<float>                f32_scratch;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * tname  = gguf_get_tensor_name(gctx_in, i);
        const size_t toff   = gguf_get_tensor_offset(gctx_in, i);
        ggml_tensor * t_in  = ggml_get_tensor(ctx_in, tname);
        if (!t_in) {
            res.error = std::string("Missing tensor in input GGUF context: ") + (tname ? tname : "<null>");
            gguf_free(gctx_out);
            ggml_free(ctx_out);
            gguf_free(gctx_in);
            ggml_free(ctx_in);
            return res;
        }

        const size_t nbytes_in = ggml_nbytes(t_in);
        std::vector<uint8_t> raw_in(nbytes_in);
        fin.seekg(static_cast<std::streamoff>(data_offset + toff), std::ios::beg);
        fin.read(reinterpret_cast<char *>(raw_in.data()), static_cast<std::streamsize>(nbytes_in));
        if (!fin) {
            res.error = std::string("Failed reading tensor bytes for ") + tname;
            gguf_free(gctx_out);
            ggml_free(ctx_out);
            gguf_free(gctx_in);
            ggml_free(ctx_in);
            return res;
        }

        const ggml_type resolved = resolve_tensor_quant_type(t_in, dst_type, opts);
        const bool do_quant      = (resolved != GGML_TYPE_COUNT);
        const ggml_type out_type = do_quant ? resolved : t_in->type;

        ggml_tensor * t_out = ggml_new_tensor(ctx_out, out_type, ggml_n_dims(t_in), t_in->ne);
        ggml_set_name(t_out, tname);

        if (!do_quant) {
            owned_buffers[static_cast<size_t>(i)] = std::move(raw_in);
            t_out->data = owned_buffers[static_cast<size_t>(i)].data();
        } else {
            const int64_t ne0   = t_in->ne[0];
            const int64_t nrows = ggml_nrows(t_in);
            const int64_t nelem = ne0 * nrows;
            f32_scratch.resize(static_cast<size_t>(nelem));

            if (t_in->type == GGML_TYPE_F32) {
                std::memcpy(f32_scratch.data(), raw_in.data(), static_cast<size_t>(nelem) * sizeof(float));
            } else {
                const auto * traits = ggml_get_type_traits(t_in->type);
                if (!traits || !traits->to_float) {
                    res.error = std::string("Cannot dequantize source tensor type for ") + tname;
                    gguf_free(gctx_out);
                    ggml_free(ctx_out);
                    gguf_free(gctx_in);
                    ggml_free(ctx_in);
                    return res;
                }
                traits->to_float(raw_in.data(), f32_scratch.data(), nelem);
            }

            const size_t nbytes_out = ggml_nbytes(t_out);
            auto & dst_buf = owned_buffers[static_cast<size_t>(i)];
            dst_buf.resize(nbytes_out);
            if (out_type == GGML_TYPE_F16) {
                ggml_fp32_to_fp16_row(f32_scratch.data(), reinterpret_cast<ggml_fp16_t *>(dst_buf.data()), nelem);
            } else {
                const size_t written = ggml_quantize_chunk(out_type, f32_scratch.data(), dst_buf.data(), 0, nrows, ne0, nullptr);
                if (written != nbytes_out) {
                    res.error = std::string("Quantized byte size mismatch for ") + tname;
                    gguf_free(gctx_out);
                    ggml_free(ctx_out);
                    gguf_free(gctx_in);
                    ggml_free(ctx_in);
                    return res;
                }
            }
            t_out->data = dst_buf.data();
            ++res.quant_tensors;
        }
        gguf_add_tensor(gctx_out, t_out);
    }

    const bool wrote = gguf_write_to_file(gctx_out, out_path.c_str(), false);
    gguf_free(gctx_out);
    ggml_free(ctx_out);
    gguf_free(gctx_in);
    ggml_free(ctx_in);

    if (!wrote) {
        res.error = "Failed to write output GGUF: " + out_path;
        return res;
    }

    if (std::filesystem::exists(out_path, ec)) {
        res.output_bytes = std::filesystem::file_size(out_path, ec);
    }
    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    res.ok = true;
    return res;
}

} // namespace llama_voice
