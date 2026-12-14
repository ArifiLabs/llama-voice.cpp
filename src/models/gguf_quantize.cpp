#include "llama_voice/gguf_quantize.hpp"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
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
    if (t == "iq4_nl") { out = GGML_TYPE_IQ4_NL; return true; }
    if (t == "iq4_xs") { out = GGML_TYPE_IQ4_XS; return true; }
    if (t == "q3_k") { out = GGML_TYPE_Q3_K; return true; }
    if (t == "f16")  { out = GGML_TYPE_F16;  return true; }
    return false;
}

struct ResolvedQuantTypes {
    ggml_type base    = GGML_TYPE_Q4_K;
    ggml_type cp      = GGML_TYPE_COUNT;
    ggml_type attn    = GGML_TYPE_COUNT;
    ggml_type ffn     = GGML_TYPE_COUNT;
    ggml_type cp_attn = GGML_TYPE_COUNT;
    ggml_type cp_ffn  = GGML_TYPE_COUNT;
    ggml_type head    = GGML_TYPE_COUNT;
    ggml_type te      = GGML_TYPE_COUNT;
};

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
    const ResolvedQuantTypes &  qt,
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
                         contains_ci(name, "dec.rvq") ||
                         contains_ci(name, "te.emb") ||
                         contains_ci(name, "te.proj") ||
                         contains_ci(name, "dd.emb") ||
                         contains_ci(name, "dd.in_proj") ||
                         contains_ci(name, "embedder.linear");
    if (is_embd && !opts.quantize_embeddings) return GGML_TYPE_COUNT;

    const bool is_head = contains_ci(name, "lm_head") ||
                         contains_ci(name, "codec_head") ||
                         contains_ci(name, "audio_heads") ||
                         contains_ci(name, "output.weight");
    if (is_head && !opts.quantize_lm_head) return GGML_TYPE_COUNT;

    // Role-aware mixed-precision resolution (backbone / depth-decoder / text-encoder / attn / ffn / head)
    const bool is_te_tensor = (name.rfind("te.", 0) == 0);
    const bool is_cp_tensor =
        (name.rfind("cp.", 0) == 0) ||
        (name.rfind("dd.", 0) == 0) ||
        (name.rfind("depth_decoder.", 0) == 0) ||
        contains_ci(name, ".cp.");
    const bool is_attn =
        contains_ci(name, "attn_") ||
        contains_ci(name, ".q.") || contains_ci(name, ".k.") ||
        contains_ci(name, ".v.") || contains_ci(name, ".o.") ||
        contains_ci(name, "q_proj") || contains_ci(name, "k_proj") ||
        contains_ci(name, "v_proj") || contains_ci(name, "o_proj") ||
        contains_ci(name, "qkv");
    const bool is_ffn =
        contains_ci(name, "ffn_") ||
        contains_ci(name, ".gate.") || contains_ci(name, ".up.") || contains_ci(name, ".down.") ||
        contains_ci(name, "gate_proj") || contains_ci(name, "up_proj") || contains_ci(name, "down_proj") ||
        contains_ci(name, "mlp.");

    ggml_type eff_type = qt.base;
    if (is_head && qt.head != GGML_TYPE_COUNT) {
        eff_type = qt.head;
    } else if (is_te_tensor) {
        if (qt.te != GGML_TYPE_COUNT) eff_type = qt.te;
    } else if (is_cp_tensor) {
        if (is_attn && qt.cp_attn != GGML_TYPE_COUNT) eff_type = qt.cp_attn;
        else if (is_ffn && qt.cp_ffn != GGML_TYPE_COUNT) eff_type = qt.cp_ffn;
        else if (qt.cp != GGML_TYPE_COUNT) eff_type = qt.cp;
    } else {
        if (is_attn && qt.attn != GGML_TYPE_COUNT) eff_type = qt.attn;
        else if (is_ffn && qt.ffn != GGML_TYPE_COUNT) eff_type = qt.ffn;
    }

    const int64_t blk = ggml_blck_size(eff_type);
    if (blk > 1 && (t->ne[0] % blk) != 0) {
        if ((t->ne[0] % 32) == 0) {
            if (eff_type == GGML_TYPE_Q4_K || eff_type == GGML_TYPE_IQ4_XS) eff_type = GGML_TYPE_Q4_0;
            else if (eff_type == GGML_TYPE_Q5_K) eff_type = GGML_TYPE_Q5_0;
            else if (eff_type == GGML_TYPE_Q6_K) eff_type = GGML_TYPE_Q5_0;
            else if (eff_type == GGML_TYPE_Q3_K) eff_type = GGML_TYPE_Q4_0;
            else return GGML_TYPE_COUNT;
        } else {
            return GGML_TYPE_COUNT;
        }
    }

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

bool apply_quantize_recipe(const std::string & recipe, GgufQuantizeOptions & opts, std::string * err) {
    size_t pos = 0;
    while (pos < recipe.size()) {
        size_t comma = recipe.find(',', pos);
        if (comma == std::string::npos) comma = recipe.size();
        std::string item = recipe.substr(pos, comma - pos);
        pos = comma + 1;
        auto trim_s = [](std::string s) {
            size_t b = 0, e = s.size();
            while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
            while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
            return s.substr(b, e - b);
        };
        item = trim_s(item);
        if (item.empty()) continue;
        const size_t eq = item.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= item.size()) {
            if (err) *err = "Invalid quantize recipe token (expected key=type): " + item;
            return false;
        }
        const std::string key = to_lower_str(trim_s(item.substr(0, eq)));
        const std::string val = to_lower_str(trim_s(item.substr(eq + 1)));
        ggml_type dummy = GGML_TYPE_COUNT;
        if (!parse_target_type(val, dummy)) {
            if (err) *err = "Unsupported quant type in recipe '" + item + "'";
            return false;
        }
        if (key == "base" || key == "default") opts.target_type = val;
        else if (key == "cp" || key == "dd") opts.cp_target_type = val;
        else if (key == "attn" || key == "bb_attn") opts.attn_target_type = val;
        else if (key == "ffn" || key == "bb_ffn") opts.ffn_target_type = val;
        else if (key == "cp_attn" || key == "dd_attn") opts.cp_attn_target_type = val;
        else if (key == "cp_ffn" || key == "dd_ffn") opts.cp_ffn_target_type = val;
        else if (key == "head" || key == "lm_head") opts.head_target_type = val;
        else if (key == "te") opts.te_target_type = val;
        else {
            if (err) *err = "Unknown quantize recipe key: " + key + " (expected base,cp,attn,ffn,cp_attn,cp_ffn,head,te)";
            return false;
        }
    }
    return true;
}

GgufQuantizeResult quantize_gguf_file(
    const std::string &         in_path,
    const std::string &         out_path,
    const GgufQuantizeOptions & opts) {
    const auto t0 = std::chrono::steady_clock::now();
    GgufQuantizeResult res;

    ResolvedQuantTypes qt;
    if (!parse_target_type(opts.target_type, qt.base)) {
        res.error = "Unsupported target quant type: " + opts.target_type + " (expected q8_0, q6_k, q5_0, q5_k, q4_k, q4_0, iq4_nl, iq4_xs, q3_k, f16)";
        return res;
    }
    auto parse_opt = [&](const std::string & s, const char * label, ggml_type & out) -> bool {
        if (s.empty()) return true;
        if (!parse_target_type(s, out)) {
            res.error = std::string("Unsupported ") + label + ": " + s;
            return false;
        }
        return true;
    };
    if (!parse_opt(opts.cp_target_type,      "cp_target_type",      qt.cp) ||
        !parse_opt(opts.attn_target_type,    "attn_target_type",    qt.attn) ||
        !parse_opt(opts.ffn_target_type,     "ffn_target_type",     qt.ffn) ||
        !parse_opt(opts.cp_attn_target_type, "cp_attn_target_type", qt.cp_attn) ||
        !parse_opt(opts.cp_ffn_target_type,  "cp_ffn_target_type",  qt.cp_ffn) ||
        !parse_opt(opts.head_target_type,    "head_target_type",    qt.head) ||
        !parse_opt(opts.te_target_type,      "te_target_type",      qt.te)) {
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

    struct QuantJob {
        int64_t              idx      = 0;
        const char *         tname    = nullptr;
        ggml_tensor *        t_in     = nullptr;
        ggml_type            out_type = GGML_TYPE_COUNT;
        bool                 do_quant = false;
        std::vector<uint8_t> raw_in;
    };
    std::vector<QuantJob>             jobs(static_cast<size_t>(n_tensors));
    std::vector<std::vector<uint8_t>> owned_buffers(static_cast<size_t>(n_tensors));

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * tname = gguf_get_tensor_name(gctx_in, i);
        const size_t toff  = gguf_get_tensor_offset(gctx_in, i);
        ggml_tensor * t_in = ggml_get_tensor(ctx_in, tname);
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

        const ggml_type resolved = resolve_tensor_quant_type(t_in, qt, opts);
        const bool do_quant      = (resolved != GGML_TYPE_COUNT);
        auto & job               = jobs[static_cast<size_t>(i)];
        job.idx                  = i;
        job.tname                = tname;
        job.t_in                 = t_in;
        job.do_quant             = do_quant;
        job.out_type             = do_quant ? resolved : t_in->type;
        if (!do_quant) {
            owned_buffers[static_cast<size_t>(i)] = std::move(raw_in);
        } else {
            job.raw_in = std::move(raw_in);
        }
    }

    int n_workers = opts.n_threads;
    if (n_workers <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        n_workers = std::clamp(static_cast<int>(hw > 0 ? hw : 4u), 1, 8);
    }
    n_workers = std::max(1, std::min<int>(n_workers, static_cast<int>(n_tensors)));

    std::atomic<int64_t> next_job{0};
    std::atomic<int>     quant_count{0};
    std::mutex           err_mu;
    std::string          first_err;

    auto worker = [&]() {
        std::vector<float> f32_scratch;
        while (true) {
            const int64_t i = next_job.fetch_add(1, std::memory_order_relaxed);
            if (i >= n_tensors) break;
            auto & job = jobs[static_cast<size_t>(i)];
            if (!job.do_quant) continue;
            {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err.empty()) break;
            }
            const int64_t ne0   = job.t_in->ne[0];
            const int64_t nrows = ggml_nrows(job.t_in);
            const int64_t nelem = ne0 * nrows;
            f32_scratch.resize(static_cast<size_t>(nelem));

            if (job.t_in->type == GGML_TYPE_F32) {
                std::memcpy(f32_scratch.data(), job.raw_in.data(), static_cast<size_t>(nelem) * sizeof(float));
            } else {
                const auto * traits = ggml_get_type_traits(job.t_in->type);
                if (!traits || !traits->to_float) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (first_err.empty()) first_err = std::string("Cannot dequantize source tensor type for ") + job.tname;
                    break;
                }
                traits->to_float(job.raw_in.data(), f32_scratch.data(), nelem);
            }
            job.raw_in.clear();
            job.raw_in.shrink_to_fit();

            const size_t nbytes_out = ggml_row_size(job.out_type, ne0) * static_cast<size_t>(nrows);
            auto & dst_buf          = owned_buffers[static_cast<size_t>(i)];
            dst_buf.resize(nbytes_out);
            if (job.out_type == GGML_TYPE_F16) {
                ggml_fp32_to_fp16_row(f32_scratch.data(), reinterpret_cast<ggml_fp16_t *>(dst_buf.data()), nelem);
            } else {
                const size_t written = ggml_quantize_chunk(job.out_type, f32_scratch.data(), dst_buf.data(), 0, nrows, ne0, nullptr);
                if (written != nbytes_out) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (first_err.empty()) first_err = std::string("Quantized byte size mismatch for ") + job.tname;
                    break;
                }
            }
            quant_count.fetch_add(1, std::memory_order_relaxed);
        }
    };

    if (n_workers == 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(n_workers));
        for (int w = 0; w < n_workers; ++w) pool.emplace_back(worker);
        for (auto & th : pool) th.join();
    }

    if (!first_err.empty()) {
        res.error = first_err;
        gguf_free(gctx_out);
        ggml_free(ctx_out);
        gguf_free(gctx_in);
        ggml_free(ctx_in);
        return res;
    }

    res.quant_tensors = quant_count.load(std::memory_order_relaxed);
    for (int64_t i = 0; i < n_tensors; ++i) {
        auto & job = jobs[static_cast<size_t>(i)];
        ggml_tensor * t_out = ggml_new_tensor(ctx_out, job.out_type, ggml_n_dims(job.t_in), job.t_in->ne);
        ggml_set_name(t_out, job.tname);
        t_out->data = owned_buffers[static_cast<size_t>(i)].data();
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
