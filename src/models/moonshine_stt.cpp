#include "llama_voice/moonshine_stt.hpp"
#include "llama_voice/vad.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#ifdef LLAMA_VOICE_USE_VULKAN
#include "ggml-vulkan.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace llama_voice {

namespace {

struct EncLayerWeights {
    ggml_tensor * norm_attn = nullptr;
    ggml_tensor * q         = nullptr;
    ggml_tensor * k         = nullptr;
    ggml_tensor * v         = nullptr;
    ggml_tensor * out       = nullptr;
    ggml_tensor * norm_ffn  = nullptr;
    ggml_tensor * fc1_w     = nullptr;
    ggml_tensor * fc1_b     = nullptr;
    ggml_tensor * fc2_w     = nullptr;
    ggml_tensor * fc2_b     = nullptr;
};

struct DecLayerWeights {
    ggml_tensor * norm_self  = nullptr;
    ggml_tensor * self_q     = nullptr;
    ggml_tensor * self_k     = nullptr;
    ggml_tensor * self_v     = nullptr;
    ggml_tensor * self_out   = nullptr;
    ggml_tensor * norm_cross = nullptr;
    ggml_tensor * cross_q    = nullptr;
    ggml_tensor * cross_k    = nullptr;
    ggml_tensor * cross_v    = nullptr;
    ggml_tensor * cross_out  = nullptr;
    ggml_tensor * norm_ffn   = nullptr;
    ggml_tensor * fc1_w      = nullptr;
    ggml_tensor * fc1_b      = nullptr;
    ggml_tensor * fc2_w      = nullptr;
    ggml_tensor * fc2_b      = nullptr;
};

ggml_tensor * req_t(ggml_context * ctx, const std::string & name, std::string * err) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (!t && err) *err = "Moonshine GGUF missing tensor: " + name;
    return t;
}

uint32_t kv_u32(gguf_context * gctx, const char * key, uint32_t def) {
    const int64_t id = gguf_find_key(gctx, key);
    if (id < 0) return def;
    const gguf_type t = gguf_get_kv_type(gctx, id);
    if (t == GGUF_TYPE_UINT32) return gguf_get_val_u32(gctx, id);
    if (t == GGUF_TYPE_INT32)  return static_cast<uint32_t>(gguf_get_val_i32(gctx, id));
    if (t == GGUF_TYPE_UINT64) return static_cast<uint32_t>(gguf_get_val_u64(gctx, id));
    if (t == GGUF_TYPE_INT64)  return static_cast<uint32_t>(gguf_get_val_i64(gctx, id));
    return def;
}

float kv_f32(gguf_context * gctx, const char * key, float def) {
    const int64_t id = gguf_find_key(gctx, key);
    if (id < 0) return def;
    return gguf_get_val_f32(gctx, id);
}

bool kv_bool(gguf_context * gctx, const char * key, bool def) {
    const int64_t id = gguf_find_key(gctx, key);
    if (id < 0) return def;
    return gguf_get_val_bool(gctx, id);
}

// Build F16 sliding window attention mask [T, GGML_PAD(T, 64)] for MoonshineStreamingEncoder.
// Allowed if: (0 <= q - k < left_w) || (q - k < 0 && k - q < right_w).
std::vector<ggml_fp16_t> build_sliding_window_mask(int T, int left_w, int right_w) {
    const int64_t T_pad = GGML_PAD(T, 64);
    std::vector<float> row_f32(static_cast<size_t>(T));
    std::vector<ggml_fp16_t> out(static_cast<size_t>(T) * static_cast<size_t>(T_pad));
    const float neg_inf = -std::numeric_limits<float>::infinity();

    for (int64_t q = 0; q < T_pad; ++q) {
        const int qi = (q < T) ? static_cast<int>(q) : (T - 1);
        for (int k = 0; k < T; ++k) {
            const int dist = qi - k;
            const bool allow = (dist >= 0 && dist < left_w) || (dist < 0 && -dist < right_w);
            row_f32[static_cast<size_t>(k)] = allow ? 0.0f : neg_inf;
        }
        ggml_fp32_to_fp16_row(row_f32.data(), out.data() + static_cast<size_t>(q) * T, T);
    }
    return out;
}

} // namespace

struct MoonshineSttModel::Impl {
    MoonshineConfig cfg;
    std::string     backend_name_str;
    std::vector<std::string> vocab;
    float           comp_k = 0.55f;

    ggml_backend_t        backend      = nullptr;
    bool                  owns_backend = true;
    ggml_context *        ctx_weights  = nullptr;
    ggml_backend_buffer_t buf_weights  = nullptr;
    ggml_gallocr_t        allocr       = nullptr;

    // Embedder weights
    ggml_tensor * emb_linear  = nullptr; // [80, 768]
    ggml_tensor * emb_conv1_w = nullptr; // [5, 768, 1536]
    ggml_tensor * emb_conv1_b = nullptr; // [1536]
    ggml_tensor * emb_conv2_w = nullptr; // [5, 1536, 768]
    ggml_tensor * emb_conv2_b = nullptr; // [768]

    std::vector<EncLayerWeights> enc_layers;
    ggml_tensor * enc_final_norm = nullptr;

    ggml_tensor * adapter_pos_emb = nullptr; // [768, 4096]
    ggml_tensor * adapter_proj    = nullptr; // [768, 640]

    ggml_tensor * dec_token_embd = nullptr; // [640, 32768]
    ggml_tensor * dec_final_norm = nullptr; // [640]
    ggml_tensor * dec_lm_head    = nullptr; // [640, 32768]
    std::vector<DecLayerWeights> dec_layers;

    // Persistent cross-attention & self-attention KV caches
    ggml_context *             ctx_cross = nullptr;
    ggml_backend_buffer_t      buf_cross = nullptr;
    std::vector<ggml_tensor *> k_cross; // [64, T2, 10] F16
    std::vector<ggml_tensor *> v_cross; // [64, T2, 10] F16
    int                        cross_T2 = 0;

    ggml_context *             ctx_self = nullptr;
    ggml_backend_buffer_t      buf_self = nullptr;
    std::vector<ggml_tensor *> k_self; // [64, max_dec, 10] F16
    std::vector<ggml_tensor *> v_self; // [64, max_dec, 10] F16
    int                        self_cap = 0;

    ~Impl() { reset(); }

    void free_caches() {
        if (buf_cross) { ggml_backend_buffer_free(buf_cross); buf_cross = nullptr; }
        if (ctx_cross) { ggml_free(ctx_cross); ctx_cross = nullptr; }
        k_cross.clear(); v_cross.clear(); cross_T2 = 0;

        if (buf_self) { ggml_backend_buffer_free(buf_self); buf_self = nullptr; }
        if (ctx_self) { ggml_free(ctx_self); ctx_self = nullptr; }
        k_self.clear(); v_self.clear(); self_cap = 0;
    }

    void alloc_cross_cache(int T2) {
        if (cross_T2 == T2 && buf_cross) return;
        if (buf_cross) { ggml_backend_buffer_free(buf_cross); buf_cross = nullptr; }
        if (ctx_cross) { ggml_free(ctx_cross); ctx_cross = nullptr; }
        const size_t sz = ggml_tensor_overhead() * (cfg.dec_n_layers * 2 + 4);
        ctx_cross = ggml_init({sz, nullptr, true});
        k_cross.resize(cfg.dec_n_layers);
        v_cross.resize(cfg.dec_n_layers);
        for (uint32_t l = 0; l < cfg.dec_n_layers; ++l) {
            k_cross[l] = ggml_new_tensor_3d(ctx_cross, GGML_TYPE_F16, cfg.dec_head_dim, T2, cfg.dec_n_heads);
            v_cross[l] = ggml_new_tensor_3d(ctx_cross, GGML_TYPE_F16, cfg.dec_head_dim, T2, cfg.dec_n_heads);
        }
        buf_cross = ggml_backend_alloc_ctx_tensors(ctx_cross, backend);
        if (!buf_cross) throw std::runtime_error("MoonshineSttModel: alloc cross KV failed");
        cross_T2 = T2;
    }

    void alloc_self_cache(int max_dec) {
        if (self_cap >= max_dec && buf_self) return;
        if (buf_self) { ggml_backend_buffer_free(buf_self); buf_self = nullptr; }
        if (ctx_self) { ggml_free(ctx_self); ctx_self = nullptr; }
        const int cap = std::max(512, static_cast<int>(GGML_PAD(max_dec, 128)));
        const size_t sz = ggml_tensor_overhead() * (cfg.dec_n_layers * 2 + 4);
        ctx_self = ggml_init({sz, nullptr, true});
        k_self.resize(cfg.dec_n_layers);
        v_self.resize(cfg.dec_n_layers);
        for (uint32_t l = 0; l < cfg.dec_n_layers; ++l) {
            k_self[l] = ggml_new_tensor_3d(ctx_self, GGML_TYPE_F16, cfg.dec_head_dim, cap, cfg.dec_n_heads);
            v_self[l] = ggml_new_tensor_3d(ctx_self, GGML_TYPE_F16, cfg.dec_head_dim, cap, cfg.dec_n_heads);
        }
        buf_self = ggml_backend_alloc_ctx_tensors(ctx_self, backend);
        if (!buf_self) throw std::runtime_error("MoonshineSttModel: alloc self KV failed");
        self_cap = cap;
    }

    void reset() {
        free_caches();
        if (allocr) { ggml_gallocr_free(allocr); allocr = nullptr; }
        if (buf_weights) { ggml_backend_buffer_free(buf_weights); buf_weights = nullptr; }
        if (ctx_weights) { ggml_free(ctx_weights); ctx_weights = nullptr; }
        if (backend) {
            if (owns_backend) ggml_backend_free(backend);
            backend = nullptr;
            owns_backend = true;
        }
        enc_layers.clear();
        dec_layers.clear();
        vocab.clear();
    }

    int encode_audio(std::span<const float> audio_16k) {
        const int flen = static_cast<int>(cfg.frame_len);
        const int T0   = static_cast<int>(audio_16k.size()) / flen;
        if (T0 < 4) return 0;

        // 1. Frame CMVN + Asinh compression on CPU (exact FP32, <0.05 ms)
        std::vector<float> feat(static_cast<size_t>(T0) * flen);
        for (int t = 0; t < T0; ++t) {
            const float * src = audio_16k.data() + static_cast<size_t>(t) * flen;
            double mean = 0.0;
            for (int j = 0; j < flen; ++j) mean += src[j];
            mean /= flen;
            double var = 0.0;
            for (int j = 0; j < flen; ++j) {
                const double c = src[j] - mean;
                var += c * c;
            }
            const double inv_rms = 1.0 / std::sqrt(var / flen + static_cast<double>(cfg.cmvn_eps));
            float * dst = feat.data() + static_cast<size_t>(t) * flen;
            for (int j = 0; j < flen; ++j) {
                const double norm = (src[j] - mean) * inv_rms;
                dst[j] = static_cast<float>(std::asinh(static_cast<double>(comp_k) * norm));
            }
        }

        const int T1 = (T0 - 1) / 2 + 1;
        const int T2 = (T1 - 1) / 2 + 1;
        alloc_cross_cache(T2);

        const size_t max_nodes = 4096;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        ggml_tensor * t_feat    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, flen, T0);
        ggml_tensor * t_pad4_1  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, cfg.enc_d_model);
        ggml_tensor * t_pad4_2  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, cfg.enc_d_model * 2);
        ggml_tensor * t_enc_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T2);
        ggml_set_input(t_feat);
        ggml_set_input(t_pad4_1);
        ggml_set_input(t_pad4_2);
        ggml_set_input(t_enc_pos);

        // Unique sliding-window masks across encoder layers
        const int64_t T2_pad = GGML_PAD(T2, 64);
        ggml_tensor * t_mask_16_4 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, T2, T2_pad, 1, 1);
        ggml_tensor * t_mask_16_0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, T2, T2_pad, 1, 1);
        ggml_set_input(t_mask_16_4);
        ggml_set_input(t_mask_16_0);

        // Embedder: linear -> silu -> causal conv1(s=2) -> silu -> causal conv2(s=2)
        ggml_tensor * h = ggml_silu(ctx, ggml_mul_mat(ctx, emb_linear, t_feat)); // [768, T0]
        ggml_tensor * h_t1 = ggml_cont(ctx, ggml_transpose(ctx, h));             // [T0, 768]
        ggml_tensor * h_p1 = ggml_concat(ctx, t_pad4_1, h_t1, 0);                // [T0+4, 768]
        ggml_tensor * im1  = ggml_im2col(ctx, emb_conv1_w, ggml_reshape_3d(ctx, h_p1, T0 + 4, cfg.enc_d_model, 1),
                                         2, 0, 0, 0, 1, 0, false, GGML_TYPE_F16); // [5*768, T1, 1]
        h = ggml_mul_mat(ctx,
                         ggml_reshape_2d(ctx, emb_conv1_w, 5 * cfg.enc_d_model, cfg.enc_d_model * 2),
                         ggml_reshape_2d(ctx, im1, 5 * cfg.enc_d_model, T1)); // [1536, T1]
        h = ggml_silu(ctx, ggml_add(ctx, h, ggml_reshape_2d(ctx, emb_conv1_b, cfg.enc_d_model * 2, 1)));

        ggml_tensor * h_t2 = ggml_cont(ctx, ggml_transpose(ctx, h)); // [T1, 1536]
        ggml_tensor * h_p2 = ggml_concat(ctx, t_pad4_2, h_t2, 0);    // [T1+4, 1536]
        ggml_tensor * im2  = ggml_im2col(ctx, emb_conv2_w, ggml_reshape_3d(ctx, h_p2, T1 + 4, cfg.enc_d_model * 2, 1),
                                         2, 0, 0, 0, 1, 0, false, GGML_TYPE_F16); // [5*1536, T2, 1]
        h = ggml_mul_mat(ctx,
                         ggml_reshape_2d(ctx, emb_conv2_w, 5 * cfg.enc_d_model * 2, cfg.enc_d_model),
                         ggml_reshape_2d(ctx, im2, 5 * cfg.enc_d_model * 2, T2)); // [768, T2]
        h = ggml_add(ctx, h, ggml_reshape_2d(ctx, emb_conv2_b, cfg.enc_d_model, 1));

        // 14 Encoder transformer layers with sliding-window attention
        const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.enc_head_dim));
        for (uint32_t l = 0; l < cfg.enc_n_layers; ++l) {
            const auto & lw = enc_layers[l];
            ggml_tensor * xn = ggml_mul(ctx, ggml_norm(ctx, h, 1e-5f), lw.norm_attn);

            ggml_tensor * q = ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.q, xn), cfg.enc_head_dim, cfg.enc_n_heads, T2), 0, 2, 1, 3);
            ggml_tensor * k = ggml_cpy(ctx,
                ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.k, xn), cfg.enc_head_dim, cfg.enc_n_heads, T2), 0, 2, 1, 3),
                ggml_new_tensor_3d(ctx, GGML_TYPE_F16, cfg.enc_head_dim, T2, cfg.enc_n_heads));
            ggml_tensor * v = ggml_cpy(ctx,
                ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.v, xn), cfg.enc_head_dim, cfg.enc_n_heads, T2), 0, 2, 1, 3),
                ggml_new_tensor_3d(ctx, GGML_TYPE_F16, cfg.enc_head_dim, T2, cfg.enc_n_heads));

            ggml_tensor * mask = (l < cfg.sliding_windows.size() && cfg.sliding_windows[l].second > 0)
                                     ? t_mask_16_4
                                     : t_mask_16_0;
            ggml_tensor * ao = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
            ao = ggml_reshape_2d(ctx, ao, cfg.enc_head_dim * cfg.enc_n_heads, T2);
            h  = ggml_add(ctx, h, ggml_mul_mat(ctx, lw.out, ao));

            ggml_tensor * fn = ggml_mul(ctx, ggml_norm(ctx, h, 1e-5f), lw.norm_ffn);
            ggml_tensor * ff = ggml_add(ctx, ggml_mul_mat(ctx, lw.fc1_w, fn), ggml_reshape_2d(ctx, lw.fc1_b, cfg.enc_ffn_dim, 1));
            ff = ggml_gelu_erf(ctx, ff);
            ff = ggml_add(ctx, ggml_mul_mat(ctx, lw.fc2_w, ff), ggml_reshape_2d(ctx, lw.fc2_b, cfg.enc_d_model, 1));
            h  = ggml_add(ctx, h, ff);
        }

        // Final norm + Adapter (pos_emb + proj)
        h = ggml_mul(ctx, ggml_norm(ctx, h, 1e-5f), enc_final_norm);
        ggml_tensor * pos_e = ggml_get_rows(ctx, adapter_pos_emb, t_enc_pos); // [768, T2]
        h = ggml_mul_mat(ctx, adapter_proj, ggml_add(ctx, h, pos_e));         // [640, T2]

        // Precompute cross-attention K & V for all 14 decoder layers
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        for (uint32_t l = 0; l < cfg.dec_n_layers; ++l) {
            const auto & dlw = dec_layers[l];
            ggml_tensor * kc = ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, dlw.cross_k, h), cfg.dec_head_dim, cfg.dec_n_heads, T2), 0, 2, 1, 3);
            ggml_tensor * vc = ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, dlw.cross_v, h), cfg.dec_head_dim, cfg.dec_n_heads, T2), 0, 2, 1, 3);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, kc, k_cross[l]));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, vc, v_cross[l]));
        }

        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: encoder gallocr failed");
        }

        std::vector<float> z1(4 * cfg.enc_d_model, 0.0f);
        std::vector<float> z2(4 * cfg.enc_d_model * 2, 0.0f);
        std::vector<int32_t> enc_pos(T2);
        std::iota(enc_pos.begin(), enc_pos.end(), 0);
        auto m16_4 = build_sliding_window_mask(T2, 16, 4);
        auto m16_0 = build_sliding_window_mask(T2, 16, 0);

        ggml_backend_tensor_set(t_feat, feat.data(), 0, feat.size() * sizeof(float));
        ggml_backend_tensor_set(t_pad4_1, z1.data(), 0, z1.size() * sizeof(float));
        ggml_backend_tensor_set(t_pad4_2, z2.data(), 0, z2.size() * sizeof(float));
        ggml_backend_tensor_set(t_enc_pos, enc_pos.data(), 0, enc_pos.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_mask_16_4, m16_4.data(), 0, m16_4.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_mask_16_0, m16_0.data(), 0, m16_0.size() * sizeof(ggml_fp16_t));

        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        ggml_free(ctx);
        if (st != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("MoonshineSttModel: encoder graph_compute failed");
        }
        return T2;
    }

    int32_t decode_step(int32_t token_id, int pos, std::vector<float> & logits_buf) {
        const int kv_len     = pos + 1;
        const int rotary_dim = static_cast<int>(cfg.dec_head_dim * cfg.partial_rotary_factor);
        const float scale    = 1.0f / std::sqrt(static_cast<float>(cfg.dec_head_dim));

        const size_t max_nodes = 2048;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        ggml_tensor * t_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor * t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_input(t_tok);
        ggml_set_input(t_pos);

        ggml_tensor * h = ggml_get_rows(ctx, dec_token_embd, t_tok); // [640, 1]
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);

        for (uint32_t l = 0; l < cfg.dec_n_layers; ++l) {
            const auto & lw = dec_layers[l];

            // 1. Causal Self-Attention with partial Normal RoPE (32/64 dims)
            ggml_tensor * sn = ggml_mul(ctx, ggml_norm(ctx, h, 1e-5f), lw.norm_self);
            ggml_tensor * q  = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.self_q, sn), cfg.dec_head_dim, cfg.dec_n_heads, 1);
            ggml_tensor * k  = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.self_k, sn), cfg.dec_head_dim, cfg.dec_n_heads, 1);
            ggml_tensor * v  = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.self_v, sn), cfg.dec_head_dim, cfg.dec_n_heads, 1);

            q = ggml_rope_ext(ctx, q, t_pos, nullptr, rotary_dim, GGML_ROPE_TYPE_NORMAL, 0, cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, k, t_pos, nullptr, rotary_dim, GGML_ROPE_TYPE_NORMAL, 0, cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            const size_t off_k = static_cast<size_t>(pos) * k_self[l]->nb[1];
            const size_t off_v = static_cast<size_t>(pos) * v_self[l]->nb[1];
            ggml_tensor * k_dst = ggml_view_3d(ctx, k_self[l], cfg.dec_head_dim, 1, cfg.dec_n_heads, k_self[l]->nb[1], k_self[l]->nb[2], off_k);
            ggml_tensor * v_dst = ggml_view_3d(ctx, v_self[l], cfg.dec_head_dim, 1, cfg.dec_n_heads, v_self[l]->nb[1], v_self[l]->nb[2], off_v);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), k_dst));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), v_dst));

            ggml_tensor * k_all = ggml_view_3d(ctx, k_self[l], cfg.dec_head_dim, kv_len, cfg.dec_n_heads, k_self[l]->nb[1], k_self[l]->nb[2], 0);
            ggml_tensor * v_all = ggml_view_3d(ctx, v_self[l], cfg.dec_head_dim, kv_len, cfg.dec_n_heads, v_self[l]->nb[1], v_self[l]->nb[2], 0);
            ggml_tensor * sa    = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), k_all, v_all, nullptr, scale, 0.0f, 0.0f);
            ggml_build_forward_expand(gf, sa);
            h = ggml_add(ctx, h, ggml_mul_mat(ctx, lw.self_out, ggml_reshape_2d(ctx, sa, cfg.dec_d_model, 1)));

            // 2. Cross-Attention to cached encoder K/V
            ggml_tensor * cn = ggml_mul(ctx, ggml_norm(ctx, h, 1e-5f), lw.norm_cross);
            ggml_tensor * cq = ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.cross_q, cn), cfg.dec_head_dim, cfg.dec_n_heads, 1), 0, 2, 1, 3);
            ggml_tensor * ca = ggml_flash_attn_ext(ctx, cq, k_cross[l], v_cross[l], nullptr, scale, 0.0f, 0.0f);
            h = ggml_add(ctx, h, ggml_mul_mat(ctx, lw.cross_out, ggml_reshape_2d(ctx, ca, cfg.dec_d_model, 1)));

            // 3. SwiGLU FFN (fc1 splits [value, gate] -> silu(gate) * value == ggml_swiglu_swapped)
            ggml_tensor * fn = ggml_mul(ctx, ggml_norm(ctx, h, 1e-5f), lw.norm_ffn);
            ggml_tensor * u  = ggml_add(ctx, ggml_mul_mat(ctx, lw.fc1_w, fn), ggml_reshape_2d(ctx, lw.fc1_b, cfg.dec_ffn_dim * 2, 1));
            ggml_tensor * a  = ggml_swiglu_swapped(ctx, u);
            ggml_tensor * ff = ggml_add(ctx, ggml_mul_mat(ctx, lw.fc2_w, a), ggml_reshape_2d(ctx, lw.fc2_b, cfg.dec_d_model, 1));
            h = ggml_add(ctx, h, ff);
        }

        h = ggml_mul(ctx, ggml_norm(ctx, h, 1e-5f), dec_final_norm);
        ggml_tensor * logits = ggml_mul_mat(ctx, dec_lm_head, h); // [32768, 1]
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);

        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: decoder gallocr failed");
        }

        ggml_backend_tensor_set(t_tok, &token_id, 0, sizeof(int32_t));
        ggml_backend_tensor_set(t_pos, &pos, 0, sizeof(int32_t));

        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: decoder graph_compute failed");
        }

        logits_buf.resize(cfg.vocab_size);
        ggml_backend_tensor_get(logits, logits_buf.data(), 0, logits_buf.size() * sizeof(float));
        ggml_free(ctx);

        int32_t best_id = 0;
        float   best_v  = logits_buf[0];
        for (uint32_t i = 1; i < cfg.vocab_size; ++i) {
            if (logits_buf[i] > best_v) {
                best_v  = logits_buf[i];
                best_id = static_cast<int32_t>(i);
            }
        }
        return best_id;
    }
};

MoonshineSttModel::MoonshineSttModel() : impl_(std::make_unique<Impl>()) {}
MoonshineSttModel::~MoonshineSttModel() = default;
MoonshineSttModel::MoonshineSttModel(MoonshineSttModel &&) noexcept = default;
MoonshineSttModel & MoonshineSttModel::operator=(MoonshineSttModel &&) noexcept = default;

bool MoonshineSttModel::is_loaded() const noexcept {
    return impl_ && impl_->backend != nullptr && impl_->buf_weights != nullptr;
}

void MoonshineSttModel::unload() {
    if (impl_) impl_->reset();
}

const MoonshineConfig & MoonshineSttModel::config() const noexcept { return impl_->cfg; }
const std::string & MoonshineSttModel::backend_name() const noexcept { return impl_->backend_name_str; }

bool MoonshineSttModel::load(const std::string & gguf_path, MoonshineLoadOptions opts, std::string * err) {
    impl_->reset();

    if (opts.shared_backend) {
        impl_->backend      = static_cast<ggml_backend_t>(opts.shared_backend);
        impl_->owns_backend = false;
    } else {
        impl_->owns_backend = true;
#ifdef LLAMA_VOICE_USE_VULKAN
        if (opts.use_vulkan && ggml_backend_vk_get_device_count() > opts.gpu_device) {
            impl_->backend = ggml_backend_vk_init(static_cast<size_t>(opts.gpu_device));
        }
#endif
        if (!impl_->backend) {
            impl_->backend = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(impl_->backend, opts.cpu_threads);
        }
    }
    if (!impl_->backend) {
        if (err) *err = "Failed to initialize backend for MoonshineSttModel";
        return false;
    }
    impl_->backend_name_str = ggml_backend_name(impl_->backend);

    ggml_context * ctx_meta = nullptr;
    gguf_init_params gparams{true, &ctx_meta};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gparams);
    if (!gctx || !ctx_meta) {
        if (err) *err = "Failed to open Moonshine GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        impl_->reset();
        return false;
    }
    impl_->ctx_weights = ctx_meta;

    auto & c = impl_->cfg;
    c.sample_rate           = kv_u32(gctx, "stt.frontend.sample_rate", 16000);
    c.frame_len             = kv_u32(gctx, "stt.moonshine_streaming.encoder.frame_len", 80);
    c.cmvn_eps              = kv_f32(gctx, "stt.moonshine_streaming.cmvn_eps", 1e-6f);
    c.enc_ln_unit_offset    = kv_bool(gctx, "stt.moonshine_streaming.encoder_layernorm_unit_offset", true);
    c.enc_n_layers          = kv_u32(gctx, "stt.moonshine_streaming.encoder.n_layers", 14);
    c.enc_d_model           = kv_u32(gctx, "stt.moonshine_streaming.encoder.d_model", 768);
    c.enc_n_heads           = kv_u32(gctx, "stt.moonshine_streaming.encoder.n_heads", 10);
    c.enc_head_dim          = kv_u32(gctx, "stt.moonshine_streaming.encoder.head_dim", 64);
    c.enc_ffn_dim           = kv_u32(gctx, "stt.moonshine_streaming.encoder.ffn_dim", 3072);
    c.dec_n_layers          = kv_u32(gctx, "stt.moonshine_streaming.decoder.n_layers", 14);
    c.dec_d_model           = kv_u32(gctx, "stt.moonshine_streaming.decoder.d_model", 640);
    c.dec_n_heads           = kv_u32(gctx, "stt.moonshine_streaming.decoder.n_heads", 10);
    c.dec_head_dim          = kv_u32(gctx, "stt.moonshine_streaming.decoder.head_dim", 64);
    c.dec_ffn_dim           = kv_u32(gctx, "stt.moonshine_streaming.decoder.ffn_dim", 2560);
    c.vocab_size            = kv_u32(gctx, "stt.moonshine_streaming.decoder.vocab_size", 32768);
    c.partial_rotary_factor = kv_f32(gctx, "stt.moonshine_streaming.partial_rotary_factor", 0.5f);
    c.rope_theta            = kv_f32(gctx, "stt.moonshine_streaming.rope_theta", 10000.0f);
    c.bos_id                = static_cast<int32_t>(kv_u32(gctx, "stt.moonshine_streaming.bos_token_id", 1));
    c.eos_id                = static_cast<int32_t>(kv_u32(gctx, "stt.moonshine_streaming.eos_token_id", 2));
    c.pad_id                = static_cast<int32_t>(kv_u32(gctx, "stt.moonshine_streaming.pad_token_id", 0));

    // Sliding windows array: flat pairs [left0, right0, left1, right1, ...]
    c.sliding_windows.clear();
    const int64_t sw_id = gguf_find_key(gctx, "stt.moonshine_streaming.encoder.sliding_windows");
    if (sw_id >= 0) {
        const size_t n     = gguf_get_arr_n(gctx, sw_id);
        const gguf_type at = gguf_get_arr_type(gctx, sw_id);
        const void * ptr   = gguf_get_arr_data(gctx, sw_id);
        auto get_i = [&](size_t idx) -> int {
            if (at == GGUF_TYPE_INT32)  return static_cast<const int32_t *>(ptr)[idx];
            if (at == GGUF_TYPE_UINT32) return static_cast<int>(static_cast<const uint32_t *>(ptr)[idx]);
            if (at == GGUF_TYPE_INT64)  return static_cast<int>(static_cast<const int64_t *>(ptr)[idx]);
            return 16;
        };
        for (size_t i = 0; i + 1 < n; i += 2) {
            c.sliding_windows.push_back({get_i(i), get_i(i + 1)});
        }
    }

    // Load SentencePiece / BPE vocab tokens
    const int64_t tok_id = gguf_find_key(gctx, "tokenizer.ggml.tokens");
    if (tok_id >= 0) {
        const size_t nt = gguf_get_arr_n(gctx, tok_id);
        impl_->vocab.resize(nt);
        for (size_t i = 0; i < nt; ++i) {
            const char * s = gguf_get_arr_str(gctx, tok_id, i);
            impl_->vocab[i] = s ? s : "";
        }
    }

    // Allocate weights on backend and stream from GGUF
    impl_->buf_weights = ggml_backend_alloc_ctx_tensors(ctx_meta, impl_->backend);
    if (!impl_->buf_weights) {
        if (err) *err = "Failed to allocate Moonshine weights on " + impl_->backend_name_str;
        gguf_free(gctx);
        impl_->reset();
        return false;
    }
    ggml_backend_buffer_set_usage(impl_->buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        if (err) *err = "Failed to open Moonshine GGUF for read: " + gguf_path;
        gguf_free(gctx);
        impl_->reset();
        return false;
    }

    // Note: Moonshine GGUFs converted by transcribe.cpp already pre-fold +1.0 into enc.*.norm_*.weight.
    // Allow explicit override via GGML_ARIFI_MOONSHINE_UNIT_OFFSET=1 for raw HF-style GGUFs.
    const char * uo_env = std::getenv("GGML_ARIFI_MOONSHINE_UNIT_OFFSET");
    const bool add_unit_offset = (uo_env && std::strcmp(uo_env, "1") == 0);

    const size_t data_offset = gguf_get_data_offset(gctx);
    const int64_t n_tensors  = gguf_get_n_tensors(gctx);
    std::vector<uint8_t> staging;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t   = ggml_get_tensor(ctx_meta, name);
        if (!t) continue;
        const size_t nbytes = ggml_nbytes(t);
        const size_t offset = data_offset + gguf_get_tensor_offset(gctx, i);
        staging.resize(nbytes);
        fin.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(nbytes))) {
            if (err) *err = std::string("Short read on Moonshine tensor: ") + name;
            gguf_free(gctx);
            impl_->reset();
            return false;
        }
        const std::string sname(name);
        if (sname == "enc.embedder.comp.log_k" && nbytes >= sizeof(float)) {
            float lk = 0.0f;
            std::memcpy(&lk, staging.data(), sizeof(float));
            impl_->comp_k = std::exp(lk);
        }
        // Apply unit_offset (+1.0) once at load time to encoder LayerNorm weights if enabled
        if (add_unit_offset && t->type == GGML_TYPE_F32 &&
            (sname == "enc.final_norm.weight" ||
             (sname.rfind("enc.blocks.", 0) == 0 && sname.find(".norm_") != std::string::npos))) {
            float * fp = reinterpret_cast<float *>(staging.data());
            const size_t nf = nbytes / sizeof(float);
            for (size_t k = 0; k < nf; ++k) fp[k] += 1.0f;
        }
        ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
    }
    gguf_free(gctx);

    // Bind tensor pointers
    impl_->emb_linear      = req_t(ctx_meta, "enc.embedder.linear.weight", err);
    impl_->emb_conv1_w     = req_t(ctx_meta, "enc.embedder.conv1.weight", err);
    impl_->emb_conv1_b     = req_t(ctx_meta, "enc.embedder.conv1.bias", err);
    impl_->emb_conv2_w     = req_t(ctx_meta, "enc.embedder.conv2.weight", err);
    impl_->emb_conv2_b     = req_t(ctx_meta, "enc.embedder.conv2.bias", err);
    impl_->enc_final_norm  = req_t(ctx_meta, "enc.final_norm.weight", err);
    impl_->adapter_pos_emb = req_t(ctx_meta, "adapter.pos_emb.weight", err);
    impl_->adapter_proj    = req_t(ctx_meta, "adapter.proj.weight", err);
    impl_->dec_token_embd  = req_t(ctx_meta, "dec.token_embd.weight", err);
    impl_->dec_final_norm  = req_t(ctx_meta, "dec.final_norm.weight", err);
    impl_->dec_lm_head     = req_t(ctx_meta, "dec.lm_head.weight", err);
    if (!impl_->emb_linear || !impl_->emb_conv1_w || !impl_->emb_conv1_b ||
        !impl_->emb_conv2_w || !impl_->emb_conv2_b || !impl_->enc_final_norm ||
        !impl_->adapter_pos_emb || !impl_->adapter_proj ||
        !impl_->dec_token_embd || !impl_->dec_final_norm || !impl_->dec_lm_head) {
        impl_->reset();
        return false;
    }

    impl_->enc_layers.resize(c.enc_n_layers);
    for (uint32_t l = 0; l < c.enc_n_layers; ++l) {
        const std::string p = "enc.blocks." + std::to_string(l);
        auto & lw = impl_->enc_layers[l];
        lw.norm_attn = req_t(ctx_meta, p + ".norm_attn.weight", err);
        lw.q         = req_t(ctx_meta, p + ".attn.q.weight", err);
        lw.k         = req_t(ctx_meta, p + ".attn.k.weight", err);
        lw.v         = req_t(ctx_meta, p + ".attn.v.weight", err);
        lw.out       = req_t(ctx_meta, p + ".attn.out.weight", err);
        lw.norm_ffn  = req_t(ctx_meta, p + ".norm_ffn.weight", err);
        lw.fc1_w     = req_t(ctx_meta, p + ".ffn.fc1.weight", err);
        lw.fc1_b     = req_t(ctx_meta, p + ".ffn.fc1.bias", err);
        lw.fc2_w     = req_t(ctx_meta, p + ".ffn.fc2.weight", err);
        lw.fc2_b     = req_t(ctx_meta, p + ".ffn.fc2.bias", err);
        if (!lw.norm_attn || !lw.q || !lw.k || !lw.v || !lw.out ||
            !lw.norm_ffn || !lw.fc1_w || !lw.fc1_b || !lw.fc2_w || !lw.fc2_b) {
            impl_->reset();
            return false;
        }
    }

    impl_->dec_layers.resize(c.dec_n_layers);
    for (uint32_t l = 0; l < c.dec_n_layers; ++l) {
        const std::string p = "dec.blocks." + std::to_string(l);
        auto & lw = impl_->dec_layers[l];
        lw.norm_self  = req_t(ctx_meta, p + ".norm_self.weight", err);
        lw.self_q     = req_t(ctx_meta, p + ".self_attn.q.weight", err);
        lw.self_k     = req_t(ctx_meta, p + ".self_attn.k.weight", err);
        lw.self_v     = req_t(ctx_meta, p + ".self_attn.v.weight", err);
        lw.self_out   = req_t(ctx_meta, p + ".self_attn.out.weight", err);
        lw.norm_cross = req_t(ctx_meta, p + ".norm_cross.weight", err);
        lw.cross_q    = req_t(ctx_meta, p + ".cross_attn.q.weight", err);
        lw.cross_k    = req_t(ctx_meta, p + ".cross_attn.k.weight", err);
        lw.cross_v    = req_t(ctx_meta, p + ".cross_attn.v.weight", err);
        lw.cross_out  = req_t(ctx_meta, p + ".cross_attn.out.weight", err);
        lw.norm_ffn   = req_t(ctx_meta, p + ".norm_ffn.weight", err);
        lw.fc1_w      = req_t(ctx_meta, p + ".ffn.fc1.weight", err);
        lw.fc1_b      = req_t(ctx_meta, p + ".ffn.fc1.bias", err);
        lw.fc2_w      = req_t(ctx_meta, p + ".ffn.fc2.weight", err);
        lw.fc2_b      = req_t(ctx_meta, p + ".ffn.fc2.bias", err);
        if (!lw.norm_self || !lw.self_q || !lw.self_k || !lw.self_v || !lw.self_out ||
            !lw.norm_cross || !lw.cross_q || !lw.cross_k || !lw.cross_v || !lw.cross_out ||
            !lw.norm_ffn || !lw.fc1_w || !lw.fc1_b || !lw.fc2_w || !lw.fc2_b) {
            impl_->reset();
            return false;
        }
    }

    impl_->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
    return impl_->allocr != nullptr;
}

std::string MoonshineSttModel::decode_tokens(std::span<const int32_t> tokens) const {
    std::string raw;
    for (int32_t id : tokens) {
        if (id == impl_->cfg.bos_id || id == impl_->cfg.eos_id || id == impl_->cfg.pad_id) continue;
        if (id < 0 || static_cast<size_t>(id) >= impl_->vocab.size()) continue;
        const std::string & p = impl_->vocab[static_cast<size_t>(id)];
        // Byte fallback token <0xXX>
        if (p.size() == 6 && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {
            const uint8_t b = static_cast<uint8_t>(std::stoul(p.substr(3, 2), nullptr, 16));
            raw.push_back(static_cast<char>(b));
        } else {
            // SentencePiece ▁ (UTF-8 E2 96 81) -> ASCII space
            for (size_t i = 0; i < p.size(); ) {
                if (i + 2 < p.size() &&
                    static_cast<uint8_t>(p[i]) == 0xE2 &&
                    static_cast<uint8_t>(p[i + 1]) == 0x96 &&
                    static_cast<uint8_t>(p[i + 2]) == 0x81) {
                    raw.push_back(' ');
                    i += 3;
                } else {
                    raw.push_back(p[i++]);
                }
            }
        }
    }
    // Trim leading/trailing whitespace
    size_t b = 0;
    while (b < raw.size() && raw[b] == ' ') ++b;
    size_t e = raw.size();
    while (e > b && raw[e - 1] == ' ') --e;
    return raw.substr(b, e - b);
}

MoonshineResult MoonshineSttModel::transcribe(std::span<const float> audio, uint32_t sample_rate, int max_tokens) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!is_loaded()) throw std::runtime_error("MoonshineSttModel::transcribe called before load()");

    std::vector<float> resampled;
    std::span<const float> audio_16k = audio;
    if (sample_rate != impl_->cfg.sample_rate) {
        resampled = dsp::resample_sinc(audio, sample_rate, impl_->cfg.sample_rate);
        audio_16k = resampled;
    }

    MoonshineResult res;
    res.audio_s = static_cast<double>(audio_16k.size()) / static_cast<double>(impl_->cfg.sample_rate);
    if (audio_16k.size() < impl_->cfg.frame_len * 4) return res;

    const auto te0 = std::chrono::steady_clock::now();
    res.enc_frames = impl_->encode_audio(audio_16k);
    const auto te1 = std::chrono::steady_clock::now();
    res.encode_ms  = std::chrono::duration<double, std::milli>(te1 - te0).count();

    if (max_tokens <= 0) {
        max_tokens = std::clamp(static_cast<int>(std::ceil(res.audio_s * 10.0)) + 16, 32, 512);
    }
    impl_->alloc_self_cache(max_tokens + 2);

    const auto td0 = std::chrono::steady_clock::now();
    std::vector<float> logits_buf;
    int32_t cur_tok = impl_->cfg.bos_id;
    for (int pos = 0; pos < max_tokens; ++pos) {
        const int32_t next_tok = impl_->decode_step(cur_tok, pos, logits_buf);
        if (next_tok == impl_->cfg.eos_id) break;
        res.tokens.push_back(next_tok);
        cur_tok = next_tok;
    }
    const auto td1 = std::chrono::steady_clock::now();

    res.text      = decode_tokens(res.tokens);
    res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    res.total_ms  = std::chrono::duration<double, std::milli>(td1 - t0).count();
    return res;
}

} // namespace llama_voice
