#include "llama_voice/reverb_tts.hpp"
#include "llama_voice/platform.hpp"
#include "llama_voice/pronunciation.hpp"
#include "llama_voice/text_normalizer.hpp"
#include "llama_voice/voice_directives.hpp"
#include "llama_voice/wav_io.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#ifdef LLAMA_VOICE_USE_CUDA
#include "ggml-cuda.h"
#endif
#ifdef LLAMA_VOICE_USE_VULKAN
#include "ggml-vulkan.h"
#endif
#ifdef LLAMA_VOICE_USE_METAL
#include "ggml-metal.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace llama_voice {

namespace {

struct Qwen3LayerWeights {
    ggml_tensor * attn_norm   = nullptr; // [1024]
    ggml_tensor * attn_q      = nullptr; // [1024, 1536] (legacy unfused)
    ggml_tensor * attn_k      = nullptr; // [1024, 768]  (legacy unfused)
    ggml_tensor * attn_v      = nullptr; // [1024, 768]  (legacy unfused)
    ggml_tensor * attn_qkv    = nullptr; // [1024, 3072] (load-time fused Q|K|V, 0 extra VRAM!)
    ggml_tensor * attn_output = nullptr; // [1536, 1024]
    ggml_tensor * attn_q_norm = nullptr; // [128]
    ggml_tensor * attn_k_norm = nullptr; // [128]
    ggml_tensor * ffn_norm    = nullptr; // [1024]
    ggml_tensor * ffn_gate    = nullptr; // [1024, 2048] (legacy unfused)
    ggml_tensor * ffn_up      = nullptr; // [1024, 2048] (legacy unfused)
    ggml_tensor * ffn_gate_up = nullptr; // [1024, 4096] (load-time fused gate|up, 0 extra VRAM!)
    ggml_tensor * ffn_down    = nullptr; // [2048, 1024]
};

ggml_tensor * req_tensor(ggml_context * ctx, const std::string & name, std::string * err) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (!t && err) {
        *err = "Missing GGUF tensor: " + name;
    }
    return t;
}

uint32_t kv_u32(gguf_context * gctx, const char * key, uint32_t def) {
    const int64_t id = gguf_find_key(gctx, key);
    return id >= 0 ? gguf_get_val_u32(gctx, id) : def;
}

float kv_f32(gguf_context * gctx, const char * key, float def) {
    const int64_t id = gguf_find_key(gctx, key);
    return id >= 0 ? gguf_get_val_f32(gctx, id) : def;
}

bool kv_bool(gguf_context * gctx, const char * key, bool def) {
    const int64_t id = gguf_find_key(gctx, key);
    return id >= 0 ? gguf_get_val_bool(gctx, id) : def;
}

// Compute log_softmax over vocab=1025 and write first 1024 entries (dropping mask slot 1024).
// Input logits: [n_cb * 1025, F] in ggml order (ne0 = n_cb * 1025 contiguous per frame f!).
// Output lp: [n_cb, F, 1024] row-major: lp[(cb * F + f) * 1024 + v].
void logits_to_log_probs(
    const float * logits,
    int           n_cb,
    int           F,
    int           audio_vocab,
    int           mask_id,
    std::vector<float> & out_lp) {
    out_lp.resize(static_cast<size_t>(n_cb) * static_cast<size_t>(F) * static_cast<size_t>(mask_id));
    const int row_stride = n_cb * audio_vocab;
    for (int f = 0; f < F; ++f) {
        const float * frame_row = logits + static_cast<size_t>(f) * row_stride;
        for (int cb = 0; cb < n_cb; ++cb) {
            const float * src = frame_row + static_cast<size_t>(cb) * audio_vocab;
            float max_v = src[0];
            for (int v = 1; v < audio_vocab; ++v) {
                if (src[v] > max_v) max_v = src[v];
            }
            double sum_exp = 0.0;
            for (int v = 0; v < audio_vocab; ++v) {
                sum_exp += std::exp(static_cast<double>(src[v] - max_v));
            }
            const float lse = max_v + static_cast<float>(std::log(sum_exp));
            float * dst = out_lp.data() + (static_cast<size_t>(cb) * F + f) * mask_id;
            for (int v = 0; v < mask_id; ++v) {
                dst[v] = src[v] - lse;
            }
        }
    }
}

ggml_tensor * sum_audio_embeddings(
    ggml_context * ctx,
    ggml_tensor *  audio_embd,
    ggml_tensor *  t_idx,
    int64_t        n_embd,
    int64_t        n_frames,
    int64_t        n_cb) {
    ggml_tensor * emb_all = ggml_get_rows(ctx, audio_embd, t_idx); // [n_embd, n_cb * n_frames]
    ggml_tensor * emb_3d  = ggml_reshape_3d(ctx, emb_all, n_embd, n_frames, n_cb);
    ggml_tensor * acc     = ggml_view_2d(ctx, emb_3d, n_embd, n_frames, emb_3d->nb[1], 0);
    for (int64_t c = 1; c < n_cb; ++c) {
        ggml_tensor * sl = ggml_view_2d(ctx, emb_3d, n_embd, n_frames, emb_3d->nb[1], static_cast<size_t>(c) * emb_3d->nb[2]);
        acc = ggml_add(ctx, acc, sl);
    }
    return acc; // [n_embd, n_frames]
}

ggml_tensor * apply_qwen3_ffn(
    ggml_context *            ctx,
    ggml_tensor *             h,
    const Qwen3LayerWeights & lw,
    float                     rms_eps) {
    ggml_tensor * fn  = ggml_mul(ctx, ggml_rms_norm(ctx, h, rms_eps), lw.ffn_norm);
    ggml_tensor * act = nullptr;
    if (lw.ffn_gate_up) {
        ggml_tensor * gu = ggml_mul_mat(ctx, lw.ffn_gate_up, fn); // [2 * n_ff, F]
        act = ggml_swiglu(ctx, gu);                               // [n_ff, F]
    } else {
        ggml_tensor * gate = ggml_mul_mat(ctx, lw.ffn_gate, fn);
        ggml_tensor * up   = ggml_mul_mat(ctx, lw.ffn_up, fn);
        act = ggml_swiglu_split(ctx, gate, up);
    }
    ggml_tensor * down = ggml_mul_mat(ctx, lw.ffn_down, act);
    return ggml_add(ctx, h, down);
}

} // namespace

struct ReverbTtsModel::Impl {
    ReverbModelConfig cfg;
    BpeTokenizer      tokenizer;
    std::string       backend_name_str;

    ggml_backend_t        backend      = nullptr;
    bool                  owns_backend = true;
    ggml_context *        ctx_weights  = nullptr;
    ggml_backend_buffer_t buf_weights = nullptr;
    ggml_gallocr_t        allocr      = nullptr;
    bool                  owns_allocr = true;

    ggml_tensor * text_embd_table   = nullptr; // [256, 62035] (Reverb-TTS on GPU)
    ggml_tensor * text_embd_project = nullptr; // [256, 1024]  (Reverb-TTS on GPU)
    ggml_tensor * audio_embd        = nullptr; // [1024, 8200]
    ggml_tensor * audio_heads_cb01  = nullptr; // [1024, 2050] (Reverb-TTS)
    ggml_tensor * audio_heads_cb23  = nullptr; // [1024, 2050] (Reverb-TTS)
    ggml_tensor * audio_heads_cb47  = nullptr; // [1024, 4100] (Reverb-TTS)
    ggml_tensor * audio_heads_all   = nullptr; // [1024, 8200 or 8192] (OmniVoice)
    ggml_tensor * output_norm       = nullptr; // [1024]
    std::vector<Qwen3LayerWeights> layers;

    // Zero-VRAM host mmap for large unfactorized text_embd.table (embd_rank == 0, e.g. OmniVoice [151676, 1024]).
    // Only ~40-80 token rows are read ONCE per utterance (<0.05 ms CPU dequant), saving ~105-157 MiB GPU VRAM
    // and eliminating ~30% of lazy-load upload latency.
    platform::MappedFile text_embd_mmap;
    size_t               text_embd_file_off  = 0;
    ggml_type            text_embd_host_type = GGML_TYPE_COUNT;
    size_t               text_embd_row_bytes = 0;
    int64_t              text_embd_n_vocab   = 0;

    bool dequantize_text_embd_host(std::span<const int32_t> text_ids, std::vector<float> & out) const {
        if (!text_embd_mmap.is_open() || text_embd_row_bytes == 0 || text_embd_n_vocab <= 0) return false;
        const size_t n_embd = static_cast<size_t>(cfg.n_embd);
        out.resize(text_ids.size() * n_embd);
        const auto * traits = ggml_get_type_traits(text_embd_host_type);
        const uint8_t * base = text_embd_mmap.data() + text_embd_file_off;
        for (size_t i = 0; i < text_ids.size(); ++i) {
            const int64_t id = std::clamp<int64_t>(text_ids[i], 0, text_embd_n_vocab - 1);
            const uint8_t * row = base + static_cast<size_t>(id) * text_embd_row_bytes;
            float * dst = out.data() + i * n_embd;
            if (text_embd_host_type == GGML_TYPE_F32) {
                std::memcpy(dst, row, n_embd * sizeof(float));
            } else if (traits && traits->to_float) {
                traits->to_float(row, dst, static_cast<int64_t>(n_embd));
            } else {
                return false;
            }
        }
        return true;
    }

    // Persistent KV cache stored on backend:
    //   In-place mode (GGML_ARIFI_REVERB_KV_INPLACE=1, default):
    //     k_prefix[l] / v_prefix[l] have shape [head_dim, kv_cap, n_head_kv] F16 where kv_cap >= P + F.
    //     Prefix writes [0:P], each target pass writes [P:P+F] in-place (zero CONCAT of prefix!).
    //   Legacy concat mode (GGML_ARIFI_REVERB_KV_INPLACE=0):
    //     k_prefix[l] / v_prefix[l] have exact shape [head_dim, P, n_head_kv] F16, concatenated with target KV.
    ggml_context *             ctx_kv = nullptr;
    ggml_backend_buffer_t      buf_kv = nullptr;
    std::vector<ggml_tensor *> k_prefix; // [head_dim, kv_cap, n_head_kv] F16
    std::vector<ggml_tensor *> v_prefix; // [head_dim, kv_cap, n_head_kv] F16
    int                        kv_cap = 0;

    // Persistent GPU buffer for cached Uncond log-probs (OmniVoice CFG stride reuse, ~3 MiB when active)
    ggml_context *             ctx_uncond_lp = nullptr;
    ggml_backend_buffer_t      buf_uncond_lp = nullptr;
    ggml_tensor *              t_uncond_lp   = nullptr; // [audio_mask, uncond_slots_cap] F32
    int                        uncond_slots_cap = 0;

    static bool use_kv_inplace() {
        const char * env = std::getenv("GGML_ARIFI_REVERB_KV_INPLACE");
        return !(env && std::strcmp(env, "0") == 0);
    }

    static bool use_gpu_sampler() {
        const char * env = std::getenv("GGML_ARIFI_REVERB_GPU_SAMPLER");
        return !(env && std::strcmp(env, "0") == 0);
    }

    static bool use_fused_proj() {
        const char * env = std::getenv("GGML_ARIFI_REVERB_FUSED_PROJ");
        return !(env && std::strcmp(env, "0") == 0);
    }

    // Unlock ggml-vulkan's fused INT8-CM1 MUL_MAT_GATE_UP_SWIGLU (matmul_gu_*_q8_1) by keeping
    // quantized ffn_gate and ffn_up separate on Vulkan so ggml_swiglu_split fuses both GEMMs + SwiGLU
    // into one kernel with zero intermediate gate/up DRAM writeback.
    // On arifi-v125-dev-03557e8be7 (wide-BN INT8-CM1 GU), fused GU wins on both Reverb-TTS (+10.4%)
    // and OmniVoice (+11% to +12.4% on Q8_0/Q5_0/Q4_K/Q4_0, 100% bit-exact).
    // Kill-switches: GGML_ARIFI_REVERB_FUSED_GU=0, GGML_ARIFI_OMNI_FUSED_GU=0.
    static bool use_vk_fused_gu(bool is_omnivoice = false) {
        if (is_omnivoice) {
            const char * env = std::getenv("GGML_ARIFI_OMNI_FUSED_GU");
            return !(env && std::strcmp(env, "0") == 0);
        }
        const char * env = std::getenv("GGML_ARIFI_REVERB_FUSED_GU");
        return !(env && std::strcmp(env, "0") == 0);
    }

    // Fused RMS_NORM + MUL + ROPE + VIEW + SET_ROWS directly into [kv_dim, kv_cap] F16 KV cache
    // (eliminates all 24-28 per-layer K CPY/permute ops and all prefix-export CPY ops, bit-exact).
    // Kill-switch: GGML_ARIFI_REVERB_ROPE_SET_ROWS=0.
    static bool use_rope_set_rows() {
        const char * env = std::getenv("GGML_ARIFI_REVERB_ROPE_SET_ROWS");
        return !(env && std::strcmp(env, "0") == 0);
    }

    // GPU-side ARGMAX + subgroup POOL_2D(MAX) for OmniVoice sampler (512x smaller GPU->CPU readback
    // and zero CPU 1024-way scan per slot, 100% exact). Kill-switch: GGML_ARIFI_OMNI_GPU_ARGMAX=0.
    static bool use_omni_gpu_argmax() {
        const char * env = std::getenv("GGML_ARIFI_OMNI_GPU_ARGMAX");
        return !(env && std::strcmp(env, "0") == 0);
    }

    bool heads_compacted  = false;
    bool qkv_fused        = false;
    bool ffn_fused        = false;
    bool kv_row_layout    = false; // true when k_prefix/v_prefix use [kv_dim, kv_cap] F16 SET_ROWS layout

    ~Impl() { reset(); }

    void free_kv() {
        if (buf_uncond_lp) {
            ggml_backend_buffer_free(buf_uncond_lp);
            buf_uncond_lp = nullptr;
        }
        if (ctx_uncond_lp) {
            ggml_free(ctx_uncond_lp);
            ctx_uncond_lp = nullptr;
        }
        t_uncond_lp      = nullptr;
        uncond_slots_cap = 0;
        if (buf_kv) {
            ggml_backend_buffer_free(buf_kv);
            buf_kv = nullptr;
        }
        if (ctx_kv) {
            ggml_free(ctx_kv);
            ctx_kv = nullptr;
        }
        k_prefix.clear();
        v_prefix.clear();
        kv_cap        = 0;
        kv_row_layout = false;
    }

    void alloc_uncond_lp(int need_slots) {
        if (buf_uncond_lp != nullptr && uncond_slots_cap >= need_slots) {
            return;
        }
        if (buf_uncond_lp) { ggml_backend_buffer_free(buf_uncond_lp); buf_uncond_lp = nullptr; }
        if (ctx_uncond_lp) { ggml_free(ctx_uncond_lp); ctx_uncond_lp = nullptr; }
        t_uncond_lp      = nullptr;
        uncond_slots_cap = 0;
        const int cap = std::max(1024, static_cast<int>(GGML_PAD(need_slots, 256)));
        ctx_uncond_lp = ggml_init({ggml_tensor_overhead() * 4, nullptr, true});
        t_uncond_lp   = ggml_new_tensor_2d(ctx_uncond_lp, GGML_TYPE_F32, cfg.audio_mask, cap);
        buf_uncond_lp = ggml_backend_alloc_ctx_tensors(ctx_uncond_lp, backend);
        if (!buf_uncond_lp) {
            throw std::runtime_error("OmniVoice: failed to allocate cached Uncond log-prob buffer");
        }
        uncond_slots_cap = cap;
    }

    void alloc_prefix_kv(int need_len, bool exact_len, bool row_layout = false) {
        if (buf_kv != nullptr && kv_row_layout == row_layout) {
            if (exact_len ? (kv_cap == need_len) : (kv_cap >= need_len)) {
                return;
            }
        }
        free_kv();
        const int cap         = exact_len ? need_len : std::max(1024, static_cast<int>(GGML_PAD(need_len, 256)));
        const int64_t kv_dim  = static_cast<int64_t>(cfg.head_dim) * cfg.n_head_kv;
        const size_t n_t      = cfg.n_layers * 2 + 4;
        const size_t ctx_size = ggml_tensor_overhead() * n_t;
        ctx_kv = ggml_init({ctx_size, nullptr, true});
        k_prefix.resize(cfg.n_layers);
        v_prefix.resize(cfg.n_layers);
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            if (row_layout) {
                k_prefix[l] = ggml_new_tensor_2d(ctx_kv, GGML_TYPE_F16, kv_dim, cap);
                v_prefix[l] = ggml_new_tensor_2d(ctx_kv, GGML_TYPE_F16, kv_dim, cap);
            } else {
                k_prefix[l] = ggml_new_tensor_3d(ctx_kv, GGML_TYPE_F16, cfg.head_dim, cap, cfg.n_head_kv);
                v_prefix[l] = ggml_new_tensor_3d(ctx_kv, GGML_TYPE_F16, cfg.head_dim, cap, cfg.n_head_kv);
            }
        }
        buf_kv = ggml_backend_alloc_ctx_tensors(ctx_kv, backend);
        if (!buf_kv) {
            throw std::runtime_error("ReverbTtsModel: failed to allocate prefix KV buffer");
        }
        kv_cap        = cap;
        kv_row_layout = row_layout;
    }

    void reset() {
        free_kv();
        text_embd_mmap.close();
        text_embd_file_off  = 0;
        text_embd_host_type = GGML_TYPE_COUNT;
        text_embd_row_bytes = 0;
        text_embd_n_vocab   = 0;
        text_embd_table     = nullptr;
        text_embd_project   = nullptr;
        audio_embd          = nullptr;
        audio_heads_cb01    = nullptr;
        audio_heads_cb23    = nullptr;
        audio_heads_cb47    = nullptr;
        audio_heads_all     = nullptr;
        output_norm         = nullptr;
        if (allocr) {
            if (owns_allocr) ggml_gallocr_free(allocr);
            allocr      = nullptr;
            owns_allocr = true;
        }
        if (buf_weights) {
            ggml_backend_buffer_free(buf_weights);
            buf_weights = nullptr;
        }
        if (ctx_weights) {
            ggml_free(ctx_weights);
            ctx_weights = nullptr;
        }
        if (backend) {
            if (owns_backend) {
                ggml_backend_free(backend);
            }
            backend      = nullptr;
            owns_backend = true;
        }
        layers.clear();
    }

    // Run bidirectional prefix prefill over [text_ids, ref_codes] and populate k_prefix/v_prefix[0:P].
    void run_prefix_prefill(std::span<const int32_t> text_ids, const VoiceProfile & voice, int target_frames) {
        const int n_text = static_cast<int>(text_ids.size());
        const int n_ref  = voice.n_frames;
        const int P      = n_text + n_ref;
        const int n_cb   = static_cast<int>(cfg.n_codebooks);
        const int avocab = static_cast<int>(cfg.audio_vocab);
        const bool inpl     = use_kv_inplace();
        const bool use_rows = inpl && use_rope_set_rows();

        alloc_prefix_kv(inpl ? (P + target_frames) : P, !inpl, use_rows);

        std::vector<int32_t> ref_idx(static_cast<size_t>(n_cb) * static_cast<size_t>(n_ref));
        for (int c = 0; c < n_cb; ++c) {
            const int32_t off = c * avocab;
            for (int f = 0; f < n_ref; ++f) {
                ref_idx[static_cast<size_t>(c) * n_ref + f] = off + voice.codes[static_cast<size_t>(c) * n_ref + f];
            }
        }
        std::vector<int32_t> pos(P);
        std::iota(pos.begin(), pos.end(), 0);
        std::vector<int64_t> kv_rows;
        if (use_rows) {
            kv_rows.resize(P);
            std::iota(kv_rows.begin(), kv_rows.end(), 0);
        }

        const size_t max_nodes = 4096;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        const bool host_text = text_embd_mmap.is_open();
        std::vector<float> host_text_emb;
        if (host_text && !dequantize_text_embd_host(text_ids, host_text_emb)) {
            throw std::runtime_error("ReverbTtsModel: failed host text_embd dequantization");
        }

        ggml_tensor * t_text_ids = host_text ? nullptr : ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_text);
        ggml_tensor * t_text_emb = host_text ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.n_embd, n_text) : nullptr;
        ggml_tensor * t_ref_idx  = (n_ref > 0) ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<int64_t>(n_cb) * n_ref) : nullptr;
        ggml_tensor * t_pos      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, P);
        ggml_tensor * t_kv_rows  = use_rows ? ggml_new_tensor_1d(ctx, GGML_TYPE_I64, P) : nullptr;
        if (t_text_ids) ggml_set_input(t_text_ids);
        if (t_text_emb) ggml_set_input(t_text_emb);
        if (t_ref_idx)  ggml_set_input(t_ref_idx);
        ggml_set_input(t_pos);
        if (t_kv_rows)  ggml_set_input(t_kv_rows);

        // Text embedding: host mmap (embd_rank == 0) or factorized GPU table -> project
        ggml_tensor * t_emb = nullptr;
        if (host_text) {
            t_emb = t_text_emb;
        } else if (text_embd_project) {
            ggml_tensor * t_low = ggml_get_rows(ctx, text_embd_table, t_text_ids); // [256, n_text]
            t_emb = ggml_mul_mat(ctx, text_embd_project, t_low);                   // [1024, n_text]
        } else {
            t_emb = ggml_get_rows(ctx, text_embd_table, t_text_ids);               // [1024, n_text]
        }

        // Reference audio embedding: sum over 8 codebooks -> [1024, n_ref]
        ggml_tensor * h = t_emb;
        if (n_ref > 0) {
            ggml_tensor * a_emb = sum_audio_embeddings(ctx, audio_embd, t_ref_idx, cfg.n_embd, n_ref, n_cb);
            h = ggml_concat(ctx, t_emb, a_emb, 1); // [1024, P]
        }

        const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        ggml_cgraph * gf  = ggml_new_graph_custom(ctx, max_nodes, false);

        const int64_t q_dim  = static_cast<int64_t>(cfg.head_dim) * cfg.n_head;
        const int64_t kv_dim = static_cast<int64_t>(cfg.head_dim) * cfg.n_head_kv;

        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            const auto & lw = layers[l];
            const bool is_last = (l + 1 == cfg.n_layers);
            ggml_tensor * norm = ggml_mul(ctx, ggml_rms_norm(ctx, h, cfg.rms_eps), lw.attn_norm);

            ggml_tensor * q     = nullptr;
            ggml_tensor * k     = nullptr;
            ggml_tensor * v     = nullptr;
            ggml_tensor * v_2d  = nullptr;
            if (lw.attn_qkv) {
                if (is_last) {
                    // Final prefill layer only needs K & V -> zero-copy view of [K; V] rows!
                    ggml_tensor * kv_w = ggml_view_2d(ctx, lw.attn_qkv, cfg.n_embd, 2 * kv_dim,
                                                      lw.attn_qkv->nb[1], static_cast<size_t>(q_dim) * lw.attn_qkv->nb[1]);
                    ggml_tensor * kv = ggml_mul_mat(ctx, kv_w, norm); // [2*kv_dim, P]
                    k    = ggml_view_3d(ctx, kv, cfg.head_dim, cfg.n_head_kv, P, cfg.head_dim * sizeof(float), kv->nb[1], 0);
                    v    = ggml_view_3d(ctx, kv, cfg.head_dim, cfg.n_head_kv, P, cfg.head_dim * sizeof(float), kv->nb[1], static_cast<size_t>(kv_dim) * sizeof(float));
                    v_2d = ggml_view_2d(ctx, kv, kv_dim, P, kv->nb[1], static_cast<size_t>(kv_dim) * sizeof(float));
                } else {
                    ggml_tensor * qkv = ggml_mul_mat(ctx, lw.attn_qkv, norm); // [q_dim + 2*kv_dim, P]
                    q    = ggml_view_3d(ctx, qkv, cfg.head_dim, cfg.n_head,    P, cfg.head_dim * sizeof(float), qkv->nb[1], 0);
                    k    = ggml_view_3d(ctx, qkv, cfg.head_dim, cfg.n_head_kv, P, cfg.head_dim * sizeof(float), qkv->nb[1], static_cast<size_t>(q_dim) * sizeof(float));
                    v    = ggml_view_3d(ctx, qkv, cfg.head_dim, cfg.n_head_kv, P, cfg.head_dim * sizeof(float), qkv->nb[1], static_cast<size_t>(q_dim + kv_dim) * sizeof(float));
                    v_2d = ggml_view_2d(ctx, qkv, kv_dim, P, qkv->nb[1], static_cast<size_t>(q_dim + kv_dim) * sizeof(float));
                }
            } else {
                k    = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.attn_k, norm), cfg.head_dim, cfg.n_head_kv, P);
                v_2d = ggml_mul_mat(ctx, lw.attn_v, norm);
                v    = ggml_reshape_3d(ctx, v_2d, cfg.head_dim, cfg.n_head_kv, P);
                if (!is_last) {
                    q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.attn_q, norm), cfg.head_dim, cfg.n_head, P);
                }
            }

            k = ggml_mul(ctx, ggml_rms_norm(ctx, k, cfg.rms_eps), lw.attn_k_norm);
            k = ggml_rope_ext(ctx, k, t_pos, nullptr, cfg.head_dim, GGML_ROPE_TYPE_NEOX, 0, cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * k_fa = nullptr;
            ggml_tensor * v_fa = nullptr;
            if (use_rows) {
                ggml_tensor * k_v2d = ggml_view_2d(ctx, k, kv_dim, P, static_cast<size_t>(kv_dim) * sizeof(float), 0);
                ggml_tensor * set_k = ggml_set_rows(ctx, k_prefix[l], k_v2d, t_kv_rows);
                ggml_build_forward_expand(gf, set_k);
                ggml_tensor * set_v = ggml_set_rows(ctx, v_prefix[l], v_2d, t_kv_rows);
                ggml_build_forward_expand(gf, set_v);
                if (!is_last) {
                    k_fa = ggml_permute(ctx, ggml_view_3d(ctx, set_k, cfg.head_dim, cfg.n_head_kv, P,
                                                          cfg.head_dim * sizeof(ggml_fp16_t), k_prefix[l]->nb[1], 0), 0, 2, 1, 3);
                    v_fa = ggml_permute(ctx, ggml_view_3d(ctx, set_v, cfg.head_dim, cfg.n_head_kv, P,
                                                          cfg.head_dim * sizeof(ggml_fp16_t), v_prefix[l]->nb[1], 0), 0, 2, 1, 3);
                }
            } else {
                ggml_tensor * k_perm = ggml_permute(ctx, k, 0, 2, 1, 3); // [D, P, Hkv] view
                ggml_tensor * v_perm = ggml_permute(ctx, v, 0, 2, 1, 3); // [D, P, Hkv] view

                ggml_tensor * k_dst = (kv_cap == P)
                    ? k_prefix[l]
                    : ggml_view_3d(ctx, k_prefix[l], cfg.head_dim, P, cfg.n_head_kv, k_prefix[l]->nb[1], k_prefix[l]->nb[2], 0);
                ggml_tensor * v_dst = (kv_cap == P)
                    ? v_prefix[l]
                    : ggml_view_3d(ctx, v_prefix[l], cfg.head_dim, P, cfg.n_head_kv, v_prefix[l]->nb[1], v_prefix[l]->nb[2], 0);

                k_fa = ggml_cpy(ctx, k_perm, k_dst);
                v_fa = ggml_cpy(ctx, v_perm, v_dst);
                ggml_build_forward_expand(gf, k_fa);
                ggml_build_forward_expand(gf, v_fa);
            }

            // On the final layer we only need its KV cache populated; skip attention + FFN!
            if (is_last) {
                break;
            }

            q = ggml_mul(ctx, ggml_rms_norm(ctx, q, cfg.rms_eps), lw.attn_q_norm);
            q = ggml_rope_ext(ctx, q, t_pos, nullptr, cfg.head_dim, GGML_ROPE_TYPE_NEOX, 0, cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3); // [D, P, Hq] F32 (contiguous rows, zero copy!)
            ggml_tensor * ao = ggml_flash_attn_ext(ctx, qp, k_fa, v_fa, nullptr, scale, 0.0f, 0.0f); // [D, Hq, P, 1]
            ao = ggml_reshape_2d(ctx, ao, cfg.head_dim * cfg.n_head, P);
            h  = ggml_add(ctx, h, ggml_mul_mat(ctx, lw.attn_output, ao));
            h  = apply_qwen3_ffn(ctx, h, lw, cfg.rms_eps);
        }

        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("ReverbTtsModel: prefix gallocr_alloc_graph failed");
        }

        if (t_text_ids) ggml_backend_tensor_set(t_text_ids, text_ids.data(), 0, text_ids.size() * sizeof(int32_t));
        if (t_text_emb) ggml_backend_tensor_set(t_text_emb, host_text_emb.data(), 0, host_text_emb.size() * sizeof(float));
        if (t_ref_idx)  ggml_backend_tensor_set(t_ref_idx, ref_idx.data(), 0, ref_idx.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
        if (t_kv_rows)  ggml_backend_tensor_set(t_kv_rows, kv_rows.data(), 0, kv_rows.size() * sizeof(int64_t));

        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        ggml_free(ctx);
        if (st != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("ReverbTtsModel: prefix graph_compute failed");
        }
    }

    // Reusable target-pass graph builder for a given (P, F, head_mode, polish).
    enum HeadMode { HEAD_CB01 = 0, HEAD_CB27 = 1, HEAD_CB47 = 2, HEAD_ALL = 3 };

    struct TargetGraph {
        std::vector<uint8_t> ctx_buf;
        ggml_context *       ctx        = nullptr;
        ggml_cgraph *        gf         = nullptr;
        ggml_tensor *        t_tok_idx  = nullptr;
        ggml_tensor *        t_pos      = nullptr;
        ggml_tensor *        t_kv_rows  = nullptr;
        ggml_tensor *        t_mask     = nullptr;
        ggml_tensor *        out_a      = nullptr; // cb01 or cb23 (argmax i32 when gpu_sampler) or cb47
        ggml_tensor *        out_b      = nullptr; // cb47 when HEAD_CB27
        bool                 out_a_i32  = false;
        std::vector<int32_t> tok_idx_buf;
        std::vector<int32_t> pos_data;
        std::vector<int64_t> kv_rows_data;
        std::vector<ggml_fp16_t> mask_data;

        ~TargetGraph() {
            if (ctx) ggml_free(ctx);
        }
    };

    std::unique_ptr<TargetGraph> build_target_graph(
        int      P,
        int      n_text,
        int      F,
        HeadMode mode,
        bool     polish,
        float    polish_bias,
        bool     force_raw_logits = false) {
        auto tg = std::make_unique<TargetGraph>();
        const int n_cb = static_cast<int>(cfg.n_codebooks);
        const int Nkv  = P + F;
        const bool inpl     = use_kv_inplace();
        const bool use_rows = inpl && kv_row_layout;
        const size_t max_nodes = 4096;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        tg->ctx_buf.resize(ctx_size);
        tg->ctx = ggml_init({ctx_size, tg->ctx_buf.data(), true});
        ggml_context * ctx = tg->ctx;

        tg->t_tok_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<int64_t>(n_cb) * F);
        tg->t_pos     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, F);
        ggml_set_input(tg->t_tok_idx);
        ggml_set_input(tg->t_pos);
        if (use_rows) {
            tg->t_kv_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, F);
            ggml_set_input(tg->t_kv_rows);
            tg->kv_rows_data.resize(F);
            for (int f = 0; f < F; ++f) tg->kv_rows_data[f] = P + f;
        }

        const int64_t F_pad = GGML_PAD(F, 64);
        if (polish && polish_bias != 0.0f) {
            tg->t_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, Nkv, F_pad, 1, 1);
            ggml_set_input(tg->t_mask);
        }

        ggml_tensor * h = sum_audio_embeddings(ctx, audio_embd, tg->t_tok_idx, cfg.n_embd, F, n_cb); // [1024, F]

        const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        tg->gf = ggml_new_graph_custom(ctx, max_nodes, false);

        const int64_t q_dim  = static_cast<int64_t>(cfg.head_dim) * cfg.n_head;
        const int64_t kv_dim = static_cast<int64_t>(cfg.head_dim) * cfg.n_head_kv;

        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            const auto & lw = layers[l];
            ggml_tensor * norm = ggml_mul(ctx, ggml_rms_norm(ctx, h, cfg.rms_eps), lw.attn_norm);

            ggml_tensor * q    = nullptr;
            ggml_tensor * k    = nullptr;
            ggml_tensor * v    = nullptr;
            ggml_tensor * v_2d = nullptr;
            if (lw.attn_qkv) {
                ggml_tensor * qkv = ggml_mul_mat(ctx, lw.attn_qkv, norm); // [q_dim + 2*kv_dim, F]
                q    = ggml_view_3d(ctx, qkv, cfg.head_dim, cfg.n_head,    F, cfg.head_dim * sizeof(float), qkv->nb[1], 0);
                k    = ggml_view_3d(ctx, qkv, cfg.head_dim, cfg.n_head_kv, F, cfg.head_dim * sizeof(float), qkv->nb[1], static_cast<size_t>(q_dim) * sizeof(float));
                v    = ggml_view_3d(ctx, qkv, cfg.head_dim, cfg.n_head_kv, F, cfg.head_dim * sizeof(float), qkv->nb[1], static_cast<size_t>(q_dim + kv_dim) * sizeof(float));
                v_2d = ggml_view_2d(ctx, qkv, kv_dim, F, qkv->nb[1], static_cast<size_t>(q_dim + kv_dim) * sizeof(float));
            } else {
                q    = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.attn_q, norm), cfg.head_dim, cfg.n_head, F);
                k    = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.attn_k, norm), cfg.head_dim, cfg.n_head_kv, F);
                v_2d = ggml_mul_mat(ctx, lw.attn_v, norm);
                v    = ggml_reshape_3d(ctx, v_2d, cfg.head_dim, cfg.n_head_kv, F);
            }

            k = ggml_mul(ctx, ggml_rms_norm(ctx, k, cfg.rms_eps), lw.attn_k_norm);
            k = ggml_rope_ext(ctx, k, tg->t_pos, nullptr, cfg.head_dim, GGML_ROPE_TYPE_NEOX, 0, cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * ao = nullptr;
            if (use_rows) {
                // Fuses RMS_NORM + MUL + ROPE + VIEW + SET_ROWS into one single Vulkan kernel!
                ggml_tensor * k_v2d = ggml_view_2d(ctx, k, kv_dim, F, static_cast<size_t>(kv_dim) * sizeof(float), 0);
                ggml_tensor * set_k = ggml_set_rows(ctx, k_prefix[l], k_v2d, tg->t_kv_rows);
                ggml_build_forward_expand(tg->gf, set_k);
                ggml_tensor * set_v = ggml_set_rows(ctx, v_prefix[l], v_2d, tg->t_kv_rows);
                ggml_build_forward_expand(tg->gf, set_v);

                q = ggml_mul(ctx, ggml_rms_norm(ctx, q, cfg.rms_eps), lw.attn_q_norm);
                q = ggml_rope_ext(ctx, q, tg->t_pos, nullptr, cfg.head_dim, GGML_ROPE_TYPE_NEOX, 0, cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                ggml_tensor * qp    = ggml_permute(ctx, q, 0, 2, 1, 3);
                ggml_tensor * k_all = ggml_permute(ctx, ggml_view_3d(ctx, set_k, cfg.head_dim, cfg.n_head_kv, Nkv,
                                                                     cfg.head_dim * sizeof(ggml_fp16_t), k_prefix[l]->nb[1], 0), 0, 2, 1, 3);
                ggml_tensor * v_all = ggml_permute(ctx, ggml_view_3d(ctx, set_v, cfg.head_dim, cfg.n_head_kv, Nkv,
                                                                     cfg.head_dim * sizeof(ggml_fp16_t), v_prefix[l]->nb[1], 0), 0, 2, 1, 3);
                ao = ggml_flash_attn_ext(ctx, qp, k_all, v_all, tg->t_mask, scale, 0.0f, 0.0f);
                ggml_build_forward_expand(tg->gf, ao);
            } else {
                q = ggml_mul(ctx, ggml_rms_norm(ctx, q, cfg.rms_eps), lw.attn_q_norm);
                q = ggml_rope_ext(ctx, q, tg->t_pos, nullptr, cfg.head_dim, GGML_ROPE_TYPE_NEOX, 0, cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3); // [D, F, Hq] F32 (contiguous rows, zero copy!)

                if (inpl) {
                    const size_t off_k = static_cast<size_t>(P) * k_prefix[l]->nb[1];
                    const size_t off_v = static_cast<size_t>(P) * v_prefix[l]->nb[1];
                    ggml_tensor * k_tgt_view = ggml_view_3d(ctx, k_prefix[l], cfg.head_dim, F, cfg.n_head_kv, k_prefix[l]->nb[1], k_prefix[l]->nb[2], off_k);
                    ggml_tensor * v_tgt_view = ggml_view_3d(ctx, v_prefix[l], cfg.head_dim, F, cfg.n_head_kv, v_prefix[l]->nb[1], v_prefix[l]->nb[2], off_v);
                    ggml_tensor * cpy_k = ggml_cpy(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), k_tgt_view);
                    ggml_tensor * cpy_v = ggml_cpy(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), v_tgt_view);
                    ggml_build_forward_expand(tg->gf, cpy_k);
                    ggml_build_forward_expand(tg->gf, cpy_v);

                    ggml_tensor * k_all = ggml_view_3d(ctx, k_prefix[l], cfg.head_dim, Nkv, cfg.n_head_kv, k_prefix[l]->nb[1], k_prefix[l]->nb[2], 0);
                    ggml_tensor * v_all = ggml_view_3d(ctx, v_prefix[l], cfg.head_dim, Nkv, cfg.n_head_kv, v_prefix[l]->nb[1], v_prefix[l]->nb[2], 0);
                    ao = ggml_flash_attn_ext(ctx, qp, k_all, v_all, tg->t_mask, scale, 0.0f, 0.0f);
                    ggml_build_forward_expand(tg->gf, ao);
                } else {
                    ggml_tensor * kp = ggml_cpy(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), ggml_new_tensor_3d(ctx, GGML_TYPE_F16, cfg.head_dim, F, cfg.n_head_kv));
                    ggml_tensor * vp = ggml_cpy(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), ggml_new_tensor_3d(ctx, GGML_TYPE_F16, cfg.head_dim, F, cfg.n_head_kv));
                    ggml_tensor * k_all = ggml_concat(ctx, k_prefix[l], kp, 1);
                    ggml_tensor * v_all = ggml_concat(ctx, v_prefix[l], vp, 1);
                    ao = ggml_flash_attn_ext(ctx, qp, k_all, v_all, tg->t_mask, scale, 0.0f, 0.0f);
                }
            }

            ao = ggml_reshape_2d(ctx, ao, cfg.head_dim * cfg.n_head, F);
            h  = ggml_add(ctx, h, ggml_mul_mat(ctx, lw.attn_output, ao));
            h  = apply_qwen3_ffn(ctx, h, lw, cfg.rms_eps);
        }

        h = ggml_mul(ctx, ggml_rms_norm(ctx, h, cfg.rms_eps), output_norm);

        const bool gpu_sm = heads_compacted && use_gpu_sampler() && !force_raw_logits;
        auto gpu_log_softmax = [&](ggml_tensor * hw, int n_cb_head) -> ggml_tensor * {
            ggml_tensor * lg = ggml_mul_mat(ctx, hw, h); // [n_cb_head * mask, F]
            ggml_tensor * sm = ggml_soft_max(ctx, ggml_reshape_2d(ctx, lg, cfg.audio_mask, static_cast<int64_t>(n_cb_head) * F));
            return ggml_log(ctx, ggml_clamp(ctx, sm, 1e-30f, 1.0f));
        };

        if (mode == HEAD_CB01) {
            tg->out_a = gpu_sm ? gpu_log_softmax(audio_heads_cb01, 2)
                               : ggml_mul_mat(ctx, audio_heads_cb01, h);
            ggml_set_output(tg->out_a);
            ggml_build_forward_expand(tg->gf, tg->out_a);
        } else if (mode == HEAD_CB27) {
            if (gpu_sm) {
                ggml_tensor * lg23 = ggml_mul_mat(ctx, audio_heads_cb23, h); // [2 * mask, F]
                tg->out_a     = ggml_argmax(ctx, ggml_reshape_2d(ctx, lg23, cfg.audio_mask, static_cast<int64_t>(2) * F));
                tg->out_a_i32 = true;
                tg->out_b     = gpu_log_softmax(audio_heads_cb47, 4);
            } else {
                tg->out_a = ggml_mul_mat(ctx, audio_heads_cb23, h);
                tg->out_b = ggml_mul_mat(ctx, audio_heads_cb47, h);
            }
            ggml_set_output(tg->out_a);
            ggml_set_output(tg->out_b);
            ggml_build_forward_expand(tg->gf, tg->out_a);
            ggml_build_forward_expand(tg->gf, tg->out_b);
        } else if (mode == HEAD_ALL) {
            tg->out_a = gpu_sm ? gpu_log_softmax(audio_heads_all, static_cast<int>(cfg.n_codebooks))
                               : ggml_mul_mat(ctx, audio_heads_all, h);
            ggml_set_output(tg->out_a);
            ggml_build_forward_expand(tg->gf, tg->out_a);
        } else {
            tg->out_a = gpu_sm ? gpu_log_softmax(audio_heads_cb47, 4)
                               : ggml_mul_mat(ctx, audio_heads_cb47, h);
            ggml_set_output(tg->out_a);
            ggml_build_forward_expand(tg->gf, tg->out_a);
        }

        if (!ggml_gallocr_alloc_graph(allocr, tg->gf)) {
            throw std::runtime_error("ReverbTtsModel: target gallocr_alloc_graph failed");
        }

        // Prepare static input host buffers (re-uploaded before each graph compute so ggml_gallocr
        // dynamic buffer reuse across steps never clobbers t_pos or t_mask!)
        tg->pos_data.resize(F);
        for (int f = 0; f < F; ++f) tg->pos_data[f] = P + f;

        if (tg->t_mask) {
            std::vector<float> row_f32(Nkv, 0.0f);
            for (int c = n_text; c < P; ++c) {
                row_f32[c] = polish_bias;
            }
            std::vector<ggml_fp16_t> row_f16(Nkv);
            ggml_fp32_to_fp16_row(row_f32.data(), row_f16.data(), Nkv);
            tg->mask_data.resize(static_cast<size_t>(Nkv) * static_cast<size_t>(F_pad));
            for (int64_t r = 0; r < F_pad; ++r) {
                std::memcpy(tg->mask_data.data() + static_cast<size_t>(r) * Nkv, row_f16.data(), static_cast<size_t>(Nkv) * sizeof(ggml_fp16_t));
            }
        }

        return tg;
    }

    void run_target_graph(
        TargetGraph &            tg,
        std::span<const int32_t> tokens_8xF,
        int                      F,
        std::vector<float> &     out_a_logits,
        std::vector<float> *     out_b_logits      = nullptr,
        std::vector<int32_t> *   out_a_argmax      = nullptr,
        bool                     realloc_graph     = false) {
        if (realloc_graph && !ggml_gallocr_alloc_graph(allocr, tg.gf)) {
            throw std::runtime_error("ReverbTtsModel: target realloc_graph failed");
        }
        const int n_cb   = static_cast<int>(cfg.n_codebooks);
        const int avocab = static_cast<int>(cfg.audio_vocab);
        tg.tok_idx_buf.resize(static_cast<size_t>(n_cb) * static_cast<size_t>(F));
        for (int c = 0; c < n_cb; ++c) {
            const int32_t off = c * avocab;
            for (int f = 0; f < F; ++f) {
                tg.tok_idx_buf[static_cast<size_t>(c) * F + f] = off + tokens_8xF[static_cast<size_t>(c) * F + f];
            }
        }
        ggml_backend_tensor_set(tg.t_tok_idx, tg.tok_idx_buf.data(), 0, tg.tok_idx_buf.size() * sizeof(int32_t));
        ggml_backend_tensor_set(tg.t_pos, tg.pos_data.data(), 0, tg.pos_data.size() * sizeof(int32_t));
        if (tg.t_kv_rows && !tg.kv_rows_data.empty()) {
            ggml_backend_tensor_set(tg.t_kv_rows, tg.kv_rows_data.data(), 0, tg.kv_rows_data.size() * sizeof(int64_t));
        }
        if (tg.t_mask && !tg.mask_data.empty()) {
            ggml_backend_tensor_set(tg.t_mask, tg.mask_data.data(), 0, tg.mask_data.size() * sizeof(ggml_fp16_t));
        }

        const ggml_status st = ggml_backend_graph_compute(backend, tg.gf);
        ggml_backend_synchronize(backend);
        if (st != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("ReverbTtsModel: target graph_compute failed");
        }

        if (tg.out_a_i32 && out_a_argmax) {
            out_a_argmax->resize(static_cast<size_t>(ggml_nelements(tg.out_a)));
            ggml_backend_tensor_get(tg.out_a, out_a_argmax->data(), 0, out_a_argmax->size() * sizeof(int32_t));
        } else {
            out_a_logits.resize(static_cast<size_t>(ggml_nelements(tg.out_a)));
            ggml_backend_tensor_get(tg.out_a, out_a_logits.data(), 0, out_a_logits.size() * sizeof(float));
        }
        if (out_b_logits && tg.out_b) {
            out_b_logits->resize(static_cast<size_t>(ggml_nelements(tg.out_b)));
            ggml_backend_tensor_get(tg.out_b, out_b_logits->data(), 0, out_b_logits->size() * sizeof(float));
        }
    }

    // OmniVoice unified graph builder supporting:
    //   - OMNI_COND:             full bidirectional [text, ref, target] (length P+F)
    //   - OMNI_UNCOND:           unpadded unconditional [target] (length F)
    //   - OMNI_PACKED_CFG:       bit-exact single-pass [text, ref, tgt_cond, tgt_uncond] (length P+2*F)
    //                            with block-diagonal F16 FlashAttn mask + GPU-side CFG soft_max
    //   - OMNI_TARGET_COND:      delayed-KV target-only [target] attending to [k_prefix(P), live(F)]
    //   - OMNI_TARGET_PACKED_CFG: delayed-KV single-pass [tgt_cond, tgt_uncond] (length 2*F) attending
    //                            to [k_prefix(P), live_cond(F), live_uncond(F)] with block-diagonal mask
    enum OmniGraphMode {
        OMNI_COND               = 0,
        OMNI_UNCOND             = 1,
        OMNI_PACKED_CFG         = 2,
        OMNI_TARGET_COND        = 3,
        OMNI_TARGET_PACKED_CFG  = 4,
        OMNI_TARGET_CACHED_CFG  = 5,
    };

    struct OmniGraph {
        std::vector<uint8_t>     ctx_buf;
        ggml_context *           ctx         = nullptr;
        ggml_cgraph *            gf          = nullptr;
        ggml_tensor *            t_text_emb  = nullptr; // [n_embd, n_text] F32 (full-bidir Cond/Packed)
        ggml_tensor *            t_ref_idx   = nullptr; // [n_cb * n_ref] I32
        ggml_tensor *            t_tgt_idx   = nullptr; // [n_cb * F] I32
        ggml_tensor *            t_pos       = nullptr; // [Nq] I32
        ggml_tensor *            t_kv_rows   = nullptr; // [Nq] I64 (fused RMS_NORM_MUL_ROPE_VIEW_SET_ROWS)
        ggml_tensor *            t_mask      = nullptr; // [Nkv, Nq_pad, 1, 1] F16 (packed CFG modes)
        ggml_tensor *            out_lp      = nullptr; // [mask, n_cb * F] prob or log_prob, or [n_cb * avocab, F]
        ggml_tensor *            out_argmax  = nullptr; // [n_cb * F] I32 (GPU argmax fast path)
        ggml_tensor *            out_maxp    = nullptr; // [1, n_cb * F, 1, 1] F32 (GPU max-prob fast path)
        int                      n_text      = 0;
        int                      n_ref       = 0;
        int                      F           = 0;
        OmniGraphMode            mode        = OMNI_COND;
        bool                     out_is_prob = false;   // true when out_lp / out_maxp holds softmax probs [0..1]
        std::vector<int32_t>     ref_idx_buf;
        std::vector<int32_t>     tgt_idx_buf;
        std::vector<int32_t>     pos_data;
        std::vector<int64_t>     kv_rows_data;
        std::vector<float>       text_emb_buf;
        std::vector<ggml_fp16_t> mask_data;

        ~OmniGraph() {
            if (ctx) ggml_free(ctx);
        }
    };

    std::unique_ptr<OmniGraph> build_omni_graph(
        std::span<const int32_t> text_ids,
        const VoiceProfile &     voice,
        int                      F,
        OmniGraphMode            mode,
        float                    g_scale          = 2.0f,
        bool                     export_prefix_kv = false,
        bool                     save_uncond_lp   = false,
        bool                     gpu_argmax_out   = false) {
        auto g = std::make_unique<OmniGraph>();
        g->mode = mode;
        const bool is_full_cond  = (mode == OMNI_COND || mode == OMNI_PACKED_CFG);
        const bool is_packed_cfg = (mode == OMNI_PACKED_CFG || mode == OMNI_TARGET_PACKED_CFG);
        const bool is_target_kv  = (mode == OMNI_TARGET_COND || mode == OMNI_TARGET_PACKED_CFG || mode == OMNI_TARGET_CACHED_CFG);
        g->n_text = (is_full_cond || is_target_kv) ? static_cast<int>(text_ids.size()) : 0;
        g->n_ref  = (is_full_cond || is_target_kv) ? voice.n_frames : 0;
        g->F      = F;
        const int P    = g->n_text + g->n_ref;
        const int Nq   = is_target_kv ? (is_packed_cfg ? 2 * F : F)
                                      : (mode == OMNI_UNCOND ? F : (is_packed_cfg ? P + 2 * F : P + F));
        const int Nkv  = is_target_kv ? (P + Nq) : Nq;
        const int n_cb = static_cast<int>(cfg.n_codebooks);
        const int avoc = static_cast<int>(cfg.audio_vocab);
        const int mask = static_cast<int>(cfg.audio_mask);
        const bool inpl     = use_kv_inplace();
        const bool use_rows = inpl && kv_row_layout && (buf_kv != nullptr) && (kv_cap >= Nkv) &&
                              (is_target_kv || is_full_cond);

        if (is_full_cond) {
            if (!dequantize_text_embd_host(text_ids, g->text_emb_buf)) {
                throw std::runtime_error("OmniVoice: host text_embd dequantization failed");
            }
            if (g->n_ref > 0) {
                g->ref_idx_buf.resize(static_cast<size_t>(n_cb) * static_cast<size_t>(g->n_ref));
                for (int c = 0; c < n_cb; ++c) {
                    const int32_t off = c * avoc;
                    for (int f = 0; f < g->n_ref; ++f) {
                        g->ref_idx_buf[static_cast<size_t>(c) * g->n_ref + f] =
                            off + voice.codes[static_cast<size_t>(c) * g->n_ref + f];
                    }
                }
            }
        }

        g->pos_data.resize(static_cast<size_t>(Nq));
        if (mode == OMNI_PACKED_CFG) {
            for (int i = 0; i < P + F; ++i) g->pos_data[static_cast<size_t>(i)] = i;
            for (int f = 0; f < F; ++f)     g->pos_data[static_cast<size_t>(P + F + f)] = f;
        } else if (mode == OMNI_TARGET_PACKED_CFG) {
            for (int f = 0; f < F; ++f) g->pos_data[static_cast<size_t>(f)]     = P + f;
            for (int f = 0; f < F; ++f) g->pos_data[static_cast<size_t>(F + f)] = f;
        } else if (mode == OMNI_TARGET_COND || mode == OMNI_TARGET_CACHED_CFG) {
            for (int f = 0; f < F; ++f) g->pos_data[static_cast<size_t>(f)] = P + f;
        } else {
            std::iota(g->pos_data.begin(), g->pos_data.end(), 0);
        }

        const size_t max_nodes = 4096;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        g->ctx_buf.resize(ctx_size);
        g->ctx = ggml_init({ctx_size, g->ctx_buf.data(), true});
        ggml_context * ctx = g->ctx;

        if (is_full_cond) {
            g->t_text_emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.n_embd, g->n_text);
            ggml_set_input(g->t_text_emb);
            if (g->n_ref > 0) {
                g->t_ref_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<int64_t>(n_cb) * g->n_ref);
                ggml_set_input(g->t_ref_idx);
            }
        }
        g->t_tgt_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<int64_t>(n_cb) * F);
        g->t_pos     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, Nq);
        ggml_set_input(g->t_tgt_idx);
        ggml_set_input(g->t_pos);
        if (use_rows) {
            g->t_kv_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, Nq);
            ggml_set_input(g->t_kv_rows);
            g->kv_rows_data.resize(static_cast<size_t>(Nq));
            const int64_t row_base = is_target_kv ? P : 0;
            for (int i = 0; i < Nq; ++i) g->kv_rows_data[static_cast<size_t>(i)] = row_base + i;
        }

        const int64_t Nq_pad = GGML_PAD(Nq, 64);
        if (is_packed_cfg) {
            g->t_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, Nkv, Nq_pad, 1, 1);
            ggml_set_input(g->t_mask);
            g->mask_data.resize(static_cast<size_t>(Nkv) * static_cast<size_t>(Nq_pad));
            const int cond_q_end = (mode == OMNI_PACKED_CFG) ? (P + F) : F;
            const int cond_k_end = P + F;
            std::vector<float> row_cond(static_cast<size_t>(Nkv), 0.0f);
            std::vector<float> row_unc(static_cast<size_t>(Nkv), 0.0f);
            std::vector<float> row_zero(static_cast<size_t>(Nkv), 0.0f);
            for (int c = cond_k_end; c < Nkv; ++c) row_cond[static_cast<size_t>(c)] = -INFINITY;
            for (int c = 0; c < cond_k_end; ++c)   row_unc[static_cast<size_t>(c)]  = -INFINITY;
            std::vector<ggml_fp16_t> f16_cond(static_cast<size_t>(Nkv));
            std::vector<ggml_fp16_t> f16_unc(static_cast<size_t>(Nkv));
            std::vector<ggml_fp16_t> f16_zero(static_cast<size_t>(Nkv));
            ggml_fp32_to_fp16_row(row_cond.data(), f16_cond.data(), Nkv);
            ggml_fp32_to_fp16_row(row_unc.data(),  f16_unc.data(),  Nkv);
            ggml_fp32_to_fp16_row(row_zero.data(), f16_zero.data(), Nkv);
            for (int64_t r = 0; r < Nq_pad; ++r) {
                const ggml_fp16_t * src = (r < cond_q_end) ? f16_cond.data()
                                        : (r < Nq)         ? f16_unc.data()
                                                           : f16_zero.data();
                std::memcpy(g->mask_data.data() + static_cast<size_t>(r) * Nkv,
                            src, static_cast<size_t>(Nkv) * sizeof(ggml_fp16_t));
            }
        }

        ggml_tensor * tgt_emb = sum_audio_embeddings(ctx, audio_embd, g->t_tgt_idx, cfg.n_embd, F, n_cb);
        ggml_tensor * h = tgt_emb;
        if (is_full_cond) {
            ggml_tensor * pref = g->t_text_emb;
            if (g->n_ref > 0) {
                ggml_tensor * ref_emb = sum_audio_embeddings(ctx, audio_embd, g->t_ref_idx, cfg.n_embd, g->n_ref, n_cb);
                pref = ggml_concat(ctx, pref, ref_emb, 1);
            }
            h = ggml_concat(ctx, pref, tgt_emb, 1); // [n_embd, P + F]
            if (mode == OMNI_PACKED_CFG) {
                h = ggml_concat(ctx, h, tgt_emb, 1); // [n_embd, P + 2*F]
            }
        } else if (mode == OMNI_TARGET_PACKED_CFG) {
            h = ggml_concat(ctx, tgt_emb, tgt_emb, 1); // [n_embd, 2*F]
        }

        const float   scale  = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const int64_t q_dim  = static_cast<int64_t>(cfg.head_dim) * cfg.n_head;
        const int64_t kv_dim = static_cast<int64_t>(cfg.head_dim) * cfg.n_head_kv;
        g->gf = ggml_new_graph_custom(ctx, max_nodes, false);

        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            const auto & lw = layers[l];
            ggml_tensor * norm = ggml_mul(ctx, ggml_rms_norm(ctx, h, cfg.rms_eps), lw.attn_norm);

            ggml_tensor * q    = nullptr;
            ggml_tensor * k    = nullptr;
            ggml_tensor * v    = nullptr;
            ggml_tensor * v_2d = nullptr;
            if (lw.attn_qkv) {
                ggml_tensor * qkv = ggml_mul_mat(ctx, lw.attn_qkv, norm);
                q    = ggml_view_3d(ctx, qkv, cfg.head_dim, cfg.n_head,    Nq, cfg.head_dim * sizeof(float), qkv->nb[1], 0);
                k    = ggml_view_3d(ctx, qkv, cfg.head_dim, cfg.n_head_kv, Nq, cfg.head_dim * sizeof(float), qkv->nb[1], static_cast<size_t>(q_dim) * sizeof(float));
                v    = ggml_view_3d(ctx, qkv, cfg.head_dim, cfg.n_head_kv, Nq, cfg.head_dim * sizeof(float), qkv->nb[1], static_cast<size_t>(q_dim + kv_dim) * sizeof(float));
                v_2d = ggml_view_2d(ctx, qkv, kv_dim, Nq, qkv->nb[1], static_cast<size_t>(q_dim + kv_dim) * sizeof(float));
            } else {
                q    = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.attn_q, norm), cfg.head_dim, cfg.n_head,    Nq);
                k    = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.attn_k, norm), cfg.head_dim, cfg.n_head_kv, Nq);
                v_2d = ggml_mul_mat(ctx, lw.attn_v, norm);
                v    = ggml_reshape_3d(ctx, v_2d, cfg.head_dim, cfg.n_head_kv, Nq);
            }

            k = ggml_mul(ctx, ggml_rms_norm(ctx, k, cfg.rms_eps), lw.attn_k_norm);
            k = ggml_rope_ext(ctx, k, g->t_pos, nullptr, cfg.head_dim, GGML_ROPE_TYPE_NEOX, 0, cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * ao = nullptr;
            if (use_rows) {
                // Fuses RMS_NORM + MUL + ROPE + VIEW + SET_ROWS directly into k_prefix[l] F16!
                // On full-cond steps, [0..P-1] is written in-place with ZERO extra export_prefix_kv copies!
                ggml_tensor * k_v2d = ggml_view_2d(ctx, k, kv_dim, Nq, static_cast<size_t>(kv_dim) * sizeof(float), 0);
                ggml_tensor * set_k = ggml_set_rows(ctx, k_prefix[l], k_v2d, g->t_kv_rows);
                ggml_build_forward_expand(g->gf, set_k);
                ggml_tensor * set_v = ggml_set_rows(ctx, v_prefix[l], v_2d, g->t_kv_rows);
                ggml_build_forward_expand(g->gf, set_v);

                q = ggml_mul(ctx, ggml_rms_norm(ctx, q, cfg.rms_eps), lw.attn_q_norm);
                q = ggml_rope_ext(ctx, q, g->t_pos, nullptr, cfg.head_dim, GGML_ROPE_TYPE_NEOX, 0, cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                ggml_tensor * qp    = ggml_permute(ctx, q, 0, 2, 1, 3);
                ggml_tensor * k_all = ggml_permute(ctx, ggml_view_3d(ctx, set_k, cfg.head_dim, cfg.n_head_kv, Nkv,
                                                                     cfg.head_dim * sizeof(ggml_fp16_t), k_prefix[l]->nb[1], 0), 0, 2, 1, 3);
                ggml_tensor * v_all = ggml_permute(ctx, ggml_view_3d(ctx, set_v, cfg.head_dim, cfg.n_head_kv, Nkv,
                                                                     cfg.head_dim * sizeof(ggml_fp16_t), v_prefix[l]->nb[1], 0), 0, 2, 1, 3);
                ao = ggml_flash_attn_ext(ctx, qp, k_all, v_all, g->t_mask, scale, 0.0f, 0.0f);
                ggml_build_forward_expand(g->gf, ao);
            } else {
                q = ggml_mul(ctx, ggml_rms_norm(ctx, q, cfg.rms_eps), lw.attn_q_norm);
                q = ggml_rope_ext(ctx, q, g->t_pos, nullptr, cfg.head_dim, GGML_ROPE_TYPE_NEOX, 0, cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3); // [D, Nq, Hq] F32

                if (is_target_kv) {
                    if (inpl) {
                        const size_t off_k = static_cast<size_t>(P) * k_prefix[l]->nb[1];
                        const size_t off_v = static_cast<size_t>(P) * v_prefix[l]->nb[1];
                        ggml_tensor * k_tgt_view = ggml_view_3d(ctx, k_prefix[l], cfg.head_dim, Nq, cfg.n_head_kv, k_prefix[l]->nb[1], k_prefix[l]->nb[2], off_k);
                        ggml_tensor * v_tgt_view = ggml_view_3d(ctx, v_prefix[l], cfg.head_dim, Nq, cfg.n_head_kv, v_prefix[l]->nb[1], v_prefix[l]->nb[2], off_v);
                        ggml_tensor * cpy_k = ggml_cpy(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), k_tgt_view);
                        ggml_tensor * cpy_v = ggml_cpy(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), v_tgt_view);
                        ggml_build_forward_expand(g->gf, cpy_k);
                        ggml_build_forward_expand(g->gf, cpy_v);

                        ggml_tensor * k_all = ggml_view_3d(ctx, k_prefix[l], cfg.head_dim, Nkv, cfg.n_head_kv, k_prefix[l]->nb[1], k_prefix[l]->nb[2], 0);
                        ggml_tensor * v_all = ggml_view_3d(ctx, v_prefix[l], cfg.head_dim, Nkv, cfg.n_head_kv, v_prefix[l]->nb[1], v_prefix[l]->nb[2], 0);
                        ao = ggml_flash_attn_ext(ctx, qp, k_all, v_all, g->t_mask, scale, 0.0f, 0.0f);
                        ggml_build_forward_expand(g->gf, ao);
                    } else {
                        ggml_tensor * kp = ggml_cpy(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), ggml_new_tensor_3d(ctx, GGML_TYPE_F16, cfg.head_dim, Nq, cfg.n_head_kv));
                        ggml_tensor * vp = ggml_cpy(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), ggml_new_tensor_3d(ctx, GGML_TYPE_F16, cfg.head_dim, Nq, cfg.n_head_kv));
                        ggml_tensor * k_all = ggml_concat(ctx, k_prefix[l], kp, 1);
                        ggml_tensor * v_all = ggml_concat(ctx, v_prefix[l], vp, 1);
                        ao = ggml_flash_attn_ext(ctx, qp, k_all, v_all, g->t_mask, scale, 0.0f, 0.0f);
                    }
                } else {
                    // Single CPY kernel performs permute + contiguous + F32->F16 cast in one pass (saves 56 CONT + 56 CAST!)
                    ggml_tensor * kp = ggml_cpy(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), ggml_new_tensor_3d(ctx, GGML_TYPE_F16, cfg.head_dim, Nq, cfg.n_head_kv));
                    ggml_tensor * vp = ggml_cpy(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), ggml_new_tensor_3d(ctx, GGML_TYPE_F16, cfg.head_dim, Nq, cfg.n_head_kv));
                    if (export_prefix_kv && is_full_cond && P > 0) {
                        ggml_tensor * k_src = ggml_view_3d(ctx, kp, cfg.head_dim, P, cfg.n_head_kv, kp->nb[1], kp->nb[2], 0);
                        ggml_tensor * v_src = ggml_view_3d(ctx, vp, cfg.head_dim, P, cfg.n_head_kv, vp->nb[1], vp->nb[2], 0);
                        ggml_tensor * k_dst = (kv_cap == P)
                            ? k_prefix[l]
                            : ggml_view_3d(ctx, k_prefix[l], cfg.head_dim, P, cfg.n_head_kv, k_prefix[l]->nb[1], k_prefix[l]->nb[2], 0);
                        ggml_tensor * v_dst = (kv_cap == P)
                            ? v_prefix[l]
                            : ggml_view_3d(ctx, v_prefix[l], cfg.head_dim, P, cfg.n_head_kv, v_prefix[l]->nb[1], v_prefix[l]->nb[2], 0);
                        ggml_build_forward_expand(g->gf, ggml_cpy(ctx, k_src, k_dst));
                        ggml_build_forward_expand(g->gf, ggml_cpy(ctx, v_src, v_dst));
                    }
                    ao = ggml_flash_attn_ext(ctx, qp, kp, vp, g->t_mask, scale, 0.0f, 0.0f);
                }
            }

            ao = ggml_reshape_2d(ctx, ao, cfg.head_dim * cfg.n_head, Nq);
            h  = ggml_add(ctx, h, ggml_mul_mat(ctx, lw.attn_output, ao));
            h  = apply_qwen3_ffn(ctx, h, lw, cfg.rms_eps);
        }

        const bool gpu_sm     = heads_compacted && use_gpu_sampler();
        const bool do_gpu_arg = gpu_sm && gpu_argmax_out && use_omni_gpu_argmax() && (mode != OMNI_UNCOND);
        const int64_t n_slots = static_cast<int64_t>(n_cb) * F;
        ggml_tensor * probs   = nullptr;

        if (is_packed_cfg) {
            // Exact algebraic CFG identity: softmax(lp_c + g*(lp_c - lp_u)) == softmax(lg_c + g*(lg_c - lg_u))
            // (per-slot logsumexp constants cancel identically inside softmax, eliminating 2*n_slots SOFT_MAX + CLAMP + LOG!)
            ggml_tensor * h_both = is_full_cond
                ? ggml_cont(ctx, ggml_view_2d(ctx, h, cfg.n_embd, 2 * F, h->nb[1], static_cast<size_t>(P) * h->nb[1]))
                : h;
            h_both = ggml_mul(ctx, ggml_rms_norm(ctx, h_both, cfg.rms_eps), output_norm);
            ggml_tensor * lg    = ggml_mul_mat(ctx, audio_heads_all, h_both); // [8 * mask, 2 * F]
            ggml_tensor * lg_2d = ggml_reshape_2d(ctx, lg, mask, 2 * n_slots);
            ggml_tensor * lg_c  = ggml_view_2d(ctx, lg_2d, mask, n_slots, lg_2d->nb[1], 0);
            ggml_tensor * lg_u  = ggml_view_2d(ctx, lg_2d, mask, n_slots, lg_2d->nb[1], static_cast<size_t>(n_slots) * lg_2d->nb[1]);
            if (save_uncond_lp && t_uncond_lp != nullptr) {
                ggml_tensor * u_dst = ggml_view_2d(ctx, t_uncond_lp, mask, n_slots, t_uncond_lp->nb[1], 0);
                ggml_build_forward_expand(g->gf, ggml_cpy(ctx, lg_u, u_dst));
            }
            ggml_tensor * guided = ggml_add(ctx, lg_c, ggml_scale(ctx, ggml_sub(ctx, lg_c, lg_u), g_scale));
            probs          = ggml_soft_max(ctx, guided); // [mask, n_cb * F] exact guided probabilities
            g->out_is_prob = true;
        } else if (mode == OMNI_TARGET_CACHED_CFG && gpu_sm && t_uncond_lp != nullptr) {
            // Delayed-KV single-target Cond pass reusing GPU-cached Uncond logits (2x faster CFG step, exact identity!)
            ggml_tensor * h_tgt  = ggml_mul(ctx, ggml_rms_norm(ctx, h, cfg.rms_eps), output_norm);
            ggml_tensor * lg     = ggml_mul_mat(ctx, audio_heads_all, h_tgt); // [8 * mask, F]
            ggml_tensor * lg_c   = ggml_reshape_2d(ctx, lg, mask, n_slots);
            ggml_tensor * lg_u   = ggml_view_2d(ctx, t_uncond_lp, mask, n_slots, t_uncond_lp->nb[1], 0);
            ggml_tensor * guided = ggml_add(ctx, lg_c, ggml_scale(ctx, ggml_sub(ctx, lg_c, lg_u), g_scale));
            probs          = ggml_soft_max(ctx, guided);
            g->out_is_prob = true;
        } else {
            ggml_tensor * h_tgt = (is_full_cond && P > 0)
                ? ggml_cont(ctx, ggml_view_2d(ctx, h, cfg.n_embd, F, h->nb[1], static_cast<size_t>(P) * h->nb[1]))
                : h;
            h_tgt = ggml_mul(ctx, ggml_rms_norm(ctx, h_tgt, cfg.rms_eps), output_norm);
            if (gpu_sm) {
                ggml_tensor * lg = ggml_mul_mat(ctx, audio_heads_all, h_tgt); // [8 * mask, F]
                ggml_tensor * sm = ggml_soft_max(ctx, ggml_reshape_2d(ctx, lg, mask, n_slots));
                if (mode == OMNI_UNCOND) {
                    g->out_lp      = ggml_log(ctx, ggml_clamp(ctx, sm, 1e-30f, 1.0f));
                    g->out_is_prob = false;
                } else {
                    probs          = sm;
                    g->out_is_prob = true;
                }
            } else {
                g->out_lp      = ggml_mul_mat(ctx, audio_heads_all, h_tgt);
                g->out_is_prob = false;
            }
        }

        if (do_gpu_arg && probs != nullptr) {
            // Compute exact argmax [n_slots] I32 + subgroup max-prob [1, n_slots] F32 on GPU (5.7 KB vs 2.9 MB!)
            g->out_argmax = ggml_argmax(ctx, probs);
            g->out_maxp   = ggml_pool_2d(ctx, ggml_reshape_4d(ctx, probs, mask, n_slots, 1, 1),
                                         GGML_OP_POOL_MAX, mask, 1, mask, 1, 0, 0);
            ggml_set_output(g->out_argmax);
            ggml_set_output(g->out_maxp);
            ggml_build_forward_expand(g->gf, g->out_argmax);
            ggml_build_forward_expand(g->gf, g->out_maxp);
        } else {
            if (!g->out_lp) g->out_lp = probs;
            ggml_set_output(g->out_lp);
            ggml_build_forward_expand(g->gf, g->out_lp);
        }
        return g;
    }

    void run_omni_graph(
        OmniGraph &              g,
        std::span<const int32_t> tokens_8xF,
        std::vector<float> &     out_lp,
        bool                     realloc_graph = true,
        std::vector<int32_t> *   out_argmax    = nullptr,
        std::vector<float> *     out_maxp      = nullptr) {
        if (realloc_graph && !ggml_gallocr_alloc_graph(allocr, g.gf)) {
            throw std::runtime_error("OmniVoice: gallocr_alloc_graph failed");
        }
        const int n_cb = static_cast<int>(cfg.n_codebooks);
        const int avoc = static_cast<int>(cfg.audio_vocab);
        g.tgt_idx_buf.resize(static_cast<size_t>(n_cb) * static_cast<size_t>(g.F));
        for (int c = 0; c < n_cb; ++c) {
            const int32_t off = c * avoc;
            for (int f = 0; f < g.F; ++f) {
                g.tgt_idx_buf[static_cast<size_t>(c) * g.F + f] = off + tokens_8xF[static_cast<size_t>(c) * g.F + f];
            }
        }
        if (g.t_text_emb) {
            ggml_backend_tensor_set(g.t_text_emb, g.text_emb_buf.data(), 0, g.text_emb_buf.size() * sizeof(float));
        }
        if (g.t_ref_idx) {
            ggml_backend_tensor_set(g.t_ref_idx, g.ref_idx_buf.data(), 0, g.ref_idx_buf.size() * sizeof(int32_t));
        }
        if (g.t_mask && !g.mask_data.empty()) {
            ggml_backend_tensor_set(g.t_mask, g.mask_data.data(), 0, g.mask_data.size() * sizeof(ggml_fp16_t));
        }
        if (g.t_kv_rows && !g.kv_rows_data.empty()) {
            ggml_backend_tensor_set(g.t_kv_rows, g.kv_rows_data.data(), 0, g.kv_rows_data.size() * sizeof(int64_t));
        }
        ggml_backend_tensor_set(g.t_tgt_idx, g.tgt_idx_buf.data(), 0, g.tgt_idx_buf.size() * sizeof(int32_t));
        ggml_backend_tensor_set(g.t_pos, g.pos_data.data(), 0, g.pos_data.size() * sizeof(int32_t));

        const ggml_status st = ggml_backend_graph_compute(backend, g.gf);
        ggml_backend_synchronize(backend);
        if (st != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("OmniVoice: graph_compute failed");
        }
        if (g.out_argmax && g.out_maxp && out_argmax && out_maxp) {
            out_argmax->resize(static_cast<size_t>(ggml_nelements(g.out_argmax)));
            out_maxp->resize(static_cast<size_t>(ggml_nelements(g.out_maxp)));
            ggml_backend_tensor_get(g.out_argmax, out_argmax->data(), 0, out_argmax->size() * sizeof(int32_t));
            ggml_backend_tensor_get(g.out_maxp,   out_maxp->data(),   0, out_maxp->size()   * sizeof(float));
        } else {
            out_lp.resize(static_cast<size_t>(ggml_nelements(g.out_lp)));
            ggml_backend_tensor_get(g.out_lp, out_lp.data(), 0, out_lp.size() * sizeof(float));
        }
    }
};

ReverbTtsModel::ReverbTtsModel() : impl_(std::make_unique<Impl>()) {}
ReverbTtsModel::~ReverbTtsModel() = default;
ReverbTtsModel::ReverbTtsModel(ReverbTtsModel &&) noexcept = default;
ReverbTtsModel & ReverbTtsModel::operator=(ReverbTtsModel &&) noexcept = default;

bool ReverbTtsModel::is_loaded() const noexcept {
    return impl_ && impl_->backend != nullptr && impl_->buf_weights != nullptr;
}

void ReverbTtsModel::unload() {
    if (impl_) impl_->reset();
}

const ReverbModelConfig & ReverbTtsModel::config() const noexcept { return impl_->cfg; }
const BpeTokenizer & ReverbTtsModel::tokenizer() const noexcept { return impl_->tokenizer; }
const std::string & ReverbTtsModel::backend_name() const noexcept { return impl_->backend_name_str; }
void * ReverbTtsModel::raw_backend() const noexcept { return impl_ ? static_cast<void *>(impl_->backend) : nullptr; }
void * ReverbTtsModel::raw_allocr() const noexcept { return impl_ ? static_cast<void *>(impl_->allocr) : nullptr; }
void ReverbTtsModel::set_shared_allocr(void * allocr) noexcept {
    if (impl_ && !impl_->owns_allocr) {
        impl_->allocr = static_cast<ggml_gallocr_t>(allocr);
    }
}

void * create_shared_gpu_backend(bool use_gpu, int gpu_device, int cpu_threads, std::string * name_out) {
    ggml_backend_t b = nullptr;
#ifdef LLAMA_VOICE_USE_CUDA
    if (use_gpu) {
        try {
            if (ggml_backend_cuda_get_device_count() > gpu_device) {
                b = ggml_backend_cuda_init(gpu_device);
            }
        } catch (...) {
            b = nullptr;
        }
    }
#endif
#ifdef LLAMA_VOICE_USE_VULKAN
    if (!b && use_gpu) {
        try {
            if (ggml_backend_vk_reg() && ggml_backend_vk_get_device_count() > gpu_device) {
                b = ggml_backend_vk_init(static_cast<size_t>(gpu_device));
            }
        } catch (...) {
            b = nullptr;
        }
    }
#endif
#ifdef LLAMA_VOICE_USE_METAL
    if (!b && use_gpu) {
        ggml_backend_t mtl = ggml_backend_metal_init();
        if (mtl && ggml_backend_metal_supports_family(mtl, 7)) b = mtl;
        else if (mtl) ggml_backend_free(mtl);
    }
#endif
    if (!b) {
        b = ggml_backend_cpu_init();
        if (b) ggml_backend_cpu_set_n_threads(b, cpu_threads);
    }
    if (b && name_out) {
        *name_out = ggml_backend_name(b);
    }
    return static_cast<void *>(b);
}

void free_shared_gpu_backend(void * backend) {
    if (backend) {
        ggml_backend_free(static_cast<ggml_backend_t>(backend));
    }
}

void * create_shared_gpu_allocr(void * backend) {
    if (!backend) return nullptr;
    ggml_backend_t b = static_cast<ggml_backend_t>(backend);
    return static_cast<void *>(ggml_gallocr_new(ggml_backend_get_default_buffer_type(b)));
}

void free_shared_gpu_allocr(void * allocr) {
    if (allocr) {
        ggml_gallocr_free(static_cast<ggml_gallocr_t>(allocr));
    }
}

size_t shared_gpu_allocr_bytes(void * allocr) {
    if (!allocr) return 0;
    return ggml_gallocr_get_buffer_size(static_cast<ggml_gallocr_t>(allocr), 0);
}

bool shared_gpu_backend_memory(void * backend, uint64_t * free_bytes, uint64_t * total_bytes) {
    if (free_bytes) *free_bytes = 0;
    if (total_bytes) *total_bytes = 0;
    if (!backend) return false;
    ggml_backend_dev_t dev = ggml_backend_get_device(static_cast<ggml_backend_t>(backend));
    if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) return false;
    size_t f = 0, t = 0;
    ggml_backend_dev_memory(dev, &f, &t);
    if (free_bytes) *free_bytes = static_cast<uint64_t>(f);
    if (total_bytes) *total_bytes = static_cast<uint64_t>(t);
    return t > 0;
}

bool pulse_shared_gpu_keepalive(void * backend) {
    if (!backend) return false;
    ggml_backend_t b = static_cast<ggml_backend_t>(backend);
    constexpr int64_t kN = 256;
    const size_t csz = ggml_tensor_overhead() * 8u + ggml_graph_overhead_custom(8u, false) + 4096u;
    std::vector<uint8_t> mem(csz);
    ggml_context * ctx = ggml_init({csz, mem.data(), true});
    if (!ctx) return false;
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kN);
    ggml_tensor * y = ggml_add(ctx, a, a);
    ggml_set_input(a);
    ggml_set_output(y);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 8u, false);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, b);
    if (!buf) {
        ggml_free(ctx);
        return false;
    }
    const ggml_status st = ggml_backend_graph_compute(b, gf);
    ggml_backend_synchronize(b);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return st == GGML_STATUS_SUCCESS;
}

bool ReverbTtsModel::load(const std::string & gguf_path, ReverbLoadOptions opts, std::string * err) {
    impl_->reset();

    if (opts.shared_backend) {
        impl_->backend      = static_cast<ggml_backend_t>(opts.shared_backend);
        impl_->owns_backend = false;
    } else {
        impl_->backend      = static_cast<ggml_backend_t>(create_shared_gpu_backend(opts.use_vulkan, opts.gpu_device, opts.cpu_threads));
        impl_->owns_backend = true;
    }
    if (!impl_->backend) {
        if (err) *err = "Failed to initialize ggml backend for ReverbTtsModel";
        return false;
    }
    impl_->backend_name_str = ggml_backend_name(impl_->backend);

    ggml_context * ctx_meta = nullptr;
    gguf_init_params gparams{true, &ctx_meta};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gparams);
    if (!gctx || !ctx_meta) {
        if (err) *err = "Failed to open Reverb GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        impl_->reset();
        return false;
    }
    impl_->ctx_weights = ctx_meta;

    impl_->cfg.n_layers     = kv_u32(gctx, "reverb_tts.block_count", 24);
    impl_->cfg.n_embd       = kv_u32(gctx, "reverb_tts.embedding_length", 1024);
    impl_->cfg.embd_rank    = kv_u32(gctx, "reverb_tts.embedding_rank", 256);
    impl_->cfg.n_ff         = kv_u32(gctx, "reverb_tts.feed_forward_length", 2048);
    impl_->cfg.n_head       = kv_u32(gctx, "reverb_tts.attention.head_count", 12);
    impl_->cfg.n_head_kv    = kv_u32(gctx, "reverb_tts.attention.head_count_kv", 6);
    impl_->cfg.head_dim     = kv_u32(gctx, "reverb_tts.attention.key_length", 128);
    impl_->cfg.rms_eps      = kv_f32(gctx, "reverb_tts.attention.layer_norm_rms_epsilon", 1e-6f);
    impl_->cfg.rope_theta   = kv_f32(gctx, "reverb_tts.rope.freq_base", 1000000.0f);
    impl_->cfg.vocab_size   = kv_u32(gctx, "reverb_tts.vocab_size", 62035);
    impl_->cfg.n_codebooks  = kv_u32(gctx, "reverb_tts.num_audio_codebooks", 8);
    impl_->cfg.audio_vocab  = kv_u32(gctx, "reverb_tts.audio_vocab_size", 1025);
    impl_->cfg.audio_mask   = kv_u32(gctx, "reverb_tts.audio_mask_id", 1024);
    impl_->cfg.is_omnivoice = kv_bool(gctx, "reverb_tts.is_omnivoice", false);

    if (!impl_->tokenizer.load_from_gguf(gctx, err)) {
        gguf_free(gctx);
        impl_->reset();
        return false;
    }

    // Zero-VRAM host mmap for large unfactorized text_embd.table (embd_rank == 0, e.g. OmniVoice 151,676 rows).
    const bool host_mmap_text_embd = (impl_->cfg.embd_rank == 0);
    if (host_mmap_text_embd) {
        if (!impl_->text_embd_mmap.open(gguf_path, err)) {
            gguf_free(gctx);
            impl_->reset();
            return false;
        }
        const int64_t tid = gguf_find_tensor(gctx, "text_embd.table");
        ggml_tensor * tt  = ggml_get_tensor(ctx_meta, "text_embd.table");
        if (tid < 0 || !tt) {
            if (err) *err = "Missing text_embd.table in unfactorized TTS GGUF";
            gguf_free(gctx);
            impl_->reset();
            return false;
        }
        impl_->text_embd_file_off  = gguf_get_data_offset(gctx) + gguf_get_tensor_offset(gctx, tid);
        impl_->text_embd_host_type = tt->type;
        impl_->text_embd_row_bytes = tt->nb[1];
        impl_->text_embd_n_vocab   = tt->ne[1];
    }

    // Compact active audio heads [0..mask-1] per codebook (strip unused mask row 1024 -> exact power-of-2 m=2048/4096/8192)
    impl_->heads_compacted = false;
    auto head_cb_count = [&](const char * name) -> int {
        if (std::strcmp(name, "audio_heads.cb01.weight") == 0) return 2;
        if (std::strcmp(name, "audio_heads.cb23.weight") == 0) return 2;
        if (std::strcmp(name, "audio_heads.cb47.weight") == 0) return 4;
        if (std::strcmp(name, "audio_heads.all.weight") == 0)  return static_cast<int>(impl_->cfg.n_codebooks);
        return 0;
    };
    if (Impl::use_gpu_sampler() && impl_->cfg.audio_vocab > impl_->cfg.audio_mask) {
        if (impl_->cfg.is_omnivoice) {
            ggml_tensor * ht = ggml_get_tensor(ctx_meta, "audio_heads.all.weight");
            const int ncb = head_cb_count("audio_heads.all.weight");
            if (ht && ht->ne[1] == static_cast<int64_t>(ncb) * impl_->cfg.audio_vocab) {
                ht->ne[1] = static_cast<int64_t>(ncb) * impl_->cfg.audio_mask;
                ht->nb[2] = ht->nb[1] * static_cast<size_t>(ht->ne[1]);
                ht->nb[3] = ht->nb[2];
                impl_->heads_compacted = true;
            }
        } else {
            bool all_ok = true;
            for (const char * hname : {"audio_heads.cb01.weight", "audio_heads.cb23.weight", "audio_heads.cb47.weight"}) {
                ggml_tensor * ht = ggml_get_tensor(ctx_meta, hname);
                const int ncb = head_cb_count(hname);
                if (!ht || ht->ne[1] != static_cast<int64_t>(ncb) * impl_->cfg.audio_vocab) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) {
                for (const char * hname : {"audio_heads.cb01.weight", "audio_heads.cb23.weight", "audio_heads.cb47.weight"}) {
                    ggml_tensor * ht = ggml_get_tensor(ctx_meta, hname);
                    const int ncb = head_cb_count(hname);
                    ht->ne[1] = static_cast<int64_t>(ncb) * impl_->cfg.audio_mask;
                    ht->nb[2] = ht->nb[1] * static_cast<size_t>(ht->ne[1]);
                    ht->nb[3] = ht->nb[2];
                }
                impl_->heads_compacted = true;
            }
        }
    }

    // Load-time zero-extra-VRAM raw-byte fusion of (attn_q|k|v -> attn_qkv) and (ffn_gate|up -> ffn_gate_up).
    // Works across all GGUF quant types (F16, Q8_0, Q5_0, Q5_K, Q6_K, Q4_K) with 0 extra bytes and 100% exact weights!
    struct FusedSlice {
        ggml_tensor * dst    = nullptr;
        size_t        offset = 0;
        size_t        nbytes = 0;
    };
    std::unordered_map<std::string, FusedSlice> fused_map;
    impl_->qkv_fused = false;
    impl_->ffn_fused = false;

    if (Impl::use_fused_proj()) {
        bool can_fuse_qkv = true;
        bool can_fuse_ffn = true;
        bool ffn_is_quant = true;
        bool ffn_cm1_gu_ok = true;
        for (uint32_t l = 0; l < impl_->cfg.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l);
            ggml_tensor * q  = ggml_get_tensor(ctx_meta, (p + ".attn_q.weight").c_str());
            ggml_tensor * k  = ggml_get_tensor(ctx_meta, (p + ".attn_k.weight").c_str());
            ggml_tensor * v  = ggml_get_tensor(ctx_meta, (p + ".attn_v.weight").c_str());
            ggml_tensor * g  = ggml_get_tensor(ctx_meta, (p + ".ffn_gate.weight").c_str());
            ggml_tensor * u  = ggml_get_tensor(ctx_meta, (p + ".ffn_up.weight").c_str());
            if (!q || !k || !v ||
                q->type != k->type || q->type != v->type ||
                q->ne[0] != k->ne[0] || q->ne[0] != v->ne[0] ||
                ggml_n_dims(q) != 2) {
                can_fuse_qkv = false;
            }
            if (!g || !u || g->type != u->type || g->ne[0] != u->ne[0] || ggml_n_dims(g) != 2) {
                can_fuse_ffn = false;
                ffn_is_quant = false;
                ffn_cm1_gu_ok = false;
            } else if (!ggml_is_quantized(g->type)) {
                ffn_is_quant = false;
                ffn_cm1_gu_ok = false;
            } else if (g->type == GGML_TYPE_Q5_K || g->type == GGML_TYPE_Q6_K) {
                // Q5_K/Q6_K do not have wide-BN INT8-CM1 MUL_MAT_GATE_UP_SWIGLU shaders -> keep concatenated gate_up
                ffn_cm1_gu_ok = false;
            }
        }
        const bool is_vk = impl_->backend_name_str.rfind("Vulkan", 0) == 0;
        const bool keep_sep_gu_for_vk = is_vk && ffn_is_quant &&
            (!impl_->cfg.is_omnivoice || ffn_cm1_gu_ok) &&
            Impl::use_vk_fused_gu(impl_->cfg.is_omnivoice);
        const bool do_fuse_ffn = can_fuse_ffn && !keep_sep_gu_for_vk;

        if (can_fuse_qkv || do_fuse_ffn || host_mmap_text_embd) {
            const int64_t n_t_total = gguf_get_n_tensors(gctx);
            const size_t fused_ctx_bytes = ggml_tensor_overhead() * static_cast<size_t>(n_t_total + impl_->cfg.n_layers * 2 + 16);
            ggml_context * ctx_fused = ggml_init({fused_ctx_bytes, nullptr, true});
            if (ctx_fused) {
                for (uint32_t l = 0; l < impl_->cfg.n_layers; ++l) {
                    const std::string p = "blk." + std::to_string(l);
                    if (can_fuse_qkv) {
                        ggml_tensor * q = ggml_get_tensor(ctx_meta, (p + ".attn_q.weight").c_str());
                        ggml_tensor * k = ggml_get_tensor(ctx_meta, (p + ".attn_k.weight").c_str());
                        ggml_tensor * v = ggml_get_tensor(ctx_meta, (p + ".attn_v.weight").c_str());

                        ggml_tensor * qkv = ggml_new_tensor_2d(ctx_fused, q->type, q->ne[0], q->ne[1] + k->ne[1] + v->ne[1]);
                        ggml_set_name(qkv, (p + ".attn_qkv.weight").c_str());
                        const size_t qb = ggml_nbytes(q), kb = ggml_nbytes(k), vb = ggml_nbytes(v);
                        fused_map[p + ".attn_q.weight"] = {qkv, 0,       qb};
                        fused_map[p + ".attn_k.weight"] = {qkv, qb,      kb};
                        fused_map[p + ".attn_v.weight"] = {qkv, qb + kb, vb};
                    }
                    if (do_fuse_ffn) {
                        ggml_tensor * g = ggml_get_tensor(ctx_meta, (p + ".ffn_gate.weight").c_str());
                        ggml_tensor * u = ggml_get_tensor(ctx_meta, (p + ".ffn_up.weight").c_str());

                        ggml_tensor * gu = ggml_new_tensor_2d(ctx_fused, g->type, g->ne[0], g->ne[1] + u->ne[1]);
                        ggml_set_name(gu, (p + ".ffn_gate_up.weight").c_str());
                        const size_t gb = ggml_nbytes(g), ub = ggml_nbytes(u);
                        fused_map[p + ".ffn_gate.weight"] = {gu, 0,  gb};
                        fused_map[p + ".ffn_up.weight"]   = {gu, gb, ub};
                    }
                }
                for (int64_t i = 0; i < n_t_total; ++i) {
                    const char * name = gguf_get_tensor_name(gctx, i);
                    if (host_mmap_text_embd && std::strcmp(name, "text_embd.table") == 0) continue;
                    if (fused_map.count(name)) continue;
                    ggml_tensor * orig = ggml_get_tensor(ctx_meta, name);
                    if (!orig) continue;
                    ggml_tensor * nt = ggml_new_tensor(ctx_fused, orig->type, ggml_n_dims(orig), orig->ne);
                    ggml_set_name(nt, name);
                }
                ggml_free(ctx_meta);
                ctx_meta = ctx_fused;
                impl_->ctx_weights = ctx_fused;
                impl_->qkv_fused   = can_fuse_qkv;
                impl_->ffn_fused   = do_fuse_ffn;
            }
        }
    } else if (host_mmap_text_embd) {
        const int64_t n_t_total = gguf_get_n_tensors(gctx);
        const size_t gpu_ctx_bytes = ggml_tensor_overhead() * static_cast<size_t>(n_t_total + 16);
        ggml_context * ctx_gpu = ggml_init({gpu_ctx_bytes, nullptr, true});
        if (ctx_gpu) {
            for (int64_t i = 0; i < n_t_total; ++i) {
                const char * name = gguf_get_tensor_name(gctx, i);
                if (std::strcmp(name, "text_embd.table") == 0) continue;
                ggml_tensor * orig = ggml_get_tensor(ctx_meta, name);
                if (!orig) continue;
                ggml_tensor * nt = ggml_new_tensor(ctx_gpu, orig->type, ggml_n_dims(orig), orig->ne);
                ggml_set_name(nt, name);
            }
            ggml_free(ctx_meta);
            ctx_meta = ctx_gpu;
            impl_->ctx_weights = ctx_gpu;
        }
    }

    impl_->buf_weights = ggml_backend_alloc_ctx_tensors(ctx_meta, impl_->backend);
    if (!impl_->buf_weights) {
        if (err) *err = "Failed to allocate Reverb weight buffer on " + impl_->backend_name_str;
        gguf_free(gctx);
        impl_->reset();
        return false;
    }
    ggml_backend_buffer_set_usage(impl_->buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        if (err) *err = "Failed to open Reverb GGUF for streaming: " + gguf_path;
        gguf_free(gctx);
        impl_->reset();
        return false;
    }

    const size_t data_offset = gguf_get_data_offset(gctx);
    const int64_t n_tensors  = gguf_get_n_tensors(gctx);
    std::vector<uint8_t> staging;
    std::vector<uint8_t> compact;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        const size_t offset = data_offset + gguf_get_tensor_offset(gctx, i);
        auto fit = fused_map.find(name);
        if (fit != fused_map.end()) {
            const auto & fs = fit->second;
            staging.resize(fs.nbytes);
            fin.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
            if (!fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(fs.nbytes))) {
                if (err) *err = std::string("Short read on Reverb fused tensor: ") + name;
                gguf_free(gctx);
                impl_->reset();
                return false;
            }
            ggml_backend_tensor_set(fs.dst, staging.data(), fs.offset, fs.nbytes);
            continue;
        }
        ggml_tensor * t   = ggml_get_tensor(ctx_meta, name);
        if (!t) continue;
        const int ncb_head  = impl_->heads_compacted ? head_cb_count(name) : 0;
        if (ncb_head > 0) {
            const size_t row_bytes  = t->nb[1];
            const size_t avocab     = impl_->cfg.audio_vocab;
            const size_t mask       = impl_->cfg.audio_mask;
            const size_t orig_bytes = static_cast<size_t>(ncb_head) * avocab * row_bytes;
            staging.resize(orig_bytes);
            fin.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
            if (!fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(orig_bytes))) {
                if (err) *err = std::string("Short read on Reverb tensor: ") + name;
                gguf_free(gctx);
                impl_->reset();
                return false;
            }
            const size_t comp_bytes = static_cast<size_t>(ncb_head) * mask * row_bytes;
            compact.resize(comp_bytes);
            for (int c = 0; c < ncb_head; ++c) {
                std::memcpy(
                    compact.data() + static_cast<size_t>(c) * mask * row_bytes,
                    staging.data() + static_cast<size_t>(c) * avocab * row_bytes,
                    mask * row_bytes);
            }
            ggml_backend_tensor_set(t, compact.data(), 0, comp_bytes);
            continue;
        }
        const size_t nbytes = ggml_nbytes(t);
        staging.resize(nbytes);
        fin.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(nbytes))) {
            if (err) *err = std::string("Short read on Reverb tensor: ") + name;
            gguf_free(gctx);
            impl_->reset();
            return false;
        }
        ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
    }
    gguf_free(gctx);

    if (!host_mmap_text_embd) {
        impl_->text_embd_table   = req_tensor(ctx_meta, "text_embd.table", err);
        impl_->text_embd_project = req_tensor(ctx_meta, "text_embd.project", err);
    }
    impl_->audio_embd  = req_tensor(ctx_meta, "audio_embd.weight", err);
    impl_->output_norm = req_tensor(ctx_meta, "output_norm.weight", err);
    if (impl_->cfg.is_omnivoice) {
        impl_->audio_heads_all = req_tensor(ctx_meta, "audio_heads.all.weight", err);
        if ((!host_mmap_text_embd && !impl_->text_embd_table) || !impl_->audio_embd ||
            !impl_->audio_heads_all || !impl_->output_norm) {
            impl_->reset();
            return false;
        }
    } else {
        impl_->audio_heads_cb01 = req_tensor(ctx_meta, "audio_heads.cb01.weight", err);
        impl_->audio_heads_cb23 = req_tensor(ctx_meta, "audio_heads.cb23.weight", err);
        impl_->audio_heads_cb47 = req_tensor(ctx_meta, "audio_heads.cb47.weight", err);
        if (!impl_->text_embd_table || !impl_->text_embd_project || !impl_->audio_embd ||
            !impl_->audio_heads_cb01 || !impl_->audio_heads_cb23 || !impl_->audio_heads_cb47 || !impl_->output_norm) {
            impl_->reset();
            return false;
        }
    }

    impl_->layers.resize(impl_->cfg.n_layers);
    for (uint32_t l = 0; l < impl_->cfg.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l);
        auto & lw = impl_->layers[l];
        lw.attn_norm   = req_tensor(ctx_meta, p + ".attn_norm.weight", err);
        lw.attn_output = req_tensor(ctx_meta, p + ".attn_output.weight", err);
        lw.attn_q_norm = req_tensor(ctx_meta, p + ".attn_q_norm.weight", err);
        lw.attn_k_norm = req_tensor(ctx_meta, p + ".attn_k_norm.weight", err);
        lw.ffn_norm    = req_tensor(ctx_meta, p + ".ffn_norm.weight", err);
        lw.ffn_down    = req_tensor(ctx_meta, p + ".ffn_down.weight", err);
        if (impl_->qkv_fused) {
            lw.attn_qkv = req_tensor(ctx_meta, p + ".attn_qkv.weight", err);
            if (!lw.attn_qkv) { impl_->reset(); return false; }
        } else {
            lw.attn_q = req_tensor(ctx_meta, p + ".attn_q.weight", err);
            lw.attn_k = req_tensor(ctx_meta, p + ".attn_k.weight", err);
            lw.attn_v = req_tensor(ctx_meta, p + ".attn_v.weight", err);
            if (!lw.attn_q || !lw.attn_k || !lw.attn_v) { impl_->reset(); return false; }
        }
        if (impl_->ffn_fused) {
            lw.ffn_gate_up = req_tensor(ctx_meta, p + ".ffn_gate_up.weight", err);
            if (!lw.ffn_gate_up) { impl_->reset(); return false; }
        } else {
            lw.ffn_gate = req_tensor(ctx_meta, p + ".ffn_gate.weight", err);
            lw.ffn_up   = req_tensor(ctx_meta, p + ".ffn_up.weight", err);
            if (!lw.ffn_gate || !lw.ffn_up) { impl_->reset(); return false; }
        }
        if (!lw.attn_norm || !lw.attn_output || !lw.attn_q_norm || !lw.attn_k_norm || !lw.ffn_norm || !lw.ffn_down) {
            impl_->reset();
            return false;
        }
    }

    if (opts.shared_allocr) {
        impl_->allocr      = static_cast<ggml_gallocr_t>(opts.shared_allocr);
        impl_->owns_allocr = false;
    } else {
        impl_->allocr      = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
        impl_->owns_allocr = true;
    }
    return impl_->allocr != nullptr;
}

std::vector<float> ReverbTtsModel::eval_cb01_log_probs(
    std::span<const int32_t> text_ids,
    const VoiceProfile &     voice,
    std::span<const int32_t> tokens_8xF,
    int                      n_frames) {
    if (!is_loaded()) throw std::runtime_error("ReverbTtsModel not loaded");
    const int n_text = static_cast<int>(text_ids.size());
    const int P      = n_text + voice.n_frames;
    impl_->run_prefix_prefill(text_ids, voice, n_frames);
    auto tg = impl_->build_target_graph(P, n_text, n_frames, Impl::HEAD_CB01, false, 0.0f, /*force_raw_logits=*/true);
    std::vector<float> logits;
    impl_->run_target_graph(*tg, tokens_8xF, n_frames, logits);
    std::vector<float> lp;
    const int stride = impl_->heads_compacted
        ? static_cast<int>(impl_->cfg.audio_mask)
        : static_cast<int>(impl_->cfg.audio_vocab);
    logits_to_log_probs(logits.data(), 2, n_frames, stride, static_cast<int>(impl_->cfg.audio_mask), lp);
    return lp;
}

std::vector<int32_t> ReverbTtsModel::generate_codes_from_ids(
    std::span<const int32_t>    text_ids,
    const VoiceProfile &        voice,
    int                         F,
    const ReverbSamplerConfig & scfg,
    ReverbGenStats *            stats) {
    const auto t_total0 = std::chrono::steady_clock::now();
    if (!is_loaded()) throw std::runtime_error("ReverbTtsModel not loaded");

    const int n_cb   = static_cast<int>(impl_->cfg.n_codebooks);
    const int avocab = static_cast<int>(impl_->cfg.audio_vocab);
    const int mask   = static_cast<int>(impl_->cfg.audio_mask);
    const int n_text = static_cast<int>(text_ids.size());
    const int P      = n_text + voice.n_frames;

    if (impl_->cfg.is_omnivoice) {
        // OmniVoice 8-codebook masked diffusion with Classifier-Free Guidance (CFG).
        // Kill-switches for ABBA tuning:
        //   GGML_ARIFI_OMNI_STEPS=<int>         override diffusion step count (default: scfg.steps clamped >=12; studio=16)
        //   GGML_ARIFI_OMNI_CFG_CUTOFF=<0..1>   skip Uncond pass after fraction of steps (default: 1.0 = full speaker CFG across CB 2..7)
        //   GGML_ARIFI_OMNI_PACKED_CFG=0|1      1 = single-pass packed [Cond, Uncond] + GPU CFG softmax (default: 1)
        //   GGML_ARIFI_OMNI_PREFIX_FREEZE=<int> delayed prefix KV freeze step (dKV-Cache-Decode; default: 3, 0 = full bidir)
        //   GGML_ARIFI_OMNI_CFG_STRIDE=<int>    Uncond refresh stride after prefix_freeze (1 = every CFG step, 2 = alternate, >=9 = reuse step fz-1)
        //   GGML_ARIFI_OMNI_PREFIX_KV=0|1       1 = legacy step-0 prefix KV cache (default: 0)
        int steps = (scfg.steps >= 12) ? scfg.steps : 16;
        if (const char * ev = std::getenv("GGML_ARIFI_OMNI_STEPS")) {
            const int v = std::atoi(ev);
            if (v >= 4 && v <= 64) steps = v;
        }
        float cfg_cutoff = 1.0f;
        if (const char * ev = std::getenv("GGML_ARIFI_OMNI_CFG_CUTOFF")) {
            cfg_cutoff = std::clamp(static_cast<float>(std::atof(ev)), 0.0f, 1.0f);
        }
        bool use_prefix_kv = false;
        if (const char * ev = std::getenv("GGML_ARIFI_OMNI_PREFIX_KV")) {
            use_prefix_kv = (ev[0] == '1');
        }
        int prefix_freeze = 3;
        if (const char * ev = std::getenv("GGML_ARIFI_OMNI_PREFIX_FREEZE")) {
            prefix_freeze = std::clamp(std::atoi(ev), 0, steps);
        }
        int cfg_stride = 1;
        if (const char * ev = std::getenv("GGML_ARIFI_OMNI_CFG_STRIDE")) {
            cfg_stride = std::clamp(std::atoi(ev), 1, 64);
        }
        bool use_packed_cfg = true;
        if (const char * ev = std::getenv("GGML_ARIFI_OMNI_PACKED_CFG")) {
            use_packed_cfg = (ev[0] != '0');
        }
        const float g_scale = scfg.guidance_scale;
        const bool  gpu_sm  = impl_->heads_compacted && Impl::use_gpu_sampler();
        const bool  do_packed_cfg = use_packed_cfg && gpu_sm && (g_scale > 0.0f) && (cfg_cutoff > 0.0f);
        const bool  do_delayed_kv = !use_prefix_kv && (prefix_freeze > 0) && (prefix_freeze < steps) && (P > 0);
        const bool  do_cached_cfg = do_packed_cfg && do_delayed_kv && (cfg_stride >= 2);

        std::vector<int32_t> tokens(static_cast<size_t>(n_cb) * static_cast<size_t>(F), mask);
        std::vector<double> sched(static_cast<size_t>(steps + 1));
        for (int s = 0; s <= steps; ++s) {
            const double u = static_cast<double>(s) / static_cast<double>(steps);
            sched[static_cast<size_t>(s)] = scfg.t_shift * u / (1.0 - (1.0 - scfg.t_shift) * u);
        }

        double prefill_ms  = 0.0;
        double main_gpu_ms = 0.0;
        double sampler_ms  = 0.0;

        std::unique_ptr<Impl::TargetGraph> tg_cond_kv;
        std::unique_ptr<Impl::OmniGraph>   og_packed;
        std::unique_ptr<Impl::OmniGraph>   og_cond;
        std::unique_ptr<Impl::OmniGraph>   og_uncond;
        std::unique_ptr<Impl::OmniGraph>   tg_omni_packed_kv;
        std::unique_ptr<Impl::OmniGraph>   tg_omni_cached_cfg_kv;
        std::unique_ptr<Impl::OmniGraph>   tg_omni_cond_kv;

        const bool any_cfg_steps = (g_scale > 0.0f) && (cfg_cutoff > 0.0f);
        const bool any_nocfg_steps = !any_cfg_steps || (cfg_cutoff < 1.0f);

        if (use_prefix_kv) {
            const auto t_pf0 = std::chrono::steady_clock::now();
            impl_->run_prefix_prefill(text_ids, voice, F);
            prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
            tg_cond_kv = impl_->build_target_graph(P, n_text, F, Impl::HEAD_ALL, false, 0.0f);
            if (any_cfg_steps) {
                og_uncond = impl_->build_omni_graph({}, voice, F, Impl::OMNI_UNCOND);
            }
        } else {
            const bool inpl     = Impl::use_kv_inplace();
            const bool use_rows = inpl && Impl::use_rope_set_rows();
            if (do_delayed_kv || use_rows) {
                impl_->alloc_prefix_kv((inpl || use_rows) ? (P + 2 * F) : P, !inpl, use_rows);
            }
            if (do_cached_cfg) {
                impl_->alloc_uncond_lp(n_cb * F);
            }
            if (do_packed_cfg) {
                og_packed = impl_->build_omni_graph(
                    text_ids, voice, F, Impl::OMNI_PACKED_CFG, g_scale,
                    /*export_prefix_kv=*/do_delayed_kv, /*save_uncond_lp=*/do_cached_cfg, /*gpu_argmax_out=*/true);
                if (do_delayed_kv) {
                    const int cfg_steps = static_cast<int>(std::ceil(cfg_cutoff * static_cast<float>(steps)));
                    if (prefix_freeze < cfg_steps) {
                        if (do_cached_cfg) {
                            tg_omni_cached_cfg_kv = impl_->build_omni_graph(
                                text_ids, voice, F, Impl::OMNI_TARGET_CACHED_CFG, g_scale, false, false, /*gpu_argmax_out=*/true);
                            bool need_target_refresh = false;
                            for (int s = prefix_freeze; s < cfg_steps; ++s) {
                                if (((s - (prefix_freeze - 1)) % cfg_stride) == 0) {
                                    need_target_refresh = true;
                                    break;
                                }
                            }
                            if (need_target_refresh) {
                                tg_omni_packed_kv = impl_->build_omni_graph(
                                    text_ids, voice, F, Impl::OMNI_TARGET_PACKED_CFG, g_scale, false, /*save_uncond_lp=*/true, /*gpu_argmax_out=*/true);
                            }
                        } else {
                            tg_omni_packed_kv = impl_->build_omni_graph(
                                text_ids, voice, F, Impl::OMNI_TARGET_PACKED_CFG, g_scale, false, false, /*gpu_argmax_out=*/true);
                        }
                    }
                    if (any_nocfg_steps) {
                        tg_omni_cond_kv = impl_->build_omni_graph(text_ids, voice, F, Impl::OMNI_TARGET_COND, g_scale, false, false, /*gpu_argmax_out=*/true);
                    }
                } else if (any_nocfg_steps) {
                    og_cond = impl_->build_omni_graph(text_ids, voice, F, Impl::OMNI_COND, g_scale, false, false, /*gpu_argmax_out=*/true);
                }
            } else {
                const bool cond_direct_arg = !any_cfg_steps;
                og_cond = impl_->build_omni_graph(text_ids, voice, F, Impl::OMNI_COND, g_scale, /*export_prefix_kv=*/do_delayed_kv, false, cond_direct_arg);
                if (any_cfg_steps) {
                    og_uncond = impl_->build_omni_graph({}, voice, F, Impl::OMNI_UNCOND);
                }
                if (do_delayed_kv) {
                    tg_omni_cond_kv = impl_->build_omni_graph(text_ids, voice, F, Impl::OMNI_TARGET_COND, g_scale, false, false, cond_direct_arg);
                }
            }
        }

        std::mt19937 rng(static_cast<uint32_t>(scfg.seed));
        std::uniform_real_distribution<float> uniform01(0.0f, 1.0f);

        std::vector<float>   c_raw, u_raw, c_lp_cpu, u_lp_cpu, gpu_maxp;
        std::vector<int32_t> gpu_argmax;
        std::vector<float>   cfg_row(static_cast<size_t>(mask));
        std::vector<int32_t> pred(static_cast<size_t>(n_cb) * static_cast<size_t>(F));
        std::vector<std::pair<float, int>> score_idx;
        score_idx.reserve(static_cast<size_t>(n_cb) * static_cast<size_t>(F));

        const int total_mask = n_cb * F;
        int rem_mask = total_mask;
        ggml_cgraph * last_gf = nullptr;

        for (int step = 0; step < steps && rem_mask > 0; ++step) {
            const bool run_cfg = any_cfg_steps &&
                                 (static_cast<float>(step) < cfg_cutoff * static_cast<float>(steps));
            const bool use_frozen_kv = do_delayed_kv && (step >= prefix_freeze);
            bool step_gpu_cfg_done = false;
            bool step_out_is_prob  = false;
            bool step_has_gpu_arg  = false;

            const auto ts0 = std::chrono::steady_clock::now();
            if (use_prefix_kv) {
                const bool need_alloc = (last_gf != tg_cond_kv->gf);
                impl_->run_target_graph(*tg_cond_kv, tokens, F, c_raw, nullptr, nullptr, need_alloc);
                last_gf = tg_cond_kv->gf;
                if (run_cfg) {
                    const bool need_u = (last_gf != og_uncond->gf);
                    impl_->run_omni_graph(*og_uncond, tokens, u_raw, need_u);
                    last_gf = og_uncond->gf;
                }
            } else if (run_cfg && do_packed_cfg) {
                const bool reuse_u = use_frozen_kv && do_cached_cfg && tg_omni_cached_cfg_kv &&
                                     (((step - (prefix_freeze - 1)) % cfg_stride) != 0);
                Impl::OmniGraph & g = reuse_u ? *tg_omni_cached_cfg_kv
                                    : ((use_frozen_kv && tg_omni_packed_kv) ? *tg_omni_packed_kv : *og_packed);
                const bool need_alloc = (last_gf != g.gf);
                impl_->run_omni_graph(g, tokens, c_raw, need_alloc, &gpu_argmax, &gpu_maxp);
                last_gf           = g.gf;
                step_gpu_cfg_done = true;
                step_out_is_prob  = g.out_is_prob;
                step_has_gpu_arg  = (g.out_argmax != nullptr && g.out_maxp != nullptr);
            } else {
                Impl::OmniGraph & g = (use_frozen_kv && tg_omni_cond_kv) ? *tg_omni_cond_kv
                                    : (og_cond ? *og_cond : *og_packed);
                const bool need_alloc = (last_gf != g.gf);
                impl_->run_omni_graph(g, tokens, c_raw, need_alloc, &gpu_argmax, &gpu_maxp);
                last_gf          = g.gf;
                step_out_is_prob = g.out_is_prob;
                step_has_gpu_arg = (g.out_argmax != nullptr && g.out_maxp != nullptr);
                if (run_cfg && og_uncond) {
                    const bool need_u = (last_gf != og_uncond->gf);
                    impl_->run_omni_graph(*og_uncond, tokens, u_raw, need_u);
                    last_gf = og_uncond->gf;
                }
            }
            const auto ts1 = std::chrono::steady_clock::now();
            main_gpu_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();

            if (!gpu_sm && !step_has_gpu_arg) {
                logits_to_log_probs(c_raw.data(), n_cb, F, avocab, mask, c_lp_cpu);
                if (run_cfg && !step_gpu_cfg_done) {
                    logits_to_log_probs(u_raw.data(), n_cb, F, avocab, mask, u_lp_cpu);
                }
            }

            score_idx.clear();
            for (int c = 0; c < n_cb; ++c) {
                const float pen = scfg.codebook_penalty * static_cast<float>(c);
                for (int f = 0; f < F; ++f) {
                    const int slot = c * F + f;
                    if (tokens[slot] != mask) continue;

                    int   best_i = 0;
                    float conf   = 0.0f;

                    if (step_has_gpu_arg) {
                        const size_t gi = static_cast<size_t>(f * n_cb + c);
                        best_i = gpu_argmax[gi];
                        conf   = std::log(std::max(gpu_maxp[gi], 1e-30f));
                    } else if (run_cfg && !step_gpu_cfg_done) {
                        const float * c_row = gpu_sm
                            ? (c_raw.data() + static_cast<size_t>(f * n_cb + c) * mask)
                            : (c_lp_cpu.data() + static_cast<size_t>(slot) * mask);
                        const float * u_row = gpu_sm
                            ? (u_raw.data() + static_cast<size_t>(f * n_cb + c) * mask)
                            : (u_lp_cpu.data() + static_cast<size_t>(slot) * mask);
                        float max_v = -std::numeric_limits<float>::infinity();
                        for (int v = 0; v < mask; ++v) {
                            const float cv  = step_out_is_prob ? std::log(std::max(c_row[v], 1e-30f)) : c_row[v];
                            const float val = cv + g_scale * (cv - u_row[v]);
                            cfg_row[v] = val;
                            if (val > max_v) {
                                max_v  = val;
                                best_i = v;
                            }
                        }
                        double sum_exp = 0.0;
                        for (int v = 0; v < mask; ++v) {
                            sum_exp += std::exp(static_cast<double>(cfg_row[v] - max_v));
                        }
                        conf = -static_cast<float>(std::log(sum_exp));
                    } else {
                        const float * c_row = gpu_sm
                            ? (c_raw.data() + static_cast<size_t>(f * n_cb + c) * mask)
                            : (c_lp_cpu.data() + static_cast<size_t>(slot) * mask);
                        float best_v = c_row[0];
                        for (int v = 1; v < mask; ++v) {
                            if (c_row[v] > best_v) {
                                best_v = c_row[v];
                                best_i = v;
                            }
                        }
                        conf = step_out_is_prob ? std::log(std::max(best_v, 1e-30f)) : best_v;
                    }

                    pred[slot] = best_i;
                    float score = conf - pen;
                    if (scfg.position_temperature > 0.0f) {
                        const float u      = uniform01(rng);
                        const float gumbel = -std::log(-std::log(u + 1e-10f) + 1e-10f);
                        score = score / scfg.position_temperature + gumbel;
                    }
                    score_idx.push_back({score, slot});
                }
            }

            const bool last  = (step == steps - 1);
            const int  quota = static_cast<int>(std::ceil(static_cast<double>(total_mask) * (sched[step + 1] - sched[step])));
            const int  k     = last ? rem_mask : std::min(rem_mask, quota);
            const int  n_com = std::min(k, static_cast<int>(score_idx.size()));
            if (n_com > 0) {
                std::nth_element(score_idx.begin(), score_idx.begin() + n_com, score_idx.end(),
                                 [](const auto & a, const auto & b) { return a.first > b.first; });
                for (int i = 0; i < n_com; ++i) {
                    const int slot = score_idx[i].second;
                    tokens[slot]   = pred[slot];
                }
                rem_mask -= n_com;
            }
            sampler_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts1).count();
        }

        const auto t_total1 = std::chrono::steady_clock::now();
        if (stats) {
            stats->prefill_ms    = prefill_ms;
            stats->main_steps_ms = main_gpu_ms;
            stats->polish_ms     = 0.0;
            stats->sampler_ms    = sampler_ms;
            stats->total_ms      = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();
            stats->prefix_tokens = P;
            stats->target_frames = F;
            stats->steps         = steps;
        }
        return tokens;
    }

    // 1. Prefix KV prefill
    const auto t_pf0 = std::chrono::steady_clock::now();
    impl_->run_prefix_prefill(text_ids, voice, F);
    const auto t_pf1 = std::chrono::steady_clock::now();

    // 2. Main diffusion steps (codebooks 0-1) — build graph ONCE and reuse for all steps!
    std::vector<int32_t> tokens(static_cast<size_t>(n_cb) * static_cast<size_t>(F), mask);
    std::vector<double> sched(static_cast<size_t>(scfg.steps + 1));
    for (int s = 0; s <= scfg.steps; ++s) {
        const double u = static_cast<double>(s) / static_cast<double>(scfg.steps);
        sched[static_cast<size_t>(s)] = scfg.t_shift * u / (1.0 - (1.0 - scfg.t_shift) * u);
    }

    std::mt19937 rng(static_cast<uint32_t>(scfg.seed));
    std::uniform_real_distribution<float> uniform01(0.0f, 1.0f);

    double main_gpu_ms = 0.0;
    double sampler_ms  = 0.0;
    const bool gpu_sm  = impl_->heads_compacted && Impl::use_gpu_sampler();

    {
        auto tg_main = impl_->build_target_graph(P, n_text, F, Impl::HEAD_CB01, false, 0.0f);
        std::vector<float> logits_01;
        std::vector<float> lp_01;
        std::vector<float> conf(static_cast<size_t>(2 * F));
        std::vector<int32_t> pred(static_cast<size_t>(2 * F));
        std::vector<std::pair<float, int>> score_idx;
        std::vector<std::pair<float, int>> likely_idx;

        for (int step = 0; step < scfg.steps; ++step) {
            const auto ts0 = std::chrono::steady_clock::now();
            impl_->run_target_graph(*tg_main, tokens, F, logits_01);
            const auto ts1 = std::chrono::steady_clock::now();
            main_gpu_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();

            if (!gpu_sm) {
                logits_to_log_probs(logits_01.data(), 2, F, avocab, mask, lp_01);
            }

            // Compute argmax prediction + confidence for codebooks 0 & 1
            int left = 0;
            score_idx.clear();
            likely_idx.clear();
            for (int c = 0; c < 2; ++c) {
                for (int f = 0; f < F; ++f) {
                    const int slot = c * F + f;
                    const float * row = gpu_sm
                        ? (logits_01.data() + static_cast<size_t>(f * 2 + c) * mask)
                        : (lp_01.data() + static_cast<size_t>(slot) * mask);
                    float best_v = row[0];
                    int   best_i = 0;
                    for (int v = 1; v < mask; ++v) {
                        if (row[v] > best_v) {
                            best_v = row[v];
                            best_i = v;
                        }
                    }
                    conf[slot] = best_v;
                    pred[slot] = best_i;

                    const float u      = uniform01(rng);
                    const float gumbel = -std::log(-std::log(u + 1e-10f) + 1e-10f);

                    const int32_t held = tokens[slot];
                    if (held == mask) {
                        ++left;
                        const float pen   = scfg.codebook_penalty * static_cast<float>(c);
                        const float score = (best_v - pen) / scfg.position_temperature + gumbel;
                        score_idx.push_back({score, slot});
                    } else {
                        likely_idx.push_back({row[held], slot});
                    }
                }
            }

            const bool last  = (step == scfg.steps - 1);
            const int  quota = static_cast<int>(std::ceil(2.0 * F * (sched[step + 1] - sched[step])));
            const int  k     = last ? left : std::min(left, quota);

            // Commit top-k highest scoring masked slots
            int n_committed = 0;
            if (k > 0 && !score_idx.empty()) {
                n_committed = std::min(k, static_cast<int>(score_idx.size()));
                std::nth_element(score_idx.begin(), score_idx.begin() + n_committed, score_idx.end(),
                                 [](const auto & a, const auto & b) { return a.first > b.first; });
                for (int i = 0; i < n_committed; ++i) {
                    const int slot = score_idx[i].second;
                    tokens[slot]   = pred[slot];
                }
            }

            // Remasking: withdraw least-likely previously revealed slots
            int n_remasked = 0;
            if (scfg.remasking && !last && !likely_idx.empty()) {
                const int want  = static_cast<int>(std::lround(static_cast<double>(scfg.remask_ratio) * k));
                n_remasked      = std::min(want, static_cast<int>(likely_idx.size()));
                if (n_remasked > 0) {
                    std::nth_element(likely_idx.begin(), likely_idx.begin() + n_remasked, likely_idx.end(),
                                     [](const auto & a, const auto & b) { return a.first < b.first; });
                    for (int i = 0; i < n_remasked; ++i) {
                        tokens[likely_idx[i].second] = mask;
                    }
                }
            }

            const auto ts2 = std::chrono::steady_clock::now();
            sampler_ms += std::chrono::duration<double, std::milli>(ts2 - ts1).count();

            // Exact mathematical early-convergence stop (kill-switch: GGML_ARIFI_REVERB_EARLY_STOP=0):
            // when zero masked tokens remain after commit+remask, all remaining steps are exact no-ops.
            static const bool allow_early_stop = []() {
                const char * ev = std::getenv("GGML_ARIFI_REVERB_EARLY_STOP");
                return !(ev && ev[0] == '0');
            }();
            if (allow_early_stop && !last && (left - n_committed + n_remasked) <= 0) {
                break;
            }
        }
    }

    // 3. Polish Pass 1 (codebooks 2-3 + first view of 4-7, with polish_bias on reference frames)
    double polish_gpu_ms = 0.0;
    std::vector<float> first_lp_47;
    {
        auto tg_p1 = impl_->build_target_graph(P, n_text, F, Impl::HEAD_CB27, true, scfg.polish_bias);
        std::vector<float> logits_23, logits_47;
        std::vector<int32_t> argmax_23;
        const auto tp0 = std::chrono::steady_clock::now();
        impl_->run_target_graph(*tg_p1, tokens, F, logits_23, &logits_47, gpu_sm ? &argmax_23 : nullptr);
        const auto tp1 = std::chrono::steady_clock::now();
        polish_gpu_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        if (gpu_sm) {
            for (int f = 0; f < F; ++f) {
                tokens[static_cast<size_t>(2) * F + f] = argmax_23[static_cast<size_t>(f) * 2 + 0];
                tokens[static_cast<size_t>(3) * F + f] = argmax_23[static_cast<size_t>(f) * 2 + 1];
            }
            first_lp_47 = std::move(logits_47); // already GPU log_softmax [mask, 4 * F]
        } else {
            std::vector<float> lp_23;
            logits_to_log_probs(logits_23.data(), 2, F, avocab, mask, lp_23);
            logits_to_log_probs(logits_47.data(), 4, F, avocab, mask, first_lp_47);

            for (int c = 0; c < 2; ++c) {
                for (int f = 0; f < F; ++f) {
                    const float * row = lp_23.data() + static_cast<size_t>(c * F + f) * mask;
                    int best_i = 0;
                    float best_v = row[0];
                    for (int v = 1; v < mask; ++v) {
                        if (row[v] > best_v) { best_v = row[v]; best_i = v; }
                    }
                    tokens[static_cast<size_t>(2 + c) * F + f] = best_i;
                }
            }
        }
        const auto tp2 = std::chrono::steady_clock::now();
        sampler_ms += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
    }

    // 4. Polish Pass 2 (codebooks 4-7 guided against Polish Pass 1)
    {
        auto tg_p2 = impl_->build_target_graph(P, n_text, F, Impl::HEAD_CB47, true, scfg.polish_bias);
        std::vector<float> logits_47;
        const auto tp0 = std::chrono::steady_clock::now();
        impl_->run_target_graph(*tg_p2, tokens, F, logits_47);
        const auto tp1 = std::chrono::steady_clock::now();
        polish_gpu_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        if (gpu_sm) {
            for (int f = 0; f < F; ++f) {
                for (int c = 0; c < 4; ++c) {
                    const size_t base = static_cast<size_t>(f * 4 + c) * mask;
                    const float * s1  = first_lp_47.data() + base;
                    const float * s2  = logits_47.data() + base;
                    int   best_i = 0;
                    float best_v = -std::numeric_limits<float>::infinity();
                    for (int v = 0; v < mask; ++v) {
                        const float g = s2[v] + scfg.polish_guidance * (s2[v] - s1[v]);
                        if (g > best_v) { best_v = g; best_i = v; }
                    }
                    tokens[static_cast<size_t>(4 + c) * F + f] = best_i;
                }
            }
        } else {
            std::vector<float> second_lp_47;
            logits_to_log_probs(logits_47.data(), 4, F, avocab, mask, second_lp_47);

            for (int c = 0; c < 4; ++c) {
                for (int f = 0; f < F; ++f) {
                    const size_t base = static_cast<size_t>(c * F + f) * mask;
                    const float * s1  = first_lp_47.data() + base;
                    const float * s2  = second_lp_47.data() + base;
                    int   best_i = 0;
                    float best_v = -std::numeric_limits<float>::infinity();
                    for (int v = 0; v < mask; ++v) {
                        const float g = s2[v] + scfg.polish_guidance * (s2[v] - s1[v]);
                        if (g > best_v) { best_v = g; best_i = v; }
                    }
                    tokens[static_cast<size_t>(4 + c) * F + f] = best_i;
                }
            }
        }
        const auto tp2 = std::chrono::steady_clock::now();
        sampler_ms += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
    }

    const auto t_total1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->prefill_ms    = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        stats->main_steps_ms = main_gpu_ms;
        stats->polish_ms     = polish_gpu_ms;
        stats->sampler_ms    = sampler_ms;
        stats->total_ms      = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();
        stats->prefix_tokens = P;
        stats->target_frames = F;
        stats->steps         = scfg.steps;
    }
    return tokens;
}

namespace {

std::string resolve_target_language(
    const std::string & text,
    const std::string & voice_language,
    const std::string & override_language,
    bool                is_omnivoice) {
    if (is_omnivoice) {
        const std::string ov = VoiceDirectives::normalize_tts_language(override_language);
        if (!ov.empty()) return ov;
        const std::string fb = VoiceDirectives::normalize_tts_language(voice_language);
        return VoiceDirectives::detect_tts_language(text, fb.empty() ? std::string("en") : fb);
    }
    const std::string ov = VoiceDirectives::normalize_reverb_language(override_language);
    if (!ov.empty()) {
        return ov;
    }
    const std::string fb = VoiceDirectives::normalize_reverb_language(voice_language);
    return VoiceDirectives::detect_reverb_language(text, fb.empty() ? std::string("en") : fb);
}

} // namespace

std::vector<int32_t> ReverbTtsModel::generate_codes(
    const std::string &         text,
    const VoiceProfile &        voice,
    const ReverbSamplerConfig & scfg,
    int *                       out_frames,
    ReverbGenStats *            stats,
    const std::string &         language_override) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool is_omni = impl_->cfg.is_omnivoice;
    const std::string target_lang = resolve_target_language(text, voice.language, language_override, is_omni);
    // Normalize text while preserving OmniVoice's native non-verbal tags ([laughter], [sigh], [surprise-oh], etc.)
    auto normalize_keeping_omni_tags = [&](const std::string & in_txt) -> std::string {
        if (!is_omni) return TextNormalizer::normalize(in_txt, target_lang);
        if (!VoiceDirectives::is_reverb_native_language(target_lang)) {
            return BpeTokenizer::clean_text(in_txt, /*keep_brackets=*/true);
        }
        std::string out;
        size_t pos = 0;
        while (pos < in_txt.size()) {
            const size_t lb = in_txt.find('[', pos);
            if (lb == std::string::npos) {
                out += TextNormalizer::normalize(in_txt.substr(pos), target_lang);
                break;
            }
            const size_t rb = in_txt.find(']', lb + 1);
            if (rb == std::string::npos) {
                out += TextNormalizer::normalize(in_txt.substr(pos), target_lang);
                break;
            }
            const std::string inner = in_txt.substr(lb + 1, rb - lb - 1);
            if (VoiceDirectives::is_omnivoice_native_nonverbal_tag(inner)) {
                if (lb > pos) {
                    std::string seg = TextNormalizer::normalize(in_txt.substr(pos, lb - pos), target_lang);
                    if (!seg.empty()) {
                        if (!out.empty() && out.back() != ' ') out.push_back(' ');
                        out += seg;
                    }
                }
                if (!out.empty() && out.back() != ' ') out.push_back(' ');
                out += "[" + VoiceDirectives::to_lower_ascii(VoiceDirectives::trim(inner)) + "]";
                pos = rb + 1;
            } else {
                out += TextNormalizer::normalize(in_txt.substr(pos, rb + 1 - pos), target_lang);
                pos = rb + 1;
            }
        }
        return out;
    };
    const std::string cleaned = normalize_keeping_omni_tags(text);

    // Upstream k2-fsa/OmniVoice supports 3 distinct modes:
    //   1) Voice Clone (ref audio + ref text, instruct="None")
    //   2) Voice Design (NO ref audio, structured attributes: gender, age, pitch, whisper, accent)
    //   3) Auto Voice (NO ref audio, instruct="None")
    // When a valid Voice Design instruct is passed to OmniVoice, drop reference audio tokens so
    // the reference voice does not override <|instruct_start|>...<|instruct_end|>!
    const std::string norm_inst = is_omni ? VoiceDirectives::normalize_omnivoice_instruct(scfg.instruct) : std::string{};
    const bool use_voice_design = is_omni && !norm_inst.empty();
    VoiceProfile design_voice;
    design_voice.name     = "voice_design";
    design_voice.language = target_lang;
    const VoiceProfile & eff_voice = use_voice_design ? design_voice : voice;

    const std::string ref_text = eff_voice.n_frames > 0 ? eff_voice.transcript : std::string("Nice to meet you.");
    const int ref_pace = eff_voice.n_frames > 0 ? eff_voice.pace_frames() : 25;
    // Bosnian/Croatian/Serbian are strictly phonetic (every letter articulated, no silent English letters),
    // so English reference pace under-estimates frame budget by ~20% unless compensated.
    float eff_speed = scfg.speed;
    if (is_omni && eff_voice.n_frames > 0 &&
        (eff_voice.language.empty() || eff_voice.language == "en") &&
        (target_lang == "bs" || target_lang == "hr" || target_lang == "sr")) {
        eff_speed = scfg.speed * 0.80f;
    }
    const int F = BpeTokenizer::estimate_frames(cleaned, ref_text, ref_pace, eff_speed);
    bool omni_denoise = (eff_voice.n_frames > 0);
    if (const char * ev = std::getenv("GGML_ARIFI_OMNI_DENOISE")) {
        omni_denoise = (ev[0] != '0');
    }
    const std::string prompt = is_omni
        ? BpeTokenizer::format_omnivoice_prompt(
              cleaned,
              eff_voice.n_frames > 0 ? eff_voice.transcript : std::string{},
              target_lang,
              use_voice_design ? norm_inst : std::string("None"),
              /*denoise=*/omni_denoise)
        : BpeTokenizer::format_reverb_prompt(cleaned, voice.transcript, target_lang);
    const auto ids = impl_->tokenizer.encode(prompt);
    const auto t1 = std::chrono::steady_clock::now();
    const double tok_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (out_frames) *out_frames = F;
    auto codes = generate_codes_from_ids(ids, eff_voice, F, scfg, stats);
    if (stats) {
        stats->tokenize_ms = tok_ms;
        stats->total_ms   += tok_ms;
    }
    return codes;
}

SynthesisResult ReverbTtsModel::synthesize_with_dac(
    ReverbTtsModel &         model,
    HiggsDacDecoder &        dac,
    const std::string &      text,
    const VoiceProfile &     voice,
    const SynthesisOptions & opts) {
    const auto t0 = std::chrono::steady_clock::now();
    SynthesisResult res;
    res.sample_rate = dac.config().sample_rate;

    const bool is_omni = model.is_omnivoice();
    std::string effective_text     = text;
    std::string effective_lang     = opts.language;
    std::string effective_instruct = opts.sampler.instruct;
    if (effective_text.find('[') != std::string::npos) {
        const auto parsed = VoiceDirectives::parse_segments(effective_text, "", "", effective_lang, effective_instruct);
        if (parsed.had_directives) {
            std::string joined;
            for (const auto & seg : parsed.segments) {
                if (seg.kind == VoiceSegment::Kind::Text && !seg.text.empty()) {
                    if (!joined.empty()) joined += ' ';
                    joined += seg.text;
                } else if (is_omni && seg.kind == VoiceSegment::Kind::Cue && !seg.text.empty()) {
                    const std::string mapped = (seg.text == "laugh") ? std::string("laughter") : seg.text;
                    if (VoiceDirectives::is_omnivoice_native_nonverbal_tag(mapped)) {
                        if (!joined.empty()) joined += ' ';
                        joined += "[" + mapped + "]";
                    }
                }
            }
            if (!joined.empty()) effective_text = std::move(joined);
            if (effective_lang.empty() && !parsed.final_language.empty()) {
                effective_lang = parsed.final_language;
            }
            if (effective_instruct.empty() && !parsed.final_instruct.empty()) {
                effective_instruct = parsed.final_instruct;
            }
        }
    }
    const auto pre = PronunciationLexicon::preprocess_inline(effective_text, /*for_phoneme_engine=*/false);
    const std::string no_breeze_cues = VoiceDirectives::strip_breeze_parenthetical_cues(pre.text);
    const std::string target_lang = resolve_target_language(no_breeze_cues, voice.language, effective_lang, is_omni);
    const std::string respelled = PronunciationLexicon::global().apply_text_respellings(no_breeze_cues, /*allow_native_script=*/is_omni);
    // Keep OmniVoice native tags ([laughter], [sigh], etc.) intact through piece splitting;
    // generate_codes() runs tag-preserving normalization cleanly per piece.
    const std::string cleaned = is_omni
        ? BpeTokenizer::clean_text(respelled, /*keep_brackets=*/true)
        : TextNormalizer::normalize(respelled, target_lang);
    const std::string ref_text = voice.n_frames > 0 ? voice.transcript : std::string("Nice to meet you.");
    const int ref_pace = voice.n_frames > 0 ? voice.pace_frames() : 25;
    const auto pieces = BpeTokenizer::split_text(cleaned, ref_text, ref_pace);

    for (size_t p_idx = 0; p_idx < pieces.size(); ++p_idx) {
        ReverbSamplerConfig scfg = opts.sampler;
        scfg.instruct = effective_instruct;
        scfg.seed += static_cast<int>(p_idx);

        int F = 0;
        ReverbGenStats gstats{};
        auto codes = model.generate_codes(pieces[p_idx], voice, scfg, &F, &gstats, target_lang);

        HiggsDacDecodeStats dstats{};
        auto raw_wav = dac.decode(codes, static_cast<size_t>(F), &dstats);

        res.llm_stats.tokenize_ms   += gstats.tokenize_ms;
        res.llm_stats.prefill_ms    += gstats.prefill_ms;
        res.llm_stats.main_steps_ms += gstats.main_steps_ms;
        res.llm_stats.polish_ms     += gstats.polish_ms;
        res.llm_stats.sampler_ms    += gstats.sampler_ms;
        res.llm_stats.total_ms      += gstats.total_ms;
        res.llm_stats.prefix_tokens  = gstats.prefix_tokens;
        res.llm_stats.target_frames += gstats.target_frames;
        res.llm_stats.steps          = gstats.steps;

        res.dac_stats.graph_build_ms += dstats.graph_build_ms;
        res.dac_stats.compute_ms     += dstats.compute_ms;
        res.dac_stats.total_ms       += dstats.total_ms;
        res.dac_stats.n_frames       += dstats.n_frames;
        res.dac_stats.n_samples      += dstats.n_samples;

        const auto td0 = std::chrono::steady_clock::now();
        // Reverb-TTS pads ~0.2s trailing silence that end_cut_s trims; OmniVoice targets exact utterance length.
        const float eff_end_cut_s = is_omni ? 0.0f : opts.end_cut_s;
        const size_t cut_n = static_cast<size_t>(std::max(0.0f, eff_end_cut_s) * static_cast<float>(res.sample_rate));
        if (raw_wav.size() > cut_n) {
            raw_wav.resize(raw_wav.size() - cut_n);
        }
        std::vector<float> piece_audio = opts.trim_silence
            ? io::trim_silence(raw_wav, res.sample_rate, 0.065f)
            : std::move(raw_wav);
        if (pieces.size() > 1 && !piece_audio.empty()) {
            if (p_idx == 0) {
                dsp::StudioFxChain::apply_edge_fades(piece_audio, static_cast<float>(res.sample_rate), 5.0f, 0.0f);
                res.audio_f32.insert(res.audio_f32.end(), piece_audio.begin(), piece_audio.end());
            } else {
                dsp::StudioFxChain::join_with_room_air(
                    res.audio_f32, piece_audio, static_cast<float>(res.sample_rate),
                    opts.trim_silence ? 40.0f : 0.0f, 30.0f);
            }
        } else {
            if (opts.studio_fx && !piece_audio.empty()) {
                dsp::StudioFxChain::apply_edge_fades(piece_audio, static_cast<float>(res.sample_rate), 5.0f, 8.0f);
            }
            res.audio_f32.insert(res.audio_f32.end(), piece_audio.begin(), piece_audio.end());
        }
        const auto td1 = std::chrono::steady_clock::now();
        res.dsp_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
    }

    const auto td2 = std::chrono::steady_clock::now();
    if (opts.studio_fx && !res.audio_f32.empty()) {
        dsp::StudioFxConfig fxc = opts.fx_config;
        fxc.sample_rate_hz = static_cast<float>(res.sample_rate);
        dsp::StudioFxChain fx(fxc);
        fx.process_inplace(res.audio_f32);
    }
    dsp::StudioFxChain::float_to_pcm16(res.audio_f32, res.audio_pcm16);
    const auto td3 = std::chrono::steady_clock::now();
    res.dsp_ms   += std::chrono::duration<double, std::milli>(td3 - td2).count();
    res.total_ms  = std::chrono::duration<double, std::milli>(td3 - t0).count();
    return res;
}

bool ReverbTtsModel::synthesize_streaming_with_dac(
    ReverbTtsModel &                                              model,
    HiggsDacDecoder &                                             dac,
    const std::string &                                           text,
    const VoiceProfile &                                          voice,
    const SynthesisOptions &                                      opts,
    const std::function<bool(std::span<const int16_t>, uint32_t)> & on_pcm_chunk,
    SynthesisResult *                                             out_stats) {
    const auto t0 = std::chrono::steady_clock::now();
    SynthesisResult res;
    res.sample_rate = dac.config().sample_rate;

    const bool is_omni = model.is_omnivoice();
    const auto pre = PronunciationLexicon::preprocess_inline(text, /*for_phoneme_engine=*/false);
    const std::string no_breeze_cues = VoiceDirectives::strip_breeze_parenthetical_cues(pre.text);
    const std::string target_lang = resolve_target_language(no_breeze_cues, voice.language, opts.language, is_omni);
    const std::string respelled = PronunciationLexicon::global().apply_text_respellings(no_breeze_cues, /*allow_native_script=*/is_omni);
    const std::string cleaned = (is_omni && !VoiceDirectives::is_reverb_native_language(target_lang))
        ? BpeTokenizer::clean_text(respelled, /*keep_brackets=*/true)
        : TextNormalizer::normalize(respelled, target_lang);
    const std::string ref_text = voice.n_frames > 0 ? voice.transcript : std::string("Nice to meet you.");
    const int ref_pace = voice.n_frames > 0 ? voice.pace_frames() : 25;
    const auto pieces = BpeTokenizer::split_text(cleaned, ref_text, ref_pace);

    std::unique_ptr<dsp::StudioFxChain> fx;
    if (opts.studio_fx) {
        dsp::StudioFxConfig fxc = opts.fx_config;
        fxc.sample_rate_hz = static_cast<float>(res.sample_rate);
        fx = std::make_unique<dsp::StudioFxChain>(fxc);
    }

    bool ok = true;
    const float eff_end_cut_s = is_omni ? 0.0f : opts.end_cut_s;
    const size_t cut_n = static_cast<size_t>(std::max(0.0f, eff_end_cut_s) * static_cast<float>(res.sample_rate));
    for (size_t p_idx = 0; p_idx < pieces.size() && ok; ++p_idx) {
        ReverbSamplerConfig scfg = opts.sampler;
        scfg.seed += static_cast<int>(p_idx);

        int F = 0;
        ReverbGenStats gstats{};
        auto codes = model.generate_codes(pieces[p_idx], voice, scfg, &F, &gstats, target_lang);

        res.llm_stats.tokenize_ms   += gstats.tokenize_ms;
        res.llm_stats.prefill_ms    += gstats.prefill_ms;
        res.llm_stats.main_steps_ms += gstats.main_steps_ms;
        res.llm_stats.polish_ms     += gstats.polish_ms;
        res.llm_stats.sampler_ms    += gstats.sampler_ms;
        res.llm_stats.total_ms      += gstats.total_ms;
        res.llm_stats.prefix_tokens  = gstats.prefix_tokens;
        res.llm_stats.target_frames += gstats.target_frames;
        res.llm_stats.steps          = gstats.steps;

        std::vector<float> pending;
        std::vector<int16_t> pcm_buf;
        HiggsDacDecodeStats dstats{};
        ok = dac.decode_chunked(
            codes,
            static_cast<size_t>(F),
            [&](std::span<const float> chunk_f32) -> bool {
                const auto td0 = std::chrono::steady_clock::now();
                pending.insert(pending.end(), chunk_f32.begin(), chunk_f32.end());
                if (pending.size() <= cut_n) {
                    res.dsp_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                    return true;
                }
                const size_t emit_n = pending.size() - cut_n;
                std::vector<float> emit_f(pending.begin(), pending.begin() + static_cast<std::ptrdiff_t>(emit_n));
                pending.erase(pending.begin(), pending.begin() + static_cast<std::ptrdiff_t>(emit_n));
                if (fx) {
                    fx->process_inplace(emit_f);
                }
                dsp::StudioFxChain::float_to_pcm16(emit_f, pcm_buf);
                res.dsp_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                return on_pcm_chunk ? on_pcm_chunk(pcm_buf, res.sample_rate) : true;
            },
            /*chunk_frames=*/32,
            /*halo_frames=*/10,
            &dstats);

        res.dac_stats.graph_build_ms += dstats.graph_build_ms;
        res.dac_stats.compute_ms     += dstats.compute_ms;
        res.dac_stats.total_ms       += dstats.total_ms;
        res.dac_stats.n_frames       += dstats.n_frames;
        res.dac_stats.n_samples      += dstats.n_samples;
    }

    res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_stats) *out_stats = std::move(res);
    return ok;
}

// ============================================================================
// End-to-End ReverbPipeline (ReverbTtsModel + HiggsDacDecoder + StudioFxChain)
// ============================================================================

bool ReverbPipeline::load_dac_only(
    const std::string & dac_gguf,
    ReverbLoadOptions   opts,
    std::string *       err) {
    if (dac_.is_loaded()) return true;
    HiggsDacLoadOptions dac_opts;
    const bool dac_gpu      = opts.use_vulkan && !opts.vocoder_force_cpu;
    dac_opts.use_vulkan     = dac_gpu;
    dac_opts.gpu_device     = opts.gpu_device;
    dac_opts.cpu_threads    = opts.cpu_threads;
    dac_opts.shared_backend = dac_gpu ? (opts.shared_backend ? opts.shared_backend : reverb_.raw_backend()) : nullptr;
    dac_opts.shared_allocr  = dac_gpu ? (opts.shared_allocr ? opts.shared_allocr : reverb_.raw_allocr()) : nullptr;
    return dac_.load(dac_gguf, dac_opts, err);
}

bool ReverbPipeline::load_model_only(
    const std::string & reverb_gguf,
    ReverbLoadOptions   opts,
    std::string *       err) {
    if (reverb_.is_loaded()) return true;
    return reverb_.load(reverb_gguf, opts, err);
}

void ReverbPipeline::unload_model_only() {
    reverb_.unload();
}

bool ReverbPipeline::load(
    const std::string & reverb_gguf,
    const std::string & dac_gguf,
    ReverbLoadOptions   opts,
    std::string *       err) {
    if (!reverb_.load(reverb_gguf, opts, err)) {
        return false;
    }
    if (!load_dac_only(dac_gguf, opts, err)) {
        return false;
    }
    return true;
}

bool ReverbPipeline::is_loaded() const noexcept {
    return reverb_.is_loaded() && dac_.is_loaded();
}

void ReverbPipeline::unload() {
    dac_.unload();
    reverb_.unload();
}

SynthesisResult ReverbPipeline::synthesize(
    const std::string &      text,
    const VoiceProfile &     voice,
    const SynthesisOptions & opts) {
    return ReverbTtsModel::synthesize_with_dac(reverb_, dac_, text, voice, opts);
}

bool ReverbPipeline::synthesize_streaming(
    const std::string &                                           text,
    const VoiceProfile &                                          voice,
    const SynthesisOptions &                                      opts,
    const std::function<bool(std::span<const int16_t>, uint32_t)> & on_pcm_chunk,
    SynthesisResult *                                             out_stats) {
    return ReverbTtsModel::synthesize_streaming_with_dac(reverb_, dac_, text, voice, opts, on_pcm_chunk, out_stats);
}

} // namespace llama_voice
