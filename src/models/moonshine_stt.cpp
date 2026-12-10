#include "llama_voice/moonshine_stt.hpp"
#include "llama_voice/reverb_tts.hpp"
#include "llama_voice/vad.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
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
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace llama_voice {

namespace {

struct EncLayerWeights {
    ggml_tensor * norm_attn = nullptr;
    ggml_tensor * q         = nullptr;
    ggml_tensor * k         = nullptr; // unfused fallback
    ggml_tensor * v         = nullptr; // unfused fallback
    ggml_tensor * kv        = nullptr; // load-time fused [D, 2*D] (k|v), 0 extra VRAM!
    ggml_tensor * out       = nullptr;
    ggml_tensor * norm_ffn  = nullptr;
    ggml_tensor * fc1_w     = nullptr;
    ggml_tensor * fc1_b     = nullptr;
    ggml_tensor * fc2_w     = nullptr;
    ggml_tensor * fc2_b     = nullptr;
};

struct DecLayerWeights {
    ggml_tensor * norm_self  = nullptr;
    ggml_tensor * self_q     = nullptr; // unfused fallback
    ggml_tensor * self_k     = nullptr; // unfused fallback
    ggml_tensor * self_v     = nullptr; // unfused fallback
    ggml_tensor * self_qkv   = nullptr; // load-time fused [D, 3*D] (q|k|v), 0 extra VRAM!
    ggml_tensor * self_out   = nullptr;
    ggml_tensor * norm_cross = nullptr;
    ggml_tensor * cross_q    = nullptr;
    ggml_tensor * cross_k    = nullptr; // unfused fallback
    ggml_tensor * cross_v    = nullptr; // unfused fallback
    ggml_tensor * cross_kv   = nullptr; // load-time fused [D, 2*D] (k|v), 0 extra VRAM!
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

// Build F16 streaming sliding-window mask [K_total, GGML_PAD(Q_len, 64)]
// where query q corresponds to index (prev_len + q) within keys [0 .. prev_len + K_new - 1].
std::vector<ggml_fp16_t> build_streaming_window_mask(int Q_len, int prev_len, int K_total, int left_w, int right_w) {
    const int64_t Q_pad = GGML_PAD(Q_len, 64);
    std::vector<float> row_f32(static_cast<size_t>(K_total));
    std::vector<ggml_fp16_t> out(static_cast<size_t>(K_total) * static_cast<size_t>(Q_pad));
    const float neg_inf = -std::numeric_limits<float>::infinity();

    for (int64_t q = 0; q < Q_pad; ++q) {
        const int qi = prev_len + ((q < Q_len) ? static_cast<int>(q) : (Q_len - 1));
        for (int k = 0; k < K_total; ++k) {
            const int dist = qi - k;
            const bool allow = (dist >= 0 && dist < left_w) || (dist < 0 && -dist < right_w);
            row_f32[static_cast<size_t>(k)] = allow ? 0.0f : neg_inf;
        }
        ggml_fp32_to_fp16_row(row_f32.data(), out.data() + static_cast<size_t>(q) * K_total, K_total);
    }
    return out;
}

} // namespace

struct MoonshineSttModel::Impl {
    MoonshineConfig cfg;
    std::string     backend_name_str;
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int32_t> vocab_to_id;
    std::unordered_map<std::string, int>     bpe_ranks;
    float           comp_k = 0.55f;

    ggml_backend_t        backend      = nullptr;
    bool                  owns_backend = true;
    ggml_context *        ctx_weights  = nullptr;
    ggml_backend_buffer_t buf_weights  = nullptr;
    ggml_gallocr_t        allocr       = nullptr;
    bool                  owns_allocr  = true;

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
    std::vector<uint8_t>       dec_ctx_buf;

    // Dynamic contextual hotword prefix trie (100% caller-supplied, zero hardcoded words)
    struct HotwordTrieNode {
        std::vector<std::pair<int32_t, int>> children; // (token_id, child_node_idx)
        bool  terminal   = false;
        float step_boost = 0.0f;
    };
    MoonshineDecodeOptions       decode_opts;
    std::vector<std::string>     hotword_phrases;
    std::vector<HotwordTrieNode> hotword_trie;
    std::vector<float>           logits_buf;

    // Persistent cached static-shape decoder graph (zero ggml_init / zero gallocr per token!)
    ggml_gallocr_t             dec_allocr      = nullptr;
    ggml_context *             dec_cache_ctx   = nullptr;
    ggml_cgraph *              dec_cache_gf    = nullptr;
    std::vector<uint8_t>       dec_cache_buf;
    ggml_tensor *              dec_t_tok       = nullptr;
    ggml_tensor *              dec_t_pos       = nullptr;
    ggml_tensor *              dec_t_slot      = nullptr;
    ggml_tensor *              dec_t_mask      = nullptr;
    ggml_tensor *              dec_t_score_tok = nullptr;
    ggml_tensor *              dec_best_t      = nullptr;
    ggml_tensor *              dec_best_p      = nullptr;
    ggml_tensor *              dec_score_p     = nullptr;
    ggml_tensor *              dec_logits      = nullptr;
    int                        dec_cache_T2    = 0;
    int                        dec_cache_win   = 0;
    bool                       dec_cache_prob  = false;
    bool                       dec_cache_logits = false;
    bool                       use_fused_stream = true;
    bool                       use_cached_dec   = true;

    // Incremental streaming encoder state (exact conv history + per-layer sliding KV + lookahead)
    struct StreamLayerState {
        std::vector<float>       lookahead; // [look_n * enc_d_model]
        int                      look_n = 0;
        std::vector<ggml_fp16_t> kv_k;      // [enc_n_heads * prev_n * enc_head_dim] (layout [hd, prev_n, H])
        std::vector<ggml_fp16_t> kv_v;
        int                      prev_n = 0;
    };
    struct StreamState {
        std::vector<float>            pcm_pending;
        std::vector<float>            conv1_hist; // [4 * enc_d_model] -> layout [4, enc_d_model]
        std::vector<float>            conv2_hist; // [4 * 2 * enc_d_model] -> layout [4, 2*enc_d_model]
        std::vector<StreamLayerState> layers;
        std::vector<float>            enc_accum;  // finalized post-adapter [640, T2_total]
        int                           total_t2   = 0;
        size_t                        total_pcm  = 0;
        double                        push_ms    = 0.0;
    };
    StreamState stream;

    ~Impl() { reset(); }

    void free_dec_graph_cache() {
        if (dec_cache_ctx) { ggml_free(dec_cache_ctx); dec_cache_ctx = nullptr; }
        dec_cache_gf     = nullptr;
        dec_t_tok        = nullptr;
        dec_t_pos        = nullptr;
        dec_t_slot       = nullptr;
        dec_t_mask       = nullptr;
        dec_t_score_tok  = nullptr;
        dec_best_t       = nullptr;
        dec_best_p       = nullptr;
        dec_score_p      = nullptr;
        dec_logits       = nullptr;
        dec_cache_T2     = 0;
        dec_cache_win    = 0;
        dec_cache_prob   = false;
        dec_cache_logits = false;
    }

    void free_caches() {
        free_dec_graph_cache();
        if (buf_cross) { ggml_backend_buffer_free(buf_cross); buf_cross = nullptr; }
        if (ctx_cross) { ggml_free(ctx_cross); ctx_cross = nullptr; }
        k_cross.clear(); v_cross.clear(); cross_T2 = 0;

        if (buf_self) { ggml_backend_buffer_free(buf_self); buf_self = nullptr; }
        if (ctx_self) { ggml_free(ctx_self); ctx_self = nullptr; }
        k_self.clear(); v_self.clear(); self_cap = 0;
    }

    static std::string trim_copy(const std::string & s) {
        size_t a = 0;
        while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
        size_t b = s.size();
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
        return s.substr(a, b - a);
    }

    static std::string to_lower_ascii(const std::string & s) {
        std::string out = s;
        for (char & c : out) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        return out;
    }

    static std::string to_title_ascii(const std::string & s) {
        std::string out = to_lower_ascii(s);
        bool cap = true;
        for (char & c : out) {
            if (c == ' ' || c == '-' || c == '\t') {
                cap = true;
            } else if (cap && c >= 'a' && c <= 'z') {
                c = static_cast<char>(c - 'a' + 'A');
                cap = false;
            } else {
                cap = false;
            }
        }
        return out;
    }

    int find_trie_child(int node_idx, int32_t tok) const {
        if (node_idx < 0 || static_cast<size_t>(node_idx) >= hotword_trie.size()) return -1;
        for (const auto & kv : hotword_trie[static_cast<size_t>(node_idx)].children) {
            if (kv.first == tok) return kv.second;
        }
        return -1;
    }

    struct TrieStep {
        int   next_node    = 0;
        float next_pending = 0.0f;
        float score_delta  = 0.0f;
    };

    TrieStep step_hotword_trie(int cur_node, float cur_pending, int32_t tok) const {
        if (hotword_trie.size() <= 1) return {0, 0.0f, 0.0f};
        int ch = find_trie_child(cur_node, tok);
        if (ch >= 0) {
            const auto & cn = hotword_trie[static_cast<size_t>(ch)];
            const float add = cn.step_boost;
            if (cn.terminal) {
                // Commit accumulated boost; keep node active only if longer phrases continue from here
                return {cn.children.empty() ? 0 : ch, 0.0f, add};
            }
            return {ch, cur_pending + add, add};
        }
        // Prefix aborted: refund temporary pending boost and check if tok starts a new hotword from root
        const float refund = -cur_pending;
        if (cur_node != 0) {
            int ch0 = find_trie_child(0, tok);
            if (ch0 >= 0) {
                const auto & cn0 = hotword_trie[static_cast<size_t>(ch0)];
                const float add0 = cn0.step_boost;
                if (cn0.terminal) {
                    return {cn0.children.empty() ? 0 : ch0, 0.0f, refund + add0};
                }
                return {ch0, add0, refund + add0};
            }
        }
        return {0, 0.0f, refund};
    }

    void decode_sequence(
        int                  max_tokens,
        bool                 use_context,
        std::vector<int32_t> & out_tokens,
        float                & out_avg_logprob,
        float                & out_avg_prob) {
        out_tokens.clear();
        out_avg_logprob = 0.0f;
        out_avg_prob    = 1.0f;
        if (max_tokens <= 0) return;

        const bool has_hw = use_context && hotword_trie.size() > 1 && decode_opts.hotword_boost > 0.0f;
        const int  eff_beam = use_context
            ? std::clamp(has_hw ? std::max(decode_opts.beam_size, 3) : decode_opts.beam_size, 1, 6)
            : 1;

        // Fast zero-overhead greedy path (bit-identical to prior releases when beam==1 and no hotwords)
        if (!use_cached_dec || (eff_beam <= 1 && !has_hw)) {
            alloc_self_cache(max_tokens + 2);
            int32_t cur_tok = cfg.bos_id;
            double sum_lp   = 0.0;
            double sum_prob = 0.0;
            for (int pos = 0; pos < max_tokens; ++pos) {
                float tok_prob = 1.0f;
                const int32_t next_tok = decode_step(cur_tok, pos, &tok_prob, max_tokens);
                if (next_tok == cfg.eos_id) break;
                out_tokens.push_back(next_tok);
                const float clamped = std::clamp(tok_prob, 1e-7f, 1.0f);
                sum_lp   += std::log(static_cast<double>(clamped));
                sum_prob += static_cast<double>(clamped);
                cur_tok = next_tok;
            }
            if (!out_tokens.empty()) {
                out_avg_logprob = static_cast<float>(sum_lp / static_cast<double>(out_tokens.size()));
                out_avg_prob    = static_cast<float>(sum_prob / static_cast<double>(out_tokens.size()));
            }
            return;
        }

        // Prefix-shared Tree-KV Beam Search + Exact Refund-on-Abort Prefix-Trie Shallow Fusion
        const int win_len = std::min(512, std::max(64, static_cast<int>(GGML_PAD(max_tokens * eff_beam + 16, 64))));
        alloc_self_cache(win_len);

        struct Beam {
            std::vector<int32_t> tokens;
            std::vector<int>     kv_slots;
            float                score         = 0.0f;
            float                raw_lp_sum    = 0.0f;
            float                raw_prob_sum  = 0.0f;
            int                  trie_node     = 0;
            float                pending_boost = 0.0f;
        };

        const int   V           = static_cast<int>(cfg.vocab_size);
        const int   top_k       = std::max(eff_beam + 3, 8);
        const float prune_m     = std::max(1.0f, decode_opts.beam_prune_margin);
        const float hw_gate_m   = decode_opts.hotword_boost + prune_m + 1.5f;
        const float len_pen     = std::clamp(decode_opts.length_penalty, 0.0f, 1.5f);

        auto compute_log_z = [&](const std::vector<float> & lg, float & max_l) -> float {
            max_l = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < V; ++i) {
                if (lg[static_cast<size_t>(i)] > max_l) max_l = lg[static_cast<size_t>(i)];
            }
            double sum_exp = 0.0;
            const float floor_l = max_l - 20.0f;
            for (int i = 0; i < V; ++i) {
                const float x = lg[static_cast<size_t>(i)];
                if (x > floor_l) sum_exp += std::exp(static_cast<double>(x - max_l));
            }
            return max_l + static_cast<float>(std::log(std::max(sum_exp, 1e-30)));
        };

        auto collect_candidates = [&](const std::vector<float> & lg, float max_l, int trie_node, std::vector<int32_t> & cands) {
            cands.clear();
            // Partial top-K by raw logit (O(V * K) with tiny K <= 9, avoids sorting 32768)
            std::pair<float, int32_t> top[12];
            const int K = std::min(top_k, 12);
            int n_top = 0;
            for (int i = 0; i < V; ++i) {
                const float v = lg[static_cast<size_t>(i)];
                if (n_top < K || v > top[n_top - 1].first) {
                    int p = (n_top < K) ? n_top++ : (K - 1);
                    while (p > 0 && v > top[p - 1].first) {
                        top[p] = top[p - 1];
                        --p;
                    }
                    top[p] = {v, static_cast<int32_t>(i)};
                }
            }
            for (int i = 0; i < n_top; ++i) cands.push_back(top[i].second);
            auto maybe_add = [&](int32_t tok) {
                if (tok < 0 || tok >= V) return;
                if (std::find(cands.begin(), cands.end(), tok) == cands.end()) cands.push_back(tok);
            };
            if (cfg.eos_id >= 0 && cfg.eos_id < V && lg[static_cast<size_t>(cfg.eos_id)] >= max_l - 10.0f) {
                maybe_add(cfg.eos_id);
            }
            if (has_hw) {
                const float min_l = max_l - hw_gate_m;
                if (trie_node >= 0 && static_cast<size_t>(trie_node) < hotword_trie.size()) {
                    for (const auto & kv : hotword_trie[static_cast<size_t>(trie_node)].children) {
                        if (kv.first >= 0 && kv.first < V && lg[static_cast<size_t>(kv.first)] >= min_l) {
                            maybe_add(kv.first);
                        }
                    }
                }
                if (trie_node != 0) {
                    for (const auto & kv : hotword_trie[0].children) {
                        if (kv.first >= 0 && kv.first < V && lg[static_cast<size_t>(kv.first)] >= min_l) {
                            maybe_add(kv.first);
                        }
                    }
                }
            }
        };

        auto norm_score = [&](const Beam & b) -> float {
            const float n = std::max(1.0f, static_cast<float>(b.tokens.size()));
            return b.score / std::pow(n, len_pen);
        };

        std::vector<Beam>    active;
        std::vector<Beam>    finished;
        std::vector<int32_t> cands;
        cands.reserve(32);

        // Step pos = 0: evaluate BOS once in shared slot 0
        int next_kv_slot = 0;
        const int bos_slot = next_kv_slot++;
        const int bos_anc[1] = {bos_slot};
        decode_step_tree(cfg.bos_id, /*rope_pos=*/0, bos_slot, bos_anc, win_len, logits_buf);
        float max_l = 0.0f;
        float log_z = compute_log_z(logits_buf, max_l);
        collect_candidates(logits_buf, max_l, 0, cands);

        for (int32_t tok : cands) {
            if (tok == cfg.bos_id || tok == cfg.pad_id) continue;
            const float lp = logits_buf[static_cast<size_t>(tok)] - log_z;
            if (tok == cfg.eos_id) {
                Beam fb;
                fb.score = lp;
                finished.push_back(std::move(fb));
                continue;
            }
            const TrieStep ts = step_hotword_trie(0, 0.0f, tok);
            Beam nb;
            nb.tokens.push_back(tok);
            nb.kv_slots.push_back(bos_slot);
            nb.score         = lp + ts.score_delta;
            nb.raw_lp_sum    = lp;
            nb.raw_prob_sum  = std::exp(std::max(lp, -20.0f));
            nb.trie_node     = ts.next_node;
            nb.pending_boost = ts.next_pending;
            active.push_back(std::move(nb));
        }

        auto prune_active = [&]() {
            if (active.empty()) return;
            std::sort(active.begin(), active.end(), [](const Beam & a, const Beam & b) {
                return a.score > b.score;
            });
            float lead_raw = -std::numeric_limits<float>::infinity();
            for (const auto & b : active) lead_raw = std::max(lead_raw, b.raw_lp_sum);
            const float eff_m = has_hw
                ? std::max(prune_m, decode_opts.hotword_max_boost + 3.0f)
                : prune_m;
            const float cutoff = active[0].score - eff_m;
            std::vector<Beam> kept;
            kept.reserve(static_cast<size_t>(eff_beam));
            for (auto & b : active) {
                if (kept.size() >= static_cast<size_t>(eff_beam)) break;
                if (kept.empty() || b.score >= cutoff || b.raw_lp_sum >= lead_raw - prune_m) {
                    kept.push_back(std::move(b));
                }
            }
            active = std::move(kept);
        };
        prune_active();

        // Steps pos = 1 .. max_tokens - 1
        for (int pos = 1; pos < max_tokens && !active.empty(); ++pos) {
            if (next_kv_slot >= win_len) break;
            if (next_kv_slot + static_cast<int>(active.size()) > win_len) {
                active.resize(1); // Gracefully collapse to greedy leader if tree approaches capacity
            }
            if (finished.size() >= static_cast<size_t>(eff_beam)) {
                float best_fin = -std::numeric_limits<float>::infinity();
                for (const auto & fb : finished) best_fin = std::max(best_fin, norm_score(fb));
                const float active_ub = (active[0].score + (has_hw ? decode_opts.hotword_max_boost : 0.0f)) /
                    std::pow(std::max(1.0f, static_cast<float>(pos)), len_pen);
                if (active_ub < best_fin - 0.5f) break;
            }

            std::vector<Beam> next_active;
            next_active.reserve(active.size() * 6u);

            for (const auto & b : active) {
                const int my_slot = next_kv_slot++;
                std::vector<int> anc = b.kv_slots;
                anc.push_back(my_slot);

                decode_step_tree(b.tokens.back(), pos, my_slot, anc, win_len, logits_buf);
                float ml = 0.0f;
                float lz = compute_log_z(logits_buf, ml);
                collect_candidates(logits_buf, ml, b.trie_node, cands);

                for (int32_t tok : cands) {
                    if (tok == cfg.bos_id || tok == cfg.pad_id) continue;
                    const float lp = logits_buf[static_cast<size_t>(tok)] - lz;
                    if (tok == cfg.eos_id) {
                        Beam fb = b;
                        fb.score = b.score - b.pending_boost + lp;
                        fb.pending_boost = 0.0f;
                        finished.push_back(std::move(fb));
                        continue;
                    }
                    // Anti-repetition guard: penalize 4x identical token loops
                    const size_t ntok = b.tokens.size();
                    float rep_pen = 0.0f;
                    if (ntok >= 3 && b.tokens[ntok - 1] == tok && b.tokens[ntok - 2] == tok && b.tokens[ntok - 3] == tok) {
                        rep_pen = -6.0f;
                    }
                    const TrieStep ts = step_hotword_trie(b.trie_node, b.pending_boost, tok);
                    Beam nb;
                    nb.tokens = b.tokens;
                    nb.tokens.push_back(tok);
                    nb.kv_slots      = anc;
                    nb.score         = b.score + lp + ts.score_delta + rep_pen;
                    nb.raw_lp_sum    = b.raw_lp_sum + lp;
                    nb.raw_prob_sum  = b.raw_prob_sum + std::exp(std::max(lp, -20.0f));
                    nb.trie_node     = ts.next_node;
                    nb.pending_boost = ts.next_pending;
                    next_active.push_back(std::move(nb));
                }
            }
            active = std::move(next_active);
            prune_active();
        }

        const Beam * winner = nullptr;
        float best_val = -std::numeric_limits<float>::infinity();
        for (const auto & fb : finished) {
            const float s = norm_score(fb);
            if (!winner || s > best_val) {
                winner   = &fb;
                best_val = s;
            }
        }
        if (!winner && !active.empty()) {
            for (auto & ab : active) {
                ab.score -= ab.pending_boost;
                ab.pending_boost = 0.0f;
                const float s = norm_score(ab);
                if (!winner || s > best_val) {
                    winner   = &ab;
                    best_val = s;
                }
            }
        }
        if (winner && !winner->tokens.empty()) {
            out_tokens      = winner->tokens;
            const double inv_n = 1.0 / static_cast<double>(winner->tokens.size());
            out_avg_logprob = static_cast<float>(static_cast<double>(winner->raw_lp_sum) * inv_n);
            out_avg_prob    = static_cast<float>(static_cast<double>(winner->raw_prob_sum) * inv_n);
        }
    }

    void alloc_cross_cache(int T2) {
        if (cross_T2 == T2 && buf_cross) return;
        free_dec_graph_cache();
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
        free_dec_graph_cache();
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
        if (dec_allocr) { ggml_gallocr_free(dec_allocr); dec_allocr = nullptr; }
        if (allocr) {
            if (owns_allocr) ggml_gallocr_free(allocr);
            allocr      = nullptr;
            owns_allocr = true;
        }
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
        vocab_to_id.clear();
        bpe_ranks.clear();
    }

    void stream_reset_state() {
        stream.pcm_pending.clear();
        stream.conv1_hist.assign(4u * cfg.enc_d_model, 0.0f);
        stream.conv2_hist.assign(4u * cfg.enc_d_model * 2u, 0.0f);
        stream.layers.clear();
        stream.layers.resize(cfg.enc_n_layers);
        stream.enc_accum.clear();
        stream.total_t2  = 0;
        stream.total_pcm = 0;
        stream.push_ms   = 0.0;
    }

    // Run embedder on an exact multiple of 4*frame_len (320 samples) updating conv1_hist & conv2_hist!
    // Returns [enc_d_model, T2_chunk] (column-major GGML [D, T2] == row-major [T2, D]).
    std::vector<float> embed_chunk_streaming(std::span<const float> audio_16k, int & out_t2) {
        const int flen = static_cast<int>(cfg.frame_len);
        const int T0   = static_cast<int>(audio_16k.size()) / flen;
        out_t2 = 0;
        if (T0 < 4) return {};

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

        const size_t max_nodes = 512;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        ggml_tensor * t_feat   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, flen, T0);
        ggml_tensor * t_pad4_1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, cfg.enc_d_model);
        ggml_tensor * t_pad4_2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, cfg.enc_d_model * 2);
        ggml_set_input(t_feat);
        ggml_set_input(t_pad4_1);
        ggml_set_input(t_pad4_2);

        ggml_tensor * h    = ggml_silu(ctx, ggml_mul_mat(ctx, emb_linear, t_feat)); // [768, T0]
        ggml_tensor * h_t1 = ggml_cont(ctx, ggml_transpose(ctx, h));                // [T0, 768]
        ggml_tensor * h_p1 = ggml_concat(ctx, t_pad4_1, h_t1, 0);                   // [T0+4, 768]
        ggml_tensor * tail1 = ggml_cont(ctx, ggml_view_2d(ctx, h_p1, 4, cfg.enc_d_model, h_p1->nb[1],
                                                          static_cast<size_t>(T0) * sizeof(float)));
        ggml_tensor * im1  = ggml_im2col(ctx, emb_conv1_w, ggml_reshape_3d(ctx, h_p1, T0 + 4, cfg.enc_d_model, 1),
                                         2, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
        h = ggml_mul_mat(ctx,
                         ggml_reshape_2d(ctx, emb_conv1_w, 5 * cfg.enc_d_model, cfg.enc_d_model * 2),
                         ggml_reshape_2d(ctx, im1, 5 * cfg.enc_d_model, T1));
        h = ggml_silu(ctx, ggml_add(ctx, h, ggml_reshape_2d(ctx, emb_conv1_b, cfg.enc_d_model * 2, 1)));

        ggml_tensor * h_t2 = ggml_cont(ctx, ggml_transpose(ctx, h));                // [T1, 1536]
        ggml_tensor * h_p2 = ggml_concat(ctx, t_pad4_2, h_t2, 0);                   // [T1+4, 1536]
        ggml_tensor * tail2 = ggml_cont(ctx, ggml_view_2d(ctx, h_p2, 4, cfg.enc_d_model * 2, h_p2->nb[1],
                                                          static_cast<size_t>(T1) * sizeof(float)));
        ggml_tensor * im2  = ggml_im2col(ctx, emb_conv2_w, ggml_reshape_3d(ctx, h_p2, T1 + 4, cfg.enc_d_model * 2, 1),
                                         2, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
        h = ggml_mul_mat(ctx,
                         ggml_reshape_2d(ctx, emb_conv2_w, 5 * cfg.enc_d_model * 2, cfg.enc_d_model),
                         ggml_reshape_2d(ctx, im2, 5 * cfg.enc_d_model * 2, T2));
        h = ggml_add(ctx, h, ggml_reshape_2d(ctx, emb_conv2_b, cfg.enc_d_model, 1)); // [768, T2]

        ggml_set_output(tail1);
        ggml_set_output(tail2);
        ggml_set_output(h);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        ggml_build_forward_expand(gf, tail1);
        ggml_build_forward_expand(gf, tail2);
        ggml_build_forward_expand(gf, h);

        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: embed_chunk gallocr failed");
        }
        ggml_backend_tensor_set(t_feat, feat.data(), 0, feat.size() * sizeof(float));
        ggml_backend_tensor_set(t_pad4_1, stream.conv1_hist.data(), 0, stream.conv1_hist.size() * sizeof(float));
        ggml_backend_tensor_set(t_pad4_2, stream.conv2_hist.data(), 0, stream.conv2_hist.size() * sizeof(float));

        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: embed_chunk compute failed");
        }

        ggml_backend_tensor_get(tail1, stream.conv1_hist.data(), 0, stream.conv1_hist.size() * sizeof(float));
        ggml_backend_tensor_get(tail2, stream.conv2_hist.data(), 0, stream.conv2_hist.size() * sizeof(float));
        std::vector<float> out(static_cast<size_t>(T2) * cfg.enc_d_model);
        ggml_backend_tensor_get(h, out.data(), 0, out.size() * sizeof(float));
        ggml_free(ctx);
        out_t2 = T2;
        return out;
    }

    // Run ONE encoder transformer layer incrementally with exact left KV ring + right lookahead!
    // Consumes `cur_in` ([T_in, D]) and outputs `cur_out` ([T_out, D]) in-place.
    void run_enc_layer_streaming(uint32_t l, std::vector<float> & cur, int & cur_n, bool is_final) {
        const auto & lw   = enc_layers[l];
        auto &       st_l = stream.layers[l];
        const int    D    = static_cast<int>(cfg.enc_d_model);
        const int    H    = static_cast<int>(cfg.enc_n_heads);
        const int    Hd   = static_cast<int>(cfg.enc_head_dim);
        const int    left_w  = (l < cfg.sliding_windows.size()) ? cfg.sliding_windows[l].first : 16;
        const int    right_w = (l < cfg.sliding_windows.size()) ? cfg.sliding_windows[l].second : 0;
        const int    need_look = std::max(0, right_w - 1);
        const int    max_prev  = std::max(0, left_w - 1);

        // Prepend any buffered lookahead frames from previous chunk
        std::vector<float> inp;
        const int total_in = st_l.look_n + cur_n;
        if (total_in == 0) { cur.clear(); cur_n = 0; return; }
        inp.resize(static_cast<size_t>(total_in) * D);
        if (st_l.look_n > 0) {
            std::memcpy(inp.data(), st_l.lookahead.data(), static_cast<size_t>(st_l.look_n) * D * sizeof(float));
        }
        if (cur_n > 0) {
            std::memcpy(inp.data() + static_cast<size_t>(st_l.look_n) * D, cur.data(), static_cast<size_t>(cur_n) * D * sizeof(float));
        }

        const int emit_n = is_final ? total_in : std::max(0, total_in - need_look);
        const int keep_look = total_in - emit_n;
        st_l.lookahead.resize(static_cast<size_t>(keep_look) * D);
        if (keep_look > 0) {
            std::memcpy(st_l.lookahead.data(), inp.data() + static_cast<size_t>(emit_n) * D,
                        static_cast<size_t>(keep_look) * D * sizeof(float));
        }
        st_l.look_n = keep_look;

        if (emit_n == 0) {
            cur.clear();
            cur_n = 0;
            return;
        }

        const int prev_n  = st_l.prev_n;
        const int k_total = prev_n + total_in;
        const int64_t q_pad = GGML_PAD(emit_n, 64);

        const size_t max_nodes = 256;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        ggml_tensor * t_in   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, total_in);
        ggml_tensor * t_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, k_total, q_pad, 1, 1);
        ggml_set_input(t_in);
        ggml_set_input(t_mask);

        ggml_tensor * t_prev_k = nullptr;
        ggml_tensor * t_prev_v = nullptr;
        if (prev_n > 0) {
            t_prev_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hd, prev_n, H);
            t_prev_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hd, prev_n, H);
            ggml_set_input(t_prev_k);
            ggml_set_input(t_prev_v);
        }

        ggml_tensor * xn = ggml_mul(ctx, ggml_norm(ctx, t_in, 1e-5f), lw.norm_attn); // [D, total_in]
        ggml_tensor * k_src = nullptr;
        ggml_tensor * v_src = nullptr;
        if (lw.kv) {
            ggml_tensor * kv = ggml_mul_mat(ctx, lw.kv, xn); // [2*Hd*H, total_in]
            const size_t kv_dim_b = static_cast<size_t>(Hd * H) * sizeof(float);
            k_src = ggml_view_3d(ctx, kv, Hd, H, total_in, static_cast<size_t>(Hd) * sizeof(float), kv->nb[1], 0);
            v_src = ggml_view_3d(ctx, kv, Hd, H, total_in, static_cast<size_t>(Hd) * sizeof(float), kv->nb[1], kv_dim_b);
        } else {
            k_src = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.k, xn), Hd, H, total_in);
            v_src = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.v, xn), Hd, H, total_in);
        }
        ggml_tensor * k_new = ggml_cpy(ctx, ggml_permute(ctx, k_src, 0, 2, 1, 3),
            ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hd, total_in, H));
        ggml_tensor * v_new = ggml_cpy(ctx, ggml_permute(ctx, v_src, 0, 2, 1, 3),
            ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hd, total_in, H));

        ggml_tensor * k_all = (prev_n > 0) ? ggml_concat(ctx, t_prev_k, k_new, 1) : k_new; // [Hd, k_total, H]
        ggml_tensor * v_all = (prev_n > 0) ? ggml_concat(ctx, t_prev_v, v_new, 1) : v_new;

        // Slice emitted prefix [0..emit_n) for Q and residual
        ggml_tensor * xn_q  = (emit_n == total_in) ? xn : ggml_view_2d(ctx, xn, D, emit_n, xn->nb[1], 0);
        ggml_tensor * h_res = (emit_n == total_in) ? t_in : ggml_view_2d(ctx, t_in, D, emit_n, t_in->nb[1], 0);

        ggml_tensor * q = ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.q, xn_q), Hd, H, emit_n), 0, 2, 1, 3);
        const float scale = 1.0f / std::sqrt(static_cast<float>(Hd));
        ggml_tensor * ao = ggml_flash_attn_ext(ctx, q, k_all, v_all, t_mask, scale, 0.0f, 0.0f);
        ao = ggml_reshape_2d(ctx, ao, Hd * H, emit_n);
        ggml_tensor * h = ggml_add(ctx, h_res, ggml_mul_mat(ctx, lw.out, ao));

        ggml_tensor * fn = ggml_mul(ctx, ggml_norm(ctx, h, 1e-5f), lw.norm_ffn);
        ggml_tensor * ff = ggml_add(ctx, ggml_mul_mat(ctx, lw.fc1_w, fn), ggml_reshape_2d(ctx, lw.fc1_b, cfg.enc_ffn_dim, 1));
        ff = ggml_gelu_erf(ctx, ff);
        ff = ggml_add(ctx, ggml_mul_mat(ctx, lw.fc2_w, ff), ggml_reshape_2d(ctx, lw.fc2_b, D, 1));
        h  = ggml_add(ctx, h, ff);

        // Extract updated left KV history: last min(max_prev, prev_n + emit_n) frames of k_all[:, 0..prev_n+emit_n, :]
        const int new_prev = std::min(max_prev, prev_n + emit_n);
        const int kv_start = (prev_n + emit_n) - new_prev;
        ggml_tensor * next_k = nullptr;
        ggml_tensor * next_v = nullptr;
        if (!is_final && new_prev > 0) {
            next_k = ggml_cont(ctx, ggml_view_3d(ctx, k_all, Hd, new_prev, H,
                                                 k_all->nb[1], k_all->nb[2],
                                                 static_cast<size_t>(kv_start) * k_all->nb[1]));
            next_v = ggml_cont(ctx, ggml_view_3d(ctx, v_all, Hd, new_prev, H,
                                                 v_all->nb[1], v_all->nb[2],
                                                 static_cast<size_t>(kv_start) * v_all->nb[1]));
            ggml_set_output(next_k);
            ggml_set_output(next_v);
        }
        ggml_set_output(h);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        ggml_build_forward_expand(gf, h);
        if (next_k) {
            ggml_build_forward_expand(gf, next_k);
            ggml_build_forward_expand(gf, next_v);
        }

        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: streaming enc layer gallocr failed");
        }

        auto mask = build_streaming_window_mask(emit_n, prev_n, k_total, left_w, right_w);
        ggml_backend_tensor_set(t_in, inp.data(), 0, inp.size() * sizeof(float));
        ggml_backend_tensor_set(t_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
        if (prev_n > 0) {
            ggml_backend_tensor_set(t_prev_k, st_l.kv_k.data(), 0, st_l.kv_k.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(t_prev_v, st_l.kv_v.data(), 0, st_l.kv_v.size() * sizeof(ggml_fp16_t));
        }

        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: streaming enc layer compute failed");
        }

        if (next_k) {
            st_l.kv_k.resize(static_cast<size_t>(Hd) * new_prev * H);
            st_l.kv_v.resize(static_cast<size_t>(Hd) * new_prev * H);
            ggml_backend_tensor_get(next_k, st_l.kv_k.data(), 0, st_l.kv_k.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_get(next_v, st_l.kv_v.data(), 0, st_l.kv_v.size() * sizeof(ggml_fp16_t));
            st_l.prev_n = new_prev;
        }
        cur.resize(static_cast<size_t>(emit_n) * D);
        ggml_backend_tensor_get(h, cur.data(), 0, cur.size() * sizeof(float));
        cur_n = emit_n;
        ggml_free(ctx);
    }

    // Apply final_norm + adapter (pos_emb + proj) to newly emitted encoder frames [emit_n, 768] -> append [emit_n, 640]
    void run_adapter_chunk(const std::vector<float> & enc_h, int n_frames) {
        if (n_frames <= 0) return;
        const size_t max_nodes = 128;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        ggml_tensor * t_h   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.enc_d_model, n_frames);
        ggml_tensor * t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_frames);
        ggml_set_input(t_h);
        ggml_set_input(t_pos);

        ggml_tensor * h = ggml_mul(ctx, ggml_norm(ctx, t_h, 1e-5f), enc_final_norm);
        ggml_tensor * p = ggml_get_rows(ctx, adapter_pos_emb, t_pos);
        ggml_tensor * o = ggml_mul_mat(ctx, adapter_proj, ggml_add(ctx, h, p)); // [640, n_frames]
        ggml_set_output(o);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        ggml_build_forward_expand(gf, o);
        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: adapter chunk gallocr failed");
        }
        std::vector<int32_t> pos(static_cast<size_t>(n_frames));
        std::iota(pos.begin(), pos.end(), stream.total_t2);
        ggml_backend_tensor_set(t_h, enc_h.data(), 0, enc_h.size() * sizeof(float));
        ggml_backend_tensor_set(t_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: adapter chunk compute failed");
        }
        const size_t base = stream.enc_accum.size();
        stream.enc_accum.resize(base + static_cast<size_t>(n_frames) * cfg.dec_d_model);
        ggml_backend_tensor_get(o, stream.enc_accum.data() + base, 0,
                                static_cast<size_t>(n_frames) * cfg.dec_d_model * sizeof(float));
        stream.total_t2 += n_frames;
        ggml_free(ctx);
    }

    // Project accumulated adapter output [640, T2_total] into decoder cross-attention K/V caches (single GPU graph!)
    void build_cross_kv_from_accum() {
        const int T2 = stream.total_t2;
        if (T2 <= 0) return;
        alloc_cross_cache(T2);

        const size_t max_nodes = 512;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        ggml_tensor * t_h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.dec_d_model, T2);
        ggml_set_input(t_h);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        for (uint32_t l = 0; l < cfg.dec_n_layers; ++l) {
            const auto & dlw = dec_layers[l];
            ggml_tensor * kc_src = nullptr;
            ggml_tensor * vc_src = nullptr;
            if (dlw.cross_kv) {
                ggml_tensor * ckv = ggml_mul_mat(ctx, dlw.cross_kv, t_h); // [2*dec_d, T2]
                kc_src = ggml_view_3d(ctx, ckv, cfg.dec_head_dim, cfg.dec_n_heads, T2,
                                      static_cast<size_t>(cfg.dec_head_dim) * sizeof(float), ckv->nb[1], 0);
                vc_src = ggml_view_3d(ctx, ckv, cfg.dec_head_dim, cfg.dec_n_heads, T2,
                                      static_cast<size_t>(cfg.dec_head_dim) * sizeof(float), ckv->nb[1],
                                      static_cast<size_t>(cfg.dec_d_model) * sizeof(float));
            } else {
                kc_src = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, dlw.cross_k, t_h), cfg.dec_head_dim, cfg.dec_n_heads, T2);
                vc_src = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, dlw.cross_v, t_h), cfg.dec_head_dim, cfg.dec_n_heads, T2);
            }
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, kc_src, 0, 2, 1, 3), k_cross[l]));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, vc_src, 0, 2, 1, 3), v_cross[l]));
        }
        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: cross KV gallocr failed");
        }
        ggml_backend_tensor_set(t_h, stream.enc_accum.data(), 0, stream.enc_accum.size() * sizeof(float));
        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        ggml_free(ctx);
        if (st != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("MoonshineSttModel: cross KV compute failed");
        }
    }

    // Fused single-graph streaming chunk processor: runs embedder + ALL 14 encoder layers + adapter
    // (+ decoder cross-KV projection when is_final=true!) inside ONE single Vulkan graph submission
    // (17 GPU submits -> 1 submit, zero intermediate layer CPU<->GPU round-trips, 100% bit-exact!).
    int process_stream_chunk_fused(std::span<const float> audio_chunk, bool is_final) {
        const int flen = static_cast<int>(cfg.frame_len);
        const int D    = static_cast<int>(cfg.enc_d_model);
        const int H    = static_cast<int>(cfg.enc_n_heads);
        const int Hd   = static_cast<int>(cfg.enc_head_dim);
        const int T0   = static_cast<int>(audio_chunk.size()) / flen;
        const bool has_embed = (T0 >= 4);
        const int T1   = has_embed ? ((T0 - 1) / 2 + 1) : 0;
        const int T2_0 = has_embed ? ((T1 - 1) / 2 + 1) : 0;

        // 1. Precompute exact integer shapes for all 14 encoder layers on CPU (<1 us)
        struct LayerPlan {
            int look_in   = 0;
            int cur_in    = 0;
            int total_in  = 0;
            int emit_n    = 0;
            int keep_look = 0;
            int prev_n    = 0;
            int k_total   = 0;
            int new_prev  = 0;
            int kv_start  = 0;
            int left_w    = 16;
            int right_w   = 0;
        };
        std::vector<LayerPlan> plan(cfg.enc_n_layers);
        int cur_n = T2_0;
        bool any_work = has_embed;
        for (uint32_t l = 0; l < cfg.enc_n_layers; ++l) {
            auto & p = plan[l];
            const auto & st_l = stream.layers[l];
            p.left_w    = (l < cfg.sliding_windows.size()) ? cfg.sliding_windows[l].first : 16;
            p.right_w   = (l < cfg.sliding_windows.size()) ? cfg.sliding_windows[l].second : 0;
            const int need_look = std::max(0, p.right_w - 1);
            const int max_prev  = std::max(0, p.left_w - 1);
            p.look_in   = st_l.look_n;
            p.cur_in    = cur_n;
            p.total_in  = p.look_in + p.cur_in;
            if (p.total_in > 0) {
                any_work    = true;
                p.emit_n    = is_final ? p.total_in : std::max(0, p.total_in - need_look);
                p.keep_look = p.total_in - p.emit_n;
                p.prev_n    = st_l.prev_n;
                p.k_total   = p.prev_n + p.total_in;
                p.new_prev  = std::min(max_prev, p.prev_n + p.emit_n);
                p.kv_start  = (p.prev_n + p.emit_n) - p.new_prev;
            }
            cur_n = p.emit_n;
        }
        const int final_emit_n = cur_n;
        const int total_T2     = stream.total_t2 + final_emit_n;
        const bool build_cross = is_final && (total_T2 > 0);
        if (!any_work && !build_cross) return 0;

        // 2. Frame CMVN + asinh on CPU if we have audio frames
        std::vector<float> feat;
        if (has_embed) {
            feat.resize(static_cast<size_t>(T0) * flen);
            for (int t = 0; t < T0; ++t) {
                const float * src = audio_chunk.data() + static_cast<size_t>(t) * flen;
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
        }

        if (build_cross) {
            alloc_cross_cache(total_T2);
        }

        // 3. Build ONE unified ggml_cgraph across embedder + 14 layers + adapter (+ cross KV on final!)
        const size_t max_nodes = 4096;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});
        ggml_cgraph * gf   = ggml_new_graph_custom(ctx, max_nodes, false);

        ggml_tensor * t_feat = nullptr, * t_pad4_1 = nullptr, * t_pad4_2 = nullptr;
        ggml_tensor * tail1  = nullptr, * tail2    = nullptr;
        ggml_tensor * cur_t  = nullptr;

        if (has_embed) {
            t_feat   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, flen, T0);
            t_pad4_1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, D);
            t_pad4_2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, D * 2);
            ggml_set_input(t_feat);
            ggml_set_input(t_pad4_1);
            ggml_set_input(t_pad4_2);

            ggml_tensor * h    = ggml_silu(ctx, ggml_mul_mat(ctx, emb_linear, t_feat));
            ggml_tensor * h_t1 = ggml_cont(ctx, ggml_transpose(ctx, h));
            ggml_tensor * h_p1 = ggml_concat(ctx, t_pad4_1, h_t1, 0);
            tail1 = ggml_cont(ctx, ggml_view_2d(ctx, h_p1, 4, D, h_p1->nb[1], static_cast<size_t>(T0) * sizeof(float)));
            ggml_tensor * im1  = ggml_im2col(ctx, emb_conv1_w, ggml_reshape_3d(ctx, h_p1, T0 + 4, D, 1),
                                             2, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
            h = ggml_mul_mat(ctx,
                             ggml_reshape_2d(ctx, emb_conv1_w, 5 * D, D * 2),
                             ggml_reshape_2d(ctx, im1, 5 * D, T1));
            h = ggml_silu(ctx, ggml_add(ctx, h, ggml_reshape_2d(ctx, emb_conv1_b, D * 2, 1)));

            ggml_tensor * h_t2 = ggml_cont(ctx, ggml_transpose(ctx, h));
            ggml_tensor * h_p2 = ggml_concat(ctx, t_pad4_2, h_t2, 0);
            tail2 = ggml_cont(ctx, ggml_view_2d(ctx, h_p2, 4, D * 2, h_p2->nb[1], static_cast<size_t>(T1) * sizeof(float)));
            ggml_tensor * im2  = ggml_im2col(ctx, emb_conv2_w, ggml_reshape_3d(ctx, h_p2, T1 + 4, D * 2, 1),
                                             2, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
            h = ggml_mul_mat(ctx,
                             ggml_reshape_2d(ctx, emb_conv2_w, 5 * D * 2, D),
                             ggml_reshape_2d(ctx, im2, 5 * D * 2, T2_0));
            cur_t = ggml_add(ctx, h, ggml_reshape_2d(ctx, emb_conv2_b, D, 1));
            if (!is_final) {
                ggml_set_output(tail1);
                ggml_set_output(tail2);
                ggml_build_forward_expand(gf, tail1);
                ggml_build_forward_expand(gf, tail2);
            }
        }

        std::vector<ggml_tensor *> t_look_in(cfg.enc_n_layers, nullptr);
        std::vector<ggml_tensor *> t_look_out(cfg.enc_n_layers, nullptr);
        std::vector<ggml_tensor *> t_prev_k(cfg.enc_n_layers, nullptr);
        std::vector<ggml_tensor *> t_prev_v(cfg.enc_n_layers, nullptr);
        std::vector<ggml_tensor *> t_next_k(cfg.enc_n_layers, nullptr);
        std::vector<ggml_tensor *> t_next_v(cfg.enc_n_layers, nullptr);
        std::vector<ggml_tensor *> t_mask(cfg.enc_n_layers, nullptr);
        const float scale = 1.0f / std::sqrt(static_cast<float>(Hd));

        for (uint32_t l = 0; l < cfg.enc_n_layers; ++l) {
            const auto & p  = plan[l];
            const auto & lw = enc_layers[l];
            if (p.total_in == 0) {
                cur_t = nullptr;
                continue;
            }
            ggml_tensor * inp_l = nullptr;
            if (p.look_in > 0) {
                t_look_in[l] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, p.look_in);
                ggml_set_input(t_look_in[l]);
                inp_l = (p.cur_in > 0 && cur_t) ? ggml_concat(ctx, t_look_in[l], cur_t, 1) : t_look_in[l];
            } else {
                inp_l = cur_t;
            }
            if (p.keep_look > 0) {
                t_look_out[l] = ggml_cont(ctx, ggml_view_2d(ctx, inp_l, D, p.keep_look, inp_l->nb[1],
                                                            static_cast<size_t>(p.emit_n) * inp_l->nb[1]));
                ggml_set_output(t_look_out[l]);
                ggml_build_forward_expand(gf, t_look_out[l]);
            }
            if (p.emit_n == 0) {
                cur_t = nullptr;
                continue;
            }

            const int64_t q_pad = GGML_PAD(p.emit_n, 64);
            t_mask[l] = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, p.k_total, q_pad, 1, 1);
            ggml_set_input(t_mask[l]);
            if (p.prev_n > 0) {
                t_prev_k[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hd, p.prev_n, H);
                t_prev_v[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hd, p.prev_n, H);
                ggml_set_input(t_prev_k[l]);
                ggml_set_input(t_prev_v[l]);
            }

            ggml_tensor * xn = ggml_mul(ctx, ggml_norm(ctx, inp_l, 1e-5f), lw.norm_attn);
            ggml_tensor * k_src = nullptr;
            ggml_tensor * v_src = nullptr;
            if (lw.kv) {
                ggml_tensor * kv = ggml_mul_mat(ctx, lw.kv, xn); // [2*Hd*H, total_in]
                const size_t kv_dim_b = static_cast<size_t>(Hd * H) * sizeof(float);
                k_src = ggml_view_3d(ctx, kv, Hd, H, p.total_in, static_cast<size_t>(Hd) * sizeof(float), kv->nb[1], 0);
                v_src = ggml_view_3d(ctx, kv, Hd, H, p.total_in, static_cast<size_t>(Hd) * sizeof(float), kv->nb[1], kv_dim_b);
            } else {
                k_src = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.k, xn), Hd, H, p.total_in);
                v_src = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.v, xn), Hd, H, p.total_in);
            }
            ggml_tensor * k_new = ggml_cpy(ctx, ggml_permute(ctx, k_src, 0, 2, 1, 3),
                ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hd, p.total_in, H));
            ggml_tensor * v_new = ggml_cpy(ctx, ggml_permute(ctx, v_src, 0, 2, 1, 3),
                ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hd, p.total_in, H));

            ggml_tensor * k_all = (p.prev_n > 0) ? ggml_concat(ctx, t_prev_k[l], k_new, 1) : k_new;
            ggml_tensor * v_all = (p.prev_n > 0) ? ggml_concat(ctx, t_prev_v[l], v_new, 1) : v_new;

            ggml_tensor * xn_q  = (p.emit_n == p.total_in) ? xn    : ggml_view_2d(ctx, xn, D, p.emit_n, xn->nb[1], 0);
            ggml_tensor * h_res = (p.emit_n == p.total_in) ? inp_l : ggml_view_2d(ctx, inp_l, D, p.emit_n, inp_l->nb[1], 0);

            ggml_tensor * q  = ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.q, xn_q), Hd, H, p.emit_n), 0, 2, 1, 3);
            ggml_tensor * ao = ggml_flash_attn_ext(ctx, q, k_all, v_all, t_mask[l], scale, 0.0f, 0.0f);
            ao = ggml_reshape_2d(ctx, ao, Hd * H, p.emit_n);
            ggml_tensor * h  = ggml_add(ctx, h_res, ggml_mul_mat(ctx, lw.out, ao));

            ggml_tensor * fn = ggml_mul(ctx, ggml_norm(ctx, h, 1e-5f), lw.norm_ffn);
            ggml_tensor * ff = ggml_add(ctx, ggml_mul_mat(ctx, lw.fc1_w, fn), ggml_reshape_2d(ctx, lw.fc1_b, cfg.enc_ffn_dim, 1));
            ff = ggml_gelu_erf(ctx, ff);
            ff = ggml_add(ctx, ggml_mul_mat(ctx, lw.fc2_w, ff), ggml_reshape_2d(ctx, lw.fc2_b, D, 1));
            cur_t = ggml_add(ctx, h, ff);

            if (!is_final && p.new_prev > 0) {
                t_next_k[l] = ggml_cont(ctx, ggml_view_3d(ctx, k_all, Hd, p.new_prev, H,
                                                          k_all->nb[1], k_all->nb[2],
                                                          static_cast<size_t>(p.kv_start) * k_all->nb[1]));
                t_next_v[l] = ggml_cont(ctx, ggml_view_3d(ctx, v_all, Hd, p.new_prev, H,
                                                          v_all->nb[1], v_all->nb[2],
                                                          static_cast<size_t>(p.kv_start) * v_all->nb[1]));
                ggml_set_output(t_next_k[l]);
                ggml_set_output(t_next_v[l]);
                ggml_build_forward_expand(gf, t_next_k[l]);
                ggml_build_forward_expand(gf, t_next_v[l]);
            }
        }

        ggml_tensor * t_pos        = nullptr;
        ggml_tensor * t_adapt_out  = nullptr;
        ggml_tensor * t_prev_accum = nullptr;

        if (final_emit_n > 0 && cur_t) {
            t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, final_emit_n);
            ggml_set_input(t_pos);
            ggml_tensor * hn = ggml_mul(ctx, ggml_norm(ctx, cur_t, 1e-5f), enc_final_norm);
            ggml_tensor * pe = ggml_get_rows(ctx, adapter_pos_emb, t_pos);
            t_adapt_out      = ggml_mul_mat(ctx, adapter_proj, ggml_add(ctx, hn, pe)); // [640, final_emit_n]
            if (!is_final) {
                ggml_set_output(t_adapt_out);
                ggml_build_forward_expand(gf, t_adapt_out);
            }
        }

        if (build_cross) {
            ggml_tensor * h_all = nullptr;
            if (stream.total_t2 > 0) {
                t_prev_accum = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.dec_d_model, stream.total_t2);
                ggml_set_input(t_prev_accum);
                h_all = t_adapt_out ? ggml_concat(ctx, t_prev_accum, t_adapt_out, 1) : t_prev_accum;
            } else {
                h_all = t_adapt_out;
            }
            for (uint32_t l = 0; l < cfg.dec_n_layers; ++l) {
                const auto & dlw = dec_layers[l];
                ggml_tensor * kc_src = nullptr;
                ggml_tensor * vc_src = nullptr;
                if (dlw.cross_kv) {
                    ggml_tensor * ckv = ggml_mul_mat(ctx, dlw.cross_kv, h_all);
                    kc_src = ggml_view_3d(ctx, ckv, cfg.dec_head_dim, cfg.dec_n_heads, total_T2,
                                          static_cast<size_t>(cfg.dec_head_dim) * sizeof(float), ckv->nb[1], 0);
                    vc_src = ggml_view_3d(ctx, ckv, cfg.dec_head_dim, cfg.dec_n_heads, total_T2,
                                          static_cast<size_t>(cfg.dec_head_dim) * sizeof(float), ckv->nb[1],
                                          static_cast<size_t>(cfg.dec_d_model) * sizeof(float));
                } else {
                    kc_src = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, dlw.cross_k, h_all), cfg.dec_head_dim, cfg.dec_n_heads, total_T2);
                    vc_src = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, dlw.cross_v, h_all), cfg.dec_head_dim, cfg.dec_n_heads, total_T2);
                }
                ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, kc_src, 0, 2, 1, 3), k_cross[l]));
                ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, vc_src, 0, 2, 1, 3), v_cross[l]));
            }
        }

        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: fused streaming graph gallocr failed");
        }

        // 4. Upload all inputs in one pass
        if (has_embed) {
            ggml_backend_tensor_set(t_feat, feat.data(), 0, feat.size() * sizeof(float));
            ggml_backend_tensor_set(t_pad4_1, stream.conv1_hist.data(), 0, stream.conv1_hist.size() * sizeof(float));
            ggml_backend_tensor_set(t_pad4_2, stream.conv2_hist.data(), 0, stream.conv2_hist.size() * sizeof(float));
        }
        for (uint32_t l = 0; l < cfg.enc_n_layers; ++l) {
            const auto & p = plan[l];
            if (t_look_in[l]) {
                ggml_backend_tensor_set(t_look_in[l], stream.layers[l].lookahead.data(), 0,
                                        stream.layers[l].lookahead.size() * sizeof(float));
            }
            if (t_prev_k[l]) {
                ggml_backend_tensor_set(t_prev_k[l], stream.layers[l].kv_k.data(), 0,
                                        stream.layers[l].kv_k.size() * sizeof(ggml_fp16_t));
                ggml_backend_tensor_set(t_prev_v[l], stream.layers[l].kv_v.data(), 0,
                                        stream.layers[l].kv_v.size() * sizeof(ggml_fp16_t));
            }
            if (t_mask[l]) {
                auto mask = build_streaming_window_mask(p.emit_n, p.prev_n, p.k_total, p.left_w, p.right_w);
                ggml_backend_tensor_set(t_mask[l], mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
            }
        }
        if (t_pos) {
            std::vector<int32_t> pos(static_cast<size_t>(final_emit_n));
            std::iota(pos.begin(), pos.end(), stream.total_t2);
            ggml_backend_tensor_set(t_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
        }
        if (t_prev_accum) {
            ggml_backend_tensor_set(t_prev_accum, stream.enc_accum.data(), 0, stream.enc_accum.size() * sizeof(float));
        }

        // 5. ONE single Vulkan compute + sync!
        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: fused streaming graph compute failed");
        }

        // 6. Read back minimal rolling state (skipped on is_final!)
        if (!is_final) {
            if (tail1) ggml_backend_tensor_get(tail1, stream.conv1_hist.data(), 0, stream.conv1_hist.size() * sizeof(float));
            if (tail2) ggml_backend_tensor_get(tail2, stream.conv2_hist.data(), 0, stream.conv2_hist.size() * sizeof(float));
            for (uint32_t l = 0; l < cfg.enc_n_layers; ++l) {
                const auto & p = plan[l];
                auto & st_l    = stream.layers[l];
                st_l.lookahead.resize(static_cast<size_t>(p.keep_look) * D);
                if (t_look_out[l]) {
                    ggml_backend_tensor_get(t_look_out[l], st_l.lookahead.data(), 0, st_l.lookahead.size() * sizeof(float));
                }
                st_l.look_n = p.keep_look;
                if (t_next_k[l]) {
                    st_l.kv_k.resize(static_cast<size_t>(Hd) * p.new_prev * H);
                    st_l.kv_v.resize(static_cast<size_t>(Hd) * p.new_prev * H);
                    ggml_backend_tensor_get(t_next_k[l], st_l.kv_k.data(), 0, st_l.kv_k.size() * sizeof(ggml_fp16_t));
                    ggml_backend_tensor_get(t_next_v[l], st_l.kv_v.data(), 0, st_l.kv_v.size() * sizeof(ggml_fp16_t));
                    st_l.prev_n = p.new_prev;
                }
            }
            if (t_adapt_out && final_emit_n > 0) {
                const size_t base = stream.enc_accum.size();
                stream.enc_accum.resize(base + static_cast<size_t>(final_emit_n) * cfg.dec_d_model);
                ggml_backend_tensor_get(t_adapt_out, stream.enc_accum.data() + base, 0,
                                        static_cast<size_t>(final_emit_n) * cfg.dec_d_model * sizeof(float));
            }
        }
        stream.total_t2 = total_T2;
        ggml_free(ctx);
        return final_emit_n;
    }

    int process_stream_chunk(std::span<const float> audio_chunk, bool is_final) {
        if (use_fused_stream) {
            return process_stream_chunk_fused(audio_chunk, is_final);
        }
        int cur_n = 0;
        std::vector<float> cur;
        if (!audio_chunk.empty()) {
            cur = embed_chunk_streaming(audio_chunk, cur_n);
        }
        for (uint32_t l = 0; l < cfg.enc_n_layers; ++l) {
            run_enc_layer_streaming(l, cur, cur_n, is_final);
        }
        if (cur_n > 0) {
            run_adapter_chunk(cur, cur_n);
        }
        return cur_n;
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
            ggml_tensor * k_src = nullptr;
            ggml_tensor * v_src = nullptr;
            if (lw.kv) {
                ggml_tensor * kv = ggml_mul_mat(ctx, lw.kv, xn);
                const size_t kv_dim_b = static_cast<size_t>(cfg.enc_head_dim * cfg.enc_n_heads) * sizeof(float);
                k_src = ggml_view_3d(ctx, kv, cfg.enc_head_dim, cfg.enc_n_heads, T2,
                                     static_cast<size_t>(cfg.enc_head_dim) * sizeof(float), kv->nb[1], 0);
                v_src = ggml_view_3d(ctx, kv, cfg.enc_head_dim, cfg.enc_n_heads, T2,
                                     static_cast<size_t>(cfg.enc_head_dim) * sizeof(float), kv->nb[1], kv_dim_b);
            } else {
                k_src = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.k, xn), cfg.enc_head_dim, cfg.enc_n_heads, T2);
                v_src = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.v, xn), cfg.enc_head_dim, cfg.enc_n_heads, T2);
            }
            ggml_tensor * k = ggml_cpy(ctx, ggml_permute(ctx, k_src, 0, 2, 1, 3),
                ggml_new_tensor_3d(ctx, GGML_TYPE_F16, cfg.enc_head_dim, T2, cfg.enc_n_heads));
            ggml_tensor * v = ggml_cpy(ctx, ggml_permute(ctx, v_src, 0, 2, 1, 3),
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
            ggml_tensor * kc_src = nullptr;
            ggml_tensor * vc_src = nullptr;
            if (dlw.cross_kv) {
                ggml_tensor * ckv = ggml_mul_mat(ctx, dlw.cross_kv, h);
                kc_src = ggml_view_3d(ctx, ckv, cfg.dec_head_dim, cfg.dec_n_heads, T2,
                                      static_cast<size_t>(cfg.dec_head_dim) * sizeof(float), ckv->nb[1], 0);
                vc_src = ggml_view_3d(ctx, ckv, cfg.dec_head_dim, cfg.dec_n_heads, T2,
                                      static_cast<size_t>(cfg.dec_head_dim) * sizeof(float), ckv->nb[1],
                                      static_cast<size_t>(cfg.dec_d_model) * sizeof(float));
            } else {
                kc_src = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, dlw.cross_k, h), cfg.dec_head_dim, cfg.dec_n_heads, T2);
                vc_src = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, dlw.cross_v, h), cfg.dec_head_dim, cfg.dec_n_heads, T2);
            }
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, kc_src, 0, 2, 1, 3), k_cross[l]));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, vc_src, 0, 2, 1, 3), v_cross[l]));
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

    void ensure_dec_graph_cached(int win_len, bool want_prob, bool want_logits = false) {
        if (dec_cache_gf && dec_cache_T2 == cross_T2 && dec_cache_win == win_len &&
            dec_cache_prob == want_prob && dec_cache_logits == want_logits) {
            return;
        }
        free_dec_graph_cache();
        if (!dec_allocr) {
            dec_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        }

        const int rotary_dim = static_cast<int>(cfg.dec_head_dim * cfg.partial_rotary_factor);
        const float scale    = 1.0f / std::sqrt(static_cast<float>(cfg.dec_head_dim));
        const size_t max_nodes = 2048;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        if (dec_cache_buf.size() < ctx_size) dec_cache_buf.resize(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, dec_cache_buf.data(), true});

        ggml_tensor * t_tok  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor * t_pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor * t_slot = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        // [win_len, 64, 1, 1] F16 padded mask (Q=1 padded to 64 for Vulkan FA alignment)
        ggml_tensor * t_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, win_len, 64, 1, 1);
        ggml_tensor * t_score_tok = want_prob ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1) : nullptr;
        ggml_set_input(t_tok);
        ggml_set_input(t_pos);
        ggml_set_input(t_slot);
        ggml_set_input(t_mask);
        if (t_score_tok) ggml_set_input(t_score_tok);

        ggml_tensor * h = ggml_get_rows(ctx, dec_token_embd, t_tok);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);

        for (uint32_t l = 0; l < cfg.dec_n_layers; ++l) {
            const auto & lw = dec_layers[l];

            // 1. Causal Self-Attention with static-shape ggml_set_rows KV update + masked FlashAttention!
            ggml_tensor * sn = ggml_mul(ctx, ggml_norm(ctx, h, 1e-5f), lw.norm_self);
            ggml_tensor * q  = nullptr;
            ggml_tensor * k  = nullptr;
            ggml_tensor * v  = nullptr;
            if (lw.self_qkv) {
                ggml_tensor * qkv = ggml_mul_mat(ctx, lw.self_qkv, sn); // [3*dec_d, 1] contiguous!
                const size_t hd_b = static_cast<size_t>(cfg.dec_head_dim) * sizeof(float);
                const size_t d_b  = static_cast<size_t>(cfg.dec_d_model) * sizeof(float);
                q = ggml_view_3d(ctx, qkv, cfg.dec_head_dim, cfg.dec_n_heads, 1, hd_b, d_b, 0);
                k = ggml_view_3d(ctx, qkv, cfg.dec_head_dim, cfg.dec_n_heads, 1, hd_b, d_b, d_b);
                v = ggml_view_3d(ctx, qkv, cfg.dec_head_dim, cfg.dec_n_heads, 1, hd_b, d_b, 2 * d_b);
            } else {
                q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.self_q, sn), cfg.dec_head_dim, cfg.dec_n_heads, 1);
                k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.self_k, sn), cfg.dec_head_dim, cfg.dec_n_heads, 1);
                v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.self_v, sn), cfg.dec_head_dim, cfg.dec_n_heads, 1);
            }

            q = ggml_rope_ext(ctx, q, t_pos, nullptr, rotary_dim, GGML_ROPE_TYPE_NORMAL, 0, cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, k, t_pos, nullptr, rotary_dim, GGML_ROPE_TYPE_NORMAL, 0, cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            // [hd, H, 1] -> [hd, 1, H] (identical contiguous memory layout, zero copy!)
            ggml_tensor * k_row = ggml_reshape_3d(ctx, k, cfg.dec_head_dim, 1, cfg.dec_n_heads);
            ggml_tensor * v_row = ggml_reshape_3d(ctx, v, cfg.dec_head_dim, 1, cfg.dec_n_heads);
            ggml_tensor * k_win = ggml_view_3d(ctx, k_self[l], cfg.dec_head_dim, win_len, cfg.dec_n_heads, k_self[l]->nb[1], k_self[l]->nb[2], 0);
            ggml_tensor * v_win = ggml_view_3d(ctx, v_self[l], cfg.dec_head_dim, win_len, cfg.dec_n_heads, v_self[l]->nb[1], v_self[l]->nb[2], 0);
            ggml_tensor * k_upd = ggml_set_rows(ctx, k_win, k_row, t_slot);
            ggml_tensor * v_upd = ggml_set_rows(ctx, v_win, v_row, t_slot);
            ggml_build_forward_expand(gf, k_upd);
            ggml_build_forward_expand(gf, v_upd);

            ggml_tensor * sa = ggml_flash_attn_ext(ctx, ggml_reshape_3d(ctx, q, cfg.dec_head_dim, 1, cfg.dec_n_heads),
                                                   k_upd, v_upd, t_mask, scale, 0.0f, 0.0f);
            h = ggml_add(ctx, h, ggml_mul_mat(ctx, lw.self_out, ggml_reshape_2d(ctx, sa, cfg.dec_d_model, 1)));

            // 2. Cross-Attention to cached encoder K/V
            ggml_tensor * cn = ggml_mul(ctx, ggml_norm(ctx, h, 1e-5f), lw.norm_cross);
            ggml_tensor * cq = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.cross_q, cn), cfg.dec_head_dim, 1, cfg.dec_n_heads);
            ggml_tensor * ca = ggml_flash_attn_ext(ctx, cq, k_cross[l], v_cross[l], nullptr, scale, 0.0f, 0.0f);
            h = ggml_add(ctx, h, ggml_mul_mat(ctx, lw.cross_out, ggml_reshape_2d(ctx, ca, cfg.dec_d_model, 1)));

            // 3. SwiGLU FFN
            ggml_tensor * fn = ggml_mul(ctx, ggml_norm(ctx, h, 1e-5f), lw.norm_ffn);
            ggml_tensor * u  = ggml_add(ctx, ggml_mul_mat(ctx, lw.fc1_w, fn), ggml_reshape_2d(ctx, lw.fc1_b, cfg.dec_ffn_dim * 2, 1));
            ggml_tensor * a  = ggml_swiglu_swapped(ctx, u);
            ggml_tensor * ff = ggml_add(ctx, ggml_mul_mat(ctx, lw.fc2_w, a), ggml_reshape_2d(ctx, lw.fc2_b, cfg.dec_d_model, 1));
            h = ggml_add(ctx, h, ff);
        }

        h = ggml_mul(ctx, ggml_norm(ctx, h, 1e-5f), dec_final_norm);
        ggml_tensor * logits = ggml_mul_mat(ctx, dec_lm_head, h);
        if (want_logits) {
            ggml_set_output(logits);
            ggml_build_forward_expand(gf, logits);
        }
        ggml_tensor * best_t = ggml_argmax(ctx, logits);
        ggml_set_output(best_t);
        ggml_build_forward_expand(gf, best_t);
        ggml_tensor * best_p = nullptr;
        ggml_tensor * score_p = nullptr;
        if (want_prob) {
            ggml_tensor * probs = ggml_soft_max(ctx, logits);
            ggml_tensor * probs_2d = ggml_reshape_2d(ctx, probs, 1, cfg.vocab_size);
            best_p = ggml_get_rows(ctx, probs_2d, best_t);
            ggml_set_output(best_p);
            ggml_build_forward_expand(gf, best_p);
            score_p = ggml_get_rows(ctx, probs_2d, t_score_tok);
            ggml_set_output(score_p);
            ggml_build_forward_expand(gf, score_p);
        }

        if (!ggml_gallocr_alloc_graph(dec_allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: cached decoder gallocr failed");
        }
        // Clear padded mask rows [1..63] once so no NaN can enter padded FA tiles
        std::vector<ggml_fp16_t> zmask(static_cast<size_t>(win_len) * 64u, 0);
        ggml_backend_tensor_set(t_mask, zmask.data(), 0, zmask.size() * sizeof(ggml_fp16_t));
        dec_cache_ctx    = ctx;
        dec_cache_gf     = gf;
        dec_t_tok        = t_tok;
        dec_t_pos        = t_pos;
        dec_t_slot       = t_slot;
        dec_t_mask       = t_mask;
        dec_t_score_tok  = t_score_tok;
        dec_best_t       = best_t;
        dec_best_p       = best_p;
        dec_score_p      = score_p;
        dec_logits       = want_logits ? logits : nullptr;
        dec_cache_T2     = cross_T2;
        dec_cache_win    = win_len;
        dec_cache_prob   = want_prob;
        dec_cache_logits = want_logits;
    }

    void decode_step_tree(
        int32_t              token_id,
        int                  rope_pos,
        int                  kv_slot,
        std::span<const int> ancestor_slots,
        int                  win_len,
        std::vector<float> & out_logits) {
        ensure_dec_graph_cached(win_len, /*want_prob=*/false, /*want_logits=*/true);
        std::vector<float> mrow(static_cast<size_t>(win_len), -std::numeric_limits<float>::infinity());
        for (int s : ancestor_slots) {
            if (s >= 0 && s < win_len) mrow[static_cast<size_t>(s)] = 0.0f;
        }
        if (kv_slot >= 0 && kv_slot < win_len) mrow[static_cast<size_t>(kv_slot)] = 0.0f;
        std::vector<ggml_fp16_t> mrow_f16(static_cast<size_t>(win_len));
        ggml_fp32_to_fp16_row(mrow.data(), mrow_f16.data(), win_len);

        ggml_backend_tensor_set(dec_t_tok, &token_id, 0, sizeof(int32_t));
        ggml_backend_tensor_set(dec_t_pos, &rope_pos, 0, sizeof(int32_t));
        ggml_backend_tensor_set(dec_t_slot, &kv_slot, 0, sizeof(int32_t));
        ggml_backend_tensor_set(dec_t_mask, mrow_f16.data(), 0, mrow_f16.size() * sizeof(ggml_fp16_t));

        const ggml_status st = ggml_backend_graph_compute(backend, dec_cache_gf);
        ggml_backend_synchronize(backend);
        if (st != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("MoonshineSttModel: tree decoder graph_compute failed");
        }
        out_logits.resize(cfg.vocab_size);
        ggml_backend_tensor_get(dec_logits, out_logits.data(), 0, out_logits.size() * sizeof(float));
    }

    int32_t decode_step(
        int32_t token_id,
        int     pos,
        float * out_prob       = nullptr,
        int     max_dec_hint   = 64,
        int32_t score_tok      = -1,
        float * out_score_prob = nullptr) {
        const bool need_prob = (out_prob != nullptr || out_score_prob != nullptr);
        if (use_cached_dec) {
            const int win_len = std::min(self_cap, std::max(64, static_cast<int>(GGML_PAD(std::max(pos + 1, max_dec_hint), 64))));
            ensure_dec_graph_cached(win_len, need_prob, /*want_logits=*/false);
            // Update row 0 of causal mask [win_len] (just 128-256 bytes!)
            std::vector<float> mrow(static_cast<size_t>(win_len));
            const float neg_inf = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < win_len; ++k) mrow[static_cast<size_t>(k)] = (k <= pos) ? 0.0f : neg_inf;
            std::vector<ggml_fp16_t> mrow_f16(static_cast<size_t>(win_len));
            ggml_fp32_to_fp16_row(mrow.data(), mrow_f16.data(), win_len);

            ggml_backend_tensor_set(dec_t_tok, &token_id, 0, sizeof(int32_t));
            ggml_backend_tensor_set(dec_t_pos, &pos, 0, sizeof(int32_t));
            ggml_backend_tensor_set(dec_t_slot, &pos, 0, sizeof(int32_t));
            ggml_backend_tensor_set(dec_t_mask, mrow_f16.data(), 0, mrow_f16.size() * sizeof(ggml_fp16_t));
            if (dec_t_score_tok != nullptr) {
                const int32_t st_clamped = (score_tok >= 0 && static_cast<uint32_t>(score_tok) < cfg.vocab_size) ? score_tok : 0;
                ggml_backend_tensor_set(dec_t_score_tok, &st_clamped, 0, sizeof(int32_t));
            }

            const ggml_status st = ggml_backend_graph_compute(backend, dec_cache_gf);
            ggml_backend_synchronize(backend);
            if (st != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("MoonshineSttModel: cached decoder graph_compute failed");
            }
            int32_t best_id = 0;
            ggml_backend_tensor_get(dec_best_t, &best_id, 0, sizeof(int32_t));
            if (out_prob != nullptr && dec_best_p != nullptr) {
                float bp = 1.0f;
                ggml_backend_tensor_get(dec_best_p, &bp, 0, sizeof(float));
                *out_prob = bp;
            }
            if (out_score_prob != nullptr && dec_score_p != nullptr) {
                float sp = 0.0f;
                ggml_backend_tensor_get(dec_score_p, &sp, 0, sizeof(float));
                *out_score_prob = sp;
            }
            return best_id;
        }
        const int kv_len     = pos + 1;
        const int rotary_dim = static_cast<int>(cfg.dec_head_dim * cfg.partial_rotary_factor);
        const float scale    = 1.0f / std::sqrt(static_cast<float>(cfg.dec_head_dim));

        const size_t max_nodes = 2048;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        if (dec_ctx_buf.size() < ctx_size) dec_ctx_buf.resize(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, dec_ctx_buf.data(), true});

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
            ggml_tensor * q  = nullptr;
            ggml_tensor * k  = nullptr;
            ggml_tensor * v  = nullptr;
            if (lw.self_qkv) {
                ggml_tensor * qkv = ggml_mul_mat(ctx, lw.self_qkv, sn); // [3*dec_d, 1] contiguous!
                const size_t hd_b = static_cast<size_t>(cfg.dec_head_dim) * sizeof(float);
                const size_t d_b  = static_cast<size_t>(cfg.dec_d_model) * sizeof(float);
                q = ggml_view_3d(ctx, qkv, cfg.dec_head_dim, cfg.dec_n_heads, 1, hd_b, d_b, 0);
                k = ggml_view_3d(ctx, qkv, cfg.dec_head_dim, cfg.dec_n_heads, 1, hd_b, d_b, d_b);
                v = ggml_view_3d(ctx, qkv, cfg.dec_head_dim, cfg.dec_n_heads, 1, hd_b, d_b, 2 * d_b);
            } else {
                q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.self_q, sn), cfg.dec_head_dim, cfg.dec_n_heads, 1);
                k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.self_k, sn), cfg.dec_head_dim, cfg.dec_n_heads, 1);
                v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.self_v, sn), cfg.dec_head_dim, cfg.dec_n_heads, 1);
            }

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
        ggml_tensor * best_t = ggml_argmax(ctx, logits);         // [1] I32 on GPU (4-byte readback vs 128 KB!)
        ggml_set_output(best_t);
        ggml_build_forward_expand(gf, best_t);
        ggml_tensor * t_score_tok = (out_score_prob != nullptr) ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1) : nullptr;
        if (t_score_tok) ggml_set_input(t_score_tok);
        ggml_tensor * best_p = nullptr;
        ggml_tensor * score_p = nullptr;
        if (need_prob) {
            ggml_tensor * probs = ggml_soft_max(ctx, logits);    // [32768, 1] F32 on GPU
            ggml_tensor * probs_2d = ggml_reshape_2d(ctx, probs, 1, cfg.vocab_size);
            if (out_prob != nullptr) {
                best_p = ggml_get_rows(ctx, probs_2d, best_t); // [1, 1] F32 (4-byte readback)
                ggml_set_output(best_p);
                ggml_build_forward_expand(gf, best_p);
            }
            if (out_score_prob != nullptr && t_score_tok != nullptr) {
                score_p = ggml_get_rows(ctx, probs_2d, t_score_tok);
                ggml_set_output(score_p);
                ggml_build_forward_expand(gf, score_p);
            }
        }

        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: decoder gallocr failed");
        }

        ggml_backend_tensor_set(t_tok, &token_id, 0, sizeof(int32_t));
        ggml_backend_tensor_set(t_pos, &pos, 0, sizeof(int32_t));
        if (t_score_tok != nullptr) {
            const int32_t st_clamped = (score_tok >= 0 && static_cast<uint32_t>(score_tok) < cfg.vocab_size) ? score_tok : 0;
            ggml_backend_tensor_set(t_score_tok, &st_clamped, 0, sizeof(int32_t));
        }

        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("MoonshineSttModel: decoder graph_compute failed");
        }

        int32_t best_id = 0;
        ggml_backend_tensor_get(best_t, &best_id, 0, sizeof(int32_t));
        if (out_prob != nullptr && best_p != nullptr) {
            float bp = 1.0f;
            ggml_backend_tensor_get(best_p, &bp, 0, sizeof(float));
            *out_prob = bp;
        }
        if (out_score_prob != nullptr && score_p != nullptr) {
            float sp = 0.0f;
            ggml_backend_tensor_get(score_p, &sp, 0, sizeof(float));
            *out_score_prob = sp;
        }
        ggml_free(ctx);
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
void * MoonshineSttModel::raw_backend() const noexcept { return impl_ ? static_cast<void *>(impl_->backend) : nullptr; }
void MoonshineSttModel::set_shared_allocr(void * allocr) noexcept {
    if (impl_ && !impl_->owns_allocr) {
        impl_->allocr = static_cast<ggml_gallocr_t>(allocr);
    }
}

void MoonshineSttModel::set_decode_options(const MoonshineDecodeOptions & opts) {
    if (!impl_) return;
    impl_->decode_opts = opts;
    impl_->decode_opts.beam_size         = std::clamp(opts.beam_size, 1, 6);
    impl_->decode_opts.beam_prune_margin = std::clamp(opts.beam_prune_margin, 0.5f, 15.0f);
    impl_->decode_opts.hotword_boost     = std::clamp(opts.hotword_boost, 0.0f, 6.0f);
    impl_->decode_opts.hotword_max_boost = std::clamp(opts.hotword_max_boost, 0.0f, 12.0f);
    impl_->decode_opts.length_penalty    = std::clamp(opts.length_penalty, 0.0f, 1.5f);
    if (!impl_->hotword_phrases.empty()) {
        auto copy = impl_->hotword_phrases;
        set_hotwords(copy);
    }
}

const MoonshineDecodeOptions & MoonshineSttModel::decode_options() const noexcept {
    return impl_->decode_opts;
}

size_t MoonshineSttModel::hotword_count() const noexcept {
    return impl_ ? impl_->hotword_phrases.size() : 0;
}

void MoonshineSttModel::set_hotwords(const std::vector<std::string> & phrases) {
    if (!impl_) return;
    impl_->hotword_phrases.clear();
    impl_->hotword_trie.clear();
    impl_->hotword_trie.push_back(Impl::HotwordTrieNode{}); // root = 0

    for (const auto & raw : phrases) {
        const std::string p = Impl::trim_copy(raw);
        if (p.size() < 2) continue;
        impl_->hotword_phrases.push_back(p);
    }
    if (!is_loaded() || impl_->hotword_phrases.empty() || impl_->decode_opts.hotword_boost <= 0.0f) {
        return;
    }

    for (const auto & p : impl_->hotword_phrases) {
        std::vector<std::string> variants;
        variants.push_back(p);
        const std::string lo = Impl::to_lower_ascii(p);
        if (lo != p) variants.push_back(lo);
        const std::string ti = Impl::to_title_ascii(p);
        if (ti != p && ti != lo) variants.push_back(ti);

        for (const auto & v : variants) {
            const auto toks = encode_phrase(v);
            if (toks.empty()) continue;
            bool bad = false;
            for (int32_t t : toks) {
                if (t == impl_->cfg.bos_id || t == impl_->cfg.eos_id || t == impl_->cfg.pad_id) {
                    bad = true;
                    break;
                }
            }
            if (bad) continue;
            const float step_b = std::min(
                impl_->decode_opts.hotword_boost,
                impl_->decode_opts.hotword_max_boost / static_cast<float>(toks.size()));
            int node = 0;
            for (size_t i = 0; i < toks.size(); ++i) {
                const int32_t tok = toks[i];
                int nxt = impl_->find_trie_child(node, tok);
                if (nxt < 0) {
                    nxt = static_cast<int>(impl_->hotword_trie.size());
                    impl_->hotword_trie.push_back(Impl::HotwordTrieNode{});
                    impl_->hotword_trie[static_cast<size_t>(node)].children.emplace_back(tok, nxt);
                }
                auto & nd = impl_->hotword_trie[static_cast<size_t>(nxt)];
                if (step_b > nd.step_boost) nd.step_boost = step_b;
                if (i + 1 == toks.size()) nd.terminal = true;
                node = nxt;
            }
        }
    }
}

bool MoonshineSttModel::load(const std::string & gguf_path, MoonshineLoadOptions opts, std::string * err) {
    impl_->reset();

    if (opts.shared_backend) {
        impl_->backend      = static_cast<ggml_backend_t>(opts.shared_backend);
        impl_->owns_backend = false;
    } else {
        impl_->backend      = static_cast<ggml_backend_t>(create_shared_gpu_backend(opts.use_vulkan, opts.gpu_device, opts.cpu_threads));
        impl_->owns_backend = true;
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

    // Load SentencePiece / BPE vocab tokens + BPE merge table
    const int64_t tok_id = gguf_find_key(gctx, "tokenizer.ggml.tokens");
    if (tok_id >= 0) {
        const size_t nt = gguf_get_arr_n(gctx, tok_id);
        impl_->vocab.resize(nt);
        impl_->vocab_to_id.reserve(nt);
        for (size_t i = 0; i < nt; ++i) {
            const char * s = gguf_get_arr_str(gctx, tok_id, i);
            impl_->vocab[i] = s ? s : "";
            if (!impl_->vocab[i].empty()) {
                impl_->vocab_to_id.emplace(impl_->vocab[i], static_cast<int32_t>(i));
            }
        }
    }
    const int64_t merge_id = gguf_find_key(gctx, "tokenizer.ggml.merges");
    if (merge_id >= 0) {
        const size_t nm = gguf_get_arr_n(gctx, merge_id);
        impl_->bpe_ranks.reserve(nm);
        for (size_t i = 0; i < nm; ++i) {
            const char * s = gguf_get_arr_str(gctx, merge_id, i);
            if (s && s[0]) impl_->bpe_ranks.emplace(s, static_cast<int>(i));
        }
    }

    // Load-time zero-extra-VRAM raw-byte fusion (GGML_ARIFI_MOONSHINE_FUSED_QKV=0/1, default ON):
    //   enc.blocks.L.attn.{k,v}        -> enc.blocks.L.attn.kv
    //   dec.blocks.L.self_attn.{q,k,v} -> dec.blocks.L.self_attn.qkv
    //   dec.blocks.L.cross_attn.{k,v}  -> dec.blocks.L.cross_attn.kv
    struct FusedSlice {
        ggml_tensor * dst    = nullptr;
        size_t        offset = 0;
        size_t        nbytes = 0;
    };
    std::unordered_map<std::string, FusedSlice> fused_map;
    bool qkv_fused = false;
    {
        const char * fq_env = std::getenv("GGML_ARIFI_MOONSHINE_FUSED_QKV");
        const bool want_fuse = !(fq_env && std::strcmp(fq_env, "0") == 0);
        if (want_fuse) {
            bool ok = true;
            for (uint32_t l = 0; l < c.enc_n_layers && ok; ++l) {
                const std::string p = "enc.blocks." + std::to_string(l);
                ggml_tensor * k = ggml_get_tensor(ctx_meta, (p + ".attn.k.weight").c_str());
                ggml_tensor * v = ggml_get_tensor(ctx_meta, (p + ".attn.v.weight").c_str());
                if (!k || !v || k->type != v->type || k->ne[0] != v->ne[0] || ggml_n_dims(k) != 2) ok = false;
            }
            for (uint32_t l = 0; l < c.dec_n_layers && ok; ++l) {
                const std::string p = "dec.blocks." + std::to_string(l);
                ggml_tensor * sq = ggml_get_tensor(ctx_meta, (p + ".self_attn.q.weight").c_str());
                ggml_tensor * sk = ggml_get_tensor(ctx_meta, (p + ".self_attn.k.weight").c_str());
                ggml_tensor * sv = ggml_get_tensor(ctx_meta, (p + ".self_attn.v.weight").c_str());
                ggml_tensor * ck = ggml_get_tensor(ctx_meta, (p + ".cross_attn.k.weight").c_str());
                ggml_tensor * cv = ggml_get_tensor(ctx_meta, (p + ".cross_attn.v.weight").c_str());
                if (!sq || !sk || !sv || !ck || !cv ||
                    sq->type != sk->type || sq->type != sv->type || sq->ne[0] != sk->ne[0] || sq->ne[0] != sv->ne[0] ||
                    ck->type != cv->type || ck->ne[0] != cv->ne[0] || ggml_n_dims(sq) != 2 || ggml_n_dims(ck) != 2) {
                    ok = false;
                }
            }
            if (ok) {
                const int64_t nt = gguf_get_n_tensors(gctx);
                const size_t ctx_bytes = ggml_tensor_overhead() * static_cast<size_t>(nt + c.enc_n_layers + c.dec_n_layers * 2 + 16);
                ggml_context * ctx_fused = ggml_init({ctx_bytes, nullptr, true});
                if (ctx_fused) {
                    for (uint32_t l = 0; l < c.enc_n_layers; ++l) {
                        const std::string p = "enc.blocks." + std::to_string(l);
                        ggml_tensor * k = ggml_get_tensor(ctx_meta, (p + ".attn.k.weight").c_str());
                        ggml_tensor * v = ggml_get_tensor(ctx_meta, (p + ".attn.v.weight").c_str());
                        ggml_tensor * kv = ggml_new_tensor_2d(ctx_fused, k->type, k->ne[0], k->ne[1] + v->ne[1]);
                        ggml_set_name(kv, (p + ".attn.kv.weight").c_str());
                        const size_t kb = ggml_nbytes(k), vb = ggml_nbytes(v);
                        fused_map[p + ".attn.k.weight"] = {kv, 0,  kb};
                        fused_map[p + ".attn.v.weight"] = {kv, kb, vb};
                    }
                    for (uint32_t l = 0; l < c.dec_n_layers; ++l) {
                        const std::string p = "dec.blocks." + std::to_string(l);
                        ggml_tensor * sq = ggml_get_tensor(ctx_meta, (p + ".self_attn.q.weight").c_str());
                        ggml_tensor * sk = ggml_get_tensor(ctx_meta, (p + ".self_attn.k.weight").c_str());
                        ggml_tensor * sv = ggml_get_tensor(ctx_meta, (p + ".self_attn.v.weight").c_str());
                        ggml_tensor * sqkv = ggml_new_tensor_2d(ctx_fused, sq->type, sq->ne[0], sq->ne[1] + sk->ne[1] + sv->ne[1]);
                        ggml_set_name(sqkv, (p + ".self_attn.qkv.weight").c_str());
                        const size_t qb = ggml_nbytes(sq), kb = ggml_nbytes(sk), vb = ggml_nbytes(sv);
                        fused_map[p + ".self_attn.q.weight"] = {sqkv, 0,       qb};
                        fused_map[p + ".self_attn.k.weight"] = {sqkv, qb,      kb};
                        fused_map[p + ".self_attn.v.weight"] = {sqkv, qb + kb, vb};

                        ggml_tensor * ck = ggml_get_tensor(ctx_meta, (p + ".cross_attn.k.weight").c_str());
                        ggml_tensor * cv = ggml_get_tensor(ctx_meta, (p + ".cross_attn.v.weight").c_str());
                        ggml_tensor * ckv = ggml_new_tensor_2d(ctx_fused, ck->type, ck->ne[0], ck->ne[1] + cv->ne[1]);
                        ggml_set_name(ckv, (p + ".cross_attn.kv.weight").c_str());
                        const size_t ckb = ggml_nbytes(ck), cvb = ggml_nbytes(cv);
                        fused_map[p + ".cross_attn.k.weight"] = {ckv, 0,   ckb};
                        fused_map[p + ".cross_attn.v.weight"] = {ckv, ckb, cvb};
                    }
                    for (int64_t i = 0; i < nt; ++i) {
                        const char * name = gguf_get_tensor_name(gctx, i);
                        if (fused_map.count(name)) continue;
                        ggml_tensor * orig = ggml_get_tensor(ctx_meta, name);
                        if (!orig) continue;
                        ggml_tensor * dup = ggml_new_tensor(ctx_fused, orig->type, ggml_n_dims(orig), orig->ne);
                        ggml_set_name(dup, name);
                    }
                    ggml_free(ctx_meta);
                    ctx_meta = ctx_fused;
                    impl_->ctx_weights = ctx_fused;
                    qkv_fused = true;
                }
            }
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
        const size_t offset = data_offset + gguf_get_tensor_offset(gctx, i);
        auto fit = fused_map.find(name);
        if (fit != fused_map.end()) {
            const auto & fs = fit->second;
            staging.resize(fs.nbytes);
            fin.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
            if (!fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(fs.nbytes))) {
                if (err) *err = std::string("Short read on Moonshine fused tensor: ") + name;
                gguf_free(gctx);
                impl_->reset();
                return false;
            }
            ggml_backend_tensor_set(fs.dst, staging.data(), fs.offset, fs.nbytes);
            continue;
        }
        ggml_tensor * t   = ggml_get_tensor(ctx_meta, name);
        if (!t) continue;
        const size_t nbytes = ggml_nbytes(t);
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
        lw.out       = req_t(ctx_meta, p + ".attn.out.weight", err);
        lw.norm_ffn  = req_t(ctx_meta, p + ".norm_ffn.weight", err);
        lw.fc1_w     = req_t(ctx_meta, p + ".ffn.fc1.weight", err);
        lw.fc1_b     = req_t(ctx_meta, p + ".ffn.fc1.bias", err);
        lw.fc2_w     = req_t(ctx_meta, p + ".ffn.fc2.weight", err);
        lw.fc2_b     = req_t(ctx_meta, p + ".ffn.fc2.bias", err);
        if (qkv_fused) {
            lw.kv = req_t(ctx_meta, p + ".attn.kv.weight", err);
            if (!lw.norm_attn || !lw.q || !lw.kv || !lw.out ||
                !lw.norm_ffn || !lw.fc1_w || !lw.fc1_b || !lw.fc2_w || !lw.fc2_b) {
                impl_->reset();
                return false;
            }
        } else {
            lw.k = req_t(ctx_meta, p + ".attn.k.weight", err);
            lw.v = req_t(ctx_meta, p + ".attn.v.weight", err);
            if (!lw.norm_attn || !lw.q || !lw.k || !lw.v || !lw.out ||
                !lw.norm_ffn || !lw.fc1_w || !lw.fc1_b || !lw.fc2_w || !lw.fc2_b) {
                impl_->reset();
                return false;
            }
        }
    }

    impl_->dec_layers.resize(c.dec_n_layers);
    for (uint32_t l = 0; l < c.dec_n_layers; ++l) {
        const std::string p = "dec.blocks." + std::to_string(l);
        auto & lw = impl_->dec_layers[l];
        lw.norm_self  = req_t(ctx_meta, p + ".norm_self.weight", err);
        lw.self_out   = req_t(ctx_meta, p + ".self_attn.out.weight", err);
        lw.norm_cross = req_t(ctx_meta, p + ".norm_cross.weight", err);
        lw.cross_q    = req_t(ctx_meta, p + ".cross_attn.q.weight", err);
        lw.cross_out  = req_t(ctx_meta, p + ".cross_attn.out.weight", err);
        lw.norm_ffn   = req_t(ctx_meta, p + ".norm_ffn.weight", err);
        lw.fc1_w      = req_t(ctx_meta, p + ".ffn.fc1.weight", err);
        lw.fc1_b      = req_t(ctx_meta, p + ".ffn.fc1.bias", err);
        lw.fc2_w      = req_t(ctx_meta, p + ".ffn.fc2.weight", err);
        lw.fc2_b      = req_t(ctx_meta, p + ".ffn.fc2.bias", err);
        if (qkv_fused) {
            lw.self_qkv = req_t(ctx_meta, p + ".self_attn.qkv.weight", err);
            lw.cross_kv = req_t(ctx_meta, p + ".cross_attn.kv.weight", err);
            if (!lw.norm_self || !lw.self_qkv || !lw.self_out ||
                !lw.norm_cross || !lw.cross_q || !lw.cross_kv || !lw.cross_out ||
                !lw.norm_ffn || !lw.fc1_w || !lw.fc1_b || !lw.fc2_w || !lw.fc2_b) {
                impl_->reset();
                return false;
            }
        } else {
            lw.self_q  = req_t(ctx_meta, p + ".self_attn.q.weight", err);
            lw.self_k  = req_t(ctx_meta, p + ".self_attn.k.weight", err);
            lw.self_v  = req_t(ctx_meta, p + ".self_attn.v.weight", err);
            lw.cross_k = req_t(ctx_meta, p + ".cross_attn.k.weight", err);
            lw.cross_v = req_t(ctx_meta, p + ".cross_attn.v.weight", err);
            if (!lw.norm_self || !lw.self_q || !lw.self_k || !lw.self_v || !lw.self_out ||
                !lw.norm_cross || !lw.cross_q || !lw.cross_k || !lw.cross_v || !lw.cross_out ||
                !lw.norm_ffn || !lw.fc1_w || !lw.fc1_b || !lw.fc2_w || !lw.fc2_b) {
                impl_->reset();
                return false;
            }
        }
    }

    if (opts.shared_allocr) {
        impl_->allocr      = static_cast<ggml_gallocr_t>(opts.shared_allocr);
        impl_->owns_allocr = false;
    } else {
        impl_->allocr      = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
        impl_->owns_allocr = true;
    }
    auto env_on = [](const char * name, bool def) {
        const char * v = std::getenv(name);
        if (!v || !*v) return def;
        return !(v[0] == '0' && v[1] == '\0');
    };
    impl_->use_fused_stream = env_on("GGML_ARIFI_MOONSHINE_FUSED_STREAM", true);
    impl_->use_cached_dec   = env_on("GGML_ARIFI_MOONSHINE_CACHED_DEC", true);
    if (!impl_->hotword_phrases.empty()) {
        auto copy = impl_->hotword_phrases;
        set_hotwords(copy);
    }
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

std::vector<int32_t> MoonshineSttModel::encode_phrase(const std::string & phrase) const {
    std::vector<int32_t> out;
    if (!is_loaded() || impl_->vocab_to_id.empty()) return out;

    // Normalize whitespace + prepend SentencePiece ▁ (E2 96 81) prefix
    size_t s0 = 0;
    while (s0 < phrase.size() && (phrase[s0] == ' ' || phrase[s0] == '\t' || phrase[s0] == '\r' || phrase[s0] == '\n')) ++s0;
    size_t s1 = phrase.size();
    while (s1 > s0 && (phrase[s1 - 1] == ' ' || phrase[s1 - 1] == '\t' || phrase[s1 - 1] == '\r' || phrase[s1 - 1] == '\n')) --s1;
    if (s1 <= s0) return out;

    static constexpr const char * kSpSpace = "\xE2\x96\x81";
    std::string sp = kSpSpace;
    bool prev_sp = false;
    for (size_t i = s0; i < s1; ++i) {
        const char ch = phrase[i];
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            if (!prev_sp) sp += kSpSpace;
            prev_sp = true;
        } else {
            sp.push_back(ch);
            prev_sp = false;
        }
    }

    // Split into UTF-8 codepoint strings
    std::vector<std::string> syms;
    for (size_t i = 0; i < sp.size(); ) {
        const uint8_t b = static_cast<uint8_t>(sp[i]);
        size_t len = 1;
        if ((b & 0xE0u) == 0xC0u)      len = 2;
        else if ((b & 0xF0u) == 0xE0u) len = 3;
        else if ((b & 0xF8u) == 0xF0u) len = 4;
        if (i + len > sp.size()) len = sp.size() - i;
        syms.push_back(sp.substr(i, len));
        i += len;
    }

    if (!impl_->bpe_ranks.empty()) {
        // Exact BPE merge loop (lowest merge rank first)
        while (syms.size() >= 2) {
            int best_rank = std::numeric_limits<int>::max();
            size_t best_idx = syms.size();
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string key;
                key.reserve(syms[i].size() + 1 + syms[i + 1].size());
                key += syms[i];
                key.push_back(' ');
                key += syms[i + 1];
                auto it = impl_->bpe_ranks.find(key);
                if (it != impl_->bpe_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx  = i;
                }
            }
            if (best_idx >= syms.size()) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
        }
        for (const auto & piece : syms) {
            auto it = impl_->vocab_to_id.find(piece);
            if (it != impl_->vocab_to_id.end()) {
                out.push_back(it->second);
            } else {
                // Byte fallback <0xXX>
                for (unsigned char c : piece) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "<0x%02X>", static_cast<unsigned>(c));
                    auto bit = impl_->vocab_to_id.find(buf);
                    if (bit != impl_->vocab_to_id.end()) out.push_back(bit->second);
                }
            }
        }
    } else {
        // Greedy longest-piece fallback if merges table is absent
        size_t pos = 0;
        while (pos < sp.size()) {
            size_t best_len = 0;
            int32_t best_id = -1;
            const size_t max_l = std::min<size_t>(32, sp.size() - pos);
            for (size_t l = max_l; l >= 1; --l) {
                auto it = impl_->vocab_to_id.find(sp.substr(pos, l));
                if (it != impl_->vocab_to_id.end()) {
                    best_len = l;
                    best_id  = it->second;
                    break;
                }
            }
            if (best_id >= 0) {
                out.push_back(best_id);
                pos += best_len;
            } else {
                ++pos;
            }
        }
    }
    return out;
}

MoonshinePhraseScore MoonshineSttModel::score_phrase_cached(
    std::span<const int32_t> target_tokens,
    std::span<const int32_t> prefix_tokens) {
    MoonshinePhraseScore out;
    if (!is_loaded() || impl_->cross_T2 <= 0 || target_tokens.empty()) return out;

    const auto t0 = std::chrono::steady_clock::now();
    const int total_steps = static_cast<int>(prefix_tokens.size() + target_tokens.size());
    impl_->alloc_self_cache(std::max(total_steps + 2, 64));

    int32_t cur_tok = impl_->cfg.bos_id;
    int pos = 0;
    for (int32_t ptok : prefix_tokens) {
        (void) impl_->decode_step(cur_tok, pos, nullptr, std::max(total_steps, 64));
        cur_tok = ptok;
        ++pos;
    }

    out.tok_logprobs.reserve(target_tokens.size());
    out.tok_margins.reserve(target_tokens.size());
    double sum_lp = 0.0;
    double sum_mg = 0.0;
    float  min_lp = 0.0f;
    float  min_mg = 0.0f;
    for (size_t i = 0; i < target_tokens.size(); ++i) {
        const int32_t tgt = target_tokens[i];
        float best_p  = 1.0f;
        float score_p = 0.0f;
        (void) impl_->decode_step(cur_tok, pos, &best_p, std::max(total_steps, 64), tgt, &score_p);
        const float lp_tgt  = std::log(std::clamp(score_p, 1e-7f, 1.0f));
        const float lp_best = std::log(std::clamp(best_p,  1e-7f, 1.0f));
        const float mg      = std::min(0.0f, lp_tgt - lp_best);
        out.tok_logprobs.push_back(lp_tgt);
        out.tok_margins.push_back(mg);
        sum_lp += static_cast<double>(lp_tgt);
        sum_mg += static_cast<double>(mg);
        if (i == 0 || lp_tgt < min_lp) min_lp = lp_tgt;
        if (i == 0 || mg < min_mg)     min_mg = mg;
        cur_tok = tgt;
        ++pos;
    }
    const double inv_n = 1.0 / static_cast<double>(target_tokens.size());
    out.avg_logprob     = static_cast<float>(sum_lp * inv_n);
    out.min_tok_logprob = min_lp;
    out.avg_margin      = static_cast<float>(sum_mg * inv_n);
    out.min_tok_margin  = min_mg;
    out.ms              = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

MoonshineResult MoonshineSttModel::transcribe(
    std::span<const float> audio,
    uint32_t sample_rate,
    int max_tokens,
    bool use_context) {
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

    const auto td0 = std::chrono::steady_clock::now();
    impl_->decode_sequence(max_tokens, use_context, res.tokens, res.avg_logprob, res.avg_prob);
    const auto td1 = std::chrono::steady_clock::now();

    res.text      = decode_tokens(res.tokens);
    res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    res.total_ms  = std::chrono::duration<double, std::milli>(td1 - t0).count();
    return res;
}

void MoonshineSttModel::stream_reset() {
    if (!is_loaded()) return;
    impl_->stream_reset_state();
}

int MoonshineSttModel::stream_push(std::span<const float> audio_16k) {
    if (!is_loaded() || audio_16k.empty()) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    impl_->stream.pcm_pending.insert(impl_->stream.pcm_pending.end(), audio_16k.begin(), audio_16k.end());
    impl_->stream.total_pcm += audio_16k.size();

    // Emit incremental chunks of >= 32 T2 frames (32 * 320 = 10,240 samples = 640 ms)
    // Always aligned to 4 * frame_len = 320 samples so causal strided convs are bit-exact!
    const size_t step_unit  = static_cast<size_t>(impl_->cfg.frame_len) * 4u;
    const size_t chunk_min  = step_unit * 32u;
    int emitted = 0;
    if (impl_->stream.pcm_pending.size() >= chunk_min) {
        const size_t n_take = (impl_->stream.pcm_pending.size() / step_unit) * step_unit;
        emitted = impl_->process_stream_chunk(
            std::span<const float>(impl_->stream.pcm_pending.data(), n_take), false);
        impl_->stream.pcm_pending.erase(
            impl_->stream.pcm_pending.begin(),
            impl_->stream.pcm_pending.begin() + static_cast<ptrdiff_t>(n_take));
    }
    impl_->stream.push_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return emitted;
}

MoonshineResult MoonshineSttModel::stream_peek(int max_tokens) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!is_loaded()) throw std::runtime_error("MoonshineSttModel::stream_peek called before load()");

    MoonshineResult res;
    res.audio_s = static_cast<double>(impl_->stream.total_pcm) / static_cast<double>(impl_->cfg.sample_rate);
    if (impl_->stream.total_pcm < impl_->cfg.frame_len * 4) return res;

    // On the default fused Vulkan streaming path, process_stream_chunk_fused(..., is_final=true)
    // does NOT mutate conv1_hist, conv2_hist, layers, or enc_accum — only stream.total_t2!
    // On the non-fused fallback path, snapshot/restore the rolling StreamState.
    const int saved_t2 = impl_->stream.total_t2;
    std::unique_ptr<Impl::StreamState> saved_state;
    if (!impl_->use_fused_stream) {
        saved_state = std::make_unique<Impl::StreamState>(impl_->stream);
    }

    const size_t flen    = impl_->cfg.frame_len;
    const size_t rem_use = (impl_->stream.pcm_pending.size() / flen) * flen;
    const auto te0 = std::chrono::steady_clock::now();
    try {
        (void) impl_->process_stream_chunk(
            std::span<const float>(impl_->stream.pcm_pending.data(), rem_use), true);
        if (!impl_->use_fused_stream) {
            impl_->build_cross_kv_from_accum();
        }
    } catch (...) {
        if (saved_state) {
            impl_->stream = std::move(*saved_state);
        } else {
            impl_->stream.total_t2 = saved_t2;
        }
        throw;
    }
    const auto te1 = std::chrono::steady_clock::now();
    res.encode_ms  = std::chrono::duration<double, std::milli>(te1 - te0).count();
    res.enc_frames = impl_->stream.total_t2;

    // Immediately restore rolling stream state so subsequent stream_push() / stream_finish() is 100% bit-exact!
    if (saved_state) {
        impl_->stream = std::move(*saved_state);
    } else {
        impl_->stream.total_t2 = saved_t2;
    }
    if (res.enc_frames <= 0) return res;

    if (max_tokens <= 0) {
        max_tokens = std::clamp(static_cast<int>(std::ceil(res.audio_s * 10.0)) + 16, 32, 512);
    }

    const auto td0 = std::chrono::steady_clock::now();
    impl_->decode_sequence(max_tokens, /*use_context=*/true, res.tokens, res.avg_logprob, res.avg_prob);
    const auto td1 = std::chrono::steady_clock::now();

    res.text      = decode_tokens(res.tokens);
    res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    res.total_ms  = std::chrono::duration<double, std::milli>(td1 - t0).count();
    return res;
}

MoonshineResult MoonshineSttModel::stream_finish(int max_tokens) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!is_loaded()) throw std::runtime_error("MoonshineSttModel::stream_finish called before load()");

    MoonshineResult res;
    res.audio_s = static_cast<double>(impl_->stream.total_pcm) / static_cast<double>(impl_->cfg.sample_rate);
    if (impl_->stream.total_pcm < impl_->cfg.frame_len * 4) return res;

    // Encode remaining tail (exact frame_len multiple matching offline T0 = total_pcm / frame_len)
    const size_t flen = impl_->cfg.frame_len;
    const size_t rem_use = (impl_->stream.pcm_pending.size() / flen) * flen;
    const auto te0 = std::chrono::steady_clock::now();
    (void) impl_->process_stream_chunk(
        std::span<const float>(impl_->stream.pcm_pending.data(), rem_use), true);
    impl_->stream.pcm_pending.clear();
    if (!impl_->use_fused_stream) {
        impl_->build_cross_kv_from_accum();
    }
    const auto te1 = std::chrono::steady_clock::now();
    res.encode_ms  = std::chrono::duration<double, std::milli>(te1 - te0).count();
    res.enc_frames = impl_->stream.total_t2;
    if (res.enc_frames <= 0) return res;

    if (max_tokens <= 0) {
        max_tokens = std::clamp(static_cast<int>(std::ceil(res.audio_s * 10.0)) + 16, 32, 512);
    }

    const auto td0 = std::chrono::steady_clock::now();
    impl_->decode_sequence(max_tokens, /*use_context=*/true, res.tokens, res.avg_logprob, res.avg_prob);
    const auto td1 = std::chrono::steady_clock::now();

    res.text      = decode_tokens(res.tokens);
    res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    res.total_ms  = std::chrono::duration<double, std::milli>(td1 - t0).count();
    return res;
}

void MoonshineSttModel::warmup_streaming() {
    if (!is_loaded()) return;
    if (const char * ev = std::getenv("GGML_ARIFI_MOONSHINE_WARMUP_SWEEP"); ev && ev[0] == '0') {
        return;
    }
    // Only needed on GPU backends (Vulkan lazy shader compilation across matmul N-buckets);
    // CPU needs no shader compilation warmup.
    if (impl_->backend_name_str.rfind("Vulkan", 0) != 0) {
        return;
    }

    // Generate a low-amplitude non-silent chirp so CMVN/asinh exercises real numeric paths
    std::vector<float> buf(10240, 0.0f);
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = 0.02f * std::sin(0.08f * static_cast<float>(i));
    }

    // 1. Short utterances without prior chunk (stream.total_t2 == 0, no t_prev_accum concat)
    for (size_t rem : {1600u, 5120u}) {
        stream_reset();
        impl_->stream.pcm_pending.assign(buf.begin(), buf.begin() + static_cast<ptrdiff_t>(rem));
        impl_->stream.total_pcm = rem;
        (void) impl_->process_stream_chunk(
            std::span<const float>(impl_->stream.pcm_pending.data(), rem), true);
    }

    // 2. Single streaming chunk (N=32) followed by non-destructive finalization across every
    //    critical ggml-vulkan matmul/MMVQ/MMQ/FA bucket:
    //    - T0/T1/T2_0 in 1..8 (all 8 mul_mat_vec / mmvq pipelines!)
    //    - T2_0 = 11 (unaligned small), 16 (aligned small + total_T2=48 aligned MMQ/FA),
    //      26 (total_T2=58 unaligned MMQ/FA)
    stream_reset();
    (void) stream_push(std::span<const float>(buf.data(), 10240));
    const int base_t2 = impl_->stream.total_t2;
    const std::initializer_list<size_t> tail_sizes = {
        0u, 320u, 400u, 480u, 560u, 640u, 800u, 960u,
        1120u, 1280u, 1600u, 1920u, 2240u, 2560u, 3520u, 5120u, 8320u
    };
    for (size_t rem : tail_sizes) {
        std::unique_ptr<Impl::StreamState> saved;
        if (!impl_->use_fused_stream) {
            saved = std::make_unique<Impl::StreamState>(impl_->stream);
        }
        (void) impl_->process_stream_chunk(
            std::span<const float>(buf.data(), rem), true);
        if (saved) {
            impl_->stream = std::move(*saved);
        } else {
            impl_->stream.total_t2 = base_t2;
        }
    }

    // 3. Multi-chunk buckets: total_T2=64 (2 chunks, rem=0 -> aligned K%64==0 cross-attn FA!)
    //    and total_T2=128 / 135 (4 chunks -> large aligned & unaligned buckets).
    (void) stream_push(std::span<const float>(buf.data(), 10240));
    const int mid_t2 = impl_->stream.total_t2;
    for (size_t rem : {0u, 1600u}) {
        std::unique_ptr<Impl::StreamState> saved;
        if (!impl_->use_fused_stream) {
            saved = std::make_unique<Impl::StreamState>(impl_->stream);
        }
        (void) impl_->process_stream_chunk(
            std::span<const float>(buf.data(), rem), true);
        if (rem == 0u && impl_->cross_T2 > 0) {
            // Warm aligned cross-attention FlashAttention (cross_T2 = 64, % 64 == 0) in decoder!
            impl_->alloc_self_cache(66);
            float p0 = 1.0f;
            (void) impl_->decode_step(impl_->cfg.bos_id, 0, &p0, 64);
        }
        if (saved) {
            impl_->stream = std::move(*saved);
        } else {
            impl_->stream.total_t2 = mid_t2;
        }
    }
    for (int c = 0; c < 2; ++c) {
        (void) stream_push(std::span<const float>(buf.data(), 10240));
    }
    const int long_t2 = impl_->stream.total_t2;
    for (size_t rem : {0u, 2240u}) {
        std::unique_ptr<Impl::StreamState> saved;
        if (!impl_->use_fused_stream) {
            saved = std::make_unique<Impl::StreamState>(impl_->stream);
        }
        (void) impl_->process_stream_chunk(
            std::span<const float>(buf.data(), rem), true);
        if (saved) {
            impl_->stream = std::move(*saved);
        } else {
            impl_->stream.total_t2 = long_t2;
        }
    }

    // 4. Warm cached decoder graph for BOTH win_len=64 & win_len=128 and multi-token pos=0,1
    //    (unlike silence-only warmup which hits EOS at pos=0 and never warms pos>=1!).
    if (impl_->cross_T2 > 0) {
        impl_->alloc_self_cache(130);
        float p0 = 1.0f;
        (void) impl_->decode_step(impl_->cfg.bos_id, 0, &p0, 64);
        (void) impl_->decode_step(impl_->cfg.bos_id, 1, &p0, 64);
        (void) impl_->decode_step(impl_->cfg.bos_id, 0, &p0, 128);
        (void) impl_->decode_step(impl_->cfg.bos_id, 1, &p0, 128);
    }

    stream_reset();
}

// Build F16 streaming sliding-window mask [K_total, GGML_PAD(Q_len, 64)]
// where query q corresponds to index (prev_len + q) within keys [0 .. prev_len + K_new - 1].
std::vector<ggml_fp16_t> build_streaming_window_mask(int Q_len, int prev_len, int K_total, int left_w, int right_w) {
    const int64_t Q_pad = GGML_PAD(Q_len, 64);
    std::vector<float> row_f32(static_cast<size_t>(K_total));
    std::vector<ggml_fp16_t> out(static_cast<size_t>(K_total) * static_cast<size_t>(Q_pad));
    const float neg_inf = -std::numeric_limits<float>::infinity();

    for (int64_t q = 0; q < Q_pad; ++q) {
        const int qi = prev_len + ((q < Q_len) ? static_cast<int>(q) : (Q_len - 1));
        for (int k = 0; k < K_total; ++k) {
            const int dist = qi - k;
            const bool allow = (dist >= 0 && dist < left_w) || (dist < 0 && -dist < right_w);
            row_f32[static_cast<size_t>(k)] = allow ? 0.0f : neg_inf;
        }
        ggml_fp32_to_fp16_row(row_f32.data(), out.data() + static_cast<size_t>(q) * K_total, K_total);
    }
    return out;
}

} // namespace llama_voice
