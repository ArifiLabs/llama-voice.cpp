#include "llama_voice/cohere_asr.hpp"
#include "llama_voice/higgs_encoder.hpp"
#include "llama_voice/hotwords.hpp"
#include "llama_voice/reverb_tts.hpp"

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
#ifdef LLAMA_VOICE_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llama_voice {

namespace {

constexpr double kPi           = 3.14159265358979323846;
constexpr double kLogZeroGuard = 1.0 / 16777216.0; // 2^-24
constexpr double kNormEps      = 1e-5;

uint32_t get_u32_kv(gguf_context * gctx, const char * key, uint32_t def) {
    const int64_t id = gguf_find_key(gctx, key);
    return (id >= 0) ? gguf_get_val_u32(gctx, id) : def;
}

float get_f32_kv(gguf_context * gctx, const char * key, float def) {
    const int64_t id = gguf_find_key(gctx, key);
    return (id >= 0) ? gguf_get_val_f32(gctx, id) : def;
}

bool get_bool_kv(gguf_context * gctx, const char * key, bool def) {
    const int64_t id = gguf_find_key(gctx, key);
    return (id >= 0) ? gguf_get_val_bool(gctx, id) : def;
}

ggml_tensor * req_tensor(ggml_context * ctx, const std::string & name, std::string * err) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (!t && err) *err = "Missing Cohere ASR GGUF tensor: " + name;
    return t;
}

// Precomputed 512-point radix-2 FFT tables (zero std::cos/sin calls in hot loop!)
struct FastFft512 {
    std::array<uint16_t, 512> bitrev{};
    std::array<float, 256>    tw_re{}; // twiddles for largest stage (stride down for smaller stages)
    std::array<float, 256>    tw_im{};

    FastFft512() {
        for (size_t i = 0; i < 512; ++i) {
            size_t r = 0, x = i;
            for (int b = 0; b < 9; ++b) { r = (r << 1) | (x & 1u); x >>= 1; }
            bitrev[i] = static_cast<uint16_t>(r);
        }
        for (size_t k = 0; k < 256; ++k) {
            const double ang = -2.0 * kPi * static_cast<double>(k) / 512.0;
            tw_re[k] = static_cast<float>(std::cos(ang));
            tw_im[k] = static_cast<float>(std::sin(ang));
        }
    }

    void rfft_power(const float * in512, float * pow257) const noexcept {
        float re[512];
        float im[512];
        for (size_t i = 0; i < 512; ++i) {
            re[i] = in512[bitrev[i]];
            im[i] = 0.0f;
        }
        for (size_t half = 1, step = 256; half < 512; half <<= 1, step >>= 1) {
            const size_t len = half << 1;
            for (size_t i = 0; i < 512; i += len) {
                for (size_t j = 0; j < half; ++j) {
                    const size_t tw = j * step;
                    const float wr = tw_re[tw];
                    const float wi = tw_im[tw];
                    const float vr = re[i + j + half] * wr - im[i + j + half] * wi;
                    const float vi = re[i + j + half] * wi + im[i + j + half] * wr;
                    const float ur = re[i + j];
                    const float ui = im[i + j];
                    re[i + j]        = ur + vr;
                    im[i + j]        = ui + vi;
                    re[i + j + half] = ur - vr;
                    im[i + j + half] = ui - vi;
                }
            }
        }
        for (size_t k = 0; k < 257; ++k) {
            pow257[k] = re[k] * re[k] + im[k] * im[k];
        }
    }
};

struct SpBpeVocab {
    std::vector<std::string>                 id_to_tok;
    std::unordered_map<std::string, int32_t> tok_to_id;
    std::unordered_map<std::string, int32_t> merge_ranks;
    std::array<int32_t, 256>                 byte_tok_id;

    SpBpeVocab() { byte_tok_id.fill(-1); }

    void load(gguf_context * gctx, const char * tok_key, const char * merge_key) {
        id_to_tok.clear();
        tok_to_id.clear();
        merge_ranks.clear();
        byte_tok_id.fill(-1);

        const int64_t tk = gguf_find_key(gctx, tok_key);
        if (tk >= 0) {
            const size_t n = gguf_get_arr_n(gctx, tk);
            id_to_tok.resize(n);
            for (size_t i = 0; i < n; ++i) {
                std::string s = gguf_get_arr_str(gctx, tk, i);
                id_to_tok[i]  = s;
                if (!s.empty()) {
                    tok_to_id.emplace(s, static_cast<int32_t>(i));
                    if (s.size() == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
                        char * endp = nullptr;
                        const unsigned long v = std::strtoul(s.c_str() + 3, &endp, 16);
                        if (endp == s.c_str() + 5 && v < 256) {
                            byte_tok_id[v] = static_cast<int32_t>(i);
                        }
                    }
                }
            }
        }
        const int64_t mk = gguf_find_key(gctx, merge_key);
        if (mk >= 0) {
            const size_t n = gguf_get_arr_n(gctx, mk);
            merge_ranks.reserve(n * 2);
            for (size_t i = 0; i < n; ++i) {
                merge_ranks.emplace(gguf_get_arr_str(gctx, mk, i), static_cast<int32_t>(i));
            }
        }
    }

    std::vector<int32_t> encode(const std::string & text, bool prepend_space = true) const {
        if (text.empty() || id_to_tok.empty()) return {};
        std::string norm;
        norm.reserve(text.size() + 8);
        if (prepend_space) norm.append("\xE2\x96\x81");
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i] == ' ') norm.append("\xE2\x96\x81");
            else norm.push_back(text[i]);
        }

        std::vector<std::string> syms;
        for (size_t i = 0; i < norm.size();) {
            const uint8_t c = static_cast<uint8_t>(norm[i]);
            size_t len = 1;
            if ((c & 0xE0) == 0xC0 && i + 1 < norm.size()) len = 2;
            else if ((c & 0xF0) == 0xE0 && i + 2 < norm.size()) len = 3;
            else if ((c & 0xF8) == 0xF0 && i + 3 < norm.size()) len = 4;
            syms.push_back(norm.substr(i, len));
            i += len;
        }

        while (syms.size() >= 2) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t  best_idx  = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = merge_ranks.find(syms[i] + " " + syms[i + 1]);
                if (it != merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx  = i;
                }
            }
            if (best_idx == std::string::npos) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1));
        }

        std::vector<int32_t> out;
        out.reserve(syms.size());
        for (const auto & s : syms) {
            auto it = tok_to_id.find(s);
            if (it != tok_to_id.end()) {
                out.push_back(it->second);
            } else {
                for (unsigned char b : s) {
                    if (byte_tok_id[b] >= 0) out.push_back(byte_tok_id[b]);
                }
            }
        }
        return out;
    }

    std::string decode(std::span<const int32_t> ids) const {
        std::string raw;
        for (int32_t id : ids) {
            if (id < 0 || static_cast<size_t>(id) >= id_to_tok.size()) continue;
            const std::string & s = id_to_tok[static_cast<size_t>(id)];
            if (s.empty()) continue;
            if (s.size() >= 4 && s.front() == '<' && s.back() == '>') {
                if (s.size() == 6 && s[1] == '0' && s[2] == 'x') {
                    char * endp = nullptr;
                    const unsigned long v = std::strtoul(s.c_str() + 3, &endp, 16);
                    if (endp == s.c_str() + 5 && v < 256) {
                        raw.push_back(static_cast<char>(v));
                    }
                }
                continue;
            }
            raw += s;
        }
        std::string out;
        out.reserve(raw.size());
        for (size_t i = 0; i < raw.size();) {
            if (i + 2 < raw.size() &&
                static_cast<uint8_t>(raw[i]) == 0xE2 &&
                static_cast<uint8_t>(raw[i + 1]) == 0x96 &&
                static_cast<uint8_t>(raw[i + 2]) == 0x81) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(raw[i]);
                ++i;
            }
        }
        size_t s0 = 0;
        while (s0 < out.size() && (out[s0] == ' ' || out[s0] == '\t' || out[s0] == '\n' || out[s0] == '\r')) ++s0;
        size_t s1 = out.size();
        while (s1 > s0 && (out[s1 - 1] == ' ' || out[s1 - 1] == '\t' || out[s1 - 1] == '\n' || out[s1 - 1] == '\r')) --s1;
        return out.substr(s0, s1 - s0);
    }

    bool is_word_start(int32_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= id_to_tok.size()) return false;
        const std::string & s = id_to_tok[static_cast<size_t>(id)];
        return s.size() >= 3 &&
               static_cast<uint8_t>(s[0]) == 0xE2 &&
               static_cast<uint8_t>(s[1]) == 0x96 &&
               static_cast<uint8_t>(s[2]) == 0x81;
    }
};

struct EncLayerWeights {
    ggml_tensor * ff1_norm_w = nullptr;
    ggml_tensor * ff1_gu_w   = nullptr, * ff1_gu_b   = nullptr; // load-time fused [D, 2*FFN], 0 extra VRAM!
    ggml_tensor * ff1_down_w = nullptr, * ff1_down_b = nullptr;

    ggml_tensor * att_norm_w   = nullptr;
    ggml_tensor * att_qkv_w    = nullptr; // load-time fused [D, 3*D], 0 extra VRAM!
    ggml_tensor * att_o_w      = nullptr, * att_o_b = nullptr;
    ggml_tensor * att_q_norm_w = nullptr, * att_k_norm_w = nullptr;

    ggml_tensor * conv_norm_w = nullptr;
    ggml_tensor * conv_pw1_w  = nullptr, * conv_pw1_b = nullptr;
    ggml_tensor * conv_dw_w   = nullptr, * conv_dw_b  = nullptr; // transposed CWHN [D, CK] at load time!
    ggml_tensor * conv_pw2_w  = nullptr, * conv_pw2_b = nullptr;

    ggml_tensor * ff2_norm_w = nullptr;
    ggml_tensor * ff2_gu_w   = nullptr, * ff2_gu_b   = nullptr; // load-time fused [D, 2*FFN], 0 extra VRAM!
    ggml_tensor * ff2_down_w = nullptr, * ff2_down_b = nullptr;
};

struct DecLayerWeights {
    ggml_tensor * sa_norm_w   = nullptr;
    ggml_tensor * sa_qkv_w    = nullptr; // load-time fused [DD, DD + 2*DKV*DDh], 0 extra VRAM!
    ggml_tensor * sa_o_w      = nullptr;
    ggml_tensor * sa_q_norm_w = nullptr, * sa_k_norm_w = nullptr;

    ggml_tensor * ca_norm_w   = nullptr;
    ggml_tensor * ca_q_w      = nullptr;
    ggml_tensor * ca_kv_w     = nullptr; // load-time fused [DD, 2*DD], 0 extra VRAM!
    ggml_tensor * ca_o_w      = nullptr;
    ggml_tensor * ca_q_norm_w = nullptr, * ca_k_norm_w = nullptr;

    ggml_tensor * ffn_norm_w = nullptr;
    ggml_tensor * ffn_gu_w   = nullptr; // load-time fused [DD, 2*DFF], 0 extra VRAM!
    ggml_tensor * ffn_gate_w = nullptr; // separate [DD, DFF] when Vulkan fused MUL_MAT_GATE_UP_SWIGLU is active
    ggml_tensor * ffn_up_w   = nullptr;
    ggml_tensor * ffn_down_w = nullptr;
};

struct AlignBlockWeights {
    ggml_tensor * norm_w = nullptr, * norm_b = nullptr;
    ggml_tensor * conv_w = nullptr, * conv_b = nullptr;
    ggml_tensor * pw_w   = nullptr, * pw_b   = nullptr;
};

struct CtcSpan {
    int32_t label = 0;
    int     start = 0;
    int     end   = 0;
};

std::vector<CtcSpan> ctc_forced_align(
    const float *                log_probs,
    int                          T,
    int                          V,
    const std::vector<int32_t> & targets,
    int32_t                      blank_id) {
    const int L = static_cast<int>(targets.size());
    if (L == 0 || T <= 0) return {};
    const int S = 2 * L + 1;
    std::vector<int32_t> ext(static_cast<size_t>(S), blank_id);
    for (int i = 0; i < L; ++i) ext[static_cast<size_t>(2 * i + 1)] = targets[static_cast<size_t>(i)];

    constexpr float kNegInf = -1e30f;
    std::vector<float>   dp(static_cast<size_t>(T) * S, kNegInf);
    std::vector<uint8_t> bp(static_cast<size_t>(T) * S, 0);

    dp[0] = log_probs[blank_id];
    if (S > 1) dp[1] = log_probs[ext[1]];

    for (int t = 1; t < T; ++t) {
        const float * lp = log_probs + static_cast<size_t>(t) * V;
        const float * pr = dp.data() + static_cast<size_t>(t - 1) * S;
        float *       cu = dp.data() + static_cast<size_t>(t) * S;
        uint8_t *     bt = bp.data() + static_cast<size_t>(t) * S;
        for (int s = 0; s < S; ++s) {
            float   best = pr[s];
            uint8_t step = 0;
            if (s > 0 && pr[s - 1] > best) { best = pr[s - 1]; step = 1; }
            if (s > 1 && ext[static_cast<size_t>(s)] != blank_id &&
                ext[static_cast<size_t>(s)] != ext[static_cast<size_t>(s - 2)] &&
                pr[s - 2] > best) {
                best = pr[s - 2];
                step = 2;
            }
            if (best > kNegInf * 0.5f) {
                cu[s] = best + lp[ext[static_cast<size_t>(s)]];
                bt[s] = step;
            }
        }
    }

    int s = (dp[static_cast<size_t>(T - 1) * S + (S - 1)] >= dp[static_cast<size_t>(T - 1) * S + (S - 2)])
                ? (S - 1)
                : (S - 2);
    if (dp[static_cast<size_t>(T - 1) * S + s] <= kNegInf * 0.5f) return {};

    std::vector<int32_t> path(static_cast<size_t>(T), blank_id);
    for (int t = T - 1; t >= 0; --t) {
        path[static_cast<size_t>(t)] = ext[static_cast<size_t>(s)];
        if (t > 0) s -= static_cast<int>(bp[static_cast<size_t>(t) * S + s]);
    }

    std::vector<CtcSpan> spans;
    for (int t = 0; t < T;) {
        if (path[static_cast<size_t>(t)] == blank_id) { ++t; continue; }
        int e = t + 1;
        while (e < T && path[static_cast<size_t>(e)] == path[static_cast<size_t>(t)]) ++e;
        spans.push_back({path[static_cast<size_t>(t)], t, e});
        t = e;
    }
    return spans;
}

bool place_word_boundaries(
    const std::vector<double> &                    start_scores,
    const std::vector<double> &                    end_scores,
    const std::vector<std::pair<double, double>> & anchors,
    double                                         window,
    double                                         penalty,
    int                                            min_duration,
    std::vector<std::pair<int, int>> &             out_bounds) {
    out_bounds.clear();
    if (anchors.empty()) return true;
    const int num_pos = static_cast<int>(start_scores.size());
    constexpr double kUnreach = -1e18;

    int                 prev_start = 0;
    std::vector<double> prev_vals;
    std::vector<double> prev_best;
    std::vector<int>    prev_best_idx;

    struct BpRow {
        int              start = 0;
        std::vector<int> idx;
    };
    std::vector<BpRow> backpointers(2 * anchors.size());

    for (size_t b = 0; b < 2 * anchors.size(); ++b) {
        const double anchor = (b % 2 == 0) ? anchors[b / 2].first : anchors[b / 2].second;
        const int    low    = std::max(0, static_cast<int>(std::floor(anchor - window)));
        const int    high   = std::min(num_pos - 1, static_cast<int>(std::ceil(anchor + window)));
        if (low > high) return false;
        const int len = high - low + 1;
        std::vector<double> vals(static_cast<size_t>(len), kUnreach);
        const auto & sc = (b % 2 == 0) ? start_scores : end_scores;

        if (b == 0) {
            for (int i = 0; i < len; ++i) {
                const int pos = low + i;
                vals[static_cast<size_t>(i)] = sc[static_cast<size_t>(pos)] - penalty * std::fabs(pos - anchor);
            }
        } else {
            const int gap = (b % 2 == 1) ? min_duration : 0;
            backpointers[b].start = prev_start;
            backpointers[b].idx.assign(static_cast<size_t>(len), 0);
            for (int i = 0; i < len; ++i) {
                const int pos    = low + i;
                const int latest = std::min(pos - gap, prev_start + static_cast<int>(prev_vals.size()) - 1) - prev_start;
                if (latest >= 0) {
                    const double best = prev_best[static_cast<size_t>(latest)];
                    if (best > kUnreach * 0.5) {
                        vals[static_cast<size_t>(i)] =
                            (sc[static_cast<size_t>(pos)] - penalty * std::fabs(pos - anchor)) + best;
                        backpointers[b].idx[static_cast<size_t>(i)] = prev_best_idx[static_cast<size_t>(latest)];
                    }
                }
            }
        }

        double max_v = kUnreach;
        for (double v : vals) max_v = std::max(max_v, v);
        if (max_v < kUnreach * 0.5) return false;

        prev_start = low;
        prev_vals  = std::move(vals);
        prev_best.resize(static_cast<size_t>(len));
        prev_best_idx.resize(static_cast<size_t>(len));
        double run_max = kUnreach;
        int    run_idx = 0;
        for (int i = 0; i < len; ++i) {
            if (prev_vals[static_cast<size_t>(i)] >= run_max) {
                run_max = prev_vals[static_cast<size_t>(i)];
                run_idx = i;
            }
            prev_best[static_cast<size_t>(i)]     = run_max;
            prev_best_idx[static_cast<size_t>(i)] = run_idx;
        }
    }

    int best_i = 0;
    for (int i = 1; i < static_cast<int>(prev_vals.size()); ++i) {
        if (prev_vals[static_cast<size_t>(i)] > prev_vals[static_cast<size_t>(best_i)]) best_i = i;
    }
    std::vector<int> path(2 * anchors.size(), 0);
    int pos = prev_start + best_i;
    int win_start = prev_start;
    path[2 * anchors.size() - 1] = pos;
    for (int b = static_cast<int>(2 * anchors.size()) - 1; b > 0; --b) {
        const auto & bp = backpointers[static_cast<size_t>(b)];
        pos       = bp.start + bp.idx[static_cast<size_t>(pos - win_start)];
        win_start = bp.start;
        path[static_cast<size_t>(b - 1)] = pos;
    }
    out_bounds.resize(anchors.size());
    for (size_t w = 0; w < anchors.size(); ++w) {
        out_bounds[w] = {path[2 * w], path[2 * w + 1]};
    }
    return true;
}

std::string normalize_for_alignment(const std::string & word) {
    std::string out;
    out.reserve(word.size());
    for (size_t i = 0; i < word.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(word[i]);
        if (c >= 'A' && c <= 'Z') out.push_back(static_cast<char>(c - 'A' + 'a'));
        else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c >= 0x80) out.push_back(static_cast<char>(c));
        else if (c == '.' && i > 0 && i + 1 < word.size() &&
                 std::isdigit(static_cast<unsigned char>(word[i - 1])) &&
                 std::isdigit(static_cast<unsigned char>(word[i + 1]))) {
            out.push_back('.');
        }
    }
    return out;
}

std::string format_srt_ts(double sec) {
    const int64_t ms = std::max<int64_t>(0, static_cast<int64_t>(std::llround(sec * 1000.0)));
    const int hh = static_cast<int>(ms / 3600000);
    const int mm = static_cast<int>((ms % 3600000) / 60000);
    const int ss = static_cast<int>((ms % 60000) / 1000);
    const int mr = static_cast<int>(ms % 1000);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d,%03d", hh, mm, ss, mr);
    return buf;
}

std::string format_vtt_ts(double sec) {
    std::string s = format_srt_ts(sec);
    for (char & c : s) if (c == ',') c = '.';
    return s;
}

std::string json_esc(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
        else o.push_back(static_cast<char>(c));
    }
    return o;
}

} // namespace

struct CohereAsrModel::Impl {
    CohereAsrConfig cfg;
    bool            loaded       = false;
    std::string     backend_name = "none";

    ggml_backend_t        backend      = nullptr;
    bool                  owns_backend = false;
    ggml_context *        weights_ctx  = nullptr;
    ggml_backend_buffer_t weights_buf  = nullptr;
    ggml_gallocr_t        allocr       = nullptr;
    bool                  owns_allocr  = false;

    // Persistent KV buffers on GPU/CPU
    ggml_context *        kv_ctx       = nullptr;
    ggml_backend_buffer_t kv_buf       = nullptr;
    int                   kv_max_enc_T = 0;
    int                   kv_max_dec_T = 0;
    std::vector<ggml_tensor *> k_cross; // [dec_hd, kv_max_enc_T, dec_nh] F16
    std::vector<ggml_tensor *> v_cross; // [dec_hd, kv_max_enc_T, dec_nh] F16
    std::vector<ggml_tensor *> k_self;  // [dec_hd, kv_max_dec_T, dec_nkv] F16
    std::vector<ggml_tensor *> v_self;  // [dec_hd, kv_max_dec_T, dec_nkv] F16

    // Static-shape cached decoder graph (zero ggml_init / zero gallocr per token!)
    struct CachedDecGraph {
        ggml_gallocr_t        allocr  = nullptr;
        ggml_context *        ctx     = nullptr;
        ggml_cgraph *         gf      = nullptr;
        std::vector<uint8_t>  buf;
        ggml_context *        io_ctx  = nullptr;
        ggml_backend_buffer_t io_buf  = nullptr;
        ggml_tensor *         t_tok   = nullptr;
        ggml_tensor *         t_pos   = nullptr;
        ggml_tensor *         t_slot  = nullptr;
        ggml_tensor *         t_smask = nullptr;
        ggml_tensor *         t_cmask = nullptr;
        ggml_tensor *         t_best      = nullptr;
        ggml_tensor *         t_prob      = nullptr;
        ggml_tensor *         t_logit     = nullptr;
        ggml_tensor *         t_align_att = nullptr; // [enc_cap] F32 averaged cross-attn probs (AlignAtt B=1)
        int                   B           = 0;
        int                   enc_cap     = 0;
        int                   kv_win      = 0;
        bool                  want_logits = false;
        bool                  last_only   = false;
        int                   stride_out  = 0; // 0 = all B (or 1 if last_only); >0 = every stride_out-th tail row
        int                   last_L3     = -1;
        std::vector<std::pair<int, int>> align_heads;

        void reset() {
            if (ctx) { ggml_free(ctx); ctx = nullptr; }
            if (io_buf) { ggml_backend_buffer_free(io_buf); io_buf = nullptr; }
            if (io_ctx) { ggml_free(io_ctx); io_ctx = nullptr; }
            gf = nullptr;
            t_tok = t_pos = t_slot = t_smask = t_cmask = t_best = t_prob = t_logit = t_align_att = nullptr;
            B = enc_cap = kv_win = stride_out = 0;
            last_L3 = -1;
            align_heads.clear();
        }
        void destroy() {
            reset();
            if (allocr) { ggml_gallocr_free(allocr); allocr = nullptr; }
            buf.clear();
        }
    };
    CachedDecGraph dec_greedy_cache; // B=1 greedy with GPU argmax + best_p (8B readback!)
    CachedDecGraph dec_prefill_cache; // B=6 prompt prefill
    CachedDecGraph dec_score_cache;   // B=16/32 cached teacher-forced phrase LLR scorer (~2 ms!)
    CachedDecGraph dec_prefix_cache;  // Forced-prefix wake-recovery continuation prefill (0 re-encode!)
    CachedDecGraph dec_stream_prefill_cache; // Bucketed AlignAtt forced-prefix prefill (B=8/16/32/64/...)
    CachedDecGraph dec_align_greedy_cache;   // B=1 AlignAtt greedy + averaged cross-attn probs (1.5 KB readback!)
    std::array<CachedDecGraph, 7> dec_beam_cache; // B=1..6 batched Tree-KV beam graphs!
    CachedDecGraph dec_batch_prefill_cache;        // Batched N*6 prompt prefill (N=2..8)
    std::array<CachedDecGraph, 9> dec_batch_greedy_cache; // Dynamic active-batch greedy graphs (A=1..8)

    // Cached encoder state from last transcribe_chunk() for zero-reencode score_phrase_cached()
    int                  last_enc_L3     = 0;
    int                  last_enc_bucket = 0;
    std::vector<int32_t> last_prompt;

    // Host mel filterbank (sparse spans!) + precomputed FFT-512
    FastFft512                     fft512;
    std::vector<float>             mel_filters;
    std::vector<std::pair<int, int>> mel_spans;
    std::vector<float>             hann_win;
    SpBpeVocab                     vocab;
    SpBpeVocab                     align_vocab;

    // Model weight tensors
    ggml_tensor * sub_conv0_w = nullptr, * sub_conv0_b = nullptr;
    ggml_tensor * sub_c1_dw_w = nullptr, * sub_c1_dw_b = nullptr;
    ggml_tensor * sub_c1_pw_w = nullptr, * sub_c1_pw_b = nullptr;
    ggml_tensor * sub_c2_dw_w = nullptr, * sub_c2_dw_b = nullptr;
    ggml_tensor * sub_c2_pw_w = nullptr, * sub_c2_pw_b = nullptr;
    ggml_tensor * sub_out_w   = nullptr, * sub_out_b   = nullptr;

    std::vector<EncLayerWeights> enc_layers;
    ggml_tensor * enc_out_norm_w = nullptr;
    ggml_tensor * enc_proj_w     = nullptr;

    ggml_tensor * dec_emb_w      = nullptr;
    std::vector<DecLayerWeights> dec_layers;
    ggml_tensor * dec_out_norm_w = nullptr;

    // Optional 10 ms alignment head weights
    ggml_tensor * align_ctc_w      = nullptr, * align_ctc_b      = nullptr;
    ggml_tensor * align_enc_proj_w = nullptr, * align_enc_proj_b = nullptr;
    ggml_tensor * align_sub        = nullptr;
    ggml_tensor * align_mel_proj_w = nullptr, * align_mel_proj_b = nullptr;
    std::vector<AlignBlockWeights> align_blocks;
    ggml_tensor * align_out_w      = nullptr, * align_out_b      = nullptr;

    // Dynamic contextual hotword trie (caller-supplied, weighted!)
    struct HotwordTrieNode {
        std::vector<std::pair<int32_t, int>> children;
        bool  terminal   = false;
        float step_scale = 1.0f;
        float phrase_cap = 1.0f;
    };
    std::vector<std::pair<std::string, float>> hotword_phrases;
    std::vector<HotwordTrieNode>               hotword_trie;

    std::vector<float> tap_ctc_h;
    std::vector<float> tap_wb_h;

    ~Impl() { clear(); }

    void free_dec_caches() {
        dec_greedy_cache.destroy();
        dec_prefill_cache.destroy();
        dec_score_cache.destroy();
        dec_prefix_cache.destroy();
        dec_stream_prefill_cache.destroy();
        dec_align_greedy_cache.destroy();
        for (auto & c : dec_beam_cache) c.destroy();
        dec_batch_prefill_cache.destroy();
        for (auto & c : dec_batch_greedy_cache) c.destroy();
    }

    void free_kv() {
        free_dec_caches();
        last_enc_L3     = 0;
        last_enc_bucket = 0;
        last_prompt.clear();
        k_cross.clear();
        v_cross.clear();
        k_self.clear();
        v_self.clear();
        if (kv_buf) { ggml_backend_buffer_free(kv_buf); kv_buf = nullptr; }
        if (kv_ctx) { ggml_free(kv_ctx); kv_ctx = nullptr; }
        kv_max_enc_T = 0;
        kv_max_dec_T = 0;
    }

    void clear() {
        free_kv();
        if (allocr && owns_allocr) ggml_gallocr_free(allocr);
        allocr      = nullptr;
        owns_allocr = false;
        if (weights_buf) { ggml_backend_buffer_free(weights_buf); weights_buf = nullptr; }
        if (weights_ctx) { ggml_free(weights_ctx); weights_ctx = nullptr; }
        if (backend && owns_backend) ggml_backend_free(backend);
        backend      = nullptr;
        owns_backend = false;
        enc_layers.clear();
        dec_layers.clear();
        align_blocks.clear();
        loaded       = false;
        backend_name = "none";
    }

    void ensure_kv(int need_enc_T, int need_dec_T) {
        const int enc_cap = std::max(need_enc_T, 448);
        const int dec_cap = std::max(need_dec_T, 1024);
        if (kv_buf && enc_cap <= kv_max_enc_T && dec_cap <= kv_max_dec_T) return;
        free_kv();
        kv_max_enc_T = enc_cap;
        kv_max_dec_T = dec_cap;
        const size_t n_tensors = static_cast<size_t>(cfg.dec_n_layers) * 4 + 8;
        kv_ctx = ggml_init({ggml_tensor_overhead() * n_tensors, nullptr, true});
        k_cross.resize(cfg.dec_n_layers);
        v_cross.resize(cfg.dec_n_layers);
        k_self.resize(cfg.dec_n_layers);
        v_self.resize(cfg.dec_n_layers);
        for (uint32_t l = 0; l < cfg.dec_n_layers; ++l) {
            k_cross[l] = ggml_new_tensor_3d(kv_ctx, GGML_TYPE_F16, cfg.dec_head_dim, kv_max_enc_T, cfg.dec_n_heads);
            v_cross[l] = ggml_new_tensor_3d(kv_ctx, GGML_TYPE_F16, cfg.dec_head_dim, kv_max_enc_T, cfg.dec_n_heads);
            k_self[l]  = ggml_new_tensor_3d(kv_ctx, GGML_TYPE_F16, cfg.dec_head_dim, kv_max_dec_T, cfg.dec_n_kv_heads);
            v_self[l]  = ggml_new_tensor_3d(kv_ctx, GGML_TYPE_F16, cfg.dec_head_dim, kv_max_dec_T, cfg.dec_n_kv_heads);
        }
        kv_buf = ggml_backend_alloc_ctx_tensors(kv_ctx, backend);
        if (!kv_buf) throw std::runtime_error("CohereAsrModel: failed to allocate KV cache buffer");
        ggml_backend_buffer_clear(kv_buf, 0);
    }

    // Fast exact CohereAsrFeatureExtractor log-mel (precomputed FFT-512 + sparse mel spans: ~1 ms!)
    void extract_mel(std::span<const float> audio_16k, std::vector<float> & mel_out, int & out_H0, int & out_L) const {
        const size_t N     = audio_16k.size();
        const int    n_fft = static_cast<int>(cfg.n_fft);
        const int    hop   = static_cast<int>(cfg.hop_length);
        const int    win_l = static_cast<int>(cfg.win_length);
        const int    M     = static_cast<int>(cfg.n_mels);
        const int    n_f   = n_fft / 2 + 1;
        const int    pad   = n_fft / 2;
        const int    w_off = (n_fft - win_l) / 2;

        out_L  = static_cast<int>(N / static_cast<size_t>(hop));
        out_H0 = out_L + 1;
        mel_out.assign(static_cast<size_t>(out_H0) * static_cast<size_t>(M), 0.0f);
        if (out_L <= 0) return;

        std::vector<float> yp(N + static_cast<size_t>(2 * pad), 0.0f);
        if (N > 0) {
            yp[static_cast<size_t>(pad)] = audio_16k[0];
            const float pe = cfg.preemphasis;
            for (size_t i = 1; i < N; ++i) {
                yp[static_cast<size_t>(pad) + i] = audio_16k[i] - pe * audio_16k[i - 1];
            }
        }

        float frame512[512];
        float pow_spec[257];
        std::vector<double> sum_m(static_cast<size_t>(M), 0.0);

        for (int t = 0; t < out_L; ++t) {
            const size_t base = static_cast<size_t>(t) * static_cast<size_t>(hop);
            std::memset(frame512, 0, sizeof(frame512));
            for (int i = 0; i < win_l; ++i) {
                frame512[w_off + i] = yp[base + static_cast<size_t>(w_off + i)] * hann_win[static_cast<size_t>(i)];
            }
            fft512.rfft_power(frame512, pow_spec);
            float * dst = mel_out.data() + static_cast<size_t>(t) * static_cast<size_t>(M);
            for (int m = 0; m < M; ++m) {
                const float * fb = mel_filters.data() + static_cast<size_t>(m) * static_cast<size_t>(n_f);
                const auto [k0, k1] = mel_spans[static_cast<size_t>(m)];
                double acc = 0.0;
                for (int k = k0; k < k1; ++k) acc += static_cast<double>(fb[k]) * static_cast<double>(pow_spec[k]);
                const double lv = std::log(acc + kLogZeroGuard);
                dst[m] = static_cast<float>(lv);
                sum_m[static_cast<size_t>(m)] += lv;
            }
        }

        std::vector<double> mean_m(static_cast<size_t>(M), 0.0);
        std::vector<double> var_m(static_cast<size_t>(M), 0.0);
        const double inv_L = 1.0 / static_cast<double>(out_L);
        for (int m = 0; m < M; ++m) mean_m[static_cast<size_t>(m)] = sum_m[static_cast<size_t>(m)] * inv_L;
        for (int t = 0; t < out_L; ++t) {
            const float * row = mel_out.data() + static_cast<size_t>(t) * static_cast<size_t>(M);
            for (int m = 0; m < M; ++m) {
                const double d = static_cast<double>(row[m]) - mean_m[static_cast<size_t>(m)];
                var_m[static_cast<size_t>(m)] += d * d;
            }
        }
        const double inv_Lm1 = (out_L > 1) ? (1.0 / static_cast<double>(out_L - 1)) : 1.0;
        std::vector<float> inv_std(static_cast<size_t>(M), 1.0f);
        for (int m = 0; m < M; ++m) {
            inv_std[static_cast<size_t>(m)] =
                static_cast<float>(1.0 / (std::sqrt(var_m[static_cast<size_t>(m)] * inv_Lm1) + kNormEps));
        }
        for (int t = 0; t < out_L; ++t) {
            float * row = mel_out.data() + static_cast<size_t>(t) * static_cast<size_t>(M);
            for (int m = 0; m < M; ++m) {
                row[m] = static_cast<float>(static_cast<double>(row[m]) - mean_m[static_cast<size_t>(m)]) *
                         inv_std[static_cast<size_t>(m)];
            }
        }
    }

    static ggml_tensor * rms_norm_scale(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
        return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
    }

    static ggml_tensor * lin_bias(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        if (b) y = ggml_add(ctx, y, b);
        return y;
    }

    // Run fused Conformer encoder + bridge + precompute cross-attention F16 K/V into kv_buf.
    // Returns (H3, L3).
    std::pair<int, int> run_encoder(
        const std::vector<float> & mel,
        int                        H0,
        int                        L0,
        bool                       need_align,
        int                        max_dec_slots) {
        auto sub_len = [](int L) { return (L + 2 - 3) / 2 + 1; };
        const int H1 = sub_len(H0), L1 = sub_len(L0);
        const int H2 = sub_len(H1), L2 = sub_len(L1);
        const int H3 = sub_len(H2), L3 = sub_len(L2);
        const int enc_bucket = std::max(64, ((H3 + 31) / 32) * 32);

        ensure_kv(enc_bucket, max_dec_slots);

        const int64_t M      = static_cast<int64_t>(cfg.n_mels);
        const int64_t Csub   = static_cast<int64_t>(cfg.enc_sub_channels);
        const int64_t D      = static_cast<int64_t>(cfg.enc_d_model);
        const int64_t H      = static_cast<int64_t>(cfg.enc_n_heads);
        const int64_t Dh     = static_cast<int64_t>(cfg.enc_head_dim);
        const int64_t CK     = static_cast<int64_t>(cfg.enc_conv_kernel);
        const float   escale = 1.0f / std::sqrt(static_cast<float>(Dh));

        const size_t max_nodes = 4096 + static_cast<size_t>(cfg.enc_n_layers) * 96;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        ggml_tensor * t_mel = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, M, H0, 1, 1);
        ggml_set_input(t_mel);
        ggml_tensor * t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, H3);
        ggml_set_input(t_pos);

        ggml_tensor * t_m1 = (H1 > L1) ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H1, 1, 1) : nullptr;
        ggml_tensor * t_m2 = (H2 > L2) ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H2, 1, 1) : nullptr;
        ggml_tensor * t_m3 = (H3 > L3) ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H3, 1, 1) : nullptr;
        ggml_tensor * t_conv_mask = (H3 > L3) ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, H3) : nullptr;
        ggml_tensor * t_attn_mask = (H3 > L3) ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H3, H3) : nullptr;
        if (t_m1) ggml_set_input(t_m1);
        if (t_m2) ggml_set_input(t_m2);
        if (t_m3) ggml_set_input(t_m3);
        if (t_conv_mask) ggml_set_input(t_conv_mask);
        if (t_attn_mask) ggml_set_input(t_attn_mask);

        // 1. 8x Conv2d Subsampler (exact NeMo channel masking; pre-shaped [1,1,C,1] leaf bias unlocks Vulkan CONV_2D_ADD)
        ggml_tensor * s = ggml_conv_2d_direct(ctx, sub_conv0_w, t_mel, 2, 2, 1, 1, 1, 1);
        s = ggml_add(ctx, s, sub_conv0_b);
        if (t_m1) s = ggml_mul(ctx, s, t_m1);
        s = ggml_silu(ctx, s);

        s = ggml_conv_2d_dw_direct(ctx, sub_c1_dw_w, s, 2, 2, 1, 1, 1, 1);
        s = ggml_add(ctx, s, sub_c1_dw_b);
        if (t_m2) s = ggml_mul(ctx, s, t_m2);
        {
            ggml_tensor * cwh = ggml_cont(ctx, ggml_permute(ctx, s, 1, 2, 0, 3));
            cwh = lin_bias(ctx, cwh, sub_c1_pw_w, sub_c1_pw_b);
            s   = ggml_cont(ctx, ggml_permute(ctx, cwh, 2, 0, 1, 3));
            if (t_m2) s = ggml_mul(ctx, s, t_m2);
            s = ggml_silu(ctx, s);
        }

        s = ggml_conv_2d_dw_direct(ctx, sub_c2_dw_w, s, 2, 2, 1, 1, 1, 1);
        s = ggml_add(ctx, s, sub_c2_dw_b);
        if (t_m3) s = ggml_mul(ctx, s, t_m3);
        {
            ggml_tensor * cwh = ggml_cont(ctx, ggml_permute(ctx, s, 1, 2, 0, 3));
            cwh = lin_bias(ctx, cwh, sub_c2_pw_w, sub_c2_pw_b);
            s   = ggml_cont(ctx, ggml_permute(ctx, cwh, 2, 0, 1, 3));
            if (t_m3) s = ggml_mul(ctx, s, t_m3);
            s = ggml_silu(ctx, s);
        }

        ggml_tensor * x = ggml_cont(ctx, ggml_permute(ctx, s, 0, 2, 1, 3));
        x = ggml_reshape_2d(ctx, x, (M / cfg.enc_sub_factor) * Csub, H3);
        x = lin_bias(ctx, x, sub_out_w, sub_out_b);

        ggml_tensor * tap_ctc_t = nullptr;
        ggml_tensor * tap_wb_t  = nullptr;

        // 2. Macaron Conformer blocks (fused QKV + fused Gate/Up SwiGLU + zero-copy CWHN ConvModule!)
        for (uint32_t l = 0; l < cfg.enc_n_layers; ++l) {
            const auto & lw = enc_layers[l];

            // 2a. FFN1 (fused gate+up GEMM + zero-CONT ggml_swiglu!)
            {
                ggml_tensor * h  = rms_norm_scale(ctx, x, lw.ff1_norm_w, cfg.enc_rms_eps);
                ggml_tensor * gu = lin_bias(ctx, h, lw.ff1_gu_w, lw.ff1_gu_b); // [2*FFN, H3]
                ggml_tensor * d  = lin_bias(ctx, ggml_swiglu(ctx, gu), lw.ff1_down_w, lw.ff1_down_b);
                x = ggml_add(ctx, x, ggml_scale(ctx, d, 0.5f));
            }

            // 2b. Bidirectional Self-Attention (fused QKV GEMM + per-head QK RMSNorm + NeoX RoPE + FlashAttn!)
            {
                ggml_tensor * h   = rms_norm_scale(ctx, x, lw.att_norm_w, cfg.enc_rms_eps);
                ggml_tensor * qkv = ggml_mul_mat(ctx, lw.att_qkv_w, h); // [3*D, H3]
                const size_t d_b  = static_cast<size_t>(D) * sizeof(float);
                const size_t hd_b = static_cast<size_t>(Dh) * sizeof(float);
                ggml_tensor * q   = ggml_cont(ctx, ggml_view_3d(ctx, qkv, Dh, H, H3, hd_b, qkv->nb[1], 0));
                ggml_tensor * k   = ggml_cont(ctx, ggml_view_3d(ctx, qkv, Dh, H, H3, hd_b, qkv->nb[1], d_b));
                ggml_tensor * v   = ggml_view_3d(ctx, qkv, Dh, H, H3, hd_b, qkv->nb[1], 2 * d_b);

                q = rms_norm_scale(ctx, q, lw.att_q_norm_w, cfg.enc_rms_eps);
                k = rms_norm_scale(ctx, k, lw.att_k_norm_w, cfg.enc_rms_eps);

                q = ggml_rope_ext(ctx, q, t_pos, nullptr, static_cast<int>(Dh), GGML_ROPE_TYPE_NEOX, 0,
                                  cfg.enc_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                k = ggml_rope_ext(ctx, k, t_pos, nullptr, static_cast<int>(Dh), GGML_ROPE_TYPE_NEOX, 0,
                                  cfg.enc_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

                ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
                ggml_tensor * kp = ggml_cpy(ctx, ggml_permute(ctx, k, 0, 2, 1, 3),
                                            ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Dh, H3, H));
                ggml_tensor * vp = ggml_cpy(ctx, ggml_permute(ctx, v, 0, 2, 1, 3),
                                            ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Dh, H3, H));

                ggml_tensor * ao = ggml_flash_attn_ext(ctx, qp, kp, vp, t_attn_mask, escale, 0.0f, 0.0f);
                ao = ggml_reshape_2d(ctx, ao, D, H3);
                x  = ggml_add(ctx, x, lin_bias(ctx, ao, lw.att_o_w, lw.att_o_b));
            }

            // 2c. Conformer ConvModule (zero-copy CWHN BN-folded depthwise conv)
            {
                ggml_tensor * h   = rms_norm_scale(ctx, x, lw.conv_norm_w, cfg.enc_rms_eps);
                ggml_tensor * pw1 = lin_bias(ctx, h, lw.conv_pw1_w, lw.conv_pw1_b);
                ggml_tensor * a   = ggml_cont(ctx, ggml_view_2d(ctx, pw1, D, H3, pw1->nb[1], 0));
                ggml_tensor * b   = ggml_cont(ctx, ggml_view_2d(ctx, pw1, D, H3, pw1->nb[1], static_cast<size_t>(D) * sizeof(float)));
                ggml_tensor * g   = ggml_mul(ctx, a, ggml_sigmoid(ctx, b));
                if (t_conv_mask) g = ggml_mul(ctx, g, t_conv_mask);

                ggml_tensor * g_cwhn = ggml_permute(ctx, ggml_reshape_4d(ctx, g, D, H3, 1, 1), 2, 0, 1, 3);
                ggml_tensor * dw_k   = ggml_permute(ctx, ggml_reshape_4d(ctx, lw.conv_dw_w, D, 1, CK, 1), 3, 2, 0, 1);
                ggml_tensor * dw     = ggml_conv_2d_dw_direct(ctx, dw_k, g_cwhn, 1, 1, static_cast<int>(CK / 2), 0, 1, 1);
                dw = ggml_reshape_2d(ctx, ggml_permute(ctx, dw, 1, 2, 0, 3), D, H3);
                dw = ggml_silu(ctx, ggml_add(ctx, dw, lw.conv_dw_b));
                x  = ggml_add(ctx, x, lin_bias(ctx, dw, lw.conv_pw2_w, lw.conv_pw2_b));
            }

            // 2d. FFN2 (fused gate+up GEMM + zero-CONT ggml_swiglu!)
            {
                ggml_tensor * h  = rms_norm_scale(ctx, x, lw.ff2_norm_w, cfg.enc_rms_eps);
                ggml_tensor * gu = lin_bias(ctx, h, lw.ff2_gu_w, lw.ff2_gu_b);
                ggml_tensor * d  = lin_bias(ctx, ggml_swiglu(ctx, gu), lw.ff2_down_w, lw.ff2_down_b);
                x = ggml_add(ctx, x, ggml_scale(ctx, d, 0.5f));
            }

            if (need_align && cfg.has_align) {
                if (l == cfg.align_ctc_layer) {
                    tap_ctc_t = ggml_cont(ctx, ggml_view_2d(ctx, x, D, L3, x->nb[1], 0));
                    ggml_set_output(tap_ctc_t);
                }
                if (l == cfg.align_wb_layer) {
                    tap_wb_t = ggml_cont(ctx, ggml_view_2d(ctx, x, D, L3, x->nb[1], 0));
                    ggml_set_output(tap_wb_t);
                }
            }
        }

        // 3. Final RMSNorm + Bridge + Fused Cross-Attention F16 KV Precompute
        ggml_tensor * enc_out  = rms_norm_scale(ctx, x, enc_out_norm_w, cfg.enc_rms_eps);
        ggml_tensor * enc_proj = ggml_mul_mat(ctx, enc_proj_w, enc_out);

        const int64_t DD  = static_cast<int64_t>(cfg.dec_d_model);
        const int64_t DH  = static_cast<int64_t>(cfg.dec_n_heads);
        const int64_t DDh = static_cast<int64_t>(cfg.dec_head_dim);
        const size_t  dd_b  = static_cast<size_t>(DD) * sizeof(float);
        const size_t  ddh_b = static_cast<size_t>(DDh) * sizeof(float);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        for (uint32_t l = 0; l < cfg.dec_n_layers; ++l) {
            const auto & dl = dec_layers[l];
            ggml_tensor * ckv = ggml_mul_mat(ctx, dl.ca_kv_w, enc_proj); // [2*DD, H3]
            ggml_tensor * kc  = ggml_cont(ctx, ggml_view_3d(ctx, ckv, DDh, DH, H3, ddh_b, ckv->nb[1], 0));
            kc = rms_norm_scale(ctx, kc, dl.ca_k_norm_w, cfg.dec_rms_eps);
            ggml_tensor * vc  = ggml_view_3d(ctx, ckv, DDh, DH, H3, ddh_b, ckv->nb[1], dd_b);

            ggml_tensor * kc_dst = ggml_view_3d(ctx, k_cross[l], DDh, H3, DH, k_cross[l]->nb[1], k_cross[l]->nb[2], 0);
            ggml_tensor * vc_dst = ggml_view_3d(ctx, v_cross[l], DDh, H3, DH, v_cross[l]->nb[1], v_cross[l]->nb[2], 0);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, kc, 0, 2, 1, 3), kc_dst));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, vc, 0, 2, 1, 3), vc_dst));
        }
        if (tap_ctc_t) ggml_build_forward_expand(gf, tap_ctc_t);
        if (tap_wb_t)  ggml_build_forward_expand(gf, tap_wb_t);

        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("CohereAsrModel: encoder gallocr_alloc_graph failed");
        }

        ggml_backend_tensor_set(t_mel, mel.data(), 0, mel.size() * sizeof(float));
        std::vector<int32_t> pos_v(static_cast<size_t>(H3));
        for (int i = 0; i < H3; ++i) pos_v[static_cast<size_t>(i)] = i;
        ggml_backend_tensor_set(t_pos, pos_v.data(), 0, pos_v.size() * sizeof(int32_t));

        auto upload_1d_mask = [&](ggml_tensor * t, int Hc, int Lc) {
            if (!t) return;
            std::vector<float> mv(static_cast<size_t>(Hc), 0.0f);
            for (int i = 0; i < Lc; ++i) mv[static_cast<size_t>(i)] = 1.0f;
            ggml_backend_tensor_set(t, mv.data(), 0, mv.size() * sizeof(float));
        };
        upload_1d_mask(t_m1, H1, L1);
        upload_1d_mask(t_m2, H2, L2);
        upload_1d_mask(t_m3, H3, L3);
        upload_1d_mask(t_conv_mask, H3, L3);
        if (t_attn_mask) {
            std::vector<ggml_fp16_t> am(static_cast<size_t>(H3) * static_cast<size_t>(H3));
            const ggml_fp16_t z0   = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
            for (int q_i = 0; q_i < H3; ++q_i) {
                for (int k_i = 0; k_i < H3; ++k_i) {
                    am[static_cast<size_t>(q_i) * static_cast<size_t>(H3) + static_cast<size_t>(k_i)] =
                        (k_i < L3) ? z0 : ninf;
                }
            }
            ggml_backend_tensor_set(t_attn_mask, am.data(), 0, am.size() * sizeof(ggml_fp16_t));
        }

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("CohereAsrModel: encoder graph_compute failed");
        }

        if (tap_ctc_t) {
            tap_ctc_h.resize(static_cast<size_t>(D) * static_cast<size_t>(L3));
            ggml_backend_tensor_get(tap_ctc_t, tap_ctc_h.data(), 0, tap_ctc_h.size() * sizeof(float));
        }
        if (tap_wb_t) {
            tap_wb_h.resize(static_cast<size_t>(D) * static_cast<size_t>(L3));
            ggml_backend_tensor_get(tap_wb_t, tap_wb_h.data(), 0, tap_wb_h.size() * sizeof(float));
        }
        ggml_free(ctx);
        return {H3, L3};
    }

    struct BatchEncOut {
        int                             H3         = 0;
        int                             enc_bucket = 0;
        std::vector<int>                L3;
        std::vector<std::vector<float>> tap_ctc;
        std::vector<std::vector<float>> tap_wb;
    };

    // Run padded batched Conformer encoder + bridge + cross-attention F16 K/V precompute for N clips (N >= 2).
    // Clip i cross-attention K/V is written to contiguous slice [i * H3 .. i * H3 + L3[i] - 1] in k_cross/v_cross.
    // Exact per-clip masks prevent any cross-clip leakage, matching single-clip run_encoder() identically.
    BatchEncOut run_encoder_batch(
        const std::vector<std::vector<float>> & mels,
        const std::vector<int> &                H0s,
        const std::vector<int> &                L0s,
        bool                                    need_align,
        int                                     max_dec_slots) {
        const int N = static_cast<int>(mels.size());
        auto sub_len = [](int L) { return (L + 2 - 3) / 2 + 1; };

        int H0_max = 0;
        for (int i = 0; i < N; ++i) H0_max = std::max(H0_max, H0s[static_cast<size_t>(i)]);
        const int H1 = sub_len(H0_max);
        const int H2 = sub_len(H1);
        const int H3 = sub_len(H2);

        std::vector<int> L1(static_cast<size_t>(N)), L2(static_cast<size_t>(N)), L3(static_cast<size_t>(N));
        bool any_m1 = false, any_m2 = false, any_m3 = false;
        for (int i = 0; i < N; ++i) {
            L1[static_cast<size_t>(i)] = sub_len(L0s[static_cast<size_t>(i)]);
            L2[static_cast<size_t>(i)] = sub_len(L1[static_cast<size_t>(i)]);
            L3[static_cast<size_t>(i)] = sub_len(L2[static_cast<size_t>(i)]);
            if (L1[static_cast<size_t>(i)] < H1) any_m1 = true;
            if (L2[static_cast<size_t>(i)] < H2) any_m2 = true;
            if (L3[static_cast<size_t>(i)] < H3) any_m3 = true;
        }

        const int H3_tot     = H3 * N;
        const int enc_bucket = std::max(64, ((H3_tot + 31) / 32) * 32);
        ensure_kv(enc_bucket, max_dec_slots);
        last_enc_L3     = 0;
        last_enc_bucket = 0;

        const int64_t M      = static_cast<int64_t>(cfg.n_mels);
        const int64_t Csub   = static_cast<int64_t>(cfg.enc_sub_channels);
        const int64_t D      = static_cast<int64_t>(cfg.enc_d_model);
        const int64_t H      = static_cast<int64_t>(cfg.enc_n_heads);
        const int64_t Dh     = static_cast<int64_t>(cfg.enc_head_dim);
        const int64_t CK     = static_cast<int64_t>(cfg.enc_conv_kernel);
        const float   escale = 1.0f / std::sqrt(static_cast<float>(Dh));
        const int     H3_qpad = std::max(64, ((H3 + 15) / 16) * 16);

        const size_t max_nodes = 4096 + static_cast<size_t>(cfg.enc_n_layers) * 96;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        ggml_tensor * t_mel = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, M, H0_max, 1, N);
        ggml_set_input(t_mel);
        ggml_tensor * t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, H3_tot);
        ggml_set_input(t_pos);

        ggml_tensor * t_m1        = any_m1 ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H1, 1, N) : nullptr;
        ggml_tensor * t_m2        = any_m2 ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H2, 1, N) : nullptr;
        ggml_tensor * t_m3        = any_m3 ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H3, 1, N) : nullptr;
        ggml_tensor * t_conv_mask = any_m3 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, H3_tot) : nullptr;
        ggml_tensor * t_attn_mask = any_m3 ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, H3, H3_qpad, 1, N) : nullptr;
        if (t_m1) ggml_set_input(t_m1);
        if (t_m2) ggml_set_input(t_m2);
        if (t_m3) ggml_set_input(t_m3);
        if (t_conv_mask) ggml_set_input(t_conv_mask);
        if (t_attn_mask) ggml_set_input(t_attn_mask);

        // 1. Batched 8x Conv2d Subsampler (per-clip exact NeMo channel masking; pre-shaped [1,1,C,1] leaf bias unlocks Vulkan CONV_2D_ADD)
        ggml_tensor * s = ggml_conv_2d_direct(ctx, sub_conv0_w, t_mel, 2, 2, 1, 1, 1, 1);
        s = ggml_add(ctx, s, sub_conv0_b);
        if (t_m1) s = ggml_mul(ctx, s, t_m1);
        s = ggml_silu(ctx, s);

        s = ggml_conv_2d_dw_direct(ctx, sub_c1_dw_w, s, 2, 2, 1, 1, 1, 1);
        s = ggml_add(ctx, s, sub_c1_dw_b);
        if (t_m2) s = ggml_mul(ctx, s, t_m2);
        {
            ggml_tensor * cwh = ggml_cont(ctx, ggml_permute(ctx, s, 1, 2, 0, 3));
            cwh = lin_bias(ctx, cwh, sub_c1_pw_w, sub_c1_pw_b);
            s   = ggml_cont(ctx, ggml_permute(ctx, cwh, 2, 0, 1, 3));
            if (t_m2) s = ggml_mul(ctx, s, t_m2);
            s = ggml_silu(ctx, s);
        }

        s = ggml_conv_2d_dw_direct(ctx, sub_c2_dw_w, s, 2, 2, 1, 1, 1, 1);
        s = ggml_add(ctx, s, sub_c2_dw_b);
        if (t_m3) s = ggml_mul(ctx, s, t_m3);
        {
            ggml_tensor * cwh = ggml_cont(ctx, ggml_permute(ctx, s, 1, 2, 0, 3));
            cwh = lin_bias(ctx, cwh, sub_c2_pw_w, sub_c2_pw_b);
            s   = ggml_cont(ctx, ggml_permute(ctx, cwh, 2, 0, 1, 3));
            if (t_m3) s = ggml_mul(ctx, s, t_m3);
            s = ggml_silu(ctx, s);
        }

        ggml_tensor * x = ggml_cont(ctx, ggml_permute(ctx, s, 0, 2, 1, 3));
        x = ggml_reshape_2d(ctx, x, (M / cfg.enc_sub_factor) * Csub, H3_tot);
        x = lin_bias(ctx, x, sub_out_w, sub_out_b);

        ggml_tensor * tap_ctc_t = nullptr;
        ggml_tensor * tap_wb_t  = nullptr;

        // 2. Batched Macaron Conformer blocks (all GEMMs batched across H3 * N, 4D FA & CWHN DW conv isolated per clip)
        for (uint32_t l = 0; l < cfg.enc_n_layers; ++l) {
            const auto & lw = enc_layers[l];

            // 2a. FFN1
            {
                ggml_tensor * h  = rms_norm_scale(ctx, x, lw.ff1_norm_w, cfg.enc_rms_eps);
                ggml_tensor * gu = lin_bias(ctx, h, lw.ff1_gu_w, lw.ff1_gu_b);
                ggml_tensor * d  = lin_bias(ctx, ggml_swiglu(ctx, gu), lw.ff1_down_w, lw.ff1_down_b);
                x = ggml_add(ctx, x, ggml_scale(ctx, d, 0.5f));
            }

            // 2b. 4D Batched Bidirectional Self-Attention
            {
                ggml_tensor * h   = rms_norm_scale(ctx, x, lw.att_norm_w, cfg.enc_rms_eps);
                ggml_tensor * qkv = ggml_mul_mat(ctx, lw.att_qkv_w, h); // [3*D, H3*N]
                const size_t d_b  = static_cast<size_t>(D) * sizeof(float);
                const size_t hd_b = static_cast<size_t>(Dh) * sizeof(float);
                ggml_tensor * q   = ggml_cont(ctx, ggml_view_3d(ctx, qkv, Dh, H, H3_tot, hd_b, qkv->nb[1], 0));
                ggml_tensor * k   = ggml_cont(ctx, ggml_view_3d(ctx, qkv, Dh, H, H3_tot, hd_b, qkv->nb[1], d_b));
                ggml_tensor * v   = ggml_cont(ctx, ggml_view_3d(ctx, qkv, Dh, H, H3_tot, hd_b, qkv->nb[1], 2 * d_b));

                q = rms_norm_scale(ctx, q, lw.att_q_norm_w, cfg.enc_rms_eps);
                k = rms_norm_scale(ctx, k, lw.att_k_norm_w, cfg.enc_rms_eps);

                q = ggml_rope_ext(ctx, q, t_pos, nullptr, static_cast<int>(Dh), GGML_ROPE_TYPE_NEOX, 0,
                                  cfg.enc_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                k = ggml_rope_ext(ctx, k, t_pos, nullptr, static_cast<int>(Dh), GGML_ROPE_TYPE_NEOX, 0,
                                  cfg.enc_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

                ggml_tensor * q4 = ggml_reshape_4d(ctx, q, Dh, H, H3, N);
                ggml_tensor * k4 = ggml_reshape_4d(ctx, k, Dh, H, H3, N);
                ggml_tensor * v4 = ggml_reshape_4d(ctx, v, Dh, H, H3, N);

                ggml_tensor * qp = ggml_permute(ctx, q4, 0, 2, 1, 3); // [Dh, H3, H, N]
                ggml_tensor * kp = ggml_cpy(ctx, ggml_permute(ctx, k4, 0, 2, 1, 3),
                                            ggml_new_tensor_4d(ctx, GGML_TYPE_F16, Dh, H3, H, N));
                ggml_tensor * vp = ggml_cpy(ctx, ggml_permute(ctx, v4, 0, 2, 1, 3),
                                            ggml_new_tensor_4d(ctx, GGML_TYPE_F16, Dh, H3, H, N));

                ggml_tensor * ao = ggml_flash_attn_ext(ctx, qp, kp, vp, t_attn_mask, escale, 0.0f, 0.0f);
                ao = ggml_reshape_2d(ctx, ao, D, H3_tot);
                x  = ggml_add(ctx, x, lin_bias(ctx, ao, lw.att_o_w, lw.att_o_b));
            }

            // 2c. Batched Conformer ConvModule (zero-copy CWHN BN-folded depthwise conv isolated per clip)
            {
                ggml_tensor * h   = rms_norm_scale(ctx, x, lw.conv_norm_w, cfg.enc_rms_eps);
                ggml_tensor * pw1 = lin_bias(ctx, h, lw.conv_pw1_w, lw.conv_pw1_b);
                ggml_tensor * a   = ggml_cont(ctx, ggml_view_2d(ctx, pw1, D, H3_tot, pw1->nb[1], 0));
                ggml_tensor * b   = ggml_cont(ctx, ggml_view_2d(ctx, pw1, D, H3_tot, pw1->nb[1], static_cast<size_t>(D) * sizeof(float)));
                ggml_tensor * g   = ggml_mul(ctx, a, ggml_sigmoid(ctx, b));
                if (t_conv_mask) g = ggml_mul(ctx, g, t_conv_mask);

                ggml_tensor * g_cwhn = ggml_permute(ctx, ggml_reshape_4d(ctx, g, D, H3, 1, N), 2, 0, 1, 3);
                ggml_tensor * dw_k   = ggml_permute(ctx, ggml_reshape_4d(ctx, lw.conv_dw_w, D, 1, CK, 1), 3, 2, 0, 1);
                ggml_tensor * dw     = ggml_conv_2d_dw_direct(ctx, dw_k, g_cwhn, 1, 1, static_cast<int>(CK / 2), 0, 1, 1);
                dw = ggml_reshape_2d(ctx, ggml_permute(ctx, dw, 1, 2, 0, 3), D, H3_tot);
                dw = ggml_silu(ctx, ggml_add(ctx, dw, lw.conv_dw_b));
                x  = ggml_add(ctx, x, lin_bias(ctx, dw, lw.conv_pw2_w, lw.conv_pw2_b));
            }

            // 2d. FFN2
            {
                ggml_tensor * h  = rms_norm_scale(ctx, x, lw.ff2_norm_w, cfg.enc_rms_eps);
                ggml_tensor * gu = lin_bias(ctx, h, lw.ff2_gu_w, lw.ff2_gu_b);
                ggml_tensor * d  = lin_bias(ctx, ggml_swiglu(ctx, gu), lw.ff2_down_w, lw.ff2_down_b);
                x = ggml_add(ctx, x, ggml_scale(ctx, d, 0.5f));
            }

            if (need_align && cfg.has_align) {
                if (l == cfg.align_ctc_layer) {
                    tap_ctc_t = ggml_cont(ctx, x);
                    ggml_set_output(tap_ctc_t);
                }
                if (l == cfg.align_wb_layer) {
                    tap_wb_t = ggml_cont(ctx, x);
                    ggml_set_output(tap_wb_t);
                }
            }
        }

        // 3. Final RMSNorm + Bridge + Batched Cross-Attention F16 KV Precompute
        ggml_tensor * enc_out  = rms_norm_scale(ctx, x, enc_out_norm_w, cfg.enc_rms_eps);
        ggml_tensor * enc_proj = ggml_mul_mat(ctx, enc_proj_w, enc_out);

        const int64_t DD    = static_cast<int64_t>(cfg.dec_d_model);
        const int64_t DH    = static_cast<int64_t>(cfg.dec_n_heads);
        const int64_t DDh   = static_cast<int64_t>(cfg.dec_head_dim);
        const size_t  dd_b  = static_cast<size_t>(DD) * sizeof(float);
        const size_t  ddh_b = static_cast<size_t>(DDh) * sizeof(float);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        for (uint32_t l = 0; l < cfg.dec_n_layers; ++l) {
            const auto & dl = dec_layers[l];
            ggml_tensor * ckv = ggml_mul_mat(ctx, dl.ca_kv_w, enc_proj); // [2*DD, H3*N]
            ggml_tensor * kc  = ggml_cont(ctx, ggml_view_3d(ctx, ckv, DDh, DH, H3_tot, ddh_b, ckv->nb[1], 0));
            kc = rms_norm_scale(ctx, kc, dl.ca_k_norm_w, cfg.dec_rms_eps);
            ggml_tensor * vc  = ggml_view_3d(ctx, ckv, DDh, DH, H3_tot, ddh_b, ckv->nb[1], dd_b);

            ggml_tensor * kc_dst = ggml_view_3d(ctx, k_cross[l], DDh, H3_tot, DH, k_cross[l]->nb[1], k_cross[l]->nb[2], 0);
            ggml_tensor * vc_dst = ggml_view_3d(ctx, v_cross[l], DDh, H3_tot, DH, v_cross[l]->nb[1], v_cross[l]->nb[2], 0);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, kc, 0, 2, 1, 3), kc_dst));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, vc, 0, 2, 1, 3), vc_dst));
        }
        if (tap_ctc_t) ggml_build_forward_expand(gf, tap_ctc_t);
        if (tap_wb_t)  ggml_build_forward_expand(gf, tap_wb_t);

        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("CohereAsrModel: batched encoder gallocr_alloc_graph failed");
        }

        // Upload padded batch mels
        const size_t mel_clip_stride = static_cast<size_t>(M) * static_cast<size_t>(H0_max);
        std::vector<float> mel_batch(mel_clip_stride * static_cast<size_t>(N), 0.0f);
        for (int i = 0; i < N; ++i) {
            const auto & mi = mels[static_cast<size_t>(i)];
            const size_t copy_n = std::min(mi.size(), mel_clip_stride);
            std::memcpy(mel_batch.data() + static_cast<size_t>(i) * mel_clip_stride, mi.data(), copy_n * sizeof(float));
        }
        ggml_backend_tensor_set(t_mel, mel_batch.data(), 0, mel_batch.size() * sizeof(float));

        // Upload per-clip RoPE positions [0..H3-1] repeated N times
        std::vector<int32_t> pos_v(static_cast<size_t>(H3_tot));
        for (int i = 0; i < N; ++i) {
            for (int t = 0; t < H3; ++t) pos_v[static_cast<size_t>(i * H3 + t)] = t;
        }
        ggml_backend_tensor_set(t_pos, pos_v.data(), 0, pos_v.size() * sizeof(int32_t));

        auto upload_batch_1d_mask = [&](ggml_tensor * t, int Hc, const std::vector<int> & Lc) {
            if (!t) return;
            std::vector<float> mv(static_cast<size_t>(Hc) * static_cast<size_t>(N), 0.0f);
            for (int i = 0; i < N; ++i) {
                float * dst = mv.data() + static_cast<size_t>(i) * static_cast<size_t>(Hc);
                const int lim = std::min(Hc, Lc[static_cast<size_t>(i)]);
                for (int t = 0; t < lim; ++t) dst[t] = 1.0f;
            }
            ggml_backend_tensor_set(t, mv.data(), 0, mv.size() * sizeof(float));
        };
        upload_batch_1d_mask(t_m1, H1, L1);
        upload_batch_1d_mask(t_m2, H2, L2);
        upload_batch_1d_mask(t_m3, H3, L3);
        upload_batch_1d_mask(t_conv_mask, H3, L3);

        if (t_attn_mask) {
            const ggml_fp16_t z0   = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
            std::vector<ggml_fp16_t> am(
                static_cast<size_t>(H3) * static_cast<size_t>(H3_qpad) * static_cast<size_t>(N), z0);
            for (int i = 0; i < N; ++i) {
                const int li = L3[static_cast<size_t>(i)];
                const size_t clip_off = static_cast<size_t>(i) * static_cast<size_t>(H3_qpad) * static_cast<size_t>(H3);
                for (int q_i = 0; q_i < H3; ++q_i) {
                    ggml_fp16_t * row = am.data() + clip_off + static_cast<size_t>(q_i) * static_cast<size_t>(H3);
                    for (int k_i = li; k_i < H3; ++k_i) row[k_i] = ninf;
                }
            }
            ggml_backend_tensor_set(t_attn_mask, am.data(), 0, am.size() * sizeof(ggml_fp16_t));
        }

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("CohereAsrModel: batched encoder graph_compute failed");
        }

        BatchEncOut out;
        out.H3         = H3;
        out.enc_bucket = enc_bucket;
        out.L3         = std::move(L3);
        if (tap_ctc_t) {
            std::vector<float> all_ctc(static_cast<size_t>(D) * static_cast<size_t>(H3_tot));
            ggml_backend_tensor_get(tap_ctc_t, all_ctc.data(), 0, all_ctc.size() * sizeof(float));
            out.tap_ctc.resize(static_cast<size_t>(N));
            for (int i = 0; i < N; ++i) {
                const size_t n_el = static_cast<size_t>(D) * static_cast<size_t>(out.L3[static_cast<size_t>(i)]);
                const float * src = all_ctc.data() + static_cast<size_t>(i) * static_cast<size_t>(H3) * static_cast<size_t>(D);
                out.tap_ctc[static_cast<size_t>(i)].assign(src, src + n_el);
            }
        }
        if (tap_wb_t) {
            std::vector<float> all_wb(static_cast<size_t>(D) * static_cast<size_t>(H3_tot));
            ggml_backend_tensor_get(tap_wb_t, all_wb.data(), 0, all_wb.size() * sizeof(float));
            out.tap_wb.resize(static_cast<size_t>(N));
            for (int i = 0; i < N; ++i) {
                const size_t n_el = static_cast<size_t>(D) * static_cast<size_t>(out.L3[static_cast<size_t>(i)]);
                const float * src = all_wb.data() + static_cast<size_t>(i) * static_cast<size_t>(H3) * static_cast<size_t>(D);
                out.tap_wb[static_cast<size_t>(i)].assign(src, src + n_el);
            }
        }
        ggml_free(ctx);
        return out;
    }

    // Build / reuse a STATIC-SHAPE cached decoder graph!
    // Uses ggml_set_rows for dynamic KV slot writing + bucketed enc_cap (multiple of 32) + bucketed kv_win
    // so ZERO ggml_init / ZERO gallocr / ZERO Vulkan descriptor reallocation happens across tokens or clips!
    void ensure_dec_graph(
        CachedDecGraph &                         cg,
        int                                      B,
        int                                      enc_cap,
        int                                      kv_win,
        bool                                     want_logits,
        bool                                     last_only,
        int                                      stride_out  = 0,
        const std::vector<std::pair<int, int>> & align_heads = {}) {
        if (cg.gf && cg.B == B && cg.enc_cap == enc_cap && cg.kv_win == kv_win &&
            cg.want_logits == want_logits && cg.last_only == last_only &&
            cg.stride_out == stride_out && cg.align_heads == align_heads) {
            return;
        }
        cg.reset();
        if (!cg.allocr) {
            cg.allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        }

        const int64_t DD    = static_cast<int64_t>(cfg.dec_d_model);
        const int64_t DH    = static_cast<int64_t>(cfg.dec_n_heads);
        const int64_t DKV   = static_cast<int64_t>(cfg.dec_n_kv_heads);
        const int64_t DDh   = static_cast<int64_t>(cfg.dec_head_dim);
        const float   scale = 1.0f / std::sqrt(static_cast<float>(DDh));
        const int     q_pad = std::max(64, ((B + 15) / 16) * 16); // Vulkan FA mask alignment

        const size_t max_nodes = 1024 + static_cast<size_t>(cfg.dec_n_layers) * 80;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        cg.buf.resize(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, cg.buf.data(), true});

        // Allocate the 5 tiny input tensors in a dedicated persistent io_buf so ggml_gallocr
        // can NEVER alias t_cmask / t_smask padded rows with downstream scratch (e.g. logits)!
        cg.io_ctx = ggml_init({ggml_tensor_overhead() * 8, nullptr, true});
        ggml_tensor * t_tok   = ggml_new_tensor_1d(cg.io_ctx, GGML_TYPE_I32, B);
        ggml_tensor * t_pos   = ggml_new_tensor_1d(cg.io_ctx, GGML_TYPE_I32, B);
        ggml_tensor * t_slot  = ggml_new_tensor_1d(cg.io_ctx, GGML_TYPE_I64, B);
        ggml_tensor * t_smask = ggml_new_tensor_4d(cg.io_ctx, GGML_TYPE_F16, kv_win, q_pad, 1, 1);
        ggml_tensor * t_cmask = ggml_new_tensor_4d(cg.io_ctx, GGML_TYPE_F16, enc_cap, q_pad, 1, 1);
        cg.io_buf = ggml_backend_alloc_ctx_tensors(cg.io_ctx, backend);
        if (!cg.io_buf) {
            ggml_free(ctx);
            cg.reset();
            throw std::runtime_error("CohereAsrModel: failed to allocate decoder io_buf");
        }
        ggml_backend_buffer_clear(cg.io_buf, 0);

        ggml_tensor * x = ggml_get_rows(ctx, dec_emb_w, t_tok);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);

        const size_t ddh_b  = static_cast<size_t>(DDh) * sizeof(float);
        const size_t q_off  = 0;
        const size_t k_off  = static_cast<size_t>(DH * DDh) * sizeof(float);
        const size_t v_off  = k_off + static_cast<size_t>(DKV * DDh) * sizeof(float);

        ggml_tensor * t_align_sum = nullptr;
        int           n_align_h   = 0;

        for (uint32_t l = 0; l < cfg.dec_n_layers; ++l) {
            const auto & dl = dec_layers[l];

            // 1. Causal GQA Self-Attention (fused QKV + QK RMSNorm + NeoX RoPE + static ggml_set_rows!)
            {
                ggml_tensor * h   = rms_norm_scale(ctx, x, dl.sa_norm_w, cfg.dec_rms_eps);
                ggml_tensor * qkv = ggml_mul_mat(ctx, dl.sa_qkv_w, h); // [DD + 2*DKV*DDh, B]
                ggml_tensor * q   = (B == 1)
                                        ? ggml_view_3d(ctx, qkv, DDh, DH, 1, ddh_b, qkv->nb[1], q_off)
                                        : ggml_cont(ctx, ggml_view_3d(ctx, qkv, DDh, DH, B, ddh_b, qkv->nb[1], q_off));
                ggml_tensor * k   = (B == 1)
                                        ? ggml_view_3d(ctx, qkv, DDh, DKV, 1, ddh_b, qkv->nb[1], k_off)
                                        : ggml_cont(ctx, ggml_view_3d(ctx, qkv, DDh, DKV, B, ddh_b, qkv->nb[1], k_off));
                ggml_tensor * v   = (B == 1)
                                        ? ggml_view_3d(ctx, qkv, DDh, DKV, 1, ddh_b, qkv->nb[1], v_off)
                                        : ggml_cont(ctx, ggml_view_3d(ctx, qkv, DDh, DKV, B, ddh_b, qkv->nb[1], v_off));

                q = rms_norm_scale(ctx, q, dl.sa_q_norm_w, cfg.dec_rms_eps);
                k = rms_norm_scale(ctx, k, dl.sa_k_norm_w, cfg.dec_rms_eps);

                q = ggml_rope_ext(ctx, q, t_pos, nullptr, static_cast<int>(DDh), GGML_ROPE_TYPE_NEOX, 0,
                                  cfg.dec_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                k = ggml_rope_ext(ctx, k, t_pos, nullptr, static_cast<int>(DDh), GGML_ROPE_TYPE_NEOX, 0,
                                  cfg.dec_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

                ggml_tensor * k_rows = (B == 1) ? ggml_reshape_3d(ctx, k, DDh, 1, DKV)
                                                : ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
                ggml_tensor * v_rows = (B == 1) ? ggml_reshape_3d(ctx, v, DDh, 1, DKV)
                                                : ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
                ggml_tensor * k_upd  = ggml_set_rows(ctx, k_self[l], k_rows, t_slot);
                ggml_tensor * v_upd  = ggml_set_rows(ctx, v_self[l], v_rows, t_slot);
                ggml_build_forward_expand(gf, k_upd);
                ggml_build_forward_expand(gf, v_upd);

                ggml_tensor * qp = (B == 1) ? ggml_reshape_3d(ctx, q, DDh, 1, DH)
                                            : ggml_permute(ctx, q, 0, 2, 1, 3);
                ggml_tensor * sa = ggml_flash_attn_ext(ctx, qp, k_upd, v_upd, t_smask, scale, 0.0f, 0.0f);
                sa = ggml_reshape_2d(ctx, sa, DD, B);
                x  = ggml_add(ctx, x, ggml_mul_mat(ctx, dl.sa_o_w, sa));
            }

            // 2. Cross-Attention over precomputed F16 encoder K/V
            {
                ggml_tensor * h   = rms_norm_scale(ctx, x, dl.ca_norm_w, cfg.dec_rms_eps);
                ggml_tensor * cq  = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, dl.ca_q_w, h), DDh, DH, B);
                cq = rms_norm_scale(ctx, cq, dl.ca_q_norm_w, cfg.dec_rms_eps);
                ggml_tensor * cqp = (B == 1) ? ggml_reshape_3d(ctx, cq, DDh, 1, DH)
                                             : ggml_permute(ctx, cq, 0, 2, 1, 3);

                ggml_tensor * kc = ggml_view_3d(ctx, k_cross[l], DDh, enc_cap, DH, k_cross[l]->nb[1], k_cross[l]->nb[2], 0);
                ggml_tensor * vc = ggml_view_3d(ctx, v_cross[l], DDh, enc_cap, DH, v_cross[l]->nb[1], v_cross[l]->nb[2], 0);
                ggml_tensor * ca = ggml_flash_attn_ext(ctx, cqp, kc, vc, t_cmask, scale, 0.0f, 0.0f);
                ca = ggml_reshape_2d(ctx, ca, DD, B);
                x  = ggml_add(ctx, x, ggml_mul_mat(ctx, dl.ca_o_w, ca));

                // Optional AlignAtt side branch (B=1 streaming only): materialize softmax(scale * K_c^T * Q_c)
                // ONLY for the selected alignment layers/heads while keeping ggml_flash_attn_ext bit-exact!
                if (B == 1 && !align_heads.empty()) {
                    std::vector<int> layer_heads;
                    for (const auto & lh : align_heads) {
                        if (lh.first == static_cast<int>(l) && lh.second >= 0 && lh.second < static_cast<int>(DH)) {
                            layer_heads.push_back(lh.second);
                        }
                    }
                    if (!layer_heads.empty()) {
                        ggml_tensor * ca_scores = ggml_mul_mat(ctx, kc, cqp);                      // [enc_cap, 1, DH] F32
                        ggml_tensor * ca_probs  = ggml_soft_max_ext(ctx, ca_scores, t_cmask, scale, 0.0f);
                        for (int h_idx : layer_heads) {
                            ggml_tensor * hp = ggml_view_1d(
                                ctx, ca_probs, enc_cap, static_cast<size_t>(h_idx) * ca_probs->nb[2]);
                            t_align_sum = t_align_sum ? ggml_add(ctx, t_align_sum, hp) : hp;
                            ++n_align_h;
                        }
                    }
                }
            }

            // 3. Fused Gate+Up SwiGLU FFN: on Vulkan MMVQ-supported quants, separate gate/up + swiglu_split
            // triggers ggml-vulkan's fused MUL_MAT_GATE_UP_SWIGLU (single pass, zero intermediate gate/up writeback).
            {
                ggml_tensor * h = rms_norm_scale(ctx, x, dl.ffn_norm_w, cfg.dec_rms_eps);
                ggml_tensor * ff = nullptr;
                if (dl.ffn_gu_w) {
                    ggml_tensor * gu = ggml_mul_mat(ctx, dl.ffn_gu_w, h);
                    ff = ggml_swiglu(ctx, gu);
                } else {
                    ggml_tensor * gate = ggml_mul_mat(ctx, dl.ffn_gate_w, h);
                    ggml_tensor * up   = ggml_mul_mat(ctx, dl.ffn_up_w, h);
                    ff = ggml_swiglu_split(ctx, gate, up);
                }
                x = ggml_add(ctx, x, ggml_mul_mat(ctx, dl.ffn_down_w, ff));
            }
        }

        ggml_tensor * out_h = rms_norm_scale(ctx, x, dec_out_norm_w, cfg.dec_rms_eps);
        int64_t n_out = B;
        if (stride_out > 1 && (B % stride_out) == 0) {
            n_out = B / stride_out;
            out_h = ggml_cont(ctx, ggml_view_2d(
                ctx, out_h, DD, n_out,
                out_h->nb[1] * static_cast<size_t>(stride_out),
                static_cast<size_t>(stride_out - 1) * out_h->nb[1]));
        } else if (last_only && B > 1) {
            n_out = 1;
            out_h = ggml_view_2d(ctx, out_h, DD, 1, out_h->nb[1], static_cast<size_t>(B - 1) * out_h->nb[1]);
        }
        ggml_tensor * logits = ggml_mul_mat(ctx, dec_emb_w, out_h);

        ggml_tensor * t_best = nullptr;
        ggml_tensor * t_prob = nullptr;
        if (want_logits) {
            ggml_set_output(logits);
            ggml_build_forward_expand(gf, logits);
        } else {
            // Fast GPU argmax + max softmax probability (8 bytes/item readback across 1..N items!)
            t_best = ggml_argmax(ctx, logits); // [n_out] I32
            ggml_set_output(t_best);
            ggml_build_forward_expand(gf, t_best);
            ggml_tensor * probs    = ggml_soft_max(ctx, logits); // [V, n_out] F32
            ggml_tensor * probs_3d = ggml_reshape_3d(ctx, probs, 1, cfg.dec_vocab_size, n_out);
            ggml_tensor * best_2d  = ggml_reshape_2d(ctx, t_best, 1, n_out);
            t_prob = ggml_get_rows(ctx, probs_3d, best_2d); // [1, 1, n_out] F32
            ggml_set_output(t_prob);
            ggml_build_forward_expand(gf, t_prob);
        }

        ggml_tensor * t_align_att = nullptr;
        if (t_align_sum && n_align_h > 0) {
            t_align_att = ggml_scale(ctx, t_align_sum, 1.0f / static_cast<float>(n_align_h));
            ggml_set_output(t_align_att);
            ggml_build_forward_expand(gf, t_align_att);
        }

        if (!ggml_gallocr_alloc_graph(cg.allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("CohereAsrModel: cached decoder gallocr failed");
        }

        // Zero-init padded mask rows once so no NaN can enter padded FA tiles
        const ggml_fp16_t z0 = ggml_fp32_to_fp16(0.0f);
        std::vector<ggml_fp16_t> zsm(static_cast<size_t>(kv_win) * static_cast<size_t>(q_pad), z0);
        std::vector<ggml_fp16_t> zcm(static_cast<size_t>(enc_cap) * static_cast<size_t>(q_pad), z0);
        ggml_backend_tensor_set(t_smask, zsm.data(), 0, zsm.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_cmask, zcm.data(), 0, zcm.size() * sizeof(ggml_fp16_t));

        cg.ctx         = ctx;
        cg.gf          = gf;
        cg.t_tok       = t_tok;
        cg.t_pos       = t_pos;
        cg.t_slot      = t_slot;
        cg.t_smask     = t_smask;
        cg.t_cmask     = t_cmask;
        cg.t_best      = t_best;
        cg.t_prob      = t_prob;
        cg.t_logit     = want_logits ? logits : nullptr;
        cg.t_align_att = t_align_att;
        cg.B           = B;
        cg.enc_cap     = enc_cap;
        cg.kv_win      = kv_win;
        cg.want_logits = want_logits;
        cg.last_only   = last_only;
        cg.stride_out  = stride_out;
        cg.last_L3     = -1;
        cg.align_heads = align_heads;
    }

    void update_cmask_if_needed(CachedDecGraph & cg, int L3) {
        if (cg.last_L3 == L3) return;
        const ggml_fp16_t z0   = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
        std::vector<ggml_fp16_t> cm(static_cast<size_t>(cg.enc_cap) * static_cast<size_t>(cg.B), ninf);
        for (int b = 0; b < cg.B; ++b) {
            ggml_fp16_t * row = cm.data() + static_cast<size_t>(b) * static_cast<size_t>(cg.enc_cap);
            for (int k = 0; k < L3; ++k) row[k] = z0;
        }
        ggml_backend_tensor_set(cg.t_cmask, cm.data(), 0, cm.size() * sizeof(ggml_fp16_t));
        cg.last_L3 = L3;
    }

    void set_cmask_slice(CachedDecGraph & cg, int enc_off, int L3) {
        const ggml_fp16_t z0   = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
        std::vector<ggml_fp16_t> cm(static_cast<size_t>(cg.enc_cap) * static_cast<size_t>(cg.B), ninf);
        const int k0 = std::max(0, enc_off);
        const int k1 = std::min(cg.enc_cap, enc_off + L3);
        for (int b = 0; b < cg.B; ++b) {
            ggml_fp16_t * row = cm.data() + static_cast<size_t>(b) * static_cast<size_t>(cg.enc_cap);
            for (int k = k0; k < k1; ++k) row[k] = z0;
        }
        ggml_backend_tensor_set(cg.t_cmask, cm.data(), 0, cm.size() * sizeof(ggml_fp16_t));
        cg.last_L3 = -1;
    }

    std::vector<int32_t> build_prompt_tokens(const CohereAsrDecodeOptions & opts) const {
        int32_t lang_tok = cfg.tok_unklang;
        if (!opts.language.empty() && opts.language != "auto") {
            auto it = cfg.lang_to_id.find(opts.language);
            if (it != cfg.lang_to_id.end()) lang_tok = it->second;
        }
        return {
            cfg.tok_dec_start,
            cfg.tok_soc,
            cfg.tok_bos,
            opts.punctuation ? cfg.tok_pnc : cfg.tok_nopnc,
            opts.clean_mode ? cfg.tok_clean : cfg.tok_verbatim,
            lang_tok,
        };
    }

    // 2-Step 10 ms Word Timestamp Alignment
    std::vector<CohereAsrWord> run_word_alignment(
        const std::string &        text,
        const std::vector<float> & mel,
        int                        L0,
        int                        L3,
        double                     time_offset_s) {
        if (!cfg.has_align || text.empty() || L3 <= 0 || L0 <= 0) return {};

        struct WordItem {
            std::string          display;
            std::vector<int32_t> ctc_labels;
        };
        std::vector<WordItem> words;
        std::vector<int32_t>  all_labels;
        {
            size_t i = 0;
            while (i < text.size()) {
                while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
                if (i >= text.size()) break;
                size_t j = i;
                while (j < text.size() && !std::isspace(static_cast<unsigned char>(text[j]))) ++j;
                const std::string w    = text.substr(i, j - i);
                const std::string norm = normalize_for_alignment(w);
                std::vector<int32_t> labs;
                if (!norm.empty()) {
                    auto raw = align_vocab.encode(norm, true);
                    for (int32_t id : raw) {
                        if (id != cfg.align_blank_id && id >= 0 && id < static_cast<int32_t>(cfg.align_ctc_vocab)) {
                            labs.push_back(id);
                        }
                    }
                }
                if (!labs.empty()) {
                    words.push_back({w, labs});
                    all_labels.insert(all_labels.end(), labs.begin(), labs.end());
                }
                i = j;
            }
        }
        if (all_labels.empty()) return {};

        int repeats = 0;
        for (size_t i = 1; i < all_labels.size(); ++i) if (all_labels[i] == all_labels[i - 1]) ++repeats;
        int split = 0;
        if (L3 >= static_cast<int>(all_labels.size()) + repeats) split = 1;
        else if (L3 * 2 >= static_cast<int>(all_labels.size()) + repeats) split = 2;
        if (split == 0) return {};

        const int64_t D   = static_cast<int64_t>(cfg.enc_d_model);
        const int64_t V   = static_cast<int64_t>(cfg.align_ctc_vocab);
        const int64_t WBH = static_cast<int64_t>(cfg.align_wb_hidden);
        const int64_t SF  = static_cast<int64_t>(cfg.enc_sub_factor);
        const int64_t M   = static_cast<int64_t>(cfg.n_mels);

        // Sparse CTC alignment projection (WhisperNotesHQ / Viterbi invariance):
        // Forced CTC Viterbi visits exactly one state per frame, so subtracting the per-frame
        // logsumexp over the full vocab shifts every path by the exact same constant.
        // Gathering only the unique transcript labels + blank cuts the CTC matmul, GPU scratch,
        // host readback, and softmax work by ~200-400x with mathematically identical timestamps.
        // Kill-switch: GGML_ARIFI_COHERE_SPARSE_ALIGN=0 restores full-vocab projection.
        bool use_sparse_ctc = true;
        if (const char * ev = std::getenv("GGML_ARIFI_COHERE_SPARSE_ALIGN")) {
            if (ev[0] == '0' && ev[1] == '\0') use_sparse_ctc = false;
        }
        std::vector<int32_t> unique_ids;
        std::vector<int32_t> compact_labels;
        if (use_sparse_ctc && cfg.align_blank_id >= 0 && cfg.align_blank_id < V) {
            unique_ids.reserve(all_labels.size() + 1);
            unique_ids.push_back(cfg.align_blank_id); // compact id 0 = blank
            std::unordered_map<int32_t, int32_t> id_map;
            id_map.reserve(all_labels.size() * 2 + 2);
            id_map[cfg.align_blank_id] = 0;
            compact_labels.reserve(all_labels.size());
            for (int32_t id : all_labels) {
                auto it = id_map.find(id);
                if (it == id_map.end()) {
                    const int32_t cid = static_cast<int32_t>(unique_ids.size());
                    unique_ids.push_back(id);
                    id_map[id] = cid;
                    compact_labels.push_back(cid);
                } else {
                    compact_labels.push_back(it->second);
                }
            }
            if (static_cast<int64_t>(unique_ids.size()) >= V) {
                use_sparse_ctc = false;
            }
        } else {
            use_sparse_ctc = false;
        }
        const int64_t V_eff = use_sparse_ctc ? static_cast<int64_t>(unique_ids.size()) : V;

        const size_t max_nodes = 512;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        ggml_tensor * t_ctc_h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, L3);
        ggml_tensor * t_wb_h  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, L3);
        ggml_tensor * t_mel   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L0, M);
        ggml_set_input(t_ctc_h);
        ggml_set_input(t_wb_h);
        ggml_set_input(t_mel);

        ggml_tensor * t_u_ids    = nullptr;
        ggml_tensor * ctc_logits = nullptr;
        if (use_sparse_ctc) {
            t_u_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, V_eff);
            ggml_set_input(t_u_ids);
            ggml_tensor * sub_w = ggml_get_rows(ctx, align_ctc_w, t_u_ids); // [D, V_eff] F32
            ggml_tensor * sub_b = nullptr;
            if (align_ctc_b) {
                ggml_tensor * b2d = ggml_reshape_2d(ctx, align_ctc_b, 1, V);
                sub_b = ggml_reshape_1d(ctx, ggml_get_rows(ctx, b2d, t_u_ids), V_eff);
            }
            ctc_logits = lin_bias(ctx, t_ctc_h, sub_w, sub_b); // [V_eff, L3]
        } else {
            ctc_logits = lin_bias(ctx, t_ctc_h, align_ctc_w, align_ctc_b); // [V, L3]
        }
        ggml_set_output(ctc_logits);

        ggml_tensor * ep = lin_bias(ctx, t_wb_h, align_enc_proj_w, align_enc_proj_b);
        ep = ggml_repeat(ctx, ggml_reshape_3d(ctx, ep, WBH, 1, L3),
                         ggml_new_tensor_3d(ctx, GGML_TYPE_F32, WBH, SF, L3));
        ep = ggml_add(ctx, ep, ggml_reshape_3d(ctx, align_sub, WBH, SF, 1));
        ep = ggml_reshape_2d(ctx, ep, WBH, SF * L3);
        const int64_t valid_up = std::min<int64_t>(SF * L3, L0);
        ggml_tensor * ep_t = ggml_cont(ctx, ggml_transpose(ctx, ggml_view_2d(ctx, ep, WBH, valid_up, ep->nb[1], 0)));
        if (valid_up < L0) ep_t = ggml_pad(ctx, ep_t, static_cast<int>(L0 - valid_up), 0, 0, 0);

        ggml_tensor * mp = ggml_conv_1d(ctx, align_mel_proj_w, t_mel, 1, 2, 1);
        mp = ggml_add(ctx, mp, ggml_reshape_2d(ctx, align_mel_proj_b, 1, WBH));
        ggml_tensor * wb = ggml_add(ctx, ep_t, mp);

        for (size_t b = 0; b < align_blocks.size(); ++b) {
            const auto & ab  = align_blocks[b];
            const int    dil = static_cast<int>(cfg.align_wb_dilations[b]);
            const int    pad = dil * (static_cast<int>(cfg.align_wb_kernel) / 2);
            ggml_tensor * flat = ggml_reshape_1d(ctx, ggml_cont(ctx, wb), L0 * WBH);
            ggml_tensor * gn   = ggml_reshape_2d(ctx, ggml_norm(ctx, flat, 1e-5f), L0, WBH);
            gn = ggml_add(ctx, ggml_mul(ctx, gn, ggml_reshape_2d(ctx, ab.norm_w, 1, WBH)),
                          ggml_reshape_2d(ctx, ab.norm_b, 1, WBH));
            ggml_tensor * c = ggml_conv_1d(ctx, ab.conv_w, gn, 1, pad, dil);
            c = ggml_silu(ctx, ggml_add(ctx, c, ggml_reshape_2d(ctx, ab.conv_b, 1, WBH)));
            ggml_tensor * ct = lin_bias(ctx, ggml_cont(ctx, ggml_transpose(ctx, c)), ab.pw_w, ab.pw_b);
            wb = ggml_add(ctx, wb, ggml_cont(ctx, ggml_transpose(ctx, ct)));
        }

        ggml_tensor * wb_logits = lin_bias(ctx, ggml_cont(ctx, ggml_transpose(ctx, wb)), align_out_w, align_out_b);
        ggml_set_output(wb_logits);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        ggml_build_forward_expand(gf, ctc_logits);
        ggml_build_forward_expand(gf, wb_logits);

        if (!ggml_gallocr_alloc_graph(allocr, gf)) { ggml_free(ctx); return {}; }

        if (t_u_ids) {
            ggml_backend_tensor_set(t_u_ids, unique_ids.data(), 0, unique_ids.size() * sizeof(int32_t));
        }
        ggml_backend_tensor_set(t_ctc_h, tap_ctc_h.data(), 0, tap_ctc_h.size() * sizeof(float));
        ggml_backend_tensor_set(t_wb_h, tap_wb_h.data(), 0, tap_wb_h.size() * sizeof(float));
        std::vector<float> mel_t(static_cast<size_t>(M) * static_cast<size_t>(L0));
        for (int t = 0; t < L0; ++t) {
            for (int m = 0; m < M; ++m) {
                mel_t[static_cast<size_t>(m) * static_cast<size_t>(L0) + static_cast<size_t>(t)] =
                    mel[static_cast<size_t>(t) * static_cast<size_t>(M) + static_cast<size_t>(m)];
            }
        }
        ggml_backend_tensor_set(t_mel, mel_t.data(), 0, mel_t.size() * sizeof(float));

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { ggml_free(ctx); return {}; }

        std::vector<float> ctc_raw(static_cast<size_t>(L3) * static_cast<size_t>(V_eff));
        std::vector<float> wb_raw(static_cast<size_t>(L0) * 2);
        ggml_backend_tensor_get(ctc_logits, ctc_raw.data(), 0, ctc_raw.size() * sizeof(float));
        ggml_backend_tensor_get(wb_logits, wb_raw.data(), 0, wb_raw.size() * sizeof(float));
        ggml_free(ctx);

        const int T_ctc = L3 * split;
        std::vector<float> ctc_lp(static_cast<size_t>(T_ctc) * static_cast<size_t>(V_eff));
        for (int t = 0; t < L3; ++t) {
            const float * src = ctc_raw.data() + static_cast<size_t>(t) * static_cast<size_t>(V_eff);
            float mx = src[0];
            for (int64_t v = 1; v < V_eff; ++v) mx = std::max(mx, src[v]);
            float shift = mx;
            if (!use_sparse_ctc) {
                double se = 0.0;
                for (int64_t v = 0; v < V_eff; ++v) se += std::exp(static_cast<double>(src[v] - mx));
                shift = mx + static_cast<float>(std::log(se));
            }
            for (int r = 0; r < split; ++r) {
                float * dst = ctc_lp.data() + static_cast<size_t>(t * split + r) * static_cast<size_t>(V_eff);
                for (int64_t v = 0; v < V_eff; ++v) dst[v] = src[v] - shift;
            }
        }

        auto spans = use_sparse_ctc
            ? ctc_forced_align(ctc_lp.data(), T_ctc, static_cast<int>(V_eff), compact_labels, 0)
            : ctc_forced_align(ctc_lp.data(), T_ctc, static_cast<int>(V), all_labels, cfg.align_blank_id);
        if (spans.size() != all_labels.size()) return {};

        const int step = static_cast<int>(cfg.enc_sub_factor) / split;
        std::vector<std::pair<double, double>> anchors;
        anchors.reserve(words.size());
        size_t s_idx = 0;
        for (const auto & wi : words) {
            const double st_f = static_cast<double>(spans[s_idx].start * step);
            const double en_f = static_cast<double>(spans[s_idx + wi.ctc_labels.size() - 1].end * step);
            anchors.emplace_back(st_f, en_f);
            s_idx += wi.ctc_labels.size();
        }

        auto log_sigmoid = [](float z) -> double {
            return (z >= 0.0f) ? -std::log1p(std::exp(-static_cast<double>(z)))
                               : static_cast<double>(z) - std::log1p(std::exp(static_cast<double>(z)));
        };
        std::vector<double> start_sc(static_cast<size_t>(L0 + 1));
        std::vector<double> end_sc(static_cast<size_t>(L0 + 1));
        for (int t = 0; t < L0; ++t) {
            start_sc[static_cast<size_t>(t)] = log_sigmoid(wb_raw[static_cast<size_t>(t) * 2 + 0]);
            end_sc[static_cast<size_t>(t)]   = log_sigmoid(wb_raw[static_cast<size_t>(t) * 2 + 1]);
        }
        start_sc[static_cast<size_t>(L0)] = start_sc[static_cast<size_t>(L0 - 1)];
        end_sc[static_cast<size_t>(L0)]   = end_sc[static_cast<size_t>(L0 - 1)];

        std::vector<std::pair<int, int>> bounds;
        const bool refined = place_word_boundaries(start_sc, end_sc, anchors, 48.0, 0.05, 6, bounds);
        const double hop_s = static_cast<double>(cfg.hop_length) / static_cast<double>(cfg.sample_rate);
        std::vector<CohereAsrWord> out;
        out.reserve(words.size());
        for (size_t i = 0; i < words.size(); ++i) {
            const double st_s = refined ? (bounds[i].first * hop_s) : (anchors[i].first * hop_s);
            const double en_s = refined ? (bounds[i].second * hop_s) : (std::min<double>(anchors[i].second, L0) * hop_s);
            out.push_back({words[i].display, time_offset_s + st_s, time_offset_s + en_s});
        }
        return out;
    }

    void rebuild_hotword_trie() {
        hotword_trie.clear();
        if (hotword_phrases.empty() || !loaded) return;
        hotword_trie.push_back(HotwordTrieNode{});

        auto insert_tokens = [&](const std::vector<int32_t> & toks, float weight_mult) {
            if (toks.empty()) return;
            int node = 0;
            for (size_t idx = 0; idx < toks.size(); ++idx) {
                const int32_t tok = toks[idx];
                int next = -1;
                for (const auto & kv : hotword_trie[static_cast<size_t>(node)].children) {
                    if (kv.first == tok) { next = kv.second; break; }
                }
                if (next < 0) {
                    next = static_cast<int>(hotword_trie.size());
                    hotword_trie[static_cast<size_t>(node)].children.emplace_back(tok, next);
                    hotword_trie.push_back(HotwordTrieNode{});
                }
                node = next;
                auto & nd = hotword_trie[static_cast<size_t>(node)];
                nd.step_scale = std::max(nd.step_scale, weight_mult);
                nd.phrase_cap = std::max(nd.phrase_cap, weight_mult);
                if (idx + 1 == toks.size()) nd.terminal = true;
            }
        };

        for (const auto & [raw_phrase, w_mult] : hotword_phrases) {
            if (raw_phrase.empty()) continue;
            const float wm = std::clamp(w_mult, 0.25f, 3.0f);
            insert_tokens(vocab.encode(raw_phrase, true), wm);
            std::string lo = raw_phrase;
            for (char & c : lo) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (lo != raw_phrase) insert_tokens(vocab.encode(lo, true), wm);
            std::string ti = lo;
            if (!ti.empty() && ti[0] >= 'a' && ti[0] <= 'z') ti[0] = static_cast<char>(ti[0] - 'a' + 'A');
            if (ti != raw_phrase && ti != lo) insert_tokens(vocab.encode(ti, true), wm);
        }
    }

    int trie_step(int node, int32_t tok) const noexcept {
        if (node < 0 || static_cast<size_t>(node) >= hotword_trie.size()) return 0;
        for (const auto & kv : hotword_trie[static_cast<size_t>(node)].children) {
            if (kv.first == tok) return kv.second;
        }
        return 0;
    }

    CohereAsrResult transcribe_chunk(
        std::span<const float>         audio_16k,
        const CohereAsrDecodeOptions & opts,
        double                         time_offset_s) {
        using Clock = std::chrono::steady_clock;
        CohereAsrResult res;
        res.audio_s = static_cast<double>(audio_16k.size()) / static_cast<double>(cfg.sample_rate);
        if (audio_16k.empty()) return res;

        const auto t0 = Clock::now();
        std::vector<float> padded_buf;
        std::span<const float> enc_audio = audio_16k;
        if (opts.trailing_pad_s > 0.0f) {
            const size_t pad_n = static_cast<size_t>(std::lround(
                static_cast<double>(opts.trailing_pad_s) * static_cast<double>(cfg.sample_rate)));
            if (pad_n > 0) {
                padded_buf.assign(audio_16k.size() + pad_n, 0.0f);
                std::memcpy(padded_buf.data(), audio_16k.data(), audio_16k.size() * sizeof(float));
                enc_audio = padded_buf;
            }
        }
        std::vector<float> mel;
        int H0 = 0, L0 = 0;
        extract_mel(enc_audio, mel, H0, L0);
        const auto t1 = Clock::now();
        res.mel_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (L0 <= 0) return res;

        const bool use_beam  = (opts.beam_size > 1) || (!hotword_trie.empty() && opts.hotword_boost > 0.0f);
        const int  beam_w    = use_beam ? std::clamp(std::max(opts.beam_size, 2), 2, 6) : 1;
        const int  max_new   = std::clamp(opts.max_tokens > 0 ? opts.max_tokens : 256, 1, 1024);
        const int  prompt_n  = 6;
        const int  need_kv   = prompt_n + max_new * beam_w + 16;

        const auto [H3, L3]  = run_encoder(mel, H0, L0, opts.word_timestamps, need_kv);
        const int enc_bucket = std::max(64, ((H3 + 31) / 32) * 32);
        // Always match contiguous k_self/v_self capacity (kv_max_dec_T) so ggml_set_rows + FA are 100% contiguous on every backend (Vulkan/CUDA/Metal/CPU).
        const int kv_win     = kv_max_dec_T;
        res.enc_frames = L3;
        const auto t2 = Clock::now();
        res.encode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

        int32_t lang_tok = cfg.tok_unklang;
        if (!opts.language.empty() && opts.language != "auto") {
            auto it = cfg.lang_to_id.find(opts.language);
            if (it != cfg.lang_to_id.end()) lang_tok = it->second;
        }
        const std::vector<int32_t> prompt = {
            cfg.tok_dec_start,
            cfg.tok_soc,
            cfg.tok_bos,
            opts.punctuation ? cfg.tok_pnc : cfg.tok_nopnc,
            opts.clean_mode ? cfg.tok_clean : cfg.tok_verbatim,
            lang_tok,
        };
        const std::vector<int32_t> prompt_pos  = {0, 1, 2, 3, 4, 5};
        const std::vector<int64_t> prompt_slot = {0, 1, 2, 3, 4, 5};

        // Snapshot encoder metadata so score_phrase_cached() can score candidate phrases with 0 extra encodes.
        last_enc_L3     = L3;
        last_enc_bucket = enc_bucket;
        last_prompt     = prompt;

        const ggml_fp16_t z0   = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);

        // Prefill 6-token prompt using persistent cached prefill graph!
        ensure_dec_graph(dec_prefill_cache, prompt_n, enc_bucket, kv_win, /*want_logits=*/use_beam, /*last_only=*/true);
        update_cmask_if_needed(dec_prefill_cache, L3);
        {
            std::vector<ggml_fp16_t> pmask(static_cast<size_t>(kv_win) * static_cast<size_t>(prompt_n), ninf);
            for (int r = 0; r < prompt_n; ++r) {
                ggml_fp16_t * row = pmask.data() + static_cast<size_t>(r) * static_cast<size_t>(kv_win);
                for (int c = 0; c <= r; ++c) row[c] = z0;
            }
            ggml_backend_tensor_set(dec_prefill_cache.t_tok, prompt.data(), 0, prompt.size() * sizeof(int32_t));
            ggml_backend_tensor_set(dec_prefill_cache.t_pos, prompt_pos.data(), 0, prompt_pos.size() * sizeof(int32_t));
            ggml_backend_tensor_set(dec_prefill_cache.t_slot, prompt_slot.data(), 0, prompt_slot.size() * sizeof(int64_t));
            ggml_backend_tensor_set(dec_prefill_cache.t_smask, pmask.data(), 0, pmask.size() * sizeof(ggml_fp16_t));
            if (ggml_backend_graph_compute(backend, dec_prefill_cache.gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("CohereAsrModel: cached prefill graph_compute failed");
            }
        }

        const int V = static_cast<int>(cfg.dec_vocab_size);
        std::vector<int32_t> gen_tokens;
        double sum_lp = 0.0;
        double sum_p  = 0.0;

        if (!use_beam) {
            // Ultra-fast static-shape GPU argmax greedy loop (ZERO gallocr, 8 bytes readback per token!)
            int32_t tok  = 0;
            float   prob = 1.0f;
            ggml_backend_tensor_get(dec_prefill_cache.t_best, &tok, 0, sizeof(int32_t));
            ggml_backend_tensor_get(dec_prefill_cache.t_prob, &prob, 0, sizeof(float));

            if (tok != cfg.tok_eos) {
                ensure_dec_graph(dec_greedy_cache, 1, enc_bucket, kv_win, /*want_logits=*/false, /*last_only=*/true);
                update_cmask_if_needed(dec_greedy_cache, L3);
                std::vector<ggml_fp16_t> sm(static_cast<size_t>(kv_win), ninf);
                for (int c = 0; c < prompt_n; ++c) sm[static_cast<size_t>(c)] = z0;

                int cur_slot = prompt_n;
                for (int step = 0; step < max_new; ++step) {
                    if (tok == cfg.tok_eos) break;
                    gen_tokens.push_back(tok);
                    const double p_clamped = std::max(1e-12, static_cast<double>(prob));
                    sum_lp += std::log(p_clamped);
                    sum_p  += p_clamped;
                    if (step + 1 >= max_new || cur_slot >= kv_win) break;

                    sm[static_cast<size_t>(cur_slot)] = z0;
                    const int32_t pos_i  = cur_slot;
                    const int64_t slot_i = static_cast<int64_t>(cur_slot);
                    ggml_backend_tensor_set(dec_greedy_cache.t_tok, &tok, 0, sizeof(int32_t));
                    ggml_backend_tensor_set(dec_greedy_cache.t_pos, &pos_i, 0, sizeof(int32_t));
                    ggml_backend_tensor_set(dec_greedy_cache.t_slot, &slot_i, 0, sizeof(int64_t));
                    ggml_backend_tensor_set(dec_greedy_cache.t_smask, sm.data(), 0, sm.size() * sizeof(ggml_fp16_t));
                    if (ggml_backend_graph_compute(backend, dec_greedy_cache.gf) != GGML_STATUS_SUCCESS) {
                        throw std::runtime_error("CohereAsrModel: cached greedy step failed");
                    }
                    ggml_backend_tensor_get(dec_greedy_cache.t_best, &tok, 0, sizeof(int32_t));
                    ggml_backend_tensor_get(dec_greedy_cache.t_prob, &prob, 0, sizeof(float));
                    ++cur_slot;
                }
            }
        } else {
            // Static-shape batched Tree-KV Beam Search + Refund-on-Abort Dynamic Hotword Shallow Fusion!
            std::vector<float> init_logits(static_cast<size_t>(V));
            ggml_backend_tensor_get(dec_prefill_cache.t_logit, init_logits.data(), 0, init_logits.size() * sizeof(float));
            run_beam_from_logits(
                prompt, /*enc_off=*/0, L3, enc_bucket, kv_win, beam_w, max_new, opts,
                std::move(init_logits), gen_tokens, sum_lp, sum_p);
        }

        const auto t3 = Clock::now();
        res.decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        res.tokens    = gen_tokens;
        res.text      = vocab.decode(gen_tokens);
        if (opts.phonetic_snap && !hotword_phrases.empty() && !res.text.empty()) {
            res.text = apply_phonetic_keyterm_snap(res.text, hotword_phrases);
        }
        if (!gen_tokens.empty()) {
            res.avg_logprob = static_cast<float>(sum_lp / static_cast<double>(gen_tokens.size()));
            res.avg_prob    = static_cast<float>(sum_p / static_cast<double>(gen_tokens.size()));
        }

        if (opts.word_timestamps && cfg.has_align && !res.text.empty()) {
            const auto ta0 = Clock::now();
            res.words = run_word_alignment(res.text, mel, L0, L3, time_offset_s);
            const auto ta1 = Clock::now();
            res.align_ms = std::chrono::duration<double, std::milli>(ta1 - ta0).count();
        }
        res.total_ms = res.mel_ms + res.encode_ms + res.decode_ms + res.align_ms;
        return res;
    }

    void run_beam_from_logits(
        const std::vector<int32_t> &   prompt,
        int                            enc_off,
        int                            L3,
        int                            enc_bucket,
        int                            kv_win,
        int                            beam_w,
        int                            max_new,
        const CohereAsrDecodeOptions & opts,
        std::vector<float>             logits,
        std::vector<int32_t> &         gen_tokens,
        double &                       sum_lp,
        double &                       sum_p) {
        const int prompt_n     = static_cast<int>(prompt.size());
        const int V            = static_cast<int>(cfg.dec_vocab_size);
        const ggml_fp16_t z0   = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);

        auto compute_log_softmax = [&](const float * src, std::vector<float> & lp_out) {
            lp_out.resize(static_cast<size_t>(V));
            float mx = src[0];
            for (int v = 1; v < V; ++v) mx = std::max(mx, src[v]);
            double se = 0.0;
            for (int v = 0; v < V; ++v) se += std::exp(static_cast<double>(src[v] - mx));
            const float lse = mx + static_cast<float>(std::log(se));
            for (int v = 0; v < V; ++v) lp_out[static_cast<size_t>(v)] = src[v] - lse;
        };

        struct KvNode { int parent = -1; int32_t tok = 0; };
        std::vector<KvNode> kv_nodes(static_cast<size_t>(prompt_n));
        for (int i = 0; i < prompt_n; ++i) kv_nodes[static_cast<size_t>(i)] = {i - 1, prompt[static_cast<size_t>(i)]};

        struct Beam {
            int                  kv_slot       = 5;
            int                  pos           = 5;
            float                raw_lp        = 0.0f;
            float                total_boost   = 0.0f;
            float                pending_boost = 0.0f;
            int                  hw_node       = 0;
            bool                 finished      = false;
            std::vector<int32_t> tokens;
            std::vector<float>   tok_lps;
            float score(float alpha) const {
                const float len  = static_cast<float>(std::max<size_t>(1, tokens.size()));
                const float norm = std::pow((5.0f + len) / 6.0f, alpha);
                return (raw_lp + total_boost + pending_boost) / norm;
            }
            float active_score() const { return raw_lp + total_boost + pending_boost; }
        };

        std::vector<Beam> beams(1);
        beams[0].kv_slot = prompt_n - 1;
        beams[0].pos     = prompt_n - 1;
        std::vector<Beam> completed;
        const bool has_hw = !hotword_trie.empty() && opts.hotword_boost > 0.0f;
        std::vector<float> lp;

        for (int step = 0; step < max_new && !beams.empty(); ++step) {
            const int n_act = static_cast<int>(beams.size());
            std::vector<Beam> cands;
            cands.reserve(static_cast<size_t>(n_act * (beam_w + 4)));

            for (int bi = 0; bi < n_act; ++bi) {
                const Beam & bm = beams[static_cast<size_t>(bi)];
                compute_log_softmax(logits.data() + static_cast<size_t>(bi) * static_cast<size_t>(V), lp);

                const int k_top = beam_w + 2;
                std::vector<std::pair<float, int32_t>> top;
                top.reserve(static_cast<size_t>(k_top + 16));
                for (int v = 0; v < V; ++v) {
                    const float lpv = lp[static_cast<size_t>(v)];
                    if (static_cast<int>(top.size()) < k_top) {
                        top.emplace_back(lpv, v);
                        if (static_cast<int>(top.size()) == k_top) {
                            std::sort(top.begin(), top.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
                        }
                    } else if (lpv > top.back().first) {
                        top.back() = {lpv, v};
                        for (int j = k_top - 1; j > 0 && top[static_cast<size_t>(j)].first > top[static_cast<size_t>(j - 1)].first; --j) {
                            std::swap(top[static_cast<size_t>(j)], top[static_cast<size_t>(j - 1)]);
                        }
                    }
                }

                auto ensure_tok = [&](int32_t tok, float margin) {
                    for (const auto & p : top) if (p.second == tok) return;
                    if (lp[static_cast<size_t>(tok)] >= top[0].first - margin) {
                        top.emplace_back(lp[static_cast<size_t>(tok)], tok);
                    }
                };
                if (has_hw) {
                    if (bm.hw_node > 0) {
                        for (const auto & ch : hotword_trie[static_cast<size_t>(bm.hw_node)].children) ensure_tok(ch.first, 11.0f);
                    }
                    for (const auto & ch : hotword_trie[0].children) ensure_tok(ch.first, 10.0f);
                }

                for (const auto & [tok_lp, tok] : top) {
                    Beam nb = bm;
                    nb.raw_lp += tok_lp;
                    if (tok == cfg.tok_eos) {
                        nb.pending_boost = 0.0f;
                        nb.hw_node       = 0;
                        nb.finished      = true;
                        completed.push_back(std::move(nb));
                        continue;
                    }
                    nb.tokens.push_back(tok);
                    nb.tok_lps.push_back(tok_lp);

                    if (has_hw) {
                        int nxt = (bm.hw_node > 0) ? trie_step(bm.hw_node, tok) : 0;
                        if (nxt > 0) {
                            const auto & nd    = hotword_trie[static_cast<size_t>(nxt)];
                            const float step_b = opts.hotword_boost * nd.step_scale;
                            const float cap_b  = opts.hotword_max_boost * nd.phrase_cap;
                            nb.pending_boost   = std::min(cap_b, nb.pending_boost + step_b);
                            nb.hw_node         = nxt;
                            if (nd.terminal) {
                                nb.total_boost  += nb.pending_boost;
                                nb.pending_boost = 0.0f;
                                if (nd.children.empty()) nb.hw_node = 0;
                            }
                        } else {
                            nb.pending_boost = 0.0f; // Refund-on-abort!
                            int r_nxt = trie_step(0, tok);
                            if (r_nxt > 0) {
                                const auto & nd    = hotword_trie[static_cast<size_t>(r_nxt)];
                                const float step_b = opts.hotword_boost * nd.step_scale;
                                const float cap_b  = opts.hotword_max_boost * nd.phrase_cap;
                                nb.pending_boost   = std::min(cap_b, step_b);
                                nb.hw_node         = r_nxt;
                                if (nd.terminal) {
                                    nb.total_boost  += nb.pending_boost;
                                    nb.pending_boost = 0.0f;
                                    if (nd.children.empty()) nb.hw_node = 0;
                                }
                            } else {
                                nb.hw_node = 0;
                            }
                        }
                    }
                    cands.push_back(std::move(nb));
                }
            }

            if (cands.empty()) break;
            std::sort(cands.begin(), cands.end(), [](const Beam & a, const Beam & b) {
                return a.active_score() > b.active_score();
            });

            const float lead = cands[0].active_score();
            float lead_raw = -1e30f;
            for (const auto & c : cands) lead_raw = std::max(lead_raw, c.raw_lp);
            const float eff_margin = has_hw
                ? std::max(opts.beam_prune_margin, opts.hotword_max_boost + 3.0f)
                : opts.beam_prune_margin;
            beams.clear();
            for (auto & c : cands) {
                if (static_cast<int>(beams.size()) >= beam_w) break;
                if (beams.empty() ||
                    c.active_score() >= lead - eff_margin ||
                    c.raw_lp >= lead_raw - opts.beam_prune_margin) {
                    beams.push_back(std::move(c));
                }
            }

            if (!completed.empty()) {
                float best_comp = -1e30f, best_act = -1e30f;
                for (const auto & cb : completed) best_comp = std::max(best_comp, cb.score(opts.length_penalty));
                for (const auto & ab : beams)     best_act  = std::max(best_act,  ab.score(opts.length_penalty));
                if (best_comp > best_act + 1.5f) break;
            }
            if (step + 1 >= max_new) break;

            const int slot_base = static_cast<int>(kv_nodes.size());
            const int n_next    = static_cast<int>(beams.size());
            if (slot_base + n_next + beam_w > kv_win) break;

            auto & cg = dec_beam_cache[static_cast<size_t>(beam_w)];
            ensure_dec_graph(cg, beam_w, enc_bucket, kv_win, /*want_logits=*/true, /*last_only=*/false);
            if (enc_off == 0) {
                update_cmask_if_needed(cg, L3);
            } else {
                set_cmask_slice(cg, enc_off, L3);
            }

            std::vector<int32_t>     step_toks(static_cast<size_t>(beam_w), cfg.tok_eos);
            std::vector<int32_t>     step_pos(static_cast<size_t>(beam_w), 0);
            std::vector<int64_t>     step_slot(static_cast<size_t>(beam_w), 0);
            std::vector<ggml_fp16_t> smask(static_cast<size_t>(kv_win) * static_cast<size_t>(beam_w), ninf);

            for (int bi = 0; bi < n_next; ++bi) {
                const int new_slot = slot_base + bi;
                const int par_slot = beams[static_cast<size_t>(bi)].kv_slot;
                const int32_t tok  = beams[static_cast<size_t>(bi)].tokens.back();
                kv_nodes.push_back({par_slot, tok});
                beams[static_cast<size_t>(bi)].kv_slot = new_slot;
                beams[static_cast<size_t>(bi)].pos += 1;
                step_toks[static_cast<size_t>(bi)] = tok;
                step_pos[static_cast<size_t>(bi)]  = beams[static_cast<size_t>(bi)].pos;
                step_slot[static_cast<size_t>(bi)] = static_cast<int64_t>(new_slot);

                ggml_fp16_t * row = smask.data() + static_cast<size_t>(bi) * static_cast<size_t>(kv_win);
                for (int cur = new_slot; cur >= 0; cur = kv_nodes[static_cast<size_t>(cur)].parent) {
                    row[cur] = z0;
                }
            }
            for (int bi = n_next; bi < beam_w; ++bi) {
                const int sink_slot = kv_win - 1 - (bi - n_next);
                step_slot[static_cast<size_t>(bi)] = static_cast<int64_t>(sink_slot);
                ggml_fp16_t * row = smask.data() + static_cast<size_t>(bi) * static_cast<size_t>(kv_win);
                row[0] = z0;
            }
            ggml_backend_tensor_set(cg.t_tok, step_toks.data(), 0, step_toks.size() * sizeof(int32_t));
            ggml_backend_tensor_set(cg.t_pos, step_pos.data(), 0, step_pos.size() * sizeof(int32_t));
            ggml_backend_tensor_set(cg.t_slot, step_slot.data(), 0, step_slot.size() * sizeof(int64_t));
            ggml_backend_tensor_set(cg.t_smask, smask.data(), 0, smask.size() * sizeof(ggml_fp16_t));
            if (ggml_backend_graph_compute(backend, cg.gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("CohereAsrModel: cached beam step failed");
            }
            logits.resize(static_cast<size_t>(n_next) * static_cast<size_t>(V));
            ggml_backend_tensor_get(cg.t_logit, logits.data(), 0, logits.size() * sizeof(float));
        }

        const Beam * winner = nullptr;
        float best_sc = -1e30f;
        if (!completed.empty()) {
            for (const auto & cb : completed) {
                const float sc = cb.score(opts.length_penalty);
                if (sc > best_sc) { best_sc = sc; winner = &cb; }
            }
        } else {
            for (auto & ab : beams) {
                ab.pending_boost = 0.0f;
                const float sc = ab.score(opts.length_penalty);
                if (sc > best_sc) { best_sc = sc; winner = &ab; }
            }
        }
        if (winner) {
            gen_tokens = winner->tokens;
            for (float tlp : winner->tok_lps) {
                sum_lp += static_cast<double>(tlp);
                sum_p  += std::exp(static_cast<double>(tlp));
            }
        }
    }

    struct BatchChunkIn {
        std::span<const float> audio_16k;
        CohereAsrDecodeOptions opts;
        double                 time_offset_s = 0.0;
    };

    // Transcribe 2..8 audio chunks in a single batched Conformer encoder pass + dynamic active-batch
    // shrinking decoder loop (exact parity with transcribe_chunk, zero cross-clip leakage).
    std::vector<CohereAsrResult> transcribe_chunks_batch(const std::vector<BatchChunkIn> & chunks) {
        using Clock = std::chrono::steady_clock;
        const size_t N_in = chunks.size();
        std::vector<CohereAsrResult> results(N_in);
        if (N_in == 0) return results;

        // 1. Extract log-mels on CPU and compact non-empty chunks
        std::vector<size_t>             valid_idx;
        std::vector<std::vector<float>> mels;
        std::vector<int>                H0s, L0s;
        valid_idx.reserve(N_in);
        mels.reserve(N_in);
        H0s.reserve(N_in);
        L0s.reserve(N_in);

        bool any_align = false;
        for (size_t i = 0; i < N_in; ++i) {
            auto & r = results[i];
            r.audio_s = static_cast<double>(chunks[i].audio_16k.size()) / static_cast<double>(cfg.sample_rate);
            if (chunks[i].audio_16k.empty()) continue;
            const auto tm0 = Clock::now();
            std::vector<float> mel;
            int H0 = 0, L0 = 0;
            extract_mel(chunks[i].audio_16k, mel, H0, L0);
            r.mel_ms = std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
            if (L0 <= 0) continue;
            if (chunks[i].opts.word_timestamps) any_align = true;
            valid_idx.push_back(i);
            mels.push_back(std::move(mel));
            H0s.push_back(H0);
            L0s.push_back(L0);
        }

        const int M = static_cast<int>(valid_idx.size());
        if (M == 0) return results;
        if (M == 1) {
            const size_t oi = valid_idx[0];
            results[oi] = transcribe_chunk(chunks[oi].audio_16k, chunks[oi].opts, chunks[oi].time_offset_s);
            return results;
        }

        // 2. Partition into greedy clips (batched dynamic decode) and beam/hotword clips (shared cross-KV)
        const int prompt_n = 6;
        std::vector<int> greedy_enc;
        std::vector<int> beam_enc;
        std::vector<int> max_new_v(static_cast<size_t>(M), 256);
        std::vector<int> beam_w_v(static_cast<size_t>(M), 1);

        int greedy_kv_total = 0;
        int max_beam_kv     = 0;
        std::vector<int> kv_base_by_enc(static_cast<size_t>(M), 0);

        for (int ei = 0; ei < M; ++ei) {
            const auto & opts = chunks[valid_idx[static_cast<size_t>(ei)]].opts;
            const bool use_b  = (opts.beam_size > 1) || (!hotword_trie.empty() && opts.hotword_boost > 0.0f);
            const int  mn     = std::clamp(opts.max_tokens > 0 ? opts.max_tokens : 256, 1, 1024);
            max_new_v[static_cast<size_t>(ei)] = mn;
            if (!use_b) {
                kv_base_by_enc[static_cast<size_t>(ei)] = greedy_kv_total;
                greedy_kv_total += prompt_n + mn + 4;
                greedy_enc.push_back(ei);
            } else {
                const int bw = std::clamp(std::max(opts.beam_size, 2), 2, 6);
                beam_w_v[static_cast<size_t>(ei)] = bw;
                max_beam_kv = std::max(max_beam_kv, prompt_n + mn * bw + 16);
                beam_enc.push_back(ei);
            }
        }
        const int need_dec_kv = std::max(greedy_kv_total + 16, max_beam_kv);

        // 3. Single batched Conformer encoder pass for ALL M clips!
        const auto te0 = Clock::now();
        BatchEncOut enc = run_encoder_batch(mels, H0s, L0s, any_align, need_dec_kv);
        const double encode_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - te0).count();
        const int kv_win = kv_max_dec_T;
        for (int ei = 0; ei < M; ++ei) {
            auto & r = results[valid_idx[static_cast<size_t>(ei)]];
            r.enc_frames = enc.L3[static_cast<size_t>(ei)];
            r.encode_ms  = encode_wall_ms / static_cast<double>(M);
        }

        const ggml_fp16_t z0   = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);

        std::vector<std::vector<int32_t>> gen_tokens_all(static_cast<size_t>(M));
        std::vector<double> sum_lp_all(static_cast<size_t>(M), 0.0);
        std::vector<double> sum_p_all(static_cast<size_t>(M), 0.0);

        // 4. Batched greedy prompt prefill + dynamic active-batch shrinking greedy decode (A = G -> 1)
        const auto td0 = Clock::now();
        const int G = static_cast<int>(greedy_enc.size());
        if (G > 0) {
            ensure_dec_graph(
                dec_batch_prefill_cache, G * prompt_n, enc.enc_bucket, kv_win,
                /*want_logits=*/false, /*last_only=*/false, /*stride_out=*/prompt_n);

            std::vector<int32_t>     ptok(static_cast<size_t>(G * prompt_n), 0);
            std::vector<int32_t>     ppos(static_cast<size_t>(G * prompt_n), 0);
            std::vector<int64_t>     pslot(static_cast<size_t>(G * prompt_n), 0);
            std::vector<ggml_fp16_t> psmask(static_cast<size_t>(kv_win) * static_cast<size_t>(G * prompt_n), ninf);
            std::vector<ggml_fp16_t> pcmask(static_cast<size_t>(enc.enc_bucket) * static_cast<size_t>(G * prompt_n), ninf);

            for (int g = 0; g < G; ++g) {
                const int ei       = greedy_enc[static_cast<size_t>(g)];
                const int kv_base  = kv_base_by_enc[static_cast<size_t>(ei)];
                const int enc_off  = ei * enc.H3;
                const int li       = enc.L3[static_cast<size_t>(ei)];
                const auto prompt  = build_prompt_tokens(chunks[valid_idx[static_cast<size_t>(ei)]].opts);
                for (int k = 0; k < prompt_n; ++k) {
                    const size_t r_idx = static_cast<size_t>(g * prompt_n + k);
                    ptok[r_idx]  = prompt[static_cast<size_t>(k)];
                    ppos[r_idx]  = k;
                    pslot[r_idx] = static_cast<int64_t>(kv_base + k);
                    ggml_fp16_t * srow = psmask.data() + r_idx * static_cast<size_t>(kv_win);
                    for (int c = 0; c <= k; ++c) srow[kv_base + c] = z0;
                    ggml_fp16_t * crow = pcmask.data() + r_idx * static_cast<size_t>(enc.enc_bucket);
                    for (int c = 0; c < li; ++c) crow[enc_off + c] = z0;
                }
            }

            ggml_backend_tensor_set(dec_batch_prefill_cache.t_tok, ptok.data(), 0, ptok.size() * sizeof(int32_t));
            ggml_backend_tensor_set(dec_batch_prefill_cache.t_pos, ppos.data(), 0, ppos.size() * sizeof(int32_t));
            ggml_backend_tensor_set(dec_batch_prefill_cache.t_slot, pslot.data(), 0, pslot.size() * sizeof(int64_t));
            ggml_backend_tensor_set(dec_batch_prefill_cache.t_smask, psmask.data(), 0, psmask.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(dec_batch_prefill_cache.t_cmask, pcmask.data(), 0, pcmask.size() * sizeof(ggml_fp16_t));
            dec_batch_prefill_cache.last_L3 = -1;

            if (ggml_backend_graph_compute(backend, dec_batch_prefill_cache.gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("CohereAsrModel: batched prefill graph_compute failed");
            }

            std::vector<int32_t> cur_tok(static_cast<size_t>(G), 0);
            std::vector<float>   cur_prob(static_cast<size_t>(G), 1.0f);
            ggml_backend_tensor_get(dec_batch_prefill_cache.t_best, cur_tok.data(), 0, cur_tok.size() * sizeof(int32_t));
            ggml_backend_tensor_get(dec_batch_prefill_cache.t_prob, cur_prob.data(), 0, cur_prob.size() * sizeof(float));

            std::vector<int> cur_pos(static_cast<size_t>(G), prompt_n);
            std::vector<int> active;
            active.reserve(static_cast<size_t>(G));
            for (int g = 0; g < G; ++g) {
                const int ei      = greedy_enc[static_cast<size_t>(g)];
                const int kv_base = kv_base_by_enc[static_cast<size_t>(ei)];
                if (cur_tok[static_cast<size_t>(g)] != cfg.tok_eos) {
                    gen_tokens_all[static_cast<size_t>(ei)].push_back(cur_tok[static_cast<size_t>(g)]);
                    const double p_c = std::max(1e-12, static_cast<double>(cur_prob[static_cast<size_t>(g)]));
                    sum_lp_all[static_cast<size_t>(ei)] += std::log(p_c);
                    sum_p_all[static_cast<size_t>(ei)]  += p_c;
                    if (1 < max_new_v[static_cast<size_t>(ei)] && kv_base + cur_pos[static_cast<size_t>(g)] < kv_win) {
                        active.push_back(g);
                    }
                }
            }

            int  prev_A      = -1;
            bool cmask_dirty = true;
            std::vector<int32_t>     step_tok;
            std::vector<int32_t>     step_pos;
            std::vector<int64_t>     step_slot;
            std::vector<ggml_fp16_t> smask;
            std::vector<ggml_fp16_t> cmask;
            std::vector<int32_t>     next_toks;
            std::vector<float>       next_probs;
            std::vector<int>         next_active;

            while (!active.empty()) {
                const int A = static_cast<int>(active.size());
                auto & cg = dec_batch_greedy_cache[static_cast<size_t>(A)];
                ensure_dec_graph(cg, A, enc.enc_bucket, kv_win, /*want_logits=*/false, /*last_only=*/false, /*stride_out=*/0);

                step_tok.resize(static_cast<size_t>(A));
                step_pos.resize(static_cast<size_t>(A));
                step_slot.resize(static_cast<size_t>(A));
                smask.assign(static_cast<size_t>(kv_win) * static_cast<size_t>(A), ninf);

                const bool upload_cmask = (cmask_dirty || prev_A != A);
                if (upload_cmask) {
                    cmask.assign(static_cast<size_t>(enc.enc_bucket) * static_cast<size_t>(A), ninf);
                }

                for (int ai = 0; ai < A; ++ai) {
                    const int g       = active[static_cast<size_t>(ai)];
                    const int ei      = greedy_enc[static_cast<size_t>(g)];
                    const int kv_base = kv_base_by_enc[static_cast<size_t>(ei)];
                    const int pos_i   = cur_pos[static_cast<size_t>(g)];
                    const int slot_i  = kv_base + pos_i;
                    step_tok[static_cast<size_t>(ai)]  = cur_tok[static_cast<size_t>(g)];
                    step_pos[static_cast<size_t>(ai)]  = pos_i;
                    step_slot[static_cast<size_t>(ai)] = static_cast<int64_t>(slot_i);

                    ggml_fp16_t * srow = smask.data() + static_cast<size_t>(ai) * static_cast<size_t>(kv_win);
                    for (int c = kv_base; c <= slot_i; ++c) srow[c] = z0;

                    if (upload_cmask) {
                        const int enc_off = ei * enc.H3;
                        const int li      = enc.L3[static_cast<size_t>(ei)];
                        ggml_fp16_t * crow = cmask.data() + static_cast<size_t>(ai) * static_cast<size_t>(enc.enc_bucket);
                        for (int c = 0; c < li; ++c) crow[enc_off + c] = z0;
                    }
                }

                ggml_backend_tensor_set(cg.t_tok, step_tok.data(), 0, step_tok.size() * sizeof(int32_t));
                ggml_backend_tensor_set(cg.t_pos, step_pos.data(), 0, step_pos.size() * sizeof(int32_t));
                ggml_backend_tensor_set(cg.t_slot, step_slot.data(), 0, step_slot.size() * sizeof(int64_t));
                ggml_backend_tensor_set(cg.t_smask, smask.data(), 0, smask.size() * sizeof(ggml_fp16_t));
                if (upload_cmask) {
                    ggml_backend_tensor_set(cg.t_cmask, cmask.data(), 0, cmask.size() * sizeof(ggml_fp16_t));
                    cg.last_L3  = -1;
                    cmask_dirty = false;
                    prev_A      = A;
                }

                if (ggml_backend_graph_compute(backend, cg.gf) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("CohereAsrModel: batched greedy step failed");
                }

                next_toks.resize(static_cast<size_t>(A));
                next_probs.resize(static_cast<size_t>(A));
                ggml_backend_tensor_get(cg.t_best, next_toks.data(), 0, next_toks.size() * sizeof(int32_t));
                ggml_backend_tensor_get(cg.t_prob, next_probs.data(), 0, next_probs.size() * sizeof(float));

                next_active.clear();
                for (int ai = 0; ai < A; ++ai) {
                    const int g       = active[static_cast<size_t>(ai)];
                    const int ei      = greedy_enc[static_cast<size_t>(g)];
                    const int kv_base = kv_base_by_enc[static_cast<size_t>(ei)];
                    cur_pos[static_cast<size_t>(g)] += 1;
                    const int32_t nt = next_toks[static_cast<size_t>(ai)];
                    const float   np = next_probs[static_cast<size_t>(ai)];
                    if (nt == cfg.tok_eos) {
                        continue;
                    }
                    gen_tokens_all[static_cast<size_t>(ei)].push_back(nt);
                    const double p_c = std::max(1e-12, static_cast<double>(np));
                    sum_lp_all[static_cast<size_t>(ei)] += std::log(p_c);
                    sum_p_all[static_cast<size_t>(ei)]  += p_c;
                    cur_tok[static_cast<size_t>(g)] = nt;
                    if (static_cast<int>(gen_tokens_all[static_cast<size_t>(ei)].size()) < max_new_v[static_cast<size_t>(ei)] &&
                        kv_base + cur_pos[static_cast<size_t>(g)] < kv_win) {
                        next_active.push_back(g);
                    }
                }
                if (next_active.size() != active.size()) cmask_dirty = true;
                active.swap(next_active);
            }
        }
        const double greedy_decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
        for (int g = 0; g < G; ++g) {
            const int ei = greedy_enc[static_cast<size_t>(g)];
            results[valid_idx[static_cast<size_t>(ei)]].decode_ms = greedy_decode_ms / static_cast<double>(G);
        }

        // 5. Any beam/hotword clips in the batch decode directly off precomputed batched cross-KV (0 extra encodes!)
        if (!beam_enc.empty()) {
            const int V = static_cast<int>(cfg.dec_vocab_size);
            const std::vector<int32_t> prompt_pos  = {0, 1, 2, 3, 4, 5};
            const std::vector<int64_t> prompt_slot = {0, 1, 2, 3, 4, 5};
            std::vector<ggml_fp16_t> pmask(static_cast<size_t>(kv_win) * static_cast<size_t>(prompt_n), ninf);
            for (int r = 0; r < prompt_n; ++r) {
                ggml_fp16_t * row = pmask.data() + static_cast<size_t>(r) * static_cast<size_t>(kv_win);
                for (int c = 0; c <= r; ++c) row[c] = z0;
            }
            for (int ei : beam_enc) {
                const auto tb0 = Clock::now();
                const auto & ch     = chunks[valid_idx[static_cast<size_t>(ei)]];
                const auto   prompt = build_prompt_tokens(ch.opts);
                const int    enc_off = ei * enc.H3;
                const int    li      = enc.L3[static_cast<size_t>(ei)];

                ensure_dec_graph(dec_prefill_cache, prompt_n, enc.enc_bucket, kv_win, /*want_logits=*/true, /*last_only=*/true);
                set_cmask_slice(dec_prefill_cache, enc_off, li);
                ggml_backend_tensor_set(dec_prefill_cache.t_tok, prompt.data(), 0, prompt.size() * sizeof(int32_t));
                ggml_backend_tensor_set(dec_prefill_cache.t_pos, prompt_pos.data(), 0, prompt_pos.size() * sizeof(int32_t));
                ggml_backend_tensor_set(dec_prefill_cache.t_slot, prompt_slot.data(), 0, prompt_slot.size() * sizeof(int64_t));
                ggml_backend_tensor_set(dec_prefill_cache.t_smask, pmask.data(), 0, pmask.size() * sizeof(ggml_fp16_t));
                if (ggml_backend_graph_compute(backend, dec_prefill_cache.gf) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("CohereAsrModel: batched beam prefill failed");
                }
                std::vector<float> init_logits(static_cast<size_t>(V));
                ggml_backend_tensor_get(dec_prefill_cache.t_logit, init_logits.data(), 0, init_logits.size() * sizeof(float));
                run_beam_from_logits(
                    prompt, enc_off, li, enc.enc_bucket, kv_win,
                    beam_w_v[static_cast<size_t>(ei)], max_new_v[static_cast<size_t>(ei)], ch.opts,
                    std::move(init_logits),
                    gen_tokens_all[static_cast<size_t>(ei)],
                    sum_lp_all[static_cast<size_t>(ei)],
                    sum_p_all[static_cast<size_t>(ei)]);
                results[valid_idx[static_cast<size_t>(ei)]].decode_ms =
                    std::chrono::duration<double, std::milli>(Clock::now() - tb0).count();
            }
        }

        // 6. Decode text + optional phonetic snap + optional 10 ms word alignment
        for (int ei = 0; ei < M; ++ei) {
            const size_t oi = valid_idx[static_cast<size_t>(ei)];
            auto & r        = results[oi];
            const auto & ch = chunks[oi];
            r.tokens = std::move(gen_tokens_all[static_cast<size_t>(ei)]);
            r.text   = vocab.decode(r.tokens);
            if (ch.opts.phonetic_snap && !hotword_phrases.empty() && !r.text.empty()) {
                r.text = apply_phonetic_keyterm_snap(r.text, hotword_phrases);
            }
            if (!r.tokens.empty()) {
                r.avg_logprob = static_cast<float>(sum_lp_all[static_cast<size_t>(ei)] / static_cast<double>(r.tokens.size()));
                r.avg_prob    = static_cast<float>(sum_p_all[static_cast<size_t>(ei)] / static_cast<double>(r.tokens.size()));
            }
            if (ch.opts.word_timestamps && cfg.has_align && !r.text.empty() &&
                static_cast<size_t>(ei) < enc.tap_ctc.size() && static_cast<size_t>(ei) < enc.tap_wb.size()) {
                const auto ta0 = Clock::now();
                tap_ctc_h = std::move(enc.tap_ctc[static_cast<size_t>(ei)]);
                tap_wb_h  = std::move(enc.tap_wb[static_cast<size_t>(ei)]);
                r.words = run_word_alignment(
                    r.text, mels[static_cast<size_t>(ei)], L0s[static_cast<size_t>(ei)],
                    enc.L3[static_cast<size_t>(ei)], ch.time_offset_s);
                r.align_ms = std::chrono::duration<double, std::milli>(Clock::now() - ta0).count();
            }
            r.total_ms = r.mel_ms + r.encode_ms + r.decode_ms + r.align_ms;
        }
        return results;
    }

    std::vector<std::pair<int, int>> resolve_align_heads(const CohereAsrStreamOptions & opts) const {
        if (!opts.align_heads.empty()) {
            std::vector<std::pair<int, int>> valid;
            for (const auto & lh : opts.align_heads) {
                if (lh.first >= 0 && lh.first < static_cast<int>(cfg.dec_n_layers) &&
                    lh.second >= 0 && lh.second < static_cast<int>(cfg.dec_n_heads)) {
                    valid.push_back(lh);
                }
            }
            if (!valid.empty()) return valid;
        }
        return CohereAsrModel::default_align_heads_for_config(cfg.dec_n_layers, cfg.dec_n_heads);
    }

    std::string stream_join_text(const CohereAsrStreamState & st) const {
        const std::string tail = CohereAsrModel::trim_incomplete_utf8(vocab.decode(st.committed_toks));
        std::string out;
        for (const auto & seg : st.done_segments) {
            if (seg.empty()) continue;
            if (!out.empty()) out.push_back(' ');
            out += seg;
        }
        if (!tail.empty()) {
            if (!out.empty()) out.push_back(' ');
            out += tail;
        }
        return out;
    }

    void stream_slide_window(CohereAsrStreamState & st) {
        const double sr_d    = static_cast<double>(cfg.sample_rate);
        const double frame_s = static_cast<double>(cfg.hop_length * cfg.enc_sub_factor) / sr_d; // 0.08 s
        const double dur_s   = static_cast<double>(st.audio_16k.size()) / sr_d;

        int last_ws = -1;
        for (int i = static_cast<int>(st.committed_toks.size()) - 1; i >= 0; --i) {
            if (vocab.is_word_start(st.committed_toks[static_cast<size_t>(i)])) {
                last_ws = i;
                break;
            }
        }

        double cut_s = 0.0;
        std::vector<int32_t> keep_toks;
        std::vector<int>     keep_frames;
        if (last_ws > 0) {
            cut_s = std::max(0.0, static_cast<double>(st.committed_frames[static_cast<size_t>(last_ws)]) * frame_s - 0.32);
            const std::string done = CohereAsrModel::trim_incomplete_utf8(
                vocab.decode(std::span<const int32_t>(st.committed_toks.data(), static_cast<size_t>(last_ws))));
            if (!done.empty()) st.done_segments.push_back(done);
            keep_toks.assign(st.committed_toks.begin() + last_ws, st.committed_toks.end());
            keep_frames.assign(st.committed_frames.begin() + last_ws, st.committed_frames.end());
        } else if (!st.committed_toks.empty()) {
            cut_s = static_cast<double>(st.committed_frames.back() + 1) * frame_s;
            const std::string done = CohereAsrModel::trim_incomplete_utf8(vocab.decode(st.committed_toks));
            if (!done.empty()) st.done_segments.push_back(done);
        } else {
            cut_s = std::max(0.0, dur_s - 5.0);
        }

        // Defensive progress guard: if cut_s failed to free >= 1.0 s on a full window (>32 s),
        // evict down to the trailing 5 s so we never exceed Cohere's 35 s encoder cap.
        if (dur_s > 32.0 && cut_s < 1.0) {
            if (!keep_toks.empty()) {
                const std::string done = CohereAsrModel::trim_incomplete_utf8(vocab.decode(keep_toks));
                if (!done.empty()) st.done_segments.push_back(done);
                keep_toks.clear();
                keep_frames.clear();
            }
            cut_s = std::max(0.0, dur_s - 5.0);
        }

        const size_t n_drop = std::min(st.audio_16k.size(),
                                       static_cast<size_t>(std::max(0.0, std::floor(cut_s * sr_d))));
        if (n_drop > 0) {
            st.audio_16k.erase(st.audio_16k.begin(), st.audio_16k.begin() + static_cast<ptrdiff_t>(n_drop));
            st.dropped_samples += static_cast<uint64_t>(n_drop);
        }
        const int shift = static_cast<int>(std::lround((static_cast<double>(n_drop) / sr_d) / frame_s));
        for (int & f : keep_frames) f = std::max(0, f - shift);
        st.committed_toks   = std::move(keep_toks);
        st.committed_frames = std::move(keep_frames);
        ++st.window_slides;
    }

    CohereAsrStreamUpdate stream_run_step(CohereAsrStreamState & st, bool is_final) {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        const double sr_d    = static_cast<double>(cfg.sample_rate);
        const double frame_s = static_cast<double>(cfg.hop_length * cfg.enc_sub_factor) / sr_d; // 0.08 s
        const double dur_s   = static_cast<double>(st.audio_16k.size()) / sr_d;

        CohereAsrStreamUpdate upd;
        upd.audio_time_s  = static_cast<double>(st.dropped_samples + static_cast<uint64_t>(st.audio_16k.size())) / sr_d;
        upd.is_final      = is_final;
        upd.window_slides = st.window_slides;

        if (st.audio_16k.size() < 320u) {
            upd.text             = st.shown_text;
            upd.total_compute_ms = st.total_compute_ms;
            if (st.scored_tokens > 0) {
                upd.avg_logprob = static_cast<float>(st.sum_logprob / static_cast<double>(st.scored_tokens));
                upd.avg_prob    = static_cast<float>(st.sum_prob / static_cast<double>(st.scored_tokens));
            }
            return upd;
        }

        // 1. Optional trailing zero-silence padding on non-final steps (eliminates Conformer right-edge corruption)
        const bool use_pad = (!is_final && st.opts.pad_s > 0.0f);
        std::vector<float> padded;
        std::span<const float> enc_audio = st.audio_16k;
        if (use_pad) {
            const size_t pad_n = static_cast<size_t>(std::lround(static_cast<double>(st.opts.pad_s) * sr_d));
            if (pad_n > 0) {
                padded.assign(st.audio_16k.size() + pad_n, 0.0f);
                std::memcpy(padded.data(), st.audio_16k.data(), st.audio_16k.size() * sizeof(float));
                enc_audio = padded;
            }
        }

        std::vector<float> mel;
        int H0 = 0, L0 = 0;
        extract_mel(enc_audio, mel, H0, L0);
        if (L0 <= 0) {
            upd.text             = st.shown_text;
            upd.total_compute_ms = st.total_compute_ms;
            return upd;
        }

        // 2. Build forced prefix feed = prompt + committed_toks and compute generation budget
        CohereAsrDecodeOptions dopts;
        dopts.language    = st.opts.language;
        dopts.clean_mode  = st.opts.clean_mode;
        dopts.punctuation = st.opts.punctuation;
        const auto prompt = build_prompt_tokens(dopts);

        std::vector<int32_t> feed;
        feed.reserve(prompt.size() + st.committed_toks.size());
        feed.insert(feed.end(), prompt.begin(), prompt.end());
        feed.insert(feed.end(), st.committed_toks.begin(), st.committed_toks.end());

        const int budget   = std::max(0, static_cast<int>(15.0 * dur_s) + 10 - static_cast<int>(st.committed_toks.size()));
        const int step_cap = (st.opts.max_toks_per_step > 0)
                                 ? st.opts.max_toks_per_step
                                 : std::max(1, static_cast<int>(10.0 * static_cast<double>(std::max(0.1f, st.opts.step_s))));
        const int max_new  = is_final ? budget : std::min(budget, step_cap);

        const int M     = static_cast<int>(feed.size()); // >= 6
        const int pre_n = M - 1;                         // >= 5
        int B_pre = 8;
        while (B_pre < pre_n) B_pre *= 2;
        const int need_kv = std::max(B_pre, M + std::max(1, max_new)) + 32;

        // 3. Encode window (populates k_cross / v_cross on GPU/CPU)
        const auto [H3, L3]  = run_encoder(mel, H0, L0, /*need_align=*/false, need_kv);
        const int enc_bucket = std::max(64, ((H3 + 31) / 32) * 32);
        const int kv_win     = kv_max_dec_T;
        last_enc_L3     = L3;
        last_enc_bucket = enc_bucket;
        last_prompt     = prompt;
        const auto t1 = Clock::now();
        upd.encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Stop-rule horizon uses REAL unpadded audio frames (while softmax attends over all L3 padded frames)
        const int n_real_frames = use_pad
            ? std::min(L3, static_cast<int>(std::lround(dur_s / frame_s)))
            : L3;
        const int thr_frames  = std::max(0, static_cast<int>(std::lround(static_cast<double>(st.opts.threshold_s) / frame_s)));
        const int sink_frames = std::max(0, static_cast<int>(std::lround(static_cast<double>(st.opts.sink_s) / frame_s)));
        const auto req_heads  = resolve_align_heads(st.opts);

        const ggml_fp16_t z0   = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);

        std::vector<int32_t> new_toks;
        std::vector<int>     new_frames;

        if (max_new > 0 && M <= kv_win) {
            // 4a. Prefill feed[0 .. pre_n - 1] in one static-bucketed graph (pure FlashAttention, zero extra matmul!)
            ensure_dec_graph(dec_stream_prefill_cache, B_pre, enc_bucket, kv_win,
                             /*want_logits=*/false, /*last_only=*/true, /*stride_out=*/0, /*align_heads=*/{});
            update_cmask_if_needed(dec_stream_prefill_cache, L3);
            {
                std::vector<int32_t> ptoks(static_cast<size_t>(B_pre), cfg.tok_eos);
                std::vector<int32_t> ppos(static_cast<size_t>(B_pre), 0);
                std::vector<int64_t> pslot(static_cast<size_t>(B_pre), 0);
                for (int i = 0; i < pre_n; ++i) ptoks[static_cast<size_t>(i)] = feed[static_cast<size_t>(i)];
                for (int i = 0; i < B_pre; ++i) {
                    ppos[static_cast<size_t>(i)]  = i;
                    pslot[static_cast<size_t>(i)] = i;
                }
                std::vector<ggml_fp16_t> pmask(static_cast<size_t>(kv_win) * static_cast<size_t>(B_pre), ninf);
                for (int r = 0; r < B_pre; ++r) {
                    ggml_fp16_t * row = pmask.data() + static_cast<size_t>(r) * static_cast<size_t>(kv_win);
                    for (int c = 0; c <= r; ++c) row[c] = z0;
                }
                ggml_backend_tensor_set(dec_stream_prefill_cache.t_tok,   ptoks.data(), 0, ptoks.size() * sizeof(int32_t));
                ggml_backend_tensor_set(dec_stream_prefill_cache.t_pos,   ppos.data(),  0, ppos.size() * sizeof(int32_t));
                ggml_backend_tensor_set(dec_stream_prefill_cache.t_slot,  pslot.data(), 0, pslot.size() * sizeof(int64_t));
                ggml_backend_tensor_set(dec_stream_prefill_cache.t_smask, pmask.data(), 0, pmask.size() * sizeof(ggml_fp16_t));
                if (ggml_backend_graph_compute(backend, dec_stream_prefill_cache.gf) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("CohereAsrModel: streaming prefix prefill failed");
                }
            }

            // 4b. Static-shape B=1 AlignAtt greedy continuation starting from feed[M - 1]
            ensure_dec_graph(dec_align_greedy_cache, 1, enc_bucket, kv_win,
                             /*want_logits=*/false, /*last_only=*/true, /*stride_out=*/0, req_heads);
            update_cmask_if_needed(dec_align_greedy_cache, L3);
            std::vector<ggml_fp16_t> sm(static_cast<size_t>(kv_win), ninf);
            for (int c = 0; c < pre_n; ++c) sm[static_cast<size_t>(c)] = z0;

            std::vector<float> att_buf(static_cast<size_t>(enc_bucket), 0.0f);
            int     cur_slot = pre_n;
            int32_t feed_tok = feed[static_cast<size_t>(M - 1)];

            for (int step = 0; step < max_new && cur_slot < kv_win; ++step) {
                sm[static_cast<size_t>(cur_slot)] = z0;
                const int32_t pos_i  = cur_slot;
                const int64_t slot_i = static_cast<int64_t>(cur_slot);
                ggml_backend_tensor_set(dec_align_greedy_cache.t_tok,   &feed_tok, 0, sizeof(int32_t));
                ggml_backend_tensor_set(dec_align_greedy_cache.t_pos,   &pos_i,    0, sizeof(int32_t));
                ggml_backend_tensor_set(dec_align_greedy_cache.t_slot,  &slot_i,   0, sizeof(int64_t));
                ggml_backend_tensor_set(dec_align_greedy_cache.t_smask, sm.data(), 0, sm.size() * sizeof(ggml_fp16_t));
                if (ggml_backend_graph_compute(backend, dec_align_greedy_cache.gf) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("CohereAsrModel: streaming AlignAtt step failed");
                }
                int32_t next_tok = cfg.tok_eos;
                float   prob     = 1.0f;
                ggml_backend_tensor_get(dec_align_greedy_cache.t_best, &next_tok, 0, sizeof(int32_t));
                ggml_backend_tensor_get(dec_align_greedy_cache.t_prob, &prob,     0, sizeof(float));
                if (next_tok == cfg.tok_eos) break;

                int most = 0;
                if (dec_align_greedy_cache.t_align_att) {
                    ggml_backend_tensor_get(dec_align_greedy_cache.t_align_att, att_buf.data(), 0,
                                            static_cast<size_t>(enc_bucket) * sizeof(float));
                    float att_sum = 0.0f;
                    for (int k = 0; k < L3; ++k) att_sum += att_buf[static_cast<size_t>(k)];
                    st.last_att_sum = att_sum;
                    const int sink = (L3 > sink_frames) ? sink_frames : (L3 / 2);
                    most = std::clamp(sink, 0, std::max(0, L3 - 1));
                    float best_a = att_buf[static_cast<size_t>(most)];
                    for (int k = most + 1; k < L3; ++k) {
                        if (att_buf[static_cast<size_t>(k)] > best_a) {
                            best_a = att_buf[static_cast<size_t>(k)];
                            most = k;
                        }
                    }
                    st.last_att_frame = most;
                }

                if (!is_final && n_real_frames - (most + 1) < thr_frames) {
                    break;
                }
                new_toks.push_back(next_tok);
                new_frames.push_back(most);
                const double p_clamped = std::max(1e-12, static_cast<double>(prob));
                st.sum_logprob += std::log(p_clamped);
                st.sum_prob    += p_clamped;
                ++st.scored_tokens;
                feed_tok = next_tok;
                ++cur_slot;
            }
        }

        st.committed_toks.insert(st.committed_toks.end(), new_toks.begin(), new_toks.end());
        st.committed_frames.insert(st.committed_frames.end(), new_frames.begin(), new_frames.end());

        const auto t2 = Clock::now();
        upd.decode_ms  = std::chrono::duration<double, std::milli>(t2 - t1).count();
        upd.compute_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
        st.total_compute_ms += upd.compute_ms;
        upd.total_compute_ms = st.total_compute_ms;
        upd.new_tokens       = static_cast<int>(new_toks.size());

        std::string text = stream_join_text(st);
        if (is_final && st.opts.phonetic_snap && !hotword_phrases.empty() && !text.empty()) {
            text = apply_phonetic_keyterm_snap(text, hotword_phrases);
        }
        if (!is_final && text.rfind(st.shown_text, 0) != 0) {
            // Byte fallback tokens can transiently adjust before a multi-byte char completes; keep shown monotonic.
            text = st.shown_text;
        }
        upd.new_text = (text.rfind(st.shown_text, 0) == 0) ? text.substr(st.shown_text.size()) : text;
        st.shown_text = text;
        upd.text      = std::move(text);
        if (st.scored_tokens > 0) {
            upd.avg_logprob = static_cast<float>(st.sum_logprob / static_cast<double>(st.scored_tokens));
            upd.avg_prob    = static_cast<float>(st.sum_prob / static_cast<double>(st.scored_tokens));
        }
        return upd;
    }
};

// ============================================================================
// Public API
// ============================================================================

CohereAsrModel::CohereAsrModel() : impl_(std::make_unique<Impl>()) {}
CohereAsrModel::~CohereAsrModel() = default;
CohereAsrModel::CohereAsrModel(CohereAsrModel &&) noexcept = default;
CohereAsrModel & CohereAsrModel::operator=(CohereAsrModel &&) noexcept = default;

bool CohereAsrModel::is_cohere_asr_gguf(const std::string & gguf_path) {
    gguf_init_params gp{/*no_alloc=*/true, /*ctx=*/nullptr};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx) return false;
    const int64_t kid = gguf_find_key(gctx, "general.architecture");
    const bool ok = (kid >= 0 && std::string(gguf_get_val_str(gctx, kid)) == "cohere_asr_v2");
    gguf_free(gctx);
    return ok;
}

bool CohereAsrModel::load(const std::string & gguf_path, CohereAsrLoadOptions opts, std::string * err) {
    impl_->clear();

    ggml_context * ctx_meta = nullptr;
    gguf_init_params gp{/*no_alloc=*/true, &ctx_meta};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx || !ctx_meta) {
        if (err) *err = "Failed to open Cohere ASR GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        if (ctx_meta) ggml_free(ctx_meta);
        return false;
    }

    const int64_t ak = gguf_find_key(gctx, "general.architecture");
    if (ak < 0 || std::string(gguf_get_val_str(gctx, ak)) != "cohere_asr_v2") {
        if (err) *err = "Not a cohere_asr_v2 GGUF: " + gguf_path;
        gguf_free(gctx);
        ggml_free(ctx_meta);
        return false;
    }

    auto & c = impl_->cfg;
    c.sample_rate      = get_u32_kv(gctx, "cohere_asr.sample_rate", 16000);
    c.n_mels           = get_u32_kv(gctx, "cohere_asr.n_mels", 128);
    c.n_fft            = get_u32_kv(gctx, "cohere_asr.n_fft", 512);
    c.win_length       = get_u32_kv(gctx, "cohere_asr.win_length", 400);
    c.hop_length       = get_u32_kv(gctx, "cohere_asr.hop_length", 160);
    c.preemphasis      = get_f32_kv(gctx, "cohere_asr.preemphasis", 0.97f);
    c.max_audio_clip_s = get_f32_kv(gctx, "cohere_asr.max_audio_clip_s", 35.0f);
    c.overlap_chunk_s  = get_f32_kv(gctx, "cohere_asr.overlap_chunk_s", 5.0f);

    c.enc_d_model      = get_u32_kv(gctx, "cohere_asr.enc_d_model", 768);
    c.enc_n_layers     = get_u32_kv(gctx, "cohere_asr.enc_n_layers", 24);
    c.enc_n_heads      = get_u32_kv(gctx, "cohere_asr.enc_n_heads", 8);
    c.enc_head_dim     = get_u32_kv(gctx, "cohere_asr.enc_head_dim", c.enc_d_model / c.enc_n_heads);
    c.enc_ffn_dim      = get_u32_kv(gctx, "cohere_asr.enc_ffn_dim", 2304);
    c.enc_conv_kernel  = get_u32_kv(gctx, "cohere_asr.enc_conv_kernel", 9);
    c.enc_sub_factor   = get_u32_kv(gctx, "cohere_asr.enc_sub_factor", 8);
    c.enc_sub_channels = get_u32_kv(gctx, "cohere_asr.enc_sub_channels", 256);
    c.enc_rms_eps      = get_f32_kv(gctx, "cohere_asr.enc_rms_eps", 2.44140625e-10f);
    c.enc_rope_theta   = get_f32_kv(gctx, "cohere_asr.enc_rope_theta", 10000.0f);

    c.dec_d_model      = get_u32_kv(gctx, "cohere_asr.dec_d_model", 1024);
    c.dec_n_layers     = get_u32_kv(gctx, "cohere_asr.dec_n_layers", 4);
    c.dec_n_heads      = get_u32_kv(gctx, "cohere_asr.dec_n_heads", 8);
    c.dec_n_kv_heads   = get_u32_kv(gctx, "cohere_asr.dec_n_kv_heads", 4);
    c.dec_head_dim     = get_u32_kv(gctx, "cohere_asr.dec_head_dim", 128);
    c.dec_ffn_dim      = get_u32_kv(gctx, "cohere_asr.dec_ffn_dim", 3072);
    c.dec_vocab_size   = get_u32_kv(gctx, "cohere_asr.dec_vocab_size", 16384);
    c.dec_max_pos      = get_u32_kv(gctx, "cohere_asr.dec_max_pos", 4096);
    c.dec_rms_eps      = get_f32_kv(gctx, "cohere_asr.dec_rms_eps", 2.44140625e-10f);
    c.dec_rope_theta   = get_f32_kv(gctx, "cohere_asr.dec_rope_theta", 10000.0f);

    c.tok_bos       = static_cast<int32_t>(get_u32_kv(gctx, "cohere_asr.tok_bos", 4));
    c.tok_eos       = static_cast<int32_t>(get_u32_kv(gctx, "cohere_asr.tok_eos", 3));
    c.tok_pad       = static_cast<int32_t>(get_u32_kv(gctx, "cohere_asr.tok_pad", 2));
    c.tok_dec_start = static_cast<int32_t>(get_u32_kv(gctx, "cohere_asr.tok_dec_start", 13764));
    c.tok_soc       = static_cast<int32_t>(get_u32_kv(gctx, "cohere_asr.tok_soc", 7));
    c.tok_pnc       = static_cast<int32_t>(get_u32_kv(gctx, "cohere_asr.tok_pnc", 5));
    c.tok_nopnc     = static_cast<int32_t>(get_u32_kv(gctx, "cohere_asr.tok_nopnc", 6));
    c.tok_verbatim  = static_cast<int32_t>(get_u32_kv(gctx, "cohere_asr.tok_verbatim", 221));
    c.tok_clean     = static_cast<int32_t>(get_u32_kv(gctx, "cohere_asr.tok_clean", 222));
    c.tok_unklang   = static_cast<int32_t>(get_u32_kv(gctx, "cohere_asr.tok_unklang", 21));

    c.lang_to_id.clear();
    const int64_t lck = gguf_find_key(gctx, "cohere_asr.lang_codes");
    const int64_t lik = gguf_find_key(gctx, "cohere_asr.lang_ids");
    if (lck >= 0 && lik >= 0) {
        const size_t n   = std::min(gguf_get_arr_n(gctx, lck), gguf_get_arr_n(gctx, lik));
        const auto * ids = static_cast<const uint32_t *>(gguf_get_arr_data(gctx, lik));
        for (size_t i = 0; i < n; ++i) c.lang_to_id[gguf_get_arr_str(gctx, lck, i)] = static_cast<int32_t>(ids[i]);
    }
    impl_->vocab.load(gctx, "tokenizer.ggml.tokens", "tokenizer.ggml.merges");

    c.has_align = get_bool_kv(gctx, "cohere_asr.has_align", false);
    if (c.has_align) {
        c.align_ctc_layer = get_u32_kv(gctx, "cohere_asr.align_ctc_layer", 8);
        c.align_wb_layer  = get_u32_kv(gctx, "cohere_asr.align_wb_layer", 18);
        c.align_ctc_vocab = get_u32_kv(gctx, "cohere_asr.align_ctc_vocab", 14965);
        c.align_wb_hidden = get_u32_kv(gctx, "cohere_asr.align_wb_hidden", 256);
        c.align_wb_kernel = get_u32_kv(gctx, "cohere_asr.align_wb_kernel", 5);
        c.align_blank_id  = static_cast<int32_t>(get_u32_kv(gctx, "cohere_asr.align_blank_id", 14964));
        const int64_t dk  = gguf_find_key(gctx, "cohere_asr.align_wb_dilations");
        if (dk >= 0) {
            const size_t n  = gguf_get_arr_n(gctx, dk);
            const auto * dv = static_cast<const uint32_t *>(gguf_get_arr_data(gctx, dk));
            c.align_wb_dilations.assign(dv, dv + n);
        }
        impl_->align_vocab.load(gctx, "cohere_asr.align_tokens", "cohere_asr.align_merges");
    }

    impl_->hann_win.resize(c.win_length);
    for (uint32_t i = 0; i < c.win_length; ++i) {
        impl_->hann_win[i] = static_cast<float>(
            0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(c.win_length - 1))));
    }

    if (opts.shared_backend) {
        impl_->backend      = static_cast<ggml_backend_t>(opts.shared_backend);
        impl_->owns_backend = false;
        impl_->backend_name = ggml_backend_name(impl_->backend);
    } else {
        if (opts.use_vulkan) {
#ifdef LLAMA_VOICE_USE_CUDA
            if (!impl_->backend) impl_->backend = ggml_backend_cuda_init(opts.gpu_device);
#endif
#ifdef LLAMA_VOICE_USE_VULKAN
            if (!impl_->backend) impl_->backend = ggml_backend_vk_init(static_cast<size_t>(opts.gpu_device));
#endif
#ifdef LLAMA_VOICE_USE_METAL
            if (!impl_->backend) impl_->backend = ggml_backend_metal_init();
#endif
        }
        if (!impl_->backend) {
            impl_->backend = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(impl_->backend, std::max(1, opts.cpu_threads));
        }
        impl_->owns_backend = true;
        impl_->backend_name = ggml_backend_name(impl_->backend);
    }

    if (opts.shared_allocr) {
        impl_->allocr      = static_cast<ggml_gallocr_t>(opts.shared_allocr);
        impl_->owns_allocr = false;
    } else {
        impl_->allocr      = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
        impl_->owns_allocr = true;
    }

    // Zero-extra-VRAM load-time weight fusion plan!
    struct FusedGroup {
        std::string              name;
        std::vector<std::string> src_names;
        bool                     is_1d = false;
        ggml_tensor *            dst   = nullptr;
    };
    std::unordered_map<std::string, bool> skipped;
    std::vector<FusedGroup> fused_groups;
    skipped["mel_filters"] = true; // Host-only!

    for (uint32_t i = 0; i < c.enc_n_layers; ++i) {
        const std::string p = "enc." + std::to_string(i) + ".";
        // Fuse Q/K/V -> att_qkv.w
        skipped[p + "att_q.w"] = skipped[p + "att_k.w"] = skipped[p + "att_v.w"] = true;
        fused_groups.push_back({p + "att_qkv.w", {p + "att_q.w", p + "att_k.w", p + "att_v.w"}, false, nullptr});
        // Fuse FFN1 gate+up -> ff1_gu.{w,b}
        skipped[p + "ff1_gate.w"] = skipped[p + "ff1_up.w"] = true;
        skipped[p + "ff1_gate.b"] = skipped[p + "ff1_up.b"] = true;
        fused_groups.push_back({p + "ff1_gu.w", {p + "ff1_gate.w", p + "ff1_up.w"}, false, nullptr});
        fused_groups.push_back({p + "ff1_gu.b", {p + "ff1_gate.b", p + "ff1_up.b"}, true, nullptr});
        // Fuse FFN2 gate+up -> ff2_gu.{w,b}
        skipped[p + "ff2_gate.w"] = skipped[p + "ff2_up.w"] = true;
        skipped[p + "ff2_gate.b"] = skipped[p + "ff2_up.b"] = true;
        fused_groups.push_back({p + "ff2_gu.w", {p + "ff2_gate.w", p + "ff2_up.w"}, false, nullptr});
        fused_groups.push_back({p + "ff2_gu.b", {p + "ff2_gate.b", p + "ff2_up.b"}, true, nullptr});
    }
    // Check if Vulkan fused MUL_MAT_GATE_UP_SWIGLU MMVQ shader exists for decoder FFN quant type
    // (kill-switch: GGML_ARIFI_COHERE_FUSED_GU=0 forces load-time concat, =1 forces separate for Vulkan fusion).
    auto type_has_vk_mmvq_gu = [](ggml_type t) -> bool {
        switch (t) {
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_S:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_MXFP4:
                return true;
            default:
                return false;
        }
    };
    const bool is_vk_backend = impl_->backend_name.rfind("Vulkan", 0) == 0;
    const char * env_gu = std::getenv("GGML_ARIFI_COHERE_FUSED_GU");
    const char * env_vk_gu = std::getenv("GGML_ARIFI_GATE_UP_SWIGLU");
    const int vk_gu_mode = (env_vk_gu && env_vk_gu[0]) ? std::atoi(env_vk_gu) : 1;
    bool dec_use_vk_fused_gu = false;
    if (is_vk_backend && c.dec_n_layers > 0 && !(env_gu && std::strcmp(env_gu, "0") == 0)) {
        ggml_tensor * g0 = ggml_get_tensor(ctx_meta, "dec.0.ffn_gate.w");
        ggml_tensor * u0 = ggml_get_tensor(ctx_meta, "dec.0.ffn_up.w");
        if (g0 && u0 && g0->type == u0->type) {
            if (env_gu && std::strcmp(env_gu, "1") == 0) {
                dec_use_vk_fused_gu = ggml_is_quantized(g0->type);
            } else if ((vk_gu_mode & 2) != 0) {
                // Only split gate/up when ggml-vulkan dense MMVQ gate+up fusion (bit 1) is enabled
                dec_use_vk_fused_gu = type_has_vk_mmvq_gu(g0->type);
            }
        }
    }
    for (uint32_t i = 0; i < c.dec_n_layers; ++i) {
        const std::string p = "dec." + std::to_string(i) + ".";
        skipped[p + "sa_q.w"] = skipped[p + "sa_k.w"] = skipped[p + "sa_v.w"] = true;
        fused_groups.push_back({p + "sa_qkv.w", {p + "sa_q.w", p + "sa_k.w", p + "sa_v.w"}, false, nullptr});
        skipped[p + "ca_k.w"] = skipped[p + "ca_v.w"] = true;
        fused_groups.push_back({p + "ca_kv.w", {p + "ca_k.w", p + "ca_v.w"}, false, nullptr});
        if (!dec_use_vk_fused_gu) {
            skipped[p + "ffn_gate.w"] = skipped[p + "ffn_up.w"] = true;
            fused_groups.push_back({p + "ffn_gu.w", {p + "ffn_gate.w", p + "ffn_up.w"}, false, nullptr});
        }
    }
    if (!opts.load_align) {
        c.has_align = false;
    }

    const int64_t n_t = gguf_get_n_tensors(gctx);
    const size_t wctx_sz = ggml_tensor_overhead() * (static_cast<size_t>(n_t) + fused_groups.size() + 32u);
    impl_->weights_ctx = ggml_init({wctx_sz, nullptr, true});

    std::unordered_map<std::string, int64_t> name_to_idx;
    name_to_idx.reserve(static_cast<size_t>(n_t) * 2);
    for (int64_t i = 0; i < n_t; ++i) {
        const char * cname = gguf_get_tensor_name(gctx, i);
        name_to_idx[cname] = i;
        if (!opts.load_align && std::strncmp(cname, "align.", 6) == 0) {
            skipped[cname] = true;
            continue;
        }
        if (skipped.count(cname)) continue;
        ggml_tensor * src = ggml_get_tensor(ctx_meta, cname);
        if (!src) continue;
        ggml_tensor * dst = ggml_dup_tensor(impl_->weights_ctx, src);
        ggml_set_name(dst, cname);
    }
    for (auto & fg : fused_groups) {
        if (fg.is_1d) {
            int64_t total_n = 0;
            for (const auto & sn : fg.src_names) total_n += ggml_get_tensor(ctx_meta, sn.c_str())->ne[0];
            fg.dst = ggml_new_tensor_1d(impl_->weights_ctx, GGML_TYPE_F32, total_n);
        } else {
            ggml_tensor * t0 = ggml_get_tensor(ctx_meta, fg.src_names[0].c_str());
            int64_t rows = 0;
            for (const auto & sn : fg.src_names) rows += ggml_get_tensor(ctx_meta, sn.c_str())->ne[1];
            fg.dst = ggml_new_tensor_2d(impl_->weights_ctx, t0->type, t0->ne[0], rows);
        }
        ggml_set_name(fg.dst, fg.name.c_str());
    }

    impl_->weights_buf = ggml_backend_alloc_ctx_tensors(impl_->weights_ctx, impl_->backend);
    if (!impl_->weights_buf) {
        if (err) *err = "Failed to allocate Cohere ASR weights on " + impl_->backend_name;
        gguf_free(gctx);
        ggml_free(ctx_meta);
        impl_->clear();
        return false;
    }
    ggml_backend_buffer_set_usage(impl_->weights_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::ifstream ifs(gguf_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Failed to reopen GGUF for streaming: " + gguf_path;
        gguf_free(gctx);
        ggml_free(ctx_meta);
        impl_->clear();
        return false;
    }

    const size_t data_off = gguf_get_data_offset(gctx);
    std::vector<uint8_t> staging;

    // 1. Stream non-fused tensors + host-only mel_filters
    for (int64_t i = 0; i < n_t; ++i) {
        const char * cname = gguf_get_tensor_name(gctx, i);
        const std::string tname_s(cname);
        if (tname_s == "mel_filters") {
            const size_t nb = gguf_get_tensor_size(gctx, i);
            impl_->mel_filters.resize(nb / sizeof(float));
            ifs.seekg(static_cast<std::streamoff>(data_off + gguf_get_tensor_offset(gctx, i)));
            ifs.read(reinterpret_cast<char *>(impl_->mel_filters.data()), static_cast<std::streamsize>(nb));
            // Precompute sparse non-zero spans per mel band!
            const int n_f = static_cast<int>(c.n_fft / 2 + 1);
            impl_->mel_spans.resize(c.n_mels);
            for (uint32_t m = 0; m < c.n_mels; ++m) {
                const float * fb = impl_->mel_filters.data() + static_cast<size_t>(m) * static_cast<size_t>(n_f);
                int k0 = n_f, k1 = 0;
                for (int k = 0; k < n_f; ++k) {
                    if (fb[k] != 0.0f) { k0 = std::min(k0, k); k1 = std::max(k1, k + 1); }
                }
                impl_->mel_spans[m] = (k0 < k1) ? std::make_pair(k0, k1) : std::make_pair(0, 0);
            }
            continue;
        }
        if (skipped.count(cname)) continue;
        ggml_tensor * t = ggml_get_tensor(impl_->weights_ctx, cname);
        if (!t) continue;
        const size_t nb = ggml_nbytes(t);
        staging.resize(nb);
        ifs.seekg(static_cast<std::streamoff>(data_off + gguf_get_tensor_offset(gctx, i)));
        ifs.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(nb));

        if (tname_s.ends_with(".conv_dw.w") && t->type == GGML_TYPE_F32) {
            const int64_t ck = t->ne[0], dc = t->ne[1];
            const auto * src_f = reinterpret_cast<const float *>(staging.data());
            std::vector<float> tr(static_cast<size_t>(ck * dc));
            for (int64_t ch = 0; ch < dc; ++ch) {
                for (int64_t k = 0; k < ck; ++k) tr[static_cast<size_t>(k * dc + ch)] = src_f[static_cast<size_t>(ch * ck + k)];
            }
            ggml_backend_tensor_set(t, tr.data(), 0, nb);
        } else {
            ggml_backend_tensor_set(t, staging.data(), 0, nb);
        }
    }

    // 2. Stream fused weight/bias groups directly into contiguous GPU buffers (0 extra VRAM!)
    for (const auto & fg : fused_groups) {
        size_t off_dst = 0;
        for (const auto & sn : fg.src_names) {
            const int64_t idx = name_to_idx.at(sn);
            const size_t  nb  = gguf_get_tensor_size(gctx, idx);
            staging.resize(nb);
            ifs.seekg(static_cast<std::streamoff>(data_off + gguf_get_tensor_offset(gctx, idx)));
            ifs.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(nb));
            ggml_backend_tensor_set(fg.dst, staging.data(), off_dst, nb);
            off_dst += nb;
        }
    }
    gguf_free(gctx);
    ggml_free(ctx_meta);

    // Bind tensor handles
    auto req = [&](const std::string & name) -> ggml_tensor * { return req_tensor(impl_->weights_ctx, name, err); };
    impl_->sub_conv0_w = req("enc.sub.conv0.w");   impl_->sub_conv0_b = req("enc.sub.conv0.b");
    impl_->sub_c1_dw_w = req("enc.sub.conv1_dw.w"); impl_->sub_c1_dw_b = req("enc.sub.conv1_dw.b");
    impl_->sub_c1_pw_w = req("enc.sub.conv1_pw.w"); impl_->sub_c1_pw_b = req("enc.sub.conv1_pw.b");
    impl_->sub_c2_dw_w = req("enc.sub.conv2_dw.w"); impl_->sub_c2_dw_b = req("enc.sub.conv2_dw.b");
    // Re-describe 1D [C] subsampler biases as [1, 1, C, 1] leaf tensors so ggml-vulkan fuses CONV_2D_ADD!
    auto make_1x1xC_leaf = [](ggml_tensor * t) {
        if (t && t->ne[0] > 1 && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1) {
            const int64_t C = t->ne[0];
            const size_t  es = ggml_type_size(t->type);
            t->ne[0] = 1; t->ne[1] = 1; t->ne[2] = C; t->ne[3] = 1;
            t->nb[0] = es; t->nb[1] = es; t->nb[2] = es; t->nb[3] = es * static_cast<size_t>(C);
        }
    };
    make_1x1xC_leaf(impl_->sub_conv0_b);
    make_1x1xC_leaf(impl_->sub_c1_dw_b);
    make_1x1xC_leaf(impl_->sub_c2_dw_b);
    impl_->sub_c2_pw_w = req("enc.sub.conv2_pw.w"); impl_->sub_c2_pw_b = req("enc.sub.conv2_pw.b");
    impl_->sub_out_w   = req("enc.sub.out.w");      impl_->sub_out_b   = req("enc.sub.out.b");
    if (!impl_->sub_conv0_w || !impl_->sub_out_w) { impl_->clear(); return false; }

    impl_->enc_layers.resize(c.enc_n_layers);
    for (uint32_t i = 0; i < c.enc_n_layers; ++i) {
        const std::string p = "enc." + std::to_string(i) + ".";
        auto & l = impl_->enc_layers[i];
        l.ff1_norm_w   = req(p + "ff1_norm.w");
        l.ff1_gu_w     = req(p + "ff1_gu.w");   l.ff1_gu_b   = req(p + "ff1_gu.b");
        l.ff1_down_w   = req(p + "ff1_down.w"); l.ff1_down_b = req(p + "ff1_down.b");
        l.att_norm_w   = req(p + "att_norm.w");
        l.att_qkv_w    = req(p + "att_qkv.w");
        l.att_o_w      = req(p + "att_o.w");    l.att_o_b    = req(p + "att_o.b");
        l.att_q_norm_w = req(p + "att_q_norm.w"); l.att_k_norm_w = req(p + "att_k_norm.w");
        l.conv_norm_w  = req(p + "conv_norm.w");
        l.conv_pw1_w   = req(p + "conv_pw1.w"); l.conv_pw1_b = req(p + "conv_pw1.b");
        l.conv_dw_w    = req(p + "conv_dw.w");  l.conv_dw_b  = req(p + "conv_dw.b");
        l.conv_pw2_w   = req(p + "conv_pw2.w"); l.conv_pw2_b = req(p + "conv_pw2.b");
        l.ff2_norm_w   = req(p + "ff2_norm.w");
        l.ff2_gu_w     = req(p + "ff2_gu.w");   l.ff2_gu_b   = req(p + "ff2_gu.b");
        l.ff2_down_w   = req(p + "ff2_down.w"); l.ff2_down_b = req(p + "ff2_down.b");
        if (!l.ff1_gu_w || !l.att_qkv_w || !l.conv_dw_w || !l.ff2_gu_w) { impl_->clear(); return false; }
    }
    impl_->enc_out_norm_w = req("enc.out_norm.w");
    impl_->enc_proj_w     = req("enc.proj.w");

    impl_->dec_emb_w = req("dec.emb.w");
    impl_->dec_layers.resize(c.dec_n_layers);
    for (uint32_t i = 0; i < c.dec_n_layers; ++i) {
        const std::string p = "dec." + std::to_string(i) + ".";
        auto & l = impl_->dec_layers[i];
        l.sa_norm_w   = req(p + "sa_norm.w");
        l.sa_qkv_w    = req(p + "sa_qkv.w");
        l.sa_o_w      = req(p + "sa_o.w");
        l.sa_q_norm_w = req(p + "sa_q_norm.w"); l.sa_k_norm_w = req(p + "sa_k_norm.w");
        l.ca_norm_w   = req(p + "ca_norm.w");
        l.ca_q_w      = req(p + "ca_q.w");
        l.ca_kv_w     = req(p + "ca_kv.w");
        l.ca_o_w      = req(p + "ca_o.w");
        l.ca_q_norm_w = req(p + "ca_q_norm.w"); l.ca_k_norm_w = req(p + "ca_k_norm.w");
        l.ffn_norm_w  = req(p + "ffn_norm.w");
        l.ffn_down_w  = req(p + "ffn_down.w");
        if (dec_use_vk_fused_gu) {
            l.ffn_gate_w = req(p + "ffn_gate.w");
            l.ffn_up_w   = req(p + "ffn_up.w");
            if (!l.sa_qkv_w || !l.ca_kv_w || !l.ffn_gate_w || !l.ffn_up_w || !l.ffn_down_w) { impl_->clear(); return false; }
        } else {
            l.ffn_gu_w = req(p + "ffn_gu.w");
            if (!l.sa_qkv_w || !l.ca_kv_w || !l.ffn_gu_w || !l.ffn_down_w) { impl_->clear(); return false; }
        }
    }
    impl_->dec_out_norm_w = req("dec.out_norm.w");
    if (!impl_->enc_proj_w || !impl_->dec_emb_w || !impl_->dec_out_norm_w) { impl_->clear(); return false; }

    if (c.has_align) {
        impl_->align_ctc_w      = req("align.ctc.w");      impl_->align_ctc_b      = req("align.ctc.b");
        impl_->align_enc_proj_w = req("align.enc_proj.w"); impl_->align_enc_proj_b = req("align.enc_proj.b");
        impl_->align_sub        = req("align.sub");
        impl_->align_mel_proj_w = req("align.mel_proj.w"); impl_->align_mel_proj_b = req("align.mel_proj.b");
        impl_->align_blocks.resize(c.align_wb_dilations.size());
        for (size_t b = 0; b < c.align_wb_dilations.size(); ++b) {
            const std::string p = "align." + std::to_string(b) + ".";
            auto & ab = impl_->align_blocks[b];
            ab.norm_w = req(p + "norm.w"); ab.norm_b = req(p + "norm.b");
            ab.conv_w = req(p + "conv.w"); ab.conv_b = req(p + "conv.b");
            ab.pw_w   = req(p + "pw.w");   ab.pw_b   = req(p + "pw.b");
            if (!ab.conv_w || !ab.pw_w) { impl_->clear(); return false; }
        }
        impl_->align_out_w = req("align.out.w");
        impl_->align_out_b = req("align.out.b");
        if (!impl_->align_ctc_w || !impl_->align_out_w) { impl_->clear(); return false; }
    }

    impl_->loaded = true;
    impl_->rebuild_hotword_trie();
    return true;
}

void CohereAsrModel::unload() { impl_->clear(); }
bool CohereAsrModel::is_loaded() const noexcept { return impl_ && impl_->loaded; }
const CohereAsrConfig & CohereAsrModel::config() const noexcept { return impl_->cfg; }
const std::string & CohereAsrModel::backend_name() const noexcept { return impl_->backend_name; }
void * CohereAsrModel::raw_backend() const noexcept { return impl_ ? impl_->backend : nullptr; }
void CohereAsrModel::set_shared_allocr(void * allocr) noexcept {
    if (impl_ && !impl_->owns_allocr) {
        impl_->allocr = static_cast<ggml_gallocr_t>(allocr);
    }
}

void CohereAsrModel::set_hotwords(const std::vector<std::string> & phrases) {
    std::vector<std::pair<std::string, float>> w;
    w.reserve(phrases.size());
    for (const auto & p : phrases) if (!p.empty()) w.emplace_back(p, 1.0f);
    set_weighted_hotwords(w);
}

void CohereAsrModel::set_weighted_hotwords(const std::vector<std::pair<std::string, float>> & weighted_phrases) {
    impl_->hotword_phrases = weighted_phrases;
    impl_->rebuild_hotword_trie();
}

size_t CohereAsrModel::hotword_count() const noexcept { return impl_ ? impl_->hotword_phrases.size() : 0; }
std::vector<int32_t> CohereAsrModel::encode_phrase(const std::string & phrase) const { return impl_->vocab.encode(phrase, true); }
std::string CohereAsrModel::decode_tokens(std::span<const int32_t> tokens) const { return impl_->vocab.decode(tokens); }

CohereAsrPhraseScore CohereAsrModel::score_phrase_cached(const std::vector<int32_t> & phrase_tokens) {
    CohereAsrPhraseScore out;
    if (!is_loaded() || impl_->last_enc_L3 <= 0 || impl_->last_prompt.size() != 6 || phrase_tokens.empty()) {
        return out;
    }
    const int prompt_n = static_cast<int>(impl_->last_prompt.size());
    const int K        = static_cast<int>(phrase_tokens.size());
    const int seq_len  = prompt_n + K - 1; // pos (prompt_n - 1 + i) predicts phrase_tokens[i]
    const int B        = (seq_len <= 16) ? 16 : ((seq_len <= 32) ? 32 : ((seq_len <= 64) ? 64 : seq_len));
    const int kv_win   = impl_->kv_max_dec_T;
    if (B > kv_win || impl_->last_enc_bucket <= 0) {
        return out;
    }

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    impl_->ensure_dec_graph(
        impl_->dec_score_cache, B, impl_->last_enc_bucket, kv_win,
        /*want_logits=*/true, /*last_only=*/false);
    impl_->update_cmask_if_needed(impl_->dec_score_cache, impl_->last_enc_L3);

    std::vector<int32_t> toks(static_cast<size_t>(B), impl_->cfg.tok_eos);
    std::vector<int32_t> pos(static_cast<size_t>(B), 0);
    std::vector<int64_t> slot(static_cast<size_t>(B), 0);
    for (int i = 0; i < prompt_n; ++i) toks[static_cast<size_t>(i)] = impl_->last_prompt[static_cast<size_t>(i)];
    for (int i = 0; i < K - 1; ++i)    toks[static_cast<size_t>(prompt_n + i)] = phrase_tokens[static_cast<size_t>(i)];
    for (int i = 0; i < B; ++i) {
        pos[static_cast<size_t>(i)]  = i;
        slot[static_cast<size_t>(i)] = i;
    }

    const ggml_fp16_t z0   = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
    std::vector<ggml_fp16_t> sm(static_cast<size_t>(kv_win) * static_cast<size_t>(B), ninf);
    for (int r = 0; r < B; ++r) {
        ggml_fp16_t * row = sm.data() + static_cast<size_t>(r) * static_cast<size_t>(kv_win);
        for (int c = 0; c <= r; ++c) row[c] = z0;
    }

    ggml_backend_tensor_set(impl_->dec_score_cache.t_tok,   toks.data(), 0, toks.size() * sizeof(int32_t));
    ggml_backend_tensor_set(impl_->dec_score_cache.t_pos,   pos.data(),  0, pos.size()  * sizeof(int32_t));
    ggml_backend_tensor_set(impl_->dec_score_cache.t_slot,  slot.data(), 0, slot.size() * sizeof(int64_t));
    ggml_backend_tensor_set(impl_->dec_score_cache.t_smask, sm.data(),   0, sm.size()   * sizeof(ggml_fp16_t));

    if (ggml_backend_graph_compute(impl_->backend, impl_->dec_score_cache.gf) != GGML_STATUS_SUCCESS) {
        return out;
    }

    const size_t V = impl_->cfg.dec_vocab_size;
    std::vector<float> rows(static_cast<size_t>(K) * V);
    const size_t byte_off = static_cast<size_t>(prompt_n - 1) * V * sizeof(float);
    ggml_backend_tensor_get(impl_->dec_score_cache.t_logit, rows.data(), byte_off, rows.size() * sizeof(float));

    out.tok_logprobs.resize(static_cast<size_t>(K));
    out.tok_margins.resize(static_cast<size_t>(K));
    double sum_lp = 0.0;
    double sum_mg = 0.0;
    float  min_lp = 0.0f;
    float  min_mg = 0.0f;
    for (int i = 0; i < K; ++i) {
        const float * row = rows.data() + static_cast<size_t>(i) * V;
        const int32_t tid = phrase_tokens[static_cast<size_t>(i)];
        float max_v = -INFINITY;
        for (size_t v = 0; v < V; ++v) {
            if (row[v] > max_v) max_v = row[v];
        }
        double sum_exp = 0.0;
        for (size_t v = 0; v < V; ++v) {
            sum_exp += std::exp(static_cast<double>(row[v] - max_v));
        }
        const double lse     = static_cast<double>(max_v) + std::log(std::max(1e-30, sum_exp));
        const double lp      = (tid >= 0 && static_cast<size_t>(tid) < V)
                                   ? (static_cast<double>(row[static_cast<size_t>(tid)]) - lse)
                                   : -100.0;
        const double best_lp = static_cast<double>(max_v) - lse;
        const float  lp_f    = static_cast<float>(lp);
        const float  mg_f    = static_cast<float>(lp - best_lp);
        out.tok_logprobs[static_cast<size_t>(i)] = lp_f;
        out.tok_margins[static_cast<size_t>(i)]  = mg_f;
        sum_lp += lp;
        sum_mg += (lp - best_lp);
        if (i == 0 || lp_f < min_lp) min_lp = lp_f;
        if (i == 0 || mg_f < min_mg) min_mg = mg_f;
    }
    out.avg_logprob     = static_cast<float>(sum_lp / static_cast<double>(K));
    out.min_tok_logprob = min_lp;
    out.avg_margin      = static_cast<float>(sum_mg / static_cast<double>(K));
    out.min_tok_margin  = min_mg;
    out.ms              = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return out;
}

CohereAsrResult CohereAsrModel::decode_with_prefix_cached(
    const std::vector<int32_t> & prefix_tokens,
    CohereAsrDecodeOptions       opts) {
    CohereAsrResult res;
    if (!is_loaded() || impl_->last_enc_L3 <= 0 || impl_->last_prompt.size() != 6 ||
        prefix_tokens.empty() || impl_->last_enc_bucket <= 0) {
        return res;
    }

    const int kv_win     = impl_->kv_max_dec_T;
    const int enc_bucket = impl_->last_enc_bucket;
    const int L3         = impl_->last_enc_L3;
    std::vector<int32_t> full_prompt = impl_->last_prompt;
    full_prompt.insert(full_prompt.end(), prefix_tokens.begin(), prefix_tokens.end());
    const int seq_len = static_cast<int>(full_prompt.size());
    if (seq_len + 16 >= kv_win) {
        return res;
    }

    const bool use_beam = (opts.beam_size > 1) || (!impl_->hotword_trie.empty() && opts.hotword_boost > 0.0f);
    const int  beam_w   = use_beam ? std::clamp(std::max(opts.beam_size, 2), 2, 6) : 1;
    const int  cap_new  = std::max(1, (kv_win - seq_len - 16) / beam_w);
    const int  max_new  = std::clamp(opts.max_tokens > 0 ? opts.max_tokens : 64, 1, cap_new);

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    impl_->ensure_dec_graph(
        impl_->dec_prefix_cache, seq_len, enc_bucket, kv_win,
        /*want_logits=*/use_beam, /*last_only=*/true);
    impl_->update_cmask_if_needed(impl_->dec_prefix_cache, L3);

    std::vector<int32_t> pos(static_cast<size_t>(seq_len), 0);
    std::vector<int64_t> slot(static_cast<size_t>(seq_len), 0);
    for (int i = 0; i < seq_len; ++i) {
        pos[static_cast<size_t>(i)]  = i;
        slot[static_cast<size_t>(i)] = i;
    }
    const ggml_fp16_t z0   = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
    std::vector<ggml_fp16_t> pmask(static_cast<size_t>(kv_win) * static_cast<size_t>(seq_len), ninf);
    for (int r = 0; r < seq_len; ++r) {
        ggml_fp16_t * row = pmask.data() + static_cast<size_t>(r) * static_cast<size_t>(kv_win);
        for (int c = 0; c <= r; ++c) row[c] = z0;
    }

    ggml_backend_tensor_set(impl_->dec_prefix_cache.t_tok,   full_prompt.data(), 0, full_prompt.size() * sizeof(int32_t));
    ggml_backend_tensor_set(impl_->dec_prefix_cache.t_pos,   pos.data(),         0, pos.size() * sizeof(int32_t));
    ggml_backend_tensor_set(impl_->dec_prefix_cache.t_slot,  slot.data(),        0, slot.size() * sizeof(int64_t));
    ggml_backend_tensor_set(impl_->dec_prefix_cache.t_smask, pmask.data(),       0, pmask.size() * sizeof(ggml_fp16_t));
    if (ggml_backend_graph_compute(impl_->backend, impl_->dec_prefix_cache.gf) != GGML_STATUS_SUCCESS) {
        return res;
    }

    std::vector<int32_t> gen_tokens;
    double sum_lp = 0.0;
    double sum_p  = 0.0;

    if (!use_beam) {
        int32_t tok  = 0;
        float   prob = 1.0f;
        ggml_backend_tensor_get(impl_->dec_prefix_cache.t_best, &tok,  0, sizeof(int32_t));
        ggml_backend_tensor_get(impl_->dec_prefix_cache.t_prob, &prob, 0, sizeof(float));
        if (tok != impl_->cfg.tok_eos) {
            impl_->ensure_dec_graph(impl_->dec_greedy_cache, 1, enc_bucket, kv_win, /*want_logits=*/false, /*last_only=*/true);
            impl_->update_cmask_if_needed(impl_->dec_greedy_cache, L3);
            std::vector<ggml_fp16_t> sm(static_cast<size_t>(kv_win), ninf);
            for (int c = 0; c < seq_len; ++c) sm[static_cast<size_t>(c)] = z0;

            int cur_slot = seq_len;
            for (int step = 0; step < max_new; ++step) {
                if (tok == impl_->cfg.tok_eos) break;
                gen_tokens.push_back(tok);
                const double p_clamped = std::max(1e-12, static_cast<double>(prob));
                sum_lp += std::log(p_clamped);
                sum_p  += p_clamped;
                if (step + 1 >= max_new || cur_slot >= kv_win) break;

                sm[static_cast<size_t>(cur_slot)] = z0;
                const int32_t pos_i  = cur_slot;
                const int64_t slot_i = static_cast<int64_t>(cur_slot);
                ggml_backend_tensor_set(impl_->dec_greedy_cache.t_tok,   &tok,     0, sizeof(int32_t));
                ggml_backend_tensor_set(impl_->dec_greedy_cache.t_pos,   &pos_i,   0, sizeof(int32_t));
                ggml_backend_tensor_set(impl_->dec_greedy_cache.t_slot,  &slot_i,  0, sizeof(int64_t));
                ggml_backend_tensor_set(impl_->dec_greedy_cache.t_smask, sm.data(), 0, sm.size() * sizeof(ggml_fp16_t));
                if (ggml_backend_graph_compute(impl_->backend, impl_->dec_greedy_cache.gf) != GGML_STATUS_SUCCESS) {
                    break;
                }
                ggml_backend_tensor_get(impl_->dec_greedy_cache.t_best, &tok,  0, sizeof(int32_t));
                ggml_backend_tensor_get(impl_->dec_greedy_cache.t_prob, &prob, 0, sizeof(float));
                ++cur_slot;
            }
        }
    } else {
        const size_t V = impl_->cfg.dec_vocab_size;
        std::vector<float> init_logits(V);
        ggml_backend_tensor_get(impl_->dec_prefix_cache.t_logit, init_logits.data(), 0, init_logits.size() * sizeof(float));
        impl_->run_beam_from_logits(
            full_prompt, /*enc_off=*/0, L3, enc_bucket, kv_win, beam_w, max_new, opts,
            std::move(init_logits), gen_tokens, sum_lp, sum_p);
    }

    res.enc_frames = L3;
    res.decode_ms  = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    res.total_ms   = res.decode_ms;
    res.tokens     = gen_tokens;
    res.text       = impl_->vocab.decode(gen_tokens);
    if (opts.phonetic_snap && !impl_->hotword_phrases.empty() && !res.text.empty()) {
        res.text = apply_phonetic_keyterm_snap(res.text, impl_->hotword_phrases);
    }
    if (!gen_tokens.empty()) {
        res.avg_logprob = static_cast<float>(sum_lp / static_cast<double>(gen_tokens.size()));
        res.avg_prob    = static_cast<float>(sum_p / static_cast<double>(gen_tokens.size()));
    }
    return res;
}

namespace {

std::vector<std::pair<size_t, size_t>> split_quiet_chunks(
    std::span<const float> a16,
    size_t                 chunk_max,
    size_t                 ctx_win) {
    std::vector<std::pair<size_t, size_t>> spans;
    const size_t win_e = 1600;
    size_t idx = 0;
    while (idx < a16.size()) {
        size_t end = a16.size();
        if (idx + chunk_max < a16.size()) {
            const size_t s0 = (idx + chunk_max > ctx_win) ? (idx + chunk_max - ctx_win) : idx;
            const size_t s1 = std::min(idx + chunk_max, a16.size());
            size_t quiet = s0;
            double min_e = 1e30;
            for (size_t p = s0; p + win_e <= s1; p += win_e) {
                double e = 0.0;
                for (size_t k = 0; k < win_e; ++k) e += static_cast<double>(a16[p + k]) * static_cast<double>(a16[p + k]);
                if (e < min_e) { min_e = e; quiet = p; }
            }
            end = std::max(idx + 1, std::min(quiet, a16.size()));
        }
        spans.emplace_back(idx, end - idx);
        idx = end;
    }
    return spans;
}

CohereAsrResult stitch_chunk_results(
    const std::vector<CohereAsrResult> & subs,
    double                               audio_s) {
    CohereAsrResult full;
    full.audio_s = audio_s;
    size_t n_toks = 0;
    double sum_lp = 0.0, sum_p = 0.0;
    for (const auto & sub : subs) {
        if (!sub.text.empty()) {
            if (!full.text.empty()) full.text.push_back(' ');
            full.text += sub.text;
        }
        full.tokens.insert(full.tokens.end(), sub.tokens.begin(), sub.tokens.end());
        full.words.insert(full.words.end(), sub.words.begin(), sub.words.end());
        full.mel_ms     += sub.mel_ms;
        full.encode_ms  += sub.encode_ms;
        full.decode_ms  += sub.decode_ms;
        full.align_ms   += sub.align_ms;
        full.total_ms   += sub.total_ms;
        full.enc_frames += sub.enc_frames;
        if (!sub.tokens.empty()) {
            sum_lp += static_cast<double>(sub.avg_logprob) * static_cast<double>(sub.tokens.size());
            sum_p  += static_cast<double>(sub.avg_prob) * static_cast<double>(sub.tokens.size());
            n_toks += sub.tokens.size();
        }
    }
    if (n_toks > 0) {
        full.avg_logprob = static_cast<float>(sum_lp / static_cast<double>(n_toks));
        full.avg_prob    = static_cast<float>(sum_p / static_cast<double>(n_toks));
    }
    return full;
}

} // namespace

CohereAsrResult CohereAsrModel::transcribe(
    std::span<const float> audio,
    uint32_t               sample_rate,
    CohereAsrDecodeOptions opts) {
    if (!is_loaded()) throw std::runtime_error("CohereAsrModel::transcribe called before load()");
    if (audio.empty()) return {};

    std::vector<float> resampled;
    std::span<const float> a16 = audio;
    if (sample_rate != impl_->cfg.sample_rate) {
        resampled = HiggsCodecEncoder::resample_sinc(audio, sample_rate, impl_->cfg.sample_rate);
        a16       = resampled;
    }

    const size_t sr        = impl_->cfg.sample_rate;
    const size_t chunk_max = static_cast<size_t>(std::round(impl_->cfg.max_audio_clip_s * static_cast<float>(sr)));
    const size_t ctx_win   = static_cast<size_t>(std::round(impl_->cfg.overlap_chunk_s * static_cast<float>(sr)));
    const size_t fast_lim  = (chunk_max > ctx_win) ? (chunk_max - ctx_win) : chunk_max;

    if (a16.size() <= fast_lim) {
        return impl_->transcribe_chunk(a16, opts, 0.0);
    }

    const auto spans = split_quiet_chunks(a16, chunk_max, ctx_win);
    int batch_sz = opts.long_batch_size;
    if (batch_sz <= 0) {
        const char * env_b = std::getenv("GGML_ARIFI_COHERE_LONG_BATCH");
        batch_sz = (env_b && env_b[0]) ? std::atoi(env_b) : 4;
    }
    batch_sz = std::clamp(batch_sz, 1, 8);

    std::vector<CohereAsrResult> subs(spans.size());
    if (batch_sz <= 1 || spans.size() < 2) {
        for (size_t i = 0; i < spans.size(); ++i) {
            subs[i] = impl_->transcribe_chunk(
                a16.subspan(spans[i].first, spans[i].second), opts,
                static_cast<double>(spans[i].first) / static_cast<double>(sr));
        }
    } else {
        // Group chunks sorted by duration with a <=1.65x padding ratio guard so short tail chunks
        // never waste encoder FLOPs padded to 32 s, while full chunks batch at full width.
        std::vector<size_t> order(spans.size());
        for (size_t i = 0; i < spans.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return spans[a].second < spans[b].second;
        });
        size_t base = 0;
        while (base < order.size()) {
            const size_t min_len = std::max<size_t>(1, spans[order[base]].second);
            size_t cnt = 1;
            while (cnt < static_cast<size_t>(batch_sz) && base + cnt < order.size()) {
                if (spans[order[base + cnt]].second * 100u > min_len * 165u) break;
                ++cnt;
            }
            if (cnt == 1) {
                const size_t ci = order[base];
                subs[ci] = impl_->transcribe_chunk(
                    a16.subspan(spans[ci].first, spans[ci].second), opts,
                    static_cast<double>(spans[ci].first) / static_cast<double>(sr));
            } else {
                std::vector<Impl::BatchChunkIn> round;
                round.reserve(cnt);
                for (size_t j = 0; j < cnt; ++j) {
                    const size_t ci = order[base + j];
                    const auto [off, len] = spans[ci];
                    round.push_back({a16.subspan(off, len), opts, static_cast<double>(off) / static_cast<double>(sr)});
                }
                auto r_out = impl_->transcribe_chunks_batch(round);
                for (size_t j = 0; j < cnt; ++j) {
                    subs[order[base + j]] = std::move(r_out[j]);
                }
            }
            base += cnt;
        }
    }
    return stitch_chunk_results(subs, static_cast<double>(a16.size()) / static_cast<double>(sr));
}

std::vector<CohereAsrResult> CohereAsrModel::transcribe_batch(
    const std::vector<CohereAsrBatchItem> &                items,
    int                                                    max_batch_size,
    std::function<void(size_t, const CohereAsrResult &)>   on_item_done) {
    if (!is_loaded()) throw std::runtime_error("CohereAsrModel::transcribe_batch called before load()");
    const size_t N = items.size();
    std::vector<CohereAsrResult> results(N);
    if (N == 0) return results;

    const int batch_sz = std::clamp(max_batch_size > 0 ? max_batch_size : 4, 1, 8);
    const size_t sr        = impl_->cfg.sample_rate;
    const size_t chunk_max = static_cast<size_t>(std::round(impl_->cfg.max_audio_clip_s * static_cast<float>(sr)));
    const size_t ctx_win   = static_cast<size_t>(std::round(impl_->cfg.overlap_chunk_s * static_cast<float>(sr)));
    const size_t fast_lim  = (chunk_max > ctx_win) ? (chunk_max - ctx_win) : chunk_max;

    // 1. Resample any non-16kHz items (parallelized across CPU cores when >= 2 items need resampling)
    std::vector<std::vector<float>> resampled_bufs(N);
    std::vector<size_t> need_resample;
    need_resample.reserve(N);
    for (size_t i = 0; i < N; ++i) {
        if (!items[i].audio.empty() && items[i].sample_rate != sr) {
            need_resample.push_back(i);
        }
    }
    if (need_resample.size() >= 2) {
        const unsigned hw = std::thread::hardware_concurrency();
        const size_t n_thr = std::min<size_t>(need_resample.size(), std::clamp<size_t>(hw > 0 ? hw : 4u, 2u, 8u));
        std::vector<std::thread> workers;
        workers.reserve(n_thr);
        for (size_t t = 0; t < n_thr; ++t) {
            workers.emplace_back([&, t, n_thr]() {
                for (size_t k = t; k < need_resample.size(); k += n_thr) {
                    const size_t idx = need_resample[k];
                    resampled_bufs[idx] = HiggsCodecEncoder::resample_sinc(
                        items[idx].audio, items[idx].sample_rate, static_cast<uint32_t>(sr));
                }
            });
        }
        for (auto & w : workers) w.join();
    } else if (need_resample.size() == 1) {
        const size_t idx = need_resample[0];
        resampled_bufs[idx] = HiggsCodecEncoder::resample_sinc(
            items[idx].audio, items[idx].sample_rate, static_cast<uint32_t>(sr));
    }

    // 2. Flatten into quiet-valley chunks
    struct FlatChunk {
        size_t                 orig_idx      = 0;
        size_t                 chunk_idx     = 0;
        std::span<const float> audio_16k;
        double                 time_offset_s = 0.0;
    };

    std::vector<double>                       audio_s_all(N, 0.0);
    std::vector<std::vector<CohereAsrResult>> item_chunks(N);
    std::vector<size_t>                       item_remaining(N, 0);
    std::vector<FlatChunk>                    jobs;
    jobs.reserve(N);

    for (size_t i = 0; i < N; ++i) {
        if (items[i].audio.empty()) {
            if (on_item_done) on_item_done(i, results[i]);
            continue;
        }
        std::span<const float> a16 = (items[i].sample_rate != sr)
            ? std::span<const float>(resampled_bufs[i])
            : items[i].audio;
        audio_s_all[i] = static_cast<double>(a16.size()) / static_cast<double>(sr);
        if (a16.size() <= fast_lim) {
            item_chunks[i].resize(1);
            item_remaining[i] = 1;
            jobs.push_back({i, 0, a16, 0.0});
        } else {
            const auto spans = split_quiet_chunks(a16, chunk_max, ctx_win);
            item_chunks[i].resize(spans.size());
            item_remaining[i] = spans.size();
            for (size_t ci = 0; ci < spans.size(); ++ci) {
                const auto [off, len] = spans[ci];
                jobs.push_back({i, ci, a16.subspan(off, len), static_cast<double>(off) / static_cast<double>(sr)});
            }
        }
    }

    if (jobs.empty()) return results;

    // 3. Sort chunks by frame length to minimize encoder padding waste (and finish short clips first for SSE!)
    if (batch_sz > 1 && jobs.size() > 1) {
        std::stable_sort(jobs.begin(), jobs.end(), [](const FlatChunk & a, const FlatChunk & b) {
            return a.audio_16k.size() < b.audio_16k.size();
        });
    }

    auto commit_chunk = [&](const FlatChunk & jb, CohereAsrResult && sub) {
        item_chunks[jb.orig_idx][jb.chunk_idx] = std::move(sub);
        if (--item_remaining[jb.orig_idx] == 0) {
            if (item_chunks[jb.orig_idx].size() == 1) {
                results[jb.orig_idx] = std::move(item_chunks[jb.orig_idx][0]);
            } else {
                results[jb.orig_idx] = stitch_chunk_results(item_chunks[jb.orig_idx], audio_s_all[jb.orig_idx]);
            }
            if (on_item_done) on_item_done(jb.orig_idx, results[jb.orig_idx]);
        }
    };

    // 4. Dispatch rounds of up to batch_sz chunks with a <=1.65x duration ratio guard
    size_t base = 0;
    while (base < jobs.size()) {
        size_t cnt = 1;
        if (batch_sz > 1) {
            const size_t min_len = std::max<size_t>(1, jobs[base].audio_16k.size());
            while (cnt < static_cast<size_t>(batch_sz) && base + cnt < jobs.size()) {
                if (jobs[base + cnt].audio_16k.size() * 100u > min_len * 165u) break;
                ++cnt;
            }
        }
        if (cnt == 1 || batch_sz == 1) {
            const auto & jb = jobs[base];
            commit_chunk(jb, impl_->transcribe_chunk(jb.audio_16k, items[jb.orig_idx].opts, jb.time_offset_s));
        } else {
            std::vector<Impl::BatchChunkIn> round;
            round.reserve(cnt);
            for (size_t j = 0; j < cnt; ++j) {
                const auto & jb = jobs[base + j];
                round.push_back({jb.audio_16k, items[jb.orig_idx].opts, jb.time_offset_s});
            }
            auto r_out = impl_->transcribe_chunks_batch(round);
            for (size_t j = 0; j < cnt; ++j) {
                commit_chunk(jobs[base + j], std::move(r_out[j]));
            }
        }
        base += cnt;
    }

    return results;
}

std::vector<std::pair<int, int>> CohereAsrModel::default_align_heads_for_config(
    uint32_t dec_n_layers,
    uint32_t dec_n_heads) {
    // Cohere Transcribe 2.0 2B (8 dec layers): layer L-2 alone hits only 62%;
    // these 6 alignment heads hit 97.0% (june-oh/transcribe2-streaming, Apache-2.0).
    if (dec_n_layers == 8 && dec_n_heads >= 8) {
        return {{3, 5}, {6, 3}, {5, 5}, {4, 4}, {4, 3}, {7, 0}};
    }
    // Cohere Transcribe 2.0 Nano (4 dec layers) and general models: all heads of layer L-2 (95% hit on Nano).
    const int layer = (dec_n_layers >= 2) ? static_cast<int>(dec_n_layers - 2) : 0;
    std::vector<std::pair<int, int>> out;
    out.reserve(dec_n_heads);
    for (uint32_t h = 0; h < dec_n_heads; ++h) {
        out.emplace_back(layer, static_cast<int>(h));
    }
    return out;
}

std::vector<std::pair<int, int>> CohereAsrModel::default_align_heads() const {
    if (!is_loaded()) return {};
    return default_align_heads_for_config(impl_->cfg.dec_n_layers, impl_->cfg.dec_n_heads);
}

std::string CohereAsrModel::trim_incomplete_utf8(const std::string & s) {
    size_t n = s.size();
    // 1. Strip any incomplete trailing multi-byte UTF-8 sequence (e.g. byte fallback split mid-char)
    if (n > 0) {
        size_t cont = 0;
        while (cont < n && cont < 4 && (static_cast<uint8_t>(s[n - 1 - cont]) & 0xC0u) == 0x80u) {
            ++cont;
        }
        if (cont == n) {
            // Only stray continuation bytes
            n = 0;
        } else {
            const size_t  lead_idx = n - 1 - cont;
            const uint8_t lead     = static_cast<uint8_t>(s[lead_idx]);
            size_t        need     = 1;
            if ((lead & 0x80u) == 0x00u)      need = 1;
            else if ((lead & 0xE0u) == 0xC0u) need = 2;
            else if ((lead & 0xF0u) == 0xE0u) need = 3;
            else if ((lead & 0xF8u) == 0xF0u) need = 4;
            else                              need = 99; // invalid lead byte

            if (need == 99) {
                n = lead_idx;
            } else if (1 + cont < need) {
                n = lead_idx;
            } else if (1 + cont > need) {
                n = lead_idx + need;
            }
        }
    }
    // 2. Strip trailing U+FFFD (0xEF 0xBF 0xBD) replacement chars and trailing ASCII whitespace
    while (n >= 3 &&
           static_cast<uint8_t>(s[n - 3]) == 0xEFu &&
           static_cast<uint8_t>(s[n - 2]) == 0xBFu &&
           static_cast<uint8_t>(s[n - 1]) == 0xBDu) {
        n -= 3;
    }
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\n' || s[n - 1] == '\r')) {
        --n;
    }
    size_t s0 = 0;
    while (s0 < n && (s[s0] == ' ' || s[s0] == '\t' || s[s0] == '\n' || s[s0] == '\r')) ++s0;
    return s.substr(s0, n - s0);
}

std::vector<CohereAsrStreamUpdate> CohereAsrModel::stream_push(
    CohereAsrStreamState & state,
    std::span<const float> audio,
    uint32_t               sample_rate) {
    if (!is_loaded()) throw std::runtime_error("CohereAsrModel::stream_push called before load()");
    if (audio.empty()) return {};

    std::vector<float> resampled;
    std::span<const float> a16 = audio;
    if (sample_rate != impl_->cfg.sample_rate) {
        resampled = HiggsCodecEncoder::resample_sinc(audio, sample_rate, impl_->cfg.sample_rate);
        a16       = resampled;
    }

    const double sr_d      = static_cast<double>(impl_->cfg.sample_rate);
    const double step_s    = std::clamp(static_cast<double>(state.opts.step_s), 0.10, 5.0);
    const double max_win_s = std::clamp(static_cast<double>(state.opts.max_window_s), 8.0, 34.0);
    const int    wait_st   = std::max(1, state.opts.wait_steps);
    const float  rms_gate  = state.opts.min_speech_rms;

    auto check_speech_opened = [&](std::span<const float> win) -> bool {
        if (state.speech_opened || rms_gate <= 0.0f) {
            state.speech_opened = true;
            return true;
        }
        const float thresh2 = rms_gate * rms_gate;
        constexpr size_t kFrm = 512;
        for (size_t i = 0; i < win.size(); i += kFrm) {
            const size_t n = std::min(kFrm, win.size() - i);
            double sq = 0.0;
            for (size_t j = 0; j < n; ++j) {
                const double v = static_cast<double>(win[i + j]);
                sq += v * v;
            }
            if (sq >= static_cast<double>(thresh2) * static_cast<double>(n)) {
                state.speech_opened = true;
                return true;
            }
        }
        return false;
    };

    std::vector<CohereAsrStreamUpdate> updates;
    size_t start = 0;
    while (start < a16.size()) {
        const uint64_t target_abs = static_cast<uint64_t>(
            std::llround(static_cast<double>(state.next_step_idx) * step_s * sr_d));
        const uint64_t cur_abs = state.dropped_samples + static_cast<uint64_t>(state.audio_16k.size());
        const size_t   need    = (target_abs > cur_abs) ? static_cast<size_t>(target_abs - cur_abs) : 0u;
        const size_t   take    = std::min(a16.size() - start, need);
        if (take > 0) {
            const auto slice = a16.subspan(start, take);
            (void) check_speech_opened(slice);
            state.audio_16k.insert(state.audio_16k.end(), slice.begin(), slice.end());
            start += take;
        }
        if (state.dropped_samples + static_cast<uint64_t>(state.audio_16k.size()) < target_abs) {
            break;
        }
        ++state.next_step_idx;
        if (!state.speech_opened) {
            // Keep at most 1.0 s of pre-speech digital silence so leading silence never eats window capacity
            const size_t max_sil = static_cast<size_t>(sr_d);
            if (state.audio_16k.size() > max_sil) {
                const size_t drop = state.audio_16k.size() - max_sil;
                state.audio_16k.erase(state.audio_16k.begin(), state.audio_16k.begin() + static_cast<ptrdiff_t>(drop));
                state.dropped_samples += static_cast<uint64_t>(drop);
            }
            continue;
        }
        ++state.active_steps;
        if (state.active_steps < wait_st) {
            continue;
        }
        if (static_cast<double>(state.audio_16k.size()) / sr_d > max_win_s) {
            impl_->stream_slide_window(state);
        }
        updates.push_back(impl_->stream_run_step(state, /*is_final=*/false));
    }
    return updates;
}

CohereAsrStreamUpdate CohereAsrModel::stream_finish(CohereAsrStreamState & state) {
    if (!is_loaded()) throw std::runtime_error("CohereAsrModel::stream_finish called before load()");
    const double sr_d      = static_cast<double>(impl_->cfg.sample_rate);
    const double max_win_s = std::clamp(static_cast<double>(state.opts.max_window_s), 8.0, 34.0);

    CohereAsrStreamUpdate upd;
    const bool all_digital_silence = (!state.speech_opened && state.opts.min_speech_rms > 0.0f &&
                                      state.committed_toks.empty() && state.done_segments.empty());
    if (all_digital_silence || (state.audio_16k.empty() && state.committed_toks.empty() && state.done_segments.empty())) {
        upd.audio_time_s     = static_cast<double>(state.dropped_samples + static_cast<uint64_t>(state.audio_16k.size())) / sr_d;
        upd.is_final         = true;
        upd.window_slides    = state.window_slides;
        upd.total_compute_ms = state.total_compute_ms;
    } else {
        if (static_cast<double>(state.audio_16k.size()) / sr_d > max_win_s) {
            impl_->stream_slide_window(state);
        }
        upd = impl_->stream_run_step(state, /*is_final=*/true);
    }
    state.reset(); // preserve state.opts for next utterance
    return upd;
}

std::string CohereAsrModel::format_srt(const CohereAsrResult & res) {
    if (res.words.empty()) {
        return "1\n00:00:00,000 --> " + format_srt_ts(res.audio_s) + "\n" + res.text + "\n\n";
    }
    std::string out;
    int cue = 1;
    for (size_t i = 0; i < res.words.size();) {
        const size_t j = std::min(res.words.size(), i + 8);
        std::string line;
        for (size_t k = i; k < j; ++k) { if (k > i) line.push_back(' '); line += res.words[k].word; }
        out += std::to_string(cue++) + "\n" +
               format_srt_ts(res.words[i].start_s) + " --> " + format_srt_ts(res.words[j - 1].end_s) + "\n" +
               line + "\n\n";
        i = j;
    }
    return out;
}

std::string CohereAsrModel::format_vtt(const CohereAsrResult & res) {
    std::string out = "WEBVTT\n\n";
    if (res.words.empty()) {
        out += "00:00:00.000 --> " + format_vtt_ts(res.audio_s) + "\n" + res.text + "\n\n";
        return out;
    }
    for (size_t i = 0; i < res.words.size();) {
        const size_t j = std::min(res.words.size(), i + 8);
        std::string line;
        for (size_t k = i; k < j; ++k) { if (k > i) line.push_back(' '); line += res.words[k].word; }
        out += format_vtt_ts(res.words[i].start_s) + " --> " + format_vtt_ts(res.words[j - 1].end_s) + "\n" + line + "\n\n";
        i = j;
    }
    return out;
}

std::string CohereAsrModel::format_verbose_json(const CohereAsrResult & res, const std::string & language) {
    std::string out = "{\"task\":\"transcribe\",\"language\":\"" + json_esc(language) +
                      "\",\"duration\":" + std::to_string(res.audio_s) +
                      ",\"text\":\"" + json_esc(res.text) + "\",\"words\":[";
    for (size_t i = 0; i < res.words.size(); ++i) {
        if (i > 0) out.push_back(',');
        char tb[64];
        std::snprintf(tb, sizeof(tb), "%.3f,\"end\":%.3f}", res.words[i].start_s, res.words[i].end_s);
        out += "{\"word\":\"" + json_esc(res.words[i].word) + "\",\"start\":" + tb;
    }
    out += "]}";
    return out;
}

} // namespace llama_voice
