#include "llama_voice/breeze_tts.hpp"

#include "llama_voice/platform.hpp"
#include "llama_voice/pronunciation.hpp"
#include "llama_voice/studio_fx.hpp"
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
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace llama_voice {

namespace {

uint32_t get_u32_kv(const gguf_context * ctx, const char * key, uint32_t def_val) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def_val;
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(ctx, id);
        case GGUF_TYPE_INT32:  return static_cast<uint32_t>(gguf_get_val_i32(ctx, id));
        case GGUF_TYPE_UINT64: return static_cast<uint32_t>(gguf_get_val_u64(ctx, id));
        default:               return def_val;
    }
}

float get_f32_kv(const gguf_context * ctx, const char * key, float def_val) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def_val;
    if (gguf_get_kv_type(ctx, id) == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(ctx, id);
    return def_val;
}

std::string get_str_kv(const gguf_context * ctx, const char * key, const std::string & def_val) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def_val;
    if (gguf_get_kv_type(ctx, id) == GGUF_TYPE_STRING) {
        const char * s = gguf_get_val_str(ctx, id);
        return s ? std::string(s) : def_val;
    }
    return def_val;
}

ggml_backend_t create_backend(const BreezeTtsLoadOptions & opts, bool & owns_backend, std::string & bname) {
    owns_backend = false;
    if (opts.shared_backend) {
        auto * b = static_cast<ggml_backend_t>(opts.shared_backend);
        bname = ggml_backend_name(b);
        return b;
    }
    ggml_backend_t b = nullptr;
    if (opts.use_vulkan) {
#ifdef LLAMA_VOICE_USE_CUDA
        if (!b && ggml_backend_cuda_get_device_count() > opts.gpu_device) {
            b = ggml_backend_cuda_init(opts.gpu_device);
        }
#endif
#ifdef LLAMA_VOICE_USE_VULKAN
        if (!b && ggml_backend_vk_get_device_count() > opts.gpu_device) {
            b = ggml_backend_vk_init(static_cast<size_t>(opts.gpu_device));
        }
#endif
#ifdef LLAMA_VOICE_USE_METAL
        if (!b) {
            b = ggml_backend_metal_init();
        }
#endif
    }
    if (!b) {
        b = ggml_backend_cpu_init();
        if (b) {
            ggml_backend_cpu_set_n_threads(b, std::max(1, opts.cpu_threads));
        }
    }
    owns_backend = (b != nullptr);
    bname = b ? ggml_backend_name(b) : "none";
    return b;
}

inline ggml_tensor * rms_norm_w(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

inline ggml_tensor * layer_norm_wb(ggml_context * ctx, ggml_tensor * x,
                                   ggml_tensor * w, ggml_tensor * b, float eps) {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, eps), w), b);
}

// Dequantize one Q8_0 row (dim must be a multiple of 32) into dst[0..dim-1] (overwrite or accumulate).
void dequant_q8_0_row(const uint8_t * src, int dim, float * dst, float scale, bool accumulate) {
    const int n_blk = dim / 32;
    for (int b = 0; b < n_blk; ++b) {
        const uint8_t * bp = src + static_cast<size_t>(b) * 34u;
        ggml_fp16_t d16 = 0;
        std::memcpy(&d16, bp, 2);
        const float d = ggml_fp16_to_fp32(d16) * scale;
        const int8_t * qs = reinterpret_cast<const int8_t *>(bp + 2);
        float * out = dst + b * 32;
        if (accumulate) {
            for (int i = 0; i < 32; ++i) out[i] += d * static_cast<float>(qs[i]);
        } else {
            for (int i = 0; i < 32; ++i) out[i] = d * static_cast<float>(qs[i]);
        }
    }
}

struct HostQ8Table {
    int rows = 0;
    int cols = 0;
    size_t row_bytes = 0;
    const uint8_t * mapped_ptr = nullptr; // Zero-copy read-only mmap view (0 MiB anon CPU RAM)
    std::vector<uint8_t> data;            // Fallback owned copy when mmap unavailable

    void dequant_row(int row, float * dst, float scale = 1.0f, bool accumulate = false) const {
        if (row < 0 || row >= rows) {
            if (!accumulate) std::fill_n(dst, cols, 0.0f);
            return;
        }
        const uint8_t * base = mapped_ptr ? mapped_ptr : data.data();
        if (!base) {
            if (!accumulate) std::fill_n(dst, cols, 0.0f);
            return;
        }
        dequant_q8_0_row(base + static_cast<size_t>(row) * row_bytes, cols, dst, scale, accumulate);
    }
};

// Windowed-sinc resampler (Kaiser/Hann 16-tap) to convert any WAV sample rate -> 24 kHz mono.
std::vector<float> resample_to_24k(const std::vector<float> & in, uint32_t in_sr) {
    constexpr uint32_t kTargetSr = 24000u;
    if (in.empty() || in_sr == kTargetSr) return in;
    const double ratio = static_cast<double>(kTargetSr) / static_cast<double>(in_sr);
    const size_t out_n = std::max<size_t>(1, static_cast<size_t>(std::llround(static_cast<double>(in.size()) * ratio)));
    std::vector<float> out(out_n, 0.0f);
    const double cutoff = std::min(1.0, ratio);
    constexpr int kHalf = 16;
    constexpr double kPi = 3.14159265358979323846;

    for (size_t i = 0; i < out_n; ++i) {
        const double center = static_cast<double>(i) / ratio;
        const int64_t ic = static_cast<int64_t>(std::floor(center));
        double acc = 0.0;
        double wsum = 0.0;
        for (int k = -kHalf + 1; k <= kHalf; ++k) {
            const int64_t idx = ic + k;
            if (idx < 0 || idx >= static_cast<int64_t>(in.size())) continue;
            const double dx = center - static_cast<double>(idx);
            const double x  = dx * cutoff;
            const double sinc = (std::abs(x) < 1e-9) ? 1.0 : std::sin(kPi * x) / (kPi * x);
            const double win  = 0.5 * (1.0 + std::cos(kPi * dx / static_cast<double>(kHalf)));
            const double w    = sinc * win * cutoff;
            acc  += w * static_cast<double>(in[static_cast<size_t>(idx)]);
            wsum += w;
        }
        out[i] = (wsum > 1e-9) ? static_cast<float>(acc / wsum) : 0.0f;
    }
    return out;
}

// Compute exact HuggingFace Llama-3 RoPE freq_factors (length = head_dim / 2) for ggml_rope_ext.
std::vector<float> compute_llama3_freq_factors(int head_dim, float theta,
                                               float factor, float low_freq_factor,
                                               float high_freq_factor, int orig_max_pos) {
    const int n_pairs = head_dim / 2;
    std::vector<float> ff(static_cast<size_t>(n_pairs), 1.0f);
    const double low_wl  = static_cast<double>(orig_max_pos) / static_cast<double>(low_freq_factor);
    const double high_wl = static_cast<double>(orig_max_pos) / static_cast<double>(high_freq_factor);
    constexpr double kTwoPi = 6.28318530717958647692;

    for (int i = 0; i < n_pairs; ++i) {
        const double inv_freq = 1.0 / std::pow(static_cast<double>(theta),
                                               static_cast<double>(2 * i) / static_cast<double>(head_dim));
        const double wl = kTwoPi / inv_freq;
        double inv_llama = inv_freq;
        if (wl > low_wl) {
            inv_llama = inv_freq / static_cast<double>(factor);
        } else if (wl >= high_wl) {
            const double smooth = (static_cast<double>(orig_max_pos) / wl - static_cast<double>(low_freq_factor)) /
                                  (static_cast<double>(high_freq_factor) - static_cast<double>(low_freq_factor));
            inv_llama = (1.0 - smooth) * inv_freq / static_cast<double>(factor) + smooth * inv_freq;
        }
        ff[static_cast<size_t>(i)] = static_cast<float>(inv_freq / inv_llama);
    }
    return ff;
}

// Apply HF-style top-k + top-p + temperature sampling on a CPU logit vector.
int32_t sample_logits_cpu(std::vector<float> & logits, float temperature, int top_k, float top_p, std::mt19937 & rng) {
    const int V = static_cast<int>(logits.size());
    if (V <= 0) return 0;

    if (temperature <= 1e-6f) {
        int32_t best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V; ++i) {
            if (logits[static_cast<size_t>(i)] > best_v) {
                best_v = logits[static_cast<size_t>(i)];
                best   = i;
            }
        }
        return best;
    }

    const float inv_t = 1.0f / temperature;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        const float v = logits[static_cast<size_t>(i)];
        if (std::isfinite(v)) {
            cand.emplace_back(v * inv_t, i);
        }
    }
    if (cand.empty()) return 0;

    int keep = static_cast<int>(cand.size());
    if (top_k > 0 && top_k < keep) {
        std::nth_element(cand.begin(), cand.begin() + top_k, cand.end(),
                         [](const auto & a, const auto & b) { return a.first > b.first; });
        cand.resize(static_cast<size_t>(top_k));
        keep = top_k;
    }
    std::sort(cand.begin(), cand.end(),
              [](const auto & a, const auto & b) { return a.first > b.first; });

    const float max_l = cand[0].first;
    std::vector<double> probs(static_cast<size_t>(keep));
    double sum_p = 0.0;
    for (int i = 0; i < keep; ++i) {
        const double p = std::exp(static_cast<double>(cand[static_cast<size_t>(i)].first - max_l));
        probs[static_cast<size_t>(i)] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0) return cand[0].second;
    for (int i = 0; i < keep; ++i) probs[static_cast<size_t>(i)] /= sum_p;

    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        int cut = keep;
        for (int i = 0; i < keep; ++i) {
            cum += probs[static_cast<size_t>(i)];
            if (cum > static_cast<double>(top_p)) {
                cut = std::max(1, i + 1);
                break;
            }
        }
        keep = cut;
        probs.resize(static_cast<size_t>(keep));
        double norm = 0.0;
        for (double p : probs) norm += p;
        if (norm > 0.0) {
            for (double & p : probs) p /= norm;
        }
    }

    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double r = uni(rng);
    double acc = 0.0;
    for (int i = 0; i < keep; ++i) {
        acc += probs[static_cast<size_t>(i)];
        if (r <= acc || i + 1 == keep) {
            return cand[static_cast<size_t>(i)].second;
        }
    }
    return cand[0].second;
}

// ============================================================================
// Gemma-3 SentencePiece-BPE Tokenizer (loaded directly from GGUF KV metadata)
// ============================================================================
class BreezeBpeTokenizer {
public:
    bool load_from_gguf(gguf_context * gctx, std::string * err = nullptr) {
        id_to_token_.clear();
        token_to_id_.clear();
        pair_merges_.clear();
        special_tokens_.clear();

        const int64_t tok_key   = gguf_find_key(gctx, "tokenizer.ggml.tokens");
        const int64_t type_key  = gguf_find_key(gctx, "tokenizer.ggml.token_type");
        const int64_t merge_key = gguf_find_key(gctx, "tokenizer.ggml.merges");
        if (tok_key < 0 || merge_key < 0) {
            if (err) *err = "BreezeBpeTokenizer: missing tokenizer.ggml.tokens or merges in GGUF";
            return false;
        }

        bos_id_    = static_cast<int32_t>(get_u32_kv(gctx, "tokenizer.ggml.bos_token_id", 2));
        eos_id_    = static_cast<int32_t>(get_u32_kv(gctx, "tokenizer.ggml.eos_token_id", 1));
        pad_id_    = static_cast<int32_t>(get_u32_kv(gctx, "tokenizer.ggml.padding_token_id", 0));
        unk_id_    = static_cast<int32_t>(get_u32_kv(gctx, "tokenizer.ggml.unknown_token_id", 3));
        byte_base_ = static_cast<int32_t>(get_u32_kv(gctx, "tokenizer.ggml.byte_token_base", 238));

        const size_t n_tok = gguf_get_arr_n(gctx, tok_key);
        id_to_token_.resize(n_tok);
        token_to_id_.reserve(n_tok * 2);

        const int32_t * ttypes = (type_key >= 0 && gguf_get_arr_n(gctx, type_key) == n_tok)
            ? static_cast<const int32_t *>(gguf_get_arr_data(gctx, type_key))
            : nullptr;

        for (size_t i = 0; i < n_tok; ++i) {
            const char * s = gguf_get_arr_str(gctx, tok_key, i);
            std::string tok = s ? std::string(s) : std::string();
            id_to_token_[i] = tok;
            if (!tok.empty()) {
                token_to_id_.emplace(tok, static_cast<int32_t>(i));
                if (ttypes && ttypes[i] == 3) {
                    special_tokens_.emplace_back(tok, static_cast<int32_t>(i));
                }
            }
        }

        // Longest special token first so greedy prefix matching never splits a longer special token.
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto & a, const auto & b) {
                      return a.first.size() > b.first.size();
                  });

        const size_t n_merges = gguf_get_arr_n(gctx, merge_key);
        pair_merges_.reserve(n_merges + 4096);
        for (size_t i = 0; i < n_merges; ++i) {
            const char * ms = gguf_get_arr_str(gctx, merge_key, i);
            if (!ms) continue;
            const char * sp = std::strchr(ms, ' ');
            if (!sp || sp == ms || sp[1] == '\0') continue;
            std::string a(ms, static_cast<size_t>(sp - ms));
            std::string b(sp + 1);
            auto ita = token_to_id_.find(a);
            auto itb = token_to_id_.find(b);
            if (ita == token_to_id_.end() || itb == token_to_id_.end()) continue;
            std::string ab = a + b;
            auto itab = token_to_id_.find(ab);
            if (itab == token_to_id_.end()) continue;
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ita->second)) << 32) |
                                 static_cast<uint64_t>(static_cast<uint32_t>(itb->second));
            const uint64_t val = (static_cast<uint64_t>(static_cast<uint32_t>(i)) << 32) |
                                 static_cast<uint64_t>(static_cast<uint32_t>(itab->second));
            pair_merges_.emplace(key, val);
        }
        return true;
    }

    std::vector<int32_t> encode(const std::string & text, bool add_bos = true) const {
        std::vector<int32_t> out;
        out.reserve(text.size() + 8);
        if (add_bos) out.push_back(bos_id_);

        size_t pos = 0;
        std::string chunk;
        while (pos < text.size()) {
            int32_t matched_id = -1;
            size_t  matched_len = 0;
            for (const auto & sp : special_tokens_) {
                if (pos + sp.first.size() <= text.size() &&
                    text.compare(pos, sp.first.size(), sp.first) == 0) {
                    matched_id  = sp.second;
                    matched_len = sp.first.size();
                    break;
                }
            }
            if (matched_id >= 0) {
                if (!chunk.empty()) {
                    encode_bpe_piece(chunk, out);
                    chunk.clear();
                }
                out.push_back(matched_id);
                pos += matched_len;
            } else {
                chunk.push_back(text[pos]);
                ++pos;
            }
        }
        if (!chunk.empty()) {
            encode_bpe_piece(chunk, out);
        }
        return out;
    }

private:
    void encode_bpe_piece(const std::string & raw, std::vector<int32_t> & out) const {
        // Normalizer: replace ASCII space ' ' with U+2581 ("▁" = \xE2\x96\x81).
        std::string norm;
        norm.reserve(raw.size() + 16);
        for (char c : raw) {
            if (c == ' ') {
                norm.append("\xE2\x96\x81", 3);
            } else {
                norm.push_back(c);
            }
        }

        // Initial symbols: UTF-8 codepoints (or <0xXX> byte fallback if codepoint not in vocab).
        struct Node {
            int32_t id = 0;
            int prev = -1;
            int next = -1;
            bool alive = true;
        };
        std::vector<Node> nodes;
        nodes.reserve(norm.size());

        size_t i = 0;
        while (i < norm.size()) {
            const unsigned char c0 = static_cast<unsigned char>(norm[i]);
            size_t clen = 1;
            if ((c0 & 0xE0u) == 0xC0u && i + 1 < norm.size()) clen = 2;
            else if ((c0 & 0xF0u) == 0xE0u && i + 2 < norm.size()) clen = 3;
            else if ((c0 & 0xF8u) == 0xF0u && i + 3 < norm.size()) clen = 4;

            std::string sym = norm.substr(i, clen);
            auto it = token_to_id_.find(sym);
            if (it != token_to_id_.end()) {
                nodes.push_back({it->second, static_cast<int>(nodes.size()) - 1, -1, true});
                if (nodes.size() >= 2) nodes[nodes.size() - 2].next = static_cast<int>(nodes.size()) - 1;
            } else {
                for (size_t b = 0; b < clen; ++b) {
                    const uint8_t byte = static_cast<uint8_t>(norm[i + b]);
                    const int32_t tid  = byte_base_ + static_cast<int32_t>(byte);
                    nodes.push_back({tid, static_cast<int>(nodes.size()) - 1, -1, true});
                    if (nodes.size() >= 2) nodes[nodes.size() - 2].next = static_cast<int>(nodes.size()) - 1;
                }
            }
            i += clen;
        }
        if (nodes.empty()) return;

        // Priority-queue BPE merge loop (lowest rank first, tie-break by leftmost index).
        struct Cand {
            uint32_t rank;
            int      left;
            int      right;
            int32_t  merged_id;
            bool operator>(const Cand & o) const {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

        auto push_pair = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(nodes[static_cast<size_t>(l)].id)) << 32) |
                                 static_cast<uint64_t>(static_cast<uint32_t>(nodes[static_cast<size_t>(r)].id));
            auto it = pair_merges_.find(key);
            if (it != pair_merges_.end()) {
                const uint32_t rank = static_cast<uint32_t>(it->second >> 32);
                const int32_t  mid  = static_cast<int32_t>(it->second & 0xFFFFFFFFu);
                pq.push({rank, l, r, mid});
            }
        };

        for (int idx = 0; idx + 1 < static_cast<int>(nodes.size()); ++idx) {
            push_pair(idx, idx + 1);
        }

        while (!pq.empty()) {
            const Cand top = pq.top();
            pq.pop();
            auto & nl = nodes[static_cast<size_t>(top.left)];
            auto & nr = nodes[static_cast<size_t>(top.right)];
            if (!nl.alive || !nr.alive || nl.next != top.right) continue;
            // Re-verify the exact pair still matches (left/right IDs may have merged since queued)
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(nl.id)) << 32) |
                                 static_cast<uint64_t>(static_cast<uint32_t>(nr.id));
            auto it = pair_merges_.find(key);
            if (it == pair_merges_.end() || static_cast<uint32_t>(it->second >> 32) != top.rank) continue;

            nl.id = top.merged_id;
            nr.alive = false;
            nl.next = nr.next;
            if (nl.next >= 0) {
                nodes[static_cast<size_t>(nl.next)].prev = top.left;
            }
            if (nl.prev >= 0) push_pair(nl.prev, top.left);
            if (nl.next >= 0) push_pair(top.left, nl.next);
        }

        for (int idx = 0; idx >= 0; idx = nodes[static_cast<size_t>(idx)].next) {
            if (nodes[static_cast<size_t>(idx)].alive) {
                out.push_back(nodes[static_cast<size_t>(idx)].id);
            }
        }
    }

    std::vector<std::string>                     id_to_token_;
    std::unordered_map<std::string, int32_t>     token_to_id_;
    std::unordered_map<uint64_t, uint64_t>       pair_merges_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    int32_t bos_id_    = 2;
    int32_t eos_id_    = 1;
    int32_t pad_id_    = 0;
    int32_t unk_id_    = 3;
    int32_t byte_base_ = 238;
};

} // namespace

// ============================================================================
// Qwen3TtsEncoder12Hz (Native C++20/ggml Mimi 24 kHz -> 12.5 Hz 16-RVQ Encoder)
// ============================================================================
struct Qwen3TtsEncoder12Hz::Impl {
    ggml_backend_t        backend       = nullptr;
    bool                  owns_backend  = false;
    bool                  is_gpu        = false;
    std::string           bname         = "none";
    ggml_context *        wctx          = nullptr;
    ggml_backend_buffer_t wbuf          = nullptr;
    ggml_context *        zctx          = nullptr;
    ggml_backend_buffer_t zbuf          = nullptr;
    ggml_tensor *         zero_pad_pool = nullptr; // [64, 1024] F32 zeros on backend
    ggml_gallocr_t        own_allocr    = nullptr;
    ggml_gallocr_t        shared_allocr = nullptr;
    size_t                wbytes        = 0;

    int   sample_rate     = 24000;
    int   downsample_rate = 1920;
    int   num_quantizers  = 16;
    int   codebook_size   = 2048;
    int   codebook_dim    = 256;
    int   hidden_size     = 512;
    int   inter_size      = 2048;
    int   n_layers        = 8;
    int   n_heads         = 8;
    int   head_dim        = 64;
    int   sliding_window  = 250;
    float norm_eps        = 1e-5f;
    float rope_theta      = 10000.0f;

    struct SeanetStage {
        ggml_tensor * r1_w   = nullptr, * r1_b   = nullptr;
        ggml_tensor * r2_w   = nullptr, * r2_b   = nullptr; // 2D [OC, IC]
        ggml_tensor * down_w = nullptr, * down_b = nullptr;
        int stride = 4;
    };
    struct XfmrLayer {
        ggml_tensor * ln1_w = nullptr, * ln1_b = nullptr;
        ggml_tensor * q_w   = nullptr, * k_w   = nullptr, * v_w = nullptr, * o_w = nullptr;
        ggml_tensor * ls1   = nullptr;
        ggml_tensor * ln2_w = nullptr, * ln2_b = nullptr;
        ggml_tensor * fc1_w = nullptr, * fc2_w = nullptr;
        ggml_tensor * ls2   = nullptr;
    };

    ggml_tensor *                 c0_w = nullptr, * c0_b = nullptr;
    std::array<SeanetStage, 4>    stages;
    ggml_tensor *                 c_out_w = nullptr, * c_out_b = nullptr;
    std::vector<XfmrLayer>        xfmr_layers;
    ggml_tensor *                 down_w = nullptr; // [4, 512, 512] no bias

    // Host F32 Split-RVQ tables (small: ~32 MiB total; instant AVX2/AVX-512 Euclidean lookup!)
    std::vector<float>              sem_in_proj;   // [256, 512]
    std::vector<float>              sem_cb;        // [2048, 256]
    std::vector<float>              sem_cb_norm2;  // [2048]
    std::vector<float>              ac_in_proj;    // [256, 512]
    std::vector<std::vector<float>> ac_cbs;        // 15 x [2048, 256]
    std::vector<std::vector<float>> ac_cb_norm2s;  // 15 x [2048]

    mutable std::mutex mu;

    ~Impl() { reset(); }

    void reset() {
        if (own_allocr) { ggml_gallocr_free(own_allocr); own_allocr = nullptr; }
        if (zbuf) { ggml_backend_buffer_free(zbuf); zbuf = nullptr; }
        if (zctx) { ggml_free(zctx); zctx = nullptr; zero_pad_pool = nullptr; }
        if (wbuf) { ggml_backend_buffer_free(wbuf); wbuf = nullptr; }
        if (wctx) { ggml_free(wctx); wctx = nullptr; }
        if (backend && owns_backend) ggml_backend_free(backend);
        backend = nullptr;
        owns_backend = false;
        is_gpu = false;
        bname = "none";
        wbytes = 0;
        xfmr_layers.clear();
        sem_in_proj.clear();
        sem_cb.clear();
        sem_cb_norm2.clear();
        ac_in_proj.clear();
        ac_cbs.clear();
        ac_cb_norm2s.clear();
    }

    // Exact HuggingFace MimiConv1d causal padding: left = K - stride, right = extra_padding.
    // Operates on x_lc [L, IC] -> [out_L, OC].
    ggml_tensor * mimi_causal_conv1d_lc(ggml_context * ctx, ggml_tensor * x_lc,
                                        ggml_tensor * w, ggml_tensor * b, int stride) const {
        const int64_t L  = x_lc->ne[0];
        const int64_t K  = w->ne[0];
        const int64_t IC = w->ne[1];
        const int64_t OC = w->ne[2];
        const int64_t lpad = K - stride;
        // n_frames = ceil((L - K + lpad) / stride + 1) = ceil(L / stride)
        const int64_t n_frames = (L + stride - 1) / stride;
        const int64_t ideal_len = (n_frames - 1) * stride + (K - lpad);
        const int64_t rpad = std::max<int64_t>(0, ideal_len - L);

        ggml_tensor * x_in = x_lc;
        if (lpad > 0) {
            ggml_tensor * zp = ggml_view_2d(ctx, zero_pad_pool, lpad, IC, zero_pad_pool->nb[1], 0);
            x_in = ggml_concat(ctx, zp, x_in, 0);
        }
        if (rpad > 0) {
            ggml_tensor * zp = ggml_view_2d(ctx, zero_pad_pool, rpad, IC, zero_pad_pool->nb[1], 0);
            x_in = ggml_concat(ctx, x_in, zp, 0);
        }

        const ggml_type im_type = (is_gpu && w->type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor * x_3d   = ggml_reshape_3d(ctx, x_in, x_in->ne[0], IC, 1);
        ggml_tensor * im2col = ggml_im2col(ctx, w, x_3d, stride, 0, 0, 0, 1, 0, false, im_type); // [K*IC, out_L, 1]
        const int64_t out_L  = im2col->ne[1];
        ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w, K * IC, OC);
        ggml_tensor * im_2d  = ggml_reshape_2d(ctx, im2col, K * IC, out_L);

        if (is_gpu && (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32) && OC <= 1024) {
            ggml_tensor * y_lc = ggml_mul_mat(ctx, im_2d, w_2d); // [out_L, OC]
            return b ? ggml_add(ctx, y_lc, ggml_reshape_2d(ctx, b, 1, OC)) : y_lc;
        }
        ggml_tensor * y_cl = ggml_mul_mat(ctx, w_2d, im_2d); // [OC, out_L]
        if (b) y_cl = ggml_add(ctx, y_cl, ggml_reshape_2d(ctx, b, OC, 1));
        return ggml_cont(ctx, ggml_transpose(ctx, y_cl)); // [out_L, OC]
    }

    static int32_t nearest_codebook_entry(const float * x, const float * cb, const float * cb_norm2,
                                          int K, int D) {
        int32_t best = 0;
        float best_dist = std::numeric_limits<float>::infinity();
        for (int k = 0; k < K; ++k) {
            const float * e = cb + static_cast<size_t>(k) * static_cast<size_t>(D);
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += x[d] * e[d];
            const float dist = cb_norm2[k] - 2.0f * dot;
            if (dist < best_dist) {
                best_dist = dist;
                best = k;
            }
        }
        return best;
    }

    std::vector<int32_t> encode_locked(const float * pcm_24k, size_t n_samples,
                                       int & out_frames, double * encode_ms_out) const {
        out_frames = 0;
        if (!wbuf || !backend || !pcm_24k || n_samples == 0) return {};
        const auto t0 = std::chrono::steady_clock::now();

        const int64_t L0 = static_cast<int64_t>(n_samples);
        const size_t max_nodes = 1024u + static_cast<size_t>(n_layers) * 40u;
        const size_t gmem_sz   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        ggml_context * gctx = ggml_init({gmem_sz, nullptr, true});
        if (!gctx) return {};

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);
        ggml_tensor * t_wav = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, L0, 1); // [L0, 1]
        ggml_set_input(t_wav);

        // 1. SEANet causal Conv1d encoder: 24 kHz -> 25 Hz [T_25, 512]
        ggml_tensor * x = mimi_causal_conv1d_lc(gctx, t_wav, c0_w, c0_b, 1); // [L0, 64]
        for (int s = 0; s < 4; ++s) {
            const auto & st = stages[static_cast<size_t>(s)];
            // ResNet block: x + r2(ELU(r1(ELU(x))))
            ggml_tensor * h = ggml_elu(gctx, x);
            h = mimi_causal_conv1d_lc(gctx, h, st.r1_w, st.r1_b, 1);
            h = ggml_elu(gctx, h);
            // r2 is k=1 Conv1d stored as 2D [OC, IC]: transpose [L, IC] -> [IC, L], matmul, transpose back
            ggml_tensor * h_cl = ggml_cont(gctx, ggml_transpose(gctx, h));
            h_cl = ggml_add(gctx, ggml_mul_mat(gctx, st.r2_w, h_cl),
                            ggml_reshape_2d(gctx, st.r2_b, st.r2_b->ne[0], 1));
            x = ggml_add(gctx, x, ggml_cont(gctx, ggml_transpose(gctx, h_cl)));
            // Stage activation + strided causal downsample
            x = ggml_elu(gctx, x);
            x = mimi_causal_conv1d_lc(gctx, x, st.down_w, st.down_b, st.stride);
        }
        x = ggml_elu(gctx, x);
        x = mimi_causal_conv1d_lc(gctx, x, c_out_w, c_out_b, 1); // [T_25, 512]

        // 2. 8-layer causal sliding-window Transformer at 25 Hz: [512, T_25]
        const int64_t T25 = x->ne[0];
        ggml_tensor * h_ct   = ggml_cont(gctx, ggml_transpose(gctx, x)); // [512, T25]
        ggml_tensor * t_pos  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, T25);
        ggml_tensor * t_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, T25, T25);
        ggml_set_input(t_pos);
        ggml_set_input(t_mask);

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        for (int l = 0; l < n_layers; ++l) {
            const auto & lw = xfmr_layers[static_cast<size_t>(l)];
            ggml_tensor * xn = layer_norm_wb(gctx, h_ct, lw.ln1_w, lw.ln1_b, norm_eps);
            ggml_tensor * q  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.q_w, xn), head_dim, n_heads, T25);
            ggml_tensor * k  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.k_w, xn), head_dim, n_heads, T25);
            ggml_tensor * v  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.v_w, xn), head_dim, n_heads, T25);
            q = ggml_rope_ext(gctx, q, t_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX,
                              8000, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, t_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX,
                              8000, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * qp = ggml_permute(gctx, q, 0, 2, 1, 3);
            ggml_tensor * kp = ggml_cpy(gctx, ggml_permute(gctx, k, 0, 2, 1, 3),
                                        ggml_new_tensor_3d(gctx, GGML_TYPE_F16, head_dim, T25, n_heads));
            ggml_tensor * vp = ggml_cpy(gctx, ggml_permute(gctx, v, 0, 2, 1, 3),
                                        ggml_new_tensor_3d(gctx, GGML_TYPE_F16, head_dim, T25, n_heads));
            ggml_tensor * ao = ggml_flash_attn_ext(gctx, qp, kp, vp, t_mask, attn_scale, 0.0f, 0.0f);
            ao = ggml_reshape_2d(gctx, ggml_is_contiguous(ao) ? ao : ggml_cont(gctx, ao), hidden_size, T25);
            ggml_tensor * attn_out = ggml_mul(gctx, ggml_mul_mat(gctx, lw.o_w, ao), lw.ls1);
            h_ct = ggml_add(gctx, h_ct, attn_out);

            ggml_tensor * rn = layer_norm_wb(gctx, h_ct, lw.ln2_w, lw.ln2_b, norm_eps);
            ggml_tensor * ff = ggml_mul_mat(gctx, lw.fc2_w, ggml_gelu_erf(gctx, ggml_mul_mat(gctx, lw.fc1_w, rn)));
            h_ct = ggml_add(gctx, h_ct, ggml_mul(gctx, ff, lw.ls2));
        }

        // 3. 25 Hz -> 12.5 Hz causal Conv1d(512->512, k=4, s=2, no bias)
        ggml_tensor * h_lc = ggml_cont(gctx, ggml_transpose(gctx, h_ct)); // [T25, 512]
        ggml_tensor * emb_lc = mimi_causal_conv1d_lc(gctx, h_lc, down_w, nullptr, 2); // [T125, 512]
        ggml_tensor * emb_ct = ggml_cont(gctx, ggml_transpose(gctx, emb_lc));          // [512, T125]
        ggml_set_output(emb_ct);
        ggml_build_forward_expand(gf, emb_ct);

        ggml_gallocr_t allocr = shared_allocr ? shared_allocr : own_allocr;
        if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(gctx);
            return {};
        }

        ggml_backend_tensor_set(t_wav, pcm_24k, 0, static_cast<size_t>(L0) * sizeof(float));
        std::vector<int32_t> pos(static_cast<size_t>(T25));
        std::iota(pos.begin(), pos.end(), 0);
        ggml_backend_tensor_set(t_pos, pos.data(), 0, pos.size() * sizeof(int32_t));

        std::vector<ggml_fp16_t> mask(static_cast<size_t>(T25) * static_cast<size_t>(T25));
        const ggml_fp16_t f16_z = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t f16_n = ggml_fp32_to_fp16(-INFINITY);
        for (int64_t i = 0; i < T25; ++i) {
            for (int64_t j = 0; j < T25; ++j) {
                const bool ok = (j <= i) && ((i - j) < sliding_window);
                mask[static_cast<size_t>(i * T25 + j)] = ok ? f16_z : f16_n;
            }
        }
        ggml_backend_tensor_set(t_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(gctx);
            return {};
        }

        const int T125 = static_cast<int>(emb_ct->ne[1]);
        std::vector<float> emb_host(static_cast<size_t>(T125) * static_cast<size_t>(hidden_size));
        ggml_backend_tensor_get(emb_ct, emb_host.data(), 0, emb_host.size() * sizeof(float));
        ggml_free(gctx);

        // Trim to ceil(n_samples / 1920) frames (exact match to Qwen3TTSTokenizerV2Model.encode)
        const int target_frames = std::min(T125, static_cast<int>((n_samples + static_cast<size_t>(downsample_rate) - 1u) /
                                                                  static_cast<size_t>(downsample_rate)));
        out_frames = target_frames;

        // 4. Split-RVQ Euclidean nearest-neighbor quantization (1 semantic + 15 acoustic)
        std::vector<int32_t> codes(static_cast<size_t>(target_frames) * static_cast<size_t>(num_quantizers), 0);
        std::vector<float> proj_sem(static_cast<size_t>(codebook_dim));
        std::vector<float> proj_ac(static_cast<size_t>(codebook_dim));

        for (int t = 0; t < target_frames; ++t) {
            const float * ft = emb_host.data() + static_cast<size_t>(t) * static_cast<size_t>(hidden_size);
            int32_t * out_fr = codes.data() + static_cast<size_t>(t) * static_cast<size_t>(num_quantizers);

            // Semantic CB0
            for (int d = 0; d < codebook_dim; ++d) {
                const float * wr = sem_in_proj.data() + static_cast<size_t>(d) * static_cast<size_t>(hidden_size);
                float acc = 0.0f;
                for (int c = 0; c < hidden_size; ++c) acc += wr[c] * ft[c];
                proj_sem[static_cast<size_t>(d)] = acc;
            }
            out_fr[0] = nearest_codebook_entry(proj_sem.data(), sem_cb.data(), sem_cb_norm2.data(),
                                               codebook_size, codebook_dim);

            // Acoustic CB1..15 (residual quantization on independent acoustic projection)
            for (int d = 0; d < codebook_dim; ++d) {
                const float * wr = ac_in_proj.data() + static_cast<size_t>(d) * static_cast<size_t>(hidden_size);
                float acc = 0.0f;
                for (int c = 0; c < hidden_size; ++c) acc += wr[c] * ft[c];
                proj_ac[static_cast<size_t>(d)] = acc;
            }
            for (int q = 0; q < num_quantizers - 1; ++q) {
                const auto & cb = ac_cbs[static_cast<size_t>(q)];
                const auto & n2 = ac_cb_norm2s[static_cast<size_t>(q)];
                const int32_t idx = nearest_codebook_entry(proj_ac.data(), cb.data(), n2.data(),
                                                           codebook_size, codebook_dim);
                out_fr[q + 1] = idx;
                const float * e = cb.data() + static_cast<size_t>(idx) * static_cast<size_t>(codebook_dim);
                for (int d = 0; d < codebook_dim; ++d) {
                    proj_ac[static_cast<size_t>(d)] -= e[d];
                }
            }
        }

        if (encode_ms_out) {
            *encode_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return codes;
    }
};

Qwen3TtsEncoder12Hz::Qwen3TtsEncoder12Hz() : impl_(std::make_unique<Impl>()) {}
Qwen3TtsEncoder12Hz::~Qwen3TtsEncoder12Hz() = default;

bool Qwen3TtsEncoder12Hz::load(const std::string & gguf_path, BreezeTtsLoadOptions opts, std::string * err) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->reset();

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp = {true, &meta_ctx};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx || !meta_ctx) {
        if (err) *err = "Qwen3TtsEncoder12Hz: failed to open GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }

    impl_->sample_rate     = static_cast<int>(get_u32_kv(gctx, "enc.sample_rate", 24000));
    impl_->downsample_rate = static_cast<int>(get_u32_kv(gctx, "enc.downsample_rate", 1920));
    impl_->num_quantizers  = static_cast<int>(get_u32_kv(gctx, "enc.num_quantizers", 16));
    impl_->codebook_size   = static_cast<int>(get_u32_kv(gctx, "enc.codebook_size", 2048));
    impl_->codebook_dim    = static_cast<int>(get_u32_kv(gctx, "enc.codebook_dim", 256));
    impl_->hidden_size     = static_cast<int>(get_u32_kv(gctx, "enc.hidden_size", 512));
    impl_->inter_size      = static_cast<int>(get_u32_kv(gctx, "enc.inter_size", 2048));
    impl_->n_layers        = static_cast<int>(get_u32_kv(gctx, "enc.n_layers", 8));
    impl_->n_heads         = static_cast<int>(get_u32_kv(gctx, "enc.n_heads", 8));
    impl_->head_dim        = static_cast<int>(get_u32_kv(gctx, "enc.head_dim", 64));
    impl_->sliding_window  = static_cast<int>(get_u32_kv(gctx, "enc.sliding_window", 250));
    impl_->norm_eps        = get_f32_kv(gctx, "enc.norm_eps", 1e-5f);
    impl_->rope_theta      = get_f32_kv(gctx, "enc.rope_theta", 10000.0f);

    impl_->backend = create_backend(opts, impl_->owns_backend, impl_->bname);
    if (!impl_->backend) {
        if (err) *err = "Qwen3TtsEncoder12Hz: failed to initialize backend";
        gguf_free(gctx); ggml_free(meta_ctx);
        return false;
    }
    impl_->is_gpu = !ggml_backend_is_cpu(impl_->backend);
    impl_->shared_allocr = static_cast<ggml_gallocr_t>(opts.shared_allocr);
    if (!impl_->shared_allocr) {
        impl_->own_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
    }

    auto is_host_vq = [](const char * nm) {
        return std::strncmp(nm, "enc.vq.", 7) == 0;
    };

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    impl_->wctx = ggml_init({ggml_tensor_overhead() * (static_cast<size_t>(n_tensors) + 16u), nullptr, true});
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * nm = gguf_get_tensor_name(gctx, i);
        if (is_host_vq(nm)) continue;
        ggml_tensor * src = ggml_get_tensor(meta_ctx, nm);
        if (!src) continue;
        ggml_tensor * dst = ggml_dup_tensor(impl_->wctx, src);
        ggml_set_name(dst, nm);
    }

    impl_->wbuf = ggml_backend_alloc_ctx_tensors(impl_->wctx, impl_->backend);
    if (!impl_->wbuf) {
        if (err) *err = "Qwen3TtsEncoder12Hz: backend weight allocation failed";
        gguf_free(gctx); ggml_free(meta_ctx); impl_->reset();
        return false;
    }
    impl_->wbytes = ggml_backend_buffer_get_size(impl_->wbuf);

    impl_->zctx = ggml_init({ggml_tensor_overhead() * 4u, nullptr, true});
    impl_->zero_pad_pool = ggml_new_tensor_2d(impl_->zctx, GGML_TYPE_F32, 64, 1024);
    impl_->zbuf = ggml_backend_alloc_ctx_tensors(impl_->zctx, impl_->backend);
    if (!impl_->zbuf) {
        if (err) *err = "Qwen3TtsEncoder12Hz: zero pad pool allocation failed";
        gguf_free(gctx); ggml_free(meta_ctx); impl_->reset();
        return false;
    }
    {
        std::vector<float> z(64u * 1024u, 0.0f);
        ggml_backend_tensor_set(impl_->zero_pad_pool, z.data(), 0, z.size() * sizeof(float));
    }

    try {
        std::ifstream ifs(gguf_path, std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot reopen encoder GGUF");
        const size_t data_off = gguf_get_data_offset(gctx);

        auto read_f32_vec = [&](const std::string & nm) -> std::vector<float> {
            const int64_t tid = gguf_find_tensor(gctx, nm.c_str());
            if (tid < 0) throw std::runtime_error("missing encoder tensor " + nm);
            ggml_tensor * t = ggml_get_tensor(meta_ctx, nm.c_str());
            if (!t || t->type != GGML_TYPE_F32) throw std::runtime_error("expected F32 for " + nm);
            const size_t off = data_off + gguf_get_tensor_offset(gctx, tid);
            const size_t n   = static_cast<size_t>(ggml_nelements(t));
            std::vector<float> out(n);
            ifs.seekg(static_cast<std::streamoff>(off));
            ifs.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(n * sizeof(float)));
            return out;
        };
        auto compute_norm2 = [&](const std::vector<float> & cb) -> std::vector<float> {
            const int K = impl_->codebook_size;
            const int D = impl_->codebook_dim;
            std::vector<float> n2(static_cast<size_t>(K), 0.0f);
            for (int k = 0; k < K; ++k) {
                const float * e = cb.data() + static_cast<size_t>(k) * static_cast<size_t>(D);
                float acc = 0.0f;
                for (int d = 0; d < D; ++d) acc += e[d] * e[d];
                n2[static_cast<size_t>(k)] = acc;
            }
            return n2;
        };

        impl_->sem_in_proj  = read_f32_vec("enc.vq.sem.in_proj.w");
        impl_->sem_cb       = read_f32_vec("enc.vq.sem.cb");
        impl_->sem_cb_norm2 = compute_norm2(impl_->sem_cb);
        impl_->ac_in_proj   = read_f32_vec("enc.vq.ac.in_proj.w");
        impl_->ac_cbs.resize(static_cast<size_t>(impl_->num_quantizers - 1));
        impl_->ac_cb_norm2s.resize(static_cast<size_t>(impl_->num_quantizers - 1));
        for (int q = 0; q < impl_->num_quantizers - 1; ++q) {
            impl_->ac_cbs[static_cast<size_t>(q)]       = read_f32_vec("enc.vq.ac.cb." + std::to_string(q));
            impl_->ac_cb_norm2s[static_cast<size_t>(q)] = compute_norm2(impl_->ac_cbs[static_cast<size_t>(q)]);
        }

        std::vector<uint8_t> staging;
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * nm = gguf_get_tensor_name(gctx, i);
            ggml_tensor * dst = ggml_get_tensor(impl_->wctx, nm);
            if (!dst) continue;
            const size_t off = data_off + gguf_get_tensor_offset(gctx, i);
            const size_t sz  = gguf_get_tensor_size(gctx, i);
            staging.resize(sz);
            ifs.seekg(static_cast<std::streamoff>(off));
            ifs.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(sz));
            ggml_backend_tensor_set(dst, staging.data(), 0, sz);
        }

        auto req = [&](const std::string & nm) -> ggml_tensor * {
            ggml_tensor * t = ggml_get_tensor(impl_->wctx, nm.c_str());
            if (!t) throw std::runtime_error("missing encoder GPU tensor " + nm);
            return t;
        };

        impl_->c0_w = req("enc.seanet.c0.w");
        impl_->c0_b = req("enc.seanet.c0.b");
        const int strides[4] = {4, 5, 6, 8};
        for (int s = 0; s < 4; ++s) {
            const std::string p = "enc.seanet.s" + std::to_string(s) + ".";
            auto & st = impl_->stages[static_cast<size_t>(s)];
            st.r1_w = req(p + "r1.w"); st.r1_b = req(p + "r1.b");
            st.r2_w = req(p + "r2.w"); st.r2_b = req(p + "r2.b");
            st.down_w = req(p + "down.w"); st.down_b = req(p + "down.b");
            st.stride = strides[s];
        }
        impl_->c_out_w = req("enc.seanet.c_out.w");
        impl_->c_out_b = req("enc.seanet.c_out.b");

        impl_->xfmr_layers.resize(static_cast<size_t>(impl_->n_layers));
        for (int l = 0; l < impl_->n_layers; ++l) {
            const std::string p = "enc.xfmr.blk." + std::to_string(l) + ".";
            auto & lw = impl_->xfmr_layers[static_cast<size_t>(l)];
            lw.ln1_w = req(p + "ln1.w"); lw.ln1_b = req(p + "ln1.b");
            lw.q_w   = req(p + "q.w");   lw.k_w   = req(p + "k.w");
            lw.v_w   = req(p + "v.w");   lw.o_w   = req(p + "o.w");
            lw.ls1   = req(p + "ls1");
            lw.ln2_w = req(p + "ln2.w"); lw.ln2_b = req(p + "ln2.b");
            lw.fc1_w = req(p + "fc1.w"); lw.fc2_w = req(p + "fc2.w");
            lw.ls2   = req(p + "ls2");
        }
        impl_->down_w = req("enc.down.w");
    } catch (const std::exception & e) {
        if (err) *err = std::string("Qwen3TtsEncoder12Hz: ") + e.what();
        gguf_free(gctx); ggml_free(meta_ctx); impl_->reset();
        return false;
    }

    gguf_free(gctx);
    ggml_free(meta_ctx);
    return true;
}

void Qwen3TtsEncoder12Hz::unload() { std::lock_guard<std::mutex> lk(impl_->mu); impl_->reset(); }
bool Qwen3TtsEncoder12Hz::is_loaded() const noexcept { return impl_->wbuf != nullptr; }
const std::string & Qwen3TtsEncoder12Hz::backend_name() const noexcept { return impl_->bname; }
void Qwen3TtsEncoder12Hz::set_shared_allocr(void * shared) noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->shared_allocr = static_cast<ggml_gallocr_t>(shared);
}
size_t Qwen3TtsEncoder12Hz::weight_bytes() const noexcept { return impl_->wbytes; }

std::vector<int32_t> Qwen3TtsEncoder12Hz::encode(const float * pcm_24k, size_t n_samples,
                                                 int & out_frames, double * encode_ms_out) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->encode_locked(pcm_24k, n_samples, out_frames, encode_ms_out);
}

std::vector<int32_t> Qwen3TtsEncoder12Hz::encode_wav_file(const std::string & wav_path,
                                                          int & out_frames,
                                                          double * encode_ms_out,
                                                          std::string * err) const {
    out_frames = 0;
    std::vector<float> pcm;
    uint32_t sr = 0;
    if (!io::read_wav_file(wav_path, pcm, sr) || pcm.empty()) {
        if (err) *err = "Failed to read WAV file: " + wav_path;
        return {};
    }
    if (sr != 24000u) {
        pcm = resample_to_24k(pcm, sr);
    }
    return encode(pcm.data(), pcm.size(), out_frames, encode_ms_out);
}

// ============================================================================
// BreezeTtsModel (Engine #21: T5Gemma2 26L + Qwen3 28L + Llama3 12L Depth Decoder)
// ============================================================================
struct BreezeTtsModel::Impl {
    static constexpr int kMaxBackboneSeq = 1536;
    static constexpr int kMaxDepthSeq    = 16;

    BreezeTtsConfig       cfg;
    BreezeBpeTokenizer    tok;
    std::string           model_path;

    ggml_backend_t        backend       = nullptr;
    bool                  owns_backend  = false;
    std::string           bname         = "none";
    ggml_context *        wctx          = nullptr;
    ggml_backend_buffer_t wbuf          = nullptr;
    ggml_gallocr_t        own_allocr    = nullptr;
    ggml_gallocr_t        shared_allocr = nullptr;
    size_t                wbytes        = 0;

    // Zero-copy read-only GGUF mmap + optional host-CPU Text Encoder (te.* = 377 MiB kept OFF GPU VRAM & 0 MiB anon RAM!)
    platform::MappedFile  mapped;
    ggml_backend_t        te_backend    = nullptr;
    ggml_context *        te_wctx       = nullptr;
    ggml_backend_buffer_t te_wbuf       = nullptr;
    ggml_gallocr_t        te_allocr     = nullptr;
    size_t                te_mmap_begin = 0;
    size_t                te_mmap_end   = 0;
    bool                  use_te_cpu    = true; // GGML_ARIFI_BREEZE_TE_CPU=0|1 (default ON when Vulkan + mmap active)
    bool                  use_te_evict  = true; // GGML_ARIFI_BREEZE_TE_EVICT=0|1 (evict te.* RssFile after TE runs)

    bool                  use_fused         = true; // GGML_ARIFI_BREEZE_FUSE=0|1
    bool                  use_dd_chain      = true; // GGML_ARIFI_BREEZE_DD_CHAIN=0|1
    bool                  use_dd_4d         = true; // GGML_ARIFI_BREEZE_DD_4D=0|1 (batched 3D SET_ROWS + 4D FlashAttn!)
    bool                  use_rope_set_rows = true; // GGML_ARIFI_BREEZE_ROPE_SET_ROWS=0|1 (I64 + VIEW for ROPE_VIEW_SET_ROWS)
    bool                  use_dd_gpu_inproj = true; // GGML_ARIFI_BREEZE_GPU_INPROJ=0|1 (GPU dd.in_proj + cb0 lookup in dd_chain)
    bool                  use_bb_cache      = true; // GGML_ARIFI_BREEZE_BB_CACHE=0|1 (bucketed 28L backbone decode graph cache)
    bool                  use_bb_4d         = true; // GGML_ARIFI_BREEZE_BB_4D=0|1 (batched 4D FlashAttn in cached backbone decode)
    bool                  use_bb_ref_cache  = true; // GGML_ARIFI_BREEZE_REF_KV_CACHE=0|1 (reuse ref_text+ref_audio prefix KV!)
    int                   dd_cfg_cutoff     = 15;   // GGML_ARIFI_BREEZE_DD_CFG_CUTOFF=1..15 (default 15 = full CFG across all 15 depth steps)

    // Lazy disk-seek parameters for te.emb.w [262158, 1152] Q8_0 (0 MiB VRAM & 0 MiB RAM!)
    size_t                te_emb_file_off  = 0;
    size_t                te_emb_row_bytes = 0;
    std::vector<float>    te_eoi_emb; // [1152]

    // Host Q8_0 audio codebook table dd.emb.w [32816, 2048] (68 MiB CPU RAM)
    HostQ8Table           dd_emb_host;
    std::vector<float>    dd_in_proj_host;  // [1024, 2048] F32 (8 MiB, for CPU projection of hidden state)
    std::vector<float>    dd_cb0_proj_host; // Pre-projected CB0 embeddings [2048, 1024] (eliminates 2.1M MACs/f on CPU)
    std::vector<float>    dd_gumbel_buf;    // Reusable Gumbel buffer (eliminates per-frame heap alloc)

    // T5Gemma2 Text Encoder (26L)
    struct TeLayer {
        ggml_tensor * pre_attn_ln = nullptr, * post_attn_ln = nullptr;
        ggml_tensor * pre_ff_ln   = nullptr, * post_ff_ln   = nullptr;
        ggml_tensor * q_norm      = nullptr, * k_norm       = nullptr;
        ggml_tensor * q_w         = nullptr, * k_w          = nullptr, * v_w = nullptr;
        ggml_tensor * qkv_w       = nullptr;
        ggml_tensor * o_w         = nullptr;
        ggml_tensor * gate_w      = nullptr, * up_w         = nullptr;
        ggml_tensor * gate_up_w   = nullptr;
        ggml_tensor * down_w      = nullptr;
        bool          is_full     = false;
    };
    std::vector<TeLayer>  te_layers;
    ggml_tensor *         te_norm_w = nullptr;
    ggml_tensor *         te_proj_w = nullptr;

    // Qwen3 Backbone (28L)
    struct BbLayer {
        ggml_tensor * ln1_w     = nullptr, * ln2_w  = nullptr;
        ggml_tensor * q_norm    = nullptr, * k_norm = nullptr;
        ggml_tensor * q_w       = nullptr, * k_w    = nullptr, * v_w = nullptr;
        ggml_tensor * qkv_w     = nullptr;
        ggml_tensor * o_w       = nullptr;
        ggml_tensor * gate_w    = nullptr, * up_w   = nullptr;
        ggml_tensor * gate_up_w = nullptr;
        ggml_tensor * down_w    = nullptr;
    };
    std::vector<BbLayer>  bb_layers;
    ggml_tensor *         bb_norm_w    = nullptr;
    ggml_tensor *         bb_lm_head_w = nullptr;

    // Llama3 Depth Decoder (12L)
    struct DdLayer {
        ggml_tensor * ln1_w     = nullptr, * ln2_w = nullptr;
        ggml_tensor * q_w       = nullptr, * k_w   = nullptr, * v_w = nullptr;
        ggml_tensor * qkv_w     = nullptr;
        ggml_tensor * o_w       = nullptr;
        ggml_tensor * gate_w    = nullptr, * up_w  = nullptr;
        ggml_tensor * gate_up_w = nullptr;
        ggml_tensor * down_w    = nullptr;
    };
    std::vector<DdLayer>        dd_layers;
    ggml_tensor *               dd_norm_w = nullptr;
    std::vector<ggml_tensor *>  dd_lm_heads; // 15 x [1024, 2048]

    // Static GPU helper tensors (Llama3 freq_factors, pre-projected dd_emb_gpu[0..14], dd const pos/mask, dd_in_proj_gpu)
    ggml_context *              dd_const_ctx = nullptr;
    ggml_backend_buffer_t       dd_const_buf = nullptr;
    ggml_tensor *               dd_freq_factors = nullptr; // [64] F32
    ggml_tensor *               dd_in_proj_gpu  = nullptr; // [2048, 1024] F16 (4 MiB, eliminates 6.3M CPU MACs/frame)
    std::vector<ggml_tensor *>  dd_emb_gpu;                // 15 x [1024, 2048] F16
    ggml_tensor *               dd_mask0 = nullptr;        // [2, 2] F16 causal mask
    std::array<ggml_tensor *, 3> dd_pos0_b = {nullptr, nullptr, nullptr}; // [2*B] I32 ([0,1], [0,1,0,1], [0,1,0,1,0,1])
    std::array<std::array<ggml_tensor *, 15>, 3> dd_pos1_b{};             // [B] I32 for step 1..14
    ggml_tensor *               dd_pos0_single2     = nullptr; // [2] I32 = {0, 1}
    ggml_tensor *               dd_pos0_single2_i64 = nullptr; // [2] I64 = {0, 1} (for ROPE_VIEW_SET_ROWS)
    std::array<ggml_tensor *, 15> dd_pos1_single1{};           // [1] I32 = {step + 1}
    std::array<ggml_tensor *, 15> dd_pos1_single1_i64{};       // [1] I64 = {step + 1} (for ROPE_VIEW_SET_ROWS)
    std::vector<ggml_tensor *>  dd_k_batched;                  // 12 x [dd_nk*dd_hd, kMaxDepthSeq, 3] F16
    std::vector<ggml_tensor *>  dd_v_batched;                  // 12 x [dd_nk*dd_hd, kMaxDepthSeq, 3] F16
    std::vector<ggml_tensor *>  dd_k_batched_b2;               // 12 x [dd_nk*dd_hd, kMaxDepthSeq, 2] F16 (leaf for B=2 fusion)
    std::vector<ggml_tensor *>  dd_v_batched_b2;               // 12 x [dd_nk*dd_hd, kMaxDepthSeq, 2] F16

    // Unified 3D F16 Backbone KV pool: dynamically sized (starts at seq_cap=512 -> 176 MiB for B=3, -352 MiB vs static 1536!)
    // and grows to 1024/1536 only when a long prompt/utterance requires it.
    struct BbKvPool {
        ggml_context *        ctx     = nullptr;
        ggml_backend_buffer_t buf     = nullptr;
        int                   max_b   = 0;
        int                   seq_cap = 0;
        std::vector<ggml_tensor *> k, v; // 28 x [nk*hd, seq_cap, max_b] F16
        void free_all() {
            if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
            if (ctx) { ggml_free(ctx); ctx = nullptr; }
            k.clear(); v.clear();
            max_b = 0;
            seq_cap = 0;
        }
    };
    BbKvPool bb_kv;
    std::array<std::string, 3> bb_prefix_key{};
    std::array<int, 3>         bb_prefix_len{0, 0, 0};

    // Persistent F16 Depth Decoder KV caches per branch (tiny 110 KB/branch, used when B==1 or !use_dd_4d)
    struct BranchKv {
        ggml_context *        ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        std::vector<ggml_tensor *> dd_k, dd_v; // 12 x [dd_nk*dd_hd, kMaxDepthSeq] F16
        void free_all() {
            if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
            if (ctx) { ggml_free(ctx); ctx = nullptr; }
            dd_k.clear(); dd_v.clear();
        }
    };
    std::array<BranchKv, 3> kv_branches;

    // Bucketed cached 28-layer Backbone Decode graph (32-frame KV cap buckets -> 97% fewer graph builds & 100% Vulkan prepass cache hits)
    struct BbDecodeCache {
        ggml_context *        ctx       = nullptr;
        ggml_cgraph *         gf        = nullptr;
        ggml_gallocr_t        allocr    = nullptr;
        ggml_tensor *         t_emb     = nullptr; // [2048, B] F32
        ggml_tensor *         t_pos     = nullptr; // [B] I32
        ggml_tensor *         t_pos_i64 = nullptr; // [1, B] I64 (or [1] I64 when B==1)
        ggml_tensor *         t_mask4d  = nullptr; // [cap_max, 1, 1, B] F16 (when use_bb_4d && B>=2)
        std::array<ggml_tensor *, 3> t_masks = {nullptr, nullptr, nullptr}; // [cap_b, 1] F16 (when B==1 or !use_bb_4d)
        ggml_tensor *         t_last_h  = nullptr; // [2048, B] F32
        ggml_tensor *         t_logits  = nullptr; // [2052, B] F32
        int                   B         = 0;
        int                   kv_max_b  = 0;
        bool                  is_4d     = false;
        std::array<int, 3>    caps      = {0, 0, 0};
        void free_all() {
            if (allocr) { ggml_gallocr_free(allocr); allocr = nullptr; }
            if (ctx) { ggml_free(ctx); ctx = nullptr; }
            gf = nullptr;
            t_emb = t_pos = t_pos_i64 = t_mask4d = t_last_h = t_logits = nullptr;
            t_masks = {nullptr, nullptr, nullptr};
            B = 0; kv_max_b = 0; is_4d = false; caps = {0, 0, 0};
        }
    };
    BbDecodeCache bb_cache;

    // Cached single-submit 15-step chained Depth Decoder graph (keyed by B in {1,2,3} and eff_top_k)
    struct DdChain {
        ggml_context *        ctx      = nullptr;
        ggml_cgraph *         gf       = nullptr;
        ggml_gallocr_t        allocr   = nullptr;
        ggml_tensor *         t_emb0     = nullptr; // [1024, 2*B] F32 (when !gpu_inproj)
        ggml_tensor *         t_bb_h     = nullptr; // [2048, B] F32 (when gpu_inproj)
        ggml_tensor *         t_cb0      = nullptr; // [1] I32 (when gpu_inproj)
        ggml_tensor *         t_cfg_w    = nullptr; // [B] F32
        ggml_tensor *         t_inv_temp = nullptr; // [1, 1] F32
        ggml_tensor *         t_gumbel   = nullptr; // [2048, 15] F32
        ggml_tensor *         t_out      = nullptr; // [15] I32
        int                   B          = 0;
        int                   top_k      = -1;
        bool                  gpu_inproj = false;
        void free_all() {
            if (allocr) { ggml_gallocr_free(allocr); allocr = nullptr; }
            if (ctx) { ggml_free(ctx); ctx = nullptr; }
            gf = nullptr; t_emb0 = t_bb_h = t_cb0 = t_cfg_w = t_inv_temp = t_gumbel = t_out = nullptr;
            B = 0; top_k = -1; gpu_inproj = false;
        }
    };
    DdChain dd_chain;

    // Shared or owned 12.5 Hz -> 24 kHz RVQ speech decoder + optional Mimi encoder + ref code cache
    Qwen3TtsDecoder12Hz                                owned_decoder;
    Qwen3TtsDecoder12Hz *                              active_decoder = nullptr;
    std::unique_ptr<Qwen3TtsDecoder12Hz::StreamState>  dec_stream;
    Qwen3TtsEncoder12Hz   encoder;
    struct RefCacheEntry {
        uint64_t             file_size = 0;
        int64_t              mtime_ns  = 0;
        int                  frames    = 0;
        std::vector<int32_t> codes;
    };
    std::unordered_map<std::string, RefCacheEntry> ref_cache;
    // Persistent bounded T5Gemma2 segment embedding cache (ref_text + repeat prompts = 0.0 ms across turns, < 2 MiB RAM)
    std::unordered_map<std::string, std::vector<float>> te_seg_cache;

    mutable std::mutex mu;

    ~Impl() { reset(); }

    void reset() {
        dd_chain.free_all();
        bb_cache.free_all();
        bb_kv.free_all();
        for (auto & kv : kv_branches) kv.free_all();
        if (dd_const_buf) { ggml_backend_buffer_free(dd_const_buf); dd_const_buf = nullptr; }
        if (dd_const_ctx) { ggml_free(dd_const_ctx); dd_const_ctx = nullptr; }
        dd_freq_factors = nullptr;
        dd_in_proj_gpu  = nullptr;
        dd_emb_gpu.clear();
        dd_mask0 = nullptr;
        dd_pos0_b = {nullptr, nullptr, nullptr};
        dd_pos0_single2 = nullptr;
        dd_pos0_single2_i64 = nullptr;
        for (auto & a : dd_pos1_b) a.fill(nullptr);
        dd_pos1_single1.fill(nullptr);
        dd_pos1_single1_i64.fill(nullptr);
        dd_k_batched.clear();
        dd_v_batched.clear();
        dd_k_batched_b2.clear();
        dd_v_batched_b2.clear();
        ref_cache.clear();
        te_seg_cache.clear();
        bb_prefix_key = {};
        bb_prefix_len = {0, 0, 0};

        if (te_allocr)  { ggml_gallocr_free(te_allocr); te_allocr = nullptr; }
        if (te_wbuf)    { ggml_backend_buffer_free(te_wbuf); te_wbuf = nullptr; }
        if (te_wctx)    { ggml_free(te_wctx); te_wctx = nullptr; }
        if (te_backend) { ggml_backend_free(te_backend); te_backend = nullptr; }
        dd_emb_host.mapped_ptr = nullptr;
        dd_emb_host.data.clear();
        te_mmap_begin = 0;
        te_mmap_end   = 0;
        mapped.close();

        if (own_allocr) { ggml_gallocr_free(own_allocr); own_allocr = nullptr; }
        if (wbuf) { ggml_backend_buffer_free(wbuf); wbuf = nullptr; }
        if (wctx) { ggml_free(wctx); wctx = nullptr; }

        dec_stream.reset();
        owned_decoder.unload();
        active_decoder = nullptr;
        encoder.unload();

        if (backend && owns_backend) ggml_backend_free(backend);
        backend = nullptr;
        owns_backend = false;
        bname = "none";
        wbytes = 0;
        te_layers.clear();
        bb_layers.clear();
        dd_layers.clear();
        dd_lm_heads.clear();
        te_eoi_emb.clear();
        dd_emb_host = {};
        dd_in_proj_host.clear();
        dd_cb0_proj_host.clear();
        dd_gumbel_buf.clear();
    }

    bool ensure_bb_kv(int need_b, int need_seq = 512, bool exact_b = false) {
        static const bool exact_kv_b_enabled = []() {
            const char * e = std::getenv("GGML_ARIFI_BREEZE_EXACT_KV_B");
            return !(e && e[0] == '0');
        }();
        const int target_b = exact_kv_b_enabled
            ? std::clamp(need_b, 1, 3)
            : ((need_b > 1) ? 3 : 1);
        int target_seq = 512;
        if (need_seq > 512) target_seq = 1024;
        if (need_seq > 1024) target_seq = kMaxBackboneSeq;
        const bool b_ok = (exact_b && exact_kv_b_enabled) ? (bb_kv.max_b == target_b) : (bb_kv.max_b >= target_b);
        if (bb_kv.buf && b_ok && bb_kv.seq_cap >= target_seq) return true;
        target_seq = std::max(target_seq, bb_kv.seq_cap);
        bb_cache.free_all();
        bb_kv.free_all();
        bb_prefix_key = {};
        bb_prefix_len = {0, 0, 0};
        const size_t nt = static_cast<size_t>(cfg.bb_n_layers) * 2u;
        bb_kv.ctx = ggml_init({ggml_tensor_overhead() * (nt + 8u), nullptr, true});
        if (!bb_kv.ctx) return false;
        bb_kv.k.resize(static_cast<size_t>(cfg.bb_n_layers));
        bb_kv.v.resize(static_cast<size_t>(cfg.bb_n_layers));
        for (int l = 0; l < cfg.bb_n_layers; ++l) {
            bb_kv.k[static_cast<size_t>(l)] = ggml_new_tensor_3d(
                bb_kv.ctx, GGML_TYPE_F16, cfg.bb_n_kv_heads * cfg.bb_head_dim, target_seq, target_b);
            bb_kv.v[static_cast<size_t>(l)] = ggml_new_tensor_3d(
                bb_kv.ctx, GGML_TYPE_F16, cfg.bb_n_kv_heads * cfg.bb_head_dim, target_seq, target_b);
        }
        bb_kv.buf = ggml_backend_alloc_ctx_tensors(bb_kv.ctx, backend);
        if (!bb_kv.buf) {
            bb_kv.free_all();
            return false;
        }
        // Zero-initialize so masked future KV slots in bucketed FlashAttn never hold NaN/Inf.
        ggml_backend_buffer_clear(bb_kv.buf, 0);
        bb_kv.max_b   = target_b;
        bb_kv.seq_cap = target_seq;
        return true;
    }

    bool ensure_kv_branch(int b) {
        if (b < 0 || b >= 3) return false;
        if (!ensure_bb_kv(b + 1)) return false;
        if (kv_branches[static_cast<size_t>(b)].buf) return true;
        auto & kv = kv_branches[static_cast<size_t>(b)];
        const size_t nt = static_cast<size_t>(cfg.dd_n_layers) * 2u;
        kv.ctx = ggml_init({ggml_tensor_overhead() * (nt + 8u), nullptr, true});
        if (!kv.ctx) return false;

        kv.dd_k.resize(static_cast<size_t>(cfg.dd_n_layers));
        kv.dd_v.resize(static_cast<size_t>(cfg.dd_n_layers));
        for (int l = 0; l < cfg.dd_n_layers; ++l) {
            kv.dd_k[static_cast<size_t>(l)] = ggml_new_tensor_2d(
                kv.ctx, GGML_TYPE_F16, cfg.dd_n_kv_heads * cfg.dd_head_dim, kMaxDepthSeq);
            kv.dd_v[static_cast<size_t>(l)] = ggml_new_tensor_2d(
                kv.ctx, GGML_TYPE_F16, cfg.dd_n_kv_heads * cfg.dd_head_dim, kMaxDepthSeq);
        }
        kv.buf = ggml_backend_alloc_ctx_tensors(kv.ctx, backend);
        if (!kv.buf) {
            kv.free_all();
            return false;
        }
        return true;
    }

    // Zero-VRAM mmap / disk-seek lookup into te.emb.w [262158, 1152] Q8_0 + sqrt(1152) scaling + EOI override.
    bool lookup_te_embeddings(const std::vector<int32_t> & ids, std::vector<float> & out_embeds) const {
        const int H = cfg.te_hidden_size;
        const size_t L = ids.size();
        out_embeds.assign(L * static_cast<size_t>(H), 0.0f);
        if (L == 0) return true;

        const float emb_scale = std::sqrt(static_cast<float>(H));
        if (mapped.is_open() && te_emb_file_off < mapped.size()) {
            const uint8_t * base = mapped.data() + te_emb_file_off;
            const size_t avail = mapped.size() - te_emb_file_off;
            for (size_t i = 0; i < L; ++i) {
                const int32_t tid = ids[i];
                float * dst = out_embeds.data() + i * static_cast<size_t>(H);
                if (tid == cfg.te_eoi_token_id && static_cast<int>(te_eoi_emb.size()) == H) {
                    std::memcpy(dst, te_eoi_emb.data(), static_cast<size_t>(H) * sizeof(float));
                    continue;
                }
                if (tid < 0 || tid >= cfg.te_vocab_size) continue;
                const size_t rel = static_cast<size_t>(tid) * te_emb_row_bytes;
                if (rel + te_emb_row_bytes <= avail) {
                    dequant_q8_0_row(base + rel, H, dst, emb_scale, false);
                }
            }
            return true;
        }

        std::ifstream ifs(model_path, std::ios::binary);
        if (!ifs) return false;
        std::vector<uint8_t> row_buf(te_emb_row_bytes);

        for (size_t i = 0; i < L; ++i) {
            const int32_t tid = ids[i];
            float * dst = out_embeds.data() + i * static_cast<size_t>(H);
            if (tid == cfg.te_eoi_token_id && static_cast<int>(te_eoi_emb.size()) == H) {
                std::memcpy(dst, te_eoi_emb.data(), static_cast<size_t>(H) * sizeof(float));
                continue;
            }
            if (tid < 0 || tid >= cfg.te_vocab_size) continue;
            const size_t off = te_emb_file_off + static_cast<size_t>(tid) * te_emb_row_bytes;
            ifs.seekg(static_cast<std::streamoff>(off));
            ifs.read(reinterpret_cast<char *>(row_buf.data()), static_cast<std::streamsize>(te_emb_row_bytes));
            dequant_q8_0_row(row_buf.data(), H, dst, emb_scale, false);
        }
        return true;
    }

    // Run 26-layer bidirectional T5Gemma2 text encoder + projection on 1..N independent segments
    // in a SINGLE weight-pass using a block-diagonal attention mask (zero cross-segment contamination,
    // 2x-3x less memory traffic on CPU mmap offload and GPU!).
    bool run_text_encoder_segments_batch(const std::vector<std::vector<int32_t>> & seg_ids,
                                         std::vector<std::vector<float>> &         out_projs) {
        out_projs.assign(seg_ids.size(), {});
        std::vector<int32_t> flat_ids;
        std::vector<int32_t> pos;
        std::vector<int32_t> seg_of;
        int max_seg_len = 0;
        for (size_t s = 0; s < seg_ids.size(); ++s) {
            const int ls = static_cast<int>(seg_ids[s].size());
            if (ls > max_seg_len) max_seg_len = ls;
            for (int i = 0; i < ls; ++i) {
                flat_ids.push_back(seg_ids[s][static_cast<size_t>(i)]);
                pos.push_back(i);
                seg_of.push_back(static_cast<int32_t>(s));
            }
        }
        const int L = static_cast<int>(flat_ids.size());
        if (L <= 0) return true;

        std::vector<float> in_emb;
        if (!lookup_te_embeddings(flat_ids, in_emb)) return false;

        const bool multi_seg = (seg_ids.size() > 1u);
        const bool need_slide_mask = multi_seg || (max_seg_len > (cfg.te_sliding_window + 1) / 2);
        const bool need_full_mask  = multi_seg;

        const size_t max_nodes = 1024u + static_cast<size_t>(cfg.te_n_layers) * 48u;
        const size_t gmem_sz   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        ggml_context * gctx = ggml_init({gmem_sz, nullptr, true});
        if (!gctx) return false;

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);
        ggml_tensor * t_emb   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, cfg.te_hidden_size, L);
        ggml_tensor * t_pos   = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, L);
        ggml_tensor * t_fmask = need_full_mask  ? ggml_new_tensor_2d(gctx, GGML_TYPE_F16, L, L) : nullptr;
        ggml_tensor * t_smask = need_slide_mask ? ggml_new_tensor_2d(gctx, GGML_TYPE_F16, L, L) : nullptr;
        ggml_set_input(t_emb);
        ggml_set_input(t_pos);
        if (t_fmask) ggml_set_input(t_fmask);
        if (t_smask) ggml_set_input(t_smask);

        const int hd = cfg.te_head_dim;
        const int nh = cfg.te_n_heads;
        const int nk = cfg.te_n_kv_heads;
        const float attn_scale = 1.0f / std::sqrt(cfg.te_query_pre_attn);
        const float full_freq_scale = 1.0f / cfg.te_rope_factor_full;

        ggml_tensor * x = t_emb;
        for (int l = 0; l < cfg.te_n_layers; ++l) {
            const auto & lw = te_layers[static_cast<size_t>(l)];
            ggml_tensor * xn = rms_norm_w(gctx, x, lw.pre_attn_ln, cfg.te_rms_eps);

            ggml_tensor * q = nullptr;
            ggml_tensor * k = nullptr;
            ggml_tensor * v = nullptr;
            if (lw.qkv_w) {
                ggml_tensor * qkv = ggml_mul_mat(gctx, lw.qkv_w, xn);
                q = ggml_view_3d(gctx, qkv, hd, nh, L,
                                 static_cast<size_t>(hd) * sizeof(float), qkv->nb[1], 0);
                k = ggml_view_3d(gctx, qkv, hd, nk, L,
                                 static_cast<size_t>(hd) * sizeof(float), qkv->nb[1],
                                 static_cast<size_t>(nh * hd) * sizeof(float));
                v = ggml_view_3d(gctx, qkv, hd, nk, L,
                                 static_cast<size_t>(hd) * sizeof(float), qkv->nb[1],
                                 static_cast<size_t>((nh + nk) * hd) * sizeof(float));
            } else {
                q = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.q_w, xn), hd, nh, L);
                k = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.k_w, xn), hd, nk, L);
                v = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.v_w, xn), hd, nk, L);
            }

            q = rms_norm_w(gctx, q, lw.q_norm, cfg.te_rms_eps);
            k = rms_norm_w(gctx, k, lw.k_norm, cfg.te_rms_eps);

            const float theta = lw.is_full ? cfg.te_rope_theta_full : cfg.te_rope_theta_sliding;
            const float fsc   = lw.is_full ? full_freq_scale : 1.0f;
            q = ggml_rope_ext(gctx, q, t_pos, nullptr, hd, GGML_ROPE_TYPE_NEOX,
                              32768, theta, fsc, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, t_pos, nullptr, hd, GGML_ROPE_TYPE_NEOX,
                              32768, theta, fsc, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * qp = ggml_permute(gctx, q, 0, 2, 1, 3);
            ggml_tensor * kp = ggml_cpy(gctx, ggml_permute(gctx, k, 0, 2, 1, 3),
                                        ggml_new_tensor_3d(gctx, GGML_TYPE_F16, hd, L, nk));
            ggml_tensor * vp = ggml_cpy(gctx, ggml_permute(gctx, v, 0, 2, 1, 3),
                                        ggml_new_tensor_3d(gctx, GGML_TYPE_F16, hd, L, nk));
            ggml_tensor * ao = ggml_flash_attn_ext(gctx, qp, kp, vp,
                                                   lw.is_full ? t_fmask : t_smask,
                                                   attn_scale, 0.0f, 0.0f);
            ao = ggml_reshape_2d(gctx, ggml_is_contiguous(ao) ? ao : ggml_cont(gctx, ao), nh * hd, L);
            ggml_tensor * attn_h = rms_norm_w(gctx, ggml_mul_mat(gctx, lw.o_w, ao), lw.post_attn_ln, cfg.te_rms_eps);
            x = ggml_add(gctx, x, attn_h);

            ggml_tensor * rn = rms_norm_w(gctx, x, lw.pre_ff_ln, cfg.te_rms_eps);
            ggml_tensor * g = nullptr;
            ggml_tensor * u = nullptr;
            if (lw.gate_up_w) {
                ggml_tensor * gu = ggml_mul_mat(gctx, lw.gate_up_w, rn);
                g = ggml_view_2d(gctx, gu, cfg.te_inter_size, L, gu->nb[1], 0);
                u = ggml_view_2d(gctx, gu, cfg.te_inter_size, L, gu->nb[1],
                                 static_cast<size_t>(cfg.te_inter_size) * sizeof(float));
            } else {
                g = ggml_mul_mat(gctx, lw.gate_w, rn);
                u = ggml_mul_mat(gctx, lw.up_w, rn);
            }
            ggml_tensor * ff = ggml_mul_mat(gctx, lw.down_w, ggml_mul(gctx, ggml_gelu(gctx, g), u));
            ff = rms_norm_w(gctx, ff, lw.post_ff_ln, cfg.te_rms_eps);
            x = ggml_add(gctx, x, ff);
        }

        x = rms_norm_w(gctx, x, te_norm_w, cfg.te_rms_eps);
        ggml_tensor * proj = ggml_mul_mat(gctx, te_proj_w, x); // [2048, L]
        ggml_set_output(proj);
        ggml_build_forward_expand(gf, proj);

        ggml_backend_t run_be = te_backend ? te_backend : backend;
        ggml_gallocr_t allocr = te_allocr ? te_allocr : (shared_allocr ? shared_allocr : own_allocr);
        if (!run_be || !allocr || !ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(gctx);
            return false;
        }

        ggml_backend_tensor_set(t_emb, in_emb.data(), 0, in_emb.size() * sizeof(float));
        ggml_backend_tensor_set(t_pos, pos.data(), 0, pos.size() * sizeof(int32_t));

        const ggml_fp16_t f16_z = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t f16_n = ggml_fp32_to_fp16(-INFINITY);
        if (t_fmask) {
            std::vector<ggml_fp16_t> m(static_cast<size_t>(L) * static_cast<size_t>(L));
            for (int i = 0; i < L; ++i) {
                const int si = seg_of[static_cast<size_t>(i)];
                for (int j = 0; j < L; ++j) {
                    m[static_cast<size_t>(i * L + j)] = (si == seg_of[static_cast<size_t>(j)]) ? f16_z : f16_n;
                }
            }
            ggml_backend_tensor_set(t_fmask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
        }
        if (t_smask) {
            const int left_win  = (cfg.te_sliding_window + 1) / 2;
            const int right_win = cfg.te_sliding_window / 2 + 1;
            std::vector<ggml_fp16_t> m(static_cast<size_t>(L) * static_cast<size_t>(L));
            for (int i = 0; i < L; ++i) {
                const int si = seg_of[static_cast<size_t>(i)];
                const int pi = pos[static_cast<size_t>(i)];
                for (int j = 0; j < L; ++j) {
                    const bool same = (si == seg_of[static_cast<size_t>(j)]);
                    const int d = pi - pos[static_cast<size_t>(j)];
                    const bool ok = same && ((d >= 0 && d < left_win) || (d < 0 && -d < right_win));
                    m[static_cast<size_t>(i * L + j)] = ok ? f16_z : f16_n;
                }
            }
            ggml_backend_tensor_set(t_smask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
        }

        if (ggml_backend_graph_compute(run_be, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(gctx);
            return false;
        }

        const size_t H_out = static_cast<size_t>(cfg.bb_hidden_size);
        std::vector<float> flat_proj(static_cast<size_t>(L) * H_out);
        ggml_backend_tensor_get(proj, flat_proj.data(), 0, flat_proj.size() * sizeof(float));
        ggml_free(gctx);

        size_t off_tok = 0;
        for (size_t s = 0; s < seg_ids.size(); ++s) {
            const size_t ls = seg_ids[s].size();
            out_projs[s].assign(
                flat_proj.begin() + static_cast<std::ptrdiff_t>(off_tok * H_out),
                flat_proj.begin() + static_cast<std::ptrdiff_t>((off_tok + ls) * H_out));
            off_tok += ls;
        }
        return true;
    }

    bool run_text_encoder_segment(const std::vector<int32_t> & ids, std::vector<float> & out_proj) {
        std::vector<std::vector<float>> batch_out;
        if (!run_text_encoder_segments_batch({ids}, batch_out) || batch_out.empty()) return false;
        out_proj = std::move(batch_out[0]);
        return true;
    }

    // Sum all 16 codebook embeddings for one audio frame into dst[0..2047].
    void embed_audio_frame(const int32_t * frame16, float * dst) const {
        std::fill_n(dst, cfg.bb_hidden_size, 0.0f);
        for (int q = 0; q < cfg.num_codebooks; ++q) {
            const int row = frame16[q] + q * cfg.audio_vocab_size;
            dd_emb_host.dequant_row(row, dst, 1.0f, true);
        }
    }

    // Project a 2048-dim vector -> 1024-dim via dd_in_proj_host on CPU.
    void project_dd_input(const float * in2048, float * out1024) const {
        const int H = cfg.bb_hidden_size;
        const int D = cfg.dd_hidden_size;
        for (int r = 0; r < D; ++r) {
            const float * wr = dd_in_proj_host.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
            float acc = 0.0f;
            for (int c = 0; c < H; ++c) acc += wr[c] * in2048[c];
            out1024[r] = acc;
        }
    }

    // Single-pass B-way batched projection of bb_hiddens[0..B-1]: reads dd_in_proj_host ONCE instead of B times!
    void project_dd_input_batch(int B, const std::array<std::vector<float>, 3> & in_vecs,
                                float * out_emb0_interleaved) const {
        const int H = cfg.bb_hidden_size;
        const int D = cfg.dd_hidden_size;
        if (B == 3) {
            const float * x0 = in_vecs[0].data();
            const float * x1 = in_vecs[1].data();
            const float * x2 = in_vecs[2].data();
            float * y0 = out_emb0_interleaved + 0 * D;
            float * y1 = out_emb0_interleaved + 2 * D;
            float * y2 = out_emb0_interleaved + 4 * D;
            for (int r = 0; r < D; ++r) {
                const float * wr = dd_in_proj_host.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                for (int c = 0; c < H; ++c) {
                    const float w = wr[c];
                    a0 += w * x0[c];
                    a1 += w * x1[c];
                    a2 += w * x2[c];
                }
                y0[r] = a0;
                y1[r] = a1;
                y2[r] = a2;
            }
        } else if (B == 2) {
            const float * x0 = in_vecs[0].data();
            const float * x1 = in_vecs[1].data();
            float * y0 = out_emb0_interleaved + 0 * D;
            float * y1 = out_emb0_interleaved + 2 * D;
            for (int r = 0; r < D; ++r) {
                const float * wr = dd_in_proj_host.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
                float a0 = 0.0f, a1 = 0.0f;
                for (int c = 0; c < H; ++c) {
                    const float w = wr[c];
                    a0 += w * x0[c];
                    a1 += w * x1[c];
                }
                y0[r] = a0;
                y1[r] = a1;
            }
        } else {
            project_dd_input(in_vecs[0].data(), out_emb0_interleaved);
        }
    }

    // Prefill ONE branch b (n_tok >= 1 at pos pos_offset..pos_offset+n_tok-1) -> last_hidden [2048] & logits [2052].
    bool run_backbone_prefill(int b, const float * embeds, int n_tok,
                              std::vector<float> & out_hidden,
                              std::vector<float> & out_logits,
                              int pos_offset = 0) {
        const int total_kv = pos_offset + n_tok;
        if (n_tok <= 0 || pos_offset < 0 || total_kv > kMaxBackboneSeq) return false;
        if (!ensure_bb_kv(b + 1, total_kv)) return false;

        const size_t max_nodes = 1024u + static_cast<size_t>(cfg.bb_n_layers) * 48u;
        const size_t gmem_sz   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        ggml_context * gctx = ggml_init({gmem_sz, nullptr, true});
        if (!gctx) return false;

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);
        ggml_tensor * t_emb     = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, cfg.bb_hidden_size, n_tok);
        ggml_tensor * t_pos     = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_tok);
        ggml_tensor * t_pos_i64 = use_rope_set_rows ? ggml_new_tensor_1d(gctx, GGML_TYPE_I64, n_tok) : nullptr;
        ggml_tensor * t_mask    = (n_tok > 1) ? ggml_new_tensor_2d(gctx, GGML_TYPE_F16, total_kv, n_tok) : nullptr;
        ggml_set_input(t_emb);
        ggml_set_input(t_pos);
        if (t_pos_i64) ggml_set_input(t_pos_i64);
        if (t_mask) ggml_set_input(t_mask);

        const int hd = cfg.bb_head_dim;
        const int nh = cfg.bb_n_heads;
        const int nk = cfg.bb_n_kv_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

        ggml_tensor * x = t_emb;
        for (int l = 0; l < cfg.bb_n_layers; ++l) {
            const auto & lw = bb_layers[static_cast<size_t>(l)];
            ggml_tensor * kc_raw = bb_kv.k[static_cast<size_t>(l)];
            ggml_tensor * vc_raw = bb_kv.v[static_cast<size_t>(l)];
            ggml_tensor * kc = (bb_kv.max_b == 1 && b == 0)
                ? kc_raw
                : ggml_view_2d(gctx, kc_raw, nk * hd, bb_kv.seq_cap, kc_raw->nb[1], static_cast<size_t>(b) * kc_raw->nb[2]);
            ggml_tensor * vc = (bb_kv.max_b == 1 && b == 0)
                ? vc_raw
                : ggml_view_2d(gctx, vc_raw, nk * hd, bb_kv.seq_cap, vc_raw->nb[1], static_cast<size_t>(b) * vc_raw->nb[2]);
            if (kc != kc_raw) ggml_build_forward_expand(gf, kc);
            if (vc != vc_raw) ggml_build_forward_expand(gf, vc);

            ggml_tensor * xn = rms_norm_w(gctx, x, lw.ln1_w, cfg.bb_rms_eps);

            ggml_tensor * q = nullptr;
            ggml_tensor * k = nullptr;
            ggml_tensor * v_flat = nullptr;
            if (lw.qkv_w) {
                ggml_tensor * qkv = ggml_mul_mat(gctx, lw.qkv_w, xn);
                q = ggml_view_3d(gctx, qkv, hd, nh, n_tok,
                                 static_cast<size_t>(hd) * sizeof(float), qkv->nb[1], 0);
                k = ggml_view_3d(gctx, qkv, hd, nk, n_tok,
                                 static_cast<size_t>(hd) * sizeof(float), qkv->nb[1],
                                 static_cast<size_t>(nh * hd) * sizeof(float));
                v_flat = ggml_view_2d(gctx, qkv, nk * hd, n_tok, qkv->nb[1],
                                      static_cast<size_t>((nh + nk) * hd) * sizeof(float));
            } else {
                q = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.q_w, xn), hd, nh, n_tok);
                k = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.k_w, xn), hd, nk, n_tok);
                v_flat = ggml_mul_mat(gctx, lw.v_w, xn);
            }

            q = rms_norm_w(gctx, q, lw.q_norm, cfg.bb_rms_eps);
            k = rms_norm_w(gctx, k, lw.k_norm, cfg.bb_rms_eps);
            q = ggml_rope_ext(gctx, q, t_pos, nullptr, hd, GGML_ROPE_TYPE_NEOX,
                              40960, cfg.bb_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, t_pos, nullptr, hd, GGML_ROPE_TYPE_NEOX,
                              40960, cfg.bb_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * k2d = use_rope_set_rows
                ? ggml_view_2d(gctx, k, nk * hd, n_tok, static_cast<size_t>(nk * hd) * sizeof(float), 0)
                : ggml_reshape_2d(gctx, k, nk * hd, n_tok);
            ggml_tensor * pos_sr = t_pos_i64 ? t_pos_i64 : t_pos;
            ggml_build_forward_expand(gf, ggml_set_rows(gctx, kc, k2d, pos_sr));
            ggml_build_forward_expand(gf, ggml_set_rows(gctx, vc, v_flat, pos_sr));

            ggml_tensor * k_all = ggml_permute(gctx, ggml_view_3d(gctx, kc, hd, nk, total_kv,
                                                                  static_cast<size_t>(hd) * sizeof(ggml_fp16_t), kc->nb[1], 0),
                                               0, 2, 1, 3);
            ggml_tensor * v_all = ggml_permute(gctx, ggml_view_3d(gctx, vc, hd, nk, total_kv,
                                                                  static_cast<size_t>(hd) * sizeof(ggml_fp16_t), vc->nb[1], 0),
                                               0, 2, 1, 3);
            ggml_tensor * qp = ggml_permute(gctx, q, 0, 2, 1, 3);
            ggml_tensor * ao = ggml_flash_attn_ext(gctx, qp, k_all, v_all, t_mask, scale, 0.0f, 0.0f);
            ao = ggml_reshape_2d(gctx, ggml_is_contiguous(ao) ? ao : ggml_cont(gctx, ao), nh * hd, n_tok);
            x = ggml_add(gctx, x, ggml_mul_mat(gctx, lw.o_w, ao));

            ggml_tensor * rn = rms_norm_w(gctx, x, lw.ln2_w, cfg.bb_rms_eps);
            ggml_tensor * ff = nullptr;
            if (lw.gate_up_w) {
                ff = ggml_swiglu(gctx, ggml_mul_mat(gctx, lw.gate_up_w, rn));
            } else {
                ff = ggml_swiglu_split(gctx, ggml_mul_mat(gctx, lw.gate_w, rn), ggml_mul_mat(gctx, lw.up_w, rn));
            }
            x = ggml_add(gctx, x, ggml_mul_mat(gctx, lw.down_w, ff));
        }

        ggml_tensor * last_x = (n_tok > 1)
            ? ggml_view_1d(gctx, x, cfg.bb_hidden_size, static_cast<size_t>(n_tok - 1) * x->nb[1])
            : ggml_reshape_1d(gctx, x, cfg.bb_hidden_size);
        ggml_tensor * last_h = rms_norm_w(gctx, last_x, bb_norm_w, cfg.bb_rms_eps);
        ggml_tensor * logits = ggml_mul_mat(gctx, bb_lm_head_w, last_h);
        ggml_set_output(last_h);
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, last_h);
        ggml_build_forward_expand(gf, logits);

        ggml_gallocr_t allocr = shared_allocr ? shared_allocr : own_allocr;
        if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(gctx);
            return false;
        }

        ggml_backend_tensor_set(t_emb, embeds, 0,
                                static_cast<size_t>(cfg.bb_hidden_size) * static_cast<size_t>(n_tok) * sizeof(float));
        std::vector<int32_t> pos(static_cast<size_t>(n_tok));
        std::iota(pos.begin(), pos.end(), pos_offset);
        ggml_backend_tensor_set(t_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
        if (t_pos_i64) {
            std::vector<int64_t> pos64(static_cast<size_t>(n_tok));
            std::iota(pos64.begin(), pos64.end(), int64_t(pos_offset));
            ggml_backend_tensor_set(t_pos_i64, pos64.data(), 0, pos64.size() * sizeof(int64_t));
        }

        if (t_mask) {
            std::vector<ggml_fp16_t> m(static_cast<size_t>(n_tok) * static_cast<size_t>(total_kv));
            const ggml_fp16_t f16_z = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t f16_n = ggml_fp32_to_fp16(-INFINITY);
            for (int i = 0; i < n_tok; ++i) {
                const int qi = pos_offset + i;
                for (int j = 0; j < total_kv; ++j) {
                    m[static_cast<size_t>(i * total_kv + j)] = (j <= qi) ? f16_z : f16_n;
                }
            }
            ggml_backend_tensor_set(t_mask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
        }

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(gctx);
            return false;
        }

        out_hidden.resize(static_cast<size_t>(cfg.bb_hidden_size));
        out_logits.resize(static_cast<size_t>(cfg.backbone_eos_id + 1));
        ggml_backend_tensor_get(last_h, out_hidden.data(), 0, out_hidden.size() * sizeof(float));
        ggml_backend_tensor_get(logits, out_logits.data(), 0, out_logits.size() * sizeof(float));
        ggml_free(gctx);
        return true;
    }

    // Build / cache bucketed 28-layer Backbone Decode graph (reused across 32 consecutive frames!).
    bool init_bb_decode_cache(int B, const std::array<int, 3> & caps, bool do_4d) {
        if (bb_cache.gf && bb_cache.B == B && bb_cache.kv_max_b == bb_kv.max_b &&
            bb_cache.is_4d == do_4d && bb_cache.caps == caps) {
            return true;
        }
        bb_cache.free_all();

        const size_t max_nodes = 1024u + static_cast<size_t>(cfg.bb_n_layers) * static_cast<size_t>(36 + 16 * B);
        const size_t gmem_sz   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        bb_cache.ctx = ggml_init({gmem_sz, nullptr, true});
        if (!bb_cache.ctx) return false;

        ggml_context * gctx = bb_cache.ctx;
        ggml_cgraph  * gf   = ggml_new_graph_custom(gctx, max_nodes, false);
        bb_cache.gf         = gf;
        bb_cache.t_emb      = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, cfg.bb_hidden_size, B);
        bb_cache.t_pos      = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, B);
        bb_cache.t_pos_i64  = (B == 1)
            ? ggml_new_tensor_1d(gctx, GGML_TYPE_I64, 1)
            : ggml_new_tensor_2d(gctx, GGML_TYPE_I64, 1, B);
        ggml_set_input(bb_cache.t_emb);
        ggml_set_input(bb_cache.t_pos);
        ggml_set_input(bb_cache.t_pos_i64);

        if (do_4d && B >= 2) {
            bb_cache.t_mask4d = ggml_new_tensor_4d(gctx, GGML_TYPE_F16, caps[0], 1, 1, B);
            ggml_set_input(bb_cache.t_mask4d);
        } else {
            for (int b = 0; b < B; ++b) {
                bb_cache.t_masks[static_cast<size_t>(b)] = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, caps[static_cast<size_t>(b)], 1);
                ggml_set_input(bb_cache.t_masks[static_cast<size_t>(b)]);
            }
        }

        const int hd = cfg.bb_head_dim;
        const int nh = cfg.bb_n_heads;
        const int nk = cfg.bb_n_kv_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

        ggml_tensor * x = bb_cache.t_emb;
        for (int l = 0; l < cfg.bb_n_layers; ++l) {
            const auto & lw = bb_layers[static_cast<size_t>(l)];
            ggml_tensor * kc_raw = bb_kv.k[static_cast<size_t>(l)];
            ggml_tensor * vc_raw = bb_kv.v[static_cast<size_t>(l)];
            ggml_tensor * kc = nullptr;
            ggml_tensor * vc = nullptr;
            if (B == 1) {
                kc = (bb_kv.max_b == 1) ? kc_raw : ggml_view_2d(gctx, kc_raw, nk * hd, bb_kv.seq_cap, kc_raw->nb[1], 0);
                vc = (bb_kv.max_b == 1) ? vc_raw : ggml_view_2d(gctx, vc_raw, nk * hd, bb_kv.seq_cap, vc_raw->nb[1], 0);
            } else {
                kc = (bb_kv.max_b == B) ? kc_raw : ggml_view_3d(gctx, kc_raw, nk * hd, bb_kv.seq_cap, B, kc_raw->nb[1], kc_raw->nb[2], 0);
                vc = (bb_kv.max_b == B) ? vc_raw : ggml_view_3d(gctx, vc_raw, nk * hd, bb_kv.seq_cap, B, vc_raw->nb[1], vc_raw->nb[2], 0);
            }
            if (kc != kc_raw) ggml_build_forward_expand(gf, kc);
            if (vc != vc_raw) ggml_build_forward_expand(gf, vc);

            ggml_tensor * xn = rms_norm_w(gctx, x, lw.ln1_w, cfg.bb_rms_eps);

            ggml_tensor * q = nullptr;
            ggml_tensor * k = nullptr;
            ggml_tensor * v_all_src = nullptr;
            size_t v_col_off = 0;
            if (lw.qkv_w) {
                ggml_tensor * qkv = ggml_mul_mat(gctx, lw.qkv_w, xn); // [(nh+2*nk)*hd, B]
                q = ggml_view_3d(gctx, qkv, hd, nh, B,
                                 static_cast<size_t>(hd) * sizeof(float), qkv->nb[1], 0);
                k = ggml_view_3d(gctx, qkv, hd, nk, B,
                                 static_cast<size_t>(hd) * sizeof(float), qkv->nb[1],
                                 static_cast<size_t>(nh * hd) * sizeof(float));
                v_all_src = qkv;
                v_col_off = static_cast<size_t>((nh + nk) * hd) * sizeof(float);
            } else {
                q = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.q_w, xn), hd, nh, B);
                k = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.k_w, xn), hd, nk, B);
                v_all_src = ggml_mul_mat(gctx, lw.v_w, xn);
                v_col_off = 0;
            }

            q = rms_norm_w(gctx, q, lw.q_norm, cfg.bb_rms_eps);
            k = rms_norm_w(gctx, k, lw.k_norm, cfg.bb_rms_eps);
            q = ggml_rope_ext(gctx, q, bb_cache.t_pos, nullptr, hd, GGML_ROPE_TYPE_NEOX,
                              40960, cfg.bb_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, bb_cache.t_pos, nullptr, hd, GGML_ROPE_TYPE_NEOX,
                              40960, cfg.bb_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * ao = nullptr;
            if (B == 1) {
                ggml_tensor * vf = (v_col_off > 0)
                    ? ggml_view_2d(gctx, v_all_src, nk * hd, 1, v_all_src->nb[1], v_col_off)
                    : v_all_src;
                ggml_tensor * k2d = use_rope_set_rows
                    ? ggml_view_2d(gctx, k, nk * hd, 1, static_cast<size_t>(nk * hd) * sizeof(float), 0)
                    : ggml_reshape_2d(gctx, k, nk * hd, 1);
                ggml_tensor * pos_sr = use_rope_set_rows ? bb_cache.t_pos_i64 : bb_cache.t_pos;
                ggml_build_forward_expand(gf, ggml_set_rows(gctx, kc, k2d, pos_sr));
                ggml_build_forward_expand(gf, ggml_set_rows(gctx, vc, vf, pos_sr));
                ggml_tensor * k_all = ggml_permute(gctx, ggml_view_3d(gctx, kc, hd, nk, caps[0],
                                                                      static_cast<size_t>(hd) * sizeof(ggml_fp16_t), kc->nb[1], 0),
                                                   0, 2, 1, 3);
                ggml_tensor * v_all = ggml_permute(gctx, ggml_view_3d(gctx, vc, hd, nk, caps[0],
                                                                      static_cast<size_t>(hd) * sizeof(ggml_fp16_t), vc->nb[1], 0),
                                                   0, 2, 1, 3);
                ggml_tensor * qp = ggml_permute(gctx, q, 0, 2, 1, 3);
                ao = ggml_flash_attn_ext(gctx, qp, k_all, v_all, bb_cache.t_masks[0], scale, 0.0f, 0.0f);
                ao = ggml_reshape_2d(gctx, ggml_is_contiguous(ao) ? ao : ggml_cont(gctx, ao), nh * hd, 1);
            } else {
                // Single fused RMS_NORM_MUL_ROPE_VIEW_SET_ROWS (K) + single 3D SET_ROWS (V) across all B branches!
                ggml_tensor * k3d = use_rope_set_rows
                    ? ggml_view_3d(gctx, k, nk * hd, 1, B,
                                   static_cast<size_t>(nk * hd) * sizeof(float),
                                   static_cast<size_t>(nk * hd) * sizeof(float), 0)
                    : ggml_reshape_3d(gctx, k, nk * hd, 1, B);
                ggml_tensor * v3d = ggml_view_3d(gctx, v_all_src, nk * hd, 1, B,
                                                 v_all_src->nb[1], v_all_src->nb[1], v_col_off);
                ggml_build_forward_expand(gf, ggml_set_rows(gctx, kc, k3d, bb_cache.t_pos_i64));
                ggml_build_forward_expand(gf, ggml_set_rows(gctx, vc, v3d, bb_cache.t_pos_i64));

                if (do_4d) {
                    ggml_tensor * k4d = ggml_permute(gctx, ggml_view_4d(gctx, kc, hd, nk, caps[0], B,
                                                                        static_cast<size_t>(hd) * sizeof(ggml_fp16_t),
                                                                        kc->nb[1], kc->nb[2], 0),
                                                     0, 2, 1, 3);
                    ggml_tensor * v4d = ggml_permute(gctx, ggml_view_4d(gctx, vc, hd, nk, caps[0], B,
                                                                        static_cast<size_t>(hd) * sizeof(ggml_fp16_t),
                                                                        vc->nb[1], vc->nb[2], 0),
                                                     0, 2, 1, 3);
                    ggml_tensor * q4d = ggml_permute(gctx, ggml_reshape_4d(gctx, q, hd, nh, 1, B), 0, 2, 1, 3);
                    ao = ggml_flash_attn_ext(gctx, q4d, k4d, v4d, bb_cache.t_mask4d, scale, 0.0f, 0.0f);
                    ao = ggml_reshape_2d(gctx, ggml_is_contiguous(ao) ? ao : ggml_cont(gctx, ao), nh * hd, B);
                } else {
                    std::array<ggml_tensor *, 3> aos = {nullptr, nullptr, nullptr};
                    for (int b = 0; b < B; ++b) {
                        const int cap_b = caps[static_cast<size_t>(b)];
                        ggml_tensor * k_all = ggml_permute(gctx, ggml_view_3d(gctx, kc, hd, nk, cap_b,
                                                                              static_cast<size_t>(hd) * sizeof(ggml_fp16_t),
                                                                              kc->nb[1], static_cast<size_t>(b) * kc->nb[2]),
                                                           0, 2, 1, 3);
                        ggml_tensor * v_all = ggml_permute(gctx, ggml_view_3d(gctx, vc, hd, nk, cap_b,
                                                                              static_cast<size_t>(hd) * sizeof(ggml_fp16_t),
                                                                              vc->nb[1], static_cast<size_t>(b) * vc->nb[2]),
                                                           0, 2, 1, 3);
                        ggml_tensor * qb = ggml_permute(gctx, ggml_view_3d(gctx, q, hd, nh, 1, q->nb[1], q->nb[2],
                                                                           static_cast<size_t>(b) * q->nb[2]),
                                                        0, 2, 1, 3);
                        ggml_tensor * aob = ggml_flash_attn_ext(gctx, qb, k_all, v_all, bb_cache.t_masks[static_cast<size_t>(b)], scale, 0.0f, 0.0f);
                        aos[static_cast<size_t>(b)] = ggml_reshape_2d(gctx, ggml_is_contiguous(aob) ? aob : ggml_cont(gctx, aob), nh * hd, 1);
                    }
                    ao = ggml_concat(gctx, aos[0], aos[1], 1);
                    if (B == 3) ao = ggml_concat(gctx, ao, aos[2], 1);
                }
            }

            x = ggml_add(gctx, x, ggml_mul_mat(gctx, lw.o_w, ao));

            ggml_tensor * rn = rms_norm_w(gctx, x, lw.ln2_w, cfg.bb_rms_eps);
            ggml_tensor * ff = nullptr;
            if (lw.gate_up_w) {
                ff = ggml_swiglu(gctx, ggml_mul_mat(gctx, lw.gate_up_w, rn));
            } else {
                ff = ggml_swiglu_split(gctx, ggml_mul_mat(gctx, lw.gate_w, rn), ggml_mul_mat(gctx, lw.up_w, rn));
            }
            x = ggml_add(gctx, x, ggml_mul_mat(gctx, lw.down_w, ff));
        }

        bb_cache.t_last_h = rms_norm_w(gctx, x, bb_norm_w, cfg.bb_rms_eps); // [2048, B]
        bb_cache.t_logits = ggml_mul_mat(gctx, bb_lm_head_w, bb_cache.t_last_h); // [2052, B]
        ggml_set_output(bb_cache.t_last_h);
        ggml_set_output(bb_cache.t_logits);
        ggml_build_forward_expand(gf, bb_cache.t_last_h);
        ggml_build_forward_expand(gf, bb_cache.t_logits);

        bb_cache.allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!bb_cache.allocr || !ggml_gallocr_alloc_graph(bb_cache.allocr, gf)) {
            bb_cache.free_all();
            return false;
        }
        bb_cache.B        = B;
        bb_cache.kv_max_b = bb_kv.max_b;
        bb_cache.is_4d    = do_4d;
        bb_cache.caps     = caps;
        return true;
    }

    // Batched decode step across B branches (B in {1, 2, 3}): reads 1.2B weights ONLY ONCE per frame!
    bool run_backbone_decode_batched(int B, const float * frame_emb_2048, const int * pos_arr,
                                     std::array<std::vector<float>, 3> & out_hiddens,
                                     std::array<std::vector<float>, 3> & out_logits) {
        if (B < 1 || B > 3) return false;
        if (!ensure_bb_kv(B)) return false;
        for (int b = 0; b < B; ++b) {
            if (pos_arr[b] + 1 > bb_kv.seq_cap) return false;
        }

        const int V = cfg.backbone_eos_id + 1;

        // Fast cached path: bucketed KV capacity (multiples of 32) eliminates per-frame graph rebuild & Vulkan prepass miss!
        if (use_bb_cache) {
            const bool do_4d = (B >= 2) && use_bb_4d;
            std::array<int, 3> caps = {0, 0, 0};
            if (do_4d) {
                int max_past = 1;
                for (int b = 0; b < B; ++b) max_past = std::max(max_past, pos_arr[b] + 1);
                const int cap_max = std::min(bb_kv.seq_cap, ((max_past + 31) / 32) * 32);
                caps = {cap_max, cap_max, cap_max};
            } else {
                for (int b = 0; b < B; ++b) {
                    const int n_past = pos_arr[b] + 1;
                    caps[static_cast<size_t>(b)] = std::min(bb_kv.seq_cap, ((n_past + 31) / 32) * 32);
                }
            }
            if (init_bb_decode_cache(B, caps, do_4d)) {
                std::vector<float> emb_b(static_cast<size_t>(B) * static_cast<size_t>(cfg.bb_hidden_size));
                for (int b = 0; b < B; ++b) {
                    std::memcpy(emb_b.data() + static_cast<size_t>(b) * static_cast<size_t>(cfg.bb_hidden_size),
                                frame_emb_2048, static_cast<size_t>(cfg.bb_hidden_size) * sizeof(float));
                }
                ggml_backend_tensor_set(bb_cache.t_emb, emb_b.data(), 0, emb_b.size() * sizeof(float));
                std::array<int32_t, 3> pos3   = {pos_arr[0], B > 1 ? pos_arr[1] : 0, B > 2 ? pos_arr[2] : 0};
                std::array<int64_t, 3> pos64  = {pos3[0], pos3[1], pos3[2]};
                ggml_backend_tensor_set(bb_cache.t_pos, pos3.data(), 0, static_cast<size_t>(B) * sizeof(int32_t));
                if (bb_cache.t_pos_i64 && bb_cache.t_pos_i64->buffer) {
                    ggml_backend_tensor_set(bb_cache.t_pos_i64, pos64.data(), 0, static_cast<size_t>(B) * sizeof(int64_t));
                }

                const ggml_fp16_t f16_z = ggml_fp32_to_fp16(0.0f);
                const ggml_fp16_t f16_n = ggml_fp32_to_fp16(-INFINITY);
                if (do_4d) {
                    const int cap_max = caps[0];
                    std::vector<ggml_fp16_t> m(static_cast<size_t>(B) * static_cast<size_t>(cap_max), f16_n);
                    for (int b = 0; b < B; ++b) {
                        const int n_past = pos_arr[b] + 1;
                        std::fill_n(m.data() + static_cast<size_t>(b) * static_cast<size_t>(cap_max), n_past, f16_z);
                    }
                    ggml_backend_tensor_set(bb_cache.t_mask4d, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
                } else {
                    std::vector<ggml_fp16_t> m;
                    for (int b = 0; b < B; ++b) {
                        const int cap_b  = caps[static_cast<size_t>(b)];
                        const int n_past = pos_arr[b] + 1;
                        m.assign(static_cast<size_t>(cap_b), f16_n);
                        std::fill_n(m.data(), n_past, f16_z);
                        ggml_backend_tensor_set(bb_cache.t_masks[static_cast<size_t>(b)], m.data(), 0, m.size() * sizeof(ggml_fp16_t));
                    }
                }

                if (ggml_backend_graph_compute(backend, bb_cache.gf) != GGML_STATUS_SUCCESS) return false;

                std::vector<float> all_h(static_cast<size_t>(B) * static_cast<size_t>(cfg.bb_hidden_size));
                std::vector<float> all_l(static_cast<size_t>(B) * static_cast<size_t>(V));
                ggml_backend_tensor_get(bb_cache.t_last_h, all_h.data(), 0, all_h.size() * sizeof(float));
                ggml_backend_tensor_get(bb_cache.t_logits, all_l.data(), 0, all_l.size() * sizeof(float));
                for (int b = 0; b < B; ++b) {
                    out_hiddens[static_cast<size_t>(b)].assign(
                        all_h.begin() + static_cast<ptrdiff_t>(b * cfg.bb_hidden_size),
                        all_h.begin() + static_cast<ptrdiff_t>((b + 1) * cfg.bb_hidden_size));
                    out_logits[static_cast<size_t>(b)].assign(
                        all_l.begin() + static_cast<ptrdiff_t>(b * V),
                        all_l.begin() + static_cast<ptrdiff_t>((b + 1) * V));
                }
                return true;
            }
        }

        // Uncached fallback (GGML_ARIFI_BREEZE_BB_CACHE=0)
        const size_t max_nodes = 1024u + static_cast<size_t>(cfg.bb_n_layers) * static_cast<size_t>(32 + 16 * B);
        const size_t gmem_sz   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        ggml_context * gctx = ggml_init({gmem_sz, nullptr, true});
        if (!gctx) return false;

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);
        ggml_tensor * t_emb = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, cfg.bb_hidden_size, B);
        ggml_tensor * t_pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, B);
        ggml_set_input(t_emb);
        ggml_set_input(t_pos);

        const int hd = cfg.bb_head_dim;
        const int nh = cfg.bb_n_heads;
        const int nk = cfg.bb_n_kv_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

        ggml_tensor * x = t_emb;
        for (int l = 0; l < cfg.bb_n_layers; ++l) {
            const auto & lw = bb_layers[static_cast<size_t>(l)];
            ggml_tensor * xn = rms_norm_w(gctx, x, lw.ln1_w, cfg.bb_rms_eps);

            ggml_tensor * q = nullptr;
            ggml_tensor * k = nullptr;
            ggml_tensor * v_all_src = nullptr;
            size_t v_col_off = 0;
            if (lw.qkv_w) {
                ggml_tensor * qkv = ggml_mul_mat(gctx, lw.qkv_w, xn); // [(nh+2*nk)*hd, B]
                q = ggml_view_3d(gctx, qkv, hd, nh, B,
                                 static_cast<size_t>(hd) * sizeof(float), qkv->nb[1], 0);
                k = ggml_view_3d(gctx, qkv, hd, nk, B,
                                 static_cast<size_t>(hd) * sizeof(float), qkv->nb[1],
                                 static_cast<size_t>(nh * hd) * sizeof(float));
                v_all_src = qkv;
                v_col_off = static_cast<size_t>((nh + nk) * hd) * sizeof(float);
            } else {
                q = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.q_w, xn), hd, nh, B);
                k = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.k_w, xn), hd, nk, B);
                v_all_src = ggml_mul_mat(gctx, lw.v_w, xn);
                v_col_off = 0;
            }

            q = rms_norm_w(gctx, q, lw.q_norm, cfg.bb_rms_eps);
            k = rms_norm_w(gctx, k, lw.k_norm, cfg.bb_rms_eps);
            q = ggml_rope_ext(gctx, q, t_pos, nullptr, hd, GGML_ROPE_TYPE_NEOX,
                              40960, cfg.bb_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, t_pos, nullptr, hd, GGML_ROPE_TYPE_NEOX,
                              40960, cfg.bb_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * kc_raw = bb_kv.k[static_cast<size_t>(l)];
            ggml_tensor * vc_raw = bb_kv.v[static_cast<size_t>(l)];
            ggml_tensor * ao = nullptr;
            if (B == 1) {
                ggml_tensor * kc = (bb_kv.max_b == 1) ? kc_raw : ggml_view_2d(gctx, kc_raw, nk * hd, bb_kv.seq_cap, kc_raw->nb[1], 0);
                ggml_tensor * vc = (bb_kv.max_b == 1) ? vc_raw : ggml_view_2d(gctx, vc_raw, nk * hd, bb_kv.seq_cap, vc_raw->nb[1], 0);
                ggml_tensor * vf = (v_col_off > 0)
                    ? ggml_view_2d(gctx, v_all_src, nk * hd, 1, v_all_src->nb[1], v_col_off)
                    : v_all_src;
                ggml_build_forward_expand(gf, ggml_set_rows(gctx, kc, ggml_reshape_2d(gctx, k, nk * hd, 1), t_pos));
                ggml_build_forward_expand(gf, ggml_set_rows(gctx, vc, vf, t_pos));
                const int n_past = pos_arr[0] + 1;
                ggml_tensor * k_all = ggml_permute(gctx, ggml_view_3d(gctx, kc, hd, nk, n_past,
                                                                      static_cast<size_t>(hd) * sizeof(ggml_fp16_t), kc->nb[1], 0),
                                                   0, 2, 1, 3);
                ggml_tensor * v_all = ggml_permute(gctx, ggml_view_3d(gctx, vc, hd, nk, n_past,
                                                                      static_cast<size_t>(hd) * sizeof(ggml_fp16_t), vc->nb[1], 0),
                                                   0, 2, 1, 3);
                ggml_tensor * qp = ggml_permute(gctx, q, 0, 2, 1, 3);
                ao = ggml_flash_attn_ext(gctx, qp, k_all, v_all, nullptr, scale, 0.0f, 0.0f);
                ao = ggml_reshape_2d(gctx, ggml_is_contiguous(ao) ? ao : ggml_cont(gctx, ao), nh * hd, 1);
            } else {
                std::array<ggml_tensor *, 3> aos = {nullptr, nullptr, nullptr};
                for (int b = 0; b < B; ++b) {
                    ggml_tensor * kc = ggml_view_2d(gctx, kc_raw, nk * hd, bb_kv.seq_cap, kc_raw->nb[1], static_cast<size_t>(b) * kc_raw->nb[2]);
                    ggml_tensor * vc = ggml_view_2d(gctx, vc_raw, nk * hd, bb_kv.seq_cap, vc_raw->nb[1], static_cast<size_t>(b) * vc_raw->nb[2]);
                    ggml_tensor * kb = ggml_view_2d(gctx, k, nk * hd, 1, k->nb[2], static_cast<size_t>(b) * k->nb[2]);
                    ggml_tensor * vb = ggml_view_2d(gctx, v_all_src, nk * hd, 1, v_all_src->nb[1],
                                                    static_cast<size_t>(b) * v_all_src->nb[1] + v_col_off);
                    ggml_tensor * pb = ggml_view_1d(gctx, t_pos, 1, static_cast<size_t>(b) * sizeof(int32_t));
                    ggml_build_forward_expand(gf, ggml_set_rows(gctx, kc, kb, pb));
                    ggml_build_forward_expand(gf, ggml_set_rows(gctx, vc, vb, pb));

                    const int n_past = pos_arr[b] + 1;
                    ggml_tensor * k_all = ggml_permute(gctx, ggml_view_3d(gctx, kc, hd, nk, n_past,
                                                                          static_cast<size_t>(hd) * sizeof(ggml_fp16_t), kc->nb[1], 0),
                                                       0, 2, 1, 3);
                    ggml_tensor * v_all = ggml_permute(gctx, ggml_view_3d(gctx, vc, hd, nk, n_past,
                                                                          static_cast<size_t>(hd) * sizeof(ggml_fp16_t), vc->nb[1], 0),
                                                       0, 2, 1, 3);
                    ggml_tensor * qb = ggml_permute(gctx, ggml_view_3d(gctx, q, hd, nh, 1, q->nb[1], q->nb[2],
                                                                       static_cast<size_t>(b) * q->nb[2]),
                                                    0, 2, 1, 3);
                    ggml_tensor * aob = ggml_flash_attn_ext(gctx, qb, k_all, v_all, nullptr, scale, 0.0f, 0.0f);
                    aos[static_cast<size_t>(b)] = ggml_reshape_2d(gctx, ggml_is_contiguous(aob) ? aob : ggml_cont(gctx, aob), nh * hd, 1);
                }
                ao = ggml_concat(gctx, aos[0], aos[1], 1);
                if (B == 3) ao = ggml_concat(gctx, ao, aos[2], 1);
            }

            x = ggml_add(gctx, x, ggml_mul_mat(gctx, lw.o_w, ao));

            ggml_tensor * rn = rms_norm_w(gctx, x, lw.ln2_w, cfg.bb_rms_eps);
            ggml_tensor * ff = nullptr;
            if (lw.gate_up_w) {
                ff = ggml_swiglu(gctx, ggml_mul_mat(gctx, lw.gate_up_w, rn));
            } else {
                ff = ggml_swiglu_split(gctx, ggml_mul_mat(gctx, lw.gate_w, rn), ggml_mul_mat(gctx, lw.up_w, rn));
            }
            x = ggml_add(gctx, x, ggml_mul_mat(gctx, lw.down_w, ff));
        }

        ggml_tensor * last_h = rms_norm_w(gctx, x, bb_norm_w, cfg.bb_rms_eps); // [2048, B]
        ggml_tensor * logits = ggml_mul_mat(gctx, bb_lm_head_w, last_h);       // [2052, B]
        ggml_set_output(last_h);
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, last_h);
        ggml_build_forward_expand(gf, logits);

        ggml_gallocr_t allocr = shared_allocr ? shared_allocr : own_allocr;
        if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(gctx);
            return false;
        }

        // Same frame embedding duplicated across all B branches
        std::vector<float> emb_b(static_cast<size_t>(B) * static_cast<size_t>(cfg.bb_hidden_size));
        for (int b = 0; b < B; ++b) {
            std::memcpy(emb_b.data() + static_cast<size_t>(b) * static_cast<size_t>(cfg.bb_hidden_size),
                        frame_emb_2048, static_cast<size_t>(cfg.bb_hidden_size) * sizeof(float));
        }
        ggml_backend_tensor_set(t_emb, emb_b.data(), 0, emb_b.size() * sizeof(float));
        std::array<int32_t, 3> pos3 = {pos_arr[0], B > 1 ? pos_arr[1] : 0, B > 2 ? pos_arr[2] : 0};
        ggml_backend_tensor_set(t_pos, pos3.data(), 0, static_cast<size_t>(B) * sizeof(int32_t));

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(gctx);
            return false;
        }

        std::vector<float> all_h(static_cast<size_t>(B) * static_cast<size_t>(cfg.bb_hidden_size));
        std::vector<float> all_l(static_cast<size_t>(B) * static_cast<size_t>(V));
        ggml_backend_tensor_get(last_h, all_h.data(), 0, all_h.size() * sizeof(float));
        ggml_backend_tensor_get(logits, all_l.data(), 0, all_l.size() * sizeof(float));
        ggml_free(gctx);

        for (int b = 0; b < B; ++b) {
            out_hiddens[static_cast<size_t>(b)].assign(
                all_h.begin() + static_cast<ptrdiff_t>(b * cfg.bb_hidden_size),
                all_h.begin() + static_cast<ptrdiff_t>((b + 1) * cfg.bb_hidden_size));
            out_logits[static_cast<size_t>(b)].assign(
                all_l.begin() + static_cast<ptrdiff_t>(b * V),
                all_l.begin() + static_cast<ptrdiff_t>((b + 1) * V));
        }
        return true;
    }

    // Append ONE batched 12-layer Llama3 Depth Decoder step (head_idx 0..14) across B branches -> logits [2048, B].
    ggml_tensor * append_dd_step_ops(ggml_context * ctx, ggml_cgraph * gf,
                                     ggml_tensor * x_in, int B, int head_idx,
                                     bool use_batched_slice0 = false) const {
        const int n_tok_b   = (head_idx == 0) ? 2 : 1;
        const int n_tok_tot = n_tok_b * B;
        const int n_past    = (head_idx == 0) ? 2 : (head_idx + 2);
        const int hd        = cfg.dd_head_dim;
        const int nh        = cfg.dd_n_heads;
        const int nk        = cfg.dd_n_kv_heads;
        const float scale   = 1.0f / std::sqrt(static_cast<float>(hd));

        ggml_tensor * t_pos_all = (head_idx == 0)
            ? dd_pos0_b[static_cast<size_t>(B - 1)]
            : dd_pos1_b[static_cast<size_t>(B - 1)][static_cast<size_t>(head_idx)];
        ggml_tensor * t_pos_one = (head_idx == 0)
            ? (use_rope_set_rows ? dd_pos0_single2_i64 : dd_pos0_single2)
            : (use_rope_set_rows ? dd_pos1_single1_i64[static_cast<size_t>(head_idx)] : dd_pos1_single1[static_cast<size_t>(head_idx)]);
        ggml_tensor * t_mask = (head_idx == 0) ? dd_mask0 : nullptr;
        const bool fuse_dd_head0_4d = (head_idx == 0 && B >= 2 && use_dd_4d && use_rope_set_rows && !dd_k_batched.empty());

        ggml_tensor * x = x_in;
        for (int l = 0; l < cfg.dd_n_layers; ++l) {
            const auto & lw = dd_layers[static_cast<size_t>(l)];
            ggml_tensor * xn = rms_norm_w(ctx, x, lw.ln1_w, cfg.dd_rms_eps);

            ggml_tensor * q = nullptr;
            ggml_tensor * k = nullptr;
            ggml_tensor * v_src = nullptr;
            size_t v_col_off = 0;
            if (lw.qkv_w) {
                ggml_tensor * qkv = ggml_mul_mat(ctx, lw.qkv_w, xn); // [(nh+2*nk)*hd, n_tok_tot]
                if (fuse_dd_head0_4d) {
                    q = ggml_view_4d(ctx, qkv, hd, nh, 2, B,
                                     static_cast<size_t>(hd) * sizeof(float), qkv->nb[1], 2 * qkv->nb[1], 0);
                    k = ggml_view_4d(ctx, qkv, hd, nk, 2, B,
                                     static_cast<size_t>(hd) * sizeof(float), qkv->nb[1], 2 * qkv->nb[1],
                                     static_cast<size_t>(nh * hd) * sizeof(float));
                } else {
                    q = ggml_view_3d(ctx, qkv, hd, nh, n_tok_tot,
                                     static_cast<size_t>(hd) * sizeof(float), qkv->nb[1], 0);
                    k = ggml_view_3d(ctx, qkv, hd, nk, n_tok_tot,
                                     static_cast<size_t>(hd) * sizeof(float), qkv->nb[1],
                                     static_cast<size_t>(nh * hd) * sizeof(float));
                }
                v_src = qkv;
                v_col_off = static_cast<size_t>((nh + nk) * hd) * sizeof(float);
            } else {
                if (fuse_dd_head0_4d) {
                    q = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, lw.q_w, xn), hd, nh, 2, B);
                    k = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, lw.k_w, xn), hd, nk, 2, B);
                } else {
                    q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.q_w, xn), hd, nh, n_tok_tot);
                    k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.k_w, xn), hd, nk, n_tok_tot);
                }
                v_src = ggml_mul_mat(ctx, lw.v_w, xn);
                v_col_off = 0;
            }

            // Llama-3 RoPE (no q_norm/k_norm in depth decoder!)
            ggml_tensor * t_rope_pos = fuse_dd_head0_4d ? dd_pos0_single2 : t_pos_all;
            q = ggml_rope_ext(ctx, q, t_rope_pos, dd_freq_factors, hd, GGML_ROPE_TYPE_NEOX,
                              cfg.dd_rope_orig_max_pos, cfg.dd_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, k, t_rope_pos, dd_freq_factors, hd, GGML_ROPE_TYPE_NEOX,
                              cfg.dd_rope_orig_max_pos, cfg.dd_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * ao = nullptr;
            if (B == 1) {
                ggml_tensor * kc = nullptr;
                ggml_tensor * vc = nullptr;
                if (use_batched_slice0 && !dd_k_batched.empty()) {
                    ggml_tensor * kc0 = dd_k_batched[static_cast<size_t>(l)];
                    ggml_tensor * vc0 = dd_v_batched[static_cast<size_t>(l)];
                    kc = ggml_view_2d(ctx, kc0, nk * hd, kMaxDepthSeq, kc0->nb[1], 0);
                    vc = ggml_view_2d(ctx, vc0, nk * hd, kMaxDepthSeq, vc0->nb[1], 0);
                    ggml_build_forward_expand(gf, kc);
                    ggml_build_forward_expand(gf, vc);
                } else {
                    const auto & kv = kv_branches[0];
                    kc = kv.dd_k[static_cast<size_t>(l)];
                    vc = kv.dd_v[static_cast<size_t>(l)];
                }
                ggml_tensor * vf = (v_col_off > 0)
                    ? ggml_view_2d(ctx, v_src, nk * hd, n_tok_b, v_src->nb[1], v_col_off)
                    : v_src;
                ggml_tensor * k2d = use_rope_set_rows
                    ? ggml_view_2d(ctx, k, nk * hd, n_tok_b, static_cast<size_t>(nk * hd) * sizeof(float), 0)
                    : ggml_reshape_2d(ctx, k, nk * hd, n_tok_b);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, kc, k2d, t_pos_one));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc, vf, t_pos_one));
                ggml_tensor * k_all = ggml_permute(ctx, ggml_view_3d(ctx, kc, hd, nk, n_past,
                                                                     static_cast<size_t>(hd) * sizeof(ggml_fp16_t), kc->nb[1], 0),
                                                   0, 2, 1, 3);
                ggml_tensor * v_all = ggml_permute(ctx, ggml_view_3d(ctx, vc, hd, nk, n_past,
                                                                     static_cast<size_t>(hd) * sizeof(ggml_fp16_t), vc->nb[1], 0),
                                                   0, 2, 1, 3);
                ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
                ao = ggml_flash_attn_ext(ctx, qp, k_all, v_all, t_mask, scale, 0.0f, 0.0f);
                ao = ggml_reshape_2d(ctx, ggml_is_contiguous(ao) ? ao : ggml_cont(ctx, ao), nh * hd, n_tok_b);
            } else if (use_dd_4d && !dd_k_batched.empty()) {
                // Zero-loss batched 3D ROPE_VIEW_SET_ROWS + 4D FLASH_ATTN_EXT across all B branches in 1 dispatch!
                ggml_tensor * kc = (B == 2 && !dd_k_batched_b2.empty())
                    ? dd_k_batched_b2[static_cast<size_t>(l)]
                    : dd_k_batched[static_cast<size_t>(l)];
                ggml_tensor * vc = (B == 2 && !dd_v_batched_b2.empty())
                    ? dd_v_batched_b2[static_cast<size_t>(l)]
                    : dd_v_batched[static_cast<size_t>(l)];
                ggml_tensor * k3d = use_rope_set_rows
                    ? ggml_view_3d(ctx, k, nk * hd, n_tok_b, B,
                                   static_cast<size_t>(nk * hd) * sizeof(float),
                                   static_cast<size_t>(n_tok_b * nk * hd) * sizeof(float), 0)
                    : ggml_reshape_3d(ctx, k, nk * hd, n_tok_b, B);
                ggml_tensor * v3d = ggml_view_3d(ctx, v_src, nk * hd, n_tok_b, B,
                                                 v_src->nb[1], static_cast<size_t>(n_tok_b) * v_src->nb[1], v_col_off);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, kc, k3d, t_pos_one));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc, v3d, t_pos_one));

                ggml_tensor * k_all = ggml_permute(ctx, ggml_view_4d(ctx, kc, hd, nk, n_past, B,
                                                                     static_cast<size_t>(hd) * sizeof(ggml_fp16_t),
                                                                     kc->nb[1], kc->nb[2], 0),
                                                   0, 2, 1, 3);
                ggml_tensor * v_all = ggml_permute(ctx, ggml_view_4d(ctx, vc, hd, nk, n_past, B,
                                                                     static_cast<size_t>(hd) * sizeof(ggml_fp16_t),
                                                                     vc->nb[1], vc->nb[2], 0),
                                                   0, 2, 1, 3);
                ggml_tensor * q4d = ggml_permute(ctx, fuse_dd_head0_4d ? q : ggml_reshape_4d(ctx, q, hd, nh, n_tok_b, B), 0, 2, 1, 3);
                ao = ggml_flash_attn_ext(ctx, q4d, k_all, v_all, t_mask, scale, 0.0f, 0.0f);
                ao = ggml_reshape_2d(ctx, ggml_is_contiguous(ao) ? ao : ggml_cont(ctx, ao), nh * hd, n_tok_tot);
            } else {
                std::array<ggml_tensor *, 3> aos = {nullptr, nullptr, nullptr};
                for (int b = 0; b < B; ++b) {
                    const auto & kv = kv_branches[static_cast<size_t>(b)];
                    ggml_tensor * kc = kv.dd_k[static_cast<size_t>(l)];
                    ggml_tensor * vc = kv.dd_v[static_cast<size_t>(l)];
                    ggml_tensor * kb = ggml_view_2d(ctx, k, nk * hd, n_tok_b, k->nb[2],
                                                    static_cast<size_t>(b * n_tok_b) * k->nb[2]);
                    ggml_tensor * vb = ggml_view_2d(ctx, v_src, nk * hd, n_tok_b, v_src->nb[1],
                                                    static_cast<size_t>(b * n_tok_b) * v_src->nb[1] + v_col_off);
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, kc, kb, t_pos_one));
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc, vb, t_pos_one));

                    ggml_tensor * k_all = ggml_permute(ctx, ggml_view_3d(ctx, kc, hd, nk, n_past,
                                                                         static_cast<size_t>(hd) * sizeof(ggml_fp16_t), kc->nb[1], 0),
                                                       0, 2, 1, 3);
                    ggml_tensor * v_all = ggml_permute(ctx, ggml_view_3d(ctx, vc, hd, nk, n_past,
                                                                         static_cast<size_t>(hd) * sizeof(ggml_fp16_t), vc->nb[1], 0),
                                                       0, 2, 1, 3);
                    ggml_tensor * qb = ggml_permute(ctx, ggml_view_3d(ctx, q, hd, nh, n_tok_b, q->nb[1], q->nb[2],
                                                                      static_cast<size_t>(b * n_tok_b) * q->nb[2]),
                                                    0, 2, 1, 3);
                    ggml_tensor * aob = ggml_flash_attn_ext(ctx, qb, k_all, v_all, t_mask, scale, 0.0f, 0.0f);
                    aos[static_cast<size_t>(b)] = ggml_reshape_2d(ctx, ggml_is_contiguous(aob) ? aob : ggml_cont(ctx, aob),
                                                                  nh * hd, n_tok_b);
                }
                ao = ggml_concat(ctx, aos[0], aos[1], 1);
                if (B == 3) ao = ggml_concat(ctx, ao, aos[2], 1);
            }

            x = ggml_add(ctx, x, ggml_mul_mat(ctx, lw.o_w, ao));

            ggml_tensor * rn = rms_norm_w(ctx, x, lw.ln2_w, cfg.dd_rms_eps);
            ggml_tensor * ff = nullptr;
            if (lw.gate_up_w) {
                ff = ggml_swiglu(ctx, ggml_mul_mat(ctx, lw.gate_up_w, rn));
            } else {
                ff = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, lw.gate_w, rn), ggml_mul_mat(ctx, lw.up_w, rn));
            }
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, lw.down_w, ff));
        }

        // Extract last token per branch -> [1024, B]
        ggml_tensor * last_x = x;
        if (head_idx == 0) {
            if (B == 1) {
                last_x = ggml_view_2d(ctx, x, cfg.dd_hidden_size, 1, x->nb[1], x->nb[1]);
            } else if (use_dd_4d) {
                last_x = ggml_view_2d(ctx, x, cfg.dd_hidden_size, B, 2 * x->nb[1], x->nb[1]);
            } else {
                std::array<ggml_tensor *, 3> ls = {nullptr, nullptr, nullptr};
                for (int b = 0; b < B; ++b) {
                    ls[static_cast<size_t>(b)] = ggml_view_2d(
                        ctx, x, cfg.dd_hidden_size, 1, x->nb[1],
                        static_cast<size_t>(2 * b + 1) * x->nb[1]);
                }
                last_x = ggml_concat(ctx, ls[0], ls[1], 1);
                if (B == 3) last_x = ggml_concat(ctx, last_x, ls[2], 1);
            }
        }
        ggml_tensor * last_h = rms_norm_w(ctx, last_x, dd_norm_w, cfg.dd_rms_eps);
        return ggml_mul_mat(ctx, dd_lm_heads[static_cast<size_t>(head_idx)], last_h); // [2048, B]
    }

    // Build / cache the single-submit 15-step chained Depth Decoder graph for (B, top_k, do_gpu_inproj).
    bool init_dd_chain_graph(int B, int top_k, bool do_gpu_inproj) {
        if (!use_dd_chain || dd_emb_gpu.size() < 15u) return false;
        if (do_gpu_inproj && !dd_in_proj_gpu) do_gpu_inproj = false;
        for (int b = 0; b < B; ++b) {
            if (!ensure_kv_branch(b)) return false;
        }
        const int eff_k = (top_k > 0 && top_k < cfg.codebook_size) ? top_k : 0;
        if (dd_chain.gf && dd_chain.B == B && dd_chain.top_k == eff_k && dd_chain.gpu_inproj == do_gpu_inproj) {
            return true;
        }
        dd_chain.free_all();

        const int n_heads_dd = cfg.num_codebooks - 1; // 15
        const size_t per_step = 96u + static_cast<size_t>(cfg.dd_n_layers) * static_cast<size_t>(32 + 16 * B);
        const size_t max_nodes = 1024u + static_cast<size_t>(n_heads_dd) * per_step;
        const size_t gmem_sz   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);

        dd_chain.ctx = ggml_init({gmem_sz, nullptr, true});
        if (!dd_chain.ctx) return false;

        dd_chain.gf         = ggml_new_graph_custom(dd_chain.ctx, max_nodes, false);
        dd_chain.t_cfg_w    = ggml_new_tensor_1d(dd_chain.ctx, GGML_TYPE_F32, B);
        dd_chain.t_inv_temp = (B > 1 && dd_cfg_cutoff < n_heads_dd)
            ? ggml_new_tensor_2d(dd_chain.ctx, GGML_TYPE_F32, 1, 1) : nullptr;
        dd_chain.t_gumbel   = ggml_new_tensor_2d(dd_chain.ctx, GGML_TYPE_F32, cfg.codebook_size, n_heads_dd);
        ggml_set_input(dd_chain.t_cfg_w);
        if (dd_chain.t_inv_temp) ggml_set_input(dd_chain.t_inv_temp);
        ggml_set_input(dd_chain.t_gumbel);

        ggml_tensor * cur_x = nullptr;
        if (do_gpu_inproj) {
            dd_chain.t_bb_h = ggml_new_tensor_2d(dd_chain.ctx, GGML_TYPE_F32, cfg.bb_hidden_size, B);
            dd_chain.t_cb0  = ggml_new_tensor_1d(dd_chain.ctx, GGML_TYPE_I32, 1);
            ggml_set_input(dd_chain.t_bb_h);
            ggml_set_input(dd_chain.t_cb0);
            ggml_tensor * h_proj   = ggml_mul_mat(dd_chain.ctx, dd_in_proj_gpu, dd_chain.t_bb_h); // [1024, B] F32
            ggml_tensor * cb0_proj = ggml_get_rows(dd_chain.ctx, dd_emb_gpu[0], dd_chain.t_cb0);  // [1024, 1] F32
            const int D = cfg.dd_hidden_size;
            if (B == 1) {
                cur_x = ggml_concat(dd_chain.ctx, h_proj, cb0_proj, 1);
            } else if (B == 2) {
                ggml_tensor * h0 = ggml_view_2d(dd_chain.ctx, h_proj, D, 1, h_proj->nb[1], 0);
                ggml_tensor * h1 = ggml_view_2d(dd_chain.ctx, h_proj, D, 1, h_proj->nb[1], h_proj->nb[1]);
                cur_x = ggml_concat(dd_chain.ctx, ggml_concat(dd_chain.ctx, h0, cb0_proj, 1),
                                    ggml_concat(dd_chain.ctx, h1, cb0_proj, 1), 1);
            } else {
                ggml_tensor * h0 = ggml_view_2d(dd_chain.ctx, h_proj, D, 1, h_proj->nb[1], 0);
                ggml_tensor * h1 = ggml_view_2d(dd_chain.ctx, h_proj, D, 1, h_proj->nb[1], h_proj->nb[1]);
                ggml_tensor * h2 = ggml_view_2d(dd_chain.ctx, h_proj, D, 1, h_proj->nb[1], 2 * h_proj->nb[1]);
                ggml_tensor * p0 = ggml_concat(dd_chain.ctx, h0, cb0_proj, 1);
                ggml_tensor * p1 = ggml_concat(dd_chain.ctx, h1, cb0_proj, 1);
                ggml_tensor * p2 = ggml_concat(dd_chain.ctx, h2, cb0_proj, 1);
                cur_x = ggml_concat(dd_chain.ctx, ggml_concat(dd_chain.ctx, p0, p1, 1), p2, 1);
            }
        } else {
            dd_chain.t_emb0 = ggml_new_tensor_2d(dd_chain.ctx, GGML_TYPE_F32, cfg.dd_hidden_size, 2 * B);
            ggml_set_input(dd_chain.t_emb0);
            cur_x = dd_chain.t_emb0;
        }

        std::array<ggml_tensor *, 3> cw = {nullptr, nullptr, nullptr};
        for (int b = 0; b < B; ++b) {
            cw[static_cast<size_t>(b)] = ggml_view_2d(dd_chain.ctx, dd_chain.t_cfg_w, 1, 1,
                                                      sizeof(float), static_cast<size_t>(b) * sizeof(float));
        }

        std::vector<ggml_tensor *> toks(static_cast<size_t>(n_heads_dd), nullptr);
        for (int head_idx = 0; head_idx < n_heads_dd; ++head_idx) {
            const int eff_B = (B > 1 && head_idx > 0 && head_idx >= dd_cfg_cutoff) ? 1 : B;
            const bool slice0 = (eff_B == 1 && B > 1 && use_dd_4d && !dd_k_batched.empty());
            ggml_tensor * logits = append_dd_step_ops(dd_chain.ctx, dd_chain.gf, cur_x, eff_B, head_idx, slice0); // [2048, eff_B]

            // In-graph CFG logit combination + 1/temperature scaling -> l2d [2048, 1]
            ggml_tensor * l2d = nullptr;
            if (eff_B == 1) {
                ggml_tensor * sc = (B > 1) ? dd_chain.t_inv_temp : cw[0];
                l2d = ggml_mul(dd_chain.ctx, ggml_reshape_2d(dd_chain.ctx, logits, cfg.codebook_size, 1), sc);
            } else {
                ggml_tensor * l0 = ggml_view_2d(dd_chain.ctx, logits, cfg.codebook_size, 1, logits->nb[1], 0);
                ggml_tensor * l1 = ggml_view_2d(dd_chain.ctx, logits, cfg.codebook_size, 1, logits->nb[1], logits->nb[1]);
                l2d = ggml_add(dd_chain.ctx, ggml_mul(dd_chain.ctx, l0, cw[0]), ggml_mul(dd_chain.ctx, l1, cw[1]));
                if (eff_B == 3) {
                    ggml_tensor * l2 = ggml_view_2d(dd_chain.ctx, logits, cfg.codebook_size, 1, logits->nb[1], 2 * logits->nb[1]);
                    l2d = ggml_add(dd_chain.ctx, l2d, ggml_mul(dd_chain.ctx, l2, cw[2]));
                }
            }

            if (eff_k > 0) {
                ggml_tensor * tidx = ggml_top_k(dd_chain.ctx, l2d, eff_k);
                l2d = ggml_top_k_mask(dd_chain.ctx, l2d, tidx, nullptr, nullptr, nullptr);
            }
            ggml_tensor * gn = ggml_view_2d(dd_chain.ctx, dd_chain.t_gumbel, cfg.codebook_size, 1,
                                            dd_chain.t_gumbel->nb[1],
                                            static_cast<size_t>(head_idx) * dd_chain.t_gumbel->nb[1]);
            ggml_tensor * tok = ggml_argmax(dd_chain.ctx, ggml_add(dd_chain.ctx, l2d, gn)); // [1] I32
            ggml_build_forward_expand(dd_chain.gf, tok);
            toks[static_cast<size_t>(head_idx)] = tok;

            if (head_idx + 1 < n_heads_dd) {
                const int next_B = (B > 1 && (head_idx + 1) >= dd_cfg_cutoff) ? 1 : B;
                ggml_tensor * emb1 = ggml_get_rows(dd_chain.ctx, dd_emb_gpu[static_cast<size_t>(head_idx + 1)], tok); // [1024, 1]
                if (next_B == 1) {
                    cur_x = emb1;
                } else if (next_B == 2) {
                    cur_x = ggml_concat(dd_chain.ctx, emb1, emb1, 1);
                } else {
                    cur_x = ggml_concat(dd_chain.ctx, ggml_concat(dd_chain.ctx, emb1, emb1, 1), emb1, 1);
                }
            }
        }

        // Balanced concat of all 15 I32 tokens into one [15] output (60-byte readback!)
        std::vector<ggml_tensor *> lvl = toks;
        while (lvl.size() > 1u) {
            std::vector<ggml_tensor *> nxt;
            nxt.reserve((lvl.size() + 1u) / 2u);
            for (size_t i = 0; i < lvl.size(); i += 2u) {
                nxt.push_back((i + 1u < lvl.size()) ? ggml_concat(dd_chain.ctx, lvl[i], lvl[i + 1u], 0) : lvl[i]);
            }
            lvl = std::move(nxt);
        }
        dd_chain.t_out = lvl[0];
        ggml_set_output(dd_chain.t_out);
        ggml_build_forward_expand(dd_chain.gf, dd_chain.t_out);

        dd_chain.allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!dd_chain.allocr || !ggml_gallocr_alloc_graph(dd_chain.allocr, dd_chain.gf)) {
            dd_chain.free_all();
            return false;
        }
        dd_chain.B          = B;
        dd_chain.top_k      = eff_k;
        dd_chain.gpu_inproj = do_gpu_inproj;
        return true;
    }

    // Run all 15 depth decoder steps -> frame[1..15]. Uses single-submit Vulkan chain when depth_top_p >= 1.0!
    bool run_depth_decoder_frame(int B, const std::array<std::vector<float>, 3> & bb_hiddens,
                                 const float * cfg_weights_raw, int32_t * frame16,
                                 float depth_temp, int depth_top_k, float depth_top_p,
                                 std::mt19937 & rng) {
        const int D = cfg.dd_hidden_size;
        const bool want_gpu_inproj = use_dd_gpu_inproj && dd_in_proj_gpu != nullptr &&
                                     frame16[0] >= 0 && frame16[0] < cfg.codebook_size;

        // Fast path: single-submit 15-step chained GPU graph!
        if (use_dd_chain && depth_top_p >= 0.9999f && init_dd_chain_graph(B, depth_top_k, want_gpu_inproj)) {
            if (dd_chain.gpu_inproj) {
                const int H = cfg.bb_hidden_size;
                std::vector<float> h_flat(static_cast<size_t>(B) * static_cast<size_t>(H));
                for (int b = 0; b < B; ++b) {
                    std::memcpy(h_flat.data() + static_cast<size_t>(b) * static_cast<size_t>(H),
                                bb_hiddens[static_cast<size_t>(b)].data(), static_cast<size_t>(H) * sizeof(float));
                }
                ggml_backend_tensor_set(dd_chain.t_bb_h, h_flat.data(), 0, h_flat.size() * sizeof(float));
                const int32_t cb0_tok = frame16[0];
                ggml_backend_tensor_set(dd_chain.t_cb0, &cb0_tok, 0, sizeof(int32_t));
            } else {
                std::vector<float> emb0(static_cast<size_t>(2 * B) * static_cast<size_t>(D), 0.0f);
                project_dd_input_batch(B, bb_hiddens, emb0.data());
                const float * cb0_ptr = nullptr;
                std::vector<float> cb0_fallback;
                if (frame16[0] >= 0 && frame16[0] < cfg.codebook_size &&
                    dd_cb0_proj_host.size() >= static_cast<size_t>(cfg.codebook_size) * static_cast<size_t>(D)) {
                    cb0_ptr = dd_cb0_proj_host.data() + static_cast<size_t>(frame16[0]) * static_cast<size_t>(D);
                } else {
                    std::vector<float> cb0_2048(static_cast<size_t>(cfg.bb_hidden_size), 0.0f);
                    dd_emb_host.dequant_row(frame16[0], cb0_2048.data(), 1.0f, false);
                    cb0_fallback.assign(static_cast<size_t>(D), 0.0f);
                    project_dd_input(cb0_2048.data(), cb0_fallback.data());
                    cb0_ptr = cb0_fallback.data();
                }
                for (int b = 0; b < B; ++b) {
                    std::memcpy(emb0.data() + static_cast<size_t>(2 * b + 1) * static_cast<size_t>(D),
                                cb0_ptr, static_cast<size_t>(D) * sizeof(float));
                }
                ggml_backend_tensor_set(dd_chain.t_emb0, emb0.data(), 0, emb0.size() * sizeof(float));
            }

            std::array<float, 3> cw = {0.0f, 0.0f, 0.0f};
            const float inv_t = (depth_temp > 1e-6f) ? (1.0f / depth_temp) : 1.0f;
            for (int b = 0; b < B; ++b) cw[static_cast<size_t>(b)] = cfg_weights_raw[b] * inv_t;
            ggml_backend_tensor_set(dd_chain.t_cfg_w, cw.data(), 0, static_cast<size_t>(B) * sizeof(float));
            if (dd_chain.t_inv_temp && dd_chain.t_inv_temp->buffer) {
                ggml_backend_tensor_set(dd_chain.t_inv_temp, &inv_t, 0, sizeof(float));
            }

            const int n_heads_dd = cfg.num_codebooks - 1;
            const size_t n_gumbel = static_cast<size_t>(n_heads_dd) * static_cast<size_t>(cfg.codebook_size);
            dd_gumbel_buf.resize(n_gumbel);
            if (depth_temp > 1e-6f) {
                // Fast float Gumbel(-log(-log(u))) using mt19937 directly (avoids double libm & per-frame alloc)
                constexpr float kInvU32 = 1.0f / 4294967296.0f;
                for (size_t i = 0; i < n_gumbel; ++i) {
                    const float u = std::clamp((static_cast<float>(rng()) + 0.5f) * kInvU32, 1e-7f, 1.0f - 1e-7f);
                    dd_gumbel_buf[i] = -std::log(-std::log(u));
                }
            } else {
                std::fill(dd_gumbel_buf.begin(), dd_gumbel_buf.end(), 0.0f);
            }
            ggml_backend_tensor_set(dd_chain.t_gumbel, dd_gumbel_buf.data(), 0, dd_gumbel_buf.size() * sizeof(float));

            if (ggml_backend_graph_compute(backend, dd_chain.gf) == GGML_STATUS_SUCCESS) {
                std::array<int32_t, 15> sampled{};
                ggml_backend_tensor_get(dd_chain.t_out, sampled.data(), 0, sampled.size() * sizeof(int32_t));
                for (int i = 0; i < 15; ++i) frame16[i + 1] = sampled[static_cast<size_t>(i)];
                return true;
            }
        }

        // Assemble t_emb0 [1024, 2*B] on CPU for fallback path
        std::vector<float> emb0(static_cast<size_t>(2 * B) * static_cast<size_t>(D), 0.0f);
        project_dd_input_batch(B, bb_hiddens, emb0.data());
        const float * cb0_ptr = nullptr;
        std::vector<float> cb0_fallback;
        if (frame16[0] >= 0 && frame16[0] < cfg.codebook_size &&
            dd_cb0_proj_host.size() >= static_cast<size_t>(cfg.codebook_size) * static_cast<size_t>(D)) {
            cb0_ptr = dd_cb0_proj_host.data() + static_cast<size_t>(frame16[0]) * static_cast<size_t>(D);
        } else {
            std::vector<float> cb0_2048(static_cast<size_t>(cfg.bb_hidden_size), 0.0f);
            dd_emb_host.dequant_row(frame16[0], cb0_2048.data(), 1.0f, false);
            cb0_fallback.assign(static_cast<size_t>(D), 0.0f);
            project_dd_input(cb0_2048.data(), cb0_fallback.data());
            cb0_ptr = cb0_fallback.data();
        }
        for (int b = 0; b < B; ++b) {
            std::memcpy(emb0.data() + static_cast<size_t>(2 * b + 1) * static_cast<size_t>(D),
                        cb0_ptr, static_cast<size_t>(D) * sizeof(float));
        }

        // Fallback step-by-step path (used when depth_top_p < 1.0 or GGML_ARIFI_BREEZE_DD_CHAIN=0)
        for (int b = 0; b < B; ++b) {
            if (!ensure_kv_branch(b)) return false;
        }
        std::vector<float> step_in = emb0;
        std::vector<float> tmp2048(static_cast<size_t>(cfg.bb_hidden_size));
        std::vector<float> tmp1024(static_cast<size_t>(D));

        for (int head_idx = 0; head_idx < cfg.num_codebooks - 1; ++head_idx) {
            const int n_tok_tot = (head_idx == 0) ? (2 * B) : B;
            const size_t max_nodes = 256u + static_cast<size_t>(cfg.dd_n_layers) * static_cast<size_t>(32 + 16 * B);
            const size_t gmem_sz   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
            ggml_context * gctx = ggml_init({gmem_sz, nullptr, true});
            if (!gctx) return false;

            ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);
            ggml_tensor * t_in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, n_tok_tot);
            ggml_set_input(t_in);
            ggml_tensor * logits = append_dd_step_ops(gctx, gf, t_in, B, head_idx); // [2048, B]
            ggml_set_output(logits);
            ggml_build_forward_expand(gf, logits);

            ggml_gallocr_t allocr = shared_allocr ? shared_allocr : own_allocr;
            if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) {
                ggml_free(gctx);
                return false;
            }
            ggml_backend_tensor_set(t_in, step_in.data(), 0, step_in.size() * sizeof(float));
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                ggml_free(gctx);
                return false;
            }

            std::vector<float> all_l(static_cast<size_t>(B) * static_cast<size_t>(cfg.codebook_size));
            ggml_backend_tensor_get(logits, all_l.data(), 0, all_l.size() * sizeof(float));
            ggml_free(gctx);

            std::vector<float> comb(static_cast<size_t>(cfg.codebook_size), 0.0f);
            for (int b = 0; b < B; ++b) {
                const float w = cfg_weights_raw[b];
                const float * lb = all_l.data() + static_cast<size_t>(b) * static_cast<size_t>(cfg.codebook_size);
                for (int v = 0; v < cfg.codebook_size; ++v) comb[static_cast<size_t>(v)] += w * lb[v];
            }
            const int32_t tok_id = sample_logits_cpu(comb, depth_temp, depth_top_k, depth_top_p, rng);
            frame16[head_idx + 1] = tok_id;

            if (head_idx + 1 < cfg.num_codebooks - 1) {
                const int row = tok_id + (head_idx + 1) * cfg.audio_vocab_size;
                dd_emb_host.dequant_row(row, tmp2048.data(), 1.0f, false);
                project_dd_input(tmp2048.data(), tmp1024.data());
                step_in.resize(static_cast<size_t>(B) * static_cast<size_t>(D));
                for (int b = 0; b < B; ++b) {
                    std::memcpy(step_in.data() + static_cast<size_t>(b) * static_cast<size_t>(D),
                                tmp1024.data(), static_cast<size_t>(D) * sizeof(float));
                }
            }
        }
        return true;
    }
};

BreezeTtsModel::BreezeTtsModel() : impl_(std::make_unique<Impl>()) {}
BreezeTtsModel::~BreezeTtsModel() = default;

bool BreezeTtsModel::is_breeze_tts_gguf(const std::string & gguf_path) {
    gguf_init_params gp = {true, nullptr};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx) return false;
    const std::string arch = get_str_kv(gctx, "general.architecture", "");
    gguf_free(gctx);
    return arch == "breeze_tts";
}

std::string BreezeTtsModel::select_mode(const BreezeTtsSynthOptions & opts) {
    const bool has_ref = (!opts.ref_wav_path.empty() || !opts.ref_codes.empty()) && !opts.ref_text.empty();
    const bool has_ins = !opts.instruct.empty();
    if (has_ref) return has_ins ? "ref_edit_tata" : "ref_clone_tata";
    return has_ins ? "tts_instruction" : "tts_plain";
}

bool BreezeTtsModel::load(const std::string & model_gguf,
                          const std::string & decoder_gguf,
                          const std::string & encoder_gguf,
                          BreezeTtsLoadOptions opts,
                          std::string *       err) {
    if (!load_with_shared_decoder(model_gguf, nullptr, encoder_gguf, opts, err)) {
        return false;
    }
    Qwen3TtsLoadOptions dec_opts;
    const bool dec_gpu      = opts.use_vulkan && !opts.decoder_force_cpu;
    dec_opts.use_vulkan     = dec_gpu;
    dec_opts.gpu_device     = opts.gpu_device;
    dec_opts.cpu_threads    = opts.cpu_threads;
    dec_opts.shared_backend = dec_gpu ? impl_->backend : nullptr;
    dec_opts.shared_allocr  = dec_gpu ? impl_->shared_allocr : nullptr;
    if (!impl_->owned_decoder.load(decoder_gguf, dec_opts, err)) {
        impl_->reset();
        return false;
    }
    impl_->active_decoder = &impl_->owned_decoder;
    return true;
}

bool BreezeTtsModel::load_with_shared_decoder(const std::string &   model_gguf,
                                              Qwen3TtsDecoder12Hz * shared_decoder,
                                              const std::string &   encoder_gguf,
                                              BreezeTtsLoadOptions  opts,
                                              std::string *         err) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->reset();

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp = {true, &meta_ctx};
    gguf_context * gctx = gguf_init_from_file(model_gguf.c_str(), gp);
    if (!gctx || !meta_ctx) {
        if (err) *err = "BreezeTtsModel: failed to open GGUF: " + model_gguf;
        if (gctx) gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }

    const std::string arch = get_str_kv(gctx, "general.architecture", "");
    if (arch != "breeze_tts") {
        if (err) *err = "BreezeTtsModel: expected general.architecture='breeze_tts', got '" + arch + "'";
        gguf_free(gctx); ggml_free(meta_ctx);
        return false;
    }

    impl_->model_path = model_gguf;
    auto & c = impl_->cfg;
    c.quant                 = get_str_kv(gctx, "breeze.quant", "q8_0");
    c.te_vocab_size         = static_cast<int>(get_u32_kv(gctx, "breeze.te.vocab_size", 262158));
    c.te_n_layers           = static_cast<int>(get_u32_kv(gctx, "breeze.te.n_layers", 26));
    c.te_hidden_size        = static_cast<int>(get_u32_kv(gctx, "breeze.te.hidden_size", 1152));
    c.te_inter_size         = static_cast<int>(get_u32_kv(gctx, "breeze.te.inter_size", 6912));
    c.te_n_heads            = static_cast<int>(get_u32_kv(gctx, "breeze.te.n_heads", 4));
    c.te_n_kv_heads         = static_cast<int>(get_u32_kv(gctx, "breeze.te.n_kv_heads", 1));
    c.te_head_dim           = static_cast<int>(get_u32_kv(gctx, "breeze.te.head_dim", 256));
    c.te_rms_eps            = get_f32_kv(gctx, "breeze.te.rms_eps", 1e-6f);
    c.te_query_pre_attn     = get_f32_kv(gctx, "breeze.te.query_pre_attn_scalar", 256.0f);
    c.te_sliding_window     = static_cast<int>(get_u32_kv(gctx, "breeze.te.sliding_window", 512));
    c.te_eoi_token_id       = static_cast<int>(get_u32_kv(gctx, "breeze.te.eoi_token_id", 256000));
    c.te_rope_theta_sliding = get_f32_kv(gctx, "breeze.te.rope_theta_sliding", 10000.0f);
    c.te_rope_theta_full    = get_f32_kv(gctx, "breeze.te.rope_theta_full", 1000000.0f);
    c.te_rope_factor_full   = get_f32_kv(gctx, "breeze.te.rope_factor_full", 8.0f);
    c.te_full_attn_layers.clear();
    if (const int64_t fk = gguf_find_key(gctx, "breeze.te.full_attn_layers"); fk >= 0) {
        const size_t fn = gguf_get_arr_n(gctx, fk);
        const int32_t * fp = static_cast<const int32_t *>(gguf_get_arr_data(gctx, fk));
        if (fp) c.te_full_attn_layers.assign(fp, fp + fn);
    } else {
        c.te_full_attn_layers = {5, 11, 17, 23};
    }

    c.bb_n_layers           = static_cast<int>(get_u32_kv(gctx, "breeze.bb.n_layers", 28));
    c.bb_hidden_size        = static_cast<int>(get_u32_kv(gctx, "breeze.bb.hidden_size", 2048));
    c.bb_inter_size         = static_cast<int>(get_u32_kv(gctx, "breeze.bb.inter_size", 6144));
    c.bb_n_heads            = static_cast<int>(get_u32_kv(gctx, "breeze.bb.n_heads", 16));
    c.bb_n_kv_heads         = static_cast<int>(get_u32_kv(gctx, "breeze.bb.n_kv_heads", 8));
    c.bb_head_dim           = static_cast<int>(get_u32_kv(gctx, "breeze.bb.head_dim", 128));
    c.bb_rms_eps            = get_f32_kv(gctx, "breeze.bb.rms_eps", 1e-6f);
    c.bb_rope_theta         = get_f32_kv(gctx, "breeze.bb.rope_theta", 1000000.0f);

    c.num_codebooks         = static_cast<int>(get_u32_kv(gctx, "breeze.num_codebooks", 16));
    c.codebook_size         = static_cast<int>(get_u32_kv(gctx, "breeze.codebook_size", 2048));
    c.audio_vocab_size      = static_cast<int>(get_u32_kv(gctx, "breeze.audio_vocab_size", 2051));
    c.backbone_eos_id       = static_cast<int>(get_u32_kv(gctx, "breeze.backbone_eos_id", 2051));
    c.codebook_eos_id       = static_cast<int>(get_u32_kv(gctx, "breeze.codebook_eos_id", 0));
    c.codebook_pad_id       = static_cast<int>(get_u32_kv(gctx, "breeze.codebook_pad_id", 2050));
    c.audio_token_id        = static_cast<int>(get_u32_kv(gctx, "breeze.audio_token_id", 262144));
    c.audio_eos_token_id    = static_cast<int>(get_u32_kv(gctx, "breeze.audio_eos_token_id", 262145));

    c.dd_n_layers           = static_cast<int>(get_u32_kv(gctx, "breeze.dd.n_layers", 12));
    c.dd_hidden_size        = static_cast<int>(get_u32_kv(gctx, "breeze.dd.hidden_size", 1024));
    c.dd_inter_size         = static_cast<int>(get_u32_kv(gctx, "breeze.dd.inter_size", 8192));
    c.dd_n_heads            = static_cast<int>(get_u32_kv(gctx, "breeze.dd.n_heads", 8));
    c.dd_n_kv_heads         = static_cast<int>(get_u32_kv(gctx, "breeze.dd.n_kv_heads", 2));
    c.dd_head_dim           = static_cast<int>(get_u32_kv(gctx, "breeze.dd.head_dim", 128));
    c.dd_rms_eps            = get_f32_kv(gctx, "breeze.dd.rms_eps", 1e-5f);
    c.dd_rope_theta         = get_f32_kv(gctx, "breeze.dd.rope_theta", 500000.0f);
    c.dd_rope_factor        = get_f32_kv(gctx, "breeze.dd.rope_factor", 32.0f);
    c.dd_rope_low_freq      = get_f32_kv(gctx, "breeze.dd.rope_low_freq_factor", 0.001953125f);
    c.dd_rope_high_freq     = get_f32_kv(gctx, "breeze.dd.rope_high_freq_factor", 0.0078125f);
    c.dd_rope_orig_max_pos  = static_cast<int>(get_u32_kv(gctx, "breeze.dd.rope_orig_max_pos", 16));

    if (!impl_->tok.load_from_gguf(gctx, err)) {
        gguf_free(gctx); ggml_free(meta_ctx);
        return false;
    }

    if (shared_decoder && !opts.shared_backend) {
        opts.shared_backend = shared_decoder->raw_backend();
    }
    impl_->backend = create_backend(opts, impl_->owns_backend, impl_->bname);
    if (!impl_->backend) {
        if (err) *err = "BreezeTtsModel: failed to initialize backend";
        gguf_free(gctx); ggml_free(meta_ctx);
        return false;
    }
    impl_->shared_allocr = static_cast<ggml_gallocr_t>(opts.shared_allocr);
    if (!impl_->shared_allocr) {
        impl_->own_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
    }

    impl_->use_fused = true;
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_FUSE")) {
        if (ev[0] == '0') impl_->use_fused = false;
    }
    impl_->use_dd_chain = !ggml_backend_is_cpu(impl_->backend);
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_DD_CHAIN")) {
        if (ev[0] == '0') impl_->use_dd_chain = false;
        else if (ev[0] == '1') impl_->use_dd_chain = true;
    }
    impl_->use_dd_4d = true;
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_DD_4D")) {
        if (ev[0] == '0') impl_->use_dd_4d = false;
        else if (ev[0] == '1') impl_->use_dd_4d = true;
    }
    impl_->use_rope_set_rows = true;
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_ROPE_SET_ROWS")) {
        if (ev[0] == '0') impl_->use_rope_set_rows = false;
        else if (ev[0] == '1') impl_->use_rope_set_rows = true;
    }
    impl_->use_dd_gpu_inproj = !ggml_backend_is_cpu(impl_->backend);
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_GPU_INPROJ")) {
        if (ev[0] == '0') impl_->use_dd_gpu_inproj = false;
        else if (ev[0] == '1') impl_->use_dd_gpu_inproj = true;
    }
    impl_->use_bb_cache = !ggml_backend_is_cpu(impl_->backend);
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_BB_CACHE")) {
        if (ev[0] == '0') impl_->use_bb_cache = false;
        else if (ev[0] == '1') impl_->use_bb_cache = true;
    }
    impl_->use_bb_4d = true;
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_BB_4D")) {
        if (ev[0] == '0') impl_->use_bb_4d = false;
        else if (ev[0] == '1') impl_->use_bb_4d = true;
    }
    impl_->use_bb_ref_cache = true;
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_REF_KV_CACHE")) {
        if (ev[0] == '0') impl_->use_bb_ref_cache = false;
        else if (ev[0] == '1') impl_->use_bb_ref_cache = true;
    }
    impl_->dd_cfg_cutoff = 15;
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_DD_CFG_CUTOFF")) {
        impl_->dd_cfg_cutoff = std::clamp(std::atoi(ev), 1, 15);
    }
    // Auto-enable dense Vulkan MMVQ fused MUL_MAT_GATE_UP_SWIGLU + RMS_NORM_MUL_Q8 (bit-exact):
    // Eliminates 180 GLU dispatches + 35.4 MB/frame of intermediate gate+up DRAM round-trips in
    // Breeze-TTS-2's 12L I=8192 Depth Decoder (-6.9% quiet GPU -> RTF 0.96, -27.4% under contention).
    auto type_has_vk_mmvq_gu = [](ggml_type t) -> bool {
        switch (t) {
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ4_NL:
                return true;
            default:
                return false;
        }
    };
    const bool is_vk_breeze = impl_->bname.rfind("Vulkan", 0) == 0;
    const char * env_vk_gu  = std::getenv("GGML_ARIFI_GATE_UP_SWIGLU");
    const int vk_gu_mode    = (env_vk_gu && env_vk_gu[0]) ? std::atoi(env_vk_gu) : 1;
    ggml_tensor * meta_bb_g0 = ggml_get_tensor(meta_ctx, "bb.blk.0.gate.w");
    ggml_tensor * meta_dd_g0 = ggml_get_tensor(meta_ctx, "dd.blk.0.gate.w");
    bool bb_split_gu = is_vk_breeze && ((vk_gu_mode & 2) != 0) && meta_bb_g0 && type_has_vk_mmvq_gu(meta_bb_g0->type);
    bool dd_split_gu = is_vk_breeze && ((vk_gu_mode & 2) != 0) && meta_dd_g0 && type_has_vk_mmvq_gu(meta_dd_g0->type);
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_SPLIT_GU")) {
        const bool on = (ev[0] == '1');
        bb_split_gu = on;
        dd_split_gu = on;
    }
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_BB_SPLIT_GU")) {
        bb_split_gu = (ev[0] == '1');
    }
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_DD_SPLIT_GU")) {
        dd_split_gu = (ev[0] == '1');
    }

    // Infer real runtime quantization string directly from tensor types (never stale after --quantize)
    if (ggml_tensor * bb_q = ggml_get_tensor(meta_ctx, "bb.blk.0.q.w")) {
        std::string bbt = ggml_type_name(bb_q->type);
        if (ggml_tensor * bb_g = ggml_get_tensor(meta_ctx, "bb.blk.0.gate.w")) {
            std::string bbf = ggml_type_name(bb_g->type);
            if (bbf != bbt) bbt += "/" + bbf;
        }
        if (ggml_tensor * dd_q = ggml_get_tensor(meta_ctx, "dd.blk.0.q.w")) {
            std::string ddt = ggml_type_name(dd_q->type);
            if (ggml_tensor * dd_g = ggml_get_tensor(meta_ctx, "dd.blk.0.gate.w")) {
                std::string ddf = ggml_type_name(dd_g->type);
                if (ddf != ddt) ddt += "/" + ddf;
            }
            c.quant = (ddt != bbt) ? (bbt + "+dd:" + ddt) : bbt;
        } else {
            c.quant = bbt;
        }
    }

    // Zero-copy read-only mmap of GGUF (eliminates 68 MiB anon RAM on dd.emb.w and unlocks -377 MiB GPU VRAM CPU te.*)
    const size_t data_off_gguf = gguf_get_data_offset(gctx);
    const bool have_mmap = impl_->mapped.open(model_gguf, nullptr) && data_off_gguf < impl_->mapped.size();
    impl_->use_te_cpu = have_mmap && (impl_->bname != "CPU");
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_TE_CPU")) {
        impl_->use_te_cpu = (std::atoi(ev) != 0) && have_mmap;
    }
    impl_->use_te_evict = true;
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_TE_EVICT")) {
        impl_->use_te_evict = (std::atoi(ev) != 0);
    }

    // Host-only / disk-seek tensors (kept OFF GPU VRAM!)
    auto is_host_only = [](const char * nm) {
        return std::strcmp(nm, "te.emb.w") == 0 ||
               std::strcmp(nm, "te.eoi_emb") == 0 ||
               std::strcmp(nm, "dd.emb.w") == 0 ||
               std::strcmp(nm, "dd.in_proj.w") == 0;
    };
    auto is_te_offload = [&](const char * nm) {
        return impl_->use_te_cpu && std::strncmp(nm, "te.", 3) == 0 && !is_host_only(nm);
    };

    // Load-time zero-VRAM QKV & Gate+Up fusion groups across TE (when GPU), Backbone, and Depth Decoder
    struct FusedGroup {
        std::string              fused_name;
        std::vector<std::string> src_names;
        ggml_type                type = GGML_TYPE_F32;
        int64_t                  ne0  = 0;
        int64_t                  ne1  = 0;
    };
    std::vector<FusedGroup> fused_groups;
    std::unordered_map<std::string, bool> fused_skip;
    auto try_register_fused = [&](const std::string & fname, const std::vector<std::string> & srcs) {
        if (!impl_->use_fused) return;
        ggml_type t0 = GGML_TYPE_COUNT;
        int64_t ne0 = 0, ne1_sum = 0;
        for (const auto & s : srcs) {
            ggml_tensor * t = ggml_get_tensor(meta_ctx, s.c_str());
            if (!t) return;
            if (t0 == GGML_TYPE_COUNT) { t0 = t->type; ne0 = t->ne[0]; }
            else if (t->type != t0 || t->ne[0] != ne0) return;
            ne1_sum += t->ne[1];
        }
        for (const auto & s : srcs) fused_skip[s] = true;
        fused_groups.push_back({fname, srcs, t0, ne0, ne1_sum});
    };

    if (!impl_->use_te_cpu) {
        for (int l = 0; l < c.te_n_layers; ++l) {
            const std::string p = "te.blk." + std::to_string(l) + ".";
            try_register_fused(p + "qkv.w", {p + "q.w", p + "k.w", p + "v.w"});
        }
    }
    for (int l = 0; l < c.bb_n_layers; ++l) {
        const std::string p = "bb.blk." + std::to_string(l) + ".";
        try_register_fused(p + "qkv.w",     {p + "q.w", p + "k.w", p + "v.w"});
        if (!bb_split_gu) try_register_fused(p + "gate_up.w", {p + "gate.w", p + "up.w"});
    }
    for (int l = 0; l < c.dd_n_layers; ++l) {
        const std::string p = "dd.blk." + std::to_string(l) + ".";
        try_register_fused(p + "qkv.w",     {p + "q.w", p + "k.w", p + "v.w"});
        if (!dd_split_gu) try_register_fused(p + "gate_up.w", {p + "gate.w", p + "up.w"});
    }

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    impl_->wctx = ggml_init({ggml_tensor_overhead() * (static_cast<size_t>(n_tensors) + fused_groups.size() + 16u), nullptr, true});
    if (impl_->use_te_cpu) {
        impl_->te_wctx = ggml_init({ggml_tensor_overhead() * (static_cast<size_t>(n_tensors) + 16u), nullptr, true});
    }
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * nm = gguf_get_tensor_name(gctx, i);
        if (is_host_only(nm) || fused_skip.count(nm)) continue;
        ggml_tensor * src = ggml_get_tensor(meta_ctx, nm);
        if (!src) continue;
        if (is_te_offload(nm)) {
            ggml_tensor * dst = ggml_dup_tensor(impl_->te_wctx, src);
            ggml_set_name(dst, nm);
        } else {
            ggml_tensor * dst = ggml_dup_tensor(impl_->wctx, src);
            ggml_set_name(dst, nm);
        }
    }
    for (const auto & fg : fused_groups) {
        ggml_tensor * dst = ggml_new_tensor_2d(impl_->wctx, fg.type, fg.ne0, fg.ne1);
        ggml_set_name(dst, fg.fused_name.c_str());
    }

    impl_->wbuf = ggml_backend_alloc_ctx_tensors(impl_->wctx, impl_->backend);
    if (!impl_->wbuf) {
        if (err) *err = "BreezeTtsModel: backend weight allocation failed";
        gguf_free(gctx); ggml_free(meta_ctx); impl_->reset();
        return false;
    }
    impl_->wbytes = ggml_backend_buffer_get_size(impl_->wbuf);

    if (impl_->use_te_cpu) {
        uint8_t * mbase = impl_->mapped.data() + data_off_gguf;
        const size_t msz = impl_->mapped.size() - data_off_gguf;
        impl_->te_backend = ggml_backend_cpu_init();
        if (!impl_->te_backend) {
            if (err) *err = "BreezeTtsModel: failed to init CPU backend for text encoder";
            gguf_free(gctx); ggml_free(meta_ctx); impl_->reset();
            return false;
        }
        ggml_backend_cpu_set_n_threads(impl_->te_backend, opts.cpu_threads);
        impl_->te_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->te_backend));
        impl_->te_wbuf = ggml_backend_cpu_buffer_from_ptr(mbase, msz);
        if (!impl_->te_allocr || !impl_->te_wbuf) {
            if (err) *err = "BreezeTtsModel: failed to wrap mmap buffer for CPU text encoder";
            gguf_free(gctx); ggml_free(meta_ctx); impl_->reset();
            return false;
        }
        size_t te_lo = impl_->mapped.size();
        size_t te_hi = 0;
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * nm = gguf_get_tensor_name(gctx, i);
            ggml_tensor * dst = ggml_get_tensor(impl_->te_wctx, nm);
            if (!dst) continue;
            const size_t toff = gguf_get_tensor_offset(gctx, i);
            const size_t tsz  = ggml_nbytes(dst);
            if (toff + tsz > msz) {
                if (err) *err = std::string("BreezeTtsModel: truncated TE tensor in mmap: ") + nm;
                gguf_free(gctx); ggml_free(meta_ctx); impl_->reset();
                return false;
            }
            dst->data   = mbase + toff;
            dst->buffer = impl_->te_wbuf;
            const size_t foff = data_off_gguf + toff;
            if (foff < te_lo) te_lo = foff;
            if (foff + tsz > te_hi) te_hi = foff + tsz;
        }
        if (te_hi > te_lo) {
            impl_->te_mmap_begin = te_lo;
            impl_->te_mmap_end   = te_hi;
        }
    }

    try {
        std::ifstream ifs(model_gguf, std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot reopen model GGUF");
        const size_t data_off = gguf_get_data_offset(gctx);

        // 1. Record lazy disk-seek coordinates for te.emb.w [262158, 1152] Q8_0 (0 MiB RAM/VRAM!)
        {
            const int64_t tid = gguf_find_tensor(gctx, "te.emb.w");
            if (tid < 0) throw std::runtime_error("missing te.emb.w");
            ggml_tensor * t = ggml_get_tensor(meta_ctx, "te.emb.w");
            if (!t || t->type != GGML_TYPE_Q8_0) throw std::runtime_error("te.emb.w must be Q8_0");
            impl_->te_emb_file_off  = data_off + gguf_get_tensor_offset(gctx, tid);
            impl_->te_emb_row_bytes = static_cast<size_t>(c.te_hidden_size / 32) * 34u;
        }
        // 2. Read te.eoi_emb [1152] F32
        {
            const int64_t tid = gguf_find_tensor(gctx, "te.eoi_emb");
            if (tid >= 0) {
                impl_->te_eoi_emb.resize(static_cast<size_t>(c.te_hidden_size));
                ifs.seekg(static_cast<std::streamoff>(data_off + gguf_get_tensor_offset(gctx, tid)));
                ifs.read(reinterpret_cast<char *>(impl_->te_eoi_emb.data()),
                         static_cast<std::streamsize>(impl_->te_eoi_emb.size() * sizeof(float)));
            }
        }
        // 3. Bind host Q8_0 audio codebook table dd.emb.w [32816, 2048] via zero-copy mmap (-68 MiB anon CPU RAM!)
        {
            const int64_t tid = gguf_find_tensor(gctx, "dd.emb.w");
            if (tid < 0) throw std::runtime_error("missing dd.emb.w");
            ggml_tensor * t = ggml_get_tensor(meta_ctx, "dd.emb.w");
            if (!t || t->type != GGML_TYPE_Q8_0) throw std::runtime_error("dd.emb.w must be Q8_0");
            impl_->dd_emb_host.cols      = static_cast<int>(t->ne[0]);
            impl_->dd_emb_host.rows      = static_cast<int>(t->ne[1]);
            impl_->dd_emb_host.row_bytes = static_cast<size_t>(t->ne[0] / 32) * 34u;
            const size_t sz  = gguf_get_tensor_size(gctx, tid);
            const size_t off = data_off + gguf_get_tensor_offset(gctx, tid);
            if (have_mmap && off + sz <= impl_->mapped.size()) {
                impl_->dd_emb_host.mapped_ptr = impl_->mapped.data() + off;
            } else {
                impl_->dd_emb_host.data.resize(sz);
                ifs.seekg(static_cast<std::streamoff>(off));
                ifs.read(reinterpret_cast<char *>(impl_->dd_emb_host.data.data()), static_cast<std::streamsize>(sz));
            }
        }
        // 4. Read dd.in_proj.w [1024, 2048] F16 -> F32 on host
        {
            const int64_t tid = gguf_find_tensor(gctx, "dd.in_proj.w");
            if (tid < 0) throw std::runtime_error("missing dd.in_proj.w");
            ggml_tensor * t = ggml_get_tensor(meta_ctx, "dd.in_proj.w");
            const size_t n = static_cast<size_t>(ggml_nelements(t));
            impl_->dd_in_proj_host.resize(n);
            ifs.seekg(static_cast<std::streamoff>(data_off + gguf_get_tensor_offset(gctx, tid)));
            if (t->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> tmp(n);
                ifs.read(reinterpret_cast<char *>(tmp.data()), static_cast<std::streamsize>(n * sizeof(ggml_fp16_t)));
                for (size_t i = 0; i < n; ++i) impl_->dd_in_proj_host[i] = ggml_fp16_to_fp32(tmp[i]);
            } else if (t->type == GGML_TYPE_F32) {
                ifs.read(reinterpret_cast<char *>(impl_->dd_in_proj_host.data()), static_cast<std::streamsize>(n * sizeof(float)));
            } else {
                throw std::runtime_error("unsupported dd.in_proj.w dtype");
            }
        }

        // 5. Upload unfused GPU tensors (zero-copy directly from mmap when available)
        std::vector<uint8_t> staging;
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * nm = gguf_get_tensor_name(gctx, i);
            ggml_tensor * dst = ggml_get_tensor(impl_->wctx, nm);
            if (!dst) continue;
            const size_t off = data_off + gguf_get_tensor_offset(gctx, i);
            const size_t sz  = gguf_get_tensor_size(gctx, i);
            if (have_mmap && off + sz <= impl_->mapped.size()) {
                ggml_backend_tensor_set(dst, impl_->mapped.data() + off, 0, sz);
            } else {
                staging.resize(sz);
                ifs.seekg(static_cast<std::streamoff>(off));
                ifs.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(sz));
                ggml_backend_tensor_set(dst, staging.data(), 0, sz);
            }
        }
        // 6. Upload fused QKV / Gate+Up tensors directly into concatenated slices
        for (const auto & fg : fused_groups) {
            ggml_tensor * dst = ggml_get_tensor(impl_->wctx, fg.fused_name.c_str());
            size_t dst_off = 0;
            for (const auto & s : fg.src_names) {
                const int64_t tid = gguf_find_tensor(gctx, s.c_str());
                const size_t off  = data_off + gguf_get_tensor_offset(gctx, tid);
                const size_t sz   = gguf_get_tensor_size(gctx, tid);
                if (have_mmap && off + sz <= impl_->mapped.size()) {
                    ggml_backend_tensor_set(dst, impl_->mapped.data() + off, dst_off, sz);
                } else {
                    staging.resize(sz);
                    ifs.seekg(static_cast<std::streamoff>(off));
                    ifs.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(sz));
                    ggml_backend_tensor_set(dst, staging.data(), dst_off, sz);
                }
                dst_off += sz;
            }
        }
        // Release GPU-uploaded file pages from process RssFile immediately after upload
        if (have_mmap && impl_->use_te_evict) {
            impl_->mapped.evict();
        }

        auto req = [&](const std::string & nm) -> ggml_tensor * {
            ggml_tensor * t = ggml_get_tensor(impl_->wctx, nm.c_str());
            if (!t && impl_->te_wctx) t = ggml_get_tensor(impl_->te_wctx, nm.c_str());
            if (!t) throw std::runtime_error("missing tensor " + nm);
            return t;
        };
        auto opt = [&](const std::string & nm) -> ggml_tensor * {
            ggml_tensor * t = ggml_get_tensor(impl_->wctx, nm.c_str());
            if (!t && impl_->te_wctx) t = ggml_get_tensor(impl_->te_wctx, nm.c_str());
            return t;
        };

        std::unordered_set<int32_t> full_set(c.te_full_attn_layers.begin(), c.te_full_attn_layers.end());
        impl_->te_layers.resize(static_cast<size_t>(c.te_n_layers));
        for (int l = 0; l < c.te_n_layers; ++l) {
            const std::string p = "te.blk." + std::to_string(l) + ".";
            auto & lw = impl_->te_layers[static_cast<size_t>(l)];
            lw.pre_attn_ln  = req(p + "pre_attn_ln.w");
            lw.post_attn_ln = req(p + "post_attn_ln.w");
            lw.pre_ff_ln    = req(p + "pre_ff_ln.w");
            lw.post_ff_ln   = req(p + "post_ff_ln.w");
            lw.q_norm       = req(p + "q_norm.w");
            lw.k_norm       = req(p + "k_norm.w");
            lw.qkv_w        = opt(p + "qkv.w");
            if (!lw.qkv_w) { lw.q_w = req(p + "q.w"); lw.k_w = req(p + "k.w"); lw.v_w = req(p + "v.w"); }
            lw.o_w          = req(p + "o.w");
            lw.gate_up_w    = opt(p + "gate_up.w");
            if (!lw.gate_up_w) { lw.gate_w = req(p + "gate.w"); lw.up_w = req(p + "up.w"); }
            lw.down_w       = req(p + "down.w");
            lw.is_full      = full_set.count(l) > 0;
        }
        impl_->te_norm_w = req("te.norm.w");
        impl_->te_proj_w = req("te.proj.w");

        impl_->bb_layers.resize(static_cast<size_t>(c.bb_n_layers));
        for (int l = 0; l < c.bb_n_layers; ++l) {
            const std::string p = "bb.blk." + std::to_string(l) + ".";
            auto & lw = impl_->bb_layers[static_cast<size_t>(l)];
            lw.ln1_w     = req(p + "ln1.w");
            lw.ln2_w     = req(p + "ln2.w");
            lw.q_norm    = req(p + "q_norm.w");
            lw.k_norm    = req(p + "k_norm.w");
            lw.qkv_w     = opt(p + "qkv.w");
            if (!lw.qkv_w) { lw.q_w = req(p + "q.w"); lw.k_w = req(p + "k.w"); lw.v_w = req(p + "v.w"); }
            lw.o_w       = req(p + "o.w");
            lw.gate_up_w = opt(p + "gate_up.w");
            if (!lw.gate_up_w) { lw.gate_w = req(p + "gate.w"); lw.up_w = req(p + "up.w"); }
            lw.down_w    = req(p + "down.w");
        }
        impl_->bb_norm_w    = req("bb.norm.w");
        impl_->bb_lm_head_w = req("bb.lm_head.w");

        impl_->dd_layers.resize(static_cast<size_t>(c.dd_n_layers));
        for (int l = 0; l < c.dd_n_layers; ++l) {
            const std::string p = "dd.blk." + std::to_string(l) + ".";
            auto & lw = impl_->dd_layers[static_cast<size_t>(l)];
            lw.ln1_w     = req(p + "ln1.w");
            lw.ln2_w     = req(p + "ln2.w");
            lw.qkv_w     = opt(p + "qkv.w");
            if (!lw.qkv_w) { lw.q_w = req(p + "q.w"); lw.k_w = req(p + "k.w"); lw.v_w = req(p + "v.w"); }
            lw.o_w       = req(p + "o.w");
            lw.gate_up_w = opt(p + "gate_up.w");
            if (!lw.gate_up_w) { lw.gate_w = req(p + "gate.w"); lw.up_w = req(p + "up.w"); }
            lw.down_w    = req(p + "down.w");
        }
        impl_->dd_norm_w = req("dd.norm.w");
        impl_->dd_lm_heads.resize(static_cast<size_t>(c.num_codebooks - 1));
        for (int i = 0; i < c.num_codebooks - 1; ++i) {
            impl_->dd_lm_heads[static_cast<size_t>(i)] = req("dd.lm_head." + std::to_string(i) + ".w");
        }

        // 7. Static GPU constants for Depth Decoder (Llama3 freq_factors, dd_in_proj_gpu, const pos/mask, pre-projected dd_emb_gpu[0..14], 3D batched dd KV)
        impl_->dd_const_ctx = ggml_init({ggml_tensor_overhead() * (160u + static_cast<size_t>(c.dd_n_layers) * 4u), nullptr, true});
        impl_->dd_freq_factors     = ggml_new_tensor_1d(impl_->dd_const_ctx, GGML_TYPE_F32, c.dd_head_dim / 2);
        impl_->dd_in_proj_gpu      = ggml_new_tensor_2d(impl_->dd_const_ctx, GGML_TYPE_F16, c.bb_hidden_size, c.dd_hidden_size);
        impl_->dd_mask0            = ggml_new_tensor_2d(impl_->dd_const_ctx, GGML_TYPE_F16, 2, 2);
        impl_->dd_pos0_single2     = ggml_new_tensor_1d(impl_->dd_const_ctx, GGML_TYPE_I32, 2);
        impl_->dd_pos0_single2_i64 = ggml_new_tensor_1d(impl_->dd_const_ctx, GGML_TYPE_I64, 2);
        for (int i = 0; i < 15; ++i) {
            impl_->dd_pos1_single1[static_cast<size_t>(i)]     = ggml_new_tensor_1d(impl_->dd_const_ctx, GGML_TYPE_I32, 1);
            impl_->dd_pos1_single1_i64[static_cast<size_t>(i)] = ggml_new_tensor_1d(impl_->dd_const_ctx, GGML_TYPE_I64, 1);
        }
        for (int b = 1; b <= 3; ++b) {
            impl_->dd_pos0_b[static_cast<size_t>(b - 1)] = ggml_new_tensor_1d(impl_->dd_const_ctx, GGML_TYPE_I32, 2 * b);
            for (int i = 0; i < 15; ++i) {
                impl_->dd_pos1_b[static_cast<size_t>(b - 1)][static_cast<size_t>(i)] =
                    ggml_new_tensor_1d(impl_->dd_const_ctx, GGML_TYPE_I32, b);
            }
        }
        impl_->dd_emb_gpu.resize(15);
        for (int q = 0; q < 15; ++q) {
            impl_->dd_emb_gpu[static_cast<size_t>(q)] = ggml_new_tensor_2d(
                impl_->dd_const_ctx, GGML_TYPE_F16, c.dd_hidden_size, c.codebook_size);
        }
        impl_->dd_k_batched.resize(static_cast<size_t>(c.dd_n_layers));
        impl_->dd_v_batched.resize(static_cast<size_t>(c.dd_n_layers));
        impl_->dd_k_batched_b2.resize(static_cast<size_t>(c.dd_n_layers));
        impl_->dd_v_batched_b2.resize(static_cast<size_t>(c.dd_n_layers));
        for (int l = 0; l < c.dd_n_layers; ++l) {
            impl_->dd_k_batched[static_cast<size_t>(l)] = ggml_new_tensor_3d(
                impl_->dd_const_ctx, GGML_TYPE_F16, c.dd_n_kv_heads * c.dd_head_dim, Impl::kMaxDepthSeq, 3);
            impl_->dd_v_batched[static_cast<size_t>(l)] = ggml_new_tensor_3d(
                impl_->dd_const_ctx, GGML_TYPE_F16, c.dd_n_kv_heads * c.dd_head_dim, Impl::kMaxDepthSeq, 3);
            impl_->dd_k_batched_b2[static_cast<size_t>(l)] = ggml_new_tensor_3d(
                impl_->dd_const_ctx, GGML_TYPE_F16, c.dd_n_kv_heads * c.dd_head_dim, Impl::kMaxDepthSeq, 2);
            impl_->dd_v_batched_b2[static_cast<size_t>(l)] = ggml_new_tensor_3d(
                impl_->dd_const_ctx, GGML_TYPE_F16, c.dd_n_kv_heads * c.dd_head_dim, Impl::kMaxDepthSeq, 2);
        }
        impl_->dd_const_buf = ggml_backend_alloc_ctx_tensors(impl_->dd_const_ctx, impl_->backend);
        if (!impl_->dd_const_buf) throw std::runtime_error("dd_const_buf allocation failed");
        impl_->wbytes += ggml_backend_buffer_get_size(impl_->dd_const_buf);

        // Upload dd_in_proj_gpu [2048, 1024] F16 (matches GGUF F16 weight exactly, 4 MiB)
        {
            std::vector<ggml_fp16_t> inproj_f16(impl_->dd_in_proj_host.size());
            for (size_t i = 0; i < impl_->dd_in_proj_host.size(); ++i) {
                inproj_f16[i] = ggml_fp32_to_fp16(impl_->dd_in_proj_host[i]);
            }
            ggml_backend_tensor_set(impl_->dd_in_proj_gpu, inproj_f16.data(), 0, inproj_f16.size() * sizeof(ggml_fp16_t));
        }

        // Upload Llama-3 RoPE freq_factors
        const auto ff = compute_llama3_freq_factors(
            c.dd_head_dim, c.dd_rope_theta, c.dd_rope_factor,
            c.dd_rope_low_freq, c.dd_rope_high_freq, c.dd_rope_orig_max_pos);
        ggml_backend_tensor_set(impl_->dd_freq_factors, ff.data(), 0, ff.size() * sizeof(float));

        // Upload 2x2 causal mask & constant position vectors
        const ggml_fp16_t f16_z = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t f16_n = ggml_fp32_to_fp16(-INFINITY);
        const ggml_fp16_t m0[4] = {f16_z, f16_n, f16_z, f16_z};
        ggml_backend_tensor_set(impl_->dd_mask0, m0, 0, sizeof(m0));

        const int32_t p0_2[2] = {0, 1};
        const int64_t p0_2_64[2] = {0, 1};
        ggml_backend_tensor_set(impl_->dd_pos0_single2, p0_2, 0, sizeof(p0_2));
        ggml_backend_tensor_set(impl_->dd_pos0_single2_i64, p0_2_64, 0, sizeof(p0_2_64));
        for (int i = 0; i < 15; ++i) {
            const int32_t pi = i + 1;
            const int64_t pi64 = static_cast<int64_t>(i + 1);
            ggml_backend_tensor_set(impl_->dd_pos1_single1[static_cast<size_t>(i)], &pi, 0, sizeof(pi));
            ggml_backend_tensor_set(impl_->dd_pos1_single1_i64[static_cast<size_t>(i)], &pi64, 0, sizeof(pi64));
        }
        for (int b = 1; b <= 3; ++b) {
            std::vector<int32_t> p0(static_cast<size_t>(2 * b));
            for (int k = 0; k < b; ++k) { p0[static_cast<size_t>(2 * k)] = 0; p0[static_cast<size_t>(2 * k + 1)] = 1; }
            ggml_backend_tensor_set(impl_->dd_pos0_b[static_cast<size_t>(b - 1)], p0.data(), 0, p0.size() * sizeof(int32_t));
            for (int i = 0; i < 15; ++i) {
                std::vector<int32_t> pi(static_cast<size_t>(b), i + 1);
                ggml_backend_tensor_set(impl_->dd_pos1_b[static_cast<size_t>(b - 1)][static_cast<size_t>(i)],
                                        pi.data(), 0, pi.size() * sizeof(int32_t));
            }
        }

        // Pre-project dd.emb.w slices q=0..14 through dd.in_proj.w on backend GPU (fast: 15 small GEMMs, ~8 ms!)
        {
            const int H = c.bb_hidden_size;
            const int D = c.dd_hidden_size;
            const int V = c.codebook_size;
            ggml_context * pctx = ggml_init({ggml_tensor_overhead() * 16u + ggml_graph_overhead(), nullptr, true});
            ggml_cgraph * pgf   = ggml_new_graph(pctx);
            ggml_tensor * t_w   = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, H, D);
            ggml_tensor * t_e   = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, H, V);
            ggml_set_input(t_w);
            ggml_set_input(t_e);
            ggml_tensor * t_out = ggml_mul_mat(pctx, t_w, t_e); // [D, V] F32
            ggml_set_output(t_out);
            ggml_build_forward_expand(pgf, t_out);

            ggml_gallocr_t pallocr = impl_->shared_allocr ? impl_->shared_allocr : impl_->own_allocr;
            if (!pallocr || !ggml_gallocr_alloc_graph(pallocr, pgf)) {
                ggml_free(pctx);
                throw std::runtime_error("failed to allocate dd_emb pre-projection graph");
            }
            ggml_backend_tensor_set(t_w, impl_->dd_in_proj_host.data(), 0, impl_->dd_in_proj_host.size() * sizeof(float));

            std::vector<float> slice_f32(static_cast<size_t>(V) * static_cast<size_t>(H));
            std::vector<float> proj_f32(static_cast<size_t>(V) * static_cast<size_t>(D));
            std::vector<ggml_fp16_t> proj_f16(static_cast<size_t>(V) * static_cast<size_t>(D));
            for (int q = 0; q < 15; ++q) {
                for (int v = 0; v < V; ++v) {
                    impl_->dd_emb_host.dequant_row(q * c.audio_vocab_size + v,
                                                   slice_f32.data() + static_cast<size_t>(v) * static_cast<size_t>(H),
                                                   1.0f, false);
                }
                ggml_backend_tensor_set(t_e, slice_f32.data(), 0, slice_f32.size() * sizeof(float));
                if (ggml_backend_graph_compute(impl_->backend, pgf) != GGML_STATUS_SUCCESS) {
                    ggml_free(pctx);
                    throw std::runtime_error("dd_emb pre-projection compute failed");
                }
                ggml_backend_tensor_get(t_out, proj_f32.data(), 0, proj_f32.size() * sizeof(float));
                if (q == 0) {
                    impl_->dd_cb0_proj_host = proj_f32;
                }
                for (size_t k = 0; k < proj_f32.size(); ++k) proj_f16[k] = ggml_fp32_to_fp16(proj_f32[k]);
                ggml_backend_tensor_set(impl_->dd_emb_gpu[static_cast<size_t>(q)],
                                        proj_f16.data(), 0, proj_f16.size() * sizeof(ggml_fp16_t));
            }
            ggml_free(pctx);
        }

        // Pre-allocate branch 0 KV cache now; branches 1 & 2 allocate lazily on first CFG call.
        if (!impl_->ensure_kv_branch(0)) throw std::runtime_error("branch 0 KV cache allocation failed");
    } catch (const std::exception & e) {
        if (err) *err = std::string("BreezeTtsModel: ") + e.what();
        gguf_free(gctx); ggml_free(meta_ctx); impl_->reset();
        return false;
    }

    gguf_free(gctx);
    ggml_free(meta_ctx);

    impl_->active_decoder = shared_decoder;

    if (!encoder_gguf.empty()) {
        BreezeTtsLoadOptions enc_opts = opts;
        enc_opts.shared_backend = impl_->backend;
        enc_opts.shared_allocr  = impl_->shared_allocr;
        if (!impl_->encoder.load(encoder_gguf, enc_opts, err)) {
            impl_->reset();
            return false;
        }
    }
    return true;
}

void BreezeTtsModel::unload() { std::lock_guard<std::mutex> lk(impl_->mu); impl_->reset(); }
bool BreezeTtsModel::is_loaded() const noexcept { return impl_->wbuf != nullptr; }
bool BreezeTtsModel::has_encoder() const noexcept { return impl_->encoder.is_loaded(); }
const BreezeTtsConfig & BreezeTtsModel::config() const noexcept { return impl_->cfg; }
const std::string & BreezeTtsModel::backend_name() const noexcept { return impl_->bname; }
const std::string & BreezeTtsModel::decoder_backend_name() const noexcept {
    static const std::string kNone = "none";
    return (impl_ && impl_->active_decoder && impl_->active_decoder->is_loaded())
        ? impl_->active_decoder->backend_name()
        : kNone;
}
void * BreezeTtsModel::raw_backend() const noexcept { return impl_->backend; }

void BreezeTtsModel::set_shared_allocr(void * shared) noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->shared_allocr = static_cast<ggml_gallocr_t>(shared);
    if (impl_->owned_decoder.is_loaded() && impl_->owned_decoder.raw_backend() == impl_->backend) {
        impl_->owned_decoder.set_shared_allocr(shared);
    }
    if (impl_->encoder.is_loaded()) impl_->encoder.set_shared_allocr(shared);
}

size_t BreezeTtsModel::weight_bytes() const noexcept {
    size_t total = impl_->wbytes;
    if (impl_->owned_decoder.is_loaded()) total += impl_->owned_decoder.weight_bytes();
    if (impl_->encoder.is_loaded()) total += impl_->encoder.weight_bytes();
    return total;
}

std::vector<int32_t> BreezeTtsModel::tokenize(const std::string & text, bool add_bos) const {
    return impl_->tok.encode(text, add_bos);
}

std::vector<int32_t> BreezeTtsModel::encode_reference_wav(const std::string & wav_path,
                                                          int & out_frames,
                                                          double * encode_ms_out,
                                                          std::string * err) const {
    if (!impl_->encoder.is_loaded()) {
        if (err) *err = "BreezeTtsModel: Mimi encoder not loaded (pass --breeze-enc)";
        out_frames = 0;
        return {};
    }
    return impl_->encoder.encode_wav_file(wav_path, out_frames, encode_ms_out, err);
}

bool BreezeTtsModel::save_codes_cache(const std::string &          cache_path,
                                      const std::vector<int32_t> & codes,
                                      int                          n_frames,
                                      uint64_t                     src_file_size,
                                      int64_t                      src_mtime_ns,
                                      const std::string &          ref_text) {
    if (cache_path.empty() || n_frames <= 0 || codes.size() != static_cast<size_t>(n_frames) * 16u) return false;
    const std::string tmp = cache_path + ".tmp";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    const char magic[4] = {'B', 'R', 'Z', 'C'};
    const uint32_t version = 1u;
    const int32_t nf = n_frames;
    const int32_t ncb = 16;
    const uint32_t tlen = static_cast<uint32_t>(ref_text.size());
    ofs.write(magic, 4);
    ofs.write(reinterpret_cast<const char *>(&version), sizeof(version));
    ofs.write(reinterpret_cast<const char *>(&src_file_size), sizeof(src_file_size));
    ofs.write(reinterpret_cast<const char *>(&src_mtime_ns), sizeof(src_mtime_ns));
    ofs.write(reinterpret_cast<const char *>(&nf), sizeof(nf));
    ofs.write(reinterpret_cast<const char *>(&ncb), sizeof(ncb));
    ofs.write(reinterpret_cast<const char *>(&tlen), sizeof(tlen));
    if (tlen > 0) ofs.write(ref_text.data(), static_cast<std::streamsize>(tlen));
    ofs.write(reinterpret_cast<const char *>(codes.data()), static_cast<std::streamsize>(codes.size() * sizeof(int32_t)));
    ofs.close();
    if (!ofs) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, cache_path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

bool BreezeTtsModel::load_codes_cache(const std::string &    cache_path,
                                      std::vector<int32_t> & out_codes,
                                      int &                  out_frames,
                                      uint64_t               expected_file_size,
                                      int64_t                expected_mtime_ns,
                                      std::string *          out_ref_text) {
    out_codes.clear();
    out_frames = 0;
    if (cache_path.empty()) return false;
    std::ifstream ifs(cache_path, std::ios::binary);
    if (!ifs) return false;
    char magic[4] = {};
    uint32_t version = 0, tlen = 0;
    uint64_t fsz = 0;
    int64_t mt = 0;
    int32_t nf = 0, ncb = 0;
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char *>(&version), sizeof(version));
    ifs.read(reinterpret_cast<char *>(&fsz), sizeof(fsz));
    ifs.read(reinterpret_cast<char *>(&mt), sizeof(mt));
    ifs.read(reinterpret_cast<char *>(&nf), sizeof(nf));
    ifs.read(reinterpret_cast<char *>(&ncb), sizeof(ncb));
    ifs.read(reinterpret_cast<char *>(&tlen), sizeof(tlen));
    if (!ifs || std::memcmp(magic, "BRZC", 4) != 0 || version != 1u || ncb != 16 || nf <= 0 || nf > 8192 || tlen > 65536u) {
        return false;
    }
    if (expected_file_size != 0 && (fsz != expected_file_size || mt != expected_mtime_ns)) {
        return false;
    }
    std::string rtxt;
    if (tlen > 0) {
        rtxt.resize(tlen);
        ifs.read(rtxt.data(), static_cast<std::streamsize>(tlen));
        if (!ifs) return false;
    }
    out_codes.resize(static_cast<size_t>(nf) * 16u);
    ifs.read(reinterpret_cast<char *>(out_codes.data()), static_cast<std::streamsize>(out_codes.size() * sizeof(int32_t)));
    if (!ifs) {
        out_codes.clear();
        return false;
    }
    out_frames = nf;
    if (out_ref_text) *out_ref_text = std::move(rtxt);
    return true;
}

BreezeTtsResult BreezeTtsModel::synthesize(const std::string & text, const BreezeTtsSynthOptions & opts) {
    return synthesize_stream(text, opts, StreamCallback{}, 0, 0, 25);
}

BreezeTtsResult BreezeTtsModel::synthesize_stream(const std::string &          text,
                                                  const BreezeTtsSynthOptions & opts,
                                                  const StreamCallback &       on_chunk,
                                                  int                          first_chunk_frames,
                                                  int                          chunk_frames,
                                                  int                          left_halo_frames) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    BreezeTtsResult res;
    if (!impl_->wbuf || !impl_->active_decoder || !impl_->active_decoder->is_loaded() || text.empty()) {
        return res;
    }

    const auto t_total0 = std::chrono::steady_clock::now();
    const auto & c = impl_->cfg;
    const std::string mode = select_mode(opts);
    res.mode = mode;

    // Speaker prefix formatting (matching templates.py _speaker_prefix)
    std::string spk_pfx;
    if (!opts.speaker.empty()) {
        if (opts.speaker.front() == '[' && opts.speaker.back() == ']') spk_pfx = opts.speaker;
        else spk_pfx = "[" + opts.speaker + "]";
    }

    // 1. Optional reference audio encoding (for ref_clone_tata / ref_edit_tata)
    std::vector<int32_t> ref_codes;
    int ref_frames = 0;
    if (mode == "ref_clone_tata" || mode == "ref_edit_tata") {
        if (!opts.ref_codes.empty() && (opts.ref_codes.size() % static_cast<size_t>(c.num_codebooks)) == 0) {
            ref_codes  = opts.ref_codes;
            ref_frames = static_cast<int>(ref_codes.size()) / c.num_codebooks;
        } else if (!opts.ref_wav_path.empty()) {
            std::error_code ec;
            const uint64_t fsz = std::filesystem::file_size(opts.ref_wav_path, ec);
            const auto ftime   = std::filesystem::last_write_time(opts.ref_wav_path, ec);
            const int64_t mt   = ec ? 0 : static_cast<int64_t>(ftime.time_since_epoch().count());
            const std::string sidecar = opts.ref_wav_path + ".breeze.codes";
            auto it = impl_->ref_cache.find(opts.ref_wav_path);
            if (!ec && it != impl_->ref_cache.end() && it->second.file_size == fsz && it->second.mtime_ns == mt) {
                ref_codes  = it->second.codes;
                ref_frames = it->second.frames;
                res.ref_enc_ms = 0.0;
            } else if (!ec && load_codes_cache(sidecar, ref_codes, ref_frames, fsz, mt)) {
                impl_->ref_cache[opts.ref_wav_path] = {fsz, mt, ref_frames, ref_codes};
                res.ref_enc_ms = 0.0;
            } else if (impl_->encoder.is_loaded()) {
                ref_codes = impl_->encoder.encode_wav_file(opts.ref_wav_path, ref_frames, &res.ref_enc_ms, nullptr);
                if (!ec && ref_frames > 0) {
                    impl_->ref_cache[opts.ref_wav_path] = {fsz, mt, ref_frames, ref_codes};
                    (void) save_codes_cache(sidecar, ref_codes, ref_frames, fsz, mt, opts.ref_text);
                }
            }
        }
        if (ref_frames <= 0) {
            // Cannot run clone/edit without ref codes -> graceful fallback
            return res;
        }
    }

    // Determine CFG branch configuration (exact match to templates.py + generation_breeze.py)
    const bool use_dual_cfg = (mode == "ref_edit_tata") &&
                              (opts.guidance_scale_ref > 0.0f && opts.guidance_scale_ins > 0.0f);
    const bool use_single_cfg = !use_dual_cfg &&
                                (mode == "tts_instruction" || mode == "ref_edit_tata") &&
                                (opts.guidance_scale > 1.0f);
    const int B = use_dual_cfg ? 3 : (use_single_cfg ? 2 : 1);
    res.cfg_branches = B;

    // 2. Encode all uncached unique text segments in ONE batched T5Gemma2 pass (persistent bounded cache -> ref_text hits 0.0 ms!)
    const auto t_te0 = std::chrono::steady_clock::now();
    const auto pre_lex = PronunciationLexicon::preprocess_inline(text, /*for_phoneme_engine=*/false);
    const std::string spoken_text = PronunciationLexicon::global().apply_text_respellings(pre_lex.text, /*allow_native_script=*/false);
    const std::string plain_seg = spk_pfx + spoken_text;
    const std::string ins_seg   = spk_pfx + "<ins_bos>" + opts.instruct + "<ins_eos>" + spoken_text;
    const std::string ref_t_seg = spk_pfx + opts.ref_text;

    std::vector<std::string> need_segs;
    auto queue_seg = [&](const std::string & s) {
        if (impl_->te_seg_cache.find(s) != impl_->te_seg_cache.end()) return;
        for (const auto & ex : need_segs) {
            if (ex == s) return;
        }
        need_segs.push_back(s);
    };
    if (use_dual_cfg) {
        queue_seg(plain_seg);
        queue_seg(ref_t_seg);
        queue_seg(ins_seg);
    } else if (use_single_cfg) {
        if (mode == "tts_instruction") {
            queue_seg(ins_seg);
            queue_seg(plain_seg);
        } else {
            queue_seg(ref_t_seg);
            queue_seg(ins_seg);
            queue_seg(plain_seg);
        }
    } else {
        if (mode == "tts_plain") queue_seg(plain_seg);
        else if (mode == "tts_instruction") queue_seg(ins_seg);
        else if (mode == "ref_clone_tata") { queue_seg(ref_t_seg); queue_seg(plain_seg); }
        else { queue_seg(ref_t_seg); queue_seg(ins_seg); }
    }
    if (!need_segs.empty()) {
        if (impl_->te_seg_cache.size() + need_segs.size() > 64u) {
            impl_->te_seg_cache.clear();
        }
        std::vector<std::vector<int32_t>> seg_ids;
        seg_ids.reserve(need_segs.size());
        for (const auto & s : need_segs) {
            seg_ids.push_back(impl_->tok.encode(s, true)); // <bos> per text segment!
        }
        std::vector<std::vector<float>> seg_embs;
        if (impl_->run_text_encoder_segments_batch(seg_ids, seg_embs)) {
            for (size_t i = 0; i < need_segs.size() && i < seg_embs.size(); ++i) {
                impl_->te_seg_cache.emplace(need_segs[i], std::move(seg_embs[i]));
            }
        }
    }
    auto get_text_seg_embeds = [&](const std::string & seg_text) -> const std::vector<float> & {
        auto it = impl_->te_seg_cache.find(seg_text);
        if (it != impl_->te_seg_cache.end()) return it->second;
        std::vector<int32_t> ids = impl_->tok.encode(seg_text, true);
        std::vector<float> embs;
        impl_->run_text_encoder_segment(ids, embs);
        return impl_->te_seg_cache.emplace(seg_text, std::move(embs)).first->second;
    };

    // Pre-build reference audio embeddings + <|audio_eos|> embedding once if needed
    std::vector<float> ref_audio_embs;
    if (ref_frames > 0) {
        ref_audio_embs.resize(static_cast<size_t>(ref_frames + 1) * static_cast<size_t>(c.bb_hidden_size));
        for (int t = 0; t < ref_frames; ++t) {
            impl_->embed_audio_frame(ref_codes.data() + static_cast<size_t>(t) * static_cast<size_t>(c.num_codebooks),
                                     ref_audio_embs.data() + static_cast<size_t>(t) * static_cast<size_t>(c.bb_hidden_size));
        }
        std::array<int32_t, 16> eos_fr{};
        eos_fr.fill(c.codebook_eos_id);
        impl_->embed_audio_frame(eos_fr.data(),
                                 ref_audio_embs.data() + static_cast<size_t>(ref_frames) * static_cast<size_t>(c.bb_hidden_size));
    }

    auto append_vec = [](std::vector<float> & dst, const std::vector<float> & src) {
        dst.insert(dst.end(), src.begin(), src.end());
    };

    // Assemble prompt embeddings per branch + record reusable reference prefix (ref_text + ref_audio)
    std::array<std::vector<float>, 3> branch_prompts;
    std::array<std::string, 3>        branch_ref_keys{};
    std::array<int, 3>                branch_ref_lens{0, 0, 0};
    const std::string cur_ref_sig = (ref_frames > 0)
        ? (opts.ref_wav_path + "|" + ref_t_seg + "|" + std::to_string(ref_frames))
        : std::string{};
    const int ref_prefix_toks = (ref_frames > 0)
        ? (static_cast<int>(get_text_seg_embeds(ref_t_seg).size()) / c.bb_hidden_size + ref_frames + 1)
        : 0;
    if (use_dual_cfg) {
        // Branch 0 = uncond (plain), Branch 1 = ref (ref_text + ref_audio + plain), Branch 2 = ins (ins_seg)
        append_vec(branch_prompts[0], get_text_seg_embeds(plain_seg));
        append_vec(branch_prompts[1], get_text_seg_embeds(ref_t_seg));
        append_vec(branch_prompts[1], ref_audio_embs);
        append_vec(branch_prompts[1], get_text_seg_embeds(plain_seg));
        append_vec(branch_prompts[2], get_text_seg_embeds(ins_seg));
        if (!cur_ref_sig.empty()) {
            branch_ref_keys[1] = cur_ref_sig;
            branch_ref_lens[1] = ref_prefix_toks;
        }
    } else if (use_single_cfg) {
        // Branch 0 = cond, Branch 1 = uncond
        if (mode == "tts_instruction") {
            append_vec(branch_prompts[0], get_text_seg_embeds(ins_seg));
            append_vec(branch_prompts[1], get_text_seg_embeds(plain_seg));
        } else { // ref_edit_tata single CFG: cond = ref+ins, uncond = ref+plain
            append_vec(branch_prompts[0], get_text_seg_embeds(ref_t_seg));
            append_vec(branch_prompts[0], ref_audio_embs);
            append_vec(branch_prompts[0], get_text_seg_embeds(ins_seg));
            append_vec(branch_prompts[1], get_text_seg_embeds(ref_t_seg));
            append_vec(branch_prompts[1], ref_audio_embs);
            append_vec(branch_prompts[1], get_text_seg_embeds(plain_seg));
            if (!cur_ref_sig.empty()) {
                branch_ref_keys[0] = cur_ref_sig; branch_ref_lens[0] = ref_prefix_toks;
                branch_ref_keys[1] = cur_ref_sig; branch_ref_lens[1] = ref_prefix_toks;
            }
        }
    } else {
        if (mode == "tts_plain") {
            append_vec(branch_prompts[0], get_text_seg_embeds(plain_seg));
        } else if (mode == "tts_instruction") {
            append_vec(branch_prompts[0], get_text_seg_embeds(ins_seg));
        } else if (mode == "ref_clone_tata") {
            append_vec(branch_prompts[0], get_text_seg_embeds(ref_t_seg));
            append_vec(branch_prompts[0], ref_audio_embs);
            append_vec(branch_prompts[0], get_text_seg_embeds(plain_seg));
            if (!cur_ref_sig.empty()) {
                branch_ref_keys[0] = cur_ref_sig; branch_ref_lens[0] = ref_prefix_toks;
            }
        } else {
            append_vec(branch_prompts[0], get_text_seg_embeds(ref_t_seg));
            append_vec(branch_prompts[0], ref_audio_embs);
            append_vec(branch_prompts[0], get_text_seg_embeds(ins_seg));
            if (!cur_ref_sig.empty()) {
                branch_ref_keys[0] = cur_ref_sig; branch_ref_lens[0] = ref_prefix_toks;
            }
        }
    }
    res.text_enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_te0).count();
    if (impl_->use_te_cpu && impl_->use_te_evict && impl_->te_mmap_end > impl_->te_mmap_begin) {
        impl_->mapped.evict(impl_->te_mmap_begin, impl_->te_mmap_end - impl_->te_mmap_begin);
    }

    // CFG linear combination weights for logits[0..B-1]
    float cfg_w[3] = {1.0f, 0.0f, 0.0f};
    if (use_single_cfg) {
        cfg_w[0] = opts.guidance_scale;
        cfg_w[1] = 1.0f - opts.guidance_scale;
    } else if (use_dual_cfg) {
        cfg_w[0] = 1.0f - opts.guidance_scale_ref - opts.guidance_scale_ins;
        cfg_w[1] = opts.guidance_scale_ref;
        cfg_w[2] = opts.guidance_scale_ins;
    }

    // 3. Prefill each active branch into its own KV cache (dynamically sized, reusing cached ref prefix KV!)
    int max_prompt_tok = 0;
    for (int b = 0; b < B; ++b) {
        max_prompt_tok = std::max(max_prompt_tok, static_cast<int>(branch_prompts[static_cast<size_t>(b)].size()) / c.bb_hidden_size);
    }
    const int est_audio_tok = std::min(opts.max_new_tokens, std::max(256, static_cast<int>(spoken_text.size()) * 2 + 96));
    const int need_seq = std::min(Impl::kMaxBackboneSeq, max_prompt_tok + est_audio_tok);
    if (!impl_->ensure_bb_kv(B, need_seq, /*exact_b=*/true)) return res;
    const auto t_pf0 = std::chrono::steady_clock::now();
    std::array<std::vector<float>, 3> cur_hiddens;
    std::array<std::vector<float>, 3> cur_logits;
    std::array<int, 3> cur_pos = {0, 0, 0};
    for (int b = 0; b < B; ++b) {
        const size_t bi = static_cast<size_t>(b);
        const int n_tok = static_cast<int>(branch_prompts[bi].size()) / c.bb_hidden_size;
        if (n_tok <= 0) return res;
        const bool hit_ref_kv = impl_->use_bb_ref_cache &&
                                !branch_ref_keys[bi].empty() &&
                                impl_->bb_prefix_key[bi] == branch_ref_keys[bi] &&
                                impl_->bb_prefix_len[bi] == branch_ref_lens[bi] &&
                                branch_ref_lens[bi] > 0 &&
                                branch_ref_lens[bi] < n_tok;
        if (hit_ref_kv) {
            const int off = branch_ref_lens[bi];
            if (!impl_->run_backbone_prefill(b,
                                             branch_prompts[bi].data() + static_cast<size_t>(off) * static_cast<size_t>(c.bb_hidden_size),
                                             n_tok - off,
                                             cur_hiddens[bi], cur_logits[bi], off)) {
                return res;
            }
        } else {
            if (!impl_->run_backbone_prefill(b, branch_prompts[bi].data(), n_tok,
                                             cur_hiddens[bi], cur_logits[bi], 0)) {
                return res;
            }
            impl_->bb_prefix_key[bi] = branch_ref_keys[bi];
            impl_->bb_prefix_len[bi] = branch_ref_lens[bi];
        }
        cur_pos[bi] = n_tok;
    }
    res.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();

    // 4. Autoregressive frame generation loop (12.5 Hz)
    std::mt19937 rng(opts.seed);
    const int max_steps = std::max(1, std::min(opts.max_new_tokens, impl_->bb_kv.seq_cap -
                                               std::max({cur_pos[0], cur_pos[1], cur_pos[2]}) - 1));
    const int V_bb = c.backbone_eos_id + 1; // 2052
    std::vector<int32_t> generated_codes;
    generated_codes.reserve(static_cast<size_t>(max_steps) * static_cast<size_t>(c.num_codebooks));
    std::vector<bool> seen_cb0(static_cast<size_t>(V_bb), false);
    std::vector<float> comb_logits(static_cast<size_t>(V_bb));
    std::vector<float> next_frame_emb(static_cast<size_t>(c.bb_hidden_size));
    const bool streaming_mode = static_cast<bool>(on_chunk) && first_chunk_frames != 0;
    // Underrun-proof streaming runway: ensure chunk_frames * RTF < first_chunk_frames so live
    // speakers (including Bluetooth A2DP) never starve after chunk 1!
    // Auto (first_chunk_frames < 0): 16 frames (1.28 s) for B=1 clone, 22 frames (1.76 s -> 1.56 s after 200 ms tail hold)
    // for B>=2 Dual-CFG, with 16-frame (1.28 s) follow-on chunks (~1.12 s gen << 1.56 s runway -> +410..+450 ms lead, RTF ~0.94)!
    int eff_first_chunk  = (first_chunk_frames < 0) ? ((B >= 2) ? 22 : 16) : first_chunk_frames;
    int eff_chunk_frames = (chunk_frames > 0) ? chunk_frames : 16;
    int eff_left_halo    = left_halo_frames;
    const bool use_stateful_dec = streaming_mode && impl_->active_decoder &&
                                  impl_->active_decoder->stateful_streaming_enabled();
    if (use_stateful_dec) {
        if (!impl_->dec_stream || !impl_->dec_stream->is_valid()) {
            impl_->dec_stream = impl_->active_decoder->create_stream();
        }
        if (impl_->dec_stream) impl_->dec_stream->reset();
    }
    if (first_chunk_frames < 0) {
        if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_FIRST_CHUNK")) {
            const int v = std::atoi(ev);
            if (v > 0) eff_first_chunk = v;
        }
    }
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_CHUNK_FRAMES")) {
        const int v = std::atoi(ev);
        if (v > 0) eff_chunk_frames = v;
    }
    if (const char * ev = std::getenv("GGML_ARIFI_BREEZE_HALO_FRAMES")) {
        const int v = std::atoi(ev);
        if (v >= 0) eff_left_halo = v;
    }
    int  emitted_frames = 0;
    bool aborted        = false;

    for (int step = 0; step < max_steps; ++step) {
        // Combine CFG logits across active branches
        std::fill(comb_logits.begin(), comb_logits.end(), 0.0f);
        for (int b = 0; b < B; ++b) {
            const float wb = cfg_w[b];
            const auto & lb = cur_logits[static_cast<size_t>(b)];
            for (int v = 0; v < V_bb; ++v) comb_logits[static_cast<size_t>(v)] += wb * lb[static_cast<size_t>(v)];
        }

        // Apply repetition penalty ONLY to generated CB0 tokens (GeneratedTokenRepetitionPenaltyLogitsProcessor)
        if (opts.repetition_penalty != 1.0f && step > 0) {
            for (int v = 0; v < V_bb; ++v) {
                if (seen_cb0[static_cast<size_t>(v)]) {
                    float & s = comb_logits[static_cast<size_t>(v)];
                    s = (s < 0.0f) ? (s * opts.repetition_penalty) : (s / opts.repetition_penalty);
                }
            }
        }

        // Mask reserved codec indices [2048..2050] -> -inf; suppress EOS before min_new_tokens
        for (int v = c.codebook_size; v < c.backbone_eos_id; ++v) {
            comb_logits[static_cast<size_t>(v)] = -std::numeric_limits<float>::infinity();
        }
        if (step < opts.min_new_tokens) {
            comb_logits[static_cast<size_t>(c.backbone_eos_id)] = -std::numeric_limits<float>::infinity();
        }

        const int32_t cb0 = sample_logits_cpu(comb_logits, opts.temperature, opts.top_k, opts.top_p, rng);
        if (cb0 == c.backbone_eos_id) {
            break;
        }
        if (cb0 >= 0 && cb0 < V_bb) seen_cb0[static_cast<size_t>(cb0)] = true;

        std::array<int32_t, 16> frame{};
        frame[0] = cb0;

        // Depth decoder predicts CB1..CB15 in 1 single Vulkan submit!
        const auto t_dd0 = std::chrono::steady_clock::now();
        if (!impl_->run_depth_decoder_frame(B, cur_hiddens, cfg_w, frame.data(),
                                            opts.depth_temperature, opts.depth_top_k, opts.depth_top_p, rng)) {
            break;
        }
        res.depth_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dd0).count();

        generated_codes.insert(generated_codes.end(), frame.begin(), frame.end());

        if (streaming_mode) {
            const int cur_total = static_cast<int>(generated_codes.size()) / c.num_codebooks;
            const int pending   = cur_total - emitted_frames;
            const int target    = (emitted_frames == 0) ? eff_first_chunk : eff_chunk_frames;
            if (pending >= target) {
                double dms = 0.0;
                std::vector<float> pcm_chunk = (use_stateful_dec && impl_->dec_stream && impl_->dec_stream->is_valid())
                    ? impl_->active_decoder->decode_stream(
                          *impl_->dec_stream,
                          generated_codes.data() + static_cast<size_t>(emitted_frames) * static_cast<size_t>(c.num_codebooks),
                          pending, &dms)
                    : impl_->active_decoder->decode_window(
                          generated_codes.data(), cur_total, emitted_frames, pending, eff_left_halo, &dms);
                res.decode_ms += dms;
                const bool is_first_emit = (emitted_frames == 0);
                emitted_frames = cur_total;
                if (!pcm_chunk.empty()) {
                    if (is_first_emit) {
                        // Smooth 6 ms raised-cosine fade-in prevents sample-0 click on streaming playback
                        const size_t fn = std::min<size_t>(144u, pcm_chunk.size());
                        for (size_t i = 0; i < fn; ++i) {
                            const float g = 0.5f - 0.5f * std::cos(3.14159265f * static_cast<float>(i) / static_cast<float>(fn));
                            pcm_chunk[i] *= g;
                        }
                    }
                    if (res.ttfa_ms <= 0.0) {
                        res.ttfa_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_total0).count();
                    }
                    res.audio.insert(res.audio.end(), pcm_chunk.begin(), pcm_chunk.end());
                    if (!on_chunk(pcm_chunk, false)) {
                        aborted = true;
                        break;
                    }
                }
            }
        }

        if (step + 1 < max_steps) {
            impl_->embed_audio_frame(frame.data(), next_frame_emb.data());
            const auto t_bb0 = std::chrono::steady_clock::now();
            if (!impl_->run_backbone_decode_batched(B, next_frame_emb.data(), cur_pos.data(),
                                                    cur_hiddens, cur_logits)) {
                break;
            }
            res.backbone_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_bb0).count();
            for (int b = 0; b < B; ++b) ++cur_pos[static_cast<size_t>(b)];
        }
    }

    res.n_frames = static_cast<int>(generated_codes.size()) / c.num_codebooks;
    if (streaming_mode) {
        if (!aborted) {
            const int rem = res.n_frames - emitted_frames;
            std::vector<float> tail;
            if (rem > 0) {
                double dms = 0.0;
                tail = (use_stateful_dec && impl_->dec_stream && impl_->dec_stream->is_valid())
                    ? impl_->active_decoder->decode_stream(
                          *impl_->dec_stream,
                          generated_codes.data() + static_cast<size_t>(emitted_frames) * static_cast<size_t>(c.num_codebooks),
                          rem, &dms)
                    : impl_->active_decoder->decode_window(
                          generated_codes.data(), res.n_frames, emitted_frames, rem, eff_left_halo, &dms);
                res.decode_ms += dms;
                if (!tail.empty()) {
                    if (res.ttfa_ms <= 0.0) {
                        res.ttfa_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_total0).count();
                    }
                    res.audio.insert(res.audio.end(), tail.begin(), tail.end());
                }
            }
            (void) on_chunk(tail, true);
        }
    } else if (res.n_frames > 0) {
        res.audio = impl_->active_decoder->decode(generated_codes.data(), res.n_frames, &res.decode_ms);
        if (opts.studio_fx && !res.audio.empty()) {
            dsp::StudioFxChain fx;
            fx.process_inplace(res.audio);
        }
        res.ttfa_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_total0).count();
    }
    res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
    return res;
}

} // namespace llama_voice
