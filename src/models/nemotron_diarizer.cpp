#include "llama_voice/nemotron_diarizer.hpp"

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
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace llama_voice {

namespace {

constexpr float   kPi       = 3.14159265358979323846f;
constexpr float   kNegInf   = -std::numeric_limits<float>::infinity();
constexpr float   kPosInf   =  std::numeric_limits<float>::infinity();
constexpr int64_t kMaxIndex = 99999;

uint32_t get_u32_kv(const gguf_context * ctx, const char * key, uint32_t def_val) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def_val;
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(ctx, id);
        case GGUF_TYPE_INT32:  return static_cast<uint32_t>(gguf_get_val_i32(ctx, id));
        case GGUF_TYPE_UINT64: return static_cast<uint32_t>(gguf_get_val_u64(ctx, id));
        case GGUF_TYPE_INT64:  return static_cast<uint32_t>(gguf_get_val_i64(ctx, id));
        default:               return def_val;
    }
}

float get_f32_kv(const gguf_context * ctx, const char * key, float def_val) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def_val;
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(ctx, id);
        case GGUF_TYPE_FLOAT64: return static_cast<float>(gguf_get_val_f64(ctx, id));
        default:                return def_val;
    }
}

bool get_bool_kv(const gguf_context * ctx, const char * key, bool def_val) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def_val;
    if (gguf_get_kv_type(ctx, id) == GGUF_TYPE_BOOL) return gguf_get_val_bool(ctx, id);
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

ggml_tensor * layer_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps = 1e-5f) {
    ggml_tensor * y = ggml_norm(ctx, x, eps);
    if (w) y = ggml_mul(ctx, y, w);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

ggml_tensor * linear_opt_bias(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

void make_fft_tables(int n, std::vector<std::pair<int, int>> & swaps,
                     std::vector<float> & tw_re, std::vector<float> & tw_im) {
    swaps.clear();
    tw_re.clear();
    tw_im.clear();
    if (n <= 1) return;
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) swaps.emplace_back(i, j);
    }
    tw_re.assign(static_cast<size_t>(n - 1), 0.0f);
    tw_im.assign(static_cast<size_t>(n - 1), 0.0f);
    for (int len = 2; len <= n; len <<= 1) {
        const float ang = -2.0f * kPi / static_cast<float>(len);
        const float wre = std::cos(ang);
        const float wim = std::sin(ang);
        float cur_re = 1.0f, cur_im = 0.0f;
        const int off = len / 2 - 1;
        for (int k = 0; k < len / 2; ++k) {
            tw_re[static_cast<size_t>(off + k)] = cur_re;
            tw_im[static_cast<size_t>(off + k)] = cur_im;
            const float nre = cur_re * wre - cur_im * wim;
            const float nim = cur_re * wim + cur_im * wre;
            cur_re = nre;
            cur_im = nim;
        }
    }
}

void fft_radix2_inplace(const std::vector<std::pair<int, int>> & swaps,
                        const std::vector<float> & tw_re_all,
                        const std::vector<float> & tw_im_all,
                        std::vector<float> & re,
                        std::vector<float> & im) {
    const int n = static_cast<int>(re.size());
    if (n <= 1) return;
    for (const auto & s : swaps) {
        std::swap(re[static_cast<size_t>(s.first)], re[static_cast<size_t>(s.second)]);
        std::swap(im[static_cast<size_t>(s.first)], im[static_cast<size_t>(s.second)]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len / 2;
        const float * tw_re = tw_re_all.data() + (half - 1);
        const float * tw_im = tw_im_all.data() + (half - 1);
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < half; ++k) {
                const float cr = tw_re[k];
                const float ci = tw_im[k];
                const float ur = re[static_cast<size_t>(i + k)];
                const float ui = im[static_cast<size_t>(i + k)];
                const float vr = re[static_cast<size_t>(i + k + half)] * cr -
                                 im[static_cast<size_t>(i + k + half)] * ci;
                const float vi = re[static_cast<size_t>(i + k + half)] * ci +
                                 im[static_cast<size_t>(i + k + half)] * cr;
                re[static_cast<size_t>(i + k)]        = ur + vr;
                im[static_cast<size_t>(i + k)]        = ui + vi;
                re[static_cast<size_t>(i + k + half)] = ur - vr;
                im[static_cast<size_t>(i + k + half)] = ui - vi;
            }
        }
    }
}

std::vector<int> topk_column(const std::vector<float> & scores, int n, int n_spk, int spk, int k) {
    std::vector<int> idx(static_cast<size_t>(n));
    std::iota(idx.begin(), idx.end(), 0);
    k = std::min(k, n);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        const float sa = scores[static_cast<size_t>(a) * static_cast<size_t>(n_spk) + static_cast<size_t>(spk)];
        const float sb = scores[static_cast<size_t>(b) * static_cast<size_t>(n_spk) + static_cast<size_t>(spk)];
        if (sa != sb) return sa > sb;
        return a < b;
    });
    idx.resize(static_cast<size_t>(k));
    return idx;
}

template <typename T>
bool compact_front(std::vector<T> & buf, size_t dead) {
    if (dead < buf.size() - dead) return false;
    buf.erase(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(dead));
    return true;
}

std::string default_speaker_label(int speaker_id) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "SPEAKER_%02d", speaker_id);
    return std::string(buf);
}

std::string format_srt_time(double sec) {
    if (sec < 0.0) sec = 0.0;
    const int64_t total_ms = static_cast<int64_t>(std::llround(sec * 1000.0));
    const int64_t ms = total_ms % 1000;
    const int64_t s  = (total_ms / 1000) % 60;
    const int64_t m  = (total_ms / 60000) % 60;
    const int64_t h  = total_ms / 3600000;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld,%03lld",
                  static_cast<long long>(h), static_cast<long long>(m),
                  static_cast<long long>(s), static_cast<long long>(ms));
    return std::string(buf);
}

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

void compute_summary_stats(NemotronDiarResult & r, float active_thresh = 0.5f) {
    r.detected_speakers       = 0;
    r.max_concurrent_speakers = 0;
    r.speech_duration_s       = 0.0;
    r.overlap_duration_s      = 0.0;
    r.overlap_ratio           = 0.0;

    if (r.n_frames <= 0 || r.num_speakers <= 0 || r.frame_probs.empty()) return;

    std::vector<uint8_t> seen(static_cast<size_t>(r.num_speakers), 0);
    for (const auto & seg : r.segments) {
        if (seg.speaker_id >= 0 && seg.speaker_id < r.num_speakers) {
            seen[static_cast<size_t>(seg.speaker_id)] = 1;
        }
    }
    int64_t speech_frames  = 0;
    int64_t overlap_frames = 0;
    for (int f = 0; f < r.n_frames; ++f) {
        int active = 0;
        const float * row = r.frame_probs.data() + static_cast<size_t>(f) * static_cast<size_t>(r.num_speakers);
        for (int s = 0; s < r.num_speakers; ++s) {
            if (row[s] >= active_thresh) ++active;
        }
        if (active > r.max_concurrent_speakers) r.max_concurrent_speakers = active;
        if (active >= 1) ++speech_frames;
        if (active >= 2) ++overlap_frames;
    }
    for (uint8_t v : seen) {
        if (v) ++r.detected_speakers;
    }
    r.speech_duration_s  = static_cast<double>(speech_frames) * r.sec_per_frame;
    r.overlap_duration_s = static_cast<double>(overlap_frames) * r.sec_per_frame;
    r.overlap_ratio      = speech_frames > 0
                               ? static_cast<double>(overlap_frames) / static_cast<double>(speech_frames)
                               : 0.0;
}

// Host-side Arrival-Order Speaker Cache (AOSC) + FIFO (NeMo Sortformer v3 inference semantics).
class AoscState {
public:
    AoscState(const NemotronDiarGeometry & geo,
              const NemotronDiarScoringConfig & sc,
              int n_spk,
              int emb_dim,
              const std::vector<float> & learned_silence)
        : geo_(geo), sc_(sc), n_spk_(n_spk), emb_dim_(emb_dim) {
        use_learned_silence_ = (static_cast<int>(learned_silence.size()) == emb_dim_);
        mean_sil_emb_ = use_learned_silence_ ? learned_silence : std::vector<float>(static_cast<size_t>(emb_dim_), 0.0f);
    }

    int spkcache_frames() const noexcept { return spk_frames_; }
    int fifo_frames() const noexcept { return fifo_frames_; }
    const std::vector<float> & spkcache() const noexcept { return spkcache_; }
    const std::vector<float> & fifo() const noexcept { return fifo_; }

    std::vector<float> update(const float * chunk_embs, int t3, const float * coarse_preds, int lc, int rc) {
        const int chunk_valid = t3 - lc - rc;
        if (chunk_valid <= 0) return {};

        const int l1 = spk_frames_;
        const int l2 = fifo_frames_;

        const float * fifo_preds       = coarse_preds + static_cast<size_t>(l1) * static_cast<size_t>(n_spk_);
        const float * chunk_preds      = coarse_preds + static_cast<size_t>(l1 + l2 + lc) * static_cast<size_t>(n_spk_);
        const float * chunk_valid_embs = chunk_embs + static_cast<size_t>(lc) * static_cast<size_t>(emb_dim_);

        std::vector<float> emitted(chunk_preds, chunk_preds + static_cast<size_t>(chunk_valid) * static_cast<size_t>(n_spk_));

        fifo_.insert(fifo_.end(), chunk_valid_embs,
                     chunk_valid_embs + static_cast<size_t>(chunk_valid) * static_cast<size_t>(emb_dim_));
        std::vector<float> fifo_preds_full(static_cast<size_t>(l2 + chunk_valid) * static_cast<size_t>(n_spk_));
        if (l2 > 0) {
            std::memcpy(fifo_preds_full.data(), fifo_preds,
                        static_cast<size_t>(l2) * static_cast<size_t>(n_spk_) * sizeof(float));
        }
        std::memcpy(fifo_preds_full.data() + static_cast<size_t>(l2) * static_cast<size_t>(n_spk_),
                    chunk_preds,
                    static_cast<size_t>(chunk_valid) * static_cast<size_t>(n_spk_) * sizeof(float));
        fifo_frames_ = l2 + chunk_valid;

        if (fifo_frames_ > geo_.fifo_len) {
            int pop = geo_.spkcache_update_period;
            pop = std::max(pop, chunk_valid - geo_.fifo_len + l2);
            pop = std::min(pop, fifo_frames_);

            const float * pop_embs  = fifo_.data();
            const float * pop_preds = fifo_preds_full.data();
            if (!use_learned_silence_) {
                accumulate_silence(pop_embs, pop_preds, pop);
            }

            spkcache_.insert(spkcache_.end(), pop_embs,
                             pop_embs + static_cast<size_t>(pop) * static_cast<size_t>(emb_dim_));
            if (!spkcache_preds_.empty()) {
                spkcache_preds_.insert(spkcache_preds_.end(), pop_preds,
                                       pop_preds + static_cast<size_t>(pop) * static_cast<size_t>(n_spk_));
            }
            spk_frames_ += pop;

            if (spk_frames_ > geo_.spkcache_len && spkcache_preds_.empty()) {
                spkcache_preds_.resize(static_cast<size_t>(spk_frames_) * static_cast<size_t>(n_spk_));
                if (l1 > 0) {
                    std::memcpy(spkcache_preds_.data(), coarse_preds,
                                static_cast<size_t>(l1) * static_cast<size_t>(n_spk_) * sizeof(float));
                }
                std::memcpy(spkcache_preds_.data() + static_cast<size_t>(l1) * static_cast<size_t>(n_spk_),
                            pop_preds,
                            static_cast<size_t>(pop) * static_cast<size_t>(n_spk_) * sizeof(float));
            }
            fifo_.erase(fifo_.begin(), fifo_.begin() + static_cast<std::ptrdiff_t>(pop) * emb_dim_);
            fifo_frames_ -= pop;
            if (spk_frames_ > geo_.spkcache_len) {
                compress(spkcache_preds_);
            }
        }
        return emitted;
    }

private:
    void accumulate_silence(const float * embs, const float * preds, int n) {
        int cnt = 0;
        std::vector<double> sum(static_cast<size_t>(emb_dim_), 0.0);
        for (int f = 0; f < n; ++f) {
            float act = 0.0f;
            for (int s = 0; s < n_spk_; ++s) {
                act += preds[static_cast<size_t>(f) * static_cast<size_t>(n_spk_) + static_cast<size_t>(s)];
            }
            if (act < sc_.sil_threshold) {
                ++cnt;
                for (int d = 0; d < emb_dim_; ++d) {
                    sum[static_cast<size_t>(d)] += embs[static_cast<size_t>(f) * static_cast<size_t>(emb_dim_) + static_cast<size_t>(d)];
                }
            }
        }
        if (cnt == 0) return;
        const int64_t n_new = n_sil_frames_ + cnt;
        const double denom = static_cast<double>(std::max<int64_t>(n_new, 1));
        for (int d = 0; d < emb_dim_; ++d) {
            mean_sil_emb_[static_cast<size_t>(d)] = static_cast<float>(
                (static_cast<double>(mean_sil_emb_[static_cast<size_t>(d)]) * static_cast<double>(n_sil_frames_) +
                 sum[static_cast<size_t>(d)]) / denom);
        }
        n_sil_frames_ = n_new;
    }

    void compress(const std::vector<float> & cache_preds) {
        const int n        = spk_frames_;
        const int cap      = geo_.spkcache_len;
        const int per_spk  = cap / n_spk_ - sc_.sil_frames_per_spk;
        const int strong_k = static_cast<int>(std::floor(per_spk * sc_.strong_boost_rate));
        const int weak_k   = static_cast<int>(std::floor(per_spk * sc_.weak_boost_rate));
        const int min_pos  = static_cast<int>(std::floor(per_spk * sc_.min_pos_scores_rate));
        const float log_half = std::log(0.5f);

        std::vector<float> scores(static_cast<size_t>(n) * static_cast<size_t>(n_spk_));
        for (int f = 0; f < n; ++f) {
            float sum_log1p = 0.0f;
            for (int s = 0; s < n_spk_; ++s) {
                const float p = cache_preds[static_cast<size_t>(f) * static_cast<size_t>(n_spk_) + static_cast<size_t>(s)];
                sum_log1p += std::log(std::max(1.0f - p, sc_.pred_score_threshold));
            }
            for (int s = 0; s < n_spk_; ++s) {
                const size_t idx = static_cast<size_t>(f) * static_cast<size_t>(n_spk_) + static_cast<size_t>(s);
                const float p     = cache_preds[idx];
                const float logp  = std::log(std::max(p, sc_.pred_score_threshold));
                const float log1p = std::log(std::max(1.0f - p, sc_.pred_score_threshold));
                scores[idx] = logp - log1p + sum_log1p - log_half;
            }
        }

        std::vector<int> pos_count(static_cast<size_t>(n_spk_), 0);
        for (int f = 0; f < n; ++f) {
            for (int s = 0; s < n_spk_; ++s) {
                const size_t i = static_cast<size_t>(f) * static_cast<size_t>(n_spk_) + static_cast<size_t>(s);
                if (cache_preds[i] <= 0.5f) scores[i] = kNegInf;
                if (scores[i] > 0.0f) ++pos_count[static_cast<size_t>(s)];
            }
        }
        for (int s = 0; s < n_spk_; ++s) {
            if (pos_count[static_cast<size_t>(s)] < min_pos) continue;
            for (int f = 0; f < n; ++f) {
                const size_t i = static_cast<size_t>(f) * static_cast<size_t>(n_spk_) + static_cast<size_t>(s);
                if (cache_preds[i] > 0.5f && !(scores[i] > 0.0f)) scores[i] = kNegInf;
            }
        }

        if (sc_.scores_boost_latest > 0.0f) {
            for (int f = cap; f < n; ++f) {
                for (int s = 0; s < n_spk_; ++s) {
                    scores[static_cast<size_t>(f) * static_cast<size_t>(n_spk_) + static_cast<size_t>(s)] +=
                        sc_.scores_boost_latest;
                }
            }
        }

        for (int s = 0; s < n_spk_; ++s) {
            for (int f : topk_column(scores, n, n_spk_, s, strong_k)) {
                scores[static_cast<size_t>(f) * static_cast<size_t>(n_spk_) + static_cast<size_t>(s)] -= 2.0f * log_half;
            }
        }
        for (int s = 0; s < n_spk_; ++s) {
            for (int f : topk_column(scores, n, n_spk_, s, weak_k)) {
                scores[static_cast<size_t>(f) * static_cast<size_t>(n_spk_) + static_cast<size_t>(s)] -= log_half;
            }
        }

        const int n_pad = n + sc_.sil_frames_per_spk;
        std::vector<int64_t> flat(static_cast<size_t>(n_spk_) * static_cast<size_t>(n_pad));
        std::iota(flat.begin(), flat.end(), 0);
        auto flat_score = [&](int64_t i) -> float {
            const int f = static_cast<int>(i % n_pad);
            if (f >= n) return kPosInf;
            const int s = static_cast<int>(i / n_pad);
            return scores[static_cast<size_t>(f) * static_cast<size_t>(n_spk_) + static_cast<size_t>(s)];
        };
        std::partial_sort(flat.begin(), flat.begin() + cap, flat.end(), [&](int64_t a, int64_t b) {
            const float sa = flat_score(a);
            const float sb = flat_score(b);
            if (sa != sb) return sa > sb;
            return a < b;
        });

        std::vector<int64_t> picked(flat.begin(), flat.begin() + cap);
        for (auto & i : picked) {
            if (flat_score(i) == kNegInf) {
                i = kMaxIndex * static_cast<int64_t>(n_pad) + kMaxIndex;
            }
        }
        std::sort(picked.begin(), picked.end());

        std::vector<float> new_cache(static_cast<size_t>(cap) * static_cast<size_t>(emb_dim_));
        std::vector<float> new_preds(static_cast<size_t>(cap) * static_cast<size_t>(n_spk_), 0.0f);
        for (int j = 0; j < cap; ++j) {
            const int64_t i = picked[static_cast<size_t>(j)];
            const int f = static_cast<int>(i % n_pad);
            const bool disabled = (i >= static_cast<int64_t>(n_spk_) * static_cast<int64_t>(n_pad)) || (f >= n);
            if (disabled) {
                std::memcpy(new_cache.data() + static_cast<size_t>(j) * static_cast<size_t>(emb_dim_),
                            mean_sil_emb_.data(),
                            static_cast<size_t>(emb_dim_) * sizeof(float));
            } else {
                std::memcpy(new_cache.data() + static_cast<size_t>(j) * static_cast<size_t>(emb_dim_),
                            spkcache_.data() + static_cast<size_t>(f) * static_cast<size_t>(emb_dim_),
                            static_cast<size_t>(emb_dim_) * sizeof(float));
                std::memcpy(new_preds.data() + static_cast<size_t>(j) * static_cast<size_t>(n_spk_),
                            cache_preds.data() + static_cast<size_t>(f) * static_cast<size_t>(n_spk_),
                            static_cast<size_t>(n_spk_) * sizeof(float));
            }
        }
        spkcache_       = std::move(new_cache);
        spkcache_preds_ = std::move(new_preds);
        spk_frames_     = cap;
    }

    NemotronDiarGeometry      geo_;
    NemotronDiarScoringConfig sc_;
    int                       n_spk_   = 8;
    int                       emb_dim_ = 512;

    std::vector<float> spkcache_;
    std::vector<float> spkcache_preds_;
    int                spk_frames_ = 0;
    std::vector<float> fifo_;
    int                fifo_frames_ = 0;
    std::vector<float> mean_sil_emb_;
    int64_t            n_sil_frames_ = 0;
    bool               use_learned_silence_ = false;
};

} // namespace

// -----------------------------------------------------------------------------
// Geometry + Result helpers
// -----------------------------------------------------------------------------

NemotronDiarGeometry NemotronDiarGeometry::from_preset(const std::string & name) {
    if (name == "streaming" || name == "v3-streaming" || name == "default") return streaming();
    if (name == "low_latency" || name == "low-latency" || name == "fast")   return low_latency();
    if (name == "offline" || name == "v3-offline")                          return offline();
    throw std::invalid_argument("Unknown Nemotron diarizer geometry preset: " + name);
}

bool NemotronDiarGeometry::validate(int num_speakers, int sil_frames_per_spk,
                                    int pos_emb_max_len, std::string * err) const {
    auto fail = [&](const std::string & msg) {
        if (err) *err = "NemotronDiarGeometry: " + msg;
        return false;
    };
    if (chunk_len < 1) return fail("chunk_len must be >= 1");
    if (spkcache_update_period < 1) return fail("spkcache_update_period must be >= 1");
    if (fifo_len < 0 || chunk_left_context < 0 || chunk_right_context < 0) {
        return fail("fifo_len and contexts must be >= 0");
    }
    const int min_spkcache = (1 + sil_frames_per_spk) * num_speakers;
    if (spkcache_len < min_spkcache) {
        return fail("spkcache_len must be >= " + std::to_string(min_spkcache));
    }
    const int total = spkcache_len + fifo_len + chunk_left_context + chunk_len + chunk_right_context;
    if (total > pos_emb_max_len) {
        return fail("total sequence length exceeds pos_emb_max_len");
    }
    return true;
}

std::vector<NemotronDiarSegment> nemotron_diar_segments_from_probs(
    const float * probs,
    int64_t n_frames,
    int num_speakers,
    double sec_per_frame,
    const NemotronDiarPostProcConfig & cfg) {
    std::vector<NemotronDiarSegment> out;
    if (!probs || n_frames <= 0 || num_speakers <= 0 || sec_per_frame <= 0.0) return out;

    const double total = static_cast<double>(n_frames) * sec_per_frame;
    for (int s = 0; s < num_speakers; ++s) {
        std::vector<std::pair<double, double>> segs;
        bool active = false;
        int64_t start = 0;
        for (int64_t f = 0; f < n_frames; ++f) {
            const float p = probs[static_cast<size_t>(f) * static_cast<size_t>(num_speakers) + static_cast<size_t>(s)];
            if (!active && p > cfg.onset) {
                active = true;
                start = f;
            } else if (active && p < cfg.offset) {
                active = false;
                segs.emplace_back(
                    std::max(0.0, static_cast<double>(start) * sec_per_frame - cfg.pad_onset),
                    std::min(total, static_cast<double>(f) * sec_per_frame + cfg.pad_offset));
            }
        }
        if (active) {
            segs.emplace_back(
                std::max(0.0, static_cast<double>(start) * sec_per_frame - cfg.pad_onset),
                total);
        }

        std::vector<std::pair<double, double>> merged;
        for (const auto & sg : segs) {
            if (!merged.empty() && sg.first - merged.back().second < cfg.min_duration_off) {
                merged.back().second = std::max(merged.back().second, sg.second);
            } else {
                merged.push_back(sg);
            }
        }
        for (const auto & sg : merged) {
            if (sg.second - sg.first < cfg.min_duration_on) continue;
            const int64_t f0 = std::clamp<int64_t>(static_cast<int64_t>(sg.first / sec_per_frame), 0, n_frames - 1);
            const int64_t f1 = std::clamp<int64_t>(static_cast<int64_t>(std::ceil(sg.second / sec_per_frame)), f0 + 1, n_frames);
            double sum = 0.0;
            for (int64_t f = f0; f < f1; ++f) {
                sum += probs[static_cast<size_t>(f) * static_cast<size_t>(num_speakers) + static_cast<size_t>(s)];
            }
            NemotronDiarSegment seg;
            seg.start_s    = sg.first;
            seg.end_s      = sg.second;
            seg.speaker_id = s;
            seg.mean_prob  = static_cast<float>(sum / static_cast<double>(f1 - f0));
            seg.label      = default_speaker_label(s);
            out.push_back(std::move(seg));
        }
    }
    std::sort(out.begin(), out.end(), [](const NemotronDiarSegment & a, const NemotronDiarSegment & b) {
        if (a.start_s != b.start_s) return a.start_s < b.start_s;
        return a.speaker_id < b.speaker_id;
    });
    return out;
}

int NemotronDiarResult::speaker_for_time(double t0, double t1, float min_prob) const noexcept {
    if (n_frames <= 0 || num_speakers <= 0 || frame_probs.empty() || sec_per_frame <= 0.0) return -1;
    const int64_t f0 = std::clamp<int64_t>(static_cast<int64_t>(t0 / sec_per_frame), 0, n_frames - 1);
    const int64_t f1 = std::clamp<int64_t>(static_cast<int64_t>(std::ceil(t1 / sec_per_frame)), f0 + 1, n_frames);
    int best = -1;
    double best_mean = -1.0;
    for (int s = 0; s < num_speakers; ++s) {
        double acc = 0.0;
        for (int64_t f = f0; f < f1; ++f) {
            acc += frame_probs[static_cast<size_t>(f) * static_cast<size_t>(num_speakers) + static_cast<size_t>(s)];
        }
        const double mean = acc / static_cast<double>(f1 - f0);
        if (mean > best_mean) {
            best_mean = mean;
            best = s;
        }
    }
    if (best >= 0 && best_mean < static_cast<double>(min_prob)) return -1;
    return best;
}

int NemotronDiarResult::active_speakers_at(double t, float thresh) const noexcept {
    if (n_frames <= 0 || num_speakers <= 0 || frame_probs.empty() || sec_per_frame <= 0.0) return 0;
    const int64_t f = std::clamp<int64_t>(static_cast<int64_t>(t / sec_per_frame), 0, n_frames - 1);
    const float * row = frame_probs.data() + static_cast<size_t>(f) * static_cast<size_t>(num_speakers);
    int cnt = 0;
    for (int s = 0; s < num_speakers; ++s) {
        if (row[s] >= thresh) ++cnt;
    }
    return cnt;
}

std::string NemotronDiarResult::to_rttm(const std::string & file_id) const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    for (const auto & seg : segments) {
        const std::string lbl = seg.label.empty() ? default_speaker_label(seg.speaker_id) : seg.label;
        oss << "SPEAKER " << file_id << " 1 " << seg.start_s << " " << (seg.end_s - seg.start_s)
            << " <NA> <NA> " << lbl << " <NA> <NA>\n";
    }
    return oss.str();
}

std::string NemotronDiarResult::to_srt() const {
    std::ostringstream oss;
    for (size_t i = 0; i < segments.size(); ++i) {
        const auto & seg = segments[i];
        const std::string lbl = seg.label.empty() ? default_speaker_label(seg.speaker_id) : seg.label;
        oss << (i + 1) << "\n"
            << format_srt_time(seg.start_s) << " --> " << format_srt_time(seg.end_s) << "\n"
            << "[" << lbl << "]\n\n";
    }
    return oss.str();
}

std::string NemotronDiarResult::to_json() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{"
        << "\"engine\":\"nemotron-3-diarization\","
        << "\"num_speakers_capacity\":" << num_speakers << ","
        << "\"detected_speakers\":" << detected_speakers << ","
        << "\"max_concurrent_speakers\":" << max_concurrent_speakers << ","
        << "\"n_frames\":" << n_frames << ","
        << "\"sec_per_frame\":" << sec_per_frame << ","
        << "\"audio_duration_s\":" << audio_duration_s << ","
        << "\"speech_duration_s\":" << speech_duration_s << ","
        << "\"overlap_duration_s\":" << overlap_duration_s << ","
        << "\"overlap_ratio\":" << overlap_ratio << ","
        << "\"fe_ms\":" << fe_ms << ","
        << "\"infer_ms\":" << infer_ms << ","
        << "\"total_ms\":" << total_ms << ","
        << "\"segments\":[";
    for (size_t i = 0; i < segments.size(); ++i) {
        if (i > 0) oss << ",";
        const auto & seg = segments[i];
        const std::string lbl = seg.label.empty() ? default_speaker_label(seg.speaker_id) : seg.label;
        oss << "{"
            << "\"speaker_id\":" << seg.speaker_id << ","
            << "\"speaker\":\"" << json_escape(lbl) << "\","
            << "\"start\":" << seg.start_s << ","
            << "\"end\":" << seg.end_s << ","
            << "\"duration\":" << (seg.end_s - seg.start_s) << ","
            << "\"confidence\":" << seg.mean_prob
            << "}";
    }
    oss << "]}";
    return oss.str();
}

// -----------------------------------------------------------------------------
// NemotronDiarizerModel::Impl
// -----------------------------------------------------------------------------

struct NemotronDiarizerModel::Impl {
    NemotronDiarConfig cfg;
    ggml_backend_t     backend       = nullptr;
    bool               owns_backend  = false;
    std::string        bname         = "none";
    int                cpu_threads   = 4;

    ggml_context *         wctx          = nullptr;
    ggml_backend_buffer_t  wbuf          = nullptr;
    size_t                 wbytes        = 0;
    ggml_gallocr_t         own_allocr    = nullptr;
    ggml_gallocr_t         shared_allocr = nullptr;

    // Frontend static tables
    std::vector<float>              mel_basis;  // [n_mels * (n_fft/2 + 1)]
    std::vector<int>                mel_kbeg;
    std::vector<int>                mel_kend;
    std::vector<float>              hann_win;
    std::vector<std::pair<int, int>> fft_swaps;
    std::vector<float>              fft_tw_re;
    std::vector<float>              fft_tw_im;
    std::vector<float>              learnable_sil_emb;

    // Weight tensors
    struct LayerW {
        ggml_tensor * norm1_w    = nullptr;
        ggml_tensor * norm1_b    = nullptr;
        ggml_tensor * qkv_w      = nullptr;
        ggml_tensor * qkv_b      = nullptr;
        ggml_tensor * out_proj_w = nullptr;
        ggml_tensor * out_proj_b = nullptr;
        ggml_tensor * norm2_w    = nullptr;
        ggml_tensor * norm2_b    = nullptr;
        ggml_tensor * ffn0_w     = nullptr;
        ggml_tensor * ffn0_b     = nullptr;
        ggml_tensor * ffn3_w     = nullptr;
        ggml_tensor * ffn3_b     = nullptr;
    };

    ggml_tensor *       pre_proj_w       = nullptr;
    ggml_tensor *       embed_norm_w     = nullptr;
    ggml_tensor *       embed_norm_b     = nullptr;
    std::vector<LayerW> layers;
    ggml_tensor *       final_norm_w     = nullptr;
    ggml_tensor *       final_norm_b     = nullptr;
    ggml_tensor *       encoder_proj_w   = nullptr;
    ggml_tensor *       encoder_proj_b   = nullptr;
    ggml_tensor *       subpixel_w       = nullptr;
    ggml_tensor *       subpixel_b       = nullptr;
    ggml_tensor *       head_h2h_w       = nullptr;
    ggml_tensor *       head_h2h_b       = nullptr;
    ggml_tensor *       head_spks_w      = nullptr;
    ggml_tensor *       head_spks_b      = nullptr;
    ggml_tensor *       act_norm_w       = nullptr;
    ggml_tensor *       act_norm_b       = nullptr;
    ggml_tensor *       act_proj_w       = nullptr;
    ggml_tensor *       act_proj_b       = nullptr;

    std::mutex compute_mu;

    ~Impl() { reset(); }

    void reset() {
        if (own_allocr) {
            ggml_gallocr_free(own_allocr);
            own_allocr = nullptr;
        }
        if (wbuf) {
            ggml_backend_buffer_free(wbuf);
            wbuf = nullptr;
        }
        if (wctx) {
            ggml_free(wctx);
            wctx = nullptr;
        }
        if (backend && owns_backend) {
            ggml_backend_free(backend);
        }
        backend      = nullptr;
        owns_backend = false;
        bname        = "none";
        wbytes       = 0;
        layers.clear();
        mel_basis.clear();
        mel_kbeg.clear();
        mel_kend.clear();
        hann_win.clear();
        fft_swaps.clear();
        fft_tw_re.clear();
        fft_tw_im.clear();
        learnable_sil_emb.clear();
        pre_proj_w = embed_norm_w = embed_norm_b = final_norm_w = final_norm_b = nullptr;
        encoder_proj_w = encoder_proj_b = subpixel_w = subpixel_b = nullptr;
        head_h2h_w = head_h2h_b = head_spks_w = head_spks_b = nullptr;
        act_norm_w = act_norm_b = act_proj_w = act_proj_b = nullptr;
    }

    void init_fe_tables() {
        const int win = cfg.win_length();
        hann_win.resize(static_cast<size_t>(win));
        // NeMo FilterbankFeatures uses symmetric Hann: torch.hann_window(win, periodic=False).
        const float denom = static_cast<float>(std::max(1, win - 1));
        for (int i = 0; i < win; ++i) {
            hann_win[static_cast<size_t>(i)] = 0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(i) / denom));
        }

        make_fft_tables(cfg.n_fft, fft_swaps, fft_tw_re, fft_tw_im);

        const int n_bins = cfg.n_fft / 2 + 1;
        mel_kbeg.assign(static_cast<size_t>(cfg.n_mels), 0);
        mel_kend.assign(static_cast<size_t>(cfg.n_mels), 0);
        for (int m = 0; m < cfg.n_mels; ++m) {
            const float * row = mel_basis.data() + static_cast<size_t>(m) * static_cast<size_t>(n_bins);
            int b = 0;
            while (b < n_bins && row[b] == 0.0f) ++b;
            int e = n_bins;
            while (e > b && row[e - 1] == 0.0f) --e;
            mel_kbeg[static_cast<size_t>(m)] = b;
            mel_kend[static_cast<size_t>(m)] = e;
        }
    }

    void extract_mel(const float * audio, size_t n_samples,
                     std::vector<float> & features, int & n_frames,
                     bool reflect_left) const {
        const int hop    = cfg.hop_length();
        const int win    = cfg.win_length();
        const int n_fft  = cfg.n_fft;
        const int n_bins = n_fft / 2 + 1;
        const int woff   = (n_fft - win) / 2;

        std::vector<float> pre(n_samples, 0.0f);
        if (n_samples > 0) {
            std::copy_n(audio, n_samples, pre.data());
            if (cfg.preemph != 0.0f && n_samples >= 2) {
                for (size_t i = n_samples - 1; i > 0; --i) {
                    pre[i] = pre[i] - cfg.preemph * pre[i - 1];
                }
            }
        }

        std::vector<float> padded;
        padded.reserve(n_samples + static_cast<size_t>(n_fft));
        if (reflect_left) {
            padded.insert(padded.end(), static_cast<size_t>(n_fft / 2), 0.0f);
        }
        padded.insert(padded.end(), pre.begin(), pre.end());
        padded.insert(padded.end(), static_cast<size_t>(n_fft / 2), 0.0f);

        if (static_cast<int>(padded.size()) < n_fft) {
            features.clear();
            n_frames = 0;
            return;
        }
        n_frames = static_cast<int>((padded.size() - static_cast<size_t>(n_fft)) / static_cast<size_t>(hop) + 1);
        features.assign(static_cast<size_t>(cfg.n_mels) * static_cast<size_t>(n_frames), 0.0f);

        std::vector<float> re(static_cast<size_t>(n_fft), 0.0f);
        std::vector<float> im(static_cast<size_t>(n_fft), 0.0f);
        for (int f = 0; f < n_frames; ++f) {
            const int offset = f * hop;
            std::fill(re.begin(), re.end(), 0.0f);
            std::fill(im.begin(), im.end(), 0.0f);
            for (int i = 0; i < win; ++i) {
                re[static_cast<size_t>(woff + i)] =
                    padded[static_cast<size_t>(offset + woff + i)] * hann_win[static_cast<size_t>(i)];
            }
            fft_radix2_inplace(fft_swaps, fft_tw_re, fft_tw_im, re, im);
            float * power = re.data();
            for (int k = 0; k < n_bins; ++k) {
                power[k] = re[static_cast<size_t>(k)] * re[static_cast<size_t>(k)] +
                           im[static_cast<size_t>(k)] * im[static_cast<size_t>(k)];
            }
            float * dst_row = features.data() + static_cast<size_t>(f) * static_cast<size_t>(cfg.n_mels);
            for (int m = 0; m < cfg.n_mels; ++m) {
                const float * row = mel_basis.data() + static_cast<size_t>(m) * static_cast<size_t>(n_bins);
                float acc = 0.0f;
                const int kb = mel_kbeg[static_cast<size_t>(m)];
                const int ke = mel_kend[static_cast<size_t>(m)];
                for (int k = kb; k < ke; ++k) acc += row[k] * power[k];
                dst_row[m] = std::log(acc + cfg.log_zero_guard);
            }
        }
    }

    bool run_chunk_locked(const float * mel,
                          int t_mel,
                          const float * spkcache,
                          int spkcache_frames,
                          const float * fifo,
                          int fifo_frames,
                          NemotronDiarChunkOutput & out,
                          std::string * err) {
        if (!wbuf || !backend) {
            if (err) *err = "NemotronDiarizerModel: model not loaded";
            return false;
        }
        if (!mel || t_mel <= 0) {
            if (err) *err = "NemotronDiarizerModel: empty mel input";
            return false;
        }

        const int sub      = cfg.subsampling_factor;
        const int coarse   = (t_mel + sub - 1) / sub;
        const int pad_mel  = coarse * sub - t_mel;
        const int state_f  = spkcache_frames + fifo_frames;
        const int total    = state_f + coarse;
        const int d_model  = cfg.d_model;
        const int n_heads  = cfg.n_heads;
        const int head_dim = d_model / n_heads;
        const int n_rot    = static_cast<int>(static_cast<float>(head_dim) * cfg.rotary_fraction);
        const int up       = cfg.upsample_factor;
        const int n_spk    = cfg.num_speakers;

        if (total > cfg.pos_emb_max_len) {
            if (err) *err = "NemotronDiarizerModel: total sequence exceeds pos_emb_max_len";
            return false;
        }

        const size_t max_nodes = 4096u + static_cast<size_t>(cfg.n_layers) * 96u;
        const size_t gmem_sz   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        ggml_context * gctx = ggml_init({gmem_sz, nullptr, /*no_alloc=*/true});
        if (!gctx) {
            if (err) *err = "NemotronDiarizerModel: ggml_init(graph) failed";
            return false;
        }

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);

        // Input tensors (pad mel on host so stacked [1024, coarse] requires zero GPU pad)
        ggml_tensor * t_stacked = ggml_new_tensor_2d(gctx, GGML_TYPE_F32,
                                                     static_cast<int64_t>(cfg.n_mels) * sub, coarse);
        ggml_set_input(t_stacked);

        ggml_tensor * t_state = nullptr;
        if (state_f > 0) {
            t_state = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, d_model, state_f);
            ggml_set_input(t_state);
        }

        ggml_tensor * t_pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, total);
        ggml_set_input(t_pos);

        // 1. Pre-encode feature stacking projection -> chunk_embs [512, coarse] (persisted in AOSC!)
        ggml_tensor * chunk_embs = ggml_mul_mat(gctx, pre_proj_w, t_stacked);
        ggml_set_output(chunk_embs);

        // 2. Concat [spkcache | fifo | chunk_embs] along time
        ggml_tensor * x = t_state ? ggml_concat(gctx, t_state, chunk_embs, 1) : chunk_embs;

        // 3. Pre-block embed LayerNorm
        if (cfg.pre_block_norm && embed_norm_w) {
            x = layer_norm(gctx, x, embed_norm_w, embed_norm_b, 1e-5f);
        }

        // 4. 31-layer pre-LN RoPE Transformer encoder with Flash Attention
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const size_t qkv_step  = static_cast<size_t>(d_model) * sizeof(float);
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto & lw = layers[static_cast<size_t>(l)];
            ggml_tensor * xn  = layer_norm(gctx, x, lw.norm1_w, lw.norm1_b, 1e-5f);
            ggml_tensor * qkv = linear_opt_bias(gctx, xn, lw.qkv_w, lw.qkv_b); // [3*d_model, total]

            auto slice_qkv = [&](int idx) -> ggml_tensor * {
                return ggml_view_3d(
                    gctx, qkv, head_dim, n_heads, total,
                    static_cast<size_t>(head_dim) * qkv->nb[0],
                    qkv->nb[1],
                    static_cast<size_t>(idx) * qkv_step);
            };
            ggml_tensor * q = slice_qkv(0);
            ggml_tensor * k = slice_qkv(1);
            ggml_tensor * v = slice_qkv(2);

            q = ggml_rope_ext(gctx, q, t_pos, nullptr, n_rot, GGML_ROPE_TYPE_NEOX,
                              cfg.pos_emb_max_len, cfg.rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, t_pos, nullptr, n_rot, GGML_ROPE_TYPE_NEOX,
                              cfg.pos_emb_max_len, cfg.rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            // Flash attention expects [head_dim, time, n_heads], with F16 K/V for Vulkan coopmat FA.
            ggml_tensor * qp = ggml_permute(gctx, q, 0, 2, 1, 3);
            ggml_tensor * kp = ggml_cpy(gctx, ggml_permute(gctx, k, 0, 2, 1, 3),
                                        ggml_new_tensor_3d(gctx, GGML_TYPE_F16, head_dim, total, n_heads));
            ggml_tensor * vp = ggml_cpy(gctx, ggml_permute(gctx, v, 0, 2, 1, 3),
                                        ggml_new_tensor_3d(gctx, GGML_TYPE_F16, head_dim, total, n_heads));

            ggml_tensor * attn = ggml_flash_attn_ext(gctx, qp, kp, vp, nullptr, attn_scale, 0.0f, 0.0f);
            ggml_tensor * merged = ggml_reshape_2d(gctx, ggml_cont(gctx, attn), d_model, total);
            ggml_tensor * attn_out = linear_opt_bias(gctx, merged, lw.out_proj_w, lw.out_proj_b);
            x = ggml_add(gctx, x, attn_out);

            ggml_tensor * rn   = layer_norm(gctx, x, lw.norm2_w, lw.norm2_b, 1e-5f);
            ggml_tensor * ff   = linear_opt_bias(gctx, rn, lw.ffn0_w, lw.ffn0_b);
            ggml_tensor * gelu = ggml_gelu_erf(gctx, ff);
            ggml_tensor * ffo  = linear_opt_bias(gctx, gelu, lw.ffn3_w, lw.ffn3_b);
            x = ggml_add(gctx, x, ffo);
        }

        x = layer_norm(gctx, x, final_norm_w, final_norm_b, 1e-5f);

        // 5. Encoder projection 512 -> 192
        ggml_tensor * proj = linear_opt_bias(gctx, x, encoder_proj_w, encoder_proj_b); // [192, total]

        // 6. Subpixel Conv1d(192 -> 192*8=1536, k=3, pad=1) + PixelShuffle -> [192, total*8]
        // im2col(subpixel_w [3,192,1536], [total,192]) -> [3*192, total] F32;
        // mul_mat(reshape(subpixel_w, 3*192, 1536), im2col) -> [1536, total] F32 directly!
        ggml_tensor * conv_in  = ggml_cont(gctx, ggml_transpose(gctx, proj)); // [total, 192]
        ggml_tensor * im2col   = ggml_im2col(gctx, subpixel_w, conv_in, 1, 0, 1, 0, 1, 0, false, GGML_TYPE_F32);
        ggml_tensor * sp_w2d   = ggml_reshape_2d(gctx, subpixel_w,
                                                 subpixel_w->ne[0] * subpixel_w->ne[1],
                                                 subpixel_w->ne[2]); // [576, 1536]
        ggml_tensor * conv_out = ggml_mul_mat(gctx, sp_w2d, im2col); // [1536, total]
        if (subpixel_b) conv_out = ggml_add(gctx, conv_out, subpixel_b);
        ggml_tensor * high_res = ggml_reshape_2d(gctx, conv_out, cfg.head_hidden_size,
                                                 static_cast<int64_t>(total) * up); // [192, total*8]

        // 7. Sigmoid 8-speaker head: ReLU -> Linear(192,192) -> ReLU -> Linear(192,8) -> Sigmoid
        ggml_tensor * h1     = linear_opt_bias(gctx, ggml_relu(gctx, high_res), head_h2h_w, head_h2h_b);
        ggml_tensor * logits = linear_opt_bias(gctx, ggml_relu(gctx, h1), head_spks_w, head_spks_b);
        ggml_tensor * preds  = ggml_sigmoid(gctx, logits); // [8, total*8]
        ggml_set_output(preds);

        ggml_build_forward_expand(gf, preds);
        ggml_build_forward_expand(gf, chunk_embs);

        ggml_tensor * act_probs = nullptr;
        if (cfg.has_activity_head && act_norm_w && act_proj_w) {
            ggml_tensor * an = layer_norm(gctx, high_res, act_norm_w, act_norm_b, 1e-5f);
            ggml_tensor * al = linear_opt_bias(gctx, an, act_proj_w, act_proj_b);
            act_probs = ggml_soft_max(gctx, al); // [3, total*8]
            ggml_set_output(act_probs);
            ggml_build_forward_expand(gf, act_probs);
        }

        ggml_gallocr_t allocr = shared_allocr;
        if (!allocr) {
            if (!own_allocr) {
                own_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            }
            allocr = own_allocr;
        }
        if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(gctx);
            if (err) *err = "NemotronDiarizerModel: ggml_gallocr_alloc_graph failed";
            return false;
        }

        // Upload padded mel [n_mels * sub, coarse]
        const size_t stacked_floats = static_cast<size_t>(cfg.n_mels) * static_cast<size_t>(coarse * sub);
        if (pad_mel == 0) {
            ggml_backend_tensor_set(t_stacked, mel, 0, stacked_floats * sizeof(float));
        } else {
            std::vector<float> padded_mel(stacked_floats, 0.0f);
            std::memcpy(padded_mel.data(), mel,
                        static_cast<size_t>(cfg.n_mels) * static_cast<size_t>(t_mel) * sizeof(float));
            ggml_backend_tensor_set(t_stacked, padded_mel.data(), 0, stacked_floats * sizeof(float));
        }

        if (t_state) {
            std::vector<float> st_buf(static_cast<size_t>(state_f) * static_cast<size_t>(d_model));
            const size_t spk_floats  = static_cast<size_t>(spkcache_frames) * static_cast<size_t>(d_model);
            const size_t fifo_floats = static_cast<size_t>(fifo_frames) * static_cast<size_t>(d_model);
            if (spk_floats > 0) std::memcpy(st_buf.data(), spkcache, spk_floats * sizeof(float));
            if (fifo_floats > 0) std::memcpy(st_buf.data() + spk_floats, fifo, fifo_floats * sizeof(float));
            ggml_backend_tensor_set(t_state, st_buf.data(), 0, st_buf.size() * sizeof(float));
        }

        std::vector<int32_t> pos(static_cast<size_t>(total));
        std::iota(pos.begin(), pos.end(), 0);
        ggml_backend_tensor_set(t_pos, pos.data(), 0, pos.size() * sizeof(int32_t));

        const ggml_status status = ggml_backend_graph_compute(backend, gf);
        if (status != GGML_STATUS_SUCCESS) {
            ggml_free(gctx);
            if (err) *err = "NemotronDiarizerModel: ggml_backend_graph_compute failed";
            return false;
        }

        out.total_frames        = total;
        out.chunk_frames        = coarse;
        out.native_total_frames = total * up;

        out.native_preds.resize(static_cast<size_t>(out.native_total_frames) * static_cast<size_t>(n_spk));
        ggml_backend_tensor_get(preds, out.native_preds.data(), 0, out.native_preds.size() * sizeof(float));

        out.chunk_embs.resize(static_cast<size_t>(coarse) * static_cast<size_t>(d_model));
        ggml_backend_tensor_get(chunk_embs, out.chunk_embs.data(), 0, out.chunk_embs.size() * sizeof(float));

        if (act_probs) {
            out.native_act.resize(static_cast<size_t>(out.native_total_frames) * 3u);
            ggml_backend_tensor_get(act_probs, out.native_act.data(), 0, out.native_act.size() * sizeof(float));
        } else {
            out.native_act.clear();
        }

        ggml_free(gctx);

        // Average native 10 ms probabilities onto the 80 ms coarse grid for AOSC state management.
        out.coarse_preds.resize(static_cast<size_t>(total) * static_cast<size_t>(n_spk));
        const float inv_up = 1.0f / static_cast<float>(up);
        for (int f = 0; f < total; ++f) {
            for (int s = 0; s < n_spk; ++s) {
                float sum = 0.0f;
                for (int u = 0; u < up; ++u) {
                    sum += out.native_preds[(static_cast<size_t>(f) * static_cast<size_t>(up) + static_cast<size_t>(u)) *
                                                static_cast<size_t>(n_spk) +
                                            static_cast<size_t>(s)];
                }
                out.coarse_preds[static_cast<size_t>(f) * static_cast<size_t>(n_spk) + static_cast<size_t>(s)] = sum * inv_up;
            }
        }
        return true;
    }
};

// -----------------------------------------------------------------------------
// NemotronDiarizerModel public methods
// -----------------------------------------------------------------------------

NemotronDiarizerModel::NemotronDiarizerModel() : impl_(std::make_unique<Impl>()) {}
NemotronDiarizerModel::~NemotronDiarizerModel() = default;
NemotronDiarizerModel::NemotronDiarizerModel(NemotronDiarizerModel &&) noexcept = default;
NemotronDiarizerModel & NemotronDiarizerModel::operator=(NemotronDiarizerModel &&) noexcept = default;

bool NemotronDiarizerModel::is_loaded() const noexcept { return impl_ && impl_->wbuf != nullptr; }
const std::string & NemotronDiarizerModel::backend_name() const noexcept { return impl_->bname; }
void * NemotronDiarizerModel::raw_backend() const noexcept { return impl_ ? impl_->backend : nullptr; }
const NemotronDiarConfig & NemotronDiarizerModel::config() const noexcept { return impl_->cfg; }
size_t NemotronDiarizerModel::weight_bytes() const noexcept { return impl_ ? impl_->wbytes : 0; }
const std::vector<float> & NemotronDiarizerModel::learnable_silence_embedding() const noexcept {
    return impl_->learnable_sil_emb;
}
int NemotronDiarizerModel::subsampled_len(int t_mel) const noexcept {
    const int sub = std::max(1, impl_->cfg.subsampling_factor);
    return (t_mel + sub - 1) / sub;
}
void NemotronDiarizerModel::set_shared_allocr(void * shared) noexcept {
    if (impl_) impl_->shared_allocr = static_cast<ggml_gallocr_t>(shared);
}
void NemotronDiarizerModel::unload() {
    if (impl_) impl_->reset();
}

bool NemotronDiarizerModel::load(const std::string & gguf_path, NemotronDiarLoadOptions opts, std::string * err) {
    impl_->reset();
    impl_->cpu_threads = std::max(1, opts.cpu_threads);

    if (opts.shared_backend) {
        impl_->backend      = static_cast<ggml_backend_t>(opts.shared_backend);
        impl_->owns_backend = false;
        impl_->bname        = ggml_backend_name(impl_->backend);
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
            ggml_backend_cpu_set_n_threads(impl_->backend, impl_->cpu_threads);
        }
        impl_->owns_backend = true;
        impl_->bname        = impl_->backend ? ggml_backend_name(impl_->backend) : "none";
    }
    if (!impl_->backend) {
        if (err) *err = "NemotronDiarizerModel: failed to initialize backend";
        return false;
    }

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp{/*no_alloc=*/true, &meta_ctx};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx || !meta_ctx) {
        if (err) *err = "NemotronDiarizerModel: failed to open GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        impl_->reset();
        return false;
    }

    auto & c = impl_->cfg;
    c.version            = get_str_kv(gctx, "sortformer.version", "v3");
    if (c.version != "v3") {
        if (err) *err = "NemotronDiarizerModel: only Sortformer v3 (Nemotron-3-Diarization) is supported, got " + c.version;
        gguf_free(gctx);
        ggml_free(meta_ctx);
        impl_->reset();
        return false;
    }
    c.d_model            = static_cast<int>(get_u32_kv(gctx, "sortformer.encoder.d_model", 512));
    c.n_layers           = static_cast<int>(get_u32_kv(gctx, "sortformer.encoder.n_layers", 31));
    c.n_heads            = static_cast<int>(get_u32_kv(gctx, "sortformer.encoder.n_heads", 8));
    c.d_ff               = static_cast<int>(get_u32_kv(gctx, "sortformer.encoder.d_ff", 2048));
    c.subsampling_factor = static_cast<int>(get_u32_kv(gctx, "sortformer.encoder.subsampling_factor", 8));
    c.feat_in            = static_cast<int>(get_u32_kv(gctx, "sortformer.encoder.feat_in", 128));
    c.pos_emb_max_len    = static_cast<int>(get_u32_kv(gctx, "sortformer.encoder.pos_emb_max_len", 5000));
    c.rope_base          = get_f32_kv(gctx, "sortformer.encoder.rope_base", 10000.0f);
    c.rotary_fraction    = get_f32_kv(gctx, "sortformer.encoder.rotary_fraction", 1.0f);
    c.qkv_bias           = get_bool_kv(gctx, "sortformer.encoder.qkv_bias", false);
    c.pre_block_norm     = get_bool_kv(gctx, "sortformer.encoder.pre_block_norm", true);

    c.head_hidden_size   = static_cast<int>(get_u32_kv(gctx, "sortformer.transformer.hidden_size", 192));
    c.num_speakers       = static_cast<int>(get_u32_kv(gctx, "sortformer.num_speakers", 8));
    c.high_resolution    = get_bool_kv(gctx, "sortformer.high_resolution", true);
    c.output_subsampling = static_cast<int>(get_u32_kv(gctx, "sortformer.output_subsampling_factor", 1));
    c.upsample_factor    = static_cast<int>(get_u32_kv(gctx, "sortformer.upsample_factor", 8));
    c.learnable_silence  = get_bool_kv(gctx, "sortformer.learnable_silence", true);

    c.sample_rate        = static_cast<int>(get_u32_kv(gctx, "sortformer.preprocessor.sample_rate", 16000));
    c.window_size        = get_f32_kv(gctx, "sortformer.preprocessor.window_size", 0.025f);
    c.window_stride      = get_f32_kv(gctx, "sortformer.preprocessor.window_stride", 0.010f);
    c.n_fft              = static_cast<int>(get_u32_kv(gctx, "sortformer.preprocessor.n_fft", 512));
    c.n_mels             = static_cast<int>(get_u32_kv(gctx, "sortformer.preprocessor.features", static_cast<uint32_t>(c.feat_in)));
    c.preemph            = get_f32_kv(gctx, "sortformer.preprocessor.preemph", 0.97f);
    c.log_zero_guard     = get_f32_kv(gctx, "sortformer.preprocessor.log_zero_guard", 5.9604645e-8f);

    c.scoring.sil_frames_per_spk   = static_cast<int>(get_u32_kv(gctx, "sortformer.scoring.spkcache_sil_frames_per_spk", 1));
    c.scoring.pred_score_threshold = get_f32_kv(gctx, "sortformer.scoring.pred_score_threshold", 0.25f);
    c.scoring.scores_boost_latest  = get_f32_kv(gctx, "sortformer.scoring.scores_boost_latest", 0.05f);
    c.scoring.sil_threshold        = get_f32_kv(gctx, "sortformer.scoring.sil_threshold", 0.20f);
    c.scoring.strong_boost_rate    = get_f32_kv(gctx, "sortformer.scoring.strong_boost_rate", 0.75f);
    c.scoring.weak_boost_rate      = get_f32_kv(gctx, "sortformer.scoring.weak_boost_rate", 1.50f);
    c.scoring.min_pos_scores_rate  = get_f32_kv(gctx, "sortformer.scoring.min_pos_scores_rate", 0.50f);

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    const size_t wctx_sz    = ggml_tensor_overhead() * (static_cast<size_t>(n_tensors) + 16u);
    impl_->wctx = ggml_init({wctx_sz, nullptr, /*no_alloc=*/true});
    if (!impl_->wctx) {
        if (err) *err = "NemotronDiarizerModel: ggml_init(wctx) failed";
        gguf_free(gctx);
        ggml_free(meta_ctx);
        impl_->reset();
        return false;
    }

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        if (std::strcmp(name, "preprocessor.fb") == 0 ||
            std::strcmp(name, "learnable_sil_emb") == 0) {
            continue;
        }
        ggml_tensor * src = ggml_get_tensor(meta_ctx, name);
        if (!src) continue;
        ggml_tensor * dst = ggml_dup_tensor(impl_->wctx, src);
        ggml_set_name(dst, name);
    }

    impl_->wbuf = ggml_backend_alloc_ctx_tensors(impl_->wctx, impl_->backend);
    if (!impl_->wbuf) {
        if (err) *err = "NemotronDiarizerModel: backend weight allocation failed";
        gguf_free(gctx);
        ggml_free(meta_ctx);
        impl_->reset();
        return false;
    }
    impl_->wbytes = ggml_backend_buffer_get_size(impl_->wbuf);

    std::ifstream ifs(gguf_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "NemotronDiarizerModel: failed to reopen GGUF for streaming upload";
        gguf_free(gctx);
        ggml_free(meta_ctx);
        impl_->reset();
        return false;
    }

    const size_t data_off = gguf_get_data_offset(gctx);
    std::vector<uint8_t> staging;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        const size_t off  = data_off + gguf_get_tensor_offset(gctx, i);
        const size_t sz   = gguf_get_tensor_size(gctx, i);
        if (std::strcmp(name, "preprocessor.fb") == 0) {
            impl_->mel_basis.resize(sz / sizeof(float));
            ifs.seekg(static_cast<std::streamoff>(off));
            ifs.read(reinterpret_cast<char *>(impl_->mel_basis.data()), static_cast<std::streamsize>(sz));
            continue;
        }
        if (std::strcmp(name, "learnable_sil_emb") == 0) {
            impl_->learnable_sil_emb.resize(sz / sizeof(float));
            ifs.seekg(static_cast<std::streamoff>(off));
            ifs.read(reinterpret_cast<char *>(impl_->learnable_sil_emb.data()), static_cast<std::streamsize>(sz));
            continue;
        }
        ggml_tensor * dst = ggml_get_tensor(impl_->wctx, name);
        if (!dst) continue;
        staging.resize(sz);
        ifs.seekg(static_cast<std::streamoff>(off));
        ifs.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(sz));
        ggml_backend_tensor_set(dst, staging.data(), 0, sz);
    }

    gguf_free(gctx);
    ggml_free(meta_ctx);

    const size_t expect_fb = static_cast<size_t>(c.n_mels) * static_cast<size_t>(c.n_fft / 2 + 1);
    if (impl_->mel_basis.size() != expect_fb) {
        if (err) *err = "NemotronDiarizerModel: missing or mismatched preprocessor.fb";
        impl_->reset();
        return false;
    }
    impl_->init_fe_tables();

    auto req = [&](const std::string & nm) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(impl_->wctx, nm.c_str());
        if (!t && err) *err = "NemotronDiarizerModel: missing tensor " + nm;
        return t;
    };
    auto opt = [&](const std::string & nm) -> ggml_tensor * {
        return ggml_get_tensor(impl_->wctx, nm.c_str());
    };

    impl_->pre_proj_w     = req("encoder.pre_encode.proj.weight");
    impl_->embed_norm_w   = c.pre_block_norm ? req("encoder.embed_norm.weight") : opt("encoder.embed_norm.weight");
    impl_->embed_norm_b   = c.pre_block_norm ? req("encoder.embed_norm.bias")   : opt("encoder.embed_norm.bias");
    impl_->final_norm_w   = req("encoder.final_norm.weight");
    impl_->final_norm_b   = req("encoder.final_norm.bias");
    impl_->encoder_proj_w = req("encoder_proj.weight");
    impl_->encoder_proj_b = req("encoder_proj.bias");
    impl_->subpixel_w     = req("subpixel_upsample.weight");
    impl_->subpixel_b     = req("subpixel_upsample.bias");
    impl_->head_h2h_w     = req("head.first_hidden_to_hidden.weight");
    impl_->head_h2h_b     = req("head.first_hidden_to_hidden.bias");
    impl_->head_spks_w    = req("head.single_hidden_to_spks.weight");
    impl_->head_spks_b    = req("head.single_hidden_to_spks.bias");

    impl_->act_norm_w = opt("head.activity_head.0.weight");
    impl_->act_norm_b = opt("head.activity_head.0.bias");
    impl_->act_proj_w = opt("head.activity_head.1.weight");
    impl_->act_proj_b = opt("head.activity_head.1.bias");
    c.has_activity_head = (impl_->act_norm_w && impl_->act_proj_w);

    if (!impl_->pre_proj_w || !impl_->final_norm_w || !impl_->encoder_proj_w ||
        !impl_->subpixel_w || !impl_->head_h2h_w || !impl_->head_spks_w) {
        impl_->reset();
        return false;
    }

    impl_->layers.resize(static_cast<size_t>(c.n_layers));
    for (int l = 0; l < c.n_layers; ++l) {
        const std::string p = "encoder.layers." + std::to_string(l) + ".";
        auto & lw = impl_->layers[static_cast<size_t>(l)];
        lw.norm1_w    = req(p + "norm1.weight");
        lw.norm1_b    = req(p + "norm1.bias");
        lw.qkv_w      = req(p + "attn.w_qkv.weight");
        lw.qkv_b      = c.qkv_bias ? req(p + "attn.w_qkv.bias") : opt(p + "attn.w_qkv.bias");
        lw.out_proj_w = req(p + "attn.out_proj.weight");
        lw.out_proj_b = req(p + "attn.out_proj.bias");
        lw.norm2_w    = req(p + "norm2.weight");
        lw.norm2_b    = req(p + "norm2.bias");
        lw.ffn0_w     = req(p + "ffn.net.0.weight");
        lw.ffn0_b     = req(p + "ffn.net.0.bias");
        lw.ffn3_w     = req(p + "ffn.net.3.weight");
        lw.ffn3_b     = req(p + "ffn.net.3.bias");
        if (!lw.norm1_w || !lw.qkv_w || !lw.out_proj_w || !lw.norm2_w || !lw.ffn0_w || !lw.ffn3_w) {
            impl_->reset();
            return false;
        }
    }
    return true;
}

void NemotronDiarizerModel::extract_mel(const float * audio, size_t n_samples,
                                        std::vector<float> & out_mel, int & out_frames,
                                        bool reflect_left) const {
    impl_->extract_mel(audio, n_samples, out_mel, out_frames, reflect_left);
}

bool NemotronDiarizerModel::run_chunk(const float * mel, int t_mel,
                                      const float * spkcache, int spkcache_frames,
                                      const float * fifo, int fifo_frames,
                                      NemotronDiarChunkOutput & out,
                                      std::string * err) {
    std::lock_guard<std::mutex> lock(impl_->compute_mu);
    return impl_->run_chunk_locked(mel, t_mel, spkcache, spkcache_frames, fifo, fifo_frames, out, err);
}

NemotronDiarResult NemotronDiarizerModel::diarize_offline(
    std::span<const float> pcm_16k,
    const NemotronDiarPostProcConfig & pp) {
    NemotronDiarResult res;
    res.num_speakers     = impl_->cfg.num_speakers;
    res.sec_per_frame    = impl_->cfg.seconds_per_output_frame();
    res.audio_duration_s = static_cast<double>(pcm_16k.size()) / static_cast<double>(impl_->cfg.sample_rate);
    if (!is_loaded() || pcm_16k.empty()) return res;

    const auto t0 = std::chrono::steady_clock::now();

    // NeMo offline path peak-normalizes waveform: x / (max(x) + 1e-3).
    float peak = pcm_16k[0];
    for (size_t i = 1; i < pcm_16k.size(); ++i) peak = std::max(peak, pcm_16k[i]);
    const float gain = 1.0f / (peak + 1e-3f);
    std::vector<float> scaled(pcm_16k.size());
    for (size_t i = 0; i < pcm_16k.size(); ++i) scaled[i] = pcm_16k[i] * gain;

    std::vector<float> mel;
    int t_mel = 0;
    extract_mel(scaled.data(), scaled.size(), mel, t_mel, /*reflect_left=*/true);
    const auto t1 = std::chrono::steady_clock::now();

    const int t_enc = subsampled_len(t_mel);
    if (t_enc > impl_->cfg.pos_emb_max_len) {
        return diarize_streaming(pcm_16k, NemotronDiarGeometry::offline(), pp);
    }

    NemotronDiarChunkOutput out;
    std::string err;
    if (!run_chunk(mel.data(), t_mel, nullptr, 0, nullptr, 0, out, &err)) {
        return res;
    }
    const auto t2 = std::chrono::steady_clock::now();

    const int valid = std::min(
        static_cast<int>(std::ceil(static_cast<double>(t_mel) / static_cast<double>(impl_->cfg.output_subsampling))),
        out.native_total_frames);
    res.n_frames = valid;
    res.frame_probs.assign(
        out.native_preds.begin(),
        out.native_preds.begin() + static_cast<std::ptrdiff_t>(valid) * impl_->cfg.num_speakers);
    if (!out.native_act.empty()) {
        res.activity_probs.assign(
            out.native_act.begin(),
            out.native_act.begin() + static_cast<std::ptrdiff_t>(valid) * 3);
    }
    res.segments = nemotron_diar_segments_from_probs(
        res.frame_probs.data(), res.n_frames, res.num_speakers, res.sec_per_frame, pp);
    compute_summary_stats(res);

    res.fe_ms    = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.infer_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    res.total_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
    return res;
}

NemotronDiarResult NemotronDiarizerModel::diarize_streaming(
    std::span<const float> pcm_16k,
    const NemotronDiarGeometry & geo,
    const NemotronDiarPostProcConfig & pp) {
    NemotronDiarStream stream(*this, geo);
    const auto t0 = std::chrono::steady_clock::now();
    stream.feed_audio(pcm_16k);
    stream.finish();
    const auto t1 = std::chrono::steady_clock::now();
    NemotronDiarResult res = stream.result(pp);
    res.audio_duration_s = static_cast<double>(pcm_16k.size()) / static_cast<double>(impl_->cfg.sample_rate);
    res.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

// -----------------------------------------------------------------------------
// NemotronDiarStream::Impl
// -----------------------------------------------------------------------------

struct NemotronDiarStream::Impl {
    NemotronDiarizerModel & model;
    NemotronDiarGeometry    geo;
    int                     n_spk         = 8;
    int                     sub           = 8;
    int                     n_mels        = 128;
    double                  sec_per_frame = 0.01;

    AoscState          aosc;
    std::vector<float> audio_buf;
    size_t             audio_base   = 0;
    std::vector<float> mel_buf;
    int64_t            mel_base     = 0;
    int64_t            mel_consumed = 0;
    bool               finished     = false;

    std::vector<float> probs;
    std::vector<float> act_probs;
    double             fe_ms    = 0.0;
    double             infer_ms = 0.0;

    Impl(NemotronDiarizerModel & m, const NemotronDiarGeometry & g)
        : model(m),
          geo(g),
          n_spk(m.config().num_speakers),
          sub(m.config().subsampling_factor),
          n_mels(m.config().n_mels),
          sec_per_frame(m.config().seconds_per_output_frame()),
          aosc(g, m.config().scoring, m.config().num_speakers, m.config().d_model,
               m.learnable_silence_embedding()) {}

    int64_t mel_produced() const noexcept {
        return mel_base + static_cast<int64_t>(mel_buf.size()) / std::max(1, n_mels);
    }

    void reset() {
        aosc = AoscState(geo, model.config().scoring, n_spk, model.config().d_model,
                         model.learnable_silence_embedding());
        audio_buf.clear();
        audio_base   = 0;
        mel_buf.clear();
        mel_base     = 0;
        mel_consumed = 0;
        finished     = false;
        probs.clear();
        act_probs.clear();
        fe_ms    = 0.0;
        infer_ms = 0.0;
    }

    void ensure_mel() {
        const auto t0 = std::chrono::steady_clock::now();
        const int hop   = model.config().hop_length();
        const int n_fft = model.config().n_fft;
        const size_t audio_end = audio_base + audio_buf.size();
        const int64_t i_max = (audio_end >= static_cast<size_t>(n_fft / 2))
                                  ? static_cast<int64_t>((audio_end - static_cast<size_t>(n_fft / 2)) / static_cast<size_t>(hop)) + 1
                                  : 0;
        const int64_t i_start = mel_produced();
        if (i_max <= i_start) return;

        std::vector<float> partial;
        int n_frames = 0;
        int64_t first_global = 0;
        if (i_start * hop < n_fft / 2) {
            model.extract_mel(audio_buf.data(), audio_buf.size(), partial, n_frames, /*reflect_left=*/true);
            first_global = 0;
        } else {
            const int64_t off = i_start * hop - n_fft / 2 - static_cast<int64_t>(audio_base);
            if (off < 0 || static_cast<size_t>(off) >= audio_buf.size()) return;
            model.extract_mel(audio_buf.data() + off, audio_buf.size() - static_cast<size_t>(off),
                              partial, n_frames, /*reflect_left=*/false);
            first_global = i_start;
        }
        const int64_t skip = i_start - first_global;
        const int64_t take = std::min<int64_t>(static_cast<int64_t>(n_frames) - skip, i_max - i_start);
        if (take > 0 && skip >= 0) {
            mel_buf.insert(
                mel_buf.end(),
                partial.data() + skip * n_mels,
                partial.data() + (skip + take) * n_mels);
        }
        const auto t1 = std::chrono::steady_clock::now();
        fe_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    bool run_one_chunk(bool final_flush) {
        const int hop_mel    = geo.chunk_len * sub;
        const int lc_mel_max = geo.chunk_left_context * sub;
        const int rc_mel_max = geo.chunk_right_context * sub;

        const int64_t stt = mel_consumed;
        int64_t end = stt + hop_mel;
        if (!final_flush) {
            if (end + rc_mel_max > mel_produced()) return false;
        } else {
            end = std::min(end, mel_produced());
            if (end <= stt) return false;
        }

        const int64_t lc_mel = std::min<int64_t>(lc_mel_max, stt);
        const int64_t rc_mel = std::min<int64_t>(rc_mel_max, mel_produced() - end);
        const int64_t w0     = stt - lc_mel;
        const int     t_mel  = static_cast<int>(end + rc_mel - w0);
        if (t_mel <= 0 || w0 < mel_base) return false;

        const float * mel = mel_buf.data() + static_cast<size_t>(w0 - mel_base) * static_cast<size_t>(n_mels);

        const auto t0 = std::chrono::steady_clock::now();
        NemotronDiarChunkOutput out;
        std::string err;
        if (!model.run_chunk(
                mel, t_mel,
                aosc.spkcache_frames() ? aosc.spkcache().data() : nullptr, aosc.spkcache_frames(),
                aosc.fifo_frames() ? aosc.fifo().data() : nullptr, aosc.fifo_frames(),
                out, &err)) {
            return false;
        }
        const auto t1 = std::chrono::steady_clock::now();
        infer_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        const int lc_enc = static_cast<int>(std::lround(static_cast<double>(lc_mel) / static_cast<double>(sub)));
        const int rc_enc = static_cast<int>(std::ceil(static_cast<double>(rc_mel) / static_cast<double>(sub)));
        aosc.update(out.chunk_embs.data(), out.chunk_frames, out.coarse_preds.data(), lc_enc, rc_enc);

        const int up            = model.config().upsample_factor;
        const int state_frames  = out.total_frames - out.chunk_frames;
        const int native_offset = (state_frames + lc_enc) * up;
        const int native_count  = static_cast<int>(
            std::ceil(static_cast<double>(end - stt) / static_cast<double>(model.config().output_subsampling)));
        if (native_offset >= 0 && native_count > 0 && native_offset + native_count <= out.native_total_frames) {
            const auto begin = out.native_preds.begin() + static_cast<std::ptrdiff_t>(native_offset) * n_spk;
            probs.insert(probs.end(), begin, begin + static_cast<std::ptrdiff_t>(native_count) * n_spk);
            if (!out.native_act.empty()) {
                const auto ab = out.native_act.begin() + static_cast<std::ptrdiff_t>(native_offset) * 3;
                act_probs.insert(act_probs.end(), ab, ab + static_cast<std::ptrdiff_t>(native_count) * 3);
            }
        }

        mel_consumed = end;

        const int64_t keep_mel = std::max<int64_t>(mel_consumed - lc_mel_max, 0);
        if (keep_mel > mel_base &&
            compact_front(mel_buf, static_cast<size_t>(keep_mel - mel_base) * static_cast<size_t>(n_mels))) {
            mel_base = keep_mel;
        }
        const int64_t keep_sample = std::max<int64_t>(
            keep_mel * model.config().hop_length() - model.config().n_fft / 2, 0);
        if (keep_sample > static_cast<int64_t>(audio_base) &&
            compact_front(audio_buf, static_cast<size_t>(keep_sample) - audio_base)) {
            audio_base = static_cast<size_t>(keep_sample);
        }
        return true;
    }
};

NemotronDiarStream::NemotronDiarStream(NemotronDiarizerModel & model, const NemotronDiarGeometry & geo)
    : impl_(std::make_unique<Impl>(model, geo)) {}
NemotronDiarStream::~NemotronDiarStream() = default;

void NemotronDiarStream::reset() { impl_->reset(); }

void NemotronDiarStream::feed_audio(std::span<const float> pcm_16k) {
    if (impl_->finished || pcm_16k.empty()) return;
    impl_->audio_buf.insert(impl_->audio_buf.end(), pcm_16k.begin(), pcm_16k.end());
    impl_->ensure_mel();
    while (impl_->run_one_chunk(/*final_flush=*/false)) {}
}

void NemotronDiarStream::finish() {
    if (impl_->finished) return;
    impl_->finished = true;
    const int half = impl_->model.config().n_fft / 2;
    if (!impl_->audio_buf.empty() || impl_->audio_base > 0) {
        // Append geometric-decay tail so post-preemphasis right-pad is exact zeros.
        const float a = impl_->model.config().preemph;
        float tail = impl_->audio_buf.empty() ? 0.0f : impl_->audio_buf.back();
        for (int k = 0; k < half; ++k) {
            tail *= a;
            impl_->audio_buf.push_back(tail);
        }
        impl_->ensure_mel();
    }
    while (impl_->run_one_chunk(/*final_flush=*/true)) {}
}

int64_t NemotronDiarStream::n_frames() const noexcept {
    return static_cast<int64_t>(impl_->probs.size()) / std::max(1, impl_->n_spk);
}
double NemotronDiarStream::seconds_per_frame() const noexcept { return impl_->sec_per_frame; }
const std::vector<float> & NemotronDiarStream::frame_probs() const noexcept { return impl_->probs; }
const std::vector<float> & NemotronDiarStream::activity_probs() const noexcept { return impl_->act_probs; }

int NemotronDiarStream::latest_active_speakers(float thresh) const noexcept {
    const int64_t nf = n_frames();
    if (nf <= 0) return 0;
    const float * row = impl_->probs.data() + static_cast<size_t>(nf - 1) * static_cast<size_t>(impl_->n_spk);
    int cnt = 0;
    for (int s = 0; s < impl_->n_spk; ++s) {
        if (row[s] >= thresh) ++cnt;
    }
    return cnt;
}

float NemotronDiarStream::recent_overlap_ratio(double window_s, float thresh) const noexcept {
    const int64_t nf = n_frames();
    if (nf <= 0 || impl_->sec_per_frame <= 0.0) return 0.0f;
    const int64_t win_frames = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(window_s / impl_->sec_per_frame)));
    const int64_t f0 = std::max<int64_t>(0, nf - win_frames);
    int64_t speech  = 0;
    int64_t overlap = 0;
    for (int64_t f = f0; f < nf; ++f) {
        const float * row = impl_->probs.data() + static_cast<size_t>(f) * static_cast<size_t>(impl_->n_spk);
        int cnt = 0;
        for (int s = 0; s < impl_->n_spk; ++s) {
            if (row[s] >= thresh) ++cnt;
        }
        if (cnt >= 1) ++speech;
        if (cnt >= 2) ++overlap;
    }
    return speech > 0 ? static_cast<float>(overlap) / static_cast<float>(speech) : 0.0f;
}

int NemotronDiarStream::speaker_for_time(double t0, double t1, float min_prob) const noexcept {
    NemotronDiarResult tmp;
    tmp.n_frames      = static_cast<int>(n_frames());
    tmp.num_speakers  = impl_->n_spk;
    tmp.sec_per_frame = impl_->sec_per_frame;
    tmp.frame_probs   = impl_->probs;
    return tmp.speaker_for_time(t0, t1, min_prob);
}

NemotronDiarResult NemotronDiarStream::result(const NemotronDiarPostProcConfig & pp) const {
    NemotronDiarResult r;
    r.n_frames       = static_cast<int>(n_frames());
    r.num_speakers   = impl_->n_spk;
    r.sec_per_frame  = impl_->sec_per_frame;
    r.frame_probs    = impl_->probs;
    r.activity_probs = impl_->act_probs;
    r.segments       = nemotron_diar_segments_from_probs(
        r.frame_probs.data(), r.n_frames, r.num_speakers, r.sec_per_frame, pp);
    compute_summary_stats(r);
    r.fe_ms          = impl_->fe_ms;
    r.infer_ms       = impl_->infer_ms;
    r.total_ms       = impl_->fe_ms + impl_->infer_ms;
    return r;
}

} // namespace llama_voice
